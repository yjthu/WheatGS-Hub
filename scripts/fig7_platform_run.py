# -*- coding: utf-8 -*-
"""Run Fig. 7 through the platform's own training entry.

For each panel, target and family this builds the aligned packages the platform
expects, then calls tool_runner.plan(kind="train") exactly as the web service does
and executes the returned worker steps. Nothing here re-implements a model: the
steps are train_with_library.py / dnngp_tool.py / final_fit.py / private_predict.py.

Usage:
  python fig7_platform_run.py --panel d1 --pilot            # one cell, check wiring
  python fig7_platform_run.py --panel d1                    # all four targets
  python fig7_platform_run.py --panel d2                    # realigned D2, top columns
"""
from _env import platform_root  # noqa: E402
import argparse, json, os, shutil, subprocess, sys, time
from pathlib import Path

import numpy as np

PROJ = Path(str(Path(__file__).resolve().parents[1]))
REL = Path(str(platform_root() / "releases/20261128-78e705de/release"))
SRV = Path(str(platform_root() / "app/20261202-report-file-descriptions/server"))
PY = sys.executable
WORK = Path(str(Path(__file__).resolve().parents[1] / "work/fig7_platform"))
SRC = PROJ / "data_public/fig7_v4"

sys.path.insert(0, str(SRV))
import tool_runner                                     # noqa: E402

FAMILIES = ["rrblup", "rkhs", "rf", "lightgbm", "menet", "dnngp"]


def write_pkg(out, X, samples, markers, pheno_rows):
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "X.npy", X.astype(np.float32))
    (out / "sample_order.txt").write_text("\n".join(samples) + "\n", encoding="utf-8")
    (out / "marker_list.txt").write_text("\n".join(markers) + "\n", encoding="utf-8")
    with (out / "pheno_long.tsv").open("w", encoding="utf-8") as fh:
        fh.write("material\ttrait\tenvironment\tstatistic\tvalue\tunit\n")
        for m, trait, env, stat, v in pheno_rows:
            fh.write("%s\t%s\t%s\t%s\t%s\t\n" % (m, trait, env, stat, v))


def load_d1():
    """Deposited scores, 9,045 markers, four environment BLUEs."""
    rows, names = [], None
    with open(SRC / "data/geno.csv", encoding="utf-8") as fh:
        head = fh.readline().rstrip("\n").split(",")
        names = [h.strip('"') for h in head[1:]]
        for line in fh:
            p = line.rstrip("\n").split(",")
            rows.append(p[0].strip('"'))
            pass
    ids = rows
    G = np.loadtxt(SRC / "data/geno.csv", delimiter=",", skiprows=1, usecols=range(1, 1 + len(names)),
                   dtype=np.float32, quotechar='"')
    pheno = np.load(SRC / "prepared/pheno_f32.npy")
    meta = [l.split("\t") for l in open(SRC / "prepared/pheno_cols.tsv", encoding="utf-8").read().splitlines()[1:]]
    cols = ["%s|BLUE|%s" % (m[2].replace("_BLUE", ""), m[1]) for m in meta]
    rows_out = []
    for j, key in enumerate(cols):
        trait, stat, env = key.split("|")
        for i, m in enumerate(ids):
            v = pheno[i, j]
            if np.isfinite(v):
                rows_out.append((m, trait, env, stat, "%.6f" % v))
    # The platform's training entry assumes the library's 0/1/2 dosage contract:
    # it reads X < 0 as missing and takes p = sum / (2n). The deposited scores span
    # -1..1, so they are shifted by +1 into 0..2 — a linear map that keeps every cell
    # and every difference, and never turns a value into "missing".
    G = G + 1.0
    return G, ids, names, rows_out, cols


def load_d2():
    """KASIB, phenotypes realigned onto the genotype rows."""
    D = SRC / "kasib/prepared"
    G = np.load(D / "geno_f32.npy")
    M = np.load(D / "blue_f32.npy")
    geno_ids = [l.rstrip("\r\n") for l in open(D / "samples.txt", encoding="utf-8")]
    phen_ids = [l.rstrip("\r\n") for l in open(D / "blue_lines.txt", encoding="utf-8")]
    raw = [l.split("\t") for l in open(D / "blue_cols.tsv", encoding="utf-8").read().splitlines()[1:]]
    cols = [[("%s|BLUE|%s" % (r[1], r[2])), r[1], r[2]] for r in raw]
    pos = {p: i for i, p in enumerate(phen_ids)}
    M = M[[pos[g] for g in geno_ids]]
    markers = [l.rstrip("\r\n") for l in open(D / "markers.txt", encoding="utf-8")]
    rows_out = []
    for j, c in enumerate(cols):
        trait, stat, env = c[0].split("|")
        for i, m in enumerate(geno_ids):
            v = M[i, j]
            if np.isfinite(v):
                rows_out.append((m, trait, env, stat, "%.6f" % v))
    return G, geno_ids, markers, rows_out, [c[0] for c in cols]


def split_packages(X, ids, markers, pheno_rows, root, ratio=0.2, seed=42):
    perm = np.random.default_rng(seed).permutation(len(ids))
    n_test = max(int(round(ratio * len(ids))), 20)
    test_pos = np.sort(perm[:n_test]); train_pos = np.sort(perm[n_test:])
    train_ids = [ids[i] for i in train_pos]; test_ids = [ids[i] for i in test_pos]
    tr_rows = [r for r in pheno_rows if r[0] in set(train_ids)]
    te_rows = [r for r in pheno_rows if r[0] in set(test_ids)]
    write_pkg(root / "train", X[train_pos], train_ids, markers, tr_rows)
    write_pkg(root / "test", X[test_pos], test_ids, markers, te_rows)
    return root / "train", root / "test"


def _stage(src, dest):
    dest.mkdir(parents=True, exist_ok=True)
    for f in Path(src).iterdir():
        target = dest / f.name
        if target.exists():
            continue
        try:
            os.link(f, target)
        except OSError:
            shutil.copy(f, target)
    return dest


def run_job(kind_fields, files, run_dir):
    if run_dir.exists():
        shutil.rmtree(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    staged = {k: _stage(v, run_dir / "inputs" / k) for k, v in files.items()}
    plan = tool_runner.plan("train", kind_fields, {k: str(v) for k, v in staged.items()},
                            run_dir, REL, PROJ, PY,
                            match_materials=100000, match_traits=100000)
    env = dict(os.environ, PYTHONNOUSERSITE="1", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
               MKL_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1", CUDA_VISIBLE_DEVICES="")
    log = run_dir / "run.log"
    with log.open("w", encoding="utf-8") as fh:
        for i, step in enumerate(plan.steps, 1):
            fh.write("Step %d/%d: %s\n" % (i, len(plan.steps), Path(step.argv[1]).name)); fh.flush()
            cp = subprocess.run([str(a) for a in step.argv], cwd=str(plan.cwd or run_dir),
                                env=env, stdout=fh, stderr=subprocess.STDOUT)
            if cp.returncode not in step.ok_codes:
                raise RuntimeError("%s failed with %d (see %s)" % (Path(step.argv[1]).name, cp.returncode, log))
    return plan


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--panel", required=True, choices=["d1", "d2"])
    ap.add_argument("--pilot", action="store_true")
    ap.add_argument("--targets", default="", help="comma-separated target keys; default = all with >=60 lines")
    ap.add_argument("--families", default=",".join(FAMILIES))
    ap.add_argument("--min-maf", type=float, default=None)
    A = ap.parse_args()

    if A.panel == "d1":
        X, ids, markers, pheno_rows, cols = load_d1()
        min_maf, max_missing = 0.0, 0.5
    else:
        X, ids, markers, pheno_rows, cols = load_d2()
        min_maf, max_missing = 0.043, 0.5
    if A.min_maf is not None:
        min_maf = A.min_maf
    print("panel %s | %d x %d | %d columns" % (A.panel, X.shape[0], X.shape[1], len(cols)), flush=True)

    root = WORK / A.panel
    train_pkg, test_pkg = split_packages(X, ids, markers, pheno_rows, root)

    targets = [c for c in cols]
    if A.targets:
        targets = A.targets.split(",")
    fams = A.families.split(",")
    if A.pilot:
        targets, fams = targets[:1], fams[:1]

    out_rows = []
    for t in targets:
        for fam in fams:
            if fam == "dnngp":
                fam = "dnngp"
            fields = dict(target=t, model=fam, fold_scheme="random", folds=5, seed=42,
                          max_missing=max_missing, min_maf=min_maf, impute="train_mean",
                          test_allele_coding="same_as_training", export_model=True)
            run_dir = root / "jobs" / t.replace("|", "_") / fam
            t0 = time.time()
            try:
                plan = run_job(fields, {"package": train_pkg, "test_set": test_pkg}, run_dir)
            except Exception as exc:
                import traceback
                traceback.print_exc()
                print("  FAIL %-34s %-9s %s" % (t, fam, exc), flush=True)
                continue
            res = plan.outputs["metrics.json"]
            m = json.loads(Path(res).read_text()) if Path(res).exists() else {}
            pf = m.get("per_fold") or []
            rs = [float(r["r"]) for r in pf if r.get("r") is not None]
            cv = round(float(np.median(rs)), 4) if rs else None
            cv_sd = round(float(np.std(rs, ddof=1)), 4) if len(rs) > 1 else 0.0
            n_kept = int(np.median([r.get("n_markers_kept", 0) for r in pf])) if pf else 0
            tpath = Path(plan.outputs.get("test_metrics.json", ""))
            tm = json.loads(tpath.read_text()) if tpath.exists() else {}
            te = tm.get("r") or tm.get("pearson_r") or tm.get("test_r")
            print("  %-34s %-9s cv %s test %s  %.0fs" % (t, fam, cv, te, time.time() - t0), flush=True)
            out_rows.append(dict(panel=A.panel, column=t, family=fam, cv_r=cv, cv_sd=cv_sd,
                                 test_r=te, n_markers=n_kept,
                                 run_dir=str(run_dir), sec=round(time.time() - t0, 1)))

    out = WORK / ("%s_summary.tsv" % A.panel)
    with out.open("w", encoding="utf-8", newline="") as fh:
        keys = ["panel", "column", "family", "cv_r", "cv_sd", "test_r", "n_markers", "run_dir", "sec"]
        fh.write("\t".join(keys) + "\n")
        for r in out_rows:
            fh.write("\t".join(str(r.get(k, "")) for k in keys) + "\n")
    print("written", out, len(out_rows), "cells")


if __name__ == "__main__":
    main()
