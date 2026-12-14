# -*- coding: utf-8 -*-
"""M2 P2 representative main experiment runner.

Scope (D7 section 12, highest priority)
---------------------------------------
NO full-column experiment.  The main experiment is the 802 (panel, trait_token)
representative units x 6 models x 3 fold schemes, using the hyperparameters
frozen by P1-A (docs/m2_p1_freeze.tsv).  There is no inner hyperparameter grid
here: P2 is a measurement run, not a tuning run.

Differences from the P1-A pilot runner
--------------------------------------
1. All 30 packages, one representative column per (panel, trait_token).
2. Frozen hyperparameters, so `seconds_final` is the true cost of a P2 task.
3. RR-BLUP / RKHS use the scalable solvers in m2_p2_solvers (dual form + CG,
   Nystroem), so p >> n panels never build a p x p matrix.
4. All-NaN fold_env targets are counted explicitly (n_all_nan_train /
   n_all_nan_test) instead of emitting RuntimeWarnings.
5. Resumable at panel granularity; per-task SIGALRM guard so one pathological
   solve cannot block the run.
6. `model_variant` records which implementation produced a row (e.g.
   menet=minimal), so the official-MeNet gate can never be confused with it.
"""
import argparse
import json
import os
import csv
import signal
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

B = Path(str(Path(__file__).resolve().parents[1]))
G = B / "gsready"
OUT = B / "results/m2"
DOCS = B / "docs"
LOGS = B / "logs"
sys.path.insert(0, str(B / "scripts"))

from m2_p0_smoke import load_package, pick_columns, read_pheno_col  # noqa: E402
from m2_p1_pilot import (ACC_COLS, build_env_tasks, metrics_full,  # noqa: E402
                         read_pheno_matrix, stable_int, write_rows)
from m2_p1_models import get_model  # noqa: E402
from m2_p2_solvers import RRBLUPFast, RKHSFast  # noqa: E402

P2_COLS = ACC_COLS + ["model_variant", "h2_reml", "n_all_nan_train",
                      "n_all_nan_test", "marker_set", "n_markers"]

# docs/marker_set_policy.md v2: delivery keeps the full quality-passing marker
# set, but modelling must not exceed the marker cap. Preference order (user
# decision 2026-11-07): use the r2>0.9 index first because it keeps the most
# information; only if that index still exceeds the cap do we fall back to
# r2>0.3.
MARKER_CAP = 100000
PREFERRED_R2 = "0.9"
FALLBACK_R2 = "0.3"

DEFAULT_HP = {
    "rrblup": {},
    "rkhs": {"alpha": 0.1, "gamma": "auto_p"},
    "rf": {"n_estimators": 200, "max_features": 0.3, "min_samples_leaf": 2,
           "n_jobs": 4},
    "lightgbm": {"n_estimators": 400, "learning_rate": 0.05, "num_leaves": 31,
                 "n_jobs": 4},
    "dnngp": {"epochs": 30, "lr": 0.001, "dropout": 0.3},
    "menet": {"epochs": 50, "lr": 0.0005, "dropout": 0.2},
}


class Timeout(Exception):
    pass


def _alarm(signum, frame):
    raise Timeout("task exceeded %s s" % _alarm.limit)


_alarm.limit = 900


def load_freeze(path):
    """Frozen hyperparameters from the P1-A freeze table (authoritative)."""
    hp = {k: dict(v) for k, v in DEFAULT_HP.items()}
    src = {}
    p = Path(path)
    if p.exists():
        df = pd.read_csv(p, sep="\t", dtype=str)
        for r in df.itertuples():
            try:
                val = json.loads(getattr(r, "best_hyperparams", "{}") or "{}")
            except Exception:
                val = {}
            if val:
                hp[r.model] = val
            src[r.model] = "docs/m2_p1_freeze.tsv"
    for k in hp:
        src.setdefault(k, "runner_default")
    return hp, src


def build_model(name, hp, solver):
    if name == "rrblup":
        return RRBLUPFast(hp=hp, exact_n=solver["exact_n"]), "rrblup_dual_fast"
    if name == "rkhs":
        return RKHSFast(hp=hp, exact_n=solver["exact_n"],
                        n_components=solver["n_components"]), "rkhs_solver_ladder"
    if name == "menet":
        return get_model(name, hp=hp, dl=True), "menet_minimal_single_env"
    return get_model(name, hp=hp, dl=True), name + "_ref"


def p2_panels():
    out = []
    for d in sorted(G.glob("*_v1")):
        if (d / "gs_core" / "geno_core_f32.npy").exists() or \
                (d / "gs_core" / "geno_core_int8.npy").exists():
            out.append(d.name[:-3])
    return out


def panels_without_core():
    """Packages that carry phenotype columns but no core genotype matrix.

    These are structurally unmodelable with marker-based GS and must appear as
    explicit skips, never as silent omissions (T3_TCAP90K_HWWAMP_SRPN,
    T3_TCAP90K_NAMparents: 24 trait tokens in total).
    """
    out = []
    for d in sorted(G.glob("*_v1")):
        if (d / "gs_core" / "geno_core_f32.npy").exists() or \
                (d / "gs_core" / "geno_core_int8.npy").exists():
            continue
        flags = d / "pheno_column_flags.tsv"
        if not flags.exists():
            continue
        ff = pd.read_csv(flags, sep="\t", dtype=str)
        ff = ff[ff["status"] == "usable"]
        tokens = ff["column"].str.split("|").str[0].str.strip().nunique()
        out.append((d.name[:-3], int(tokens), int(len(ff))))
    return out


def agg_env_targets(M, train_pos, test_pos, n):
    """Column-aggregated fold_env targets with explicit all-NaN accounting."""
    Mtr, Mte = M[:, train_pos], M[:, test_pos]
    nan_tr = np.isnan(Mtr).all(1) if Mtr.shape[1] else np.ones(n, bool)
    nan_te = np.isnan(Mte).all(1) if Mte.shape[1] else np.ones(n, bool)
    y_tr = np.full(n, np.nan)
    y_te = np.full(n, np.nan)
    if (~nan_tr).any():
        y_tr[~nan_tr] = np.nanmean(Mtr[~nan_tr], axis=1)
    if (~nan_te).any():
        y_te[~nan_te] = np.nanmean(Mte[~nan_te], axis=1)
    return y_tr, y_te, int(nan_tr.sum()), int(nan_te.sum())


def representative_columns(panel, k_per_token=1):
    """One column per (panel, trait_token) -- the 802 main-experiment units.

    Same scoring rule as P1-A / P0 (`n_nonmissing x sd`, +20% for
    across/BLUP/BLUE), but WITHOUT the top-k truncation used by the pilot.
    """
    ff = pd.read_csv(G / (panel + "_v1") / "pheno_column_flags.tsv",
                     sep="\t", dtype=str)
    ff = ff[ff["status"] == "usable"].copy()
    ff["n"] = pd.to_numeric(ff["n_nonmissing"])
    ff["sd"] = pd.to_numeric(ff["sd"]).fillna(0)
    ff["token"] = ff["column"].str.split("|").str[0].str.strip()
    ff["bonus"] = ff["column"].str.contains("across|BLUP|BLUE",
                                           case=False).astype(float)
    ff["score"] = ff["n"] * ff["sd"] * (1.0 + 0.2 * ff["bonus"])
    picked = (ff.sort_values("score", ascending=False)
                .groupby("token", sort=False)
                .head(int(k_per_token))
                .sort_values("score", ascending=False))
    return list(picked["column"])


def marker_index_for(panel, cap=MARKER_CAP, prefer=PREFERRED_R2,
                     fallback=FALLBACK_R2):
    """Marker subset per docs/marker_set_policy.md v2 + user decision.

    Preference order: keep the full delivered matrix when it is already under
    the cap; otherwise use the r2>0.9 index; only if r2>0.9 still exceeds the
    cap, fall back to r2>0.3. The chosen set is always re-checked against the
    cap, and we refuse rather than silently train on an oversized matrix.
    """
    d = G / (panel + "_v1")
    names_path = d / "gs_core" / "markers_gs_core.tsv"
    if not names_path.exists():
        return None, "full", -1
    names = pd.read_csv(names_path, sep="\t", usecols=["marker"],
                        dtype=str)["marker"].tolist()
    n_total = len(names)
    if n_total <= cap:
        return None, "full", n_total
    tried = []
    for r2 in (prefer, fallback):
        pruned = d / "gs_core" / ("markers_pruned_r2_%s.tsv" % r2)
        if not pruned.exists():
            tried.append("%s (index missing)" % r2)
            continue
        keep = set(pd.read_csv(pruned, sep="\t", usecols=["marker"],
                               dtype=str)["marker"])
        idx = np.array([i for i, m in enumerate(names) if m in keep],
                       dtype=np.int64)
        if len(idx) == 0:
            tried.append("%s (empty index)" % r2)
            continue
        if len(idx) <= cap:
            return idx, "r2_gt_%s" % r2, n_total
        tried.append("%s (%d markers, still over cap)" % (r2, len(idx)))
    raise RuntimeError(
        "%s delivers %d markers (>%d) and no index satisfies the cap: %s"
        % (panel, n_total, cap, "; ".join(tried)))


def run_panel(panel, cfg, hp_map, variant_map, args, p2f_hp=None):
    core, keys, folds, n_ovr = load_package(panel)
    idx, marker_set, n_total = marker_index_for(
        panel, cap=int(cfg.get("marker_cap", MARKER_CAP)))
    X = np.asarray(core, dtype=np.float32)
    if idx is not None:
        X = np.ascontiguousarray(X[:, idx])
    n_markers = int(X.shape[1])
    cols = representative_columns(panel, int(cfg.get("k_per_token", 1)))
    if args.max_columns > 0:
        cols = cols[:args.max_columns]
    # 2026-11-18: 只重跑指定列（补 CUDA OOM 缺的时段用），空 = 全跑。
    # 列名是 "<trait>|env|..." 的完整 label，按 label 精确匹配，支持 @substring。
    if getattr(args, "columns", ""):
        want = [w.strip() for w in args.columns.split(";") if w.strip()]
        keep = []
        for c in cols:
            lab = c if isinstance(c, str) else c[0]
            if any((lab == w) or (w.startswith("@") and w[1:] in lab) for w in want):
                keep.append(c)
        print("[cols] %s: %d of %d requested" % (panel, len(keep), len(cols)), flush=True)
        cols = keep
    schemes = args.schemes.split(",") if args.schemes else cfg["schemes"]
    models = args.models.split(",") if args.models else cfg["models"]
    solver = cfg["solver"]
    rows, skips, failures = [], [], []
    n_keys = len(keys)
    t_panel = time.time()
    print("[P2 %s] materials=%d fold_overrides=%d units=%d schemes=%s "
          "marker_set=%s markers=%d (delivered=%d)" %
          (panel, len(keys), n_ovr, len(cols), ",".join(schemes),
           marker_set, n_markers, n_total), flush=True)

    for col in cols:
        token = col.split("|")[0].strip()
        y = read_pheno_col(panel, col, keys)
        for scheme in schemes:
            if scheme in ("fold_random", "fold_grouped"):
                if scheme not in folds.columns:
                    skips.append({"panel": panel, "column": col,
                                  "fold_scheme": scheme, "fold": "NA",
                                  "reason": "fold_column_absent", "n_train": 0,
                                  "n_test": 0, "n_all_nan_train": 0,
                                  "n_all_nan_test": 0})
                    continue
                fr = folds.loc[keys, scheme].astype(str).values
                fold_values = sorted(set(fr.tolist()),
                                     key=lambda x: int(x) if str(x).isdigit() else str(x))
                for f in fold_values:
                    te = (fr == str(f)) & (~np.isnan(y))
                    tr = (fr != str(f)) & (~np.isnan(y))
                    if tr.sum() < int(cfg["min_train"]) or te.sum() < int(cfg["min_test"]):
                        skips.append({"panel": panel, "column": col,
                                      "fold_scheme": scheme, "fold": f,
                                      "reason": "train_or_test_too_small",
                                      "n_train": int(tr.sum()),
                                      "n_test": int(te.sum()),
                                      "n_all_nan_train": 0,
                                      "n_all_nan_test": 0})
                        continue
                    for model in models:
                        rows.append(task_row(
                            panel, col, token, model, scheme, f, X, y, y,
                            tr, te, hp_map, variant_map, cfg, p2f_hp=p2f_hp,
                            marker_set=marker_set, n_markers=n_markers))
            elif scheme == "fold_env":
                tasks = build_env_tasks(panel, token)
                if not tasks:
                    skips.append({"panel": panel, "column": col,
                                  "fold_scheme": scheme, "fold": "NA",
                                  "reason": "no_applicable_env_groups",
                                  "n_train": 0, "n_test": 0,
                                  "n_all_nan_train": 0, "n_all_nan_test": 0})
                    continue
                for task in tasks:
                    all_cols = list(dict.fromkeys(task["train_cols"]
                                                  + task["test_cols"]))
                    train_pos = [all_cols.index(c) for c in task["train_cols"]]
                    test_pos = [all_cols.index(c) for c in task["test_cols"]]
                    M = read_pheno_matrix(panel, all_cols, keys)
                    y_tr, y_te, nan_tr, nan_te = agg_env_targets(
                        M, train_pos, test_pos, n_keys)
                    tr = ~np.isnan(y_tr)
                    te = ~np.isnan(y_te)
                    if tr.sum() < int(cfg["min_train"]) or te.sum() < int(cfg["min_test"]):
                        skips.append({"panel": panel, "column": col,
                                      "fold_scheme": scheme,
                                      "fold": task["fold"],
                                      "reason": "train_or_test_too_small",
                                      "n_train": int(tr.sum()),
                                      "n_test": int(te.sum()),
                                      "n_all_nan_train": nan_tr,
                                      "n_all_nan_test": nan_te})
                        continue
                    label = token + "|env_fold|" + str(task["fold"])
                    for model in models:
                        rows.append(task_row(
                            panel, label, token, model, scheme, task["fold"],
                            X, y_tr, y_te, tr, te, hp_map, variant_map, cfg,
                            p2f_hp=p2f_hp,
                            notes="test_groups=%s;train_groups=%s;train_cols=%d;"
                                  "test_cols=%d" % (
                                      ",".join(task["test_groups"]),
                                      ",".join(task["train_groups"][:5]),
                                      len(task["train_cols"]),
                                      len(task["test_cols"])),
                            nan_tr=nan_tr, nan_te=nan_te,
                            marker_set=marker_set, n_markers=n_markers))
            else:
                raise ValueError("unknown fold scheme: %s" % scheme)

        # incremental flush so an interruption never loses a whole panel
        if rows:
            write_rows(OUT / ("m2_accuracy_long_%s_%s.tsv" % (args.out_tag, panel)),
                       rows, P2_COLS)
    print("[P2 %s] done rows=%d skips=%d failures=%d %.1fs" %
          (panel, len(rows), len(skips), len(failures), time.time() - t_panel),
          flush=True)
    return rows, skips, failures


def load_p2f_hyperparams(path):
    """(panel, column, model) -> hyperparameters actually used in that run.

    The forecast table records two global hyperparameter groups: 28 panels were
    scored with the recalibrated set and 12 later ones with the P1-A freeze. The
    freeze file only knows the P1-A values, so a rerun that reads it for every
    panel silently switches the recalibrated panels to a different configuration
    and produces numbers that cannot be compared with the table it is meant to
    extend. Reproducing a row means reusing that row's own settings.
    """
    out = {}
    if not os.path.exists(path):
        return out
    with open(path, encoding="utf-8") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            hp = r.get("hyperparams", "")
            if not hp:
                continue
            try:
                out[(r["panel"], r["column"], r["model"])] = json.loads(hp)
            except (ValueError, KeyError):
                continue
    return out


def hp_for_unit(table, panel, label, model, default, default_src):
    k = (panel, label, model)
    if k in table:
        return table[k], "m2_accuracy_analysis_p2f.tsv"
    return default, default_src


def fill_nan_by_train_mean(Xtr, Xte):
    """Replace NaN with the mean of the observed values in the training rows.

    gs_core now says "not observed" with NaN instead of -1, and every model used
    here needs a dense matrix. The mean is taken from Xtr only, so a held-out row
    never informs the value that stands in for it - the same no-leakage rule the
    fold split itself follows. A marker missing in every training row falls back
    to 1.0 (the expectation of a random biallelic call), and that count is
    reported by the caller.

    When there is nothing to fill - 26 of the 40 evaluated panels have a complete
    core - this returns the inputs untouched and costs one scan.
    """
    if not np.isnan(Xtr).any() and not np.isnan(Xte).any():
        return Xtr, Xte, 0
    with np.errstate(invalid="ignore"):
        mu = np.nanmean(Xtr, axis=0)
    n_dead = int((~np.isfinite(mu)).sum())
    mu = np.where(np.isfinite(mu), mu, 1.0)
    if np.isnan(Xtr).any():
        Xtr = np.where(np.isnan(Xtr), mu, Xtr)
    if np.isnan(Xte).any():
        Xte = np.where(np.isnan(Xte), mu, Xte)
    return (Xtr.astype(np.float32, copy=False), Xte.astype(np.float32, copy=False), n_dead)


def task_row(panel, label, token, model, scheme, fold, X, y_tr, y_te, tr, te,
             hp_map, variant_map, cfg, notes="", nan_tr=0, nan_te=0, p2f_hp=None,
             marker_set="full", n_markers=0):
    """Fit/predict one (unit, model, fold) task; returns a result dict or failure.

    A failure is converted into a row with reason recorded so that the audit
    can distinguish 'model failed' from 'no data'.
    """
    hp, hp_src = hp_for_unit(p2f_hp or {}, panel, label, model,
                             hp_map[model], "docs/m2_p1_freeze.tsv")
    seed = stable_int(panel, label, scheme, fold)
    t0 = time.time()
    signal.alarm(int(cfg.get("task_timeout_seconds", 900)))
    try:
        mdl, variant = build_model(model, hp, cfg["solver"])
        Xtr, Xte, n_dead = fill_nan_by_train_mean(X[tr], X[te])
        mdl.fit(Xtr, y_tr[tr])
        t1 = time.time()
        pred = mdl.predict(Xte)
        t2 = time.time()
        met = metrics_full(y_te[te], pred)
        row = {"panel": panel, "column": label, "trait_token": token,
               "model": model, "fold_scheme": scheme, "fold": str(fold),
               "n_train": int(tr.sum()),
               "hyperparams": json.dumps(hp, sort_keys=True),
               "hp_source": hp_src,
               "inner_score": np.nan,
               "markers_all_missing_in_train": n_dead,
               "seconds_total": (t2 - t0),
               "seconds_final": (t1 - t0) + (t2 - t1),
               "notes": ("P2 frozen-hp;seed=%d;" % seed) + notes,
               "model_variant": variant,
               "h2_reml": getattr(mdl, "h2_reml", np.nan),
               "n_all_nan_train": nan_tr, "n_all_nan_test": nan_te,
               "marker_set": marker_set, "n_markers": n_markers}
        row.update(met)
        print("  %-22s %-26s %-9s %-12s fold=%-3s r=%.4f (%.1fs)" %
              (panel, label[:26], model, scheme, fold, row["r"], t2 - t0),
              flush=True)
        return row
    except Timeout:
        print("  TIMEOUT %s %s %s fold=%s" % (panel, model, scheme, fold),
              flush=True)
        return {"panel": panel, "column": label, "trait_token": token,
                "model": model, "fold_scheme": scheme, "fold": str(fold),
                "n_train": int(tr.sum()), "model_variant": "timeout",
                "notes": "task_timeout_seconds=%s" %
                         cfg.get("task_timeout_seconds", 900),
                "model_failed": True}
    except Exception as exc:  # noqa: BLE001
        print("  FAIL %s %s %s fold=%s: %s" % (panel, model, scheme, fold, exc),
              flush=True)
        return {"panel": panel, "column": label, "trait_token": token,
                "model": model, "fold_scheme": scheme, "fold": str(fold),
                "n_train": int(tr.sum()), "model_variant": "error",
                # 2026-11-18: 异常文本必须压成单行。CUDA OOM 的 traceback 带换行，
                # 写进 tsv 会把一条记录拆成 6 行（仍是合法引号 CSV，但 awk /
                # split("\t") 之类的读者会看到列数不齐，图纸脚本直接 IndexError）。
                "notes": "error=%s" % " ".join(str(exc).split())[:300],
                "model_failed": True}
    finally:
        signal.alarm(0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/m2_p2_main.json")
    ap.add_argument("--panels", default="")
    ap.add_argument("--models", default="")
    ap.add_argument("--schemes", default="")
    ap.add_argument("--max-columns", type=int, default=0)
    ap.add_argument("--columns", default="",
                    help="semicolon-separated column labels (or @substring) to restrict to")
    ap.add_argument("--out-tag", default="")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--hp-override", default="",
                    help="JSON dict model->hp, applied on top of the frozen "
                         "table. Used only for a documented re-calibration "
                         "layer (e.g. dnngp epochs), never for the main run.")
    ap.add_argument("--ignore-p2f-hp", action="store_true",
                    help="Do not let per-unit hyperparameters recorded in the p2f "
                         "table override --hp-override. Needed when a configuration "
                         "is re-run on purpose: otherwise every unit silently keeps "
                         "the setting it was first scored with.")
    args = ap.parse_args()

    cfg = json.loads((B / args.config).read_text(encoding="utf-8"))
    args.out_tag = args.out_tag or cfg["tag"]
    hp_map, hp_src = load_freeze(B / cfg["freeze"])
    if args.hp_override:
        over = json.loads(args.hp_override)
        for k, v in over.items():
            hp_map[k] = dict(v)
            hp_src[k] = "cli_override"
        print("HP_OVERRIDE %s" % json.dumps(over, sort_keys=True), flush=True)
    variant_map = {}
    p2f_path = OUT / "m2_accuracy_analysis_p2f.tsv"
    p2f_hp = load_p2f_hyperparams(str(p2f_path))
    if args.ignore_p2f_hp:
        p2f_hp = {}
        print("P2_HP_P2F_IGNORED: every unit uses the frozen/overridden set",
              flush=True)
    print("P2_HP_UNITS %d units carry their own hyperparameters in %s"
          % (len(p2f_hp), p2f_path.name), flush=True)
    panels = args.panels.split(",") if args.panels else p2_panels()
    models = args.models.split(",") if args.models else cfg["models"]
    print("P2_START tag=%s panels=%d models=%s frozen_hp_source=%s" %
          (args.out_tag, len(panels), ",".join(models),
           json.dumps(hp_src, sort_keys=True)), flush=True)
    print("P2_FROZEN_HP %s" % json.dumps(hp_map, sort_keys=True), flush=True)

    all_rows, all_skips, all_fail = [], [], []
    # Structural skips: packages with phenotype tokens but no core genotype
    # matrix can never be modelled by marker-based GS. Record, do not hide.
    for panel, n_tok, n_col in panels_without_core():
        all_skips.append({"panel": panel, "column": "*",
                          "fold_scheme": "all", "fold": "NA",
                          "reason": "no_core_genotype_matrix",
                          "n_train": 0, "n_test": 0,
                          "n_all_nan_train": 0, "n_all_nan_test": 0})
        print("SKIP_NO_CORE %s usable_cols=%d tokens=%d" %
              (panel, n_col, n_tok), flush=True)
    for panel in panels:
        done = LOGS / ("m2_p2_done_%s_%s.json" % (args.out_tag, panel))
        if done.exists() and not args.force:
            obj = json.loads(done.read_text())
            print("SKIP_DONE %s rows=%s" % (panel, obj.get("rows")), flush=True)
            continue
        t0 = time.time()
        rows, skips, fails = run_panel(panel, cfg, hp_map, variant_map, args, p2f_hp)
        all_rows.extend(rows)
        all_skips.extend(skips)
        good = [r for r in rows if not r.get("model_failed")]
        bad = [r for r in rows if r.get("model_failed")]
        all_fail.extend([{k: r.get(k) for k in
                          ("panel", "column", "model", "fold_scheme", "fold",
                           "model_variant", "notes")} for r in bad])
        done.write_text(json.dumps(
            {"panel": panel, "rows": len(rows), "ok": len(good),
             "failed": len(bad), "skips": len(skips),
             "seconds": round(time.time() - t0, 1),
             "tag": args.out_tag}, indent=1) + "\n")
        print("PANEL_DONE %s rows=%d ok=%d failed=%d skips=%d" %
              (panel, len(rows), len(good), len(bad), len(skips)), flush=True)

    write_rows(OUT / ("m2_p2_skips_%s.tsv" % args.out_tag), all_skips,
               ["panel", "column", "fold_scheme", "fold", "reason",
                "n_train", "n_test", "n_all_nan_train", "n_all_nan_test"])
    write_rows(OUT / ("m2_p2_failures_%s.tsv" % args.out_tag), all_fail,
               ["panel", "column", "model", "fold_scheme", "fold",
                "model_variant", "notes"])
    (LOGS / ("m2_p2_summary_%s.json" % args.out_tag)).write_text(
        json.dumps({"tag": args.out_tag, "panels": len(panels),
                    "rows": len(all_rows),
                    "ok": len(all_rows) - len(all_fail),
                    "failed": len(all_fail), "skips": len(all_skips),
                    "models": models}, indent=1) + "\n")
    print("P2_DONE rows=%d failed=%d skips=%d tag=%s" %
          (len(all_rows), len(all_fail), len(all_skips), args.out_tag),
          flush=True)


if __name__ == "__main__":
    main()
