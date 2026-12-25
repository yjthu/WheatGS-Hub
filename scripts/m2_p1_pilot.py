# -*- coding: utf-8 -*-
"""M2 P1-A pilot runner.

Scope: six representative packages, top-3 representative columns, six models,
three fold schemes, small inner-split hyperparameter grids, publication-grade
regression metrics, explicit skips/failures and runtime extrapolation.
"""
import argparse
import gzip
import hashlib
import json
import os
import re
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
from m2_p1_models import get_model  # noqa: E402

YEAR_RE = re.compile(r"(19|20)\d{2}")
AGG = {"across_env", "across_year", "single_env", "across", "meta", "blup_across"}

ACC_COLS = [
    "panel", "column", "trait_token", "model", "fold_scheme", "fold",
    "n_train", "n_eff", "r", "spearman", "rmse", "mae", "nrmse",
    "slope", "intercept", "r2", "baseline_rmse",
    "top5_overlap", "top10_overlap", "top20_overlap",
    "top5_sel_eff", "top10_sel_eff", "top20_sel_eff",
    "hyperparams", "inner_score", "seconds_total", "seconds_final", "notes",
]


def stable_int(*parts):
    s = "|".join(str(x) for x in parts)
    return int(hashlib.sha256(s.encode()).hexdigest()[:8], 16)


def sha_file(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()[:16]


def write_code_hashes(tag):
    files = [
        B / "configs/m2_p1_pilot.json",
        B / "scripts/m2_p1_models.py",
        B / "scripts/m2_p1_pilot.py",
        B / "scripts/audit_m2_p1_pilot.py",
        B / "scripts/m2_p0_smoke.py",
        B / "scripts/m2_models.py",
    ]
    obj = {p.name: sha_file(p) for p in files if p.exists()}
    (LOGS / ("m2_p1_code_hashes_%s.json" % tag)).write_text(
        json.dumps(obj, indent=1) + "\n", encoding="utf-8")
    return obj


def warm_torch():
    try:
        import torch
        threads = int(os.environ.get("M2_TORCH_THREADS", "4"))
        torch.set_num_threads(threads)
        if torch.cuda.is_available():
            x = torch.zeros(1, device="cuda")
            torch.cuda.synchronize()
            del x
            print("TORCH_WARMUP cuda threads=%d" % threads, flush=True)
        else:
            print("TORCH_WARMUP cpu threads=%d" % threads, flush=True)
    except Exception as exc:
        print("TORCH_WARMUP_WARN %s" % exc, flush=True)


def pearson(y, pred):
    ok = ~(np.isnan(y) | np.isnan(pred))
    yt, yp = y[ok], pred[ok]
    if len(yt) < 5 or np.std(yt) == 0 or np.std(yp) == 0:
        return np.nan
    return float(np.corrcoef(yt, yp)[0, 1])


def metrics_full(y, pred):
    ok = ~(np.isnan(y) | np.isnan(pred))
    yt, yp = y[ok], pred[ok]
    n = len(yt)
    nan = float("nan")
    if n < 5 or np.std(yt) == 0 or np.std(yp) == 0:
        return {"n_eff": n, "r": nan, "spearman": nan, "rmse": nan,
                "mae": nan, "nrmse": nan, "slope": nan, "intercept": nan,
                "r2": nan, "baseline_rmse": nan,
                "top5_overlap": nan, "top10_overlap": nan,
                "top20_overlap": nan, "top5_sel_eff": nan,
                "top10_sel_eff": nan, "top20_sel_eff": nan}
    r = float(np.corrcoef(yt, yp)[0, 1])
    try:
        from scipy.stats import spearmanr
        rho = float(spearmanr(yt, yp).correlation)
    except Exception:
        rho = float(np.corrcoef(pd.Series(yt).rank(), pd.Series(yp).rank())[0, 1])
    rmse = float(np.sqrt(np.mean((yt - yp) ** 2)))
    mae = float(np.mean(np.abs(yt - yp)))
    mean_y = float(np.mean(yt))
    nrmse = rmse / abs(mean_y) if mean_y != 0 else nan
    slope, intercept = np.polyfit(yp, yt, 1)
    ss_res = float(np.sum((yt - yp) ** 2))
    ss_tot = float(np.sum((yt - mean_y) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else nan
    baseline_rmse = float(np.sqrt(np.mean((yt - mean_y) ** 2)))
    out = {"n_eff": n, "r": r, "spearman": rho, "rmse": rmse, "mae": mae,
           "nrmse": nrmse, "slope": float(slope), "intercept": float(intercept),
           "r2": r2, "baseline_rmse": baseline_rmse}
    obs_order = np.argsort(yt)[::-1]
    pred_order = np.argsort(yp)[::-1]
    obs_mean = mean_y
    for pct, name in [(0.05, "5"), (0.10, "10"), (0.20, "20")]:
        k = max(1, int(round(n * pct)))
        obs_top = set(obs_order[:k].tolist())
        pred_top = set(pred_order[:k].tolist())
        overlap = len(obs_top & pred_top) / float(k)
        gain_obs = float(np.mean(yt[list(obs_top)]) - obs_mean)
        gain_pred = float(np.mean(yt[list(pred_top)]) - obs_mean)
        sel_eff = gain_pred / gain_obs if gain_obs > 0 else nan
        out["top%s_overlap" % name] = overlap
        out["top%s_sel_eff" % name] = sel_eff
    return out


def read_pheno_matrix(panel, cols, keys):
    cols = list(dict.fromkeys(cols))
    if not cols:
        return np.full((len(keys), 0), np.nan, dtype=float)
    for cand in ("pheno_wide.tsv", "pheno_wide.tsv.gz"):
        f = G / (panel + "_v1") / cand
        if f.exists():
            break
    op = gzip.open if str(f).endswith(".gz") else open
    with op(f, "rt", encoding="utf-8") as fh:
        hdr = fh.readline().rstrip("\n").split("\t")
        ki = hdr.index("material_key")
        idx = [hdr.index(c) for c in cols]
        vals = {}
        for line in fh:
            p = line.rstrip("\n").split("\t")
            row = []
            for j in idx:
                v = p[j] if j < len(p) else "NA"
                row.append(np.nan if v in ("NA", "") else float(v))
            vals[p[ki]] = row
    fallback = [np.nan] * len(cols)
    return np.asarray([vals.get(k, fallback) for k in keys], dtype=float)


def env_token(col):
    parts = col.split("|")
    return parts[2].strip() if len(parts) >= 3 else "SINGLE"


def is_aggregate_env(e):
    low = e.strip().lower()
    if low in AGG or "across" in low or low in ("", "na"):
        return True
    years = [m.group(0) for m in YEAR_RE.finditer(e)]
    return len(years) >= 2


def env_key(e, group_type):
    years = [m.group(0) for m in YEAR_RE.finditer(e)]
    if group_type == "year" and years:
        return years[0]
    if group_type == "year":
        return "no_year"
    return e


def build_env_tasks(panel, token):
    d = G / (panel + "_v1")
    fe_path = d / "folds_env.tsv"
    if not fe_path.exists():
        return []
    fe = pd.read_csv(fe_path, sep="\t", dtype=str)
    foldmap = dict(zip(fe["env_group"], fe["fold_env"]))
    group_type = fe["group_type"].mode().iloc[0] if "group_type" in fe else "environment"
    flags = pd.read_csv(d / "pheno_column_flags.tsv", sep="\t", dtype=str)
    flags = flags[flags["status"] == "usable"].copy()
    flags["token"] = flags["column"].str.split("|").str[0].str.strip()
    sub = flags[flags["token"] == token]
    groups = {}
    for col in sub["column"]:
        e = env_token(col)
        if is_aggregate_env(e):
            continue
        key = env_key(e, group_type)
        if key not in foldmap:
            continue
        groups.setdefault(key, []).append(col)
    if len(groups) < 2:
        return []
    folds = sorted(set(foldmap[g] for g in groups),
                   key=lambda x: int(x) if str(x).isdigit() else str(x))
    tasks = []
    for f in folds:
        test_groups = sorted([g for g in groups if foldmap[g] == f])
        train_groups = sorted([g for g in groups if foldmap[g] != f])
        test_cols = [c for g in test_groups for c in groups[g]]
        train_cols = [c for g in train_groups for c in groups[g]]
        if not test_cols or not train_cols:
            continue
        tasks.append({"fold": f, "train_cols": train_cols,
                      "test_cols": test_cols,
                      "train_groups": train_groups,
                      "test_groups": test_groups})
    return tasks


def inner_choice(model, X, y, tr_idx, cfg, seed):
    grid = cfg["hypergrid"][model]
    if len(grid) == 1:
        return grid[0], np.nan, 0.0
    rng = np.random.RandomState(seed)
    perm = tr_idx.copy()
    rng.shuffle(perm)
    n_val = max(int(cfg["min_inner_val"]),
                int(round(len(perm) * float(cfg["inner_fraction"]))))
    if len(perm) - n_val < int(cfg["min_inner_train"]):
        n_val = max(int(cfg["min_inner_val"]),
                    len(perm) - int(cfg["min_inner_train"]))
    in_val, in_tr = perm[:n_val], perm[n_val:]
    if len(in_tr) < int(cfg["min_inner_train"]) or len(in_val) < int(cfg["min_inner_val"]):
        return grid[0], np.nan, 0.0
    best_hp, best_score, spent = grid[0], -np.inf, 0.0
    for hp in grid:
        t0 = time.time()
        mdl = get_model(model, hp=hp, dl=True)
        mdl.fit(X[in_tr], y[in_tr])
        pred = mdl.predict(X[in_val])
        score = pearson(y[in_val], pred)
        spent += time.time() - t0
        if np.isfinite(score) and score > best_score:
            best_hp, best_score = hp, score
        elif not np.isfinite(best_score):
            best_hp = hp
    return best_hp, best_score, spent


def write_rows(path, rows, cols):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        import csv
        w = csv.DictWriter(fh, fieldnames=cols, delimiter="\t",
                           extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)


def run_panel(panel, cfg, args):
    core, keys, folds, n_ovr = load_package(panel)
    X = np.asarray(core, dtype=np.float32)
    cols = pick_columns(panel, k=int(cfg["topk"]))
    if args.max_columns > 0:
        cols = cols[:args.max_columns]
    schemes = args.schemes.split(",") if args.schemes else cfg["schemes"]
    models = cfg["models"]
    rows, skips, failures = [], [], []
    print("[%s] core=%s materials=%d fold_overrides=%d columns=%d schemes=%s" %
          (panel, X.shape, len(keys), n_ovr, len(cols), ",".join(schemes)),
          flush=True)

    for col in cols:
        token = col.split("|")[0].strip()
        y = read_pheno_col(panel, col, keys)
        for scheme in schemes:
            if scheme in ("fold_random", "fold_grouped"):
                fr = folds.loc[keys, scheme].astype(str).values
                fold_values = sorted(set(fr.tolist()),
                                     key=lambda x: int(x) if str(x).isdigit() else str(x))
                if args.max_folds > 0:
                    fold_values = fold_values[:args.max_folds]
                for f in fold_values:
                    te = (fr == str(f))
                    tr = (~te) & (~np.isnan(y))
                    te = te & (~np.isnan(y))
                    if tr.sum() < int(cfg["min_train"]) or te.sum() < int(cfg["min_test"]):
                        skips.append({"panel": panel, "column": col,
                                      "fold_scheme": scheme, "fold": f,
                                      "reason": "train_or_test_too_small",
                                      "n_train": int(tr.sum()), "n_test": int(te.sum())})
                        continue
                    tr_idx = np.flatnonzero(tr)
                    seed = stable_int(panel, col, scheme, f)
                    for model in models:
                        try:
                            hp, inner_score, inner_seconds = inner_choice(
                                model, X, y, tr_idx, cfg, seed)
                            t0 = time.time()
                            mdl = get_model(model, hp=hp, dl=True)
                            mdl.fit(X[tr], y[tr])
                            t1 = time.time()
                            pred = mdl.predict(X[te])
                            t2 = time.time()
                            met = metrics_full(y[te], pred)
                            row = {"panel": panel, "column": col,
                                   "trait_token": token, "model": model,
                                   "fold_scheme": scheme, "fold": str(f),
                                   "n_train": int(tr.sum()),
                                   "hyperparams": json.dumps(hp, sort_keys=True),
                                   "inner_score": inner_score,
                                   "seconds_total": inner_seconds + (t2 - t0),
                                   "seconds_final": (t1 - t0) + (t2 - t1),
                                   "notes": "P1-A inner-split selection"}
                            row.update(met)
                            rows.append(row)
                            print("  %-22s %-28s %-10s %-13s fold=%s r=%.4f (%.1fs)" %
                                  (panel, col[:28], model, scheme, f,
                                   row["r"], row["seconds_total"]), flush=True)
                        except Exception as exc:
                            failures.append({"panel": panel, "column": col,
                                             "fold_scheme": scheme, "fold": f,
                                             "model": model, "error": str(exc)})
                            print("  FAIL %s %s %s fold=%s: %s" %
                                  (panel, model, scheme, f, exc), flush=True)
            elif scheme == "fold_env":
                tasks = build_env_tasks(panel, token)
                if not tasks:
                    skips.append({"panel": panel, "column": col,
                                  "fold_scheme": scheme, "fold": "NA",
                                  "reason": "no_applicable_env_groups",
                                  "n_train": 0, "n_test": 0})
                    continue
                if args.max_folds > 0:
                    tasks = tasks[:args.max_folds]
                for task in tasks:
                    all_cols = list(dict.fromkeys(task["train_cols"]
                                                  + task["test_cols"]))
                    train_pos = [all_cols.index(c) for c in task["train_cols"]]
                    test_pos = [all_cols.index(c) for c in task["test_cols"]]
                    M = read_pheno_matrix(panel, all_cols, keys)
                    with np.errstate(all="ignore"):
                        y_train = np.nanmean(M[:, train_pos], axis=1)
                        y_test = np.nanmean(M[:, test_pos], axis=1)
                    tr = ~np.isnan(y_train)
                    te = ~np.isnan(y_test)
                    if tr.sum() < int(cfg["min_train"]) or te.sum() < int(cfg["min_test"]):
                        skips.append({"panel": panel, "column": col,
                                      "fold_scheme": scheme, "fold": task["fold"],
                                      "reason": "train_or_test_too_small",
                                      "n_train": int(tr.sum()), "n_test": int(te.sum())})
                        continue
                    tr_idx = np.flatnonzero(tr)
                    seed = stable_int(panel, col, scheme, task["fold"])
                    for model in models:
                        try:
                            hp, inner_score, inner_seconds = inner_choice(
                                model, X, y_train, tr_idx, cfg, seed)
                            t0 = time.time()
                            mdl = get_model(model, hp=hp, dl=True)
                            mdl.fit(X[tr], y_train[tr])
                            t1 = time.time()
                            pred = mdl.predict(X[te])
                            t2 = time.time()
                            met = metrics_full(y_test[te], pred)
                            row = {"panel": panel,
                                   "column": token + "|env_fold|" + str(task["fold"]),
                                   "trait_token": token, "model": model,
                                   "fold_scheme": scheme, "fold": str(task["fold"]),
                                   "n_train": int(tr.sum()),
                                   "hyperparams": json.dumps(hp, sort_keys=True),
                                   "inner_score": inner_score,
                                   "seconds_total": inner_seconds + (t2 - t0),
                                   "seconds_final": (t1 - t0) + (t2 - t1),
                                   "notes": "test_groups=%s;train_groups=%s;train_cols=%d;test_cols=%d" %
                                            (",".join(task["test_groups"]),
                                             ",".join(task["train_groups"][:5]),
                                             len(task["train_cols"]),
                                             len(task["test_cols"]))}
                            row.update(met)
                            rows.append(row)
                            print("  %-22s %-28s %-10s %-13s fold=%s r=%.4f (%.1fs)" %
                                  (panel, col[:28], model, scheme, task["fold"],
                                   row["r"], row["seconds_total"]), flush=True)
                        except Exception as exc:
                            failures.append({"panel": panel, "column": col,
                                             "fold_scheme": scheme,
                                             "fold": task["fold"],
                                             "model": model, "error": str(exc)})
                            print("  FAIL %s %s %s fold=%s: %s" %
                                  (panel, model, scheme, task["fold"], exc),
                                  flush=True)
            else:
                raise ValueError("unknown fold scheme: %s" % scheme)
    write_rows(OUT / ("p1_pilot_long_%s_%s.tsv" % (args.out_tag, panel)),
               rows, ACC_COLS)
    return rows, skips, failures


def write_summary(all_rows, cfg, tag):
    df = pd.DataFrame(all_rows)
    freeze = []
    budget = []
    for model in cfg["models"]:
        sub = df[df["model"] == model].copy()
        if sub.empty:
            continue
        sub["r_num"] = pd.to_numeric(sub["r"], errors="coerce")
        sub["rmse_num"] = pd.to_numeric(sub["rmse"], errors="coerce")
        sub["rho_num"] = pd.to_numeric(sub["spearman"], errors="coerce")
        hp_scores = (sub.groupby("hyperparams")
                       .agg(n=("r", "size"), mean_r=("r_num", "mean"),
                            mean_rmse=("rmse_num", "mean"),
                            mean_rho=("rho_num", "mean"))
                       .reset_index()
                       .sort_values(["mean_r", "mean_rmse"],
                                    ascending=[False, True]))
        best = hp_scores.iloc[0]
        freeze.append({"model": model,
                       "best_hyperparams": best["hyperparams"],
                       "n_outer_tasks": int(best["n"]),
                       "mean_r": float(best["mean_r"]),
                       "mean_rmse": float(best["mean_rmse"]),
                       "mean_spearman": float(best["mean_rho"]),
                       "notes": "selected by outer mean r across P1-A tasks"})
        sec = pd.to_numeric(sub["seconds_final"], errors="coerce").dropna()
        mean_sec = float(sec.mean()) if len(sec) else float("nan")
        p50 = float(sec.median()) if len(sec) else float("nan")
        p95 = float(sec.quantile(0.95)) if len(sec) else float("nan")
        budget.append({"model": model, "n_tasks_observed": len(sec),
                       "mean_final_seconds": mean_sec,
                       "p50_final_seconds": p50,
                       "p95_final_seconds": p95,
                       "estimated_p2_hours": mean_sec * int(cfg.get("representative_main_tasks_per_model", cfg.get("p2_tasks_per_model", 2406))) / 3600.0,
                       "notes": "P2 uses frozen hyperparams; inner-grid time excluded"})
    write_rows(DOCS / "m2_p1_freeze.tsv", freeze,
               ["model", "best_hyperparams", "n_outer_tasks", "mean_r",
                "mean_rmse", "mean_spearman", "notes"])
    write_rows(DOCS / "m2_p1_runtime_budget.tsv", budget,
               ["model", "n_tasks_observed", "mean_final_seconds",
                "p50_final_seconds", "p95_final_seconds",
                "estimated_p2_hours", "notes"])
    (LOGS / ("m2_p1_summary_%s.json" % tag)).write_text(
        json.dumps({"rows": len(all_rows), "models": len(cfg["models"]),
                    "freeze_rows": len(freeze), "budget_rows": len(budget)},
                   indent=1) + "\n", encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/m2_p1_pilot.json")
    ap.add_argument("--panels", default="")
    ap.add_argument("--max-columns", type=int, default=0)
    ap.add_argument("--schemes", default="")
    ap.add_argument("--max-folds", type=int, default=0)
    ap.add_argument("--out-tag", default="full")
    ap.add_argument("--write-summary", action="store_true")
    args = ap.parse_args()

    cfg = json.loads((B / args.config).read_text(encoding="utf-8"))
    panels = args.panels.split(",") if args.panels else cfg["packages"]
    hashes = write_code_hashes(args.out_tag)
    print("P1_A_START stage=%s panels=%s code_hashes=%s" %
          (cfg["stage"], ",".join(panels), json.dumps(hashes, sort_keys=True)),
          flush=True)
    warm_torch()

    all_rows, all_skips, all_failures = [], [], []
    for panel in panels:
        rows, skips, failures = run_panel(panel, cfg, args)
        all_rows.extend(rows)
        all_skips.extend(skips)
        all_failures.extend(failures)
        print("PANEL_DONE %s rows=%d skips=%d failures=%d" %
              (panel, len(rows), len(skips), len(failures)), flush=True)

    write_rows(OUT / ("p1_pilot_skips_%s.tsv" % args.out_tag), all_skips,
               ["panel", "column", "fold_scheme", "fold", "reason",
                "n_train", "n_test"])
    write_rows(OUT / ("p1_pilot_failures_%s.tsv" % args.out_tag), all_failures,
               ["panel", "column", "fold_scheme", "fold", "model", "error"])
    if args.write_summary:
        write_summary(all_rows, cfg, args.out_tag)
    print("P1_A_DONE rows=%d skips=%d failures=%d tag=%s" %
          (len(all_rows), len(all_skips), len(all_failures), args.out_tag),
          flush=True)


if __name__ == "__main__":
    main()
