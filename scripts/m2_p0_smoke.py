# -*- coding: utf-8 -*-
"""M2 P0 smoke runner: 2 small packages x top phenotype column x 6 models.

Follows D7 v5: rrBLUP / RKHS / RF / LightGBM on CPU; DNNGP / MeNet on GPU
(enabled with --dl once torch is installed). Writes results in the
m2_accuracy_long schema and model dirs per the D7 2b serialization contract.

Duplicated-row fold overrides (m2_fold_groups.tsv) are applied here for every
package regardless of whether it has any, so the logic is exercised from day 1.
"""
import argparse
import gzip
import hashlib
import json
import os
import sys
import time

import numpy as np
import pandas as pd

B = str(Path(__file__).resolve().parents[1])
G = os.path.join(B, "gsready")
Q = os.path.join(B, "docs", "query_layer")
OUT = os.path.join(B, "results", "m2")
MODELS = os.path.join(B, "models")
os.makedirs(OUT, exist_ok=True)
SEED = 20261106
ACC_COLS = ["panel", "column", "trait_token", "model", "fold_scheme", "fold",
            "n_train", "n_eff", "r", "rmse", "slope", "r2", "baseline_rmse",
            "seconds", "notes"]

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from m2_models import get_model  # noqa: E402  (fit/predict/save/load contract)


def sha_keys(keys):
    h = hashlib.sha256("\n".join(sorted(keys)).encode()).hexdigest()
    return h[:16]


def core_matrix_path(gsdir):
    """Path of the model-input matrix, or None.

    The pool moved to float32 with NaN for "not observed" on 2026-11-17; the int8
    spelling stays accepted so archived copies and older checkouts still load.
    """
    for name in ("geno_core_f32.npy", "geno_core_int8.npy"):
        p = os.path.join(gsdir, name)
        if os.path.exists(p):
            return p
    return None


def load_package(panel):
    d = os.path.join(G, panel + "_v1")
    _cp = core_matrix_path(os.path.join(d, "gs_core"))
    if _cp is None:
        raise FileNotFoundError("no gs_core matrix in %s" % os.path.join(d, "gs_core"))
    core = np.load(_cp, mmap_mode="r")
    with open(os.path.join(d, "gs_core", "train_order.txt"), encoding="utf-8") as f:
        keys = [x.strip() for x in f if x.strip()]
    folds = pd.read_csv(os.path.join(d, "folds.tsv"), sep="\t", dtype=str).set_index("material_key")
    # duplicated-group fold overrides (D7 2b / D5 leak control)
    fg = os.path.join(B, "docs", "m2_fold_groups.tsv")
    n_override = 0
    if os.path.exists(fg):
        grp = pd.read_csv(fg, sep="\t", dtype=str)
        grp = grp[grp["panel"] == panel]
        for r in grp.itertuples():
            if r.material_key in folds.index and folds.at[r.material_key, "fold_random"] != r.fold_random_groupsafe:
                folds.at[r.material_key, "fold_random"] = r.fold_random_groupsafe
                n_override += 1
            if "fold_grouped" in folds.columns and r.material_key in folds.index \
                    and folds.at[r.material_key, "fold_grouped"] != r.fold_grouped_groupsafe:
                folds.at[r.material_key, "fold_grouped"] = r.fold_grouped_groupsafe
                n_override += 1
    return core, keys, folds, n_override


def pick_columns(panel, k=1):
    """D7 v6 representative-column rule: one column per trait_token, scored by
    n_nonmissing x sd with a bonus for across-environment aggregates
    (BLUP/BLUE preferred over single-env means). P0 lesson: n_nonmissing alone
    picks flattened low-information columns."""
    ff = pd.read_csv(os.path.join(G, panel + "_v1", "pheno_column_flags.tsv"),
                     sep="\t", dtype=str)
    ff = ff[ff["status"] == "usable"].copy()
    ff["n"] = pd.to_numeric(ff["n_nonmissing"])
    ff["sd"] = pd.to_numeric(ff["sd"]).fillna(0)
    ff["token"] = ff["column"].str.split("|").str[0].str.strip()
    ff["bonus"] = ff["column"].str.contains("across|BLUP|BLUE", case=False).astype(float)
    ff["score"] = ff["n"] * ff["sd"] * (1.0 + 0.2 * ff["bonus"])
    picked = (ff.sort_values("score", ascending=False)
                .groupby("token", sort=False).head(1)
                .sort_values("score", ascending=False).head(k))
    return list(picked["column"])


def read_pheno_col(panel, col, keys):
    for cand in ("pheno_wide.tsv", "pheno_wide.tsv.gz"):
        f = os.path.join(G, panel + "_v1", cand)
        if os.path.exists(f):
            break
    op = gzip.open if f.endswith(".gz") else open
    with op(f, "rt", encoding="utf-8") as fh:
        hdr = fh.readline().rstrip("\n").split("\t")
        ci = hdr.index(col)
        ki = hdr.index("material_key")
        vals = {}
        for ln in fh:
            p = ln.rstrip("\n").split("\t")
            vals[p[ki]] = p[ci]
    y = np.array([np.nan if vals.get(k, "NA") in ("NA", "") else float(vals[k])
                  for k in keys])
    return y


def metrics(y_true, y_pred):
    ok = ~(np.isnan(y_true) | np.isnan(y_pred))
    yt, yp = y_true[ok], y_pred[ok]
    n = len(yt)
    if n < 5 or np.std(yt) == 0 or np.std(yp) == 0:
        return n, np.nan, np.nan, np.nan, np.nan, np.nan
    r = float(np.corrcoef(yt, yp)[0, 1])
    rmse = float(np.sqrt(np.mean((yt - yp) ** 2)))
    slope = float(np.polyfit(yp, yt, 1)[0])
    ss_res = np.sum((yt - yp) ** 2)
    ss_tot = np.sum((yt - np.mean(yt)) ** 2)
    r2 = float(1 - ss_res / ss_tot) if ss_tot > 0 else np.nan
    base = float(np.sqrt(np.mean((yt - np.mean(yt)) ** 2)))
    return n, r, rmse, slope, r2, base


def run(panel, model_names, topk, dl=False):
    core, keys, folds, n_ovr = load_package(panel)
    print("[%s] core=%s materials=%d fold_overrides=%d" % (panel, core.shape, len(keys), n_ovr))
    X = np.asarray(core, dtype=np.float32)
    stamp = time.strftime("%Y-%m-%d")
    acc_rows, model_dirs = [], []
    for col in pick_columns(panel, topk):
        y = read_pheno_col(panel, col, keys)
        tok = col.split("|")[0].strip()
        # Keep raw token in results; use a path-safe token as one directory component.
        tok_safe = "".join(c if c.isascii() and (c.isalnum() or c in "._-") else "_" for c in tok).strip("_") or "trait"
        for scheme in ("fold_random", "fold_grouped"):
            kmax = int(folds[scheme].max()) + 1
            # CRITICAL: align folds to matrix rows BY material_key, never by
            # row order -- folds.tsv row order != train_order.txt order
            # (table_join_contract; P0 audit finding 2026-11-06)
            fr = folds.loc[keys, scheme].astype(str).values
            preds = {m: np.full(len(keys), np.nan) for m in model_names}
            times = {m: 0.0 for m in model_names}
            fold_pred = {m: {} for m in model_names}
            for k in range(kmax):
                te = (fr == str(k))
                tr = ~te & ~np.isnan(y)
                te = te & ~np.isnan(y)
                if tr.sum() < 20 or te.sum() < 5:
                    continue
                for m in model_names:
                    t0 = time.time()
                    try:
                        mdl = get_model(m, seed=SEED, dl=dl)
                        mdl.fit(X[tr], y[tr])
                        preds[m][te] = mdl.predict(X[te])
                        fold_pred[m][k] = (y[te].copy(), preds[m][te].copy(),
                                           int(tr.sum()))
                        times[m] += time.time() - t0
                    except NotImplementedError as e:
                        print("  SKIP %s: %s" % (m, e))
                    except Exception as e:
                        print("  FAIL %s fold%d: %s" % (m, k, e))
            for m in list(preds):
                if np.isnan(preds[m]).all():
                    continue
                # per-fold rows (audit reconciles against these)
                for k, (yt_, yp_, ntr_) in fold_pred[m].items():
                    n_eff, r, rmse, slope, r2, base = metrics(yt_, yp_)
                    acc_rows.append(dict(panel=panel, column=col, trait_token=tok,
                                         model=m, fold_scheme=scheme, fold=str(k),
                                         n_train=int(ntr_), n_eff=n_eff, r=r,
                                         rmse=rmse, slope=slope, r2=r2,
                                         baseline_rmse=base, seconds=0.0, notes=""))
                # pooled row
                n_eff, r, rmse, slope, r2, base = metrics(y[~np.isnan(y)], preds[m][~np.isnan(y)])
                acc_rows.append(dict(panel=panel, column=col, trait_token=tok, model=m,
                                     fold_scheme=scheme, fold="agg", n_train=int((~np.isnan(y)).sum()),
                                     n_eff=n_eff, r=r, rmse=rmse, slope=slope, r2=r2,
                                     baseline_rmse=base, seconds=round(times[m], 1),
                                     notes=""))
                print("  %-22s %-28s %-10s %-8s r=%.4f rmse=%.4f (%.1fs)"
                      % (panel, col[:28], m, scheme, r, rmse, times[m]))
                # serialization contract (D7 2b)
                try:
                    mdl = get_model(m, seed=SEED, dl=dl)
                    mdl.fit(X[~np.isnan(y)], y[~np.isnan(y)])  # full-data refit (D7:上线模型全量重训)
                    kh = sha_keys(keys)
                    mdir = os.path.join(MODELS, panel, tok_safe, kh, m)
                    core_markers = [x.strip() for x in open(
                        os.path.join(G, panel + "_v1", "gs_core", "markers_gs_core.tsv"),
                        encoding="utf-8") if x.strip()]
                    mdl.save(mdir, marker_list=core_markers,
                             y_mean=float(np.nanmean(y)), y_std=float(np.nanstd(y)))
                    model_dirs.append(mdir)
                except NotImplementedError:
                    pass
                except Exception as e:
                    print("  SAVE-FAIL %s: %s" % (m, e))
    tag = "-".join(model_names)[:40].replace("/", "")
    out = os.path.join(OUT, "p0_%s_%s_%s.tsv" % (panel, tag, stamp))
    pd.DataFrame(acc_rows).to_csv(out, sep="\t", index=False)
    print("WROTE", out, "rows=%d model_dirs=%d" % (len(acc_rows), len(model_dirs)))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--panels", default="OV-J1,T3_TCAP90K_HWWAMP")
    ap.add_argument("--models", default="rrblup,rkhs,rf,lightgbm")
    ap.add_argument("--topk", type=int, default=1)
    ap.add_argument("--dl", action="store_true")
    a = ap.parse_args()
    for panel in a.panels.split(","):
        run(panel, a.models.split(","), a.topk, a.dl)
