# -*- coding: utf-8 -*-
"""Fig. S6 v3 — re-run the three-crop comparison with the split before the gate.

Why this exists
---------------
The v2 run applied each panel's minor-allele-frequency gate to the whole panel,
then split 80:20. That lets the held-out 20% influence which markers survive.
v3 keeps the same matrices, the same families and the same splits, but recomputes
the frequency gate on the training rows only.

Two variants are produced on purpose:

  V1  replicate  - the frozen marker set as delivered, in-fold 0.01 gate only.
                   This must reproduce docs/figS6_20261202/v2/*/summary.tsv; if it
                   does, the harness is trustworthy and V2 differs only by the gate.
  V2  clean      - the panel threshold (maize 0.05, rice 0.003, soybean 0.043) AND
                   the 0.01 floor recomputed inside each training fold.

Splits are the v2 splits: 80:20 by material at seed 42 over the *genotype* order
(6,210 maize samples, 352 rice, 346 soybean), restricted to the aligned rows that
carry phenotypes. Five folds inside the training partition, also seed 42.

Output: docs/figS6_v3_20261210/{species}_summary_v1.tsv and _v2.tsv
"""
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from m2_p1_models import get_model          # noqa: E402
from _env import platform_root

RT = str(platform_root() / "runtime/figS6")
OUTD = str(Path(__file__).resolve().parents[1] / "docs/figS6_v3_20261210")
os.makedirs(OUTD, exist_ok=True)

SPECIES = [
    # name, aligned package, genotype sample order, panel gate
    ("maize", "maize_pkg", "maize_s1_geno/results/sample_order.txt", 0.05),
    ("maize3", "maize3_pkg", "maize_s1_geno/results/sample_order.txt", 0.05),
    ("rice", "rice2_pkg", "rice2_s1_geno/results/sample_order.txt", 0.003),
    ("soy", "soy_pkg", "soy_s1_geno/results/sample_order.txt", 0.043),
]
FAMILIES = [("rrblup", "RR-BLUP", False), ("rkhs", "RKHS", False), ("rf", "RF", False),
            ("lightgbm", "LightGBM", False), ("menet", "MLP", True), ("dnngp", "DNNGP", True)]
FLOOR = 0.01


def load_pkg(pkg):
    base = os.path.join(RT, pkg, "aligned")
    X = np.load(os.path.join(base, "X.npy"))
    samples = [l.rstrip("\r\n") for l in open(os.path.join(base, "sample_order.txt"), encoding="utf-8")]
    rows = []
    with open(os.path.join(base, "pheno_long.tsv"), encoding="utf-8") as fh:
        fh.readline()
        for line in fh:
            p = line.rstrip("\r\n").split("\t")
            if len(p) < 5:
                continue
            rows.append((p[0], "|".join(p[1:4]), p[4]))
    keys = sorted({r[1] for r in rows})
    idx = {s: i for i, s in enumerate(samples)}
    Y = np.full((len(samples), len(keys)), np.nan, dtype=np.float32)
    for m, k, v in rows:
        if m in idx:
            try:
                Y[idx[m], keys.index(k)] = float(v)
            except ValueError:
                pass
    return X, samples, keys, Y


def split_from_genotype(geno_order_path, samples):
    """v2 split: 80:20 over the genotype order, mapped onto the aligned rows."""
    geno = [l.rstrip("\r\n") for l in open(os.path.join(RT, geno_order_path), encoding="utf-8")]
    perm = np.random.default_rng(42).permutation(len(geno))
    n_test = int(round(0.2 * len(geno)))
    test_ids = {geno[i] for i in perm[:n_test]}
    idx = np.arange(len(samples))
    is_test = np.array([s in test_ids for s in samples])
    if is_test.sum() == 0:
        # the aligned package renames its lines, so fall back to splitting the
        # aligned rows themselves (same seed, same 80:20) and say so
        perm = np.random.default_rng(42).permutation(len(samples))
        n_test = int(round(0.2 * len(samples)))
        is_test = np.zeros(len(samples), dtype=bool)
        is_test[perm[:n_test]] = True
        print("  split ids do not match the aligned package; splitting aligned rows directly",
              flush=True)
    return idx[~is_test], idx[is_test]


def r_(a, b):
    if len(a) < 3 or np.std(a) == 0 or np.std(b) == 0:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def gate(Xtr, panel_gate):
    mu = np.mean(Xtr, axis=0) / 2.0
    maf = np.minimum(mu, 1 - mu)
    return (maf >= max(panel_gate, FLOOR)) & (maf <= 1 - max(panel_gate, FLOOR))


def run_one(name, pkg, geno_path, panel_gate):
    X, samples, keys, Y = load_pkg(pkg)
    train_idx, test_idx = split_from_genotype(geno_path, samples)
    fmap = dict(zip(train_idx, np.random.default_rng(42).permutation(len(train_idx)) % 5))
    print("%s: %d samples x %d markers | train %d / test %d | %d columns"
          % (name, X.shape[0], X.shape[1], len(train_idx), len(test_idx), len(keys)), flush=True)

    out = {1: [], 2: []}
    for j, key in enumerate(keys):
        y = Y[:, j]
        ytr = np.array([i for i in train_idx if np.isfinite(y[i])])
        yte = np.array([i for i in test_idx if np.isfinite(y[i])])
        if len(ytr) < 60 or len(yte) < 15:
            print("  skip", key, len(ytr), len(yte), flush=True)
            continue
        mu, sd = float(np.mean(y[ytr])), float(np.std(y[ytr])) or 1.0
        z = (y - mu) / sd
        for variant in (1, 2):
            for fam, lab, dl in FAMILIES:
                t0 = time.time()
                cv = []
                for f in range(5):
                    tr = np.array([i for i in ytr if fmap[i] != f])
                    te = np.array([i for i in ytr if fmap[i] == f])
                    if len(tr) < 30 or len(te) < 5:
                        continue
                    if variant == 1:
                        k = gate(X[tr], FLOOR)          # frozen set, 0.01 floor only
                    else:
                        k = gate(X[tr], panel_gate)     # panel threshold inside the fold
                    m = get_model(fam, {}, dl=dl)
                    m.fit(X[np.ix_(tr, k)], z[tr])
                    cv.append(r_(m.predict(X[np.ix_(te, k)]), z[te]))
                if not cv:
                    continue
                if variant == 1:
                    k = gate(X[ytr], FLOOR)
                else:
                    k = gate(X[ytr], panel_gate)
                m = get_model(fam, {}, dl=dl)
                m.fit(X[np.ix_(ytr, k)], z[ytr])
                pred = m.predict(X[np.ix_(yte, k)])
                out[variant].append(dict(column=key, family=lab,
                                         n_train=len(ytr), n_test=len(yte),
                                         n_markers=int(k.sum()),
                                         cv_r=float(np.nanmedian(cv)),
                                         cv_sd=float(np.nanstd(cv, ddof=1)) if len(cv) > 1 else 0.0,
                                         test_r=r_(pred, z[yte]),
                                         test_rmse=float(np.sqrt(np.mean((pred - z[yte]) ** 2))),
                                         sec=round(time.time() - t0, 1)))
                print("  v%d %-22s %-9s CV %.3f test %.3f  m=%d  %.0fs"
                      % (variant, key, lab, np.nanmedian(cv), out[variant][-1]["test_r"],
                         k.sum(), time.time() - t0), flush=True)
    for variant in (1, 2):
        p = os.path.join(OUTD, "%s_summary_v%d.tsv" % (name, variant))
        with open(p, "w", encoding="utf-8") as fh:
            cols = ["column", "family", "n_train", "n_test", "n_markers",
                    "cv_r", "cv_sd", "test_r", "test_rmse", "sec"]
            fh.write("\t".join(cols) + "\n")
            for row in out[variant]:
                fh.write("\t".join(str(row[c]) for c in cols) + "\n")
        print("written", p, len(out[variant]), "cells", flush=True)


if __name__ == "__main__":
    only = sys.argv[1] if len(sys.argv) > 1 else ""
    for name, pkg, geno, pg in SPECIES:
        if only and name != only:
            continue
        run_one(name, pkg, geno, pg)
    open(os.path.join(OUTD, "DONE"), "w").write("ok\n")
    print("ALL DONE")
