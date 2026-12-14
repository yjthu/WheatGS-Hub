# -*- coding: utf-8 -*-
"""Post-process the deposited-score run: per-fold h2, panel-d summary, panel-b QC stats."""
import csv, json, os, sys, time
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from m2_p1_models import get_model                      # noqa: E402

SRC = str(Path(__file__).resolve().parents[1] / "data_public/fig7_v4")
OUTD = str(Path(__file__).resolve().parents[1] / "docs/fig7_v4_20261210")

# ---- rebuild the deposited matrix exactly as the run did
rows, names = [], None
with open(os.path.join(SRC, "data/geno.csv"), encoding="utf-8") as fh:
    head = fh.readline().rstrip("\n").split(",")
    names = [h.strip('"') for h in head[1:]]
    for line in fh:
        p = line.rstrip("\n").split(",")
        rows.append([float(x) for x in p[1:]])
G = np.array(rows, dtype=np.float32)
print("matrix %d x %d" % G.shape, flush=True)

P = np.load(os.path.join(SRC, "prepared/pheno_f32.npy"))
cols = [l.split("\t")[1] for l in open(os.path.join(SRC, "prepared/pheno_cols.tsv"), encoding="utf-8").read().splitlines()[1:]]
perm = np.random.default_rng(42).permutation(G.shape[0])
n_test = int(round(0.2 * len(perm)))
test_idx = np.sort(perm[:n_test]); train_idx = np.sort(perm[n_test:])
fmap = dict(zip(train_idx, np.random.default_rng(42).permutation(len(train_idx)) % 5))

# ---- per-fold REML h2 (RR-BLUP), D1
h2rows = []
for j, env in enumerate(cols):
    y = P[:, j]
    ytr = np.array([i for i in train_idx if np.isfinite(y[i])])
    for f in range(5):
        tr = np.array([i for i in ytr if fmap[i] != f])
        m = get_model("rrblup", {}, dl=False); m.fit(G[tr], y[tr])
        h2rows.append(dict(dataset="D1", column=env, fold=f, h2=float(m.h2_reml)))
        print("  %s fold %d h2 %.4f" % (env, f, m.h2_reml), flush=True)

# keep the existing D2 rows
old = list(csv.DictReader(open(os.path.join(OUTD, "fig7v4_h2_folds.tsv"), encoding="utf-8"), delimiter="\t"))
d2rows = [r for r in old if r["dataset"] == "D2"]
with open(os.path.join(OUTD, "fig7v4_h2_folds.tsv"), "w", encoding="utf-8", newline="") as fh:
    fh.write("dataset\tcolumn\tfold\th2\n")
    for r in h2rows + d2rows:
        fh.write("%s\t%s\t%s\t%.6f\n" % (r["dataset"], r["column"], r["fold"], float(r["h2"])))
print("h2 written:", len(h2rows), "D1 rows +", len(d2rows), "D2 rows")

# ---- panel-d summary from the deposited run
fam = {"rrblup": "rrblup", "rkhs": "rkhs", "rf": "rf", "lightgbm": "lightgbm",
       "menet": "menet", "dnngp": "dnngp"}
run = list(csv.DictReader(open(os.path.join(OUTD, "fig7v9_deposited_all.tsv"), encoding="utf-8"), delimiter="\t"))
med = {}
for r in h2rows:
    med.setdefault(r["column"], []).append(float(r["h2"]))
out = []
for r in run:
    out.append(dict(dataset="D1", env=r["env"], trait="yield", model=r["family"],
                    cv_r=r["cv_r"], test_r=r["test_r"], cv_sd=r["cv_sd"],
                    h2=("%.6f" % (sum(med[r["env"]]) / len(med[r["env"]]))) if r["family"] == "rrblup" else ""))
with open(os.path.join(OUTD, "fig7v4_d1_summary.tsv"), "w", encoding="utf-8", newline="") as fh:
    keys = ["dataset", "env", "trait", "model", "cv_r", "test_r", "cv_sd", "h2"]
    fh.write("\t".join(keys) + "\n")
    for r in out:
        fh.write("\t".join(str(r[k]) for k in keys) + "\n")
print("d1 summary written", len(out), "cells")

# ---- panel-b stats
minus = (G == -1).mean(axis=1)
mean_score = G.mean(axis=0)
json.dump(dict(sample_missing=[float(v) for v in minus],
               maf=[float(v) for v in mean_score],
               n_samples=int(G.shape[0]), n_markers=int(G.shape[1]),
               note="per-sample share of cells carrying the minus-one code; per-marker mean deposited score"),
          open(os.path.join(OUTD, "fig7v4_qc_stats.json"), "w"), indent=1)
print("qc stats written")
print("ALL DONE")
