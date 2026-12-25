# -*- coding: utf-8 -*-
"""Panel-b inputs: D1 deposited scores (minus-one share per sample, mean score per marker)
and D2 as prepared (missing per sample, MAF per marker)."""
import json, os
import numpy as np

SRC = str(Path(__file__).resolve().parents[1] / "data_public/fig7_v4")
OUTD = str(Path(__file__).resolve().parents[1] / "docs/fig7_v4_20261210")

rows = []
with open(os.path.join(SRC, "data/geno.csv"), encoding="utf-8") as fh:
    fh.readline()
    for line in fh:
        p = line.rstrip("\n").split(",")
        rows.append([float(x) for x in p[1:]])
G1 = np.array(rows, dtype=np.float32)
G2 = np.load(os.path.join(SRC, "kasib/prepared/geno_f32.npy"))

p2 = np.nanmean(G2, axis=0) / 2.0          # 0/1/2 dosage -> allele frequency
maf2 = np.minimum(p2, 1 - p2)

out = {
    "D1": dict(sample_missing=[float(v) for v in (G1 == -1).mean(axis=1)],
               maf=[float(v) for v in G1.mean(axis=0)],
               n_samples=int(G1.shape[0]), n_markers=int(G1.shape[1]),
               basis="per-sample share of cells carrying the minus-one code; per-marker mean deposited score"),
    "D2": dict(sample_missing=[float(v) for v in np.isnan(G2).mean(axis=1)],
               maf=[float(v) for v in maf2],
               n_samples=int(G2.shape[0]), n_markers=int(G2.shape[1]),
               basis="per-sample missing calls; per-marker minor-allele frequency"),
}
json.dump(out, open(os.path.join(OUTD, "fig7v4_qc_stats.json"), "w"), indent=1)
print("qc json written | D1 %d markers, D2 %d" % (G1.shape[1], G2.shape[1]))
