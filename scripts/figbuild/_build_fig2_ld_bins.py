"""从 work/_ld_acc/*.tsv 汇总图 2c2 的 LD 分箱数据（确定性、可重算）。"""
import csv, glob, os
import numpy as np

ROOT = str(Path(__file__).resolve().parents[2])
SRC = os.path.join(ROOT, "work/_ld_acc")
DST = os.path.join(ROOT, "work/_figbuild/data/fig2_ld_bins.tsv")

edges = [0.0, 0.1, 0.3, 0.5, 0.7, 0.9, 1.0]
ex, ld = [], []
files = sorted(glob.glob(os.path.join(SRC, "*.tsv")))
for p in files:
    with open(p) as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            try:
                e, x = float(r["exact"]), float(r["ld_max"])
            except Exception:
                continue
            if np.isfinite(e) and np.isfinite(x):
                ex.append(e); ld.append(x)
ex, ld = np.array(ex), np.array(ld)
rows = []
for lo, hi in zip(edges[:-1], edges[1:]):
    k = (ld >= lo) & (ld < hi if hi < 1.0 else ld <= hi)
    v = ex[k]
    if not v.size:
        continue
    q25, med, q75 = np.percentile(v, [25, 50, 75])
    rows.append(dict(
        bin_lo="%.2f" % lo, bin_hi="%.2f" % hi, bin_center="%.3f" % ((lo + hi) / 2),
        n_markers=str(int(v.size)), mean_exact="%.4f" % v.mean(),
        median_exact="%.4f" % med, q25="%.4f" % q25, q75="%.4f" % q75))
with open(DST, "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0]), delimiter="\t")
    w.writeheader(); w.writerows(rows)
print("wrote", DST, "panels", len(files), "markers", len(ex))
for r in rows:
    print(" ", r["bin_lo"], r["bin_hi"], r["n_markers"], r["mean_exact"], r["median_exact"])
