# -*- coding: utf-8 -*-
"""Regenerate figS2_a_gp502.tsv from the source phenotype table.

The source file is a public supplementary table (GP502_phenotype.csv); it is not
redistributed in this repository, so the path is an argument.  The four yield
columns are the whole point: three environment-specific ones and one
cross-environment BLUP, in the same table, under one trait name.

    python scripts/figS2_gp502_extract.py --csv /path/to/GP502_phenotype.csv
"""
import argparse
import csv
import os
import statistics as st

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                   "work/_figbuild/data/figS2_a_gp502.tsv")
COLS = (("YLD-2022", "env"), ("YLD-2023", "env"), ("YLD-2024", "env"),
        ("YLD-BLUPs", "blup"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--out", default=OUT)
    a = ap.parse_args()
    rows = list(csv.reader(open(a.csv, encoding="utf-8-sig", errors="replace")))
    # 该表第 1 行是标题段落，第 2 行才是列名
    head = [h.strip() for h in rows[1]]
    idx = {h: i for i, h in enumerate(head)}
    out = []
    for col, lvl in COLS:
        v = []
        for r in rows[2:]:
            s = (r[idx[col]] or "").strip()
            try:
                v.append(float(s))
            except ValueError:
                pass
        v.sort()
        # median / quartiles: linear interpolation, inclusive method. The old
        # version took the lower order statistic, so an even sample reported a
        # median that was one of the two middle values instead of their mean.
        q = st.quantiles(v, n=4, method="inclusive")
        out.append(dict(column=col, level=lvl, n=len(v),
                        vmin="%.2f" % v[0], q25="%.2f" % q[0],
                        median="%.2f" % st.median(v), q75="%.2f" % q[2],
                        vmax="%.2f" % v[-1], sd="%.3f" % st.stdev(v),
                        cv="%.6f" % (st.stdev(v) / st.mean(v))))
    d = os.path.dirname(a.out)
    if d:
        os.makedirs(d, exist_ok=True)
    with open(a.out, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out[0]), delimiter="\t",
                           lineterminator="\n")
        w.writeheader()
        for r in out:
            w.writerow(r)
    for r in out:
        print("%-10s n=%d median=%s cv=%s" % (r["column"], r["n"], r["median"], r["cv"]))


if __name__ == "__main__":
    main()
