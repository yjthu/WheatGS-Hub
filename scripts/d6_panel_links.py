# -*- coding: utf-8 -*-
"""D6 step 1: cross-panel link layer (markers, lines, genetic distance).

Why this must come first
------------------------
A joint panel is only legitimate if the panels can actually be aligned. Two
constraints decide that:

1. **Marker identity must be by name within one genome version, never by
   base-pair position.** CN_Landrace272 and EU_TG344 deliver `pos` that is not
   cumulative physical bp, so a bp intersection across panels is meaningless.
   Panels also sit on different assemblies (v1.0 / v2.1 / Svevo / Jagger /
   no-coordinate). So every pairwise comparison is gated on the same version.
2. **Genetic distance has to be measured, not assumed.** Two panels can share
   marker names yet represent different gene pools.

Outputs
  docs/d6_panel_links.tsv      one row per panel pair (28 x 27 / 2 = 378)
  docs/d6_panel_summary.tsv     per panel: markers, lines, allele-frequency coding
  logs/d6_panel_links.json      run receipt (versions used, coding detected)
"""
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

B = Path(str(Path(__file__).resolve().parents[1]))
G = B / "gsready"
DOCS = B / "docs"
LOGS = B / "logs"
sys.path.insert(0, str(B / "scripts"))

from m2_p2_main import marker_index_for, p2_panels  # noqa: E402


def load_panel(panel):
    d = G / (panel + "_v1")
    names = pd.read_csv(d / "gs_core" / "markers_gs_core.tsv", sep="\t",
                        usecols=["marker"], dtype=str)["marker"].tolist()
    idx, label, n_total = marker_index_for(panel)
    if idx is not None:
        names = [names[i] for i in idx]
    # 2026-11-17 缺失码统一为 NaN 后，矩阵改成 float32（旧 int8 名留在
    # backup/renamed_20261117/）。优先读新名，旧名只作回退。
    _p32 = d / "gs_core" / "geno_core_f32.npy"
    _p8 = d / "gs_core" / "geno_core_int8.npy"
    X = np.load(_p32 if _p32.exists() else _p8, mmap_mode="r")
    keep = idx if idx is not None else np.arange(len(names))
    coding = "0/1/2"
    freq = np.empty(len(names), dtype=np.float64)
    step = 4096
    for a in range(0, len(keep), step):
        cols = keep[a:a + step]
        block = np.asarray(X[:, cols], dtype=np.float32)
        with np.errstate(all="ignore"):
            _mn = np.nanmin(block) if block.size else np.nan
            if np.isfinite(_mn) and _mn < 0:
                coding = "-1/0/1"
                block = block + 1.0
            # 缺失格是 NaN：按列取 nanmean，全缺失的列自然得到 NaN，下游再掩掉
            freq[a:a + len(cols)] = np.nanmean(block, axis=0) / 2.0
    lines = [ln.strip() for ln in (d / "gs_core" / "train_order.txt").open()
             if ln.strip()]
    return names, freq, lines, coding, label


def main():
    panels = p2_panels()
    ver = {}
    vp = DOCS / "current_genome_versions.tsv"
    if vp.exists():
        v = pd.read_csv(vp, sep="\t", dtype=str)
        col_p = next((c for c in ("panel", "package") if c in v.columns), None)
        col_v = next((c for c in ("genome_version_current", "genome_version",
                                  "version", "assembly") if c in v.columns), None)
        if col_p and col_v:
            ver = dict(zip(v[col_p], v[col_v]))

    data, summary = {}, []
    for p in panels:
        names, freq, lines, coding, label = load_panel(p)
        data[p] = {"names": names, "freq": freq, "lines": set(lines),
                   "marker_set": label, "version": ver.get(p, "unknown")}
        summary.append({"panel": p, "n_markers_modelled": len(names),
                        "n_lines": len(lines), "marker_set": label,
                        "allele_coding": coding,
                        "genome_version": ver.get(p, "unknown")})
        print("LOADED %-30s markers=%-6d lines=%-5d coding=%s version=%s" %
              (p, len(names), len(lines), coding, ver.get(p, "unknown")),
              flush=True)

    rows = []
    for a, b in itertools.combinations(panels, 2):
        da, db = data[a], data[b]
        same_v = da["version"] == db["version"] and da["version"] != "unknown"
        sa, sb = set(da["names"]), set(db["names"])
        common = sa & sb
        n_c = len(common)
        row = {"panel_a": a, "panel_b": b,
               "version_a": da["version"], "version_b": db["version"],
               "same_genome_version": bool(same_v),
               "n_markers_a": len(sa), "n_markers_b": len(sb),
               "n_common_markers": n_c,
               "jaccard_markers": (n_c / len(sa | sb)) if (sa | sb) else np.nan,
               "n_common_lines": len(da["lines"] & db["lines"]),
               "nei_distance": np.nan, "mean_abs_freq_diff": np.nan}
        if n_c >= 100:
            ia = {m: i for i, m in enumerate(da["names"])}
            ib = {m: i for i, m in enumerate(db["names"])}
            ca = np.array([ia[m] for m in common])
            cb = np.array([ib[m] for m in common])
            fa, fb = da["freq"][ca], db["freq"][cb]
            ok = np.isfinite(fa) & np.isfinite(fb)
            fa, fb = fa[ok], fb[ok]
            if fa.size:
                num = float(np.sum(fa * fb))
                den = float(np.sqrt(np.sum(fa ** 2) * np.sum(fb ** 2)))
                if den > 0 and num > 0:
                    row["nei_distance"] = float(-np.log(num / den))
                row["mean_abs_freq_diff"] = float(np.mean(np.abs(fa - fb)))
        rows.append(row)

    links = pd.DataFrame(rows).sort_values(["same_genome_version",
                                            "n_common_markers"],
                                           ascending=[False, False])
    links.to_csv(DOCS / "d6_panel_links.tsv", sep="\t", index=False)
    pd.DataFrame(summary).to_csv(DOCS / "d6_panel_summary.tsv", sep="\t",
                                 index=False)
    ok = links[(links.same_genome_version) & (links.n_common_markers >= 100)]
    (LOGS / "d6_panel_links.json").write_text(json.dumps(
        {"panels": len(panels), "pairs": len(links),
         "pairs_same_version": int(links.same_genome_version.sum()),
         "pairs_usable_ge100_markers": int(len(ok)),
         "max_common_markers": int(links.n_common_markers.max()),
         "nei_range": [float(ok.nei_distance.min()), float(ok.nei_distance.max())]
         if len(ok) else None,
         "rule": "marker identity by name within the same genome version; "
                 "bp intersection across panels is forbidden",
         "versions": {k: int(v) for k, v in
                      pd.Series([d["version"] for d in data.values()])
                      .value_counts().items()}}, indent=1) + "\n")
    print()
    print(pd.DataFrame(summary).to_string(index=False))
    print()
    print("PAIRS", len(links), "same_version", int(links.same_genome_version.sum()),
          "usable(>=100 markers)", len(ok))
    if len(ok):
        print(ok.head(12)[["panel_a", "panel_b", "n_common_markers",
                           "n_common_lines", "nei_distance"]].to_string(index=False))


if __name__ == "__main__":
    main()
