#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Fig. S4 -- the whole search space: every outside panel against every donor.

Coverage is shared markers divided by the markers the DONOR's model needs, which
is what the matcher reports (SWWpanel <- merged = 3,494 / 3,974 = 0.8792).

Two rows are grey rather than zero: those panels have no core genotype matrix,
so their coverage was never evaluated. Zero and "not evaluated" are different
statements and must not share a colour.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")                                       # noqa: E402
import matplotlib.pyplot as plt                             # noqa: E402
from matplotlib.colors import LinearSegmentedColormap       # noqa: E402
from matplotlib.patches import Rectangle                    # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import figstyle as S                                        # noqa: E402

MM = S.MM
W, H = 180.0, 118.0
FIG = None
CANVAS = None
DATA = None
INK, MUTE, FAINT = "#12283f", "#5a6672", "#9aa7b3"
ACC, WARN = "#2e7fbf", "#b0562e"

SHORT = {"T3_TCAP90K_SWWpanel": "SWWpanel",
         "T3_NSGCwheat9K_spring": "NSGC spring",
         "T3_NSGCwheat9K_winter_fac": "NSGC winter",
         "CIMMYT_130K": "CIMMYT 130K",
         "IARI_35K": "IARI 35K",
         "OV-J1": "OV-J1", "OV-P1": "OV-P1", "SC224": "SC224",
         "T3_TCAP90K_HWWAMP_SRPN": "HWWAMP_SRPN",
         "T3_TCAP90K_NAMparents": "NAMparents",
         "T3_WDP": "WDP"}
ORDER = ["T3_TCAP90K_SWWpanel", "T3_NSGCwheat9K_spring",
         "T3_NSGCwheat9K_winter_fac", "CIMMYT_130K",
         "IARI_35K", "OV-P1", "OV-J1", "SC224",
         "T3_TCAP90K_HWWAMP_SRPN", "T3_TCAP90K_NAMparents", "T3_WDP"]


def rd():
    with open(os.path.join(DATA, "figS3_b_coverage.tsv"), encoding="utf-8") as fh:
        return list(csv.DictReader(fh, delimiter="\t"))


def ax_at(x, y, w, h):
    ax = FIG.add_axes([x / W, y / H, w / W, h / H])
    ax.set_facecolor("white")
    for sp in ("top", "right", "left", "bottom"):
        ax.spines[sp].set_visible(False)
    return ax


def main():
    global FIG, CANVAS, DATA
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.path.dirname(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
    ap.add_argument("--data", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--png-dpi", type=int, default=400)
    a = ap.parse_args()
    DATA = a.data or os.path.join(a.root, "work/_figbuild/data")
    out = a.out or os.path.join(a.root, "work/_figbuild/out")
    os.makedirs(out, exist_ok=True)

    rows = rd()
    donors, seen = [], set()
    for r in rows:
        if r["donor"] not in seen:
            seen.add(r["donor"])
            donors.append(r["donor"])
    cell = {}
    for r in rows:
        cell[(r["query"], r["donor"])] = (None if r["coverage"] == "NA"
                                          else float(r["coverage"]))
    with open(os.path.join(DATA, "figS3_b_summary.json"), encoding="utf-8") as fh:
        summ = json.load(fh)

    M = np.full((len(ORDER), len(donors)), np.nan)
    for i, q in enumerate(ORDER):
        for j, d in enumerate(donors):
            v = cell.get((q, d))
            if v is not None:
                M[i, j] = v

    S.apply_style()
    FIG = plt.figure(figsize=(W * MM, H * MM), dpi=300)
    CANVAS = FIG.add_axes([0, 0, 1, 1])
    CANVAS.set_xlim(0, W)
    CANVAS.set_ylim(0, H)
    CANVAS.axis("off")

    # single-panel figure: no panel letter, the title starts at the left margin
    S.remember("a", "Coverage of every outside panel against every donor pack")
    if os.environ.get("FIG_TITLES", "1") != "0":
        CANVAS.text(1.2, H - 3.3, "Coverage of every outside panel against every donor pack",
                    fontsize=8.4, color=INK, fontweight="bold", va="top", ha="left")

    # 9 evaluated rows + 2 not evaluated: draw as one 11-row grid, NA in grey
    x0, w, y0, h = 30.0, 96.0, 26.0, 74.0
    ax = ax_at(x0, y0, w, h)
    cmap = LinearSegmentedColormap.from_list(
        "cov", ["#f2f5f8", "#cfe0ee", "#7aa9cd", "#2e6f9e", "#123a5c"])
    ax.imshow(np.ma.masked_invalid(M), aspect="auto", cmap=cmap,
              vmin=0, vmax=1, interpolation="nearest", zorder=2)
    ax.set_facecolor("#e9edf1")
    ax.set_xticks([])
    ax.set_yticks(range(len(ORDER)))
    ax.set_yticklabels([SHORT[q] for q in ORDER], fontsize=5.6)
    ax.tick_params(axis="y", length=0, pad=2)
    for sp in ax.spines.values():
        sp.set_visible(False)

    # 网格线：只在行间，列太密不画
    for i in range(1, len(ORDER)):
        ax.axhline(i - 0.5, color="#dfe5ea", lw=0.5, zorder=3)
    for j in range(1, len(donors)):
        ax.axvline(j - 0.5, color="#e8edf1", lw=0.3, zorder=3)
    ax.add_patch(Rectangle((-0.5, -0.5), len(donors), len(ORDER), fill=False,
                           edgecolor="#b9c4cd", lw=0.6, zorder=7))

    # 未评估的两行标注
    for i, q in enumerate(ORDER):
        if all(cell.get((q, d)) is None for d in donors):
            ax.text(len(donors) / 2, i, "not evaluated — no core genotype matrix",
                    fontsize=5.2, color=MUTE, ha="center", va="center", zorder=5)

    # 服务/拒绝/供体的状态与最大覆盖
    for i, q in enumerate(ORDER):
        s = summ.get(q, {})
        stat = s.get("status") or ""
        mx = s.get("max_coverage")
        txt = stat if mx is None else "%s  max %.2f" % (stat, mx)
        sp = s.get("served_panel")
        if sp and s.get("served_coverage"):
            txt += "  \u00b7  served %.2f" % s["served_coverage"]
        col = ACC if stat == "scored" else (WARN if stat in ("refused", "donor") else MUTE)
        CANVAS.text(x0 + w + 2.4, y0 + h - (i + 0.5) * h / len(ORDER), txt,
                    fontsize=5.3, color=col, ha="left", va="center")

    # 实得覆盖（服务面板）用方框标出
    for i, q in enumerate(ORDER):
        sp = summ.get(q, {}).get("served_panel")
        if sp in donors:
            j = donors.index(sp)
            ax.add_patch(Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False,
                                   edgecolor="#111111", lw=0.7, zorder=6))

    # 前 8 个供体的列名：显式短名，避免截成单个字母
    SHORT_DONOR = {
        "MERGED_WDP_plus_SpringAM_panel": "merged +SpringAM",
        "MERGED_WDP_plus_HWWAMP": "merged +HWWAMP",
        "T3_TCAP90K_SpringAM_panel": "SpringAM",
        "T3_TCAP90K_LeafRustPanel": "LeafRust",
        "T3_NSGCwheat9K_4X": "NSGC9K_4X",
        "T3_TCAP90K_YQV14": "YQV14",
        "T3_TCAP90K_CSRVAL14": "CSRVAL14",
        "T3_TCAP90K_HWWAMP": "HWWAMP",
    }
    for j in range(min(8, len(donors))):
        lab = SHORT_DONOR.get(donors[j], donors[j].split("_")[-1][:10])
        CANVAS.text(x0 + (j + 0.5) * w / len(donors), y0 - 1.2, lab,
                    fontsize=4.5, color=MUTE, rotation=90, ha="center", va="top")

    # 色标
    cax = ax_at(x0, 8.0, 44.0, 3.2)
    grad = np.linspace(0, 1, 256).reshape(1, -1)
    cax.imshow(grad, aspect="auto", cmap=cmap, vmin=0, vmax=1)
    cax.set_yticks([])
    cax.set_xticks([0, 128, 255])
    cax.set_xticklabels(["0", "0.5", "1.0"], fontsize=5.2)
    cax.tick_params(length=1.2, pad=1.0)
    for sp in cax.spines.values():
        sp.set_visible(False)
    CANVAS.text(x0 + 47.0, 9.6, "coverage = shared markers / markers the donor's model needs",
                fontsize=5.2, color=MUTE, ha="left", va="center")
    CANVAS.text(x0 + 47.0, 6.2,
                "columns ordered by the best coverage any outside panel reaches;  "
                "grey = not evaluated, never zero",
                fontsize=5.2, color=MUTE, ha="left", va="center")
    CANVAS.text(x0 + 47.0, 2.8,
                "WDP reaches 1.00 because its own lines sit inside the merged pack: "
                "a donor, not a recipient",
                fontsize=5.2, color=WARN, ha="left", va="center")

    S.save(FIG, out, "FigS4_coverage", png_dpi=a.png_dpi)
    print("wrote", os.path.join(out, "FigS4_coverage.pdf"))


if __name__ == "__main__":
    main()
