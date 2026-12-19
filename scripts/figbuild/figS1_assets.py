#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Fig. S1 -- what the library contains, and where it comes from.

    a  one circle per trial on a world outline
    b  the 42 delivered packs: lines against modelling markers, by tier
    c  trials are not sites: 9,143 trials at 420 coordinates
    d  markers per pack, grouped by platform, with the 4.9-5.3K band Fig. 7 needs

Provider region is not drawn: Fig. 1b plots it from the same table, so a fourth
panel here would be the same bars a second time.

Fig. 1b draws the same trials as circles inside a North-American window, one dot
per SITE, and aggregates their years; this panel plots one dot per RECORD, so it
answers what that window cannot show -- how often the same site comes back, how
far outside the window the resource goes, how uneven the 42 archives are. The
window is not outlined: Fig. 1b owns it, and a box here would only repeat its
extent. The two units are not interchangeable: 9,143 records sit on 420 sites.
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
from collections import defaultdict

import numpy as np
import matplotlib
matplotlib.use("Agg")                                       # noqa: E402
import matplotlib.pyplot as plt                             # noqa: E402
from matplotlib.collections import PolyCollection           # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import figstyle as S                                        # noqa: E402
import basemap_world as BW                                  # noqa: E402

MM = S.MM
W, H = 180.0, 122.0
FIG = None
CANVAS = None
DATA = None
INK, MUTE = "#12283f", "#5a6672"

_DENY = ['9,143 trial records', '420 sites;', '40 packs plotted']
if os.environ.get("FIG_ANNOT", "1") == "0":
    import matplotlib.pyplot as _plt
    _orig_ax_text = _plt.Axes.text
    def _ax_text(self, x, y, s, *a, **kw):
        t = str(s)
        if any(d in t for d in _DENY):
            s = ""
        return _orig_ax_text(self, x, y, s, *a, **kw)
    _plt.Axes.text = _ax_text
ACC = "#2e7fbf"
LAND_FC, LAND_EC = "#f2f4f6", "#cdd6de"
TIER_COL = {"A": "#2e7fbf", "B": "#7fb2d8", "C": "#b0562e", "R": "#8a8f96"}


def rd(name):
    with open(os.path.join(DATA, name), encoding="utf-8") as fh:
        return list(csv.DictReader(fh, delimiter="\t"))


def ax_at(x, y, w, h):
    ax = FIG.add_axes([x / W, y / H, w / W, h / H])
    ax.set_facecolor("white")
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color(INK)
        ax.spines[sp].set_linewidth(0.8)
    ax.tick_params(labelsize=S.FS["tick"], length=2.0, pad=1.6, colors=INK)
    return ax


def ptitle(x, y, letter, title):
    S.remember(letter, title)
    letter = letter.upper()
    CANVAS.text(x, y, letter, fontsize=8.4, color="black",
                fontweight="bold", va="top", ha="left")
    if os.environ.get("FIG_TITLES", "1") != "0":
        CANVAS.text(x + 6.4, y - 0.3, title, fontsize=7.8, color=INK,
                    fontweight="bold", va="top", ha="left")


def panel_a(x0, y0, w, h):
    """One circle per trial -- the same encoding Fig. 1a uses, at world scale."""
    rows = rd("figS1_a_points.tsv")
    ptitle(x0, y0 + h + 9.0, "a", "Geographic distribution of the trials")
    ax = ax_at(x0, y0, w, h)
    ax.add_collection(PolyCollection(
        [np.asarray(r) for r in BW.LAND], facecolors=LAND_FC,
        edgecolors=LAND_EC, linewidths=0.25, zorder=1))
    ax.scatter([float(r["lon"]) for r in rows], [float(r["lat"]) for r in rows],
               s=1.5, color=ACC, alpha=0.45, linewidths=0, zorder=3)
    # 不用 set_aspect("equal")：它会把轴盒缩到数据比例、把纬度刻度挤出画布。
    # 让 xlim/ylim 的比值等于盒子的宽高比即可，视觉等价且不缩。
    # ⚠ 必须在画完要素之后再设限：先设限、再 add_collection/scatter 会被自动缩放
    # 顶回数据范围（实测纵轴被撑成 69.4°，整幅地图纵向拉伸 5.7%，60°N 刻度还顶在框外）。
    ax.set_xlim(-130, 50)
    ax.set_ylim(-9.0, -9.0 + 180.0 * h / w)
    ax.set_xticks([-120, -90, -60, -30, 0, 30])
    ax.set_xticklabels(["120\u00b0W", "90\u00b0W", "60\u00b0W", "30\u00b0W",
                        "0\u00b0", "30\u00b0E"], fontsize=5.8)
    ax.set_yticks([0, 30, 50])
    ax.set_yticklabels(["0\u00b0", "30\u00b0N", "50\u00b0N"], fontsize=5.8)
    ax.tick_params(length=1.6, pad=1.2)
    # 一行放在轴下方：图内会被海岸线穿过，两行又会压到第二排标题
    CANVAS.text(x0, y0 - 6.0,
                "9,143 trial records at 420 sites:  8,976 USA (98.2%),  "
                "141 elsewhere,  26 not recorded",
                fontsize=5.2, color=MUTE, ha="left", va="top")


def panel_b(x0, y0, w, h):
    """The 42 archives are not one dataset: two orders of magnitude in markers."""
    rows = [r for r in rd("figS1_b_packs.tsv") if r["n_markers"] != "NA"]
    ptitle(x0, y0 + h + 9.0, "b", "Lines and modelling markers per pack")
    ax = ax_at(x0 + 11.0, y0, w - 11.0, h)
    for r in rows:
        ax.scatter([float(r["n_lines"])], [float(r["n_markers"])], s=8.0,
                   color=TIER_COL[r["tier"]], linewidths=0, zorder=3)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(15, 20000)
    ax.set_ylim(800, 900000)
    ax.set_xticks([100, 1000, 10000])
    ax.set_xticklabels(["100", "1k", "10k"])
    ax.set_yticks([1000, 10000, 100000])
    ax.set_yticklabels(["1k", "10k", "100k"])
    ax.set_xlabel("lines in the pack", fontsize=6.5, labelpad=1.6)
    ax.set_ylabel("markers in the modelling set", fontsize=6.5, labelpad=1.6)
    ax.grid(color="#eef1f4", lw=0.4, zorder=0)
    ax.set_axisbelow(True)
    # 图例放框内左上角（那一块是空的）；用轴坐标而不是数据坐标排，避免对数轴上
    # 间距越排越开、"R" 与 "tier" 粘成一个词。
    ax.text(0.02, 0.94, "tier", transform=ax.transAxes, fontsize=5.0,
            color=MUTE, va="center", ha="left", zorder=6)
    for k, t in enumerate(("A", "B", "C", "R")):
        xx = 0.115 + k * 0.072
        ax.scatter([xx], [0.94], transform=ax.transAxes, s=9.0,
                   color=TIER_COL[t], linewidths=0, zorder=5, clip_on=False)
        ax.text(xx + 0.022, 0.94, t, transform=ax.transAxes, fontsize=5.4,
                color=INK, va="center", ha="left", zorder=6)
    # "40 of 42" 这句不画进格子：左下有 C 档两个点、右上角是 269,247 那个点，
    # 两条候选位置都会压点。缺的两个包由图注交代（正文口径不变）。



def panel_c(x0, y0, w, h):
    """Trials are not sites: the same coordinate comes back year after year."""
    rows = rd("figS1_c_sites.tsv")
    ptitle(x0, y0 + h + 9.0, "c", "Trials per site")
    ax = ax_at(x0 + 11.0, y0, w - 11.0, h)
    xs = np.arange(len(rows))
    vals = [int(r["n_trials"]) for r in rows]
    ax.bar(xs, vals, width=0.62, color="#9fbdd8", linewidth=0, zorder=2)
    for i, r in enumerate(rows):
        ax.text(i, vals[i] + max(vals) * 0.025, "%d sites" % int(r["n_sites"]),
                fontsize=5.1, color=MUTE, ha="center", va="bottom")
    ax.set_xticks(xs)
    ax.set_xticklabels([r["bin"] for r in rows], fontsize=5.8)
    ax.set_xlim(-0.6, len(rows) - 0.4)
    ax.set_ylim(0, max(vals) * 1.20)
    ax.set_yticks([0, 2000, 4000, 6000])
    ax.set_yticklabels(["0", "2k", "4k", "6k"])
    ax.set_xlabel("trials recorded at the same site", fontsize=6.5, labelpad=1.6)
    ax.set_ylabel("trials", fontsize=6.5, labelpad=1.6)
    ax.grid(axis="y", color="#eef1f4", lw=0.4, zorder=0)
    ax.set_axisbelow(True)
    # 右侧 0.94 那块正好在高柱顶上，会和 "124 sites" 撞在一起；左侧短柱上方是空的
    ax.text(0.03, 0.94, "420 sites;  49 of them carry half the trials",
            transform=ax.transAxes, fontsize=5.1, color=MUTE,
            ha="left", va="top")


def panel_d(x0, y0, w, h):
    """Markers per pack, grouped by platform: the reference Fig. 7 needs.

    Fig. 1b counts *packs per platform*; this counts *markers per platform*, which
    is a different question and the one an external 5K chip has to be placed
    against.
    """
    rows = [r for r in rd("figS1_b_packs.tsv") if r["n_markers"] != "NA"]
    ptitle(x0, y0 + h + 9.0, "d", "Markers per pack by platform")
    grp = defaultdict(list)
    for r in rows:
        grp[r["platform"]].append((int(r["n_markers"]), r["tier"]))
    order = sorted(grp, key=lambda g: float(np.median([v for v, _ in grp[g]])))
    ax = ax_at(x0 + 24.0, y0, w - 24.0, h)
    # 4.9–5.3K 带：Fig. 7 的外部 5K 芯片要落到这条带里才有库内参照
    ax.axvspan(4900, 5300, color="#eaf1f8", zorder=0)
    for i, g in enumerate(order):
        for v, t in grp[g]:
            ax.scatter([v], [i], s=8.0, color=TIER_COL[t], linewidths=0,
                       zorder=3)
    ax.set_xscale("log")
    ax.set_xlim(900, 4e5)
    ax.set_xticks([1000, 10000, 100000])
    ax.set_xticklabels(["1k", "10k", "100k"])
    ax.set_ylim(-0.7, len(order) - 0.3)
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels(["%s" % g for g in order], fontsize=5.2)
    ax.set_xlabel("markers in the modelling set", fontsize=6.5, labelpad=1.6)
    ax.grid(axis="x", color="#eef1f4", lw=0.4, zorder=1)
    ax.set_axisbelow(True)
    # 带标签贴在带上方，不要放轴左端（离带太远会读成"整张图都在这条带里"）
    ax.text(5100, len(order) - 0.42, "4.9\u20135.3K", fontsize=4.9,
            color="#3f6f96", ha="center", va="bottom", zorder=6)
    ax.text(0.985, 0.035, "40 packs plotted;  band = 4,900–5,300 markers",
            transform=ax.transAxes, fontsize=4.9, color=MUTE, ha="right",
            va="bottom")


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

    S.apply_style()
    FIG = plt.figure(figsize=(W * MM, H * MM), dpi=300)
    CANVAS = FIG.add_axes([0, 0, 1, 1])
    CANVAS.set_xlim(0, W)
    CANVAS.set_ylim(0, H)
    CANVAS.axis("off")

    panel_a(6.0, 74.0, 96.0, 35.0)
    panel_b(108.0, 74.0, 68.0, 35.0)
    panel_c(4.0, 10.0, 66.0, 44.0)
    panel_d(74.0, 10.0, 102.0, 44.0)

    S.save(FIG, out, "FigS1_assets", png_dpi=a.png_dpi)
    print("wrote", os.path.join(out, "FigS1_assets.pdf"))


if __name__ == "__main__":
    main()
