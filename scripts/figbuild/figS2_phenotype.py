#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Fig. S2 -- what the phenotype columns actually are (prototype: panels a-d).

    a  one trait shipped under four different definitions (GP502 grain yield)
    b  which statistic each curated column reports (env mean, BLUE, BLUP, raw ...)
    c  how much data stands behind each trait
    d  how many studies and environments each trait comes from

The point of the figure is that "phenotype" is not one variable: the same trait
name can arrive as an environment mean, a BLUE, a BLUP or a raw replicate, and
those are not interchangeable. Panel b is therefore the load-bearing one.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from collections import defaultdict

import numpy as np
import matplotlib
matplotlib.use("Agg")                                       # noqa: E402
import matplotlib.pyplot as plt                             # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import figstyle as S                                        # noqa: E402

MM = S.MM
W, H = 180.0, 124.0
FIG = None
CANVAS = None
DATA = None

INK, MUTE, FAINT = "#12283f", "#5a6672", "#9aa7b3"

# Reading instructions that belong in the caption, not on the axes. Matched by text,
# not by colour, so nothing else can be dropped by accident.
_DENY = ("CV ", "224 of 225", "262 columns", "median ", "traits plotted",
         "from a single study")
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
WARN = "#b0562e"

CAT_COLOR = {"disease": "#4e79a7", "agronomy / morphology": "#59a14f",
             "yield and components": "#e15759", "phenology": "#b07aa1",
             "quality": "#edc948", "trial metadata": "#9c755f",
             "mineral nutrition": "#76b7b2"}
ENV_NEUTRAL = "#4d6a86"   # 环境列：源表未说明是小区均值还是品系均值，故不用图例里的层级色
VL_COLOR = {"env_mean": "#1b3f66", "BLUE": "#2e7fbf", "BLUP": "#6ba3cf",
            "raw_replicate": "#d9822b", "mean_of_replicates": "#e8b26a",
            "raw_plot": "#8c5a2b", "metadata": "#9aa7b3"}
VL_LABEL = {"env_mean": "env mean", "BLUE": "BLUE", "BLUP": "BLUP",
            "raw_replicate": "raw replicate", "mean_of_replicates": "mean of reps",
            "raw_plot": "raw plot", "metadata": "metadata"}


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


def frame(ax, xlabel=None, ylabel=None, grid=True):
    if xlabel:
        ax.set_xlabel(xlabel, fontsize=6.5, labelpad=2.2, color=INK)
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=6.5, labelpad=2.2, color=INK)
    if grid:
        ax.grid(axis="x", color="#e6eaee", lw=0.4, zorder=0)
    ax.set_axisbelow(True)


def panel_a(y0, h):
    """One trait, four definitions -- the load-bearing example, drawn on real columns.

    GP502 ships yield as three environment-specific columns and one cross-
    environment BLUP in the same table.  The three differ in level (medians
    6,007 / 6,648 / 7,593.5) and in spread (CV 3.0% / 4.9% / 7.8%), so pooling
    them is not a bigger sample of one variable -- it is a different variable.
    """
    rows = rd("figS2_a_gp502.tsv")
    ptitle(1.2, y0 + h + 4.6, "a", "Four phenotype definitions of one trait")
    ax = ax_at(34.0, y0 - 1.0, 50.0, h - 3.0)
    ys = [3.2, 2.2, 1.2, -0.3]
    for y, r in zip(ys, rows):
        col = VL_COLOR["BLUP"] if r["level"] == "blup" else ENV_NEUTRAL
        lo, q1, med, q3, hi = (float(r[k]) for k in ("vmin", "q25", "median", "q75", "vmax"))
        ax.plot([lo, hi], [y, y], color=col, lw=0.6, alpha=0.55, zorder=2,
                solid_capstyle="butt")
        ax.plot([q1, q3], [y, y], color=col, lw=2.6, zorder=3,
                solid_capstyle="butt")
        ax.plot([med, med], [y - 0.16, y + 0.16], color="white", lw=1.0, zorder=4)
        ax.text(hi + 60, y, "CV %.1f%%" % (100 * float(r["cv"])),
                fontsize=5.3, color=MUTE, ha="left", va="center")
    ax.set_yticks(ys)
    ax.set_yticklabels([r["column"] for r in rows], fontsize=6.0)
    ax.set_xlim(5300, 9300)
    ax.set_ylim(-0.9, 4.0)
    ax.set_xticks([5500, 6500, 7500, 8500])
    ax.set_xticklabels(["5,500", "6,500", "7,500", "8,500"])
    frame(ax, xlabel="grain yield, source scale")
    # 两个分组标签都留 0.02 的横向内缩：贴到 0.0 时首字母会压在左侧轴脊上
    ax.text(0.02, 0.95, "environment-specific", transform=ax.transAxes,
            fontsize=5.4, color=ENV_NEUTRAL, ha="left", va="top")
    ax.text(0.02, 0.245, "cross-environment", transform=ax.transAxes,
            fontsize=5.4, color=VL_COLOR["BLUP"], ha="left", va="bottom")
    # 三个环境列的中位差由白刻度本身给出、CV 已标在右侧；再补一行字会与 CV 3.7%
    # 叠成"两行一句"，读数反而不清。数字留在图注里。
    CANVAS.text(7.8, y0 + h + 1.2,
                "GP502, grain yield  \u00b7  224 of 225 lines have all four columns",
                fontsize=5.5, color=MUTE, ha="left", va="top")


def panel_b(y0, h):
    rows = rd("figS2_b_valuelevels.tsv")
    ptitle(87.0, y0 + h + 4.6, "b", "Statistic recorded in each phenotype column")
    ax = ax_at(122.0, y0, 52.0, h)
    by = defaultdict(lambda: defaultdict(int))
    for r in rows:
        by[r["panel"]][r["value_level"]] += int(r["n_columns"])
    order = sorted(by, key=lambda p: (-sum(by[p].values()), p))[::-1]
    ypos = np.arange(len(order))
    left = np.zeros(len(order))
    for vl in ("env_mean", "BLUE", "BLUP", "raw_replicate",
               "mean_of_replicates", "raw_plot", "metadata"):
        vals = np.array([by[p].get(vl, 0) for p in order], dtype=float)
        if vals.sum() == 0:
            continue
        ax.barh(ypos, vals, left=left, height=0.64,
                color=VL_COLOR[vl], label=VL_LABEL[vl], zorder=3)
        left += vals
    ax.set_yticks(ypos)
    ax.set_yticklabels(order, fontsize=6.0)
    ax.set_xlim(0, left.max() * 1.06)
    ax.set_xticks([0, 20, 40, 60])
    frame(ax, xlabel="curated columns")
    ax.text(0.30, 0.02, "262 columns;  12 of 31 phenotype-bearing panels",
            transform=ax.transAxes, fontsize=5.3, color=MUTE,
            ha="left", va="bottom")


def panel_c(y0, h):
    rows = rd("figS2_c_traits.tsv")
    ptitle(1.2, y0 + h + 4.6, "c", "Observations per trait")
    ax = ax_at(24.0, y0, 58.0, h)
    v = np.sort(np.array([float(r["n_obs"]) for r in rows]))[::-1]
    x = np.arange(1, len(v) + 1)
    ax.scatter(x, v, s=3.0, color=ACC, alpha=0.7, linewidths=0, zorder=3)
    low = v < 100
    ax.scatter(x[low], v[low], s=9.0, color=WARN, zorder=4, linewidths=0)
    ax.set_yscale("log")
    ax.set_xlim(0, len(v) + 6)
    ax.set_ylim(40, 1_000_000)
    ax.set_yticks([100, 1_000, 10_000, 100_000])
    ax.set_yticklabels(["100", "1k", "10k", "100k"])
    ax.axhline(float(np.median(v)), color=MUTE, lw=0.5, ls=(0, (3, 2)), zorder=2)
    frame(ax, xlabel="trait rank", ylabel="observations")
    # 千分位与 (a) 的 6,007 一致：图内数字用同一种写法
    ax.text(0.04, 0.94, "median %s" % format(int(np.median(v)), ","),
            transform=ax.transAxes, fontsize=5.5, color=MUTE, ha="left", va="top")
    ax.text(0.03, 0.06, "%d traits < 100" % int(low.sum()),
            transform=ax.transAxes, fontsize=5.5, color=WARN,
            ha="left", va="bottom")


def panel_d(y0, h):
    rows = rd("figS2_c_traits.tsv")
    ptitle(87.0, y0 + h + 4.6, "d", "Studies and material\u2013study combinations per trait")
    ax = ax_at(110.0, y0, 64.0, h)
    ns = np.array([float(r["n_study"]) for r in rows])
    ne = np.array([float(r["n_mat_env"]) for r in rows])
    # 对数轴不能画 0：先断言没有 0，再画原始值（不夹到 0.8 这种"看着像有值"的位置）
    assert ns.min() >= 1 and ne.min() >= 1, "log axis would drop a zero"
    ax.scatter(ns, ne, s=3.2, color=ACC, alpha=0.55, linewidths=0, zorder=3)
    ax.set_xscale("log")
    ax.set_yscale("log")
    # 不裁切：正式输入里 n_study 最大 7,643、n_mat_env 最大 343,453，
    # 固定上限会隐去 48 个性状（正是最密集的那批）。
    ax.set_xlim(0.7, 10 ** np.ceil(np.log10(ns.max() * 1.3)))
    ax.set_ylim(0.7, 10 ** np.ceil(np.log10(ne.max() * 1.3)))
    ax.set_xticks([1, 10, 100, 1000])
    ax.set_xticklabels(["1", "10", "100", "1k"])
    ax.set_yticks([1, 10, 100, 1000, 10000, 100000])
    ax.set_yticklabels(["1", "10", "100", "1k", "10k", "100k"])
    # n_mat_env = 不同的 (germplasmDbId, studyDbId) 组合数，不是"材料 × 环境"——
    # 源表里没有 environment 这个键，写成 environment cells 是给数据加了一个它没有的维度。
    frame(ax, xlabel="studies", ylabel="material\u2013study combinations")
    single = int((ns <= 1.0).sum())
    ax.text(0.03, 0.05, "%d traits plotted" % len(rows), transform=ax.transAxes,
            fontsize=5.3, color=MUTE, ha="left", va="bottom")
    ax.text(0.97, 0.05, "%d from a single study" % single,
            transform=ax.transAxes, fontsize=5.5, color=MUTE,
            ha="right", va="bottom")


def legend_band(y):
    """Shared legend for the seven value levels (fig.legend: real text metrics)."""
    from matplotlib.patches import Patch
    order = ("env_mean", "BLUE", "BLUP", "raw_replicate",
             "mean_of_replicates", "raw_plot", "metadata")
    handles = [Patch(facecolor=VL_COLOR[v], edgecolor="none", label=VL_LABEL[v])
               for v in order]
    FIG.legend(handles=handles, loc="lower center", ncol=7, frameon=False,
               fontsize=5.6, handlelength=1.0, handleheight=0.9,
               columnspacing=1.4, handletextpad=0.5,
               bbox_to_anchor=(0.5, y / H))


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

    panel_a(74.0, 42.0)
    panel_b(74.0, 42.0)
    panel_c(19.0, 40.0)
    panel_d(19.0, 40.0)
    legend_band(5.0)

    S.save(FIG, out, "FigS2_phenotype", png_dpi=a.png_dpi)
    print("wrote", os.path.join(out, "FigS2_phenotype.pdf"))


if __name__ == "__main__":
    main()
