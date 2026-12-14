#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Fig 4: what decides accuracy, layer by layer.

Seven panels, fifteen sub-plots, packed the way Fig2 packs its bands: two panels
share the first row, and the last band holds three.

    a | b     variance shares (stacked) beside the two heritability scatters
    c         three sub-plots: wins / cost / price of switching
    d         three sub-plots: borrowed vs own / chip pairs / pair gains
    e f | g   environment, mergeability, and the rank grid

Row budget (mm, canvas 180 x 210):

    row 1  52   a (62 wide, its two sub-plots stacked) | b (two scatters)
    row 2  42   c1-c3, 50 mm each
    row 3  42   d1-d3, 50 mm each
    band   66.5 e (2 stacked) | f (2 stacked) | g (rank grid)
    gaps   3 x 2.5

The height ceiling is A4 minus the legend, not A4: a 164-word English caption
(the length of Fig3's) is ~39 mm, so 230 mm of figure left only 14 mm of page
margin. At 210 mm the figure plus caption is 249 mm of 297, leaving 24 mm.

A six-cell c+d row was tried and rejected: at 21 mm of plot width every cell
had to carry its quantity in the sub-title and drop to three ticks. Three cells
per row keeps a rotated y label, five ticks, and full layer names in c3.

Panel f used to end with "the same pair, both directions" -- identical data and
identical encoding to Fig 2e's right-hand sub-plot (the 73 -> 37 -> 6 -> 2
cascade's built pairs). Fig 2 is frozen, so Fig 4 changed instead: f2 now ranks
five merge rules by AUC, which Fig 2 does not carry. The direction result stays
in Fig 2e and is cross-referenced from the caption.

Numbers come from scripts/fig4_data.py; nothing here reads a work/ intermediate.
Style follows Fig3 (same model palette, 8 pt letters, left+bottom frame); panel
a's five variance components use the Fig2 panel d ramp. Type has four steps:
5.6 pt ticks and notes, 6.1 pt axis labels and sub-titles, 7.0 pt panel titles,
8 pt panel letters.
"""
from __future__ import annotations

import argparse
import csv
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import figstyle as S                                      # noqa: E402

MM = S.MM
W, H = 180.0, 210.0
GAP = 2.5                       # gap between rows
ROW1, RC, RD, BAND = 52.0, 42.0, 42.0, 66.5
FIG = None
CANVAS = None
DATA = None
FLOOR = 5.6
FS_TICK = 5.6          # ticks, in-plot notes, bar values
FS_LABEL = 6.1         # axis labels and sub-titles
FS_TITLE = 7.0         # panel titles

INK, MUTE, FAINT = "#12283f", "#5a6672", "#9aa7b3"

_DENY = ['650 units', 'median \u0394r']
if os.environ.get("FIG_ANNOT", "1") == "0":
    import matplotlib.pyplot as _plt
    _orig_ax_text = _plt.Axes.text
    def _ax_text(self, x, y, s, *a, **kw):
        t = str(s)
        if any(d in t for d in _DENY):
            s = ""
        return _orig_ax_text(self, x, y, s, *a, **kw)
    _plt.Axes.text = _ax_text
RULE = "#dfe4ea"
ACC, WARN = "#1b3f66", "#8a6d3b"
GREY = S.GREY

ORDER = ("rrblup", "rkhs", "rf", "lightgbm", "menet", "dnngp")
LABEL = {"rrblup": "RR-BLUP", "rkhs": "RKHS", "rf": "RF",
         "lightgbm": "LightGBM", "menet": "MLP", "dnngp": "DNNGP"}
SHORT = {"rrblup": "RR", "rkhs": "RK", "rf": "RF",
         "lightgbm": "LGB", "menet": "MLP", "dnngp": "DN"}
# Fig3's palette, reused verbatim so the two figures share one visual identity
COLOR = {"rrblup": "#1b3f66", "rkhs": "#5b87ab", "rf": "#c8873f",
         "lightgbm": "#d9c6a4", "menet": "#9dc0b2", "dnngp": "#5a6672"}
# panel a: the Fig2 panel d ramp (navy / mid blue / sage / sand / pale grey),
# chosen so the five shares read as one family rather than five signals
COMP = {"panel": "#1b3f66", "trait": "#5b87ab", "model": "#9dc0b2",
        "scheme": "#d9c6a4", "resid": "#c9d2da"}
COMP_TXT = {"panel": "white", "trait": "white", "model": INK,
            "scheme": INK, "resid": INK}


def F(v):
    """Type scale; the floor moves 5.0 -> 5.6 pt.

    matplotlib sizes are points and independent of the canvas, so Fig3's 5.0 pt
    floor stays legible on eight sub-plots. Fig4 carries fifteen and the floor
    was doing all the work: ticks, notes and in-bar labels all collapsed onto
    one 5.0 pt size. One notch up buys a readable smallest size without the
    6 pt ticks that would start to crowd the band's paired sub-plots.
    """
    return round(max(FLOOR, FLOOR + (v - 3.0) * 0.62), 2)


def rd(name):
    with open(os.path.join(DATA, name), encoding="utf-8") as fh:
        return list(csv.DictReader(fh, delimiter="\t"))


def num(x):
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if np.isfinite(v) else None


def ax_at(x, y, w, h):
    return FIG.add_axes([x / W, y / H, w / W, h / H])


def ptitle(x, y_top, letter, title):
    """Panel letter and title on the canvas, in mm (Fig3 convention)."""
    S.remember(letter, title)
    CANVAS.text(max(x, 0.8), min(y_top, H - 0.9), letter, fontsize=8, color="black", fontweight="bold",
                va="top", ha="left")
    if os.environ.get("FIG_TITLES", "1") != "0":
        CANVAS.text(x + 6.2, y_top - 0.3, title, fontsize=FS_TITLE, color=INK,
                    fontweight="bold", va="top", ha="left")


def stitle(ax, text, color=INK):
    ax.set_title(text, fontsize=FS_LABEL, color=color, pad=2.0)


def frame(ax, xlabel=None, ylabel=None, grid_axis="y"):
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_visible(True)
        ax.spines[sp].set_color(INK)
        ax.spines[sp].set_linewidth(0.7)
    ax.tick_params(labelsize=F(3.0), length=1.3, pad=1.1, colors=INK)
    if xlabel:
        ax.set_xlabel(xlabel, fontsize=FS_LABEL, labelpad=1.6, color=INK)
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=FS_LABEL, labelpad=1.6, color=INK)
    if grid_axis:
        ax.grid(axis=grid_axis, color=RULE, lw=0.35, zorder=0)
    ax.set_axisbelow(True)


# ================================================================== a
def panel_a(y0, h):
    """Variance shares with an interval, plus the entry-order check.

    a1 is the balanced block: only the 591 units scored under BOTH field schemes
    enter, so the protocol term cannot absorb the difference between two unit
    sets -- pooling them is what pushed the scheme share to 17.6%. a2 answers
    the question a sequential decomposition always raises: the method's share
    moves by 3 points depending on whether the protocol gets the earlier slot.
    """
    ptitle(0, y0 + h, "a", "Variance explained by each factor")
    rows = rd("fig4_a_variance.tsv")
    label = {"panel": "panel", "trait": "trait x env", "model": "model",
             "scheme": "fold scheme", "residual": "residual"}
    order = ["panel", "trait", "model", "scheme", "residual"]
    ck = lambda k: "resid" if k == "residual" else k

    a2 = ax_at(13, y0 + 6.8, 49, 9.5)
    a1 = ax_at(13, y0 + 6.8 + 9.5 + 2.9 + 1.0 + 6.8, 49, 21.0)

    ypos = {k: len(order) - 1 - i for i, k in enumerate(order)}
    for r in rows:
        k = r["component"]
        v, lo, hi = float(r["share"]), float(r["lo"]), float(r["hi"])
        # 主干从 1.8 pt 加到 3.4 pt（≈1.2 mm）：1.8 pt 在 180 mm 版面上只有
        # 0.63 mm，五条横条看着像细线而不是"条"。CI 与端帽同步加到 0.9 pt。
        a1.barh(ypos[k], v, height=0.52, color=COMP[ck(k)],
                edgecolor="none", zorder=3)
        # 条 + 误差线：条端就是点估计，CI 直接压在条上（标准画法）。
        # 条内那一段在深蓝上偏暗但看得见，试过白描边/双色分段，都会把条切开。
        a1.plot([lo, hi], [ypos[k]] * 2, color=INK, lw=1.0, zorder=6,
                solid_capstyle="butt")
        for xx in (lo, hi):
            a1.plot([xx, xx], [ypos[k] - 0.20, ypos[k] + 0.20], color=INK,
                    lw=1.0, zorder=6)
        a1.text(hi + 0.8, ypos[k], "%.1f" % v, fontsize=F(3.1), color=INK,
                va="center", ha="left")
    a1.set_yticks(list(ypos.values()))
    a1.set_yticklabels([label[k] for k in order], fontsize=FS_TICK)
    a1.set_xlim(0, 48)
    a1.set_xticks([0, 20, 40])
    a1.set_ylim(-0.5, len(order) - 0.5)
    frame(a1, xlabel="% of total sum of squares (95% CI)", grid_axis="x")
    a1.tick_params(axis="y", length=0)

    od = {r["entry"]: r for r in rd("fig4_a_order.tsv")}
    for i, (key, lab) in enumerate((("model before scheme", "model first"),
                                    ("model after scheme", "scheme first"))):
        r = od.get(key)
        if not r:
            continue
        y = 1 - i
        v, lo, hi = float(r["model_share"]), float(r["lo"]), float(r["hi"])
        a2.plot([lo, hi], [y, y], color=INK, lw=0.9, zorder=4)
        for xx in (lo, hi):
            a2.plot([xx, xx], [y - 0.18, y + 0.18], color=INK, lw=0.9, zorder=4)
        a2.scatter(v, y, s=16, color=ACC, zorder=5)
        a2.text(hi + 0.5, y, "%.1f" % v, fontsize=F(2.9), color=INK,
                va="center", ha="left")
    a2.set_yticks([1, 0])
    a2.set_yticklabels(["model first", "scheme first"], fontsize=F(2.8))
    a2.set_xlim(0, 11.5)
    a2.set_ylim(-0.55, 1.55)
    a2.set_xticks([0, 5, 10])
    frame(a2, xlabel="model share (%)")
    a2.tick_params(axis="y", length=0)
    stitle(a2, "model share under two entry orders")


# ================================================================== b
def panel_b(y0, h):
    ptitle(64, y0 + h, "b", "Accuracy against the heritability ceiling")
    u = rd("fig4_b_units.tsv")
    p = rd("fig4_b_panels.tsv")

    b1 = ax_at(74, y0 + 6.8, 46, 38.0)
    hx = np.sqrt(np.array([float(r["h2"]) for r in u]))
    hy = np.array([float(r["mean_r"]) for r in u])
    px = np.sqrt(np.array([float(r["h2"]) for r in p]))
    py = np.array([float(r["mean_r"]) for r in p])
    b1.scatter(hx, hy, s=2.4, color=GREY, alpha=0.22, linewidths=0, zorder=2)
    b1.scatter(px, py, s=10, facecolor="none", edgecolor=ACC, lw=0.5, zorder=3)
    b1.plot([0, 1], [0, 1], color=INK, lw=0.7, ls=(0, (3, 2)), zorder=4)
    cap = hy / np.maximum(hx, 1e-6)
    med = float(np.median(cap[np.isfinite(cap) & (hx > 0.25)]))
    b1.set_xlim(0, 1.02)
    b1.set_ylim(0, 0.92)
    b1.set_xticks([0, 0.5, 1.0])
    b1.set_yticks([0, 0.4, 0.8])
    frame(b1, xlabel="$\\sqrt{h^2}$, the attainable ceiling",
          ylabel="mean $r$")
    stitle(b1, "accuracy against the ceiling")
    b1.text(0.97, 0.06, "median capture %.2f" % med, transform=b1.transAxes,
            fontsize=F(3.0), color=WARN, va="bottom", ha="right")
    b1.text(0.04, 0.95, "%d units, %d panels" % (len(u), len(p)),
            transform=b1.transAxes, fontsize=F(2.9), color=MUTE,
            ha="left", va="top")

    b2 = ax_at(134, y0 + 6.8, 42, 38.0)
    nx = np.array([max(float(r["n_train"]), 1) for r in u])
    hh = np.array([float(r["h2"]) for r in u])
    b2.scatter(nx, hh, s=2.4, color=GREY, alpha=0.25, linewidths=0, zorder=2)
    sat = hh >= 0.99
    b2.scatter(nx[sat], hh[sat], s=8, color=WARN, alpha=0.8, linewidths=0,
               zorder=3)
    b2.set_xscale("log")
    b2.set_xlim(40, 3000)
    b2.set_ylim(0.55, 1.02)
    b2.set_xticks([50, 200, 1000])
    b2.set_xticklabels(["50", "200", "1000"])
    b2.set_yticks([0.6, 0.8, 1.0])
    frame(b2, xlabel="lines with genotype and phenotype (log)",
          ylabel="unit $h^2$")
    stitle(b2, "where the ceiling saturates")
    nmax = max(float(r["n_train"]) for r in u if float(r["h2"]) >= 0.99) if sat.any() else 0
    # 原注记写 "none above %d lines"，暗示饱和来自"行少"。实测饱和单元的
    # n_train 中位 186（未饱和 210），最小两者都是 31 —— 它们是估计量触到
    # 上界（B_boundary），与"行太少"（C_underpowered, <80 行）是两回事。
    b2.text(0.96, 0.10, "%d at $h^2\\geq$0.99:\nboundary, not line-poor"
            % int(sat.sum()),
            transform=b2.transAxes, fontsize=F(2.8), color=WARN,
            ha="right", va="bottom", linespacing=1.4)


# ================================================================== c
def panel_c(y0, h):
    ptitle(0, y0 + h, "c", "Model ranks, cost and selection gain")
    # c1 units won
    w = {r["model"]: int(r["wins"]) for r in rd("fig4_c_wins.tsv")}
    sm = {r["stat"]: float(r["value"]) for r in rd("fig4_c_summary.tsv")}
    c1 = ax_at(13, y0 + 6.8, 46, 28.0)
    order = sorted(w, key=lambda m: -w[m])
    ypos = np.arange(len(order))[::-1]
    for m, y in zip(order, ypos):
        c1.barh(y, w[m], height=0.66, color=COLOR[m], edgecolor="none", zorder=3)
        c1.text(w[m] + 5, y, "%d" % w[m], fontsize=F(3.0), color=INK,
                va="center", ha="left")
    c1.set_yticks(ypos)
    c1.set_yticklabels([SHORT[m] for m in order], fontsize=F(2.9))
    c1.set_xlim(0, max(w.values()) * 1.26)
    c1.set_ylim(-0.55, len(order) - 0.45)
    frame(c1, xlabel="units won of %d" % int(sm["units"]), grid_axis="x")
    # the x label already says "units won of N"; a panel title repeating it is dropped
    c1.text(0.97, 0.10, "margin %.3f\nfold SD %.3f"
            % (sm["median_margin"], sm["median_fold_sd"]),
            transform=c1.transAxes, fontsize=F(2.8), color=WARN,
            ha="right", va="bottom", linespacing=1.4)

    # c2 cost against accuracy
    c2 = ax_at(70, y0 + 6.8, 47, 28.0)
    # six labels in 47 mm: MLP sits on top of LGB (5.17 vs 5.07), so the pair is
    # split up/down and rkhs moves above its dot to clear rrblup's label
    # 2026-11-24: 成本改成配对独占测量后，DNNGP 从 28.75x 变成 126x（IQR 95-277），
    # RF 9.29 -> 48.8x，LightGBM 5.07 -> 39.7x，MLP 5.17 -> 16.6x。
    # 所以 x 轴上限必须跟着放，标签偏移也要重排（原来 MLP 贴 LGB 是 5.17 vs 5.07 的遗留）。
    off = {"rrblup": (1.12, 0.003, "left", "center"),
           "rkhs": (1.00, 0.007, "center", "bottom"),
           "rf": (1.00, 0.007, "center", "bottom"),
           "lightgbm": (1.00, -0.007, "center", "top"),
           "menet": (1.00, 0.007, "center", "bottom"),
           "dnngp": (0.88, 0.002, "right", "center")}
    for r in rd("fig4_d_cost.tsv"):
        m = r["model"]
        x, y = float(r["ratio_median"]), float(r["mean_r"])
        c2.scatter(x, y, s=22, color=COLOR[m], edgecolor="white", lw=0.4, zorder=3)
        fx, dy, ha, va = off.get(m, (1.12, 0.003, "left", "center"))
        c2.text(x * fx, y + dy, SHORT[m], fontsize=F(2.8), color=COLOR[m],
                ha=ha, va=va)
    c2.set_xscale("log")
    c2.set_xlim(0.4, 520)
    c2.set_ylim(0.30, 0.42)
    c2.set_xticks([0.5, 1, 5, 20, 100])
    c2.set_xticklabels(["0.5", "1", "5", "20", "100"])
    frame(c2, xlabel="fit time, RR-BLUP = 1 (log)", ylabel="mean $r$")
    stitle(c2, "accuracy against cost")

    # c3 price of switching
    c3 = ax_at(127, y0 + 6.8, 49, 28.0)
    rows = {r["layer"]: r for r in rd("fig4_e_price.tsv")}
    order3 = ["apparent", "honest", "le3folds", "route"]
    label3 = {"apparent": "apparent", "honest": "LOFO",
              "le3folds": "\u22643 folds", "route": "route"}
    for i, k in enumerate(order3):
        r = rows[k]
        mean, median = float(r["mean_gain"]), float(r["median_gain"])
        c3.plot([i, i], [0, mean], color=S.LGREY, lw=2.2,
                solid_capstyle="butt", zorder=2)
        c3.scatter(i, mean, s=15, color=ACC, zorder=4)
        c3.scatter(i, median, s=13, facecolor="white", edgecolor=WARN, lw=0.7,
                   zorder=5)
        # -0.0001 would print as "-0.000": snap anything that rounds to zero
        _lab = "0.000" if abs(mean) < 0.0005 else "%.3f" % mean
        c3.text(i, mean + 0.0026, _lab, fontsize=F(2.7), color=ACC,
                ha="center", va="bottom")
    c3.axhline(0, color=INK, lw=0.6, zorder=3)
    c3.set_xticks(np.arange(4))
    c3.set_xticklabels([label3[k] for k in order3], fontsize=F(2.5))
    c3.set_xlim(-0.6, 3.6)
    c3.set_ylim(-0.016, 0.082)
    c3.set_yticks([0, 0.02, 0.04, 0.06])
    frame(c3, ylabel="gain in mean $r$")
    stitle(c3, "gain in $r$ by selection procedure")
    share = float(rows["route"]["share_gt0"])
    c3.text(0.97, 0.97, "route: %.0f%% of units gain" % (100 * share),
            transform=c3.transAxes, fontsize=F(2.7), color=WARN,
            ha="right", va="top")


# ================================================================== d
def panel_d(y0, h):
    ptitle(0, y0 + h, "d", "Cross-panel prediction and pooling")
    # d1 borrowed against own
    d1 = ax_at(13, y0 + 6.8, 46, 28.0)
    tr = [r for r in rd("fig4_f_transfer.tsv")
          if r["r_dstCV"] not in ("", "None") and r["r_cross"] not in ("", "None")]
    # 四条口径，不是四个编号：同一环境列（同 study / 跨芯片族）、跨环境、池化。
    # 纵轴直接画保留率——那正是期望值里乘上去的那个数，比"借用 vs 自身"散点更接近决策。
    GROUPS = [("T1", "same env\nsame study", "#1b3f66", "o"),
              ("T4", "same env\ncross chip", "#5b87ab", "s"),
              ("T2", "across\nenv", "#8a6d3b", "o"),
              ("T3", "pooled", "#9dc0b2", "v")]
    rng = np.random.default_rng(20261121)
    for i, (tier, lab, col, mk) in enumerate(GROUPS):
        v = [float(r["transfer_eff"]) for r in tr
             if r["tier"] == tier and float(r["r_dstCV"]) > 0.05]
        if not v:
            continue
        x = i + rng.uniform(-0.16, 0.16, len(v))
        d1.scatter(x, v, s=9, marker=mk, color=col, alpha=0.55,
                   linewidths=0, zorder=3)
        m = float(np.median(v))
        d1.plot([i - 0.30, i + 0.30], [m, m], color=INK, lw=1.5, zorder=6,
                solid_capstyle="butt")
        # 数值放在中位线右端之外：组内散点只占 i±0.16，右端 0.34 是空的，
        # 放上方会压住散点，放左侧会挤掉第一组。
        d1.text(i + 0.34, m, "%.2f" % m, fontsize=F(2.6), color=INK,
                ha="left", va="center", zorder=7)
        d1.text(i, 1.47, "n=%d" % len(v), fontsize=F(2.4), color=MUTE,
                ha="center", va="top")
    # 1.0 = 借来的模型与目标自己训练的一样好；低于它是损失
    d1.axhline(1.0, color=FAINT, lw=0.7, ls=(0, (3, 2)), zorder=2)
    d1.text(3.44, 1.0, "no loss", fontsize=F(2.3), color=MUTE, ha="right",
            va="bottom")
    d1.set_xlim(-0.55, 3.95)
    d1.set_ylim(-0.34, 1.54)
    d1.set_xticks(range(len(GROUPS)))
    d1.set_xticklabels([g[1] for g in GROUPS], fontsize=F(2.5))
    d1.set_yticks([-0.2, 0.0, 0.5, 1.0])
    frame(d1, ylabel="retention")
    stitle(d1, "retention by trait scale")
    for lbl in d1.get_xticklabels():
        lbl.set_linespacing(1.15)

    # d2 shared lines against shared markers
    d2 = ax_at(70, y0 + 6.8, 47, 28.0)
    pairs = rd("fig4_g_pairs.tsv")
    keep = [r for r in pairs if float(r["jaccard"]) > 0]
    zero = [r for r in pairs if float(r["jaccard"]) == 0]
    if keep:
        d2.scatter([float(r["n_common_lines"]) for r in keep],
                   [float(r["jaccard"]) for r in keep], s=17, color=ACC,
                   linewidths=0, zorder=4)
    if zero:
        d2.scatter([float(r["n_common_lines"]) for r in zero],
                   [float(r["jaccard"]) for r in zero], s=17, facecolor="white",
                   edgecolor=WARN, lw=0.8, zorder=4)
    d2.set_xscale("log")
    d2.set_xlim(150, 12000)
    d2.set_ylim(-0.06, 0.86)
    d2.set_xticks([200, 1000, 5000])
    d2.set_xticklabels(["200", "1k", "5k"])
    d2.set_yticks([0, 0.25, 0.5, 0.75])
    frame(d2, xlabel="lines shared (log)", ylabel="Jaccard of markers")
    stitle(d2, "same lines, different chip")
    if zero:
        d2.text(0.96, 0.22, "%d pairs, 0 markers" % len(zero),
                transform=d2.transAxes, fontsize=F(2.7), color=WARN,
                ha="right", va="top")

    # d3 gain belongs to pairs
    d3 = ax_at(127, y0 + 6.8, 49, 28.0)
    pr = rd("fig4_h_pairs.tsv")
    kp = np.array([float(r["kp90"]) for r in pr])
    g = np.array([float(r["mean_delta"]) for r in pr])
    n = np.array([float(r["n_units"]) for r in pr])
    d3.scatter(kp, g, s=3 + 24 * (n / n.max()), color=ACC, alpha=0.4,
               linewidths=0, zorder=3)
    d3.axhline(0, color=INK, lw=0.6, zorder=2)
    d3.axvline(0.10, color=S.LGREY, lw=0.6, ls=(0, (2, 1.6)), zorder=1)
    d3.set_xlim(-0.04, 0.17)
    d3.set_ylim(-0.10, 0.34)
    d3.set_xticks([0, 0.05, 0.10, 0.15])
    d3.set_yticks([-0.05, 0, 0.1, 0.2, 0.3])
    frame(d3, xlabel="pair kinship kp90", ylabel="pair mean $\\Delta r$")
    stitle(d3, "pooling gain by panel-pair kinship")
    k = sum(1 for r in pr if float(r["mean_delta"]) > 0.05)
    d3.text(0.06, 0.96, "%d of %d >0.05" % (k, len(pr)),
            transform=d3.transAxes, fontsize=F(2.7), color=INK,
            ha="left", va="top")


# ================================================================== e
def panel_e():
    ptitle(0, BAND, "e", "Models against carry-forward")
    e1 = ax_at(8, 36.6, 45, 24.0)
    rows = sorted(rd("fig4_i_env.tsv"), key=lambda r: -float(r["mean_r_model"]))
    ys = np.arange(len(rows))[::-1]
    carry = float(rows[0]["mean_r_carry"])
    for r, y in zip(rows, ys):
        e1.barh(y, float(r["mean_r_model"]), height=0.64, color=COLOR[r["model"]],
                edgecolor="none", zorder=3)
    e1.axvline(carry, color=WARN, lw=0.9, ls=(0, (3, 2)), zorder=4)
    e1.set_yticks(ys)
    e1.set_yticklabels([SHORT[r["model"]] for r in rows], fontsize=F(2.8))
    e1.set_xlim(0, 0.66)
    e1.set_ylim(-0.55, len(rows) - 0.45)
    frame(e1, xlabel="mean $r$", grid_axis="x")
    stitle(e1, "models against carry %.3f" % carry)

    e2 = ax_at(13, 7.0, 40, 18.4)
    d = {r["metric"]: float(r["value"]) for r in rd("fig4_j_calib.tsv")}
    ks = ["r2_before", "r2_after", "r2_oracle"]
    labs = ["before", "after 10%", "oracle"]
    for i, k in enumerate(ks):
        v = d[k]
        e2.plot([0, v], [2 - i, 2 - i], color=S.LGREY, lw=1.8,
                solid_capstyle="butt", zorder=2)
        if k == "r2_oracle":
            e2.scatter(v, 2 - i, s=15, facecolor="white", edgecolor=WARN,
                       lw=0.8, zorder=5)
        else:
            e2.scatter(v, 2 - i, s=15, color=ACC, zorder=4)
        e2.text(v, 2 - i + 0.13, ("%.2f" % v).replace("-", "\u2212"),
                fontsize=F(2.6),
                color=WARN if k == "r2_oracle" else INK,
                ha="center", va="bottom")
    e2.axvline(0, color=INK, lw=0.6, zorder=3)
    e2.set_yticks([0, 1, 2])
    e2.set_yticklabels(labs[::-1], fontsize=F(2.8))
    e2.set_xlim(-0.72, 0.44)
    e2.set_ylim(-0.55, 2.55)
    e2.set_xticks([-0.6, -0.3, 0, 0.3])
    frame(e2, xlabel="calibration $R^2$")
    stitle(e2, "Calibration before and after")
    e2.text(0.02, 0.05, "median $\\Delta r$ = %s"
            % ("%.4f" % d["delta_r"]).replace("-", "\u2212"),
            transform=e2.transAxes, fontsize=F(2.6), color=MUTE,
            ha="left", va="bottom")


# ================================================================== f
def panel_f():
    ptitle(58, BAND, "f", "Prediction gains from pooling")
    f1 = ax_at(69, 36.6, 45, 24.0)
    rows = rd("fig4_k_dcliff.tsv")
    xs = np.arange(len(rows))
    for i, r in enumerate(rows):
        f1.plot([i, i], [float(r["ci_lo"]), float(r["ci_hi"])], color=GREY,
                lw=0.7, zorder=3)
        f1.scatter(i, float(r["mean_delta"]), s=11, color=ACC, zorder=4)
    f1.axhline(0, color=INK, lw=0.6, zorder=2)
    f1.axvline(3.5, color=WARN, lw=0.9, ls=(0, (3, 2)), zorder=1)
    f1.set_xticks(xs)
    f1.set_xticklabels(["0", ".05", ".1", ".15", ".2", ".3", ">.5"],
                       fontsize=F(2.4))
    f1.set_xlim(-0.6, len(rows) - 0.4)
    f1.set_ylim(-0.10, 0.28)
    f1.set_yticks([-0.08, 0, 0.08, 0.16, 0.24])
    frame(f1, xlabel="|Cohen's $d$|", ylabel="$\\Delta r$")
    stitle(f1, "phenotype gate")
    # 虚线是 PH_MAX = 0.20（wheatgs_rules）；不标数值的话读者只能猜它落在
    # .15 与 .2 中间是"0.175"——bins 的刻度是左边界，线在 3.5 才是 0.20。
    f1.text(3.56, -0.094, "0.20", fontsize=F(2.5), color=WARN,
            ha="left", va="bottom")

    f2 = ax_at(78, 7.0, 36, 18.4)
    # 原来这里是"同一对面板两个方向的增益"，与 Fig2 e 右侧完全同源同画法
    # （73 对 → 2 对，WDP/HWWAMP/SpringAM/NSGC）。图 2 已冻结，所以改图 4：
    # 换成合并规则本身的判别力，Fig2 e 没有这块。
    rules = {r["rule"]: r for r in rd("fig4_l_rule.tsv")}
    order2 = ["kp90_only", "r_base_only", "kp90+r_base", "fst+r_base",
              "full_panel_covariates"]
    lab2 = {"kp90_only": "kp90", "r_base_only": "r base",
            "kp90+r_base": "kp90 + r", "fst+r_base": "Fst + r",
            "full_panel_covariates": "full"}
    for i, k in enumerate(order2):
        y = len(order2) - 1 - i
        v = float(rules[k]["auc"])
        f2.plot([0.5, v], [y, y], color=S.LGREY, lw=1.2, zorder=2)
        f2.scatter(v, y, s=14, color=ACC, zorder=4)
        f2.text(v + 0.009, y, "%.2f" % v, fontsize=F(2.5), color=INK,
                va="center", ha="left")
    f2.axvline(0.5, color=INK, lw=0.6, zorder=3)
    f2.set_yticks(np.arange(len(order2)))
    # tick order runs bottom-up; order2 is listed strongest-last
    f2.set_yticklabels([lab2[k] for k in order2[::-1]], fontsize=F(2.5))
    f2.set_xlim(0.44, 0.78)
    f2.set_ylim(-0.55, len(order2) - 0.45)
    f2.set_xticks([0.5, 0.6, 0.7])
    frame(f2, xlabel="AUC for gain > 0, 0.5 = chance", grid_axis="x")
    stitle(f2, "AUC of five merge rules")


# ================================================================== g
def panel_g():
    ptitle(124, BAND, "g", "Ranks by metric and fit time")
    rows = rd("fig4_m_ranks.tsv")
    metrics = ["mean_r", "spearman", "nrmse", "sel10", "cost"]
    label = {"mean_r": "$r$", "spearman": "Sp", "nrmse": "NRMSE",
             "sel10": "SEL", "cost": "cost"}
    rank = {(r["model"], r["metric"]): int(float(r["rank"])) for r in rows}
    M = np.array([[rank[(m, k)] for k in metrics] for m in ORDER], float)
    g1 = ax_at(128, 13.0, 50, 47.0)
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list(
        "rank", ["#1b3f66", "#5b87ab", "#c9d7e2", "#eef2f6"])
    g1.imshow(M, aspect="auto", cmap=cmap, vmin=1, vmax=6.4, zorder=2)
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            g1.text(j, i, "%d" % M[i, j], ha="center", va="center",
                    fontsize=F(2.9), color="white" if M[i, j] <= 2.5 else INK,
                    zorder=3)
    for j in range(M.shape[1] + 1):
        g1.axvline(j - 0.5, color="white", lw=0.6, zorder=4)
    for i in range(M.shape[0] + 1):
        g1.axhline(i - 0.5, color="white", lw=0.6, zorder=4)
    g1.set_xticks(range(len(metrics)))
    g1.set_xticklabels([label[k] for k in metrics], fontsize=F(2.5), rotation=30,
                       ha="right")
    g1.set_yticks(range(len(ORDER)))
    g1.set_yticklabels([SHORT[m] for m in ORDER], fontsize=F(2.7))
    g1.tick_params(length=0, pad=1.4)
    for sp in ("top", "right", "left", "bottom"):
        g1.spines[sp].set_visible(False)
    g1.axvline(3.5, color=WARN, lw=0.9, zorder=5)
    g1.set_ylim(len(ORDER) - 0.5, -0.5)
    g1.text(1.0, -0.62, "accuracy", ha="center", va="bottom", fontsize=F(2.6),
            color=INK)
    g1.text(4.0, -0.62, "cost", ha="center", va="bottom", fontsize=F(2.6),
            color=WARN)
    g1.text(0.0, len(ORDER) + 0.12, "1 = best", fontsize=F(2.5), color=MUTE,
            ha="left", va="top")


# ================================================================== main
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

    y = H
    y -= ROW1
    panel_a(y, ROW1)
    panel_b(y, ROW1)
    y -= GAP + RC
    panel_c(y, RC)
    y -= GAP + RD
    panel_d(y, RD)
    y -= GAP
    # the last band holds three panels side by side, all based at y=0
    assert abs(y - BAND) < 0.01, "row budget drifted: %.2f mm left" % y
    panel_e()
    panel_f()
    panel_g()

    S.save(FIG, out, "Fig4_evaluation", png_dpi=a.png_dpi)
    print("wrote", os.path.join(out, "Fig4_evaluation.pdf"))


if __name__ == "__main__":
    main()
