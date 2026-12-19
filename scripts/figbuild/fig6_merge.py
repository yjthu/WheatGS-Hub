#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Fig 6 -- the merge decision: the rule, the nine pairs it had to judge,
and the two readings that show the rule is not arbitrary.

Four panels:

    a  the rule       input -> four gates -> verdict -> output, with the
                      genotypes-only bypass and the orange pills that mark the
                      three parameters a caller can move
    b  the ledger     the nine directions that were not refused at L1-L3, one
                      row each, with a signed bar for what each was worth
    c  the verdict    73 measured directions, rule verdict against realised gain
    d  the kinship gate   the only knob with an interior optimum

Layout (mm, canvas 180 x 137.5):

    band 1      33.5  a (180 wide)
    band 2      96    b (104) | c (76, top) / d (76, bottom)
    gaps           3
    margins    2.5 top / 2.5 bottom

b used to be 180 mm wide and 60 mm tall: the table filled 97 of those 180 mm and
left white space on both flanks, while c and d sat under it in a 52 mm band.
Turned on its side -- 104 wide, 96 tall, rows 8.6 mm apart -- b gives the right
half to the two readings. a then lost one of its two stacked footnotes (it became
the top-right legend) and its boxes went 22 -> 21 mm, so band 1 is box + one line
instead of box + two, and the canvas is 137.5 mm instead of 147.5.
"""
from __future__ import annotations

import argparse
import os
import sys
from collections import Counter

import numpy as np
import matplotlib
matplotlib.use("Agg")                                       # noqa: E402
import matplotlib.pyplot as plt                             # noqa: E402
from matplotlib.patches import FancyBboxPatch, Rectangle, Polygon  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
import csv                                                  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import figstyle as S                                        # noqa: E402

MM = S.MM
W, H = 180.0, 147.0
A_H, BC_H, GAP = 33.0, 107.0, 2.0
RC_GAP = (2.5, 4.5)          # gaps c-d and d-e
RC_H = (36.0, 33.0, 31.0)   # c, d, e: verdict, phenotype gate, kinship gate
FIG = None
CANVAS = None
DATA = None
FS_TICK = 6.2
FS_LABEL = 6.5
FS_TITLE = 7.8

INK, MUTE, FAINT = "#12283f", "#5a6672", "#9aa7b3"
RULE = "#dfe4ea"
ACC, WARN = "#1b3f66", "#8a6d3b"


# ---------------------------------------------------------------- glyph legend
def _glyph(x, y, kind, colour, size=2.2):
    if kind == "sq":
        CANVAS.add_patch(Rectangle((x, y - size / 2), size, size,
                                   facecolor=colour, edgecolor="none", zorder=6))
    elif kind == "sqo":
        CANVAS.add_patch(Rectangle((x, y - size / 2), size, size, facecolor="white",
                                   edgecolor=MUTE, lw=0.7, ls=(0, (1.1, 0.7)),
                                   zorder=6))
    elif kind == "sqx":
        CANVAS.add_patch(Rectangle((x, y - size / 2), size, size, facecolor=BAD,
                                   edgecolor="none", zorder=6))
        CANVAS.text(x + size / 2, y - 0.05, "x", fontsize=4.8, color="white",
                    ha="center", va="center", zorder=7)
    elif kind == "x":
        CANVAS.text(x + size / 2, y, "\u00d7", fontsize=6.2, color=colour,
                    ha="center", va="center", zorder=6)
    elif kind == "dot":
        CANVAS.plot([x + size / 2], [y], marker="o", ms=2.0, color=colour,
                    linestyle="none", zorder=6)
    elif kind == "bar":
        CANVAS.plot([x, x + size], [y, y], color=colour, lw=2.8,
                    solid_capstyle="butt", zorder=6)
    elif kind == "bubble":
        CANVAS.plot([x + size / 2], [y], marker="o", ms=4.4, color=colour, alpha=0.75,
                    markeredgecolor="white", markeredgewidth=0.3, linestyle="none",
                    zorder=6)
    elif kind == "dash":
        CANVAS.plot([x, x + size], [y, y], color=colour, lw=0.9, ls=(0, (2.4, 1.8)),
                    zorder=6)
    elif kind == "shade":
        CANVAS.add_patch(Rectangle((x, y - size / 2), size, size, facecolor=colour,
                                   alpha=0.28, edgecolor="none", zorder=6))


def legend_row(x, y, items, fs=4.4, pad=3.1, gap=2.4):
    """items: (kind, colour, label). Returns the x after the last item."""
    for kind, colour, label in items:
        _glyph(x, y, kind, colour)
        CANVAS.text(x + pad, y, label, fontsize=fs, color=MUTE, ha="left", va="center")
        x += pad + 0.56 * fs * len(label) * 0.3528 + gap
    return x
GOOD, BAD = "#2c7a4b", "#a8443a"
TINT = "#fbf4ea"

NM = {"T3_WDP": "WDP", "T3_TCAP90K_HWWAMP": "HWWAMP",
      "T3_TCAP90K_SpringAM_panel": "SpringAM",
      "T3_NSGCwheat9K_spring": "NSGC spr", "T3_NSGCwheat9K_winter_fac": "NSGC win",
      "CIMMYT_GCA1205": "GCA1205", "CIMMYT_130K": "130K",
      "T3_TCAP90K_CSRVAL14": "CSRVAL14"}

# b 用的是规则自己的词汇，不改写成近义词
VWORD = {"can_pool": "merge", "passes_but_no_gain": "no gain",
         "same_individuals": "refused", "cannot_tell": "cannot tell"}
VCOL = {"can_pool": GOOD, "passes_but_no_gain": WARN,
        "same_individuals": BAD, "cannot_tell": MUTE}


def F(v):
    return round(max(5.6, 5.6 + (v - 3.0) * 0.75), 2)


def rd(name):
    with open(os.path.join(DATA, name), encoding="utf-8") as fh:
        return list(csv.DictReader(fh, delimiter="\t"))


def num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def ax_at(x, y, w, h):
    ax = FIG.add_axes([x / W, y / H, w / W, h / H])
    ax.set_facecolor("white")
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color(INK)
        ax.spines[sp].set_linewidth(0.8)
    ax.tick_params(labelsize=FS_TICK, length=1.8, pad=1.6, colors=INK)
    return ax


def ptitle(x, y_top, letter, title):
    S.remember(letter, title)
    letter = letter.upper()
    CANVAS.text(max(x, 0.8), y_top, letter, fontsize=8.4, color="black",
                fontweight="bold", va="top", ha="left")
    if os.environ.get("FIG_TITLES", "0") != "0":
        CANVAS.text(x + 6.4, y_top - 0.3, title, fontsize=FS_TITLE, color=INK,
                    fontweight="bold", va="top", ha="left")


def stitle(ax, text, size=None):
    ax.set_title(text, fontsize=size or FS_LABEL, color=INK, pad=2.6)


def frame(ax, xlabel=None, ylabel=None, grid_axis="y"):
    if xlabel:
        ax.set_xlabel(xlabel, fontsize=FS_LABEL, labelpad=2.0, color=INK)
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=FS_LABEL, labelpad=2.0, color=INK)
    if grid_axis:
        ax.grid(axis=grid_axis, color=RULE, lw=0.38, zorder=0)
    ax.set_axisbelow(True)


def wrap(text, chars):
    words, lines, cur = text.split(), [], ""
    for w in words:
        t = (cur + " " + w).strip()
        if len(t) <= chars:
            cur = t
        else:
            if cur:
                lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)
    return "\n".join(lines)


# ================================================================== a
def io_chip(x, y, w, h, title, body, tint="#eef2f6", edge=FAINT, ink=INK,
            size=5.6):
    CANVAS.add_patch(FancyBboxPatch(
        (x, y), w, h, boxstyle="round,pad=0,rounding_size=1.8",
        facecolor=tint, edgecolor=edge, lw=0.7, zorder=2))
    CANVAS.text(x + w / 2, y + h - 1.7, title.upper(), fontsize=5.7, color=MUTE,
                ha="center", va="top", zorder=3)
    CANVAS.text(x + w / 2, y + h - 6.0, body, fontsize=size, color=ink,
                ha="center", va="top", linespacing=1.34, zorder=3)


def flag_pill(xc, y, text, tunable):
    """Orange pill = a parameter the caller can move; plain grey = fixed."""
    if tunable:
        w = len(text) * 1.02 + 2.6
        CANVAS.add_patch(FancyBboxPatch(
            (xc - w / 2, y - 1.5), w, 3.5,
            boxstyle="round,pad=0,rounding_size=1.6", facecolor=TINT,
            edgecolor=WARN, lw=0.5, zorder=3))
        CANVAS.text(xc, y + 0.25, text, fontsize=5.6, color=WARN, ha="center",
                    va="center", zorder=4)
    else:
        CANVAS.text(xc, y + 0.2, text, fontsize=5.6, color=FAINT, ha="center",
                    va="center", zorder=4)


def stage_box(x, y, w, h, r, last=False, dashed=False):
    """dashed=True draws the box itself dashed -- no second outline on top.

    与 Fig5 a 的 trait 闸一致：同色同填，只把边框改成虚线，表示
    「这一门在部分输入下不参与决策」，而不是「这一门有问题」。
    """
    CANVAS.add_patch(FancyBboxPatch(
        (x, y), w, h, boxstyle="round,pad=0,rounding_size=1.8",
        facecolor="#e8eef5" if last else "#f3f6f9",
        edgecolor=INK if last else ACC, lw=0.8, zorder=2,
        linestyle=(0, (2.4, 1.8)) if dashed else "solid"))
    CANVAS.text(x + w / 2, y + h - 1.5, r["stage"].upper(), fontsize=5.8,
                color=MUTE, ha="center", va="top", zorder=3)
    CANVAS.text(x + w / 2, y + h - 5.2, r["rule"], fontsize=8.4, color=INK,
                ha="center", va="top", fontweight="bold", zorder=3)
    flag_pill(x + w / 2, y + h - 10.3, r.get("flag") or "fixed",
              bool(r.get("flag")))
    CANVAS.text(x + w / 2, y + 0.8, wrap(r["why"], int((w - 3.4) / 1.02)),
                fontsize=5.3, color=MUTE, ha="center", va="bottom",
                linespacing=1.24, zorder=3)


def arrow(xa, xb, y, color=FAINT, lw=0.85, head=1.8, hw=1.1):
    CANVAS.plot([xa, xb - head], [y, y], color=color, lw=lw, zorder=1,
                solid_capstyle="butt")
    CANVAS.add_patch(Polygon([[xb, y], [xb - head, y + hw], [xb - head, y - hw]],
                             closed=True, facecolor=color, edgecolor="none",
                             zorder=1))


def panel_a(y0, h):
    """Two entry paths, four gates, one verdict -- and which three knobs move."""
    ptitle(0, y0 + h, "a", "Merge rule and two entry paths")
    rows = rd("fig5_b_flow_merge.tsv")
    bh = 21.0
    yb = y0 + h - 3.5 - bh
    io_chip(0.0, yb, 21.5, bh, "input", "two panels\nphenotypes optional",
            size=5.6)
    # 宽度不等："no shared lines" 在 8.4 pt 下要 24 mm，拉宽 L4 比改字号诚实
    xs, ws = (24.1, 49.7, 74.7, 99.7, 127.9), (23.0, 22.4, 22.4, 25.6, 23.0)
    for i, r in enumerate(rows):
        # L1 是唯一「可以不在决策里」的闸：框自身画成虚线，不再叠一层
        stage_box(xs[i], yb, ws[i], bh, r, last=(i == len(rows) - 1),
                  dashed=(i == 0))
        if i:
            arrow(xs[i] - 2.6 + 0.2, xs[i] - 0.2, yb + bh / 2)
    x_out = xs[-1] + ws[-1] + 2.4
    arrow(xs[-1] + ws[-1] + 0.4, x_out, yb + bh / 2)
    io_chip(x_out, yb, 180.0 - x_out, bh, "output",
            "merge_ok / cannot\nor cannot_tell\n+ gates_used\n"
            "+ \u0394r  (measured path)\n+ genotype_distance", size=5.6,
            tint="#e9f0f6", edge=ACC)

    # 只给基因型的旁路：从 input 下方绕到 L2 底部。离开决策的只有 L1——
    # L2 看共同标记、L3 看亲缘、L4 看「测了谁」，三者都只用基因型，
    # 所以这条线在 L2 之前并回主线，而不是在 L4 之后。
    yB = yb - 4.0
    x2 = xs[1] + ws[1] / 2
    CANVAS.plot([10.75, 10.75], [yb, yB], color=WARN, lw=0.7,
                solid_capstyle="butt")
    CANVAS.plot([10.75, x2], [yB, yB], color=WARN, lw=0.7, solid_capstyle="butt")
    CANVAS.plot([x2, x2], [yB, yb - 0.6], color=WARN, lw=0.7,
                solid_capstyle="butt")
    CANVAS.add_patch(Polygon([[x2, yb - 0.5], [x2 - 0.9, yb - 1.6],
                              [x2 + 0.9, yb - 1.6]], closed=True,
                             facecolor=WARN, edgecolor="none"))
    CANVAS.text(12.2, yB - 1.3,
                "genotypes only: L1 is not evaluated (not a pass); "
                "L2, L3 and L4 still apply", fontsize=5.5, color=WARN,
                ha="left", va="top")
    # 图例放右下角：和旁路说明同一行。右对齐留 3.5 mm 内缩——贴到 180 时
    # 末字正好压在版心线上，看着像出界；也不要对齐 output 框边，因为框本身
    # 就画到 180，文字贴上去同样是贴边。band 高度不变，仍是那一行。
    CANVAS.text(176.5, yB - 1.3,
                "orange, caller-set policy;  grey, fixed by the experimental design", fontsize=5.5, color=MUTE, ha="right",
                va="top")


# ================================================================== b
def panel_b(y0, h):
    """The nine directions L1-L3 did not refuse, and what each was worth."""
    ptitle(0, y0 + h, "b",
           "Gate results and measured gain for nine directions")
    rows = rd("fig5_f_merge_ledger.tsv")

    # 另外 64 个方向被哪道闸拦住——标题下面一行交代分母，免得读者以为只测了 9 对
    vb = rd("fig5_g_verdicts.tsv")
    ref = [r for r in vb if r["group"] == "refused"]
    cnt = Counter(r["blocked_at"].split("_")[0] for r in ref)
    stops = ", ".join("%s (%d)" % (g, cnt[g]) for g in ("L1", "L2", "L3")
                      if cnt.get(g))
    CANVAS.text(2.0, y0 + h - 4.6,
                "%d of %d measured directions;  the other %d were blocked at %s"
                % (len(rows), len(vb), len(ref), stops),
                fontsize=6.0, color=MUTE, ha="left", va="top")

    # ---- 列位置（b 只有 104 mm 宽，全部压在这条带里）
    C_PAIR, C_GATE, DG = 1.6, 31.0, 4.6
    C_KP, C_VER, C_ZERO, C_VAL = 49.5, 57.5, 77.0, 88.0
    ytop = y0 + h - 9.8
    for t, xx in (("target \u2190 donor", C_PAIR), ("kp90", C_KP),
                  ("verdict", C_VER), ("\u0394r vs own (units)", C_ZERO)):
        CANVAS.text(xx, ytop, t, fontsize=5.8, color=MUTE, ha="left", va="bottom")
    for j, g in enumerate(("L1", "L2", "L3", "L4")):
        CANVAS.text(C_GATE + j * DG + 1.6, ytop, g, fontsize=5.8, color=MUTE,
                    ha="center", va="bottom")
    CANVAS.plot([1.6, 103.0], [ytop - 1.4] * 2, color=RULE, lw=0.5)

    rh, sq = 10.0, 3.2
    SC = 35.0                      # mm per unit of delta; zero sits at C_ZERO
    for i, r in enumerate(rows):
        y = ytop - 4.2 - i * rh
        CANVAS.text(C_PAIR, y, "%s \u2190 %s" % (NM.get(r["target"], r["target"]),
                                                 NM.get(r["donor"], r["donor"])),
                    fontsize=7.2, color=INK, ha="left", va="center")
        for j, g in enumerate(("L1", "L2", "L3", "L4")):
            state = r[g]
            col = {"pass": GOOD, "fail": BAD, "na": "#e8ecf0"}[state]
            CANVAS.add_patch(Rectangle((C_GATE + j * DG, y - sq / 2), sq, sq,
                                       facecolor=col, edgecolor="none", zorder=3))
            if state == "fail":
                CANVAS.text(C_GATE + j * DG + sq / 2, y - 0.05, "x", fontsize=4.8,
                            color="white", ha="center", va="center", zorder=4)
        CANVAS.text(C_KP, y, "%.3f" % float(r["depth"]), fontsize=6.8,
                    color=MUTE, ha="left", va="center")

        CANVAS.text(C_VER, y, VWORD[r["verdict"]], fontsize=6.8,
                    color=VCOL[r["verdict"]], ha="left", va="center")

        d = float(r["delta"])
        # +0.078 这一行两边共用 524 条个体：条形画成灰的、数字带剑标，
        # 因为它的池化 CV 拿训练行做了测试，不能当增益引用
        shared = r["verdict"] == "same_individuals"
        bar_col = "#c8ced6" if shared else (GOOD if d > 0 else "#c9a976")
        CANVAS.plot([C_ZERO, C_ZERO + d * SC], [y, y], color=bar_col, lw=3.2,
                    zorder=3, solid_capstyle="butt")
        CANVAS.text(C_VAL, y, ("%+.3f%s (%d)" % (d, "\u2020" if shared else "",
                                                  int(r["n_units"])))
                    .replace("-", "\u2212"),
                    fontsize=6.8, color=MUTE if shared else INK,
                    ha="left", va="center")

    # 零线：所有条形共用一个原点，读的是同一把尺子
    yb = ytop - 4.2 - (len(rows) - 1) * rh
    CANVAS.plot([C_ZERO, C_ZERO], [yb - 1.9, ytop - 1.4], color="#c3ccd5",
                lw=0.4, zorder=2)

    # 按 verdict 分组的细分隔线
    for k in (3, 5, 6):
        yk = ytop - 4.2 - (k + 0.5) * rh
        CANVAS.plot([1.6, 103.0], [yk, yk], color=RULE, lw=0.45, zorder=1)

    legend_row(1.6, y0 + 7.2, [("sq", GOOD, "all units passed"),
                               ("sqx", BAD, "gate failed"),
                               ("sq", "#e8ecf0", "not applicable")], fs=5.2, gap=3.0)
    CANVAS.text(1.6, y0 + 3.2, "kp90, pair kinship",
                fontsize=5.2, color=MUTE, ha="left", va="bottom")


# ================================================================== c
def panel_c(x0, y0, h):
    ptitle(x0, y0 + h, "c", "Verdict against measured gain")
    rows = rd("fig5_g_verdicts.tsv")
    order = ["refused", "same lines", "unmeasured", "passed"]
    ax = ax_at(x0 + 9.5, y0 + 7.0, 56.5, 21.5)
    rng = np.random.default_rng(20261121)
    for i, g in enumerate(order):
        v = [float(r["mean_delta"]) for r in rows if r["group"] == g]
        if not v:
            continue
        x = i + rng.uniform(-0.20, 0.20, len(v))
        col = ACC if g == "passed" else ("#8a6d3b" if g == "refused" else MUTE)
        ax.scatter(x, v, s=9, color=col, alpha=0.55, linewidths=0, zorder=3)
        m = float(np.median(v))
        ax.plot([i - 0.30, i + 0.30], [m, m], color=INK, lw=1.4, zorder=6,
                solid_capstyle="butt")
        if g == "refused":
            # 唯一一个「拒了但本来会赚」的方向：拒得对与拒得贵，必须同时看见
            j = int(np.argmax(v))
            ax.scatter([x[j]], [v[j]], s=26, facecolor="none", edgecolor=BAD,
                       lw=0.7, zorder=7)
            ax.annotate("%d would have gained"
                        % sum(1 for q in v if q > 0.02), xy=(x[j], v[j]),
                        xytext=(0.50, 0.150), fontsize=F(2.5), color=BAD,
                        ha="left", va="center",
                        arrowprops=dict(arrowstyle="-", color=BAD, lw=0.45,
                                        shrinkA=0, shrinkB=2.4))
    # 阴影带的上/下缘就是 ±0.02 本身，再画两条虚线只会与带边重叠、什么也看不见；
    # 参考线取消，含义写进轴标题。
    ax.axhspan(0.02, 0.50, color="#eef3f8", zorder=0)
    ax.axhspan(-0.22, -0.02, color="#f6f1e6", zorder=0)
    ax.axhline(0, color=INK, lw=0.7, zorder=2)
    for yv in (0.02, -0.02):
        # 只留一条极淡的边界线：把「阴影带的边缘」画清楚，不另加参考线
        ax.axhline(yv, color="#c9d2dc", lw=0.35, zorder=1)
    ax.set_xlim(-0.62, 3.55)
    ax.set_ylim(-0.22, 0.50)
    ax.set_xticks(range(len(order)))
    n_of = {g: len([r for r in rows if r["group"] == g]) for g in order}
    ax.set_xticklabels(["refused\n%d" % n_of["refused"],
                        "shared\nlines %d" % n_of["same lines"],
                        "cannot\ntell %d" % n_of["unmeasured"],
                        "passed\n%d" % n_of["passed"]],
                       fontsize=F(2.6), linespacing=1.25)
    ax.set_yticks([-0.2, 0, 0.2, 0.4])
    ax.set_yticklabels(["\u22120.2", "0", "0.2", "0.4"])
    frame(ax, ylabel="measured mean $\\Delta r$")
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch as _Patch
    ax.legend(handles=[Line2D([], [], marker="o", ms=2.4, ls="none", color=ACC,
                              label="one direction"),
                       Line2D([], [], color=ACC, lw=2.8, label="median"),
                       _Patch(facecolor=ACC, alpha=0.28, edgecolor="none",
                              label="|\u0394r| > 0.02")],
              loc="lower left", bbox_to_anchor=(0.0, 1.01), ncol=3, frameon=False,
              fontsize=5.2, handlelength=1.5, handletextpad=0.5,
              labelspacing=0.3, borderaxespad=0.0, columnspacing=1.2)
    # 三处文字从数据算：写死过一次就会和数据脱钩（64 / 40 / 6 都可能变）
    n_pass = len([r for r in rows if r["group"] == "passed"])
    n_win = len([r for r in rows if r["group"] == "passed"
                 and float(r["mean_delta"]) > 0.02])
    n_ref = len([r for r in rows if r["group"] == "refused"])
    n_lose = len([r for r in rows if r["group"] == "refused"
                  and float(r["mean_delta"]) < -0.02])
    ax.text(0.03, 0.955, "%d of %d gain" % (n_win, n_pass),
            transform=ax.transAxes, fontsize=F(2.6), color=ACC, ha="left",
            va="top")
    ax.text(0.03, 0.04, "%d of %d lose" % (n_lose, n_ref),
            transform=ax.transAxes, fontsize=F(2.6), color=WARN, ha="left",
            va="bottom")


# ================================================================== d
def panel_d(x0, y0, h):
    """L1, the phenotype gate: pooling gain across |d| bins."""
    ptitle(x0, y0 + h, "d", "Phenotype threshold and pooling gain")
    rows = rd("fig4_k_dcliff.tsv")
    ax = ax_at(x0 + 9.5, y0 + 8.0, 56.5, 20.3)
    y = np.array([float(r["mean_delta"]) for r in rows])
    lo = np.array([float(r["ci_lo"]) for r in rows])
    hi = np.array([float(r["ci_hi"]) for r in rows])
    x = np.arange(len(rows))
    for i in range(len(rows)):
        ax.plot([i, i], [lo[i], hi[i]], color=ACC, lw=0.9, zorder=2,
                solid_capstyle="butt")
        ax.plot([i - 0.10, i + 0.10], [lo[i], lo[i]], color=ACC, lw=0.8,
                zorder=2)
        ax.plot([i - 0.10, i + 0.10], [hi[i], hi[i]], color=ACC, lw=0.8,
                zorder=2)
        ax.scatter(x[i], y[i], s=17, color=ACC, edgecolor="white", lw=0.45,
                   zorder=4)
    ax.axhline(0, color=INK, lw=0.7, zorder=2)
    ax.axvline(3.5, color=WARN, lw=0.9, ls=(0, (2.4, 1.8)), zorder=1)
    ax.text(3.42, 0.265, "0.20 default", fontsize=F(2.5), color=WARN,
            ha="right", va="top")
    ax.set_xlim(-0.6, 6.6)
    ax.set_ylim(-0.085, 0.275)
    ax.set_xticks(x)
    ax.set_xticklabels(["0\u20130.05", "0.05\u20130.10", "0.10\u20130.15",
                        "0.15\u20130.20", "0.20\u20130.30", "0.30\u20130.50",
                        ">0.50"], fontsize=5.2, rotation=35, ha="right",
                       rotation_mode="anchor")
    ax.set_yticks([0, 0.1, 0.2])
    ax.set_yticklabels(["0", "0.1", "0.2"])
    frame(ax, xlabel="$|d|$ bin (target vs donor phenotype)",
          ylabel="mean pooling $\\Delta r$")


# ================================================================== e
def panel_e(x0, y0, h):
    ptitle(x0, y0 + h, "e", "Kinship threshold and retained units")
    rows = rd("fig6_d_kp90.tsv")
    ax = ax_at(x0 + 9.5, y0 + 8.0, 56.5, 17.5)
    x = [float(r["threshold"]) for r in rows]
    y = [float(r["mean_delta_kept"]) for r in rows]
    n = [int(r["n_kept"]) for r in rows]
    ax.plot(x, y, color=S.LGREY, lw=0.9, zorder=2, solid_capstyle="butt")
    sizes = 4 + 30 * (np.array(n, float) / max(n))
    for xi, yi, ni, si in zip(x, y, n, sizes):
        ax.scatter(xi, yi, s=si, color=ACC if ni >= 300 else WARN, alpha=0.75,
                   edgecolor="white", lw=0.35, zorder=4)
    ax.axhline(0, color=INK, lw=0.7, zorder=2)
    ax.axvline(0.10, color=WARN, lw=0.9, ls=(0, (2.4, 1.8)), zorder=1)
    ax.legend(handles=[Line2D([], [], marker="o", ms=5.0, ls="none", color=ACC,
                              alpha=0.75, label="\u2265 300 units"),
                       Line2D([], [], marker="o", ms=2.6, ls="none", color=WARN,
                              alpha=0.75, label="< 300 units"),
                       Line2D([], [], color=WARN, lw=0.9, ls=(0, (2.4, 1.8)),
                              label="0.10 default")],
              loc="lower left", frameon=False, fontsize=4.8, handlelength=1.4,
              handletextpad=0.5, labelspacing=0.22, borderaxespad=0.15)
    best = max(rows, key=lambda r: float(r["mean_delta_kept"]))
    ax.annotate("0.10: %+.3f\n%d kept, %.0f%% positive"
                % (float(best["mean_delta_kept"]), int(best["n_kept"]),
                   100 * float(best["share_positive_kept"])),
                xy=(0.10, float(best["mean_delta_kept"])),
                xytext=(0.111, 0.140), fontsize=F(2.5), color=WARN,
                ha="left", va="center", linespacing=1.35,
                arrowprops=dict(arrowstyle="-", color=WARN, lw=0.5,
                                shrinkA=0, shrinkB=3))
    turn = [r for r in rows if abs(float(r["threshold"]) - 0.12) < 1e-6][0]
    ax.annotate("0.12: \u2212%.3f \u00b7 %d units"
                % (abs(float(turn["mean_delta_kept"])), int(turn["n_kept"])),
                xy=(0.12, float(turn["mean_delta_kept"])),
                xytext=(0.170, -0.082), fontsize=F(2.5), color=WARN,
                ha="right", va="center", linespacing=1.35,
                arrowprops=dict(arrowstyle="-", color=WARN, lw=0.5,
                                shrinkA=0, shrinkB=3))
    ax.set_xlim(0.052, 0.172)
    ax.set_ylim(-0.155, 0.185)
    ax.set_xticks([0.06, 0.08, 0.10, 0.12, 0.15])
    ax.set_yticks([-0.04, 0, 0.04, 0.08, 0.12])
    ax.set_yticklabels(["\u22120.04", "0", "0.04", "0.08", "0.12"])
    frame(ax, xlabel="kinship threshold (kp90)",
          ylabel="mean $\\Delta r$ retained")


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

    y = H - 2.5
    y -= A_H
    panel_a(y, A_H)
    panel_b(2.5, BC_H)
    hc, hd, he = RC_H
    gcd, gde = RC_GAP
    rtop = H - 2.5 - A_H - GAP
    assert abs((rtop - 2.5) - (hc + hd + he + gcd + gde)) < 0.01, \
        "right column budget drifted: %.2f mm" % (rtop - 2.5)
    panel_c(107.5, rtop - hc, hc)
    panel_d(107.5, rtop - hc - gcd - hd, hd)
    panel_e(107.5, 2.5, he)

    S.save(FIG, out, "Fig6_merge", png_dpi=a.png_dpi)
    print("wrote", os.path.join(out, "Fig6_merge.pdf"))


if __name__ == "__main__":
    main()
