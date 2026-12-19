#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Fig 5: the match decision -- the rule, three chains, and what coverage costs.

    a  match chain   five gates on top, then the half that is usually missing:
                     the artifact catalogue, the caller's pick, the prediction
    b  SWWpanel      one dataset in three zones: the query and the pack it was
                     given, the catalogue the pack offers, and per trait the
                     catalogue r / the cross-panel r / the pack's own CV
    c  NSGC spring   the same three zones
    d  CIMMYT 130K   the same three zones
    e  coverage      what moving the gate costs, in three readings: the mean and
                     range per level, the per-trait curves, and the share of the
                     panel's own CV that survives

Row budget (mm, canvas 180 x 206):

    band 1  50.0   a (180)
    band 2  94.5   b | c | d (180, 31.5 each)
    band 3  45.0   e (three sub-plots)
    gaps     3.0 / 8.0 (the wide one carries the b-d legend, so it cannot be
             mistaken for e's key)
    margins  3.0 top / 3.0 bottom

Encoding is shared across b-d and stated once in the bottom legend: a small dot
is one artifact on offer, a hollow circle is the artifact that was taken, a
filled dot is what it delivered on the query, a green square is the pack trained
on the target itself. Orange marks a parameter the caller can move.
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
from collections import defaultdict

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Polygon, Rectangle

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import figstyle as S                                      # noqa: E402

MM = S.MM
W, H = 180.0, 170.6
B1, B2, B3 = 50.0, 28.0, 38.0
GAP = 4.4            # c/d 与 e/f 之间
GAP_AB = 2.0         # a 与 b 之间
LEG = 6.0                    # 图例带，夹在 b 与 c/d 之间
CW = (W - 2.8 - 4.0) / 2.0   # 2x2 每格宽（86.6 mm）
CX = (1.4, 1.4 + CW + 4.0)   # 左右两格的左边界
FIG = None
CANVAS = None
DATA = None
FS_TICK = 6.2
FS_LABEL = 6.5
FS_TITLE = 7.8

INK, MUTE, FAINT = "#12283f", "#5a6672", "#9aa7b3"

_DENY = ['SERVED', 'REFUSED', '11 = 42 delivered', 'gate missed']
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
GOOD, BAD = "#2c7a4b", "#a8443a"
TINT = "#fbf4ea"
GREY = S.GREY

TRAIT_SHORT = {
    "Grain yield - kg/ha": "grain yield",
    "Grain weight - 1000 kernels - g/1000 grain": "1000-kernel wt",
    "Grain weight per spike - g": "wt per spike",
    "Grain number per spike - grain/spike": "grain per spike",
    "Glaucousness - 1-9 Glaucousness Rating": "glaucousness",
    "LDG": "lodging", "YLD": "grain yield", "TKW": "1000-kernel wt",
    "HD": "heading", "GPC": "protein",
}
CAND = {"MERGED_WDP_plus_SpringAM_panel": "WDP + SpringAM",
        "MERGED_WDP_plus_HWWAMP": "WDP + HWWAMP",
        "CIMMYT_GCA1205": "GCA1205"}

FLOOR = 0.50          # 我们愿意把门放松到的最低值（政策，不是拟合出来的）
DELIVERY = 0.90       # 交付默认门

TRAIT_NARROW = {
    "Grain yield - kg/ha": "yield",
    "Grain weight - 1000 kernels - g/1000 grain": "kernel wt",
    "Grain weight per spike - g": "wt/spike",
    "Grain number per spike - grain/spike": "grain/spike",
    "Glaucousness - 1-9 Glaucousness Rating": "glauc.",
    "Lodging incidence - 0-9 percentage scale": "lodging",
    "LDG": "lodging", "YLD": "yield", "TKW": "TKW", "HD": "heading",
    "GPC": "protein",
}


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
    S.remember(letter, title)
    letter = letter.upper()
    CANVAS.text(max(x, 0.8), y_top, letter, fontsize=8.4, color="black", fontweight="bold",
                va="top", ha="left")
    if os.environ.get("FIG_TITLES", "1") != "0":
        CANVAS.text(x + 6.4, y_top - 0.3, title, fontsize=FS_TITLE, color=INK,
                    fontweight="bold", va="top", ha="left")


def stitle(ax, text, color=INK, size=None):
    ax.set_title(text, fontsize=size or FS_LABEL, color=color, pad=2.2)


def frame(ax, xlabel=None, ylabel=None, grid=True):
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_visible(True)
        ax.spines[sp].set_color(INK)
        ax.spines[sp].set_linewidth(0.75)
    ax.tick_params(labelsize=FS_TICK, length=1.4, pad=1.2, colors=INK)
    if xlabel:
        ax.set_xlabel(xlabel, fontsize=FS_LABEL, labelpad=1.8, color=INK)
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=FS_LABEL, labelpad=1.8, color=INK)
    if grid:
        ax.grid(axis="x", color=RULE, lw=0.35, zorder=0)
        ax.grid(axis="y", color=RULE, lw=0.35, zorder=0)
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
            size=6.0):
    CANVAS.add_patch(FancyBboxPatch(
        (x, y), w, h, boxstyle="round,pad=0,rounding_size=1.8",
        facecolor=tint, edgecolor=edge, lw=0.8, zorder=2))
    CANVAS.text(x + w / 2, y + h - 1.7, title.upper(), fontsize=5.8, color=MUTE,
                ha="center", va="top", zorder=3)
    CANVAS.text(x + w / 2, y + h - 6.2, body, fontsize=size, color=ink,
                ha="center", va="top", linespacing=1.32, zorder=3)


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


def stage_box(x, y, w, h, r, dashed=False):
    CANVAS.add_patch(FancyBboxPatch(
        (x, y), w, h, boxstyle="round,pad=0,rounding_size=1.8",
        facecolor="#f3f6f9", edgecolor=ACC, lw=0.8, zorder=2,
        linestyle=(0, (2.4, 1.8)) if dashed else "solid"))
    CANVAS.text(x + w / 2, y + h - 1.5, r["stage"].upper(), fontsize=5.8,
                color=MUTE, ha="center", va="top", zorder=3)
    CANVAS.text(x + w / 2, y + h - 5.2, r["rule"], fontsize=8.4, color=INK,
                ha="center", va="top", fontweight="bold", zorder=3)
    flag_pill(x + w / 2, y + h - 10.1, r.get("flag") or "fixed",
              bool(r.get("flag")))
    CANVAS.text(x + w / 2, y + 0.8, wrap(r["why"], int((w - 3.4) / 1.02)),
                fontsize=5.3, color=MUTE, ha="center", va="bottom",
                linespacing=1.24, zorder=3)


def arrow(xa, xb, y, color=FAINT, lw=0.85, head=1.8, hw=1.1):
    """Arrow from xa to xb; points the way xb lies, so it works both directions."""
    d = 1.0 if xb > xa else -1.0
    CANVAS.plot([xa, xb - d * head], [y, y], color=color, lw=lw, zorder=1,
                solid_capstyle="butt")
    CANVAS.add_patch(Polygon([[xb, y],
                              [xb - d * head, y + hw],
                              [xb - d * head, y - hw]], closed=True,
                             facecolor=color, edgecolor="none", zorder=1))


def panel_a(y0, h):
    """The chain in two rows; the only fork is named in the note at the foot."""
    ptitle(0, y0 + h, "a", "Panel matching rule and delivery path")
    rows = rd("fig5_a_flow_match.tsv")
    bh = 18.0
    y1 = y0 + 28.2
    y2 = y0 + 7.4

    # ---- row 1: input, four gates, the matched pack
    io_chip(1.4, y1, 18.0, bh, "input", "a genotype file\n(+ phenotypes)",
            size=5.9)
    xs = (22.4, 51.4, 77.9, 104.4)
    ws = (26.0, 23.5, 23.5, 23.5)
    for i, r in enumerate(rows[:4]):
        stage_box(xs[i], y1, ws[i], bh, r, dashed=(r["stage"] == "trait"))
        if i == 0:
            arrow(xs[i] - 3.0 + 0.4, xs[i] - 0.6, y1 + bh / 2)
        else:
            arrow(xs[i] - 3.0 + 0.4, xs[i] - 0.6, y1 + bh / 2)
    arrow(xs[3] + ws[3] + 0.4, xs[3] + ws[3] + 2.4, y1 + bh / 2)
    io_chip(130.9, y1, 47.7, bh, "matched",
            "ranked packs, tier then donor score\nhashes on a ticket",
            tint="#e9f0f6", edge=ACC, size=6.0)

    # ---- row 2 (right to left): catalogue, pick, predict, predictions
    xa, wa = 118.0, 60.6
    CANVAS.add_patch(FancyBboxPatch(
        (xa, y2), wa, bh, boxstyle="round,pad=0,rounding_size=1.8",
        facecolor="#f3f6f9", edgecolor=ACC, lw=0.8, zorder=2))
    CANVAS.text(xa + wa / 2, y2 + bh - 1.6, "ARTIFACT CATALOGUE", fontsize=5.8,
                color=MUTE, ha="center", va="top", zorder=3)
    shades = ["#c9d7e4", "#a9bfd3", "#7f9cb8", "#5b87ab", "#3d6b93", "#c9d7e4"]
    for rr in range(3):
        for cc in range(6):
            CANVAS.add_patch(Rectangle(
                (xa + 3.4 + cc * 4.5, y2 + 2.8 + rr * 3.4), 3.7, 2.6,
                facecolor=shades[(rr * 2 + cc) % 6], edgecolor="white",
                lw=0.5, zorder=3))
    CANVAS.text(xa + 31.6, y2 + 9.6, "one cell = one artifact", fontsize=5.6,
                color=INK, ha="left", va="center", zorder=3)
    CANVAS.text(xa + 31.6, y2 + 6.3, "traits \u00d7 models,", fontsize=5.6,
                color=INK, ha="left", va="center", zorder=3)
    CANVAS.text(xa + 31.6, y2 + 3.2, "each with its own r", fontsize=5.6,
                color=INK, ha="left", va="center", zorder=3)

    io_chip(88.4, y2, 26.0, bh, "model selection",
            "trait and model\n(and the budget)")
    io_chip(57.0, y2, 27.0, bh, "predict",
            "on the markers\nthe query carries")
    CANVAS.add_patch(FancyBboxPatch(
        (25.4, y2), 27.2, bh, boxstyle="round,pad=0,rounding_size=1.8",
        facecolor="#e9f0f6", edgecolor=ACC, lw=0.8, zorder=2))
    CANVAS.text(25.4 + 13.6, y2 + bh - 1.7, "PREDICTIONS", fontsize=5.8,
                color=MUTE, ha="center", va="top", zorder=3)
    CANVAS.text(25.4 + 13.6, y2 + bh - 5.6, "one column\nper artifact",
                fontsize=5.8, color=INK, ha="center", va="top",
                linespacing=1.3, zorder=3)
    CANVAS.add_patch(Rectangle(
        (27.6, y2 + 0.9), 23.0, 4.2, facecolor="none", edgecolor=WARN,
        lw=0.6, ls=(0, (2.2, 1.6)), zorder=3))
    CANVAS.text(39.1, y2 + 3.0, "observed phenotypes", fontsize=5.2,
                color=WARN, ha="center", va="center", zorder=4)

    arrow(117.6, 114.8, y2 + bh / 2)
    arrow(88.0, 84.4, y2 + bh / 2)
    arrow(56.6, 53.0, y2 + bh / 2)
    for xb in (22.6, 23.4):
        CANVAS.plot([xb, xb], [y2 + bh / 2 - 2.1, y2 + bh / 2 + 2.1],
                    color=INK, lw=1.0, zorder=3, solid_capstyle="butt")

    # row1 出口 → row2 入口
    xc = xa + wa / 2
    CANVAS.plot([xc, xc], [y1, y2 + bh + 2.0], color=FAINT, lw=0.9,
                solid_capstyle="butt")
    CANVAS.add_patch(Polygon([[xc, y2 + bh + 0.6], [xc - 1.1, y2 + bh + 2.3],
                              [xc + 1.1, y2 + bh + 2.3]], closed=True,
                             facecolor=FAINT, edgecolor="none"))

    # ---- 两行脚注：三行在 5.5 pt 下只剩 2.1 mm 行距，挤在一起
    CANVAS.text(1.4, y0 + 4.2,
                "orange, caller-set;  grey, fixed by design;  dashed gate, skipped if no trait is named",
                fontsize=5.5, color=MUTE, ha="left", va="bottom")
    CANVAS.text(1.4, y0 + 0.9,
                "gate missed \u2192 loosen it or self-train "
                "(green squares in c\u2013f);  a real query stops at the predictions",
                fontsize=5.5, color=MUTE, ha="left", va="bottom")


# ================================================================== b
def panel_served(y0, h):
    """The eleven panels outside the library, laid out as two columns.

    Every row is one panel, a bar for the coverage it actually gets, and either
    the borrowed r it was served or the accuracy its own RR-BLUP reaches. The
    ledger is exhaustive by construction -- 42 delivered packs minus the 31 that
    carry a model -- so no panel is picked to flatter the tool.
    """
    ptitle(0, y0 + h, "b",
           "Coverage and service decision for eleven panels outside the library")
    rows = rd("fig5_served.tsv")
    order = ["T3_TCAP90K_SWWpanel", "T3_NSGCwheat9K_spring",
             "T3_NSGCwheat9K_winter_fac", "CIMMYT_130K",
             "IARI_35K", "OV-P1", "SC224", "OV-J1"]
    by = {r["panel"]: r for r in rows}
    cols = ((1.4, [r for r in order[:4]]), (92.0, [r for r in order[4:]]))
    heads = ("SERVED  \u00b7  4 of 11", "REFUSED  \u00b7  4 of 11")
    for (xc, group), head in zip(cols, heads):
        CANVAS.text(xc, y0 + 22.2, head, fontsize=5.6, color=MUTE,
                    ha="left", va="bottom")
        CANVAS.plot([xc, xc + 84.0], [y0 + 21.4] * 2, color=RULE, lw=0.5)
        for i, key in enumerate(group):
            r = by[key]
            yy = y0 + 17.2 - i * 4.3
            cov = num(r["served_coverage"] if r["served_coverage"]
                      else r["best_coverage"])
            ok = r["status"] == "scored"
            CANVAS.text(xc, yy, r["label"], fontsize=6.0, color=INK, ha="left",
                        va="center")
            b0, b1 = xc + 21.0, xc + 55.0
            CANVAS.plot([b0, b1], [yy, yy], color=RULE, lw=2.8, zorder=2,
                        solid_capstyle="butt")
            CANVAS.plot([b0, b0 + cov * (b1 - b0)], [yy, yy],
                        color=ACC if ok else "#9aa7b3", lw=2.8, zorder=3,
                        solid_capstyle="butt")
            CANVAS.plot([b0 + FLOOR * (b1 - b0)] * 2, [yy - 1.5, yy + 1.5],
                        color=INK, lw=0.7, zorder=4)
            CANVAS.plot([b0 + DELIVERY * (b1 - b0)] * 2, [yy - 1.5, yy + 1.5],
                        color=WARN, lw=0.6, ls=(0, (1.8, 1.3)), zorder=4)
            CANVAS.text(b1 + 1.4, yy, "%.2f" % cov, fontsize=5.6,
                        color=ACC if ok else MUTE, ha="left", va="center")
            if ok:
                txt = "%+.2f to %+.2f" % (num(r["borrowed_lo"]),
                                          num(r["borrowed_hi"]))
                CANVAS.text(xc + 63.0, yy, txt.replace("-", "\u2212"),
                            fontsize=5.6, color=ACC, ha="left", va="center")
            elif r["self_train_cv"]:
                CANVAS.text(xc + 63.0, yy,
                            "own %.2f" % num(r["self_train_cv"]),
                            fontsize=5.6, color=GOOD, ha="left", va="center")
    CANVAS.text(1.4, y0 + 0.9,
                "11 = 42 delivered packs \u2212 31 that carry a model",
                fontsize=5.4, color=MUTE, ha="left", va="bottom")
    CANVAS.text(92.0, y0 + 0.6,
                "tick = the 0.50 floor, dashed = the 0.90 gate;  "
                "3 more are not shown",
                fontsize=5.4, color=MUTE, ha="left", va="bottom")


# ================================================================== c / d / e / f
def lane(x0, y0, h, letter, name, led, offer, lanes, cov):
    """One outside panel in a 2x2 cell: what it asked with, what came back, and
    per trait the catalogue span, the artifact taken, the cross-panel r and the
    panel's own CV -- all on one shared r axis so the four can be read together.
    """
    ptitle(x0, y0 + h, letter, "%s borrowing %s" % (
        name, CAND.get(led["returned"], led["returned"])))
    rows = sorted([r for r in lanes if r["query"] == led["query"]],
                  key=lambda r: -num(r["own"]))

    # ---- subtitle: how big the query is, and the coverage gauge on the right
    CANVAS.text(x0, y0 + h - 5.4, "%s markers  \u00b7  %d traits" % (
        format(int(led["n_markers"]), ","), len(rows)), fontsize=6.0,
        color=MUTE, ha="left", va="top")
    CANVAS.text(x0 + 42.0, y0 + h - 5.4, "cov", fontsize=5.6, color=FAINT,
                ha="left", va="top")
    g0, g1, yg = x0 + 48.0, x0 + 76.0, y0 + h - 6.6
    CANVAS.plot([g0, g1], [yg, yg], color=RULE, lw=2.6, zorder=2,
                solid_capstyle="butt")
    cv = num(led["served_coverage"])
    CANVAS.plot([g0 + FLOOR * (g1 - g0), g0 + cv * (g1 - g0)], [yg, yg],
                color=ACC, lw=2.6, zorder=3, solid_capstyle="butt")
    CANVAS.plot([g0 + FLOOR * (g1 - g0)] * 2, [yg - 1.4, yg + 1.4], color=INK,
                lw=0.7, zorder=4)
    CANVAS.plot([g0 + DELIVERY * (g1 - g0)] * 2, [yg - 1.4, yg + 1.4],
                color=WARN, lw=0.6, ls=(0, (1.8, 1.3)), zorder=4)
    CANVAS.text(g1 + 1.6, yg, "%.3f" % cv, fontsize=6.2, color=ACC, ha="left",
                va="center")

    # ---- traits: one r axis for all four rows
    a0, a1 = x0 + 19.5, x0 + 67.0
    lo, hi = -0.15, 1.0
    y_ax = y0 + 3.4
    CANVAS.plot([a0, a1], [y_ax, y_ax], color=INK, lw=0.7, zorder=2)
    for t in (0.0, 0.5, 1.0):
        xx = a0 + (t - lo) / (hi - lo) * (a1 - a0)
        CANVAS.plot([xx, xx], [y_ax, y_ax - 0.9], color=INK, lw=0.5, zorder=2)
        CANVAS.text(xx, y_ax - 1.1, "%.1f" % t, fontsize=5.8, color=MUTE,
                    ha="center", va="top")
    CANVAS.text(x0, y0 + 0.4, "$r$", fontsize=5.8, color=MUTE, ha="left",
                va="bottom")

    top = y0 + h - 10.6
    bot = y_ax + 2.4
    # 行距设上界再整组居中：4 行的格不再被拉成 9.5 mm，5 行的格也不会挤
    step = min(7.0, (top - bot) / max(1, len(rows) - 1))
    span = step * (len(rows) - 1)
    y_first = top - (top - bot - span) / 2.0
    for i, r in enumerate(rows):
        yy = y_first - i * step
        CANVAS.text(x0, yy, TRAIT_NARROW.get(r["trait"], r["trait"][:11]),
                    fontsize=6.2, color=INK, ha="left", va="center")
        vals = sorted([num(o["r"]) for o in offer
                       if o["query"] == led["query"] and o["trait"] == r["trait"]
                       and num(o["r"]) is not None])
        px = lambda v: a0 + (v - lo) / (hi - lo) * (a1 - a0)
        if len(vals) > 1:
            CANVAS.plot([px(vals[0]), px(vals[-1])], [yy, yy], color="#ccd6df",
                        lw=2.8, zorder=2, solid_capstyle="round")
        e, d, o = num(r["expected"]), num(r["delivered"]), num(r["own"])
        if o is not None:
            CANVAS.scatter(px(o), yy, s=9, marker="s", color=GOOD, linewidths=0,
                           zorder=4)
        if e is not None:
            CANVAS.scatter(px(e), yy, s=10, facecolor="white", edgecolor=INK,
                           lw=0.75, zorder=5)
        if d is not None:
            CANVAS.scatter(px(d), yy, s=12, color=ACC, linewidths=0, zorder=6)
            CANVAS.text(a1 + 2.4, yy, ("%+.3f" % d).replace("-", "\u2212"),
                        fontsize=6.2, color=INK, ha="left", va="center")


# ================================================================== legend
def shared_legend(y):
    """One key for the four 2x2 cells, drawn with the real marks."""
    items = [
        (1.4, "span", None, 0, "catalogue span, one end per model"),
        (54.0, "circle", None, 11.0, "the artifact taken"),
        (94.0, "dot", ACC, 14.0, "cross-panel $r$"),
        (128.0, "square", GOOD, 11.0, "target-panel 5-fold CV"),
    ]
    for x, kind, col, size, label in items:
        if kind == "span":
            CANVAS.plot([x, x + 7.0], [y, y], color="#ccd6df", lw=2.8,
                        solid_capstyle="round", zorder=4)
            x = x + 7.0
        elif kind == "dot":
            CANVAS.scatter(x, y, s=size, color=col, linewidths=0, zorder=4)
        elif kind == "circle":
            CANVAS.scatter(x, y, s=size, facecolor="white", edgecolor=INK,
                           lw=0.8, zorder=5)
        else:
            CANVAS.scatter(x, y, s=size, marker="s", color=col, linewidths=0,
                           zorder=4)
        CANVAS.text(x + 2.6, y, label, fontsize=5.7, color=MUTE, ha="left",
                    va="center")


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

    led = {r["query"]: r for r in rd("fig5_c_match_ledger.tsv")}
    lanes = rd("fig5_c_lanes.tsv")
    offer = rd("fig5_c_offer.tsv")
    cov = rd("fig5_c_coverage.tsv")
    NAMES = {"T3_TCAP90K_SWWpanel": "SWWpanel",
             "T3_NSGCwheat9K_spring": "NSGC spring",
             "T3_NSGCwheat9K_winter_fac": "NSGC winter",
             "CIMMYT_130K": "CIMMYT 130K"}
    ORDER = ("T3_TCAP90K_SWWpanel", "T3_NSGCwheat9K_spring",
             "T3_NSGCwheat9K_winter_fac", "CIMMYT_130K")

    y = H - 2.5
    y -= B1
    panel_a(y, B1)

    y -= GAP_AB + B2
    panel_served(y, B2)

    y -= LEG
    shared_legend(y + LEG / 2.0)

    # 2x2：上排 c | d，下排 e | f
    for row in range(2):
        ly = y - B3
        for col in range(2):
            i = row * 2 + col
            q = ORDER[i]
            lane(CX[col], ly, B3, "cdef"[i], NAMES[q], led[q], offer, lanes, cov)
        y = ly
        if row == 0:
            y -= GAP

    assert abs(y - 1.7) < 0.06, "row budget drifted: %.2f mm left" % y

    S.save(FIG, out, "Fig5_match", png_dpi=a.png_dpi)
    print("wrote", os.path.join(out, "Fig5_match.pdf"))


if __name__ == "__main__":
    main()
