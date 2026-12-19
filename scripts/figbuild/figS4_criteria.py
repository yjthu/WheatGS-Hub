#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Fig. S4 -- what the merge rules of Fig. 6 rest on.

    a  how much of the gain one panel distance explains (four distances, linear R^2)
    b  units surviving each gate (856 -> 186 -> 184 -> 178) and the directions they sit in
    c  where the 856 units stop before the phenotype gate
    d  the one pair that shares individuals (L4)

Two counting units appear here and must not be conflated:
  unit      = (target, donor, trait) triplet, 856 of them
  direction = (target, donor), 73 of them, each carrying one or more units
(b) is the only panel where both appear, and its two axes are labelled with
their own unit rather than aligned.

NOTE the L2 shown in (b) is **same marker platform**. It is NOT the L2 of
`wheatgs_integrate` (shared markers >= MIN_ALIGN = 1,000). Same letter, two
meanings; see the caption.
"""
from __future__ import annotations

import argparse
import csv
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")                                       # noqa: E402
import matplotlib.pyplot as plt                             # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import figstyle as S                                        # noqa: E402

MM = S.MM
W, H = 180.0, 112.0
FIG = None
CANVAS = None
DATA = None
INK, MUTE, FAINT = "#12283f", "#5a6672", "#c3ccd3"
ACC, WARN, GOOD = "#2e7fbf", "#b0562e", "#2c7a4b"
DCOL = {"kp90": "#1b3f66", "fst": "#2e7fbf", "nei": "#6ba3cf",
        "jaccard": "#b0562e"}
DLAB = {"kp90": "kp90", "fst": "Fst", "nei": "Nei",
        "jaccard": "marker Jaccard"}
CCOL = {"R3": GOOD, "R3_too_few": "#e0a33c", "R4_not_comparable": "#a8443a"}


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
        ax.spines[sp].set_linewidth(0.5)
    ax.tick_params(labelsize=5.6, length=1.3, pad=1.2, colors=INK)
    return ax


def ptitle(x, y, letter, title):
    S.remember(letter, title)
    letter = letter.upper()
    CANVAS.text(x, y, letter, fontsize=8.4, color="black",
                fontweight="bold", va="top", ha="left")
    if os.environ.get("FIG_TITLES", "1") != "0":
        CANVAS.text(x + 5.2, y - 0.3, title, fontsize=7.8, color=INK,
                    fontweight="bold", va="top", ha="left")


def panel_a(x0, y0, w, h):
    """四种距离对 Δr 的线性 R²；空心点 = 只用过门 178 个单元。"""
    rows = rd("figS4_a_distances.tsv")
    ptitle(x0 - 13.0, y0 + h + 8.5, "a",
           "Linear explanatory power of four distances")
    ax = ax_at(x0, y0, w, h)
    ys = np.arange(len(rows))[::-1]
    for y, r in zip(ys, rows):
        x_all = float(r["r2_all"])
        c = DCOL[r["metric"]]
        ax.plot([0, x_all], [y, y], color=c, lw=1.1, solid_capstyle="butt",
                zorder=2)
        ax.scatter([x_all], [y], s=11, color=c, zorder=3, linewidths=0)
        x_sub = (float(r["r2_passed"])
                 if r["r2_passed"] not in ("", "None") else None)
        if x_sub is not None:
            ax.scatter([x_sub], [y], s=9, facecolor="white",
                       edgecolor=c, linewidths=0.6, zorder=3)
        # 标签要避开两个点：Jaccard 的空心点落在实心点**右侧**，只按实心点偏移会压住它
        x_lab = max(x_all, x_sub if x_sub is not None else x_all) + 0.013
        ax.text(x_lab, y, "%.3f" % x_all, fontsize=5.7, color=c,
                va="center", ha="left", zorder=4)
    ax.set_yticks(ys)
    ax.set_yticklabels([DLAB[r["metric"]] for r in rows])
    ax.set_ylim(-0.6, len(rows) - 0.4)
    ax.set_xlim(0, 0.13)
    ax.set_xticks([0, 0.04, 0.08, 0.12])
    ax.set_xlabel("linear $R^2$ on $\\Delta r$", fontsize=6.5, labelpad=2.0)
    ax.tick_params(axis="y", length=0, pad=2.5)
    CANVAS.text(x0 + w, y0 - 7.4,
                "n = 856 units;  hollow = the 178 that pass L1\u2013L3",
                fontsize=5.2, color=MUTE, ha="right", va="top")
    ax.set_axisbelow(True)
    return ax


def panel_b(x0, y0, w, h):
    """上：四种门槛下的单元数；下：73 个方向里有多少携带存活的单元。"""
    fun = rd("figS4_b_funnel.tsv")
    dirs = rd("figS4_b_directions.tsv")
    ptitle(x0 - 6.0, y0 + h + 8.5, "b",
           "Units passing each gate, and their directions")

    hb = 20.0
    ax = ax_at(x0, y0 + h - hb, w, hb)
    ys = np.arange(len(fun))[::-1]
    for y, r in zip(ys, fun):
        n = int(r["n"])
        ax.barh(y, n, height=0.5,
                color=ACC if r["layer"] == "L0" else "#8fb4d2",
                edgecolor="none", zorder=2)
        ax.text(n + 12, y, "{:,}".format(n), fontsize=5.8, color=INK,
                va="center", ha="left")
        if r["dropped"] not in ("", "None"):
            ax.text(n + 70, y, "(\u2212%s)" % r["dropped"], fontsize=5.4,
                    color=WARN, va="center", ha="left")
    ax.set_yticks(ys)
    ax.set_yticklabels(["L0 all", "L1 phenotype", "L2 platform", "L3 kinship"])
    ax.set_ylim(-0.55, len(fun) - 0.45)
    ax.set_xlim(0, 1010)
    ax.set_xticks([0, 200, 400, 600, 800])
    ax.set_xlabel("units \u2014 (target, donor, trait) triplets", fontsize=6.5,
                  labelpad=1.8)
    ax.tick_params(axis="y", length=0, pad=2.5)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="#eef1f4", lw=0.4, zorder=0)

    n_dir = len(dirs)
    n_surv = sum(1 for d in dirs if int(d["n_passed"]) > 0)
    ax2 = ax_at(x0, y0 + h - hb - 18.0, w, 6.4)
    ax2.barh(0, n_surv, height=0.66, color=GOOD, edgecolor="none", zorder=2)
    ax2.barh(0, n_dir - n_surv, left=n_surv, height=0.66, color="#d7dee4",
             edgecolor="none", zorder=2)
    ax2.set_yticks([])
    ax2.set_xlim(0, n_dir)
    ax2.set_xticks([0, 20, 40, 60])
    ax2.set_ylim(-0.5, 0.5)
    ax2.set_xlabel("directions \u2014 (target, donor) pairs", fontsize=6.5,
                   labelpad=1.8)
    ax2.spines["left"].set_visible(False)
    ax2.text(n_surv / 2.0, 0, str(n_surv), fontsize=5.8, color="white",
             ha="center", va="center", zorder=3)
    ax2.text(n_surv + (n_dir - n_surv) / 2.0, 0,
             "%d carry no unit that passes L1\u2013L3" % (n_dir - n_surv),
             fontsize=5.4, color=MUTE, ha="center", va="center", zorder=3)
    return ax


def panel_c(x0, y0, w, h):
    """670 个单元死在哪：没有同名列 174 + 有列但共享个体太少 430。"""
    rows = rd("figS4_c_comparability.tsv")
    ptitle(x0 - 13.0, y0 + h + 8.5, "c", "Phenotype comparability of the 856 units")
    ax = ax_at(x0, y0, w, h)
    order = ["R3", "R3_too_few", "R4_not_comparable"]
    rows = sorted(rows, key=lambda r: order.index(r["rule"]))
    ys = np.arange(len(rows))[::-1]
    for y, r in zip(ys, rows):
        n = int(r["n"])
        ax.barh(y, n, height=0.54, color=CCOL[r["rule"]], edgecolor="none",
                zorder=2)
        ax.text(n + 10, y, "{:,}".format(n), fontsize=5.8, color=INK,
                va="center", ha="left")
    ax.set_yticks(ys)
    ax.set_yticklabels(["comparable", "matched column,\nnot evaluated",
                        "no matched\ncolumn"], linespacing=1.3)
    ax.set_ylim(-0.6, len(rows) - 0.1)
    ax.set_xlim(0, 560)
    ax.set_xticks([0, 100, 200, 300, 400])
    ax.set_xlabel("units", fontsize=6.5, labelpad=2.0)
    ax.tick_params(axis="y", length=0, pad=2.5)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="#eef1f4", lw=0.4, zorder=0)
    r3 = [r for r in rows if r["rule"] == "R3"][0]
    n_r3, n_ok = int(r3["n"]), int(r3["n_passing_d"])
    ax.annotate("", xy=(n_ok, 2.34), xytext=(n_r3, 2.34),
                arrowprops=dict(arrowstyle="-|>", lw=0.6, color=WARN,
                                shrinkA=0, shrinkB=0))
    ax.text(n_r3 + 6, 2.34, "%d of %d also pass $|d| < 0.20$" % (n_ok, n_r3),
            fontsize=5.4, color=WARN, ha="left", va="center")
    return ax


def panel_d(x0, y0, w, h):
    """L4：唯一共用个体的一对，池化 CV 会自己测自己。"""
    r = rd("figS4_d_case.tsv")[0]
    ptitle(x0 - 13.0, y0 + h + 8.5, "d", "One pair that shares individuals")
    ax = ax_at(x0, y0, w, h)
    mean_d, med_d = float(r["mean_delta_r"]), float(r["median_delta_r"])
    ax.barh(1, mean_d, height=0.32, color="#c8d3dc", edgecolor="none", zorder=2)
    ax.plot([med_d, med_d], [0.82, 1.18], color=INK, lw=0.9, zorder=4)
    ax.text(mean_d + 0.005, 1, "+%.3f if merged" % mean_d, fontsize=5.7,
            color=INK, va="center", ha="left")
    ax.axvline(0, color=INK, lw=0.6, zorder=1)
    # 不画数值点：这一对在 L4 被排除，增益从未估计过，画在轴上会被读成"测得的零"。
    ax.text(0.004, 0, "not estimated \u2014 pair excluded at L4", fontsize=5.7, color=MUTE,
            va="center", ha="left", style="italic")
    ax.set_yticks([1, 0])
    ax.set_yticklabels(["if merged", "after L4"])
    ax.set_ylim(-0.5, 1.5)
    ax.set_xlim(-0.015, 0.135)
    ax.set_xticks([0, 0.04, 0.08])
    ax.set_xlabel("$\\Delta r$", fontsize=6.5, labelpad=2.0)
    ax.tick_params(axis="y", length=0, pad=2.5)
    ax.set_axisbelow(True)
    ax.text(0.133, 1.34,
            "%s shared lines \u00b7 %s markers"
            % (r["n_common_lines"], "{:,}".format(int(r["n_common_markers"]))),
            fontsize=5.3, color=MUTE, ha="right", va="bottom")
    ax.text(0.133, -0.44,
            "%s units \u00b7 %d%% up \u00b7 kp90 %.2f"
            % (r["n_units"], round(100 * float(r["share_up"])), float(r["kp90"])),
            fontsize=5.3, color=MUTE, ha="right", va="bottom")
    return ax


def main():
    global FIG, CANVAS, DATA
    a = argparse.ArgumentParser()
    a.add_argument("--root", default=".")
    a.add_argument("--out", default="work/_figbuild/out")
    a.add_argument("--png-dpi", type=int, default=400)
    args = a.parse_args()

    DATA = os.path.join(args.root, "work", "_figbuild", "data")
    FIG = plt.figure(figsize=(W * MM, H * MM))
    FIG.patch.set_facecolor("white")
    CANVAS = FIG.add_axes([0, 0, 1, 1])
    CANVAS.set_xlim(0, W)
    CANVAS.set_ylim(0, H)
    CANVAS.axis("off")

    panel_a(26.0, 72.0, 56.0, 27.0)          # 72..99
    panel_c(26.0, 18.0, 56.0, 24.0)          # 18..42
    panel_b(100.0, 59.0, 70.0, 40.0)         # 59..99, top aligned with a
    panel_d(112.0, 20.0, 56.0, 22.0)         # 20..42, top aligned with c

    out = args.out
    os.makedirs(out, exist_ok=True)
    S.dump_titles(out, "FigS4_criteria")
    S.save(FIG, out, "FigS4_criteria", png_dpi=args.png_dpi)
    print("wrote", os.path.join(out, "FigS4_criteria.pdf"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
