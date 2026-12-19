# -*- coding: utf-8 -*-
"""Fig. S6 v2 panels b and c: genotype QC and phenotype QC for three species."""
import json
import os

import numpy as np
import matplotlib

# Type scale: FIG_TYPE_SCALE=1.35 lifts small text by 35% and panel letters by 15%,
# so a 5.6 pt axis title lands near 7.6 pt at the 180 mm source width.
_TYPE_SCALE = float(os.environ.get("FIG_TYPE_SCALE", "1.30"))
if _TYPE_SCALE != 1.0:
    import matplotlib.text as _mt
    _orig_set_fontsize = _mt.Text.set_fontsize
    def _set_fontsize(self, size):
        try:
            f = float(size)
            if f < 4.6:                      # in-shape data labels stay untouched
                size = f
            elif f < 8.0:                    # axis titles, ticks, legends
                size = f * _TYPE_SCALE
            else:                            # panel letters, slight lift only
                size = f * (1.0 + (_TYPE_SCALE - 1.0) * 0.45)
        except (TypeError, ValueError):
            pass
        return _orig_set_fontsize(self, size)
    _mt.Text.set_fontsize = _set_fontsize
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.transforms import offset_copy

import argparse as _ap
_parser = _ap.ArgumentParser(description=__doc__)
_parser.add_argument("--out", default=".", help="directory for inputs/outputs")
OUT = _parser.parse_args().out
MM = 1 / 25.4
INK, MUTE, FAINT, RULE = "#12283f", "#5a6672", "#9aa7b3", "#dfe4ea"
WARN = "#8a6d3b"
SP = [("maize", "maize"), ("rice", "rice"), ("soy", "soybean")]
SPCOL = {"maize": "#1b3f66", "rice": "#c98b3f", "soy": "#5f8a6a"}
FS_TITLE, FS_LETTER = 7.8, 8.2

plt.rcParams.update({"font.size": 6.2, "pdf.fonttype": 42, "text.color": INK,
                     "axes.edgecolor": INK, "axes.linewidth": 0.7,
                     "xtick.color": MUTE, "ytick.color": MUTE,
                     "xtick.labelsize": 5.8, "ytick.labelsize": 5.8,
                     "axes.labelcolor": MUTE, "axes.labelsize": 6.3})

D = json.load(open(os.path.join(OUT, "s6_v2_stats.json"), encoding="utf-8"))


def head(fig, letter, title):
    letter = letter.upper()
    fig.text(0.030, 0.932, letter, fontsize=FS_LETTER, fontweight="bold", color=INK, va="top")
    if os.environ.get("FIG_TITLES", "1") != "0":
        fig.text(0.098, 0.955, title, fontsize=FS_TITLE, color=INK, va="top")


def frame(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(length=2.2, width=0.7)


def save(fig, stem):
    from matplotlib.transforms import Bbox
    fig.canvas.draw()
    bb = fig.get_tightbbox(fig.canvas.get_renderer())
    crop = Bbox.from_extents(0.0, bb.y0, fig.get_figwidth(), bb.y1 + 0.036)
    fig.savefig(os.path.join(OUT, stem + ".png"), dpi=400, bbox_inches=crop, pad_inches=0.01)
    fig.savefig(os.path.join(OUT, stem + ".pdf"), bbox_inches=crop, pad_inches=0.01,
                metadata={"CreationDate": None})
    plt.close(fig)


def panel_b():
    fig = plt.figure(figsize=(88 * MM, 48.5 * MM))
    ax1 = fig.add_axes([0.19, 0.225, 0.300, 0.55])
    ax2 = fig.add_axes([0.660, 0.225, 0.300, 0.55])

    data = [D[k]["maf"] for k, _ in SP]
    parts = ax1.violinplot(data, positions=range(len(SP)), widths=0.72,
                           showextrema=False, showmedians=False)
    for body, (k, _) in zip(parts["bodies"], SP):
        body.set_facecolor(SPCOL[k]); body.set_edgecolor("none"); body.set_alpha(0.55)
    for i, (k, _) in enumerate(SP):
        med = float(np.median(D[k]["maf"]))
        ax1.plot(i, med, "o", ms=2.6, mfc="white", mec=INK, mew=0.7, zorder=4)
        ax1.text(i + 0.20, med, "%.2f" % med, fontsize=5.0, color=MUTE, va="center")
    ax1.axhline(0.01, color=WARN, lw=0.7, ls=(0, (2, 2)))
    ax1.text(-0.42, 0.035, "gate 0.01", fontsize=4.9, color=WARN, va="bottom")
    ax1.set_xticks(range(len(SP)))
    ax1.set_xticklabels([lab for _, lab in SP], fontsize=5.4)
    ax1.set_xlabel("species"); ax1.set_ylabel("minor allele frequency")
    ax1.set_xlim(-0.55, len(SP) - 0.45); ax1.set_ylim(0, 0.52)
    frame(ax1)

    y = np.arange(len(SP))[::-1]
    for i, (k, lab) in enumerate(SP):
        ax2.barh(y[i] + 0.17, D[k]["samples"], height=0.30, color=SPCOL[k], edgecolor="none")
        ax2.barh(y[i] - 0.17, D[k]["markers"], height=0.30, color=SPCOL[k], alpha=0.35,
                 edgecolor="none")
        ax2.text(D[k]["samples"] * 1.25, y[i] + 0.17, format(D[k]["samples"], ","),
                 fontsize=4.9, color=MUTE, va="center")
        ax2.text(D[k]["markers"] * 1.25, y[i] - 0.17, format(D[k]["markers"], ","),
                 fontsize=4.9, color=MUTE, va="center")
    ax2.set_xscale("log"); ax2.set_xlim(100, 1e5)
    ax2.set_yticks(y); ax2.set_yticklabels([lab for _, lab in SP], fontsize=5.4)
    ax2.set_xlabel("count"); ax2.set_ylim(-0.65, len(SP) - 0.35)
    ax2.set_title("samples / markers", fontsize=5.6, color=MUTE, loc="left", pad=3)
    frame(ax2)

    head(fig, "a", "Allele frequency and panel size")
    save(fig, "FigS6b")


def panel_c():
    fig = plt.figure(figsize=(88 * MM, 48.5 * MM))
    ax1 = fig.add_axes([0.152, 0.305, 0.285, 0.46])
    ax2 = fig.add_axes([0.605, 0.305, 0.375, 0.46])

    x = np.arange(len(SP))
    rec = [D[k]["records"] for k, _ in SP]
    mat = [D[k]["materials"] for k, _ in SP]
    ax1.bar(x - 0.19, rec, width=0.34, color=[SPCOL[k] for k, _ in SP], alpha=0.30,
            edgecolor="none")
    ax1.bar(x + 0.19, mat, width=0.34, color=[SPCOL[k] for k, _ in SP], edgecolor="none")
    for i in range(len(SP)):
        ax1.text(x[i] - 0.19, rec[i] * 1.06, format(rec[i], ","), fontsize=4.7, color=INK,
                 ha="center", va="bottom", rotation=90)
        ax1.text(x[i] + 0.19, mat[i] * 1.06, format(mat[i], ","), fontsize=4.7, color=MUTE,
                 ha="center", va="bottom", rotation=90)
    ax1.set_yscale("log"); ax1.set_ylim(200, 2.2e5)
    ax1.set_xticks(x); ax1.set_xticklabels([lab for _, lab in SP], fontsize=5.4)
    ax1.set_ylabel("count"); ax1.set_xlabel("species")
    ax1.set_title("records / materials", fontsize=5.6, color=MUTE, loc="left", pad=9)
    frame(ax1)

    SHORT = {"DTT": "DTT", "PH": "PH", "EW": "EW",
             "flowering_time": "FT", "plant_height": "HT",
             "C13": "C13", "Wilt": "Wilt"}
    ENV = {"Aberdeen": "AB", "Arkansas": "AR", "Faridpur": "FA"}
    cols, labels, colors, edges, spans = [], [], [], [], []
    for i, (k, lab) in enumerate(SP):
        for key, vals in D[k]["columns"].items():
            trait, _, env = key.split("|")
            tag = SHORT.get(trait, trait)
            if trait == "flowering_time":
                tag = "FT " + ENV.get(env, env[:2])
            v = np.array(vals, float)
            v = (v - v.mean()) / (v.std() + 1e-9)
            cols.append(v.tolist())
            labels.append(tag)
            colors.append(SPCOL[k])
        edges.append(len(cols) - 0.5)
        spans.append((k, len(cols), lab))
    pos = np.arange(len(cols))
    parts = ax2.violinplot(cols, positions=pos, widths=0.8, showextrema=False)
    for body, c in zip(parts["bodies"], colors):
        body.set_facecolor(c); body.set_edgecolor("none"); body.set_alpha(0.55)
    for i, vals in enumerate(cols):
        v = np.array(vals, float)
        ax2.plot(i, np.median(v), "o", ms=2.2, mfc="white", mec=INK, mew=0.6, zorder=4)
    for e in edges[:-1]:
        ax2.axvline(e, color=FAINT, lw=0.6, ls=(0, (2, 2)))
    ax2.set_xticks(pos); ax2.set_xticklabels(labels, fontsize=4.9, rotation=60,
                                  ha="right", rotation_mode="anchor")
    start = 0
    group_rule = offset_copy(ax2.get_xaxis_transform(), fig=fig, y=-26, units="points")
    for k, end, lab in spans:
        ax2.plot([start - 0.18, end - 0.82], [0, 0], transform=group_rule,
                 clip_on=False, lw=0.65, color=SPCOL[k], solid_capstyle="butt")
        ax2.annotate(lab, xy=((start + end - 1) / 2.0, 0), xycoords=("data", "axes fraction"),
                     xytext=(0, -30), textcoords="offset points", ha="center", va="top",
                     fontsize=5.2, color=SPCOL[k])
        start = end
    ax2.set_xlim(-0.6, len(cols) - 0.4)
    ax2.set_ylabel("standardised value")
    ax2.set_title("distribution", fontsize=5.6, color=MUTE, loc="left", pad=3)
    frame(ax2)

    head(fig, "b", "Phenotype records and distributions")
    save(fig, "FigS6c")


if __name__ == "__main__":
    panel_b()
    panel_c()
    print("b, c written")
