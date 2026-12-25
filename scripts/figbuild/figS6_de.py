# -*- coding: utf-8 -*-
"""Fig. S6 v2 panels d and e: accuracy by model/target, and accuracy vs the h2 ceiling."""
import csv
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
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

import argparse as _ap
_parser = _ap.ArgumentParser(description=__doc__)
_parser.add_argument("--out", default=".", help="directory for inputs/outputs")
OUT = _parser.parse_args().out
MM = 1 / 25.4
INK, MUTE, FAINT, RULE = "#12283f", "#5a6672", "#9aa7b3", "#dfe4ea"
FS_TITLE, FS_LETTER = 7.8, 8.2
MODELS = ["rrblup", "rkhs", "rf", "lightgbm", "menet", "dnngp"]
MCOL = {"rrblup": "#1b3f66", "rkhs": "#5b87ab", "rf": "#c8873f",
        "lightgbm": "#d9c6a4", "menet": "#9dc0b2", "dnngp": "#5a6672"}
MLAB = {"rrblup": "RR-BLUP", "rkhs": "RKHS", "rf": "RF",
        "lightgbm": "LightGBM", "menet": "MLP", "dnngp": "DNNGP"}
SPCOL = {"maize": "#1b3f66", "rice": "#c98b3f", "soy": "#5f8a6a"}
SHORT = {"DTT": "DTT", "PH": "PH", "EW": "EW", "flowering_time": "FT",
         "plant_height": "HT", "C13": "C13", "Wilt": "Wilt"}
ENV = {"Aberdeen": "AB", "Arkansas": "AR", "Faridpur": "FA"}

plt.rcParams.update({"font.size": 6.2, "pdf.fonttype": 42, "text.color": INK,
                     "axes.edgecolor": INK, "axes.linewidth": 0.7,
                     "xtick.color": MUTE, "ytick.color": MUTE,
                     "xtick.labelsize": 5.8, "ytick.labelsize": 5.8,
                     "axes.labelcolor": MUTE, "axes.labelsize": 6.3})


def head(fig, letter, title):
    letter = letter.upper()
    fig.text(0.022, 0.925, letter, fontsize=FS_LETTER, fontweight="bold", color=INK, va="top")
    if os.environ.get("FIG_TITLES", "1") != "0":
        fig.text(0.040, 0.955, title, fontsize=FS_TITLE, color=INK, va="top")


def frame(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(length=2.2, width=0.7)


def save(fig, stem):
    from matplotlib.transforms import Bbox
    fig.canvas.draw()
    bb = fig.get_tightbbox(fig.canvas.get_renderer())
    crop = Bbox.from_extents(0.0, bb.y0, fig.get_figwidth(), bb.y1)
    fig.savefig(os.path.join(OUT, stem + ".png"), dpi=400, bbox_inches=crop, pad_inches=0.01)
    fig.savefig(os.path.join(OUT, stem + ".pdf"), bbox_inches=crop, pad_inches=0.01,
                metadata={"CreationDate": None})
    plt.close(fig)


def load():
    """Return targets, rows, and the per-column h2 table across species."""
    targets, rows, h2 = [], {}, {}
    for sp, sub in (("maize", "maize3"), ("rice", "rice"), ("soy", "soy")):
        d = os.path.join(OUT, "v2", sub)
        for r in csv.DictReader(open(os.path.join(d, "summary.tsv"), encoding="utf-8"), delimiter="\t"):
            key = (sp, r["target"])
            rows[(sp, r["target"], r["model"])] = r
            if r["target"] not in [t[1] for t in targets]:
                targets.append((sp, r["target"]))
        p = os.path.join(d, "h2", "h2_table.tsv")
        if os.path.exists(p):
            for r in csv.DictReader(open(p, encoding="utf-8"), delimiter="\t"):
                col = "%s|%s|%s" % (r["trait"], r["statistic"], r["environment"])
                h2[(sp, col)] = (float(r["h2"]), float(r["ci_lo"]), float(r["ci_hi"]))
    return targets, rows, h2

def species_band(ax, targets, offset=-20):
    """Write the species name under each contiguous block of targets."""
    start = 0
    for i in range(1, len(targets) + 1):
        if i == len(targets) or targets[i][0] != targets[start][0]:
            sp = targets[start][0]
            ax.annotate({"maize": "maize", "rice": "rice", "soy": "soybean"}[sp],
                        xy=((start + i - 1) / 2.0, 0), xycoords=("data", "axes fraction"),
                        xytext=(0, offset), textcoords="offset points",
                        ha="center", va="top", fontsize=5.2, color=SPCOL[sp])
            start = i


def label(sp, target):
    trait, _, env = target.split("|")
    tag = SHORT.get(trait, trait)
    if trait == "flowering_time":
        return "FT\n" + ENV.get(env, env[:2])
    return tag


def panel_d(targets, rows):
    fig = plt.figure(figsize=(180 * MM, 52 * MM))
    ax = fig.add_axes([0.075, 0.285, 0.915, 0.44])
    bw = 0.135
    for gi, (sp, target) in enumerate(targets):
        for mi, m in enumerate(MODELS):
            r = rows.get((sp, target, m))
            if not r:
                continue
            cv, te = float(r["cv_r"]), float(r["test_r"])
            sd = float(r["cv_sd"] or 0)
            x = gi + (mi - 2.5) * bw
            ax.bar(x, cv, width=bw * 0.92, color=MCOL[m], edgecolor="none", zorder=2,
                   yerr=sd, capsize=bw * 7, error_kw=dict(ecolor=MUTE, elinewidth=0.42,
                                                          capthick=0.42, zorder=2))
            ax.plot(x, te, "o", ms=2.5, mfc="white", mec=INK, mew=0.7, zorder=4)
    ax.set_xticks(range(len(targets)))
    ax.set_xticklabels([label(sp, t) for sp, t in targets], fontsize=5.6)
    for i, (sp, _) in enumerate(targets):
        ax.get_xticklabels()[i].set_color(SPCOL[sp])
    species_band(ax, targets)
    ax.set_xlim(-0.55, len(targets) - 0.45); ax.set_ylim(0, 1.05)
    ax.set_ylabel("$r$")
    for k in range(1, len(targets)):
        ax.axvline(k - 0.5, color=RULE, lw=0.6, zorder=0)
    frame(ax)
    handles = [Patch(facecolor=MCOL[m], edgecolor="none", label=MLAB[m]) for m in MODELS]
    ghost = ax.errorbar([np.nan], [np.nan], yerr=[0.06], fmt="s", ms=3.0, mfc=MUTE, mec="none",
                        ecolor=MUTE, elinewidth=0.45, capsize=1.4, capthick=0.45, label="CV\u00b1SD")
    handles += [ghost, Line2D([], [], marker="o", ls="", ms=3.0, mfc="white", mec=INK,
                              mew=0.75, label="test")]
    ax.legend(handles=handles, ncol=4, loc="upper left", bbox_to_anchor=(0.0, 1.32),
              frameon=False, fontsize=5.0, handlelength=0.8, columnspacing=0.7,
              handletextpad=0.4, labelspacing=0.48)
    head(fig, "c", "Accuracy by model and target")
    save(fig, "FigS6d")


def panel_e(targets, rows, h2):
    fig = plt.figure(figsize=(180 * MM, 46 * MM))
    ax = fig.add_axes([0.107, 0.30, 0.865, 0.40])
    for i, (sp, target) in enumerate(targets):
        key = (sp, target)
        if key not in h2:
            continue
        m, lo, hi = h2[key]
        ax.add_patch(plt.Rectangle((i - 0.32, 0), 0.64, m, facecolor=FAINT,
                                   alpha=0.22, edgecolor="none", zorder=0))
        ax.plot([i - 0.32, i + 0.32], [m, m], color=INK, lw=0.9, zorder=2)
        ax.plot([i, i], [lo, hi], color=MUTE, lw=0.7, zorder=1)
        ax.plot([i - 0.09, i + 0.09], [lo, lo], color=MUTE, lw=0.7, zorder=1)
        ax.plot([i - 0.09, i + 0.09], [hi, hi], color=MUTE, lw=0.7, zorder=1)
        for mi, mm_ in enumerate(MODELS):
            r = rows.get((sp, target, mm_))
            if r:
                ax.plot(i + (mi - 2.5) * 0.105, float(r["test_r"]) ** 2, "o", ms=2.6,
                        mfc=MCOL[mm_], mec="white", mew=0.4, zorder=3)
    ax.set_xticks(range(len(targets)))
    ax.set_xticklabels([label(sp, t) for sp, t in targets], fontsize=5.6)
    for i, (sp, _) in enumerate(targets):
        ax.get_xticklabels()[i].set_color(SPCOL[sp])
    species_band(ax, targets)
    ax.set_xlim(-0.6, len(targets) - 0.4); ax.set_ylim(0, 0.95)
    ax.set_ylabel("Held-out $r^2$")
    ax.yaxis.set_label_coords(-0.066, 0.49)
    for k in range(1, len(targets)):
        ax.axvline(k - 0.5, color=RULE, lw=0.6, zorder=0)
    frame(ax)
    handles = [Line2D([], [], marker="o", ls="", ms=2.6, mfc=MCOL[m], mec="white", mew=0.4,
                      label=MLAB[m]) for m in MODELS]
    handles += [Line2D([], [], color=INK, lw=0.9, label="heritability, 5 PCs"),
                Line2D([], [], color=MUTE, lw=0.7, marker="|", ms=4, label="95% interval")]
    ax.legend(handles=handles, ncol=8, loc="upper left", bbox_to_anchor=(0.0, 1.33),
              frameon=False, fontsize=5.0, handlelength=1.0, columnspacing=1.25,
              handletextpad=0.44)
    head(fig, "d", "Test $r^2$ and estimated heritability")
    save(fig, "FigS6e")


if __name__ == "__main__":
    tg, rw, h2 = load()
    print("targets: %d | cells: %d | h2 columns: %d" % (len(tg), len(rw), len(h2)))
    panel_d(tg, rw)
    panel_e(tg, rw, h2)
    print("d, e written")
