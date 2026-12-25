# -*- coding: utf-8 -*-
"""Fig. 7b–e: QC, phenotype distributions, prediction and heritability."""
import csv
import json
import os

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, MultipleLocator
from matplotlib.patches import Patch

import argparse as _ap
_parser = _ap.ArgumentParser(description=__doc__)
_parser.add_argument("--out", default=".", help="directory for inputs/outputs")
OUT = _parser.parse_args().out
MM = 1 / 25.4
INK, MUTE, FAINT, RULE = "#12283f", "#5a6672", "#9aa7b3", "#dfe4ea"
ACC, WARN = "#1b3f66", "#8a6d3b"
D1C, D2C = "#1b3f66", "#c8873f"
FS_TITLE, FS_LETTER = 8.0, 9.5
plt.rcParams.update({"font.size": 7.5, "pdf.fonttype": 42, "text.color": INK,
                     "axes.edgecolor": INK, "axes.linewidth": 0.7,
                     "xtick.color": MUTE, "ytick.color": MUTE,
                     "xtick.labelsize": 7.4, "ytick.labelsize": 7.4,
                     "axes.labelcolor": MUTE, "axes.labelsize": 8.0})


def head(fig, letter, title):
    letter = letter.upper()
    fig.text(0.022, 0.965, letter, fontsize=FS_LETTER, fontweight="bold", color=INK, va="top")
    if os.environ.get("FIG_TITLES", "1") != "0":
        fig.text(0.083, 0.956, title, fontsize=FS_TITLE, color=INK, va="top")


def frame(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(length=2.2, width=0.7)


def save(fig, stem):
    fig.savefig(os.path.join(OUT, stem + ".png"), dpi=400)
    fig.savefig(os.path.join(OUT, stem + ".pdf"),
                metadata={"CreationDate": None})
    plt.close(fig)


# ------------------------------------------------------------------ panel b
def panel_b():
    st = json.load(open(os.path.join(OUT, "fig7v4_qc_stats.json"), encoding="utf-8"))
    miss1 = np.array(st["D1"]["sample_missing"], float)     # share of cells carrying the minus-one code
    miss2 = np.array(st["D2"]["sample_missing"], float)
    sc1 = (np.array([v for v in st["D1"]["maf"] if np.isfinite(v)], float) + 1.0) / 2.0
    maf2 = np.array([v for v in st["D2"]["maf"] if np.isfinite(v)], float)

    fig = plt.figure(figsize=(88 * MM, 57 * MM))
    ax1 = fig.add_axes([0.172, 0.24, 0.308, 0.49])
    ax2 = fig.add_axes([0.655, 0.24, 0.307, 0.49])

    alpha = 0.82
    dataset_style = {name: {"color": color, "alpha": alpha, "edgecolor": color, "linewidth": 0.35}
                     for name, color in (("D1", D1C), ("D2", D2C))}
    ax1.hist(miss1, bins=np.arange(0, 0.52, 0.03), **dataset_style["D1"])
    ax1.hist(miss2, bins=np.arange(0, 0.52, 0.03), **dataset_style["D2"])
    ax1.set_xlabel("Calls per line", labelpad=4)
    ax1.set_ylabel("samples")
    ax1.set_xlim(0, 0.50)
    ax1.set_xticks([0, 0.1, 0.2, 0.3, 0.4, 0.5],
                   ["0", "10", "20", "30", "40", "50"])
    ax1.yaxis.set_major_locator(MaxNLocator(4, integer=True))
    frame(ax1)

    ax2.hist(sc1, bins=np.arange(0, 1.02, 0.04), **dataset_style["D1"])
    ax2.hist(maf2, bins=np.arange(0, 1.02, 0.04), **dataset_style["D2"])
    ax2.set_xlabel("Per-marker value", labelpad=4)
    ax2.set_ylabel("markers")
    ax2.set_xlim(0, 1.0)
    ax2.set_xticks([0, 0.5, 1])
    ax2.yaxis.set_major_locator(MaxNLocator(4, integer=True))
    fig.legend(handles=[Patch(label=name, **style) for name, style in dataset_style.items()],
               ncol=2, loc="upper center", bbox_to_anchor=(0.55, 0.915), frameon=False,
               handlelength=0.9, handletextpad=0.4, columnspacing=1.3)
    frame(ax2)

    head(fig, "b", "Deposited scores and call quality")
    save(fig, "Fig7b_genotype")


# ------------------------------------------------------------------ panel c
D2TOP = ["Grain_area_mm2|OMSK_2021", "Grain_perimeter_mm|OMSK_2021"]
D2LAB = {"Grain_area_mm2|OMSK_2021": "Area",
         "Grain_perimeter_mm|OMSK_2021": "Perimeter"}
D1_ENVS = ("B2I", "B5I", "MEL", "LHT")


def _pk(key):
    """Trait|ENV -> the platform's Trait|BLUE|ENV."""
    parts = key.split("|")
    return key if len(parts) != 2 else "%s|BLUE|%s" % (parts[0], parts[1])


def panel_c():
    """Phenotype distributions: D1 shares one unit, D2 does not."""
    repo = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    d = os.path.join(repo, "data_public", "fig7_v4")
    p1 = os.path.join(d, "prepared", "pheno_f32.npy")
    p2 = os.path.join(d, "kasib", "prepared", "blue_f32.npy")
    P1 = np.load(p1)
    P2 = np.load(p2)
    cols2 = [l.split("\t") for l in
             open(os.path.join(d, "kasib", "prepared", "blue_cols.tsv"),
                  encoding="utf-8").read().splitlines()[1:]]
    envs = D1_ENVS

    fig = plt.figure(figsize=(88 * MM, 57 * MM))
    ax1 = fig.add_axes([0.175, 0.24, 0.303, 0.49])
    ax2 = fig.add_axes([0.66, 0.24, 0.302, 0.49])

    data1 = [P1[:, k][np.isfinite(P1[:, k])] for k in range(P1.shape[1])]
    ax1.boxplot(data1, positions=range(len(envs)), widths=0.55, patch_artist=True,
                showfliers=False, medianprops=dict(color=INK, lw=0.8),
                boxprops=dict(facecolor=D1C, edgecolor=INK, lw=0.5, alpha=0.75),
                whiskerprops=dict(color=INK, lw=0.5), capprops=dict(color=INK, lw=0.5))
    ax1.set_xticks(range(len(envs)))
    ax1.set_xticklabels(envs)
    ax1.set_ylabel("Yield (t ha$^{-1}$)")
    ax1.set_xlabel("D1 environment")
    frame(ax1)

    picked = []
    for cname in D2TOP:
        jj = [m for m, c in enumerate(cols2) if c[0] == cname][0]
        v = P2[:, jj][np.isfinite(P2[:, jj])]
        v = (v - v.mean()) / (v.std() + 1e-9)
        picked.append(v)
    ax2.boxplot(picked, positions=range(len(picked)), widths=0.50, patch_artist=True,
                showfliers=False, medianprops=dict(color=INK, lw=0.8),
                boxprops=dict(facecolor=D2C, edgecolor=INK, lw=0.5, alpha=0.75),
                whiskerprops=dict(color=INK, lw=0.5), capprops=dict(color=INK, lw=0.5))
    ax2.axhline(0, color=FAINT, lw=0.6, ls=(0, (2, 2)), zorder=0)
    ax2.set_xticks(range(len(picked)))
    ax2.set_xticklabels([D2LAB[c] for c in D2TOP])
    ax2.set_ylabel("Standardised value (SD)")
    ax2.set_xlabel("D2 trait")
    frame(ax2)

    head(fig, "c", "Phenotype distributions in the two panels")
    save(fig, "Fig7c_phenotype")


# ------------------------------------------------------------------ panel d
MODELS6 = ["rrblup", "rkhs", "rf", "lightgbm", "menet", "dnngp"]
MCOL = {"rrblup": "#1b3f66", "rkhs": "#5b87ab", "rf": "#c8873f",
        "lightgbm": "#d9c6a4", "menet": "#9dc0b2", "dnngp": "#5a6672"}
MLAB = {"rrblup": "RR-BLUP", "rkhs": "RKHS", "rf": "RF",
        "lightgbm": "LightGBM", "menet": "MLP", "dnngp": "DNNGP"}


def _bars(ax, rows, groups, key_of, lab_of):
    """Draw six-family bars with the held-out value as an open circle."""
    by = {}
    for r in rows:
        fam = r.get("family") or r.get("model")
        by[(key_of(r), fam)] = r
    bw = 0.135
    for gi, g in enumerate(groups):
        for mi, m in enumerate(MODELS6):
            r = by.get((g, m))
            if not r:
                continue
            x = gi + (mi - 2.5) * bw
            sd = float(r["cv_sd"]) if r.get("cv_sd") not in (None, "", "None") else 0.0
            ax.bar(x, float(r["cv_r"]), width=bw * 0.90, color=MCOL[m], edgecolor="none",
                   zorder=2, yerr=sd, capsize=bw * 6,
                   error_kw=dict(ecolor=MUTE, elinewidth=0.42, capthick=0.42, zorder=2))
            ax.plot(x, float(r["test_r"]), "o", ms=2.4, mfc="white", mec=INK, mew=0.7, zorder=4)
    ax.axhline(0, color=RULE, lw=0.6, zorder=1)
    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels([lab_of(g) for g in groups], fontsize=7.5)
    ax.set_xlim(-0.55, len(groups) - 0.45)
    ax.set_ylabel("Pearson $r$")
    for k in range(1, len(groups)):
        ax.axvline(k - 0.5, color=RULE, lw=0.6, zorder=0)
    frame(ax)


def dataset_labels(ax):
    for x, label, color in [(1.5, "D1 environments", D1C), (4.5, "D2 traits", D2C)]:
        ax.text(x, -0.23, label, fontsize=7.5, color=color, ha="center", va="top",
                transform=ax.get_xaxis_transform())


def model_legend():
    fig = plt.figure(figsize=(180 * MM, 8 * MM))
    handles = [Patch(facecolor=MCOL[m], edgecolor="none", label=MLAB[m]) for m in MODELS6]
    fig.legend(handles=handles, ncol=6, loc="center", frameon=False, fontsize=8.0,
               columnspacing=1.5, handlelength=1.1, handletextpad=0.45)
    save(fig, "Fig7_models")


def panel_d():
    d1 = list(csv.DictReader(open(os.path.join(OUT, "fig7v4_d1_summary.tsv"),
                                  encoding="utf-8"), delimiter="\t"))
    d2 = list(csv.DictReader(open(os.path.join(OUT, "fig7v4_d2_top3.tsv"),
                                  encoding="utf-8"), delimiter="\t"))
    envs = D1_ENVS

    # One row with the same group order in both prediction panels.
    rows = []
    for e in envs:
        for r in d1:
            if r["env"] == e:
                rows.append(dict(g=e, family=r["model"], cv_r=r["cv_r"],
                                 test_r=r["test_r"], cv_sd=r["cv_sd"]))
    for c in D2TOP:
        for r in d2:
            if r["column"] == _pk(c):
                rows.append(dict(g=c, family=r["family"], cv_r=r["cv_r"],
                                 test_r=r["test_r"], cv_sd=r["cv_sd"]))
    groups = list(envs) + D2TOP
    lab = {e: e for e in envs}
    lab.update({c: D2LAB[c].replace("\n", " ") for c in D2TOP})

    fig = plt.figure(figsize=(88 * MM, 61 * MM))
    ax = fig.add_axes([0.168, 0.25, 0.798, 0.48])

    _bars(ax, rows, groups, lambda r: r["g"], lambda g: lab[g])
    ax.axvline(len(envs) - 0.5, color=RULE, lw=0.7, ls=(0, (2, 2)), zorder=0)
    errors = [(float(r["cv_r"]) - float(r["cv_sd"]), float(r["cv_r"]) + float(r["cv_sd"]),
               float(r["test_r"])) for r in rows]
    ax.set_ylim(min(0.0, min(min(x[0], x[2]) for x in errors) - 0.02),
                max(0.65, max(max(x[1], x[2]) for x in errors) + 0.025))
    ax.yaxis.set_major_locator(MultipleLocator(0.2))
    dataset_labels(ax)
    ghost = ax.errorbar([np.nan], [np.nan], yerr=[0.05], fmt="s", ms=3.0, mfc=MUTE,
                        mec="none", ecolor=MUTE, elinewidth=0.55, capsize=1.5,
                        label="CV ± SD")
    held_out = Line2D([], [], marker="o", ls="", ms=3.2, mfc="white", mec=INK,
                      mew=0.7, label="Held out")
    fig.legend(handles=[ghost, held_out], ncol=2, loc="upper center",
               bbox_to_anchor=(0.57, 0.91), frameon=False, handlelength=0.9,
               columnspacing=1.2, handletextpad=0.35)

    head(fig, "d", "Accuracy by model family, environment and trait")
    save(fig, "Fig7d_cv_vs_test")


# ------------------------------------------------------------------ panel e
def panel_e():
    """Grey block = h2 ceiling, coloured dots = what each family reached."""
    h2f = list(csv.DictReader(open(os.path.join(OUT, "fig7v4_h2_folds.tsv"),
                                   encoding="utf-8"), delimiter="\t"))
    d1 = list(csv.DictReader(open(os.path.join(OUT, "fig7v4_d1_summary.tsv"),
                                  encoding="utf-8"), delimiter="\t"))
    d2 = list(csv.DictReader(open(os.path.join(OUT, "fig7v4_d2_top3.tsv"),
                                  encoding="utf-8"), delimiter="\t"))

    ci = list(csv.DictReader(open(os.path.join(OUT, "fig7v4_h2_ci.tsv"),
                                  encoding="utf-8"), delimiter="\t"))

    def band(ds, col):
        v = [r for r in ci if r["dataset"] == ds and r["column"] == col]
        if not v:
            w = [float(r["h2"]) for r in h2f if r["dataset"] == ds and r["column"] == col]
            return (float(np.median(w)), float(min(w)), float(max(w))) if w else (np.nan, 0, 0)
        return (float(v[0]["h2"]), float(v[0]["lo"]), float(v[0]["hi"]))

    groups = [("D1", e, e) for e in D1_ENVS]
    groups += [("D2", c, D2LAB[c].replace("\n", " ")) for c in D2TOP]

    fig = plt.figure(figsize=(88 * MM, 61 * MM))
    ax = fig.add_axes([0.168, 0.25, 0.798, 0.48])

    for i, (ds, key, lab) in enumerate(groups):
        med, lo, hi = band(ds, key if ds == "D1" else _pk(key))
        if not np.isfinite(med):
            continue
        ax.add_patch(plt.Rectangle((i - 0.33, 0), 0.66, med, facecolor=FAINT,
                                   alpha=0.30, edgecolor="none", zorder=0))
        ax.plot([i - 0.33, i + 0.33], [med, med], color=INK, lw=0.8, zorder=2)
        ax.plot([i, i], [lo, hi], color=MUTE, lw=0.6, zorder=1)
        for yy in (lo, hi):
            ax.plot([i - 0.08, i + 0.08], [yy, yy], color=MUTE, lw=0.6, zorder=1)
        rows = d1 if ds == "D1" else d2
        for mi, m in enumerate(MODELS6):
            r = [x for x in rows if (x.get("env") or x.get("column")) == _pk(key)
                 and (x.get("model") or x.get("family")) == m]
            if not r:
                continue
            ax.plot(i + (mi - 2.5) * 0.108, float(r[0]["test_r"]) ** 2, "o", ms=2.3,
                    mfc=MCOL[m], mec="white", mew=0.35, zorder=3)

    ax.axvline(3.5, color=RULE, lw=0.7, ls=(0, (2, 2)), zorder=0)
    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels([g[2] for g in groups], fontsize=7.5)
    ax.set_xlim(-0.6, len(groups) - 0.4)
    ax.set_ylim(0, 1.0)
    ax.set_yticks([0, 0.25, 0.5, 0.75])
    ax.set_ylabel("Held-out $r^2$")
    frame(ax)
    dataset_labels(ax)
    handles = [Patch(facecolor=FAINT, alpha=0.30, edgecolor="none", label="$h^2$"),
               Line2D([], [], color=MUTE, lw=0.6, marker="|", ms=5, label="95% CI")]
    fig.legend(handles=handles, ncol=2, loc="upper center", bbox_to_anchor=(0.57, 0.91),
               frameon=False, handlelength=0.95, columnspacing=1.25, handletextpad=0.4)

    head(fig, "e", "Held-out accuracy against estimated heritability")
    save(fig, "Fig7e_ceiling")


if __name__ == "__main__":
    for f in (panel_b, panel_c, model_legend, panel_d, panel_e):
        f()
    print("b, c, d, e written to", OUT)
