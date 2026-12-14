# -*- coding: utf-8 -*-
"""Fig. S3 - hyperparameter selection on the development set (single panel).

Every candidate of every family, all scored through the same production pipeline
on the same development set, expressed as its mean validation Pearson r minus the
adopted configuration's. The adopted configuration is therefore the zero of
every row (orange filled square); open circles are the other candidates.

Only candidates measured under that one pipeline are drawn -- no second grid, no
carried-over values. RF contributes 12 distinct configurations: its grid names
`trees200` and `0.1_2` for the same parameter set and the duplicate is collapsed.

    python scripts/figS3_selection.py
"""
import argparse
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D

B = str(Path(__file__).resolve().parents[1])
D = os.path.join(B, "docs")
OUT = os.path.join(B, "work", "_figbuild", "out")
W, H = 180.0, 70.0
INK, MUTED = "#22272b", "#6b7378"
ACC, WARN = "#1b3f66", "#b5541f"
ORDER = ["dnngp", "menet", "lightgbm", "rf", "rkhs"]
NICE = {"dnngp": "DNNGP", "menet": "MLP", "lightgbm": "LightGBM",
        "rf": "RF", "rkhs": "RKHS"}
ADOPTED_LABEL = {
    "dnngp": "200 epochs",
    "menet": "75 epochs",
    "lightgbm": "50 trees, 15 leaves",
    "rf": "max_features 0.3, min_samples_leaf 1, 200 trees",
    "rkhs": "α = 0.3, γ = 0.25/p",
}


def main():
    ap = argparse.ArgumentParser(description="Fig. S3: candidate configurations on the development set")
    ap.add_argument("--root", default=B, help="release root holding the frozen candidate table")
    ap.add_argument("--out", default=None, help="output directory (created if absent)")
    a = ap.parse_args()
    global D, OUT
    D = os.path.join(a.root, "docs")
    OUT = a.out or os.path.join(a.root, "work", "_figbuild", "out")
    os.makedirs(OUT, exist_ok=True)

    C = pd.read_csv(os.path.join(D, "figS3_candidates_20261126.tsv"), sep="\t")

    plt.rcParams.update({"font.size": 6.4, "pdf.fonttype": 42,
                         "axes.linewidth": 0.5, "text.color": INK,
                         "xtick.color": INK, "axes.labelcolor": INK})
    fig = plt.figure(figsize=(W / 25.4, H / 25.4))

    ax = fig.add_axes([0.235, 0.215, 0.455, 0.745])
    lo, hi = -0.082, 0.004
    ax.set_xlim(lo, hi)
    ax.set_ylim(-0.75, len(ORDER) - 0.05)
    ax.axvline(0, color=MUTED, lw=0.7, zorder=0)
    ax.set_yticks([])
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.tick_params(axis="x", labelsize=5.4, length=2.4)
    ax.set_xticks([-0.08, -0.06, -0.04, -0.02, 0.0])
    ax.set_xticklabels(["−0.080", "−0.060", "−0.040", "−0.020", "0"])
    ax.set_xlabel("Difference in mean validation Pearson $r$ "
                  "relative to the selected configuration", fontsize=5.6, labelpad=3.0)

    for m in ORDER:
        g = C[C.model == m]
        y = len(ORDER) - 1 - ORDER.index(m)
        others = g[~g.is_adopted].sort_values("delta_vs_adopted")
        for k, (_, r) in enumerate(others.iterrows()):
            yj = ((k % 3) - 1) * 0.12
            ax.plot([r.delta_vs_adopted], [y + yj], "o", ms=2.6, mfc="none",
                    mec=ACC, mew=0.55, alpha=0.9, zorder=3)
        ax.plot([0.0], [y], "s", ms=3.6, mfc=WARN, mec=INK, mew=0.5, zorder=5)
        ax.text(lo - 0.0024, y, NICE[m], ha="right", va="center", fontsize=7.0,
                fontweight="bold", clip_on=False)
        ax.text(hi + 0.0028, y, ADOPTED_LABEL[m], ha="left", va="center",
                fontsize=4.6, color=INK, clip_on=False)

    h = [Line2D([], [], ls="none", marker="o", ms=2.7, mfc="none", mec=ACC,
                mew=0.6, label="one candidate configuration"),
         Line2D([], [], ls="none", marker="s", ms=3.5, mfc=WARN, mec=INK,
                mew=0.5, label="adopted configuration (zero)")]
    ax.legend(handles=h, loc="upper left", bbox_to_anchor=(-0.004, 1.03),
              frameon=False, fontsize=4.8, handletextpad=0.4,
              labelspacing=0.35, borderpad=0.0, borderaxespad=0.0)

    os.makedirs(OUT, exist_ok=True)
    meta = {"CreationDate": None, "Creator": "scripts/figS3_selection.py"}
    from publication_typography import enlarge_labels

    enlarge_labels(fig, "FigS3_dnngp", OUT)
    fig.savefig(os.path.join(OUT, "FigS3_dnngp.pdf"), metadata=meta)
    fig.savefig(os.path.join(OUT, "FigS3_dnngp.png"), dpi=400)
    print("wrote FigS3_dnngp.pdf/.png (%.0f x %.0f mm)" % (W, H))
    for m in ORDER:
        g = C[C.model == m]
        ad = g[g.is_adopted].iloc[0]
        print("  %-9s %2d configs | %2d units | adopted %-34s | max %.6f | %s"
              % (m, len(g), int(g.n_units.max()), ADOPTED_LABEL[m],
                 float(g.mean_r.max()),
                 "OK" if abs(float(ad.delta_vs_adopted)) < 1e-12 else "MISMATCH"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
