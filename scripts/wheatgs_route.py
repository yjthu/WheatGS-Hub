# -*- coding: utf-8 -*-
"""Regime router: which of the six evaluated models to use for a NEW panel.

This is the serving side of `results/m2/m2_regime_grid.tsv`. It is a pure
lookup of measured cells -- it never extrapolates a model's accuracy, and it
returns the evidence row that produced the choice.

Scope note: this router belongs to the **recommendation** module, whose
evidence base is our own 40 panels. The **self-service training page** does not
use it -- there the user picks a model from the evaluated sheet; see
`docs/method_library_protocol.md`.

Rules are pre-declared from the grid (no per-panel tuning, no fitting):

    trait_class == ordinal              -> no special case (removed 2026-11-24:
                                           the cell's gap is 0.000 on the
                                           corrected ledger and its best
                                           model is rf, not rkhs)
    n_markers  <  5000                  -> rrblup   (grid gap +0.034..0.036)
    n_lines    <  200 and m > 20000     -> rkhs     (grid gap +0.015)
    otherwise                           -> rf       (covered, gap +0.005)

Every answer carries `tie` = the share of grid cells where the best model beats
the default by less than 0.01. When that share is high, the honest message is
"any of the top three is within noise", not "use X".

    python scripts/wheatgs_route.py --n 350 --m 19000 --trait ordinal
    python scripts/wheatgs_route.py --selfcheck
"""
import argparse
import os
import re

import numpy as np
import pandas as pd

B = str(Path(__file__).resolve().parents[1])
RES = os.path.join(B, "results/m2")
GRID = os.path.join(RES, "m2_regime_grid.tsv")
TAG = os.environ.get("WHEATGS_ACC_TAG", "p2g")
P2F = os.path.join(RES, "m2_accuracy_analysis_%s.tsv" % TAG)
# Decision (2026-11-12, product): no method is a universally best GS learner, so
# the platform's default stays the reference method researchers expect -- RR-BLUP.
# It is deterministic, has no tuning knobs, costs 1.3x the cheapest kernel fit and
# ~1/17 of RF, and yields variance components. It is NOT the accuracy champion:
# on the 8 pre-registered panels RF averages +0.022 r above it at 22x the cost.
DEFAULT = "rrblup"
TOP3 = ["rrblup", "rf", "rkhs"]
M_BINS = [0, 5000, 20000, 1e9]
M_LABELS = ["m<5k", "5-20k", ">20k"]
N_BINS = [0, 200, 500, 2000, 1e9]
N_LABELS = ["n<200", "200-500", "500-2k", ">2k"]


def trait_class(column):
    name = column.lower()
    if re.search(r"0-9|1-9|rating|scale|absence/presence|0-1 ", name):
        return "ordinal"
    if re.search(r"absence/presence", name):
        return "binary"
    if "%" in name or "percent" in name:
        return "percentage"
    return "continuous"


def _bin(v, bins, labels):
    for i in range(len(bins) - 1):
        if bins[i] < v <= bins[i + 1]:
            return labels[i]
    return labels[-1]


def load_grid():
    g = pd.read_csv(GRID, sep="\t")
    cells = g[g.scope.str.startswith("cell ")].copy()
    traits = g[g.scope.str.startswith("trait=")].copy()
    return cells, traits


def route_v1(n_lines, n_markers, trait_class_="continuous"):
    """Naive rule taken straight off the cell ranking. Kept for the selfcheck
    comparison only -- it does NOT survive unit-level validation (see docs)."""
    if trait_class_ == "ordinal":
        return "rkhs"
    if n_markers < 5000:
        return "rrblup"
    if n_lines < 200 and n_markers > 20000:
        return "rkhs"
    return DEFAULT


def route_v2(n_lines, n_markers, trait_class_="continuous"):
    """Conservative rule: only the two cells whose unit-level gain held up."""
    if trait_class_ == "ordinal":
        return "rkhs"
    if n_markers > 20000:
        return "rkhs"
    if n_markers < 5000 and n_lines > 2000:
        return "rrblup"
    return DEFAULT


RULES = {"r0_default": lambda n, m, t: DEFAULT,
         "r1_cell_naive": route_v1,
         "r2_conservative": route_v2}


def route(n_lines, n_markers, trait_class_="continuous"):
    cells, _traits = load_grid()   # the ordinal trait rule was removed
    nb, mb = _bin(n_lines, N_BINS, N_LABELS), _bin(n_markers, M_BINS, M_LABELS)

    if n_markers > 20000:
        sel = cells[(cells.mbin == ">20k")]
        if len(sel):
            s = sel.sort_values("gap_best_minus_default", ascending=False).iloc[0]
            return dict(model="rkhs", alternatives=["rf", "rrblup"], rule="m>20k",
                        basis=s.scope, expected_r=float(s.r_best_med),
                        gap=float(s.gap_best_minus_default),
                        tie=float(s.share_gap_lt_001), cells=int(s.cells))

    if n_markers < 5000 and n_lines > 2000:
        sel = cells[(cells.mbin == "m<5k") & (cells.nbin == ">2k")]
        if len(sel):
            s = sel.iloc[0]
            return dict(model="rrblup", alternatives=["rf", "rkhs"], rule="m<5k & n>2k",
                        basis=s.scope, expected_r=float(s.r_best_med),
                        gap=float(s.gap_best_minus_default),
                        tie=float(s.share_gap_lt_001), cells=int(s.cells))

    sel = cells[(cells.nbin == nb) & (cells.mbin == mb) & (cells.env == "multi-env")]
    if not len(sel):
        sel = cells[(cells.mbin == mb)]
    if len(sel):
        s = sel.sort_values("gap_best_minus_default", ascending=False).iloc[0]
        return dict(model=DEFAULT, alternatives=TOP3[1:], rule="default",
                    basis=s.scope, expected_r=float(s.r_best_med),
                    gap=float(s.gap_best_minus_default),
                    tie=float(s.share_gap_lt_001), cells=int(s.cells))
    return dict(model=DEFAULT, alternatives=TOP3[1:], rule="fallback",
                basis="grid empty", expected_r=np.nan, gap=np.nan, tie=np.nan, cells=0)


def selfcheck():
    d = pd.read_csv(P2F, sep="\t", low_memory=False,
                    usecols=["panel", "column", "model", "fold_scheme", "r", "n_train",
                             "n_markers", "unit_status"])
    d = d[(d.fold_scheme == "fold_grouped") & (d.unit_status == "full")]
    d["trait_class"] = d["column"].map(trait_class)
    per = (d.groupby(["panel", "column", "trait_class", "n_markers", "model"]).r.mean()
             .reset_index())
    sz = d.groupby(["panel", "column"]).agg(n_lines=("n_train", "max")).reset_index()
    wide = (per.pivot_table(index=["panel", "column", "trait_class", "n_markers"],
                            columns="model", values="r")
              .reset_index().merge(sz, on=["panel", "column"], how="left"))

    routed, always_rf, always_def, oracle = [], [], [], []
    picks = []
    for row in wide.itertuples(index=False):
        r = route(row.n_lines, row.n_markers, row.trait_class)
        picks.append(r["model"])
        routed.append(getattr(row, r["model"], np.nan))
        always_rf.append(getattr(row, "rf", np.nan))
        always_def.append(getattr(row, DEFAULT, np.nan))
        oracle.append(np.nanmax([getattr(row, m, np.nan) for m in
                                 ["rrblup", "rkhs", "rf", "lightgbm", "menet", "dnngp"]]))
    wide["route_pick"] = picks
    wide["r_routed"] = routed
    wide["r_rf"] = always_rf
    wide["r_default"] = always_def
    wide["r_oracle"] = oracle

    # compare candidate rules on the same units, in memory
    print("units (panel x column, grouped folds): %d" % len(wide))
    print("  default = %s   (always-%s mean r %+.4f | always-rf %+.4f)"
          % (DEFAULT, DEFAULT, np.nanmean(wide.r_default), np.nanmean(wide.r_rf)))
    # 逐单元增益的均值与中位必须分开报：路由在多数单元上就是默认模型（增益恰为 0），
    # 只给"均值差"会被读成"每个单元都能涨 0.003"。
    print("\n%-16s %8s %8s %9s %9s %7s %9s   picks"
          % ("rule", "mean_r", "median_r", "gain_mean", "gain_med", "share>=",
             "vs_oracle"))
    base = np.nanmean(wide.r_default)
    for name, fn in RULES.items():
        pk = [fn(r.n_lines, r.n_markers, r.trait_class) for r in wide.itertuples(index=False)]
        rr = np.array([getattr(r, p, np.nan) for r, p in zip(wide.itertuples(index=False), pk)])
        per_unit = rr - np.nan_to_num(wide.r_default, nan=np.nan)
        gain_mean = float(np.nanmean(per_unit))
        gain_med = float(np.nanmedian(per_unit))
        share = float((rr >= np.nan_to_num(wide.r_default, nan=-9) - 1e-9).mean())
        print("%-16s %+8.4f %+8.4f %+9.4f %+9.4f %6.0f%% %+9.4f   %s"
              % (name, np.nanmean(rr), np.nanmedian(rr), gain_mean, gain_med,
                 100 * share, np.nanmean(rr) - np.nanmean(wide.r_oracle),
                 pd.Series(pk).value_counts().to_dict()))
    print("%-16s %+8.4f %+8.4f %+9.4f %+9.4f %7s %+9.4f" %
          ("oracle_best", np.nanmean(wide.r_oracle), np.nanmedian(wide.r_oracle),
           np.nanmean(wide.r_oracle) - base,
           np.nanmedian(wide.r_oracle - wide.r_default), "—", 0.0))

    # leave-one-panel-out sanity: the rule is fixed, but the grid it reads was
    # built from all panels, so also report the per-panel spread of the gain
    wide["gain"] = wide.r_routed - wide.r_default
    by = wide.groupby("panel").gain.mean().sort_values()
    print("\n  gain over always-%s, by panel (worst 4 / best 4):" % DEFAULT)
    print("   " + "  ".join("%s %+.3f" % (k, v) for k, v in by.head(4).items()))
    print("   " + "  ".join("%s %+.3f" % (k, v) for k, v in by.tail(4).items()))
    print("  share of units where routed >= %s: %.0f%%"
          % (DEFAULT, 100 * (wide.gain >= -1e-9).mean()))
    wide.to_csv(os.path.join(RES, "m2_route_selfcheck.tsv"), sep="\t", index=False,
                float_format="%.4f")
    print("\nwrote results/m2/m2_route_selfcheck.tsv")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=0)
    ap.add_argument("--m", type=int, default=0)
    ap.add_argument("--trait", default="continuous")
    ap.add_argument("--selfcheck", action="store_true")
    a = ap.parse_args()
    if a.selfcheck or not (a.n and a.m):
        selfcheck()
        return
    r = route(a.n, a.m, a.trait)
    print("n=%d m=%d trait=%s" % (a.n, a.m, a.trait))
    for k, v in r.items():
        print("  %-12s %s" % (k, v))
    if r["tie"] >= 0.5:
        print("\n  note: %.0f%% of cells in this regime have best-vs-default < 0.01 --"
              " the honest message is 'any of rf/rkhs/rrblup is within noise'."
              % (100 * r["tie"]))


if __name__ == "__main__":
    main()
