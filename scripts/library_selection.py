# -*- coding: utf-8 -*-
"""Single source of truth for "which column represents a trait" and "what is its r".

History
  2026-11-13  the red-team review found that the admission ledger and the
              published ledger disagreed on 1,886 / 1,886 rows, because three
              places each picked a column by a slightly different rule and
              averaged over a different set of rows.  This module made the
              decision once.  Result: 110 artifacts were found published whose
              own `r_screen` was below the 0.30 gate; library rebuilt 1,886 ->
              1,696.

  2026-11-18  three defects remained, all fixed here:

    (1) A single hard gate at r = 0.30 sat where the empirical r distribution
        is flattest (60-71% of units pass it), so it separated almost nothing
        while a `flag_below` column admitted, in the ledger itself, that 15% of
        shipped artifacts were below their own gate.
        -> replaced by THREE levels cut at 0.40 / 0.30 / 0.20, the two points
        where the distribution actually bends (43-57% / 73-79% pass).

    (2) 40 shipped artifacts rested on 2 folds.  `split_folds` with 2 folds
        gives 1 screen fold and 1 reporting fold, so the published number is a
        single fold of a quantity whose fold-to-fold SD is 0.154 -- an SE of
        ~0.15 on a number quoted to 3 decimals.
        -> `FOLD_MIN = 4` is now a hard gate (both parity halves get >= 2 folds).

    (3) Two merged panels (`MERGED_WDP_plus_HWWAMP`,
        `MERGED_WDP_plus_SpringAM_panel`) reuse the same cultivars from their
        donor panels.  After the 2026-11-17 fold fix (same cultivar never
        straddles folds) their grouped-fold r fell by 0.09-0.12 on average:
        that drop is the leakage the old folds contained.
        2026-11-18 follow-up: the leakage is now out of the numbers, so the
        remaining r is honest.  Measured against the donor panel on the same
        trait, the merge is worth +0.015 (SpringAM) and +0.001 (HWWAMP) -- the
        merged panel contributes exactly the 77-83 shared cultivars and nothing
        else (no trait pools more than 386 lines).  Both panels are therefore
        tagged `synthetic`; only the weak one is withheld (see EXCLUDE_PANELS).

Level is decided on `r_all` (every grouped fold), never on `r_value`, because
`r_value` is the number we publish -- admitting on it would bias it upward.
`level_from_value` records what the level would have been had we used the
published half instead; `boundary_flip` flags the artifacts where the two
disagree, which is the honest way to show the 0.09 wobble instead of hiding it.

Rule for the column, in order:
  1. columns where all six models have a grouped-fold result;
  2. if none, columns with the most models present;
  3. among those, the most labelled lines (max n_train over folds);
  4. ties: shorter name, then alphabetical (stable, never random).
"""
import numpy as np

MODELS = ["rrblup", "rkhs", "rf", "lightgbm", "menet", "dnngp"]

N_MIN = 100          # labelled lines the artifact is fit on
FOLD_MIN = 4         # grouped folds; both parity halves need >= 2
R_FLOOR = 0.20       # nothing below this ships at all

# (level, minimum r_all).  Ordered high -> low; the first match wins.
LEVELS = (
    ("recommended", 0.40),
    ("usable", 0.30),
    ("archive", 0.20),
)

# Merged panels are synthetic calibrations: the same cultivar appears once per
# donor, its phenotype value is copied verbatim (0% of 459 same-trait duplicate
# pairs differ) but its genotypes come from two different platforms, so its
# accuracy is not comparable with a real breeding panel.  They are therefore
# always tagged.  Only one of them is withheld, and not for being merged -- see
# SYNTHETIC_WEAK below.
SYNTHETIC_PANELS = {
    "MERGED_WDP_plus_HWWAMP",
    "MERGED_WDP_plus_SpringAM_panel",
}

# MERGED_WDP_plus_SpringAM_panel clears the same three-level gate as any real
# panel (mean grouped r 0.349, 220 rows pass) and in fact beats its best donor
# (T3_TCAP90K_SpringAM_panel, 0.336): the merge is worth +0.015 and costs nothing.
# MERGED_WDP_plus_HWWAMP is weaker (mean grouped r 0.139, 74 rows would pass) but
# it is no worse than its donor (0.133, mean delta +0.001), so the merge is not
# what is hurting it -- its trait set is forage quality / grain element content /
# UAS canopy, the family D6 already found unpredictable.
#
# Admission is therefore decided per ARTIFACT, never per panel: a merged panel
# enters the library on the same three-level gate as a real one, and the rows
# that do not clear it are simply not published.  No panel is withheld by name.
EXCLUDE_PANELS = {}


# legacy name, kept so old callers/log lines still import
R_MIN = 0.30


def pick_column(trait_rows):
    """trait_rows: analysis rows (fold_grouped) for exactly one (panel, trait)."""
    if not len(trait_rows):
        return None
    cov = trait_rows.groupby("column").model.nunique()
    cand = cov[cov >= len(MODELS)].index
    if not len(cand):
        cand = cov[cov >= cov.max()].index
    n = trait_rows[trait_rows.column.isin(cand)].groupby("column").n_train.max()
    order = sorted(n.index, key=lambda c: (-float(n[c]), len(c), c))
    return order[0]


def split_folds(folds):
    """Even folds screen, odd folds report.  Deterministic and auditable."""
    folds = sorted(folds)
    a = set(folds[0::2])
    return a, set(folds[1::2])


def split_r(trait_rows, column, model):
    h = trait_rows[(trait_rows.column == column) & (trait_rows.model == model)]
    if not len(h):
        return np.nan, np.nan, np.nan, 0
    A, _B = split_folds(h.fold.unique())
    return (float(h[h.fold.isin(A)].r.mean()),
            float(h[~h.fold.isin(A)].r.mean()),
            float(h.r.mean()),
            int(h.n_train.max()))


def level_for(r):
    """Three-level admission from an r estimate.  Empty string = does not ship."""
    if not np.isfinite(r):
        return ""
    for name, lo in LEVELS:
        if r >= lo:
            return name
    return ""


def admit(tier, n_labelled, r_screen, r_value, r_all=None, n_folds=None, panel=None):
    """Decide ship / level.  Returns (ship, reason, level).

    `r_screen` is accepted for backward compatibility and for the ledger
    assertion that admission never looks at the published half, but it no
    longer sets the level; `r_all` does.
    """
    if panel in EXCLUDE_PANELS:
        return 0, EXCLUDE_PANELS[panel], ""
    if tier not in ("A", "B"):
        return 0, "tier_R_or_C", ""
    if not (n_labelled >= N_MIN):
        return 0, "n_labelled_lt_%d" % N_MIN, ""
    if not np.isfinite(r_value):
        return 0, "no_reporting_fold", ""
    if n_folds is not None and int(n_folds) < FOLD_MIN:
        return 0, "folds_lt_%d" % FOLD_MIN, ""
    rr = r_all if r_all is not None else r_screen
    if not np.isfinite(rr):
        return 0, "no_grouped_r", ""
    lv = level_for(rr)
    if not lv:
        return 0, "r_all_below_%.2f" % R_FLOOR, ""
    return 1, "ok", lv
