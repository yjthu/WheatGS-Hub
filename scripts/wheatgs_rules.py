# -*- coding: utf-8 -*-
"""Single source of truth for the decision thresholds used by the serving code.

Scope: the CLI modules (`wheatgs_decide`, `wheatgs_integrate`, `wheatgs_match`,
`predict_with_library`, `wheatgs_route`). The figure scripts keep their literals
-- they are byte-frozen and already carry seven machine checks -- but every
threshold they draw is also asserted from data by the three number audits, so a
change here that is not mirrored there shows up as an audit failure, not as a
silent divergence.

Rule: change a number here, then run
    python scripts/wheatgs_rules.py --selfcheck
which compares this file against the modules that import it, and against the
values pinned in docs/legends/*.md through `caption_number_audit`.
"""
from __future__ import annotations

import argparse
import json
import sys

# ------------------------------------------------------------------ thresholds
PH_MAX = 0.20          # L1: |Cohen's d| below this -> phenotypes comparable
KP_MIN = 0.10          # L3: kp90 above this -> related enough to merge/transfer
MIN_ALIGN = 1000       # two sets are alignable when they share this many markers
COV_MIN = 0.90         # a library model may be applied at >= 90% marker coverage
MERGE_MIN_GAIN = 0.02  # mean delta that counts as a real gain, not noise
FST_STRONG = 0.06      # transfer band: measured cross r holds up
FST_MODERATE = 0.12
FST_AVOID = 0.15
N_MIN = 100            # below this many training lines nothing predicts
TIER_CUTS = (0.20, 0.30, 0.40)   # archive / usable / recommended on grouped r
KIN_MARKERS = 3000     # kinship uses this many evenly spaced common markers
MIN_COMMON = 200       # below this the kinship estimate is not made

# Retention of a borrowed model, recomputed from the tracked transfer
# experiment (docs/d6_transfer_effects.tsv, p2g, 2026-11-21): T1 n=25, T2 n=60.
# T3 used to carry 0.270 from work/_figbuild/data/fig_data_6c.tsv, a 11-17
# intermediate built before the v2 comparability rule (same-named environment
# column on both sides, min n >= 25). Under the current rule the T3 pairs share
# no comparable trait column and yield no units, so T3 is now reported as
# unmeasured instead of carrying a number no current run can reproduce.
# T4 is cross-chip: no library pair holds up, so it is a refusal, not a band.
# (median, q25, q75, n)
RETENTION = {
    "T1": (0.8990, 0.7630, 1.0590, 25),
    "T2": (0.4190, 0.1613, 0.6472, 60),
    "T3": (None, None, None, 0),
    "T4": (0.000, 0.000, 0.000, 0),
}
RETENTION_MEASURED = ("T1", "T2")

# Fitting cost relative to RR-BLUP: per-fold ratio, then the median over the
# same 240 folds, all six models timed in one exclusive process
# (docs/m2_cost_paired.tsv -> docs/m2_cost_by_model.tsv, 2026-11-24).
# The earlier numbers (28.75 / 9.29 / 5.17 / 5.07 / 0.56) divided per-model
# medians that had been recorded under different concurrency; the RR-BLUP
# denominator was ~4x too large, so every ratio was ~4x too small.
# Mean is carried for reconciliation only and is NOT a drop-in substitute.
COST_RATIO_MEDIAN = dict(dnngp=126.0, rf=48.8, menet=16.6, lightgbm=39.7,
                         rrblup=1.00, rkhs=1.04)
COST_RATIO_MEAN = dict(dnngp=91.2, rf=37.8, menet=9.5, lightgbm=39.2,
                       rrblup=1.00, rkhs=1.08)

# Where each number comes from, so a reader can walk back from a verdict.
# The figure cell is the CURRENT 7-panel / 15-sub-plot layout (a-g); "none"
# means the rule is only evidenced by the data file, not by a drawn cell.
EVIDENCE = {
    "PH_MAX": ("Fig4 f1", "docs/d6_phenotype_comparability.tsv",
               "R3 units below 0.20 = 186 of 252"),
    "KP_MIN": ("Fig4 d3", "docs/d6_merge_strata.tsv",
               "gain turns positive above kp90 0.10"),
    "MIN_ALIGN": ("Fig4 d2", "docs/d6_panel_links.tsv",
                  "cross-chip pairs share ~0 markers, not few"),
    "COV_MIN": ("Fig3 f", "results/m2/m2_coverage_sensitivity.tsv",
                "mean dr -0.005 at 0.95, -0.010 at 0.90 (1.3% of units lose "
                ">0.05), -0.016 at 0.85, -0.023 at 0.80 (12%); the collapse is "
                "below 0.6, so 0.90 is a conservative gate, not a cliff"),
    "MERGE_MIN_GAIN": ("none", "docs/d6_merge_pair_matrix.tsv",
                       "verdict threshold used for can_pool; d3's 0.05 note is "
                       "a different cut"),
    "FST_STRONG": ("Fig4 f2", "docs/d6_merge_strata.tsv",
                   "Fst enters the best rule but its step shape is not drawn"),
    "N_MIN": ("none", "results/m2/m2_accuracy_analysis_p2g.tsv",
              "r turns positive at n = 100; b2 plots h2 against n, not r"),
    "TIER_CUTS": ("Fig3 c", "docs/panel_quality_tiers.tsv",
                  "tier boundaries on grouped-fold r"),
    "RETENTION": ("Fig4 d1", "docs/d6_transfer_effects.tsv",
                  "T1 n=25 / T2 n=60 under the v2 rule; T3 unmeasured"),
    "COST_RATIO_MEDIAN": ("Fig4 c2", "docs/m2_cost_by_model.tsv",
                          "240 paired folds, one exclusive process"),
}


def provenance(name):
    return dict(rule=name, value=globals().get(name), evidence=EVIDENCE.get(name))


def retention_band(tier):
    """The band a borrowed model retains, plus whether it was measured.

    `measured=False` is not the same as a band of zero: T3 has no units under
    the current comparability rule, so a caller must not multiply by it.
    """
    med, lo, hi, n = RETENTION.get(tier, RETENTION["T3"])
    return dict(tier=tier, median=med, q25=lo, q75=hi, n_units=n,
                measured=tier in RETENTION_MEASURED,
                refused=(tier == "T4"))


# ------------------------------------------------------------------ selfcheck
def selfcheck():
    """Every serving module must agree with this file. Figures are audited
    separately against data, so a threshold change has to be made in both."""
    import os
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    problems = []

    def cmp(mod, attr, want, label=None):
        got = getattr(mod, attr, None)
        if got is None:
            problems.append("%s.%s missing" % (mod.__name__, attr))
        elif abs(float(got) - float(want)) > 1e-12:
            problems.append("%s.%s = %r, rules say %r"
                            % (mod.__name__, attr, got, want))

    try:
        import wheatgs_decide as D
        cmp(D, "PH_MAX", PH_MAX)
        cmp(D, "KP_MIN", KP_MIN)
        cmp(D, "MERGE_MIN_GAIN", MERGE_MIN_GAIN)
    except Exception as e:                                    # pragma: no cover
        problems.append("cannot import wheatgs_decide: %s" % e)
    try:
        import wheatgs_integrate as I
        cmp(I, "PH_MAX", PH_MAX)
        cmp(I, "KP_MIN", KP_MIN)
        cmp(I, "MIN_ALIGN", MIN_ALIGN)
        cmp(I, "MIN_COMMON", MIN_COMMON)
        cmp(I, "KIN_MARKERS", KIN_MARKERS)
    except Exception as e:                                    # pragma: no cover
        problems.append("cannot import wheatgs_integrate: %s" % e)
    try:
        import wheatgs_route as R
        if getattr(R, "DEFAULT", None) != "rrblup":
            problems.append("wheatgs_route.DEFAULT = %r, expected rrblup"
                            % getattr(R, "DEFAULT", None))
    except Exception as e:                                    # pragma: no cover
        problems.append("cannot import wheatgs_route: %s" % e)

    # the delivery-side coverage gate lives as an argparse default
    try:
        import inspect
        import predict_with_library as P
        src = inspect.getsource(P.main)
        if "default=%.2f" % COV_MIN not in src:
            problems.append("predict_with_library --min-coverage default is not %.2f"
                            % COV_MIN)
    except Exception as e:                                    # pragma: no cover
        problems.append("cannot inspect predict_with_library: %s" % e)

    # RETENTION must be recomputable from the tracked transfer experiment. It
    # once pointed at a work/ intermediate and silently drifted 17% on T2; a
    # rule that cannot be rebuilt from docs/ is not a rule, it is a memory.
    # 证据指针必须指向真实存在的文件。COV_MIN 曾经指着 docs/m2_coverage_sensitivity.tsv，
    # 而该文件实际在 results/m2/ 下 —— 没有任何东西会告诉你不一致，除非人来查。
    _root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    for _k, _v in EVIDENCE.items():
        _path = _v[1]
        if _path == "none":
            continue
        if not os.path.exists(os.path.join(_root, _path)):
            problems.append("EVIDENCE[%s] points at a missing file: %s"
                            % (_k, _path))

    import csv as _csv
    import numpy as _np
    _p = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                      "docs", "d6_transfer_effects.tsv")
    if not os.path.exists(_p):
        problems.append("docs/d6_transfer_effects.tsv missing: RETENTION cannot "
                        "be verified")
    else:
        _per = {}
        with open(_p, encoding="utf-8") as fh:
            for r in _csv.DictReader(fh, delimiter="\t"):
                try:
                    v = float(r.get("transfer_eff") or "")
                except (TypeError, ValueError):
                    continue
                if _np.isfinite(v):
                    _per.setdefault(r["tier"], []).append(v)
        for _t, (_med, _lo, _hi, _n) in RETENTION.items():
            _v = _np.array(_per.get(_t, []), float)
            if _v.size != _n:
                problems.append("RETENTION[%s] n=%d, docs/d6_transfer_effects.tsv "
                                "has %d" % (_t, _n, _v.size))
                continue
            if _v.size == 0:
                continue
            for _got, _want, _name in ((_np.median(_v), _med, "median"),
                                       (_np.percentile(_v, 25), _lo, "q25"),
                                       (_np.percentile(_v, 75), _hi, "q75")):
                if abs(float(_got) - float(_want)) > 1e-4:
                    problems.append("RETENTION[%s].%s = %.4f, docs gives %.4f"
                                    % (_t, _name, _want, _got))

    print("rules: PH_MAX %.2f | KP_MIN %.2f | MIN_ALIGN %d | COV_MIN %.2f | "
          "MERGE_MIN_GAIN %.2f | N_MIN %d" %
          (PH_MAX, KP_MIN, MIN_ALIGN, COV_MIN, MERGE_MIN_GAIN, N_MIN))
    for p in problems:
        print("FAIL", p)
    print("selfcheck:", "PASS" if not problems else "FAIL (%d)" % len(problems))
    return 0 if not problems else 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selfcheck", action="store_true")
    ap.add_argument("--dump", action="store_true", help="print every threshold")
    ap.add_argument("--provenance", default="")
    a = ap.parse_args()
    if a.selfcheck:
        return selfcheck()
    if a.provenance:
        print(json.dumps(provenance(a.provenance), ensure_ascii=False, indent=1))
        return 0
    if a.dump:
        out = dict(PH_MAX=PH_MAX, KP_MIN=KP_MIN, MIN_ALIGN=MIN_ALIGN,
                   COV_MIN=COV_MIN, MERGE_MIN_GAIN=MERGE_MIN_GAIN, N_MIN=N_MIN,
                   TIER_CUTS=TIER_CUTS, KIN_MARKERS=KIN_MARKERS,
                   MIN_COMMON=MIN_COMMON, RETENTION=RETENTION,
                   COST_RATIO_MEDIAN=COST_RATIO_MEDIAN,
                   COST_RATIO_MEAN=COST_RATIO_MEAN)
        print(json.dumps(out, ensure_ascii=False, indent=1))
        return 0
    ap.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
