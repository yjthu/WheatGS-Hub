#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Two decision interfaces over the measured D6 / M2 evidence.

    recommend_merge(target, donor, traits=None)   -- may these two panels be pooled?
    match_panel(query_panel=..., query_markers=..., trait=None)  -- which panel to train on?

Design rules (docs/D9_decisions_20261111.md §4, docs/d6_match_service_design.md):

  * Nothing here is extrapolated. Every number comes from a table that was
    measured on this library. A gate whose inputs are missing returns
    ``None`` and the caller downgrades the verdict to ``cannot_tell``.
  * The relatedness gate runs in opposite directions on purpose:
        merge    -> kp90 must be LARGE  (> 0.10): a donor that is too close
                    adds no independent information (D6: saturation at 0.10)
        transfer -> Fst must be SMALL  (<= 0.06 / <= 0.12): a query that is too
                    divergent cannot be predicted (D6: step function, Fst>0.15 -> r 0.02)
  * Platform is only "same" when both panels belong to a project family that
    was actually measured together. Everything else is unknown, not "other",
    because calling two arbitrary panels "same platform" is the one mistake
    that silently produces a confident wrong answer.

CLI:
    python wheatgs_decide.py --selfcheck
    python wheatgs_decide.py --merge T3_WDP T3_TCAP90K_SpringAM_panel
    python wheatgs_decide.py --match-panel CN_Landrace272 --top 8
    python wheatgs_decide.py --match-markers my_markers.txt --trait GY
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from collections import Counter, defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DOCS = os.path.join(ROOT, "docs")
GS = os.path.join(ROOT, "gsready")

# ---------------------------------------------------------------- constants
# One source of truth: scripts/wheatgs_rules.py. Do not re-declare these here.
from wheatgs_rules import (PH_MAX, KP_MIN, MERGE_MIN_GAIN, MIN_ALIGN,  # noqa: E402
                           FST_STRONG, FST_MODERATE, FST_AVOID)

# Project families that were actually measured against each other in D6.
# Anything else stays unknown; see module docstring.
_PLATFORM_RULES = (
    ("CIMMYT", "CIMMYT"),
    ("T3_NSGCwheat9K", "NSGC9K"),
    ("T3_TCAP90K", "TCAP90K"),
    ("T3_WDP", "TCAP90K"),
)


def platform_family(panel):
    """Project family used by the D6 experiments, or None when not known."""
    p = str(panel)
    for prefix, fam in _PLATFORM_RULES:
        if p.startswith(prefix):
            return fam
    return None


def _num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def _rows(name):
    path = os.path.join(DOCS, name)
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as fh:
        return list(csv.DictReader(fh, delimiter="\t"))


def _bool(x):
    return str(x).strip().lower() in ("true", "1", "yes")


class KB:
    """Lazy knowledge base over the delivered measurement tables."""

    def __init__(self):
        self.comp = _rows("d6_phenotype_comparability.tsv")
        self.links = _rows("d6_panel_links.tsv")
        self.pair_matrix = _rows("d6_merge_pair_matrix.tsv")
        self.merge_rule = _rows("d6_merge_recommendation_rule.tsv")
        self.transfer = _rows("d6_transfer_matrix.tsv")
        self.relatedness = _rows("d6_pair_relatedness.tsv")
        self.tiers = _rows("panel_quality_tiers.tsv")
        self.versions = _rows("current_genome_versions.tsv")

        self.tier = {}
        for r in self.tiers:
            self.tier[r.get("panel", "")] = r.get("tier", "")

        self.version = {}
        for r in self.versions:
            key = r.get("panel") or (list(r.values())[0] if r else "")
            val = r.get("genome_version") or r.get("label") or ""
            if key:
                self.version[key] = val

        # (a, b) -> link row, both directions
        self.link = {}
        for r in self.links:
            a, b = r.get("panel_a"), r.get("panel_b")
            if not a or not b:
                continue
            self.link[(a, b)] = r
            self.link[(b, a)] = r

        # (a, b) -> (kp90, fst) from the relatedness table
        self.rel = {}
        for r in self.relatedness:
            a, b = r.get("panel_a"), r.get("panel_b")
            if not a or not b:
                continue
            self.rel[(a, b)] = (_num(r.get("kp90")), _num(r.get("fst")))
            self.rel[(b, a)] = (_num(r.get("kp90")), _num(r.get("fst")))

        self._markers = {}
        self.panels = sorted(
            os.path.basename(d)[:-3] for d in
            __import__("glob").glob(os.path.join(GS, "*_v1"))
            if os.path.isdir(d))

    # -------------------------------------------------------------- markers
    def marker_set(self, panel, which=None):
        """Marker set of a panel.

        Default is the gs_core set, because that is what d6_panel_links and the
        models were computed on; marker_coords.tsv carries the pre-pruning set
        and would overstate coverage by several thousand markers.  `which`
        forces one source and is used by the self-check.
        """
        key = (panel, which or "auto")
        if key in self._markers:
            return self._markers[key]

        core = os.path.join(GS, panel + "_v1", "gs_core", "markers_gs_core.tsv")
        coords = os.path.join(GS, panel + "_v1", "marker_coords.tsv")
        out = set()
        if which in (None, "gs_core") and os.path.exists(core):
            with open(core, encoding="utf-8") as fh:
                rd = csv.DictReader(fh, delimiter="\t")
                for row in rd:
                    m = row.get("marker")
                    if m:
                        out.add(m)
            self.marker_set_source = "gs_core"
        elif which in (None, "coords") and os.path.exists(coords):
            with open(coords, encoding="utf-8") as fh:
                rd = csv.reader(fh, delimiter="\t")
                head = next(rd, None)
                idx = 0
                if head:
                    try:
                        idx = [h.strip().lower() for h in head].index("marker")
                    except ValueError:
                        idx = 0
                for row in rd:
                    if len(row) > idx and row[idx]:
                        out.add(row[idx])
            if which is None:
                self.marker_set_source = "coords(no gs_core)"
        self._markers[key] = out
        return out

    def marker_source(self, panel):
        core = os.path.join(GS, panel + "_v1", "gs_core", "markers_gs_core.tsv")
        return "gs_core" if os.path.exists(core) else "marker_coords (no gs_core)"

    def overlap(self, a, b):
        ma, mb = self.marker_set(a), self.marker_set(b)
        if not ma or not mb:
            return None, None
        inter = len(ma & mb)
        union = len(ma | mb)
        return inter, (inter / union if union else 0.0)

    # --------------------------------------------------------------- lookup
    def check_panel(self, panel):
        if panel not in self.panels:
            near = [p for p in self.panels if panel.lower() in p.lower()]
            msg = "unknown panel %r" % panel
            if near:
                msg += "; did you mean: " + ", ".join(near[:6])
            raise KeyError(msg)

    def rbase_for(self, panel):
        """Baseline CV r of a target panel, from the measured comparability rows."""
        vals = [_num(r.get("r_base")) for r in self.comp if r.get("target") == panel]
        vals = [v for v in vals if v is not None]
        return sum(vals) / len(vals) if vals else None


# ---------------------------------------------------------------- interface 1
def recommend_merge(target, donor, traits=None, kb=None,
                    ph_max=None, kp_min=None):
    """Can `donor` be pooled into `target`'s training set, and what would it buy?

    Returns a dict. `verdict` is one of
        can_pool | passes_but_no_gain | same_individuals | cannot | cannot_tell
    `cannot_tell` means a gate had no measurement to run on -- not that the
    answer is no.
    """
    ph = float(PH_MAX if ph_max is None else ph_max)
    kpm = float(KP_MIN if kp_min is None else kp_min)
    kb = kb or KB()
    kb.check_panel(target)
    kb.check_panel(donor)
    if target == donor:
        raise ValueError("target and donor are the same panel")

    link = kb.link.get((target, donor))
    n_common_lines = int(_num(link.get("n_common_lines"))) if link and link.get("n_common_lines") not in (None, "") else None
    cover, jaccard = kb.overlap(target, donor)
    if link and link.get("n_common_markers") not in (None, ""):
        cover = int(_num(link.get("n_common_markers")))

    fam_t, fam_d = platform_family(target), platform_family(donor)
    if fam_t and fam_d:
        same_platform = fam_t == fam_d
    else:
        same_platform = None

    rel = kb.rel.get((target, donor))
    kp90_pair, fst_pair = rel if rel else (None, None)

    want = None
    if traits:
        want = set(t.strip() for t in (traits.split(",") if isinstance(traits, str) else traits) if t.strip())

    rows = [r for r in kb.comp if r.get("target") == target and r.get("donor") == donor]
    if want:
        rows = [r for r in rows if r.get("trait_token") in want]

    if not rows:
        return {
            "interface": "recommend_merge",
            "target": target, "donor": donor,
            "verdict": "cannot_tell",
            "expected_delta": None,
            "expected_delta_source": "no_measurement",
            "platform": {"target_family": fam_t, "donor_family": fam_d,
                         "same_platform": same_platform},
            "n_common_markers": cover,
            "marker_jaccard": jaccard,
            "n_common_lines": n_common_lines,
            "kp90": kp90_pair, "fst": fst_pair,
        "gates_used": dict(max_abs_cohen_d=round(ph, 3), min_kp90=round(kpm, 3),
                           delivery_default=dict(max_abs_cohen_d=PH_MAX,
                                                 min_kp90=KP_MIN),
                           overridden=bool(
                               (ph_max is not None and abs(ph - PH_MAX) > 1e-9) or
                               (kp_min is not None and abs(kpm - KP_MIN) > 1e-9))),
            "tiers": {"target": kb.tier.get(target), "donor": kb.tier.get(donor)},
            "traits": [],
            "reason": "this pair was never run through the merge experiment; "
                      "coverage and relatedness are reported but no delta can be claimed",
            "notes": [
                "delta is only ever taken from a measured cell, never extrapolated",
                "a missing measurement is reported as cannot_tell, not as a negative",
            ],
        }

    units = []
    for r in rows:
        d = _num(r.get("abs_cohen_d"))
        rule = (r.get("rule") or "").strip()
        kp = _num(r.get("kp90"))
        splat = r.get("same_plat")
        if splat not in (None, ""):
            l2 = _bool(splat)
        else:
            l2 = same_platform
        gates = {
            # v2: a unit outside R3 has no comparable column, so L1 is UNMEASURED
            # (None -> cannot_tell), never False. Counting it as a fail would
            # silently turn "we could not check" into "it does not pass".
            "L1_phenotype": (None if (d is None or (rule and rule != "R3"))
                             else (d < ph)),
            "L2_platform": l2,
            "L3_kinship": None if kp is None else (kp > kpm),
            "L4_independent": None if n_common_lines is None else (n_common_lines == 0),
        }
        # 确定失败必须压过"未知"：L1 未测量时，若 L2 已经 False，真正的拦路者是 L2。
        # 旧写法按顺序 break，会把 L1_phenotype_unknown 报成原因，掩盖确定的失败。
        order = ("L1_phenotype", "L2_platform", "L3_kinship", "L4_independent")
        fails = [g for g in order if gates[g] is False]
        if fails:
            blocked = fails[0]
        else:
            unknown = [g for g in order if gates[g] is None]
            blocked = (unknown[0] + "_unknown") if unknown else "pass"
        units.append({
            "trait_token": r.get("trait_token"),
            "rule": rule,
            "abs_cohen_d": d,
            "kp90": kp,
            "delta_measured": _num(r.get("delta")),
            "r_base": _num(r.get("r_base")),
            "gates": gates,
            "blocked_at": blocked,
            "passes": blocked == "pass",
        })

    if kp90_pair is None:
        kp_vals = [u["kp90"] for u in units if u["kp90"] is not None]
        kp90_pair = sum(kp_vals) / len(kp_vals) if kp_vals else None

    usable = [u for u in units if u["passes"]]
    deltas = [u["delta_measured"] for u in usable if u["delta_measured"] is not None]
    mean_delta = sum(deltas) / len(deltas) if deltas else None

    if usable and mean_delta is not None and mean_delta > MERGE_MIN_GAIN:
        verdict = "can_pool"
    elif usable:
        verdict = "passes_but_no_gain"
    elif n_common_lines:
        verdict = "same_individuals"
    elif any(u["blocked_at"].endswith("_unknown") for u in units) and not any(
            g is False for u in units for g in u["gates"].values()):
        verdict = "cannot_tell"
    else:
        verdict = "cannot"

    blocked_hist = Counter(u["blocked_at"] for u in units)
    notes = []
    if verdict == "same_individuals":
        notes.append("the two panels share %d material_key(s); pooled CV would leak "
                     "the same individual across train and test" % n_common_lines)
    if same_platform is None:
        notes.append("platform family unknown for at least one panel; the L2 gate "
                     "cannot be evaluated outside the measured project families")
    if not usable:
        band = _band_for(kb, kb.rbase_for(target))
        if band:
            notes.append("no usable trait here; the all-bands rule table for a target "
                         "with baseline r ~ %s predicts a mean delta of %s (band %s) -- "
                         "reported as context only, not as this pair's expectation"
                         % (_fmt(kb.rbase_for(target)), _fmt(_num(band["mean_delta"])),
                            band["rbase_band"]))

    return {
        "interface": "recommend_merge",
        "target": target, "donor": donor,
        "verdict": verdict,
        "expected_delta": mean_delta,
        "expected_delta_source": "measured" if usable else "none",
        "platform": {"target_family": fam_t, "donor_family": fam_d,
                     "same_platform": same_platform},
        "n_common_markers": cover,
        "marker_jaccard": jaccard,
        "n_common_lines": n_common_lines,
        "kp90": kp90_pair, "fst": fst_pair,
        "gates_used": dict(max_abs_cohen_d=round(ph, 3), min_kp90=round(kpm, 3),
                           delivery_default=dict(max_abs_cohen_d=PH_MAX,
                                                 min_kp90=KP_MIN),
                           overridden=bool(
                               (ph_max is not None and abs(ph - PH_MAX) > 1e-9) or
                               (kp_min is not None and abs(kpm - KP_MIN) > 1e-9))),
        "tiers": {"target": kb.tier.get(target), "donor": kb.tier.get(donor)},
        "n_traits_shared": len(units),
        "n_traits_usable": len(usable),
        "blocked_at": dict(blocked_hist),
        "traits": units,
        "notes": notes,
    }


def _band_for(kb, rbase):
    if rbase is None:
        return None
    for r in kb.merge_rule:
        band = (r.get("rbase_band") or "").strip()
        if not band or band == "any":
            continue
        if band.startswith("<"):
            if rbase < float(band[1:]):
                return r
        elif "-" in band:
            lo, hi = band.split("-")
            if float(lo) <= rbase < float(hi):
                return r
        elif band.startswith(">"):
            if rbase >= float(band[1:]):
                return r
    return None


def _fmt(x, nd=4):
    return "NA" if x is None else ("%." + str(nd) + "f") % x


# ---------------------------------------------------------------- interface 2
def _band(fst, same_platform):
    if same_platform is False:
        return "avoid", "cross-platform"
    if fst is None:
        return "unknown", "no_fst"
    if fst <= FST_STRONG:
        return "strong", "fst<=%.2f" % FST_STRONG
    if fst <= FST_MODERATE:
        return "moderate", "fst<=%.2f" % FST_MODERATE
    if fst > FST_AVOID:
        return "avoid", "fst>%.2f" % FST_AVOID
    return "undetermined", "%.2f<fst<=%.2f has no measured direction" % (FST_MODERATE, FST_AVOID)


# Per-band mean r of the measured same-platform directions (shared-material
# directions dropped).  These are NOT the cumulative figures in
# d6_match_service_design.md: that table bands by "Fst <= threshold", so its
# "<=0.12 -> 0.24" mixes the 18 very good <=0.06 directions with the 6 that sit
# in 0.06-0.12.  A candidate at Fst 0.10 gets 0.104, not 0.24.
# The strong figure is 0.240 and not the 0.283 printed in the design doc: that
# 0.283 includes CIMMYT_130K <-> CIMMYT_GCA1205, which shares 524 material_key
# values and therefore measures the same individuals twice (r 0.737 / 0.518).
# The design doc drops that pair in its own ranking table but kept it here.
BAND_R = {"strong": 0.240, "moderate": 0.104, "undetermined": 0.057, "avoid": 0.018}


def match_panel(query_panel=None, query_markers=None, trait=None, top_k=10,
                min_coverage=MIN_ALIGN, kb=None):
    """Which delivered panel should a query be trained against?

    Either pass an existing panel name (then Fst / measured transfer r are
    available) or a list of marker ids / a .txt file (then only coverage and
    platform are available, and every candidate is marked not_measured).
    """
    kb = kb or KB()

    if query_panel is not None:
        kb.check_panel(query_panel)
        query_label = query_panel
        qmarkers = None
    elif query_markers is not None:
        if isinstance(query_markers, str):
            path = query_markers
            if os.path.exists(path):
                with open(path, encoding="utf-8") as fh:
                    qmarkers = set(l.strip() for l in fh if l.strip())
            else:
                qmarkers = set(x.strip() for x in query_markers.split(",") if x.strip())
        else:
            qmarkers = set(str(x).strip() for x in query_markers if str(x).strip())
        query_label = "external(%d markers)" % len(qmarkers)
    else:
        raise ValueError("pass query_panel= or query_markers=")

    # measured transfer, aggregated per donor panel
    measured = defaultdict(lambda: {"r": [], "fst": None, "kp90": None})
    if query_panel is not None:
        for r in kb.transfer:
            if r.get("query_panel") != query_panel:
                continue
            if trait and r.get("trait_token") != trait:
                continue
            v = _num(r.get("r_transfer"))
            if v is None:
                continue
            rec = measured[r.get("model_panel")]
            rec["r"].append(v)
            if rec["fst"] is None:
                rec["fst"] = _num(r.get("fst"))
                rec["kp90"] = _num(r.get("kp90"))
                rec["same_platform"] = _bool(r.get("same_platform"))

    out = []
    for cand in kb.panels:
        if query_panel is not None and cand == query_panel:
            continue
        if query_panel is not None:
            cover, jac = kb.overlap(query_panel, cand)
            if kb.link.get((query_panel, cand), {}).get("n_common_markers") not in (None, ""):
                cover = int(_num(kb.link[(query_panel, cand)]["n_common_markers"]))
            cov_source = "marker_overlap"
        else:
            cm = kb.marker_set(cand)
            cover = len(qmarkers & cm) if cm else None
            jac = (cover / len(qmarkers | cm)) if (cm and cover is not None and qmarkers | cm) else None
            cov_source = "query_markers"

        fam_cand = platform_family(cand)
        if query_panel is not None:
            fam_q = platform_family(query_panel)
            same = (fam_q == fam_cand) if (fam_q and fam_cand) else None
        else:
            same = None

        rec = measured.get(cand)
        fst_rel_only = None
        if rec and rec["r"]:
            mean_r = sum(rec["r"]) / len(rec["r"])
            fst = rec["fst"]
            kp90 = rec["kp90"]
            if rec.get("same_platform") is not None:
                same = rec["same_platform"]
            band, band_reason = _band(fst, same)
            expected, source = mean_r, "measured"
            n_traits = len(rec["r"])
        else:
            # No transfer was measured for this pair.  d6_pair_relatedness has an
            # Fst, but it comes from a different estimator than the one the band
            # thresholds were calibrated on (the two disagree on 90 of 92
            # directions), so it is reported for context and never used to band.
            fst_rel, kp_rel = kb.rel.get((query_panel, cand), (None, None)) if query_panel else (None, None)
            fst = None
            kp90 = kp_rel
            fst_rel_only = fst_rel
            band, band_reason = _band(fst, same)
            expected = None
            source = "none"
            n_traits = 0

        # The Fst band is a prior.  Where a transfer was actually measured, the
        # measurement overrides it: six directions sit in the "moderate" band and
        # still deliver r ~ 0, so recommending on the band alone would be wrong.
        if cover is not None and cover < min_coverage:
            decision, reason = "excluded", "coverage %s < %d shared markers" % (cover, min_coverage)
        elif same is False:
            decision, reason = "not_recommended", "cross-platform; measured ceiling is r<=0.07"
        elif source == "measured":
            if expected >= 0.20:
                decision, reason = "recommended", "measured r %.3f over %d traits (%s)" % (
                    expected, n_traits, band_reason)
            elif expected >= 0.05:
                decision, reason = "weak", "measured r %.3f only (%s)" % (expected, band_reason)
            else:
                decision, reason = "not_recommended", (
                    "measured r %.3f <= 0.05 despite %s; the prior does not hold here"
                    % (expected, band_reason))
        elif band == "avoid":
            decision, reason = "not_recommended", band_reason
        elif band in ("undetermined", "unknown"):
            decision, reason = "cannot_tell", band_reason
        else:
            decision, reason = "cannot_tell", "gate passes but no transfer was measured"

        out.append({
            "panel": cand,
            "coverage": cover,
            "coverage_source": cov_source,
            "marker_jaccard": jac,
            "same_platform": same,
            "platform_family": fam_cand,
            "fst": fst,
            "fst_relatedness_estimator": fst_rel_only,
            "kp90": kp90,
            "band": band,
            "band_reason": band_reason,
            "expected_r": expected,
            "expected_r_source": source,
            "n_traits": n_traits,
            "tier": kb.tier.get(cand),
            "decision": decision,
            "reason": reason,
        })

    order = {"recommended": 0, "weak": 1, "cannot_tell": 2, "not_recommended": 3, "excluded": 4}
    out.sort(key=lambda d: (order[d["decision"]],
                            -(d["expected_r"] if d["expected_r"] is not None else -9),
                            -(d["coverage"] or 0)))
    return {
        "interface": "match_panel",
        "query": query_label,
        "trait": trait,
        "min_coverage": min_coverage,
        "n_candidates": len(out),
        "candidates": out[:top_k],
    }


# ------------------------------------------------------------------ selfcheck
def selfcheck():
    kb = KB()
    problems = []

    # 1. reproduce the delivered pair matrix verdicts
    bypair = defaultdict(list)
    for r in kb.comp:
        bypair[(r.get("target"), r.get("donor"))].append(r)

    def verdict_of(rows):
        units = []
        link = kb.link.get((rows[0]["target"], rows[0]["donor"]))
        ncl = int(_num(link.get("n_common_lines"))) if link and link.get("n_common_lines") not in (None, "") else -1
        for r in rows:
            d, kp = _num(r.get("abs_cohen_d")), _num(r.get("kp90"))
            # same v2 rule as recommend_merge: outside R3 the phenotype gate is
            # unmeasured, so it must not be counted as a pass
            rule = (r.get("rule") or "").strip()
            g = [d is not None and (not rule or rule == "R3") and d < PH_MAX,
                 _bool(r.get("same_plat")) if r.get("same_plat") not in (None, "") else None,
                 kp is not None and kp > KP_MIN,
                 ncl == 0]
            units.append(all(v is True for v in g))
        gp = [r for r, ok in zip(rows, units) if ok]
        if gp:
            md = sum(_num(r.get("delta")) for r in gp) / len(gp)
            return ("can_pool" if md > MERGE_MIN_GAIN else "passes_but_no_gain"), len(gp)
        if ncl > 0:
            return "same_individuals", 0
        return "cannot", 0

    ref = {(r["target"], r["donor"]): r for r in kb.pair_matrix}
    n_ok = 0
    for key, rows in bypair.items():
        if key not in ref:
            continue
        got, n_usable = verdict_of(rows)
        want = ref[key]["verdict"]
        want_n = int(_num(ref[key]["n_traits_usable"]) or 0)
        if got == want and n_usable == want_n:
            n_ok += 1
        else:
            problems.append("verdict mismatch %s/%s: got %s(n=%d) want %s(n=%d)"
                            % (key[0], key[1], got, n_usable, want, want_n))
    print("[1] merge verdict reproduction: %d/%d pairs identical to d6_merge_pair_matrix.tsv"
          % (n_ok, len([k for k in bypair if k in ref])))

    # 2. band expectations over measured same-platform directions
    pairs = defaultdict(lambda: {"r": [], "fst": None})
    for r in kb.transfer:
        v = _num(r.get("r_transfer"))
        if v is None:
            continue
        k = (r["model_panel"], r["query_panel"])
        pairs[k]["r"].append(v)
        if pairs[k]["fst"] is None:
            pairs[k]["fst"] = _num(r.get("fst"))
            pairs[k]["same_plat"] = _bool(r.get("same_platform"))

    bands = defaultdict(list)
    for (m, q), rec in pairs.items():
        link = kb.link.get((m, q))
        ncl = int(_num(link.get("n_common_lines"))) if link and link.get("n_common_lines") not in (None, "") else 0
        if ncl > 0:
            continue  # shared individuals: not a transfer estimate
        mu = sum(rec["r"]) / len(rec["r"])
        if rec.get("same_plat") is False:
            bands["cross"].append(mu)
            continue
        band, _ = _band(rec["fst"], True)
        bands[band].append(mu)
    print("[2] measured band means (shared-material directions dropped):")
    for b in ("strong", "moderate", "undetermined", "avoid", "unknown", "cross"):
        if bands.get(b):
            vals = bands[b]
            got = sum(vals) / len(vals)
            want = BAND_R.get(b)
            flag = ""
            if want is not None and abs(got - want) > 0.005:
                flag = "  <-- MISMATCH"
                problems.append("band mean %s: %.3f vs constant %.3f" % (b, got, want))
            print("      %-13s n=%2d mean_r=%+.3f  (constant %s)%s"
                  % (b, len(vals), got, "n/a" if want is None else "%+.3f" % want, flag))

    # cumulative thresholds are what d6_match_service_design.md tabulates
    print("[2b] cumulative thresholds (this is the form used in the design doc):")
    same_plat = [v for b in ("strong", "moderate", "undetermined", "avoid")
                 for v in bands.get(b, [])]
    flat = [v for v in same_plat]
    # (threshold, n after dropping shared-individual directions, mean r)
    for thr, want_n, want_r in ((0.06, 16, 0.240), (0.12, 22, 0.203), (0.15, 38, 0.141)):
        sel = []
        for (m, q), rec in pairs.items():
            link = kb.link.get((m, q))
            ncl = int(_num(link.get("n_common_lines"))) if link and link.get("n_common_lines") not in (None, "") else 0
            if ncl > 0:
                continue
            if rec.get("same_plat") is False or rec["fst"] is None:
                continue
            if rec["fst"] <= thr:
                sel.append(sum(rec["r"]) / len(rec["r"]))
        if sel:
            got = sum(sel) / len(sel)
            tag = "" if (len(sel) == want_n and abs(got - want_r) < 0.005) else "  <-- MISMATCH"
            if tag:
                problems.append("cumulative Fst<=%.2f: n=%d mean %.3f, expected n=%d %.3f"
                                % (thr, len(sel), got, want_n, want_r))
            print("      Fst<=%.2f  n=%2d  mean=%+.3f%s" % (thr, len(sel), got, tag))

    # 3. coverage cross-check against the links table
    sample = [(r["panel_a"], r["panel_b"], int(_num(r["n_common_markers"])))
              for r in kb.links[:5] if r.get("n_common_markers")]
    cov_ok = 0
    for a, b, want in sample:
        got, _ = kb.overlap(a, b)
        if got == want:
            cov_ok += 1
        else:
            problems.append("coverage mismatch %s/%s: recomputed %s vs table %s" % (a, b, got, want))
    print("[3] marker-overlap reproduction: %d/%d pairs recomputed from marker_coords.tsv match"
          % (cov_ok, len(sample)))

    # 4. every delivered panel must be visible to the interface
    print("[4] panels visible: %d (expected 42)" % len(kb.panels))
    if len(kb.panels) != 42:
        problems.append("panel count %d != 42" % len(kb.panels))

    if problems:
        print("\nPROBLEMS (%d):" % len(problems))
        for p in problems[:20]:
            print("  -", p)
        return 1
    print("\nselfcheck: PASS (no problem found)")
    return 0


# ----------------------------------------------------------------------- CLI
def _pp(obj):
    print(json.dumps(obj, ensure_ascii=False, indent=2))


def _compact_merge(r):
    print("%s <- %s : %s  delta=%s (%s)  usable %d/%d  platform=%s  common_markers=%s  "
          "lines=%s  kp90=%s  fst=%s"
          % (r["target"], r["donor"], r["verdict"], _fmt(r["expected_delta"], 3),
             r["expected_delta_source"], r.get("n_traits_usable", 0), r.get("n_traits_shared", 0),
             r["platform"]["same_platform"], r["n_common_markers"], r["n_common_lines"],
             _fmt(r["kp90"], 3), _fmt(r["fst"], 4)))
    for k, v in sorted((r.get("blocked_at") or {}).items()):
        print("    blocked %-22s %d" % (k, v))
    for n in r.get("notes") or []:
        print("    note:", n)


def _compact_match(r):
    print("query %s  trait=%s  candidates=%d" % (r["query"], r["trait"], r["n_candidates"]))
    print("  %-32s %7s %6s %7s %-13s %7s %-14s %s"
          % ("panel", "cover", "same", "fst", "band", "exp_r", "decision", "reason"))
    for c in r["candidates"]:
        print("  %-32s %7s %6s %7s %-13s %7s %-14s %s"
              % (c["panel"], c["coverage"], c["same_platform"], _fmt(c["fst"], 4),
                 c["band"], _fmt(c["expected_r"], 3), c["decision"], c["reason"]))


def emit_tables(outdir):
    """Write the two self-check tables promised in D9 section 4."""
    import io
    kb = KB()
    os.makedirs(outdir, exist_ok=True)

    pairs = sorted(set((r["target"], r["donor"]) for r in kb.comp))
    rows = []
    for t, d in pairs:
        r = recommend_merge(t, d, kb=kb)
        rows.append([
            t, d, r["verdict"], _fmt(r["expected_delta"], 4), r["expected_delta_source"],
            r.get("n_traits_shared", 0), r.get("n_traits_usable", 0),
            r["platform"]["same_platform"], r["n_common_markers"], r["n_common_lines"],
            _fmt(r["kp90"], 4), _fmt(r["fst"], 4),
            ";".join("%s=%d" % kv for kv in sorted((r.get("blocked_at") or {}).items())),
        ])
    p1 = os.path.join(outdir, "decision_api_merge_table.tsv")
    with open(p1, "w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh, delimiter="\t")
        w.writerow(["target", "donor", "verdict", "expected_delta", "delta_source",
                    "n_traits_shared", "n_traits_usable", "same_platform",
                    "n_common_markers", "n_common_lines", "kp90", "fst", "blocked_at"])
        w.writerows(rows)

    queries = sorted(set(r["model_panel"] for r in kb.transfer))
    rows2 = []
    for q in queries:
        r = match_panel(query_panel=q, top_k=10 ** 9, kb=kb)
        for c in r["candidates"]:
            if c["decision"] in ("excluded",):
                continue
            rows2.append([q, c["panel"], c["coverage"], c["same_platform"], _fmt(c["fst"], 4),
                          c["band"], _fmt(c["expected_r"], 4), c["expected_r_source"],
                          c["n_traits"], c["tier"], c["decision"], c["reason"]])
    p2 = os.path.join(outdir, "decision_api_match_table.tsv")
    with open(p2, "w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh, delimiter="\t")
        w.writerow(["query_panel", "candidate_panel", "coverage", "same_platform", "fst",
                    "band", "expected_r", "expected_r_source", "n_traits", "tier",
                    "decision", "reason"])
        w.writerows(rows2)

    print("wrote %s (%d rows)" % (p1, len(rows)))
    print("wrote %s (%d rows)" % (p2, len(rows2)))
    c = Counter(x[10] for x in rows2)
    print("match decisions:", dict(c))
    c2 = Counter(x[2] for x in rows)
    print("merge verdicts :", dict(c2))
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--merge", nargs=2, metavar=("TARGET", "DONOR"))
    ap.add_argument("--traits", default=None, help="comma-separated trait_token filter")
    ap.add_argument("--match-panel", dest="match_panel_name", default=None)
    ap.add_argument("--match-markers", dest="match_markers", default=None)
    ap.add_argument("--trait", default=None)
    ap.add_argument("--top", type=int, default=10)
    ap.add_argument("--min-kp90", type=float, default=None)
    ap.add_argument("--max-pheno-d", type=float, default=None)
    ap.add_argument("--selfcheck", action="store_true")
    ap.add_argument("--emit-tables", dest="emit_tables", default=None,
                    metavar="DIR", help="write the two self-check tables here")
    ap.add_argument("--compact", action="store_true", help="one-line-per-case text output")
    args = ap.parse_args(argv)

    if args.selfcheck:
        return selfcheck()
    if args.emit_tables:
        return emit_tables(args.emit_tables)
    if args.merge:
        r = recommend_merge(args.merge[0], args.merge[1], traits=args.traits,
                            ph_max=args.max_pheno_d, kp_min=args.min_kp90)
        (_compact_merge if args.compact else _pp)(r)
        return 0
    if args.match_panel_name or args.match_markers:
        r = match_panel(query_panel=args.match_panel_name,
                        query_markers=args.match_markers,
                        trait=args.trait, top_k=args.top)
        (_compact_match if args.compact else _pp)(r)
        return 0
    ap.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
