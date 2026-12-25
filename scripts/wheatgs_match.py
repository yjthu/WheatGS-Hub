#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Which library models can predict which traits on MY genotype file?

This is a recommendation engine, not a predictor. It answers:

    for each delivered panel your markers cover,
    for each trait that panel has a model for,
    which six methods exist, how each scored, and what a borrowed model is
    expected to retain on data like yours.

Then the user picks one row, and the `ticket` it carries is what
`predict_with_library` consumes -- the front end never assembles panel/trait/
model itself.

D4 (what a borrowed model is expected to retain) is only printed for T1 and T2:
those are the only relationship tiers with a measured band. T3 is the default
assumption when nothing is declared, and it now reports no band rather than a
number the current experiment cannot reproduce; the ranking then falls back to
the panel's own r, which is the same order because retention is constant inside
a tier.

Ranking is LEXICOGRAPHIC, not a weighted sum:
    relationship tier -> expected r -> stability -> cost
A weighted score would let a high-accuracy panel with 61% coverage outrank a
97%-coverage panel, and coverage is a precondition, not a compensable defect.

`--trait` is optional. Without it every trait of every covered panel is listed;
with it, matching rows are kept and near-misses are suggested (exit 6 if none).

Every covered panel also gets a genotype identity check: how many of the user's
lines are already panel lines (concordance >= 0.99 over >= 200 jointly called
markers). Sample names are deliberately NOT used -- the same name in two panels
can be two seed lots. Duplicates are not refused; the advice is to use the
measured phenotype for those lines instead of a prediction.

Exit codes: 0 ok | 2 nothing covered | 4 encoding ambiguous | 6 trait not found
"""
from __future__ import annotations

import argparse
import csv
import difflib
import hashlib
import json
import os
import sys
from collections import defaultdict

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DOCS = os.path.join(ROOT, "docs")
MODELS = os.path.join(ROOT, "models")
G = os.path.join(ROOT, "gsready")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import wheatgs_integrate as I                      # noqa: E402
import wheatgs_rules as R                          # noqa: E402

TIER_ORDER = {"T1": 0, "T2": 1, "T3": 2, "T4": 3, "T?": 3}

# 身份判定只比基因型，绝不用样本名：同名品系在另一个面板里可能是另一批种子，
# 甚至同名异种；反过来同一份材料换个编号就查不到了。两行只有在**共同判读的
# 标记**上一致率足够高，才算同一个体。
OVERLAP_MAX_MARKERS = 1500   # 超过就等间距抽，保持交互速度
OVERLAP_MIN_SHARED = 200     # 共同判读少于这个数，一致率不可信
OVERLAP_DUP = 0.99           # 一致率 >= 0.99 视为同一个体
OVERLAP_NEAR = 0.95          # 0.95-0.99 只提示"高度相似"
assert OVERLAP_DUP == I.DUP_CONC, \
    "duplicate threshold drifted from wheatgs_integrate.DUP_CONC"
GRADE_R = [(0.50, "A"), (0.30, "B"), (-9, "C")]
GRADE_GAP = [(0.09, "A"), (0.18, "B"), (999, "C")]


def grade(v, table):
    for cut, g in table:
        if v is not None and v >= cut:
            return g
    return "C"


def rank_r(score):
    """The value the ranking sorts on: D4 when a retention band exists, else D1.

    D4 = D1 x retention(tier) and retention is a constant inside a tier, so the
    fallback leaves the order untouched. Without it a missing band (T3 has none
    under the current comparability rule) would send every candidate to -9 and
    the ranking would collapse to coverage.
    """
    m = score["D4"]["median"]
    if m is not None:
        return m
    v = score["D1"]["r_value"]
    return -9.0 if v is None else v


def trait_scope(name):
    """Where a trait name sits in the pooled / environment hierarchy.

    Most artifacts are trained on one `trait|stat|environment` column; only the
    merged panels use a pooled trait. Scoring a pooled prediction against a
    single environment (or the reverse) measures the definition gap, not the
    transfer: on the outside panel that gap alone moved the correlation from
    +0.11 to -0.02. The matcher therefore reports both scopes instead of
    silently comparing them.
    """
    parts = [p.strip() for p in str(name or "").split("|") if p.strip()]
    if len(parts) >= 3:
        return dict(scope="environment", stat=parts[-2], environment=parts[-1])
    if len(parts) == 2:
        return dict(scope="stat", stat=parts[-1], environment=None)
    return dict(scope="pooled", stat=None, environment=None)


def scopes_aligned(a, b):
    """True only when two trait scopes describe the same quantity."""
    if a is None or b is None:
        return None
    if a["scope"] != b["scope"]:
        return False
    if a["scope"] == "environment":
        return a["environment"] == b["environment"]
    return True


def read_index():
    with open(os.path.join(MODELS, "index.tsv"), encoding="utf-8") as f:
        return list(csv.DictReader(f, delimiter="\t"))


_ARTIFACT_STATE = {}


def artifact_integrity(panel, index_rows=None):
    """Does models/<panel>/markers.txt still match the shipped artifacts?

    Every artifact records the marker hash it was trained on. Six panels carry a
    markers.txt that no longer matches (22,322 lines against the 22,607 the
    weights expect), and `predict_with_library` refuses to load them. A matcher
    that ranks such a panel first is recommending a model that cannot run, so
    they are dropped from the candidate list and reported separately instead.
    """
    if panel in _ARTIFACT_STATE:
        return _ARTIFACT_STATE[panel]
    p = os.path.join(MODELS, panel, "markers.txt")
    if not os.path.exists(p):
        out = dict(usable=None, basis="no markers.txt shipped for this panel")
        _ARTIFACT_STATE[panel] = out
        return out
    h = hashlib.sha256()
    n = 0
    with open(p, encoding="utf-8") as f:
        for line in f:
            m = line.rstrip("\n")
            if not m:
                continue
            h.update(m.encode())
            h.update(b"\n")
            n += 1
    rows = index_rows if index_rows is not None else read_index()
    want = {(r.get("marker_sha256") or "").strip()
            for r in rows if r["panel"] == panel}
    want.discard("")
    ok = h.hexdigest() in want
    out = dict(usable=ok, n_markers=n, marker_sha256=h.hexdigest()[:16],
               basis=("markers.txt matches the artifact hash" if ok else
                      "markers.txt does not match the artifacts' marker hash; "
                      "predict_with_library refuses to load these models"))
    _ARTIFACT_STATE[panel] = out
    return out


def panel_markers(panel):
    """The MODELLED marker set, i.e. what the shipped model actually expects.

    Coverage against the full gs_core list would score a perfect user file at
    63% for a panel whose model was trained on a 3,719-marker subset.
    """
    p = os.path.join(G, panel + "_v1", "gs_core", "markers_gs_core.tsv")
    if not os.path.exists(p):
        return None
    with open(p, encoding="utf-8") as f:
        markers = [r["marker"] for r in csv.DictReader(f, delimiter="\t")]
    try:
        from m2_p2_main import marker_index_for
        idx, _label, _n = marker_index_for(panel)
        if idx is not None:
            markers = [markers[i] for i in idx]
    except Exception:                                     # pragma: no cover
        pass
    return markers


def trait_class(name):
    n = (name or "").lower()
    if any(k in n for k in ("score", "rating", "grade", "class", "scale")):
        return "ordinal"
    return "continuous"


def encoding_of(X):
    v = X[np.isfinite(X)]
    if v.size == 0:
        return "unknown", False
    u = set(np.unique(np.round(v, 6)).tolist())
    if u <= {0.0, 1.0}:
        return "0/1", True
    if u <= {0.0, 1.0, 2.0}:
        return "0/1/2", True
    if u <= {-1.0, 0.0, 1.0}:
        # could be a shifted 0/1/2 with a missing sentinel: refused by the
        # delivery contract because the offset changes every genotype
        return "{-1,0,1} ambiguous", False
    return "fractional dosage", True


def self_train_advice(n_lines, n_markers, cls):
    try:
        import wheatgs_route as RT
        r = RT.route(n_lines, n_markers, cls)
        return dict(model=r.get("model", "rrblup"), source="m2_regime_grid",
                    gap=r.get("gap"), tie_share=r.get("tie"),
                    note=r.get("note", ""))
    except Exception as e:                                # pragma: no cover
        return dict(model="rrblup", source="fallback",
                    note="router unavailable (%s); RR-BLUP is the reference" % e)


def panel_core(panel, pm):
    """Panel genotypes on the modelled marker list, NaN where it has no marker."""
    base = os.path.join(G, panel + "_v1", "gs_core")
    f32 = os.path.join(base, "geno_core_f32.npy")
    if not os.path.exists(f32):
        return None
    X = np.load(f32, mmap_mode="r")
    with open(os.path.join(base, "markers_gs_core.tsv"), encoding="utf-8") as f:
        mids = [r["marker"] for r in csv.DictReader(f, delimiter="\t")]
    pos = {m: i for i, m in enumerate(mids)}
    cols = np.array([pos.get(m, -1) for m in pm], dtype=int)
    out = np.full((X.shape[0], len(pm)), np.nan, dtype=np.float32)
    ok = cols >= 0
    if ok.any():
        out[:, ok] = np.asarray(X[:, cols[ok]], dtype=np.float32)
    return out


def user_on_markers(X, umarkers, pm):
    pos = {m: i for i, m in enumerate(umarkers)}
    cols = np.array([pos.get(m, -1) for m in pm], dtype=int)
    A = np.full((X.shape[0], len(pm)), np.nan, dtype=np.float32)
    ok = cols >= 0
    if ok.any():
        A[:, ok] = np.asarray(X[:, cols[ok]], dtype=np.float32)
    return A


def overlap_stats(A, B):
    """Genotype concordance between the user's lines and a panel's lines.

    A line counts as a duplicate when its called dosages agree with a panel line
    at >= 99% over at least 200 jointly called markers. Sample names are never
    read: identical names across panels are not identical seed.
    """
    if A is None or B is None or A.size == 0 or B.size == 0:
        return dict(evaluable=False, basis="no genotype available")
    # 一致率的实现只在 integrate 里有一份，避免两个模块各写一套、各自漂移
    conc, _ = I.genotype_overlap(A, B, min_shared=OVERLAP_MIN_SHARED,
                                 max_markers=OVERLAP_MAX_MARKERS)
    best = conc.max(axis=1) if conc.size else np.zeros(0, dtype=np.float32)
    n = int(A.shape[0])
    dup = int((best >= OVERLAP_DUP).sum())
    near = int(((best >= OVERLAP_NEAR) & (best < OVERLAP_DUP)).sum())
    return dict(evaluable=True, n_lines=n, n_duplicate=dup,
                n_near_duplicate=near, n_new=n - dup - near,
                share_duplicate=round(dup / max(n, 1), 4),
                markers_used=int(min(A.shape[1], OVERLAP_MAX_MARKERS)),
                min_shared_markers=OVERLAP_MIN_SHARED,
                basis="genotype concordance on jointly called markers; "
                      "sample names are never compared")


def build(genotype, ids_path, markers_path, trait, top, relationship,
          orient, max_panels, a_top_traits=5, min_cov=None):
    # 覆盖率门默认取交付值（0.90），但允许调用方下调——下调时必须把代价写在输出里，
    # 否则"能出结果"会被误读成"结果可信"。曲线来自 1,676 组对照（见 COV_MIN 证据）。
    gate = float(R.COV_MIN if min_cov is None else min_cov)
    ids, umarkers, X = I.read_matrix(genotype, ids_path, markers_path, orient)
    enc, enc_ok = encoding_of(X)
    n_lines, n_markers = X.shape
    if not enc_ok:
        return (dict(mode="match", verdict="refused", exit_code=4,
                     encoding=enc,
                     reason="the encoding cannot be told apart from a shifted "
                            "0/1/2 domain; the delivery contract refuses it"), 4)

    idx = read_index()
    by_panel = defaultdict(list)
    for r in idx:
        by_panel[r["panel"]].append(r)

    uset = set(umarkers)
    covered = []
    for panel in sorted(by_panel):
        pm = panel_markers(panel)
        if not pm:
            continue
        cov = len(uset & set(pm)) / len(pm)
        if cov >= gate:
            covered.append((panel, cov, pm))
    covered.sort(key=lambda t: -t[1])
    # 覆盖率只说明"标记够不够"，不说明"模型能不能加载"。两者分开：
    # 工件不可用的面板从候选里剔除，但在 excluded 里点名，否则读者会以为
    # 它没被推荐是因为覆盖率不够。
    intact, broken = [], []
    for t in covered:
        st = artifact_integrity(t[0], idx)
        if st.get("usable") is False:
            broken.append(dict(panel=t[0], coverage=round(t[1], 4),
                               n_markers=st.get("n_markers"),
                               basis=st.get("basis")))
        else:
            intact.append(t)
    covered = intact[:max_panels]

    # 逐个候选面板做一次**基因型**身份核对。它不是门：查到"你的文件里有库内个体"
    # 时，正确应答是"这些行用实测值，不要预测"，而不是拒单。
    ov = {}
    for _p, _c, _pm in covered:
        try:
            ov[_p] = overlap_stats(user_on_markers(X, umarkers, _pm),
                                   panel_core(_p, _pm))
        except Exception as e:                       # 不许因为核对失败而断掉匹配
            ov[_p] = dict(evaluable=False, error=str(e))

    if not covered:
        return (dict(mode="match", verdict="no_candidate", exit_code=2,
                     encoding=enc,
                     input=dict(lines=n_lines, markers=n_markers),
                     gate=dict(coverage_min=round(gate, 3)),
                     excluded=broken,
                     reason=("no delivered panel reaches %.1f%% marker coverage"
                             % (100 * gate)) if not broken else
                            ("%d panel(s) reach %.1f%% coverage but their "
                             "artifacts cannot load (%s); nothing usable is left"
                             % (len(broken), 100 * gate,
                                ", ".join(b["panel"] for b in broken[:3]))),
                     next=dict(action="self_train",
                               advice=self_train_advice(n_lines, n_markers,
                                                        trait_class(trait)))), 2)

    cands = []
    # 请求的口径只解析一次：它决定每个候选是"同口径可比"还是"只是名字像"。
    quest_scope = trait_scope(trait) if trait else None
    for panel, cov, pm in covered:
        rows = by_panel[panel]
        if trait:
            t = trait.lower().strip()
            hit = [r for r in rows
                   if t in (r["trait"] or "").lower()
                   or t == (r["column"] or "").lower()]
        else:
            hit = rows
        by_trait = defaultdict(list)
        for r in hit:
            by_trait[(r["trait"], r["column"])].append(r)
        for (tr, col), rs in by_trait.items():
            rs = [r for r in rs if r.get("level") in ("recommended", "usable")]
            if not rs:
                continue
            rs.sort(key=lambda r: -(float(r["r_value"]) if r["r_value"] else -9))
            best = rs[0]
            rv = float(best["r_value"]) if best["r_value"] else None
            rsv = float(best["r_screen"]) if best["r_screen"] else None
            gap = abs(rsv - rv) if (rv is not None and rsv is not None) else None
            tier = relationship or "T3"
            band = R.retention_band(tier)
            # a band of zero is not the same as no band: T4 refuses, T3 is
            # unmeasured. Only the first two may be multiplied by r_value.
            has_band = bool(band["measured"] or band["refused"])
            exp_med = rv * band["median"] if (rv is not None and has_band) else None
            exp_lo = rv * band["q25"] if (rv is not None and has_band) else None
            exp_hi = rv * band["q75"] if (rv is not None and has_band) else None
            models = {}
            for r in rs:
                models[r["model"]] = dict(
                    r_value=float(r["r_value"]) if r["r_value"] else None,
                    level=r.get("level"))
            model_scope = trait_scope(col or tr)
            aligned = scopes_aligned(quest_scope, model_scope)
            cands.append(dict(
                panel=panel, trait=tr, column=col, coverage=round(cov, 4),
                alignment=dict(requested=quest_scope, model=model_scope,
                               aligned=aligned,
                               note=None if aligned is not False else
                               "the request and the model are not on the same "
                               "trait scale (pooled vs single environment); the "
                               "prediction would be scored against a different "
                               "quantity, so treat any agreement as unmeasured"),
                tier_panel=None, level=best.get("level"),
                score=dict(
                    D1=dict(r_value=None if rv is None else round(rv, 3),
                            band=None if rv is None else [round(rv - 0.09, 3),
                                                          round(rv + 0.09, 3)],
                            grade=grade(rv, GRADE_R)),
                    D2=dict(half_gap=None if gap is None else round(gap, 3),
                            grade=grade(-(gap or 999), [(-0.09, "A"), (-0.18, "B"),
                                                        (-999, "C")])),
                    D3=dict(tier=tier,
                            basis=("declared" if relationship else
                                   "assumed; pass --relationship if known"),
                            grade="A" if tier == "T1" else
                                  "B" if tier == "T2" else "C"),
                    D4=dict(median=None if exp_med is None else round(exp_med, 3),
                            q25=None if exp_lo is None else round(exp_lo, 3),
                            q75=None if exp_hi is None else round(exp_hi, 3),
                            measured=bool(band["measured"]),
                            basis=("retention n=%d" % band["n_units"]
                                   if band["measured"] else
                                   ("T4 is cross-chip: borrow nothing"
                                    if band["refused"] else
                                    "%s has no measured retention under the v2 "
                                    "comparability rule; the rank falls back to "
                                    "the panel's own r" % tier))),
                    D5=dict(**{"class": "prebuilt", "cost": "instant"},
                            grade="A"),
                    D6=dict(match="exact" if trait else "not asked",
                            grade="A" if trait else None)),
                models=models,
                overlap=ov.get(panel),
                ticket=dict(panel=panel, trait=tr, column=col,
                            model=best["model"],
                            marker_sha256=best.get("marker_sha256"),
                            sample_sha256=best.get("sample_sha256"),
                            encoding=enc,
                            fill_policy="panel_mean",
                            coverage=round(cov, 4)),
            ))

    if trait and not cands:
        pool = sorted({r["trait"] for p, _, _ in covered for r in by_panel[p]
                       if r.get("trait")})
        sugg = difflib.get_close_matches(trait, pool, n=3, cutoff=0.4)
        return (dict(mode="match", verdict="trait_not_found", exit_code=6,
                     trait=trait, suggestions=sugg,
                     covered_panels=[p for p, _, _ in covered],
                     reason="no covered panel has a model for that trait"), 6)

    # Rank PANELS first, then traits inside a panel. A flat (panel, trait) list
    # is dominated by whichever panel carries the most traits -- the merged
    # packages alone would fill the first page. Bucketing expected r at 0.05
    # keeps a 0.008 r difference from outranking a 100% vs 99% coverage gap.
    by_panel = defaultdict(list)
    for c in cands:
        by_panel[c["panel"]].append(c)

    def _panel_key(item):
        panel, rows = item
        best = max(rank_r(r["score"]) for r in rows)
        # 口径先于其他维度：一个不同尺度的模型即使覆盖率更高、承诺 r 更大，
        # 也不能与用户的目标表型同尺度比较，排在后面才不会被当成首选。
        n_ok = sum(1 for r in rows if r["alignment"]["aligned"] is True)
        return (0 if n_ok else 1,
                TIER_ORDER.get(rows[0]["score"]["D3"]["tier"], 3),
                -round(best / 0.05) * 0.05,
                -max(r["coverage"] for r in rows))

    panels_out = []
    for panel, rows in sorted(by_panel.items(), key=_panel_key):
        rows.sort(key=lambda c: (-rank_r(c["score"]),
                                 c["score"]["D2"]["half_gap"] or 9))
        best = rows[0]
        panels_out.append(dict(
            panel=panel,
            coverage=round(max(r["coverage"] for r in rows), 4),
            n_traits=len(rows),
            best_trait=best["trait"],
            best_expected=best["score"]["D4"]["median"],
            score=best["score"],
            overlap=best.get("overlap"),
            traits=[dict(trait=r["trait"], column=r["column"],
                         level=r["level"], score=r["score"],
                         alignment=r["alignment"],
                         models=r["models"], ticket=r["ticket"])
                    for r in rows[:a_top_traits]],
        ))

    out = dict(mode="match", verdict="ok", exit_code=0,
               input=dict(lines=n_lines, markers=n_markers, encoding=enc,
                          trait_filter=trait),
               relationship=dict(tier=relationship or "T3",
                                 basis=("declared" if relationship else
                                        "assumed; only T1 and T2 carry a measured "
                                        "retention band, so pass --relationship "
                                        "to get an expected r"),
                                 retention=R.retention_band(relationship or "T3")),
               covered=len(covered),
               trait_alignment=dict(
                   requested=quest_scope,
                   basis="an artifact is trained on one column; a pooled trait "
                         "and a single environment are different quantities",
                   # 没传 trait 就没有"请求口径"，此时两项都是 None；
                   # 记成 0 会被读成"全都对不上"，那是另一回事。
                   n_aligned=(None if quest_scope is None else
                              sum(1 for c in cands
                                  if c["alignment"]["aligned"] is True)),
                   n_mismatched=(None if quest_scope is None else
                                 sum(1 for c in cands
                                     if c["alignment"]["aligned"] is False)),
                   advice="pass the full trait|stat|environment name to match a "
                          "single-environment model, or leave the trait bare when "
                          "you mean the pooled trait"),
               excluded=broken,
               gate=dict(
                   coverage_min=round(gate, 3),
                   delivery_default=round(R.COV_MIN, 3),
                   overridden=bool(min_cov is not None
                                   and abs(gate - R.COV_MIN) > 1e-9),
                   note=(None if min_cov is None or
                         abs(gate - R.COV_MIN) <= 1e-9 else
                         "below the delivery default: the measured cost is "
                         "mean dr -0.016 at 0.85, -0.023 at 0.80 and -0.040 at "
                         "0.70 (1,676 comparisons per level); treat these rows "
                         "as exploratory, not as a service promise")),
               overlap=dict(
                   basis="genotype concordance; sample names are never compared",
                   duplicate_threshold=OVERLAP_DUP,
                   near_threshold=OVERLAP_NEAR,
                   best=ov[[p for p, _, _ in covered][0]] if covered else None,
                   per_panel={p: ov[p].get("n_duplicate") for p in ov},
                   advice=("lines that match a panel line at >= %.2f are already "
                           "measured there; use the measured phenotype for them "
                           "instead of a prediction" % OVERLAP_DUP)),
               panels=panels_out[:top],
               n_panels=len(panels_out),
               n_trait_rows=len(cands),
               next=dict(action="predict",
                         note="each trait carries the ticket predict_with_library "
                              "consumes; do not rebuild panel/trait/model"),
               caveat="r_value is the panel's own cross-validation; the "
                      "expected band multiplies it by the relationship "
                      "retention, it is not a promise. T3 has no measured "
                      "retention under the v2 comparability rule (its pairs "
                      "share no comparable trait column), so T3 prints no band.")
    return out, 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--genotype", default=None)
    ap.add_argument("--ids", default=None)
    ap.add_argument("--markers", default=None)
    ap.add_argument("--orient", default="auto", choices=["auto", "samples", "markers"])
    ap.add_argument("--trait", default=None)
    ap.add_argument("--relationship", default=None, choices=["T1", "T2", "T3", "T4"])
    ap.add_argument("--top", type=int, default=5)
    ap.add_argument("--top-traits", type=int, default=5)
    ap.add_argument("--max-panels", type=int, default=6)
    ap.add_argument("--json", default="")
    ap.add_argument("--min-coverage", type=float, default=None,
                    help="override the 0.90 delivery gate (exploratory; the "
                         "measured cost is reported in the output)")
    ap.add_argument("--selfcheck", action="store_true")
    a = ap.parse_args()

    if a.selfcheck:
        return selfcheck()
    if not a.genotype:
        ap.error("--genotype is required unless --selfcheck is used")

    out, code = build(a.genotype, a.ids, a.markers, a.trait, a.top,
                      a.relationship, a.orient, a.max_panels, a.top_traits,
                      min_cov=a.min_coverage)
    txt = json.dumps(out, ensure_ascii=False, indent=1)
    if a.json:
        open(a.json, "w", encoding="utf-8").write(txt + "\n")
    print(txt)
    return code


def selfcheck():
    """A panel exported as a user file must match itself at 100% coverage."""
    import tempfile
    # SpringAM is the panel whose markers.txt had been truncated; it is used here
    # so the self-check exercises a restored panel end to end.
    panel = "T3_TCAP90K_SpringAM_panel"
    ids, markers, X = I.read_library(panel)
    # coverage is measured against the panel's marker set, so the self-test has
    # to export all of them -- a subset would look like a 13% user file
    keep = np.arange(X.shape[1])
    tmp = tempfile.mktemp(suffix=".tsv")
    with open(tmp, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow(["line"] + [markers[i] for i in keep])
        for i, ln in enumerate(ids):
            w.writerow([ln] + ["" if not np.isfinite(v) else "%g" % v
                               for v in X[i, keep]])
    out, code = build(tmp, None, None, None, 4, None, "auto", 4, 3)
    panels = out.get("panels") or []
    names = [p["panel"] for p in panels]
    rank = names.index(panel) + 1 if panel in names else None
    cov = panels[names.index(panel)]["coverage"] if panel in names else None
    ovl = (panels[names.index(panel)].get("overlap") or {}) if panel in names else {}
    dup = ovl.get("share_duplicate")
    # 库完整性守卫：任何面板的 markers.txt 都必须与工件哈希一致。
    # 这条不是"现在是对的"，而是"以后谁再把 markers.txt 写短，自检立刻失败"——
    # 2026-11-21 就是靠它发现 6 个面板 681 个工件加载不了。
    broken = [p for p in sorted({r["panel"] for r in read_index()})
              if artifact_integrity(p).get("usable") is False]
    ok = (code == 0 and rank is not None and rank <= 3 and cov == 1.0
          and dup == 1.0 and not broken)
    print("selfcheck: order=%s | self-hit rank=%s coverage=%s duplicate=%s | "
          "broken panels=%s | exit=%s -> %s"
          % (names, rank, cov, dup, broken or "none", code,
             "PASS" if ok else "FAIL"))
    os.unlink(tmp)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
