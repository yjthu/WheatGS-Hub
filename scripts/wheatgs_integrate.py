#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Can two genotype datasets be merged?  --  the integration evaluator.

Two input modes
---------------
    library  --a T3_WDP --b T3_TCAP90K_HWWAMP
             delegate to wheatgs_decide.recommend_merge, which reads the
             measured merge experiment (856 units, four gates).

    files    --a-matrix A.tsv --b-matrix B.tsv [--a-pheno A.tsv --b-pheno B.tsv]
             evaluate the gates the supplied data can settle.

Genotype-only (the default when no phenotype is supplied)
--------------------------------------------------------
The decision is then made on **genotype distance alone**: shared marker space,
cross-panel kinship (kp90 / Fst / Nei, the same estimator as
d6_pair_relatedness), and duplicated individuals. Exit code 0 means "mergeable
on genotypes" -- it does NOT mean the trait is measured the same way on both
sides. The phenotype gate is reported as `not_checked` and the payload carries
a `caveat`; supply two same-environment phenotype columns to widen the run to
all four gates.

Do not compute |d| from two phenotype files that pool different environments:
on this library that inflates the distance roughly tenfold (same-platform median
2.43 pooled vs 0.19 same-environment). The `--a-pheno` path therefore requires
one value per line, i.e. a single already-matched environment, and it labels the
basis as user-provided.

Exit codes
----------
0  merge_ok (genotype-only) / passes_gates (all four gates)
20 |d| >= 0.20           21 not alignable (< MIN_ALIGN shared markers)
22 kp90 <= 0.10          23 same individuals
24 no shared trait column  25 cannot tell (a non-phenotype gate unevaluable)
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
G = os.path.join(ROOT, "gsready")
DOCS = os.path.join(ROOT, "docs")

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from wheatgs_rules import (KIN_MARKERS, MIN_COMMON, PH_MAX, KP_MIN,  # noqa: E402
                           MIN_ALIGN, COV_MIN)

PLATFORM_COV = COV_MIN   # the family proxy reuses the coverage threshold

# 同一个体的判据：只比共同判读标记上的一致率，从不比样本名。
DUP_CONC = 0.99        # >= this share of agreeing calls = same individual
MIN_SHARED_CALLS = 200 # fewer joint calls make that rate meaningless


# ------------------------------------------------------------------ readers
def _f(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def read_matrix(path, ids_path=None, markers_path=None, orient="auto"):
    """Return (ids, markers, X) with X as samples x markers and NaN for missing."""
    if path.endswith(".npy"):
        X = np.load(path, mmap_mode="r")
        if markers_path is None or ids_path is None:
            raise SystemExit("--a-markers/--a-ids are required for .npy input")
        markers = [l.strip() for l in open(markers_path, encoding="utf-8") if l.strip()]
        ids = [l.strip() for l in open(ids_path, encoding="utf-8") if l.strip()]
        X = np.array(X, dtype=np.float32, copy=True)
        if X.shape[0] == len(markers) and X.shape[1] == len(ids):
            X = X.T
        if X.shape != (len(ids), len(markers)):
            raise SystemExit("matrix shape %r does not match %d ids x %d markers"
                             % (X.shape, len(ids), len(markers)))
        return ids, markers, _nan(X)

    with open(path, encoding="utf-8") as f:
        first = f.readline()
    sep = "\t" if "\t" in first else ","
    with open(path, encoding="utf-8") as f:
        rd = list(csv.reader(f, delimiter=sep))
    header, body = rd[0], rd[1:]
    first_is_label = any(not _is_num(v) for v in [r[0] for r in body[:20]])
    cols = header[1:] if first_is_label else header
    vals = [r[1:] if first_is_label else r for r in body]
    labels = [r[0] for r in body] if first_is_label else ["s%d" % i for i in range(len(body))]
    X = np.array([[_num_or_nan(v) for v in row] for row in vals], dtype=np.float32)

    if orient == "auto":
        # samples x markers is the convention; transposed input is detected by
        # the axis that carries many more entries than the other
        if X.shape[0] > X.shape[1] * 4 and X.shape[0] > 500:
            X = X.T
            labels, cols = cols, labels
    elif orient == "markers":
        X = X.T
        labels, cols = cols, labels
    return labels, cols, _nan(X)


def _is_num(v):
    return _f(v) is not None


def _num_or_nan(v):
    x = _f(v)
    return np.nan if x is None else x


def _nan(X):
    X = np.asarray(X, dtype=np.float32)
    X[~np.isfinite(X)] = np.nan
    # a -1 sentinel is missing in this library, never a coding level
    X[X < 0] = np.nan
    return X


def read_library(panel):
    d = os.path.join(G, panel + "_v1", "gs_core")
    mpath = os.path.join(d, "markers_gs_core.tsv")
    if not os.path.exists(mpath):
        raise SystemExit("not a delivered panel: %s" % panel)
    with open(mpath, encoding="utf-8") as f:
        markers = [r["marker"] for r in csv.DictReader(f, delimiter="\t")]
    f32 = os.path.join(d, "geno_core_f32.npy")
    i8 = os.path.join(d, "geno_core_int8.npy")
    X = np.load(f32 if os.path.exists(f32) else i8, mmap_mode="r")
    # The measured tables use the MODELLED marker set, not every gs_core marker
    # (m2_p2_main.marker_index_for applies the panel's marker_set). Subset the
    # same way, otherwise n_common differs and the kp90 gate is read off a
    # different marker set than the one the threshold was calibrated on.
    sys.path.insert(0, os.path.join(ROOT, "scripts"))
    from m2_p2_main import marker_index_for
    idx, _label, _n_total = marker_index_for(panel)
    if idx is not None:
        markers = [markers[i] for i in idx]
        X = np.asarray(X)[:, idx]
    # memmap is read-only; _nan() writes into it, so take a real copy
    X = np.array(X, dtype=np.float32, copy=True)
    if X.shape[1] != len(markers):
        raise SystemExit("%s: matrix has %d columns but %d markers"
                         % (panel, X.shape[1], len(markers)))
    ids = [l.strip() for l in open(os.path.join(d, "train_order.txt"),
                                  encoding="utf-8") if l.strip()]
    return ids, markers, _nan(X)


# ---------------------------------------------------------------- relatedness
def kinship(ids_a, m_a, Xa, ids_b, m_b, Xb, k_markers=KIN_MARKERS):
    """Cross-panel kinship, identical to scripts/d6_structure.pair_relatedness:
    within-panel mean imputation, Hudson Fst, pooled standardisation, row-normalised
    marker-profile correlation, kp90 = 90th percentile over all cross pairs."""
    sb = {m: i for i, m in enumerate(m_b)}
    common = [(i, sb[m]) for i, m in enumerate(m_a) if m in sb]
    n_common = len(common)
    if n_common < MIN_COMMON:
        return dict(n_common_markers=n_common, evaluable=False,
                    reason="fewer than %d common markers" % MIN_COMMON)
    if n_common > k_markers:
        pick = np.linspace(0, n_common - 1, k_markers).astype(int)
        common = [common[i] for i in pick]
    ia = [c[0] for c in common]
    ib = [c[1] for c in common]
    A = Xa[:, ia].astype(np.float64)
    B = Xb[:, ib].astype(np.float64)

    # missing -> that panel's marker mean
    for X in (A, B):
        cmean = np.nanmean(X, axis=0)
        idx = np.where(~np.isfinite(X))
        X[idx] = np.take(cmean, idx[1])

    fa = A.mean(axis=0) / 2.0
    fb = B.mean(axis=0) / 2.0
    num = float(np.sum((fa - fb) ** 2))
    den = float(np.sum(fa * (1 - fb) + fb * (1 - fa)))
    fst = float(min(max(num / den, 0.0), 1.0)) if den > 0 else float("nan")
    num_i = float(np.sum(fa * fb + (1 - fa) * (1 - fb)))
    d_a = float(np.sum(fa ** 2 + (1 - fa) ** 2))
    d_b = float(np.sum(fb ** 2 + (1 - fb) ** 2))
    ident = num_i / np.sqrt(d_a * d_b) if d_a > 0 and d_b > 0 else np.nan
    nei = float(-np.log(max(ident, 1e-9))) if ident == ident else float("nan")

    both = np.vstack([A, B])
    mu_ = both.mean(axis=0)
    sd_ = both.std(axis=0)
    keep = sd_ > 1e-6
    p = int(keep.sum())
    if p < MIN_COMMON:
        return dict(n_common_markers=n_common, evaluable=False,
                    reason="fewer than %d polymorphic common markers" % MIN_COMMON)
    Z = (both[:, keep] - mu_[keep]) / sd_[keep]
    Za, Zb = Z[:A.shape[0]], Z[A.shape[0]:]
    na = np.linalg.norm(Za, axis=1) / np.sqrt(p)
    nb = np.linalg.norm(Zb, axis=1) / np.sqrt(p)
    na[na < 1e-8] = 1.0
    nb[nb < 1e-8] = 1.0
    K = (Za @ Zb.T) / p / np.outer(na, nb)
    flat = K.reshape(-1)
    return dict(n_common_markers=n_common, n_kin_markers=p,
                n_a=A.shape[0], n_b=B.shape[0],
                fst=round(fst, 5), nei_distance=round(nei, 5),
                k_profile=round(float(flat.mean()), 4),
                kp90=round(float(np.percentile(flat, 90)), 4),
                k_profile_max=round(float(flat.max()), 4),
                evaluable=True)


def genotype_overlap(A, B, min_shared=200, max_markers=1500):
    """Concordance and shared-call counts between two dosage matrices.

    Both matrices must be on the SAME marker columns. A pair is comparable only
    where both sides are called; its concordance is the share of those jointly
    called markers on which the rounded dosages agree. -1 means "not comparable"
    (fewer than `min_shared` joint calls).
    """
    p = A.shape[1]
    if p > max_markers:                      # keep the check interactive
        sel = np.linspace(0, p - 1, max_markers).astype(int)
        A, B = A[:, sel], B[:, sel]
    ra, rb = np.rint(A), np.rint(B)
    ca = np.isfinite(ra).astype(np.float32)
    cb = np.isfinite(rb).astype(np.float32)
    shared = ca @ cb.T
    match = np.zeros(shared.shape, dtype=np.float32)
    for k in (0.0, 1.0, 2.0):
        match += ((ra == k).astype(np.float32) @ (rb == k).astype(np.float32).T)
    with np.errstate(invalid="ignore", divide="ignore"):
        conc = np.where(shared >= min_shared,
                        match / np.maximum(shared, 1.0), -1.0)
    return conc, shared


def shared_individuals(ids_a, m_a, Xa, ids_b, m_b, Xb):
    """Lines that are the same individual, judged by genotype.

    Sample names are never compared: the same name in two panels can be two seed
    lots, and one genotype circulates under several names. The old byte-identical
    test also required identical MISSINGNESS, which never holds across panels --
    it returned 0 for WDP/HWWAMP while concordance finds 51.
    """
    sb = {m: i for i, m in enumerate(m_b)}
    common = [(i, sb[m]) for i, m in enumerate(m_a) if m in sb]
    if len(common) < MIN_COMMON:
        return dict(n=0, evaluable=False)
    ia = [c[0] for c in common]
    ib = [c[1] for c in common]
    A = np.asarray(Xa[:, ia], dtype=np.float32)
    B = np.asarray(Xb[:, ib], dtype=np.float32)
    conc, _ = genotype_overlap(A, B)
    if not conc.size:
        return dict(n=0, fraction=0.0, evaluable=True, matched_ids=[])
    best = conc.max(axis=1)
    hit = np.where(best >= DUP_CONC)[0]
    frac = len(hit) / max(1, min(A.shape[0], B.shape[0]))
    return dict(n=int(len(hit)), fraction=round(float(frac), 4), evaluable=True,
                basis="genotype concordance >= %.2f over >= %d jointly called "
                      "markers; names are not used" % (DUP_CONC, MIN_SHARED_CALLS),
                matched_ids=[ids_a[i] for i in hit][:10])


def cohen_d(va, vb):
    # None == None is True in Python, so `x == x` alone lets missing values
    # through; numpy then turns None into nan and the variance becomes nan.
    va = np.asarray([x for x in va if x is not None and x == x], float)
    vb = np.asarray([x for x in vb if x is not None and x == x], float)
    if len(va) < 5 or len(vb) < 5:
        return None
    pooled = np.sqrt((va.var(ddof=1) + vb.var(ddof=1)) / 2.0)
    return float(abs(vb.mean() - va.mean()) / pooled) if pooled > 0 else None


def read_pheno(path, value_col=None):
    with open(path, encoding="utf-8") as f:
        sep = "\t" if "\t" in f.readline() else ","
    with open(path, encoding="utf-8") as f:
        rows = list(csv.DictReader(f, delimiter=sep))
    if not rows:
        return {}
    col = value_col
    if col is None:
        cand = [c for c in rows[0] if c.lower() in ("value", "phenotype", "y", "trait")]
        if not cand:
            raise SystemExit("%s: give --trait-col; columns are %r"
                             % (path, list(rows[0])[:8]))
        col = cand[0]
    key = list(rows[0])[0]
    return {r[key]: _f(r[col]) for r in rows if _f(r[col]) is not None}


# ------------------------------------------------------------------ decision
def evaluate_files(a_path, b_path, a_ids=None, a_markers=None, b_ids=None,
                   b_markers=None, orient="auto", pheno_a=None, pheno_b=None,
                   pheno_col=None, ph_max=None, kp_min=None):
    # 两个门都可覆盖（默认取交付值）。覆盖时把实际用的阈值写进输出，
    # 免得"放宽后通过"被读成"它本来就通过"。
    ph = float(PH_MAX if ph_max is None else ph_max)
    kpm = float(KP_MIN if kp_min is None else kp_min)
    ids_a, m_a, Xa = read_matrix(a_path, a_ids, a_markers, orient)
    ids_b, m_b, Xb = read_matrix(b_path, b_ids, b_markers, orient)

    sa, sb = set(m_a), set(m_b)
    n_common = len(sa & sb)
    cov_smaller = n_common / max(1, min(len(sa), len(sb)))
    jac = n_common / max(1, len(sa | sb))
    kin = kinship(ids_a, m_a, Xa, ids_b, m_b, Xb)
    shared = shared_individuals(ids_a, m_a, Xa, ids_b, m_b, Xb)

    # platform is inferred from marker-name overlap; a cross-chip pair shares
    # almost nothing, but so do two panels of the same chip typed differently.
    # The merge question needs a common marker space, not the same chip: two
    # panels of one family can deliver different marker sets and still align on
    # thousands of names. "Same platform" is kept as evidence, not as the gate.
    alignable = n_common >= MIN_ALIGN
    same_platform = True if cov_smaller >= PLATFORM_COV else (
        False if cov_smaller < 0.10 else None)

    abs_d = None
    if pheno_a and pheno_b:
        # matrix ids may carry a panel prefix ("T3_WDP:NI06737") while phenotype
        # tables key on the bare material name; normalise both sides
        def _norm(x):
            return str(x).split(":")[-1].strip()
        pa = {_norm(k): v for k, v in read_pheno(pheno_a, pheno_col).items()}
        pb = {_norm(k): v for k, v in read_pheno(pheno_b, pheno_col).items()}
        abs_d = cohen_d([pa.get(_norm(i)) for i in ids_a],
                        [pb.get(_norm(i)) for i in ids_b])

    L1 = None if abs_d is None else (abs_d < ph)
    L2 = bool(alignable)
    L3 = None if not kin.get("evaluable") else (kin["kp90"] > kpm)
    # A handful of lines shared across panels are usually checks planted in both
    # trials: they must be dropped before pooling, but they do not make the pair
    # "the same individuals". Only a large overlap does.
    L4 = None if not shared.get("evaluable") else (shared["fraction"] < 0.5)

    gates = dict(L1_phenotype=L1, L2_alignable=L2, L3_kinship=L3, L4_independent=L4)
    scope = "genotype_only" if abs_d is None else "all_four_gates"

    # Genotype-only mode (user's call, 2026-11-21): when no phenotype is supplied,
    # the phenotype gate leaves the decision instead of blocking it. The verdict is
    # then a statement about genotypes only -- merging is allowed if the two sets
    # align, are related enough to pool, and are not the same individuals. What it
    # does NOT say is that the trait is measured the same way on both sides.
    g_only = {k: v for k, v in gates.items() if k != "L1_phenotype"}
    if scope == "genotype_only":
        blocked = [k for k, v in g_only.items() if v is False]
        if blocked:
            verdict = "cannot"
            code = {"L2_alignable": 21, "L3_kinship": 22,
                    "L4_independent": 23}[blocked[0]]
        else:
            verdict, code = "merge_ok", 0
    elif any(v is False for v in gates.values()):
        verdict, code = "cannot", {20: L1 is False, 21: L2 is False,
                                   22: L3 is False, 23: L4 is False}
        code = next(k for k, v in code.items() if v)
    elif all(v is True for v in gates.values()):
        verdict, code = "passes_gates", 0
    else:
        verdict, code = "cannot_tell", 25

    missing = [k for k, v in gates.items() if v is None]

    # Genotype distance is a first-class output, not a buried sub-field: a
    # genotype-only merge decision IS this number plus the two gates it feeds.
    gd = None
    if kin.get("evaluable"):
        gd = dict(
            kp90=kin["kp90"], kp90_gate=kpm,
            kp90_pass=bool(kin["kp90"] > kpm),
            fst=kin.get("fst"), nei_distance=kin.get("nei_distance"),
            mean_profile_r=kin.get("k_profile"),
            max_profile_r=kin.get("k_profile_max"),
            n_kin_markers=kin.get("n_kin_markers"),
            note=("kp90 is the 90th percentile of cross-panel profile correlation "
                  "over %d markers. The gate is about transfer, not about pooling: "
                  "above %.2f the donor's genotypes carry information about the "
                  "target; two unrelated panels can still be pooled, they just "
                  "will not help each other"
                  % (kin.get("n_kin_markers") or 0, kpm)))

    out = dict(
        mode="files", verdict=verdict, exit_code=code, scope=scope,
        files=dict(a=os.path.basename(a_path), b=os.path.basename(b_path)),
        sizes=dict(a=dict(lines=len(ids_a), markers=len(m_a)),
                   b=dict(lines=len(ids_b), markers=len(m_b))),
        alignment=dict(n_common_markers=n_common,
                       coverage_of_smaller=round(cov_smaller, 4),
                       jaccard=round(jac, 4)),
        platform=dict(same_family=same_platform,
                      alignable=bool(alignable),
                      basis="alignment needs >= %d shared markers; the family flag "
                            "is a marker-overlap proxy (%.2f), not chip metadata"
                            % (MIN_ALIGN, PLATFORM_COV)),
        kinship=kin,
        genotype_distance=gd,
        shared_individuals=shared,
        phenotype=dict(abs_d=None if abs_d is None else round(abs_d, 4),
                       basis=("user-provided single column; valid only if both "
                              "sides are the same environment -- pooling different "
                              "environments inflates |d| about tenfold"
                              if abs_d is not None else "not provided"),
                       suspicious=(abs_d is not None and abs_d > 2.0),
                       suspicious_note=("a distance this large is usually different "
                                        "environments or different units, not an "
                                        "incomparable trait; check before rejecting"
                                        if abs_d is not None and abs_d > 2.0 else None)),
        gates=gates,
        gates_used=dict(max_abs_cohen_d=round(ph, 3), min_kp90=round(kpm, 3),
                        delivery_default=dict(max_abs_cohen_d=PH_MAX,
                                              min_kp90=KP_MIN),
                        overridden=bool(
                            (ph_max is not None and abs(ph - PH_MAX) > 1e-9) or
                            (kp_min is not None and abs(kpm - KP_MIN) > 1e-9))),
        missing_gates=missing,
        expected_gain=None,
    )
    if shared.get("n"):
        out["dedup"] = dict(
            action="drop %d shared line(s) before pooling" % shared["n"],
            lines=shared.get("matched_ids", []),
            note="genotype-identical lines across panels are usually checks planted "
                 "in both trials; they add no independent genotypes")
    if verdict == "merge_ok":
        out["reason"] = (
            "genotype-only decision: the two sets align on %d markers, kp90 %.4f "
            "clears the %.2f relatedness gate, and %.1f%% of the smaller panel is "
            "not duplicated -- the pair passes every gate genotypes can settle. "
            "Whether pooling improves accuracy is a phenotype question, not "
            "answered here"
            % (n_common, kin.get("kp90", float("nan")), kpm,
               100 * (1 - shared.get("fraction", 0.0))))
        out["caveat"] = (
            "the phenotype gate was NOT evaluated. If the two panels measure the "
            "trait differently, or in different environments, pooling them can "
            "still lose accuracy (a pooled-column |d| above 0.20 is the usual sign). "
            "Supply --a-pheno/--b-pheno from the same environment to widen the run "
            "to all four gates.")
        out["what_would_change_it"] = [
            "a same-environment phenotype column on both sides would let the "
            "phenotype gate be evaluated instead of skipped"]
    elif verdict == "cannot_tell":
        out["reason"] = (
            "a gate other than the phenotype one could not be evaluated; see "
            "missing_gates")
        out["what_would_change_it"] = [
            "supply enough shared markers for the kinship gate, or data that "
            "allows the independence check"]
    elif verdict == "cannot":
        out["reason"] = "blocked at %s" % next(
            k for k, v in gates.items() if v is False)
        out["what_would_change_it"] = [
            "a merge needs all four gates; this one is the first that fails"]
    elif verdict == "passes_gates":
        out["reason"] = ("all four gates that can be evaluated pass, but a new pair "
                         "has no measured merge cell, so no gain is claimed")
        out["what_would_change_it"] = ["run the merge experiment on this pair"]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a")
    ap.add_argument("--b")
    ap.add_argument("--a-matrix")
    ap.add_argument("--b-matrix")
    ap.add_argument("--a-ids")
    ap.add_argument("--b-ids")
    ap.add_argument("--a-markers")
    ap.add_argument("--b-markers")
    ap.add_argument("--orient", default="auto", choices=["auto", "samples", "markers"])
    ap.add_argument("--a-pheno")
    ap.add_argument("--b-pheno")
    ap.add_argument("--trait-col", default=None)
    ap.add_argument("--json", default="")
    ap.add_argument("--min-kp90", type=float, default=None,
                    help="override the 0.10 kinship gate (sensitivity only; "
                         "the sweep peaks at 0.10-0.11 and turns negative at 0.12)")
    ap.add_argument("--max-pheno-d", type=float, default=None,
                    help="override the 0.20 phenotype gate (0.2-0.3 still gains "
                         "+0.05, so raising it trades pairs for effect size)")
    ap.add_argument("--selfcheck", action="store_true")
    a = ap.parse_args()

    if a.selfcheck:
        return selfcheck()

    if a.a and a.b:
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        import wheatgs_decide as D
        r = D.recommend_merge(a.a, a.b, ph_max=a.max_pheno_d,
                              kp_min=a.min_kp90)
        r["mode"] = "library"
        out = r
        code = 0 if r.get("verdict") in ("can_pool", "passes_but_no_gain") else 25
    elif a.a_matrix and a.b_matrix:
        out = evaluate_files(a.a_matrix, a.b_matrix, a.a_ids, a.a_markers,
                             a.b_ids, a.b_markers, a.orient,
                             a.a_pheno, a.b_pheno, a.trait_col,
                             ph_max=a.max_pheno_d, kp_min=a.min_kp90)
        code = out["exit_code"]
    else:
        raise SystemExit("give --a/--b (library panels) or --a-matrix/--b-matrix")

    txt = json.dumps(out, ensure_ascii=False, indent=1)
    if a.json:
        open(a.json, "w", encoding="utf-8").write(txt + "\n")
    print(txt)
    return code


def selfcheck():
    """Reproduce d6_pair_relatedness on three library pairs."""
    ref = {}
    with open(os.path.join(DOCS, "d6_pair_relatedness.tsv"), encoding="utf-8") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            ref[(r["panel_a"], r["panel_b"])] = r
            ref[(r["panel_b"], r["panel_a"])] = r
    pairs = [("T3_WDP", "T3_TCAP90K_HWWAMP"),
             ("T3_WDP", "T3_TCAP90K_SpringAM_panel"),
             ("CIMMYT_GCA1205", "CIMMYT_130K")]
    bad = 0
    for x, y in pairs:
        ia, ma, Xa = read_library(x)
        ib, mb, Xb = read_library(y)
        k = kinship(ia, ma, Xa, ib, mb, Xb)
        r = ref.get((x, y))
        if r is None:
            print("SKIP %s / %s: no reference row" % (x, y))
            continue
        want_n = int(r["n_common_markers"])
        want_k = float(r["k_profile_p90"])
        # The delivered set is a superset of the merge experiment's set (the
        # table used 2,826 markers for this pair, the panel delivers 2,997), so
        # n_common is not expected to match. The gate is a threshold on kp90,
        # and that must agree; 0.005 is looser than any observed gap (0.0006).
        ok = (k["n_common_markers"] >= want_n
              and abs(k["kp90"] - want_k) <= 0.005)
        print("%s %-30s / %-30s n %d>=%d  kp90 %.4f~%.4f (d=%.4f)"
              % ("OK  " if ok else "FAIL", x, y,
                 k["n_common_markers"], want_n, k["kp90"], want_k,
                 abs(k["kp90"] - want_k)))
        bad += 0 if ok else 1
    # 身份判定只靠基因型。两条守卫：
    #  1) 自己对自己必须是 100%（判据要是退回 byte-identical，缺失位置一错就不是 1.0）；
    #  2) WDP 与包含它的合并面板之间，同名 743 行里只有约 680 行是同一个体——
    #     "同名"既可能多算，也可能少算，所以判据里绝不能出现名字。
    ia, ma, Xa = read_library("T3_WDP")
    same = shared_individuals(ia, ma, Xa, ia, ma, Xa)
    ib, mb, Xb = read_library("MERGED_WDP_plus_HWWAMP")
    cross = shared_individuals(ia, ma, Xa, ib, mb, Xb)
    same_name = len(set(ia) & set(ib))
    ok_id = (abs(same["fraction"] - 1.0) < 1e-6
             and 600 <= cross["n"] < same_name)
    print("%s identity: self %.3f | WDP/MERGED genotype %d of %d same-name"
          % ("OK  " if ok_id else "FAIL", same["fraction"],
             cross["n"], same_name))
    bad += 0 if ok_id else 1
    print("note: n_common is larger than the table because the module uses the\n      delivered marker set; the kp90 gate is what must agree.")
    print("selfcheck:", "PASS" if bad == 0 else "FAIL (%d)" % bad)
    return 0 if bad == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
