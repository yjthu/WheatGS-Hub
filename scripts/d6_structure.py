# -*- coding: utf-8 -*-
"""D6 step 2: population structure and pairwise relatedness between panels.

Goal
----
The merge experiment needs an x-axis: how related are the donor and target
panels? Allele-frequency distance (Nei) answers "are these the same gene pool"
but not "will a donor line predict a target line", which is what genomic
prediction actually depends on. So we compute three separate quantities.

* Nei distance      - allele-frequency divergence (already in d6_panel_links)
* Hudson Fst        - differentiation, robust to unequal sample size
* cross-panel kinship k_cross = mean VanRaden kinship between every target line
  and every donor line, divided by sqrt(k_within_T * k_within_D) so that it is
  on a correlation-like scale (1 = as related as lines inside a panel,
  0 = no more related than random)

Plus a PCA of the pooled lines for the population-structure figure.

Coding note: panels use -1/0/1 or 0/1/2. Every dosage is shifted to 0/1/2 by
the panel minimum before any frequency or kinship is computed.

Outputs
-------
docs/d6_pop_structure_pcs.tsv   PC scores for the subsampled lines
docs/d6_pop_panel_centroids.tsv panel centroid in PC space
docs/d6_pair_relatedness.tsv    pairwise Nei / Fst / kinship / marker overlap
logs/d6_structure_summary.json
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

B = Path(__file__).resolve().parents[1]
G = B / "gsready"
DOCS = B / "docs"
LOGS = B / "logs"

PCS_N = 20
PCA_MARKERS = 10000
PCA_LINES_PER_PANEL = 300
KIN_MARKERS = 3000
SEED = 20261106


# ---------------------------------------------------------------- helpers

def panel_markers(panel):
    p = G / (panel + "_v1") / "gs_core" / "markers_gs_core.tsv"
    if not p.exists():
        return None
    return pd.read_csv(p, sep="\t", usecols=["marker"], dtype=str)["marker"].tolist()


def panel_lines(panel):
    f = G / (panel + "_v1") / "gs_core" / "train_order.txt"
    if f.exists():
        return [x.strip() for x in f.read_text().splitlines() if x.strip()]
    f = G / (panel + "_v1") / "sample_order.txt"
    return [x.strip() for x in f.read_text().splitlines() if x.strip()]


def load_dosage(panel, cols):
    """Dosage with -1 treated as MISSING, not as a coding offset.

    The survey in docs/d6_genotype_coding.tsv shows 10 panels carrying -1 and
    no other negative value: that -1 is a missing sentinel (0.5-1.9% of calls),
    not a -1/0/1 coding. Shifting by the panel minimum, as an earlier version
    did, silently converts every missing call into a reference-allele call.
    Missing values are imputed to the marker mean within the panel.
    """
    X = np.load(G / (panel + "_v1") / "gs_core" / "geno_core_int8.npy",
                mmap_mode="r")
    out = np.empty((X.shape[0], len(cols)), dtype=np.float32)
    for i, c in enumerate(cols):
        out[:, i] = X[:, c]
    neg = out < 0
    if neg.any():
        vals = np.where(neg, 0.0, out)
        cnt = (~neg).sum(axis=0)
        tot = vals.sum(axis=0)
        mu = np.divide(tot, cnt, out=np.zeros_like(tot), where=cnt > 0)
        out[neg] = np.take(mu, np.where(neg)[1])
    return out


def panels_with_core():
    out = []
    for d in sorted(G.glob("*_v1")):
        if (d / "gs_core" / "geno_core_int8.npy").exists():
            out.append(d.name[:-3])
    return out


# ---------------------------------------------------------------- PCA

def build_pca(panels, n_markers=PCA_MARKERS, per_panel=PCA_LINES_PER_PANEL):
    """Pool a marker set present in many panels, then PCA on a line subsample."""
    counts = {}
    maps = {}
    for p in panels:
        mk = panel_markers(p)
        if mk is None:
            continue
        maps[p] = {m: i for i, m in enumerate(mk)}
        for m in mk:
            counts[m] = counts.get(m, 0) + 1
    keep = [m for m, c in counts.items() if c >= 3]
    keep.sort()
    if len(keep) > n_markers:
        idx = np.linspace(0, len(keep) - 1, n_markers).astype(int)
        keep = [keep[i] for i in idx]
    print("markers in >=3 panels:", len(keep), flush=True)

    rng = np.random.RandomState(SEED)
    blocks, meta = [], []
    for p in panels:
        if p not in maps:
            continue
        cols = []
        pos = []
        for j, m in enumerate(keep):
            i = maps[p].get(m)
            if i is not None:
                cols.append(i)
                pos.append(j)
        if len(cols) < 0.3 * len(keep):
            print("  skip %s: only %d/%d markers" % (p, len(cols), len(keep)),
                  flush=True)
            continue
        lines = panel_lines(p)
        n = len(lines)
        sel = rng.choice(n, size=min(per_panel, n), replace=False)
        sel.sort()
        X = load_dosage(p, cols)
        blk = np.full((len(sel), len(keep)), np.nan, dtype=np.float32)
        blk[:, pos] = X[sel]
        blocks.append(blk)
        meta.append(pd.DataFrame(dict(panel=p, line=[lines[i] for i in sel],
                                      row_in_panel=sel)))
        print("  %-28s %4d lines x %4d markers" % (p, len(sel), len(cols)),
              flush=True)

    M = np.vstack(blocks)
    meta = pd.concat(meta, ignore_index=True)
    # impute a missing marker to the pooled mean, then standardise
    colmean = np.nanmean(M, axis=0)
    bad = ~np.isfinite(colmean)
    colmean[bad] = 0.0
    idx = np.where(np.isnan(M))
    M[idx] = np.take(colmean, idx[1])
    sd = M.std(axis=0)
    sd[sd < 1e-6] = 1.0
    M = (M - M.mean(axis=0)) / sd

    from sklearn.decomposition import PCA
    pca = PCA(n_components=PCS_N, svd_solver="randomized", random_state=SEED)
    scores = pca.fit_transform(M)
    meta_out = meta.copy()
    for k in range(PCS_N):
        meta_out["PC%d" % (k + 1)] = scores[:, k]
    meta_out["line"] = meta_out["line"].str.split(":").str[-1]
    return meta_out, pca.explained_variance_ratio_


# ---------------------------------------------------------------- relatedness

def pair_relatedness(a, b, k_markers=KIN_MARKERS):
    """Pairwise divergence plus a correlation-scale cross-panel kinship.

    Naive VanRaden with a pooled allele frequency is wrong here: two panels
    from different gene pools are each shifted away from the pooled mean in
    opposite directions, so every cross product comes out negative and
    k_cross/sqrt(k_aa k_bb) collapses to about -1 for every pair. We instead
    standardise the dosage *within each panel* (z = (x - 2f)/sqrt(2f(1-f))),
    which makes the mean cross product a correlation across markers: ~1 for
    the same line, ~0 for unrelated lines, and panel differences no longer
    leak into a systematic offset.
    """
    ma, mb = panel_markers(a), panel_markers(b)
    if ma is None or mb is None:
        return None
    sb = {m: i for i, m in enumerate(mb)}
    common = [(i, sb[m]) for i, m in enumerate(ma) if m in sb]
    if len(common) < 200:
        return None
    n_common = len(common)
    if len(common) > k_markers:
        pick = np.linspace(0, len(common) - 1, k_markers).astype(int)
        common = [common[i] for i in pick]
    ia = [c[0] for c in common]
    ib = [c[1] for c in common]
    Xa = load_dosage(a, ia)
    Xb = load_dosage(b, ib)

    fa = np.asarray(Xa.mean(axis=0), dtype=np.float64) / 2.0
    fb = np.asarray(Xb.mean(axis=0), dtype=np.float64) / 2.0

    # Hudson Fst as a ratio of sums, clipped: averaging per-marker ratios
    # explodes whenever the denominator is small and produces Fst > 1.
    num = float(np.sum((fa - fb) ** 2))
    den = float(np.sum(fa * (1 - fb) + fb * (1 - fa)))
    fst = float(min(max(num / den, 0.0), 1.0)) if den > 0 else float("nan")

    # Nei identity with two alleles per locus
    num_i = float(np.sum(fa * fb + (1 - fa) * (1 - fb)))
    d_a = float(np.sum(fa ** 2 + (1 - fa) ** 2))
    d_b = float(np.sum(fb ** 2 + (1 - fb) ** 2))
    ident = num_i / np.sqrt(d_a * d_b) if d_a > 0 and d_b > 0 else np.nan
    nei = -np.log(max(ident, 1e-9)) if ident == ident else np.nan

    # One common metric for both panels: centre and scale by the POOLED mean
    # and sd. Centring each panel on its own mean makes the mean cross product
    # identically zero (rows sum to zero), and scaling each panel by its own sd
    # lets a near-monomorphic marker in one panel explode the dot product above
    # 1. A shared metric fixes both and leaves the same-line value near 1.
    both = np.vstack([Xa, Xb])
    mu_ = both.mean(axis=0)
    sd_ = both.std(axis=0)
    keep = sd_ > 1e-6
    if int(keep.sum()) < 200:
        return None
    Z = (both[:, keep] - mu_[keep]) / sd_[keep]
    Za = Z[:Xa.shape[0]]
    Zb = Z[Xa.shape[0]:]
    p = int(keep.sum())

    # Normalise by row norms so the value is a Pearson correlation between two
    # marker profiles: bounded by 1, and ~0.9 for the same line measured on two
    # platforms. Without this the raw inner product can exceed 1 whenever a
    # line sits far from the pooled mean.
    nrm_a = np.linalg.norm(Za, axis=1) / np.sqrt(p)
    nrm_b = np.linalg.norm(Zb, axis=1) / np.sqrt(p)
    nrm_a[nrm_a < 1e-8] = 1.0
    nrm_b[nrm_b < 1e-8] = 1.0
    K_ab = (Za @ Zb.T) / p / np.outer(nrm_a, nrm_b)
    K_aa = (Za @ Za.T) / p / np.outer(nrm_a, nrm_a)
    K_bb = (Zb @ Zb.T) / p / np.outer(nrm_b, nrm_b)
    n_a, n_b = Za.shape[0], Zb.shape[0]
    # Within-panel mean kinship is exactly -1/(n-1) once the panel is centred on
    # its own frequencies (the rows sum to zero), so it cannot be used as a
    # denominator. We therefore report the mean marker-profile correlation
    # between donor and target lines directly, plus its upper tail: genomic
    # prediction gain comes from the *nearest* donor relatives, not from the
    # average one.
    w_a = float((K_aa.sum() - np.trace(K_aa)) / (n_a * (n_a - 1))) if n_a > 1 else np.nan
    w_b = float((K_bb.sum() - np.trace(K_bb)) / (n_b * (n_b - 1))) if n_b > 1 else np.nan
    flat = K_ab.reshape(-1)
    return dict(panel_a=a, panel_b=b, n_a=n_a, n_b=n_b,
                n_common_markers=n_common, n_kin_markers=p,
                nei_distance=round(float(nei), 5),
                fst=round(float(fst), 5),
                k_within_a=round(w_a, 4),
                k_within_b=round(w_b, 4),
                k_profile=round(float(flat.mean()), 4),
                k_profile_p90=round(float(np.percentile(flat, 90)), 4),
                k_profile_p99=round(float(np.percentile(flat, 99)), 4),
                k_profile_max=round(float(flat.max()), 4))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-pca", action="store_true")
    args = ap.parse_args()

    panels = panels_with_core()
    print("panels with core matrix:", len(panels), flush=True)

    if not args.skip_pca:
        pcs, evr = build_pca(panels)
        pcs.to_csv(DOCS / "d6_pop_structure_pcs.tsv", sep="\t", index=False)
        cen = (pcs.groupby("panel")
               .agg(**{"PC%d" % (k + 1): ("PC%d" % (k + 1), "mean")
                       for k in range(min(6, PCS_N))})
               .reset_index())
        cen["n_lines_sampled"] = pcs.groupby("panel").size().values
        cen.to_csv(DOCS / "d6_pop_panel_centroids.tsv", sep="\t", index=False)
        print("explained variance PC1-5:",
              np.round(evr[:5], 4).tolist(), flush=True)

    links = pd.read_csv(DOCS / "d6_panel_links.tsv", sep="\t")
    cand = links[links.n_common_markers >= 1000]
    rows = []
    for r in cand.itertuples():
        o = pair_relatedness(r.panel_a, r.panel_b)
        if o:
            rows.append(o)
            print("  %-27s %-27s nei %.4f fst %.4f kp90 %.4f kmax %.4f" %
                  (r.panel_a, r.panel_b, o["nei_distance"], o["fst"],
                   o["k_profile_p90"], o["k_profile_max"]), flush=True)
    rel = pd.DataFrame(rows)
    rel.to_csv(DOCS / "d6_pair_relatedness.tsv", sep="\t", index=False)

    obj = dict(panels=len(panels), pairs=len(rel),
               k_profile_p90_quantiles=np.round(
                   rel.k_profile_p90.quantile([0.1, 0.5, 0.9]).values, 4).tolist()
               if len(rel) else [],
               fst_quantiles=np.round(
                   rel.fst.quantile([0.1, 0.5, 0.9]).values, 4).tolist()
               if len(rel) else [],
               pairs_kp90_gt_0_5=int((rel.k_profile_p90 > 0.5).sum()) if len(rel) else 0,
               pairs_kp90_lt_0_2=int((rel.k_profile_p90 < 0.2).sum()) if len(rel) else 0)
    (LOGS / "d6_structure_summary.json").write_text(json.dumps(obj, indent=1) + "\n")
    print(json.dumps(obj, indent=1))


if __name__ == "__main__":
    main()
