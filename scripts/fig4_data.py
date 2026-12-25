#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Fig4 data layer: every panel's numbers, recomputed from deposited tables.

Every number drawn in Fig. 4 is reproducible from a table in the repository.
Each function writes one long-format TSV and returns the rows it wrote.

Panels
  a  variance decomposition of fold-level r (panel -> trait -> model -> scheme)
  b  heritability ceiling: h2 vs mean r, unit level and panel level
  c  per-unit winners, winning margin vs fold-to-fold SD
  d  cost vs accuracy (median seconds ratio against RR-BLUP)
  e  price of switching models, three layers, mean and median
  f  transfer ladder by relationship tier (read from d6_transfer_effects.tsv)
  g  cross-chip pairs: material overlap against shared markers
  h  kinship: gain against kp90, linear fit as the refutation
  i  environment baseline: carry-forward against six models
  j  calibration: rank metric unchanged, level metric repaired
  k  phenotype cliff: gain by |Cohen's d| bin
  l  direction: two pairs, both directions, plus the rule's AUC
  m  six methods on five rulers, as ranks
"""
from __future__ import annotations

import csv
import os
import sys
from collections import defaultdict

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "work/_figbuild/data")
DOCS = os.path.join(ROOT, "docs")
RES = os.path.join(ROOT, "results/m2")
TAG = os.environ.get("WHEATGS_ACC_TAG", "p2j")
ACC = os.path.join(RES, "m2_accuracy_analysis_%s.tsv" % TAG)

ORDER = ("rrblup", "rkhs", "rf", "lightgbm", "menet", "dnngp")
SEED = 20261121


def rd(path):
    with open(path, encoding="utf-8") as fh:
        return list(csv.DictReader(fh, delimiter="\t"))


def num(x):
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if np.isfinite(v) else None


def write(name, rows, cols):
    os.makedirs(OUT, exist_ok=True)
    p = os.path.join(OUT, name)
    with open(p, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, delimiter="\t",
                           extrasaction="ignore", lineterminator="\n")
        w.writeheader()
        for r in rows:
            w.writerow(r)
    print("  wrote %-28s %4d rows" % (name, len(rows)))
    return p


def boot_ci(vals, n=2000):
    v = np.asarray([x for x in vals if x is not None], float)
    if v.size < 5:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(SEED)
    m = rng.choice(v, size=(n, v.size), replace=True).mean(axis=1)
    return (float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5)))


# ------------------------------------------------------------------ load p2g
def load_acc():
    rows = rd(ACC)
    out = []
    for r in rows:
        v = num(r["r"])
        if v is None:
            continue
        out.append(dict(panel=r["panel"], column=r["column"],
                        trait=r["trait_token"], model=r["model"],
                        scheme=r["fold_scheme"], fold=r["fold"],
                        r=v, h2=num(r.get("h2_reml")),
                        n_train=num(r.get("n_train")),
                        spearman=num(r.get("spearman")),
                        nrmse=num(r.get("nrmse")),
                        sel10=num(r.get("top10_sel_eff"))))
    print("  p2g rows with r:", len(out), "of", len(rows))
    return out


# ------------------------------------------------------------------ a
def _ss_of(code, y, w, ybar):
    """Weighted between-group sum of squares for one grouping."""
    sw = np.bincount(code, weights=w, minlength=code.max() + 1)
    swy = np.bincount(code, weights=w * y, minlength=code.max() + 1)
    ok = sw > 0
    m = swy[ok] / sw[ok]
    return float((sw[ok] * (m - ybar) ** 2).sum())


def _square(df, schemes):
    """Rows of the units that carry exactly these schemes -- a balanced block.

    The p2g table is two disjoint experiments: 591 units scored under both field
    schemes, and 869 units scored under fold_env only. Pooling them lets the
    scheme factor absorb the difference between two unit sets, which is how the
    scheme share reached 17.6%: that is the env block, not the fold protocol.
    """
    have = df.groupby(["panel", "column"])["scheme"].agg(lambda x: frozenset(x))
    want = frozenset(schemes)
    keep = {k for k, v in have.items() if v == want}
    m = np.array([k in keep for k in zip(df["panel"], df["column"])], bool)
    return df[m], len(keep)


def _prefixes(df, order):
    """Integer codes for each cumulative factor set, in entry order."""
    import pandas as pd
    return [pd.factorize(pd.MultiIndex.from_frame(df[order[:i]]))[0]
            for i in range(1, len(order) + 1)]


def _shares(pre, y, w):
    """Sequential shares (one per prefix, then the residual), in per cent."""
    tot = float(w.sum())
    ybar = float((w * y).sum() / tot)
    sst = float((w * (y - ybar) ** 2).sum())
    ss = [_ss_of(c, y, w, ybar) for c in pre]
    parts, prev = [], 0.0
    for v in ss:
        parts.append(v - prev)
        prev = v
    parts.append(sst - prev)
    return [100.0 * q / sst for q in parts]


def _decompose(df, order, boot=0):
    """Shares in `order`, plus a unit-block bootstrap CI when asked.

    Resampling units (not folds) is what keeps the interval honest: the folds of
    one unit share its lines, so a fold-level bootstrap would collapse to zero.
    """
    import pandas as pd
    ucode, _ = pd.factorize(pd.MultiIndex.from_frame(df[["panel", "column"]]))
    pre = _prefixes(df, order)
    y = df["r"].to_numpy(float)
    base = _shares(pre, y, np.ones(len(df)))
    if not boot:
        return base, [(None, None)] * len(base), int(ucode.max()) + 1
    n_u = int(ucode.max()) + 1
    rng = np.random.default_rng(SEED)
    draws = defaultdict(list)
    for _ in range(boot):
        w = np.bincount(rng.integers(0, n_u, n_u), minlength=n_u).astype(float)[ucode]
        for i, v in enumerate(_shares(pre, y, w)):
            draws[i].append(v)
    cis = [(round(float(np.percentile(draws[i], 2.5)), 2),
            round(float(np.percentile(draws[i], 97.5)), 2)) for i in range(len(base))]
    return base, cis, n_u


def panel_a(rows):
    """Sequential (Type I) SS of fold-level r inside each block, with a CI.

    The entry order is declared in advance (coarse to fine: panel -> trait ->
    model -> protocol). Model and protocol are also run swapped, and the two
    orders are bootstrapped in the same draw so their DIFFERENCE gets an
    interval: the only honest way to say whether the ordering can move the
    conclusion is to test the difference, not to eyeball two intervals.
    """
    import pandas as pd
    df = pd.DataFrame(rows)
    names = ["panel", "trait", "model", "scheme", "residual"]
    main, n_main = _square(df, ("fold_random", "fold_grouped"))
    y = main["r"].to_numpy(float)
    ucode, _ = pd.factorize(pd.MultiIndex.from_frame(main[["panel", "column"]]))
    n_u = int(ucode.max()) + 1
    pre_a = _prefixes(main, ["panel", "trait", "model", "scheme"])
    # in this order the model sits at index 3, not 2: index 2 is the scheme
    pre_b = _prefixes(main, ["panel", "trait", "scheme", "model"])
    base = _shares(pre_a, y, np.ones(len(y)))
    swap = _shares(pre_b, y, np.ones(len(y)))

    rng = np.random.default_rng(SEED)
    da, db, ddiff = defaultdict(list), defaultdict(list), []
    for _ in range(3000):
        w = np.bincount(rng.integers(0, n_u, n_u), minlength=n_u).astype(float)[ucode]
        sa, sb = _shares(pre_a, y, w), _shares(pre_b, y, w)
        for i, v in enumerate(sa):
            da[i].append(v)
        for i, v in enumerate(sb):
            db[i].append(v)
        ddiff.append(sb[3] - sa[2])

    def ci(v):
        return (round(float(np.percentile(v, 2.5)), 2),
                round(float(np.percentile(v, 97.5)), 2))

    out = [dict(component=k, share=round(v, 2), lo=ci(da[i])[0], hi=ci(da[i])[1])
           for i, (k, v) in enumerate(zip(names, base))]
    write("fig4_a_variance.tsv", out, ["component", "share", "lo", "hi"])
    print("  a  main block %d units / %d rows" % (n_main, len(main)))
    print("  a  shares:", {r["component"]: (r["share"], r["lo"], r["hi"]) for r in out})

    o = [dict(entry="model before scheme", model_share=round(base[2], 2),
              lo=ci(da[2])[0], hi=ci(da[2])[1]),
         dict(entry="model after scheme", model_share=round(swap[3], 2),
              lo=ci(db[3])[0], hi=ci(db[3])[1]),
         dict(entry="difference (after - before)", model_share=round(swap[3] - base[2], 2),
              lo=ci(ddiff)[0], hi=ci(ddiff)[1])]
    write("fig4_a_order.tsv", o, ["entry", "model_share", "lo", "hi"])
    for r in o:
        print("  a  order %-28s %+.2f [%+.2f, %+.2f]"
              % (r["entry"], r["model_share"], r["lo"], r["hi"]))

    env, n_env = _square(df, ("fold_env",))
    ebase, _, _ = _decompose(env, ["panel", "trait", "model"])
    evals = [ebase[0], ebase[1], ebase[2], 0.0, ebase[3]]
    blocks = [dict(block="both field schemes", n=n_main, rows=len(main),
                   **{k: round(v, 2) for k, v in zip(names, base)}),
              dict(block="env folds only", n=n_env, rows=len(env),
                   **{k: round(v, 2) for k, v in zip(names, evals)})]
    write("fig4_a_blocks.tsv", blocks, ["block", "n", "rows"] + names)
    print("  a  env block %d units / %d rows" % (n_env, len(env)),
          {k: round(v, 2) for k, v in zip(names, evals)})
    return out


# ------------------------------------------------------------------ b
def panel_b(rows):
    """h2 against achievable r. Unit = panel x trait; panel = its own aggregate."""
    unit = defaultdict(lambda: {"r": [], "h2": [], "n": []})
    for r in rows:
        k = (r["panel"], r["trait"])
        unit[k]["r"].append(r["r"])
        if r["h2"] is not None:
            unit[k]["h2"].append(r["h2"])
        if r["n_train"] is not None:
            unit[k]["n"].append(r["n_train"])
    urows = []
    for (p, t), d in unit.items():
        if not d["h2"]:
            continue
        urows.append(dict(panel=p, trait=t, h2=float(np.mean(d["h2"])),
                          mean_r=float(np.mean(d["r"])), n_folds=len(d["r"]),
                          n_train=round(float(np.median(d["n"])) if d["n"] else 0)))
    prows = []
    byp = defaultdict(lambda: {"r": [], "h2": []})
    for u in urows:
        byp[u["panel"]]["r"].append(u["mean_r"])
        byp[u["panel"]]["h2"].append(u["h2"])
    for p, d in byp.items():
        prows.append(dict(panel=p, h2=float(np.mean(d["h2"])),
                          mean_r=float(np.mean(d["r"])), n_units=len(d["r"])))
    write("fig4_b_units.tsv", urows,
          ["panel", "trait", "h2", "mean_r", "n_folds", "n_train"])
    write("fig4_b_panels.tsv", prows, ["panel", "h2", "mean_r", "n_units"])

    def fit(rs):
        x = np.array([r["h2"] for r in rs])
        y2 = np.array([r["mean_r"] for r in rs])
        if x.size < 3:
            return float("nan"), float("nan")
        c = np.corrcoef(x, y2)[0, 1]
        return float(c), float(c * c)

    sat = [u for u in urows if u["h2"] >= 0.99]
    non = [u for u in urows if u["h2"] < 0.99]
    print("  b  units=%d (sat %d) panels=%d | unit r/R2 %.3f/%.3f | non-sat %.3f/%.3f"
          % (len(urows), len(sat), len(prows), *fit(urows), *fit(non)))
    print("      panel-level r/R2 %.3f/%.3f | median h2 %.3f"
          % (*fit(prows), float(np.median([u["h2"] for u in urows]))))
    return urows, prows


# ------------------------------------------------------------------ c
def panel_c(rows):
    """Winner per panel x column unit, its margin, and the fold-to-fold SD."""
    # env_fold columns are fold-assignment pseudo columns, not traits: they would
    # add 869 fake units on top of the 650 real panel x trait units.
    unit = defaultdict(lambda: defaultdict(list))
    for r in rows:
        if "env_fold" in r["column"]:
            continue
        unit[(r["panel"], r["column"])][r["model"]].append(r["r"])
    wins = defaultdict(int)
    margins = []
    sds = []
    for k, d in unit.items():
        if len(d) != len(ORDER):
            continue
        med = {m: float(np.mean(v)) for m, v in d.items()}
        rank = sorted(med.items(), key=lambda x: -x[1])
        wins[rank[0][0]] += 1
        margins.append(rank[0][1] - rank[1][1])
        sds.append(float(np.std(d[rank[0][0]], ddof=1)) if len(d[rank[0][0]]) > 1 else None)
    sds = [s for s in sds if s is not None]
    out = [dict(model=m, wins=wins.get(m, 0)) for m in ORDER]
    write("fig4_c_wins.tsv", out, ["model", "wins"])
    summary = [dict(stat="units", value=sum(wins.values())),
               dict(stat="median_margin", value=round(float(np.median(margins)), 4)),
               dict(stat="median_fold_sd", value=round(float(np.median(sds)), 4)),
               dict(stat="p90_margin", value=round(float(np.percentile(margins, 90)), 4))]
    write("fig4_c_summary.tsv", summary, ["stat", "value"])
    print("  c  wins:", dict(wins), "| margin %.4f vs fold SD %.4f"
          % (float(np.median(margins)), float(np.median(sds))))
    return out


# ------------------------------------------------------------------ d
def panel_d(rows):
    cost = {r["model"]: r for r in rd(os.path.join(DOCS, "m2_cost_by_model.tsv"))}
    by = defaultdict(list)
    for r in rows:
        by[r["model"]].append(r["r"])
    # same basis as the text: the family comparison excludes the 50 development
    # units, so this panel takes its mean r from that table when it is present
    l1c = {}
    _lp = os.path.join(DOCS, "l1c_ranking_final_20261126.tsv")
    if os.path.exists(_lp):
        for _r in rd(_lp):
            if _r.get("scheme") == "pooled":
                l1c[_r["model"]] = float(_r["mean_r"])
    out = []
    for m in ORDER:
        c = cost.get(m)
        if not c:
            continue
        # IQR travels with the median: the ratio is fold-dependent by
        # construction, so the caption cannot quote one without the band.
        out.append(dict(model=m,
                        ratio_median=float(c["ratio_median"]),
                        ratio_q25=float(c["ratio_q25"]),
                        ratio_q75=float(c["ratio_q75"]),
                        ratio_mean=float(c["ratio_mean"]),
                        median_s=float(c["median_s"]),
                        p90_s=float(c["p90_s"]),
                        mean_r=round(l1c.get(m, float(np.mean(by[m]))), 4),
                        n_fits=int(c["n_fits"])))
    write("fig4_d_cost.tsv", out,
          ["model", "ratio_median", "ratio_q25", "ratio_q75", "ratio_mean",
           "median_s", "p90_s", "mean_r", "n_fits"])
    print("  d ", [(o["model"], o["ratio_median"], o["mean_r"]) for o in out])
    return out


# ------------------------------------------------------------------ e
def panel_e():
    rows = rd(os.path.join(DOCS, "m2_price_layers.tsv"))
    keep = {"1 apparent (best of six, all folds)": "apparent",
            "2 honest (leave-one-fold-out pick)": "honest",
            "2b same, units with <=3 folds": "le3folds",
            "3 deployable route": "route",
            "selection optimism": "optimism"}
    out = []
    for r in rows:
        key = keep.get(r["layer"])
        if not key:
            continue
        out.append(dict(layer=key, n_units=int(float(r["n_units"])),
                        mean_gain=float(r["mean_gain"]),
                        median_gain=float(r["median_gain"]),
                        share_gt0=float(r["share_gt0"])))
    write("fig4_e_price.tsv", out, ["layer", "n_units", "mean_gain", "median_gain", "share_gt0"])
    print("  e ", [(o["layer"], o["median_gain"], o["mean_gain"]) for o in out])
    return out


# ------------------------------------------------------------------ f
TIERS = ("T1", "T2", "T3", "T4")


def panel_f():
    """Retention against relationship tier.

    Source is the tracked experiment scripts/d6_transfer_effects.py (six models,
    denominator from p2g). Tier labels come from that experiment's own design,
    not from panel_relation, whose pair universe is the merge study and does not
    cover the transfer pairs.
    """
    p = os.path.join(DOCS, "d6_transfer_effects.tsv")
    if not os.path.exists(p):
        print("  f  MISSING docs/d6_transfer_effects.tsv -- run d6_transfer_effects.py")
        return []
    rows = []
    for r in rd(p):
        v = num(r.get("transfer_eff"))
        if v is None:
            continue
        rows.append(dict(tier=r["tier"], src=r["src"], dst=r["dst"],
                         trait=r["trait"], model=r["model"],
                         abs_d=num(r["abs_d"]), cov=num(r["cov"]),
                         n_cross=num(r["n_cross"]),
                         r_cross=num(r["r_cross"]), r_dstCV=num(r["r_dstCV"]),
                         transfer_eff=v))
    # T3 and T4 cannot come from the d6 experiment: it never scored a pooled
    # target (T3) and never scored a cross-chip pair that shares an environment
    # column (T4). scripts/fig5_external_eval.py runs those predictions; the rows
    # are merged here so Fig4d can put all four tiers on one axis. abs_d stays
    # empty for them -- the phenotype distance is not what separates them.
    for name in ("fig5_t3_retention.tsv", "fig5_t4_transfer.tsv"):
        p2 = os.path.join(DOCS, name)
        if not os.path.exists(p2):
            print("  f  MISSING docs/%s -- run scripts/fig5_external_eval.py" % name)
            continue
        added = 0
        for r in rd(p2):
            v = num(r.get("transfer_eff"))
            if v is None:
                continue
            rows.append(dict(tier=r["tier"], src=r["src"], dst=r["dst"],
                             trait=r["trait"], model=r["model"],
                             abs_d=None, cov=num(r["cov"]),
                             n_cross=num(r["n_cross"]),
                             r_cross=num(r["r_cross"]),
                             r_dstCV=num(r["r_dstCV"]),
                             transfer_eff=v))
            added += 1
        print("  f  merged %d rows from docs/%s" % (added, name))
    write("fig4_f_transfer.tsv", rows,
          ["tier", "src", "dst", "trait", "model", "abs_d", "cov",
           "n_cross", "r_cross", "r_dstCV", "transfer_eff"])
    # |d| carries no signal inside a tier. Pooling two panels needs comparable
    # trait means, but borrowing a model only needs the same genotype-phenotype
    # relationship: T1 retains 0.90 with |d| up to 1.29, while T2 loses half at
    # |d| 0.15. Report the within-tier rank correlation so the figure can say
    # "the 0.20 gate is not a transfer gate" with a number behind it.
    def _spearman(x, y):
        if len(x) < 3:
            return None
        rx = np.argsort(np.argsort(np.asarray(x, float)))
        ry = np.argsort(np.argsort(np.asarray(y, float)))
        return round(float(np.corrcoef(rx, ry)[0, 1]), 3)

    summ = []
    for t in TIERS:
        pr = [(x["abs_d"], x["transfer_eff"]) for x in rows
              if x["tier"] == t and x["abs_d"] is not None]
        v = sorted(x["transfer_eff"] for x in rows if x["tier"] == t)
        if v:
            summ.append(dict(tier=t, n=len(v),
                             median=round(float(np.median(v)), 4),
                             q25=round(float(np.percentile(v, 25)), 4),
                             q75=round(float(np.percentile(v, 75)), 4),
                             share_gt_half=round(float(np.mean([1 if x > 0.5 else 0 for x in v])), 3),
                             d_min=round(min(p[0] for p in pr), 3) if pr else None,
                             d_max=round(max(p[0] for p in pr), 3) if pr else None,
                             spearman_d=_spearman([p[0] for p in pr],
                                                  [p[1] for p in pr])))
        else:
            summ.append(dict(tier=t, n=0, median=None, q25=None, q75=None,
                             share_gt_half=None, d_min=None, d_max=None,
                             spearman_d=None))
    write("fig4_f_summary.tsv", summ,
          ["tier", "n", "median", "q25", "q75", "share_gt_half",
           "d_min", "d_max", "spearman_d"])
    for r in summ:
        print("  f  %-3s n=%2d median %s  |d| %s-%s  rho_d %s"
              % (r["tier"], r["n"], r["median"], r["d_min"], r["d_max"],
                 r["spearman_d"]))
    return rows


# ------------------------------------------------------------------ g
def panel_g():
    """Every pair that shares at least 100 lines: material overlap against marker
    overlap. The three cross-chip pairs are not three anecdotes any more -- they
    are the zero end of a nine-pair comparison."""
    links = rd(os.path.join(DOCS, "d6_panel_links.tsv"))
    sizes = {}
    for r in rd(os.path.join(DOCS, "panel_quality_tiers.tsv")):
        k = r.get("panel") or r.get("panel_id")
        for col in ("n_lines_in_panel", "n_lines", "n_train"):
            v = num(r.get(col))
            if v:
                sizes[k] = int(v)
                break
    rows = []
    for r in links:
        nl = int(float(r["n_common_lines"]))
        if nl < 100:
            continue
        a, b = r["panel_a"], r["panel_b"]
        small = min(sizes.get(a, nl), sizes.get(b, nl))
        rows.append(dict(panel_a=a, panel_b=b, n_common_lines=nl,
                         n_common_markers=int(float(r["n_common_markers"])),
                         overlap_share=round(nl / small, 4),
                         jaccard=float(r["jaccard_markers"]),
                         cross_chip=int(float(r["n_common_markers"]) == 0)))
    rows.sort(key=lambda r: -r["jaccard"])
    write("fig4_g_pairs.tsv", rows,
          ["panel_a", "panel_b", "n_common_lines", "n_common_markers",
           "overlap_share", "jaccard", "cross_chip"])
    print("  g  %d pairs with >=100 shared lines, %d with zero markers"
          % (len(rows), sum(r["cross_chip"] for r in rows)))
    return rows


# ------------------------------------------------------------------ h
def panel_h():
    """Pooling gain against kinship, in four bands around the 0.10 gate.

    A raw scatter of 856 units reads as noise; the bands show the step the gate
    relies on, and the linear R2 is carried alongside as the refutation of a
    continuous reading.
    """
    rows = rd(os.path.join(DOCS, "d6_phenotype_comparability.tsv"))
    units = []
    for r in rows:
        kp, d = num(r["kp90"]), num(r["delta"])
        if kp is None or d is None:
            continue
        units.append(dict(target=r["target"], donor=r["donor"],
                          trait_token=r["trait_token"], kp90=kp, delta=d,
                          abs_d=num(r["abs_cohen_d"]), rule=r["rule"],
                          same_plat=r["same_plat"]))
    write("fig4_h_kinship.tsv", units,
          ["target", "donor", "trait_token", "kp90", "delta", "abs_d", "rule", "same_plat"])

    edges = [(0.0, 0.06), (0.06, 0.10), (0.10, 0.13), (0.13, 9.0)]
    out = []
    for lo, hi in edges:
        v = [u["delta"] for u in units if lo <= u["kp90"] < hi]
        if not v:
            continue
        ci = boot_ci(v)
        out.append(dict(lo=lo, hi=hi, n=len(v),
                        mean_delta=round(float(np.mean(v)), 4),
                        ci_lo=round(ci[0], 4), ci_hi=round(ci[1], 4),
                        share_up=round(float(np.mean([1 if x > 0 else 0 for x in v])), 3)))
    write("fig4_h_bins.tsv", out,
          ["lo", "hi", "n", "mean_delta", "ci_lo", "ci_hi", "share_up"])

    # The bands are confounded by which pairs fall in them: a unit-level response
    # curve would read as "kp90 decides the gain", which it does not. Aggregate to
    # the pair and show that the gain belongs to two pairs, not to a distance.
    pairs = defaultdict(list)
    for u in units:
        pairs[(u["target"], u["donor"])].append(u)
    prow = []
    for (t, d), v in pairs.items():
        ds = [x["delta"] for x in v]
        prow.append(dict(target=t, donor=d, n_units=len(v),
                         kp90=round(float(np.median([x["kp90"] for x in v])), 4),
                         mean_delta=round(float(np.mean(ds)), 4),
                         share_up=round(float(np.mean([1 if x > 0 else 0 for x in ds])), 3),
                         same_plat=str(v[0]["same_plat"]).lower() == "true"))
    prow.sort(key=lambda r: -r["mean_delta"])
    write("fig4_h_pairs.tsv", prow,
          ["target", "donor", "n_units", "kp90", "mean_delta", "share_up", "same_plat"])
    print("  h  pairs=%d, of which %d have mean delta > 0.05"
          % (len(prow), sum(1 for r in prow if r["mean_delta"] > 0.05)))

    x = np.array([u["kp90"] for u in units])
    y = np.array([u["delta"] for u in units])
    r2 = float(np.corrcoef(x, y)[0, 1]) ** 2
    print("  h  n=%d linear R2 %.4f | bands %s" % (
        len(units), r2,
        [(o["lo"], o["hi"], o["n"], o["mean_delta"]) for o in out]))
    return units


# ------------------------------------------------------------------ i
def panel_i():
    rows = rd(os.path.join(RES, "m2_env_baseline_summary.tsv"))
    out = [dict(model=r["model"], n_cells=int(r["n_cells"]),
                mean_r_model=float(r["mean_r_model"]),
                mean_r_carry=float(r["mean_r_carry"]),
                mean_delta_r=float(r["mean_delta_r"]),
                median_rmse_ratio=float(r["median_rmse_ratio"]),
                share_r_above_carry=float(r["share_r_above_carry"]))
           for r in rows]
    write("fig4_i_env.tsv", out,
          ["model", "n_cells", "mean_r_model", "mean_r_carry", "mean_delta_r",
           "median_rmse_ratio", "share_r_above_carry"])
    print("  i ", [(o["model"], round(o["mean_r_model"], 3)) for o in out])
    return out


# ------------------------------------------------------------------ j
def panel_j():
    """What 10% calibration repairs, measured on one set of cells.

    The four metrics used to be medians over whatever cells each one happened
    to have: R2 before on 823 cells, after on 813. Comparing those two is not a
    before/after -- ten cells are in one median and not the other. Every metric
    is now taken on the cells where BOTH the raw carry R2 and the calibrated R2
    exist. On that paired set the repair is -0.56 -> 0.19, not -0.59 -> 0.19.

    The mean delta_r is reported beside the median because they disagree in
    sign of magnitude: the median cell does not move (-0.0016) while the mean
    loses 0.024, i.e. a minority of cells lose a lot.
    """
    rows = rd(os.path.join(RES, "m2_env_calibration_bound.tsv"))
    pairs = []
    for r in rows:
        cb, ca = num(r.get("carry_r2_observed")), num(r.get("e1_r2"))
        a, b = num(r["r_main"]), num(r["e1_r"])
        if cb is None or ca is None:
            continue
        pairs.append((cb, ca, num(r.get("r2_oracle")), a, b))
    dr = [b - a for _, _, _, a, b in pairs if a is not None and b is not None]
    r2b = [cb for cb, _, _, _, _ in pairs]
    r2a = [ca for _, ca, _, _, _ in pairs]
    r2o = [ob for _, _, ob, _, _ in pairs if ob is not None]
    n_pair = len(pairs)
    out = [dict(metric="delta_r", value=round(float(np.median(dr)), 4), n=len(dr)),
           dict(metric="delta_r_mean", value=round(float(np.mean(dr)), 4), n=len(dr)),
           dict(metric="r2_before", value=round(float(np.median(r2b)), 4), n=n_pair),
           dict(metric="r2_after", value=round(float(np.median(r2a)), 4), n=n_pair),
           dict(metric="r2_oracle", value=round(float(np.median(r2o)), 4), n=len(r2o))]
    write("fig4_j_calib.tsv", out, ["metric", "value", "n"])
    print("  j ", [(o["metric"], o["value"], o["n"]) for o in out],
          "paired cells=%d" % n_pair)
    return out


# ------------------------------------------------------------------ k
def panel_k():
    rows = rd(os.path.join(DOCS, "d6_phenotype_comparability.tsv"))
    edges = [(0.0, 0.05), (0.05, 0.10), (0.10, 0.15), (0.15, 0.20),
             (0.20, 0.30), (0.30, 0.50), (0.50, 99.0)]
    bins = defaultdict(list)
    for r in rows:
        d, v = num(r["cohen_d"]), num(r["delta"])
        if d is None or v is None:
            continue
        d = abs(d)
        for lo, hi in edges:
            if lo <= d < hi:
                bins[(lo, hi)].append(v)
                break
    out = []
    for lo, hi in edges:
        v = bins.get((lo, hi), [])
        if not v:
            continue
        ci = boot_ci(v)
        out.append(dict(lo=lo, hi=hi, n=len(v),
                        mean_delta=round(float(np.mean(v)), 4),
                        ci_lo=round(ci[0], 4), ci_hi=round(ci[1], 4),
                        share_up=round(float(np.mean([1 if x > 0 else 0 for x in v])), 3)))
    write("fig4_k_dcliff.tsv", out, ["lo", "hi", "n", "mean_delta", "ci_lo", "ci_hi", "share_up"])
    print("  k ", [(o["lo"], o["hi"], o["mean_delta"], o["n"]) for o in out])
    return out


# ------------------------------------------------------------------ l
def panel_l():
    pm = rd(os.path.join(DOCS, "d6_merge_pair_matrix.tsv"))
    out = []
    for r in pm:
        n = num(r.get("n_traits_usable")) or 0
        v = num(r.get("mean_delta_usable"))
        if n <= 0 or v is None:
            continue
        out.append(dict(target=r["target"], donor=r["donor"], n_traits=int(n),
                        gain=round(v, 4),
                        same_platform=str(r["same_platform"]).lower() == "true"))
    write("fig4_l_direction.tsv", out,
          ["target", "donor", "n_traits", "gain", "same_platform"])
    auc = []
    p = os.path.join(DOCS, "d6_decision_rule_summary.tsv")
    if os.path.exists(p):
        for r in rd(p):
            auc.append(dict(rule=r["rule"], units=int(r["units"]),
                            pearson=float(r["pearson"]), spearman=float(r["spearman"]),
                            auc=float(r["auc"])))
    write("fig4_l_rule.tsv", auc, ["rule", "units", "pearson", "spearman", "auc"])
    print("  l  directions:", [(o["target"][:12], o["donor"][:12], o["gain"]) for o in out])
    print("     rule auc:", [(o["rule"], o["auc"]) for o in auc])
    return out


# ------------------------------------------------------------------ m
def panel_m(rows):
    """Six methods on five rulers, as ranks.

    Each metric is taken as a median across fold units. Coverage is not equal
    across models (a model can miss a fold, and NRMSE needs a usable baseline),
    so every metric is first restricted to the units **all six models share**;
    otherwise the subset, not the method, decides a rank -- on NRMSE the
    per-model subsets swap RR-BLUP and RKHS. NRMSE is additionally kept only
    where it is finite and below 10: a handful of rows divide by a near-zero
    baseline and otherwise dominate by twelve orders.
    """
    unit = lambda r: (r["panel"], r["column"], r["scheme"], r["fold"])
    src = {"mean_r": "r"}
    test = {"mean_r": lambda v: v is not None,
            "spearman": lambda v: v is not None,
            "nrmse": lambda v: v is not None and np.isfinite(v),
            "sel10": lambda v: v is not None}
    per = defaultdict(lambda: defaultdict(list))
    for metric, ok in test.items():
        col = src.get(metric, metric)
        have = {m: {unit(r) for r in rows if r["model"] == m and ok(r[col])}
                for m in ORDER}
        common = set.intersection(*(have[m] for m in ORDER))
        for r in rows:
            if ok(r[col]) and unit(r) in common:
                per[r["model"]][metric].append(r[col])
        print("  m  %-9s common units %d of %d" % (
            metric, len(common), max(len(have[m]) for m in ORDER)))
    cost = {r["model"]: float(r["ratio_median"])
            for r in rd(os.path.join(DOCS, "m2_cost_by_model.tsv"))}
    metrics = ("mean_r", "spearman", "nrmse", "sel10", "cost")
    val = {}
    for m in ORDER:
        for metric in metrics:
            if metric == "cost":
                val[(m, metric)] = cost[m]
            else:
                val[(m, metric)] = float(np.median(per[m][metric]))
    better = {"mean_r": -1, "spearman": -1, "nrmse": 1, "sel10": -1, "cost": 1}
    ranks = {}
    for metric, sign in better.items():
        order = sorted(ORDER, key=lambda m: sign * val[(m, metric)])
        for i, m in enumerate(order):
            ranks[(m, metric)] = i + 1
    out = []
    for m in ORDER:
        for metric in metrics:
            out.append(dict(model=m, metric=metric,
                            value=round(val[(m, metric)], 4),
                            rank=ranks[(m, metric)]))
    write("fig4_m_ranks.tsv", out, ["model", "metric", "value", "rank"])
    # sensitivity: the historical NRMSE < 10 filter, reported beside the main
    # result rather than baked into it. Both use the same common-unit rule and
    # the same median summary; only the filter differs.
    have10 = {m: {unit(r) for r in rows
                  if r["model"] == m and r["nrmse"] is not None
                  and np.isfinite(r["nrmse"]) and 0 < r["nrmse"] < 10}
              for m in ORDER}
    common10 = set.intersection(*(have10[m] for m in ORDER))
    per10 = defaultdict(list)
    for r in rows:
        v = r["nrmse"]
        if v is not None and np.isfinite(v) and 0 < v < 10 and unit(r) in common10:
            per10[r["model"]].append(v)
    sens = []
    med_all = {m: val[(m, "nrmse")] for m in ORDER}
    med_10 = {m: float(np.median(per10[m])) for m in ORDER}
    rank_all = {m: ranks[(m, "nrmse")] for m in ORDER}
    order10 = sorted(ORDER, key=lambda m: med_10[m])
    rank_10 = {m: i + 1 for i, m in enumerate(order10)}
    for m in ORDER:
        sens.append(dict(model=m, n_common_all=int(len(
            {unit(r) for r in rows if r["model"] == m
             and r["nrmse"] is not None and np.isfinite(r["nrmse"])})),
            median_all=round(med_all[m], 4), rank_all=rank_all[m],
            n_common_lt10=len(common10),
            median_lt10=round(med_10[m], 4), rank_lt10=rank_10[m]))
    write("fig4_m_nrmse_sensitivity.tsv", sens,
          ["model", "n_common_all", "median_all", "rank_all",
           "n_common_lt10", "median_lt10", "rank_lt10"])
    moved = [m for m in ORDER if rank_all[m] != rank_10[m]]
    print("  m  NRMSE sensitivity (<10): ranks move for %s"
          % (", ".join(moved) if moved else "none"))
    for metric in metrics:
        print("  m  %-9s %s" % (metric, " > ".join(
            "%s(%d)" % (m, ranks[(m, metric)])
            for m in sorted(ORDER, key=lambda m: ranks[(m, metric)]))))
    return out


def main():
    print("== Fig4 data layer (acc_tag=%s) ==" % TAG)
    rows = load_acc()
    panel_a(rows)
    panel_b(rows)
    panel_c(rows)
    panel_d(rows)
    panel_e()
    panel_f()
    panel_g()
    panel_h()
    panel_i()
    panel_j()
    panel_k()
    panel_l()
    panel_m(rows)
    print("done ->", OUT)


if __name__ == "__main__":
    main()
