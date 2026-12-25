#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Fig5 data layer: the decision layer's numbers, recomputed from deposited tables.

Same contract as fig4_data.py: every number drawn in Fig. 5 comes from a table
in `docs/` or from a directory that is part of the delivery. Each function writes
one TSV into work/_figbuild/data and returns the rows it wrote.

Panels
  a  match flow    the five stages and the rule each one enforces (no counts)
  b  merge flow    the four gates and the rule each one enforces (no counts)
  c  lane          SWWpanel: the offer, the choice, the delivered vs own r
  d  lane          NSGC spring: the same three readings
  e  lane          CIMMYT 130K: the same three readings
  f  merge ledger  the nine directions that were not refused, one row each
  g  verdicts      73 measured directions, rule verdict against realised delta
"""
from __future__ import annotations

import csv
import os
import sys
from collections import Counter, defaultdict

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "work/_figbuild/data")
DOCS = os.path.join(ROOT, "docs")
MODELS = os.path.join(ROOT, "models")
sys.path.insert(0, os.path.join(ROOT, "scripts"))

GAIN = 0.02          # wheatgs_rules.MERGE_MIN_GAIN, repeated for the audit
LANE_PANELS = ("T3_TCAP90K_SWWpanel", "T3_NSGCwheat9K_spring",
               "T3_NSGCwheat9K_winter_fac", "CIMMYT_130K")
LANE_META = (("T3_TCAP90K_SWWpanel", "SWWpanel", "fig5_t3_retention.tsv"),
             ("T3_NSGCwheat9K_spring", "NSGC spring", "fig5_t5_borrow.tsv"),
             ("T3_NSGCwheat9K_winter_fac", "NSGC winter", "fig5_t6_borrow.tsv"),
             ("CIMMYT_130K", "CIMMYT 130K", "fig5_t4_transfer.tsv"))

SHORT = {"lightgbm": "LGB", "menet": "MLP", "rf": "RF", "rkhs": "RKHS",
         "rrblup": "RR", "dnngp": "DNNGP"}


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


# ------------------------------------------------------------------ a / b
# 流程格只讲策略：每格一条规则 + 它防的是什么。具体有几个通过了，留给后面的 lane 与台账。
# 顺序是按「调用方要满足什么」排的，不是按代码里的执行先后：
# 先问这个包有没有你要的性状、口径对不对，再问标记够不够（覆盖率），最后问工件能不能加载。
# 覆盖率是**包级**的（panel_markers 取建模标记集，与性状无关），所以性状先筛不会改变任何一个覆盖率数值，
# 只会把「覆盖率够、但根本没有这个性状」的包提前淘汰。
FLOW_MATCH = [
    ("coding", "{-1,0,1} rejected", "",
     "a wrong coding shifts everything"),
    ("trait", "requested trait", "--trait",
     "shipped by the pack, on your scale"),
    ("coverage", "\u2265 0.90", "--min-coverage",
     "share of its markers you carry"),
    ("artifact hash", "sha256", "",
     "must match every artifact's hash"),
]
# a 格只讲「每一门在防什么」，即判断逻辑本身；哪三个队列、0.10 是怎么测出来的，
# 都是这一批数据的实例，分别交给图注与 d 格，不写进流程框。
FLOW_MERGE = [
    ("L1 phenotype", "|d| < 0.20", "--max-pheno-d",
     "the two trait distributions must be comparable"),
    # "family" 在麦类里默认指家系，会和「同一批被互相测过的面板」混淆；
    # 这里指同一套测序程序下的队列，故一律写 cohort。
    ("L2 platform", "same cohort", "",
     "pooling requires a single assay programme"),
    ("L3 kinship", "kp90 > 0.10", "--min-kp90",
     ""),
    ("L4 individuals", "no shared lines", "",
     ""),
    ("verdict", "merge / refuse", "--traits",
     "the gain must come from a measured cell"),
]


def _flow(rows, name):
    out = [dict(order=i + 1, stage=s, rule=r, flag=g, why=w)
           for i, (s, r, g, w) in enumerate(rows)]
    write(name, out, ["order", "stage", "rule", "flag", "why"])
    return out


def panel_a():
    print("  a  match flow: five rules")
    return _flow(FLOW_MATCH, "fig5_a_flow_match.tsv")


def panel_b():
    print("  b  merge flow: five rules")
    return _flow(FLOW_MERGE, "fig5_b_flow_merge.tsv")


def _shipped(panel):
    """How many artifacts and traits the returned panel actually ships.

    This is the step the chain was missing: after a panel is matched, what the
    user gets is a catalogue of (trait, model) artifacts, each with its own r --
    not a single model.
    """
    n_art, traits = 0, set()
    with open(os.path.join(MODELS, "index.tsv"), encoding="utf-8") as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            if r["panel"] == panel:
                n_art += 1
                traits.add(r["trait"])
    return n_art, len(traits)


# ------------------------------------------------------------------ c
def panel_c():
    """Three queries against every panel that ships a model.

    Two products: the per-query ledger (what came back, which models, what r) and
    the coverage matrix the ledger's strip is drawn from. `best_coverage` is the
    highest coverage against any of the 31 library panels; `returned` is what the
    matcher hands the user, which is not always the same panel -- the ranking
    buckets expected r at 0.05 before it looks at coverage.
    """
    from wheatgs_decide import KB                      # noqa: E402
    kb = KB()
    libs = sorted(d for d in os.listdir(MODELS)
                  if os.path.isdir(os.path.join(MODELS, d)) and d != "_index")
    sweep = rd(os.path.join(DOCS, "fig5_gate_sweep.tsv"))
    measured = defaultdict(list)
    for name, scope in (("fig5_t4_transfer.tsv", "same env, cross chip"),
                        ("fig5_t3_retention.tsv", "pooled target"),
                        ("fig5_t5_borrow.tsv", "pooled target"),
                        ("fig5_t6_borrow.tsv", "pooled target")):
        for r in rd(os.path.join(DOCS, name)):
            measured[r["dst"]].append((r, scope))

    cov_rows, rows = [], []
    # 四套"能服务"的面板。覆盖率记两个：对最高的那个包、对**实际返回**的包。
    # 排序先看 tier 与期望 r，所以两者不一定相同——图里画后者。
    served = {}
    for r in rd(os.path.join(DOCS, "fig5_served.tsv")):
        if r["served_panel"]:
            served[r["panel"]] = (r["served_panel"],
                                  num(r["served_coverage"]))

    for q in LANE_PANELS:
        mq = kb.marker_set(q)
        sc = []
        for p in libs:
            mp = kb.marker_set(p)
            if not mp:
                continue
            v = len(mq & mp) / len(mp)
            sc.append((v, p))
            cov_rows.append(dict(query=q, panel=p, coverage=round(v, 4),
                                 n_query_markers=len(mq), n_panel_markers=len(mp),
                                 n_common=len(mq & mp)))
        sc.sort(reverse=True)
        best_cov, best_panel = sc[0]
        mine = sorted((num(r["min_coverage"]), int(float(r["n_candidates"])),
                       r["first_panel"] or "") for r in sweep if r["panel"] == q)
        gate_needed = max(c for c, n, _ in mine if n > 0)
        first = next(p for c, n, p in mine if c == gate_needed)
        s_panel, s_cov = served.get(q, (first, round(best_cov, 4)))
        mm = measured.get(q, [])
        if mm:
            rr = [num(r["r_cross"]) for r, _ in mm]
            ship = _shipped(s_panel)
            rows.append(dict(
                query=q, n_markers=len(mq), best_coverage=round(best_cov, 4),
                best_panel=best_panel, gate_needed=gate_needed,
                returned=s_panel, served_coverage=s_cov,
                scope=mm[0][1], shipped_artifacts=ship[0],
                shipped_traits=ship[1],
                n_models=len({r["model"] for r, _ in mm}),
                models=", ".join(sorted({SHORT.get(r["model"], r["model"])
                                         for r, _ in mm})),
                measured_lo=round(min(rr), 4), measured_hi=round(max(rr), 4),
                n_measured=sum(int(float(r["n_cross"])) for r, _ in mm),
                outcome="borrowed and measured"))
        else:
            ship = _shipped(s_panel)
            rows.append(dict(
                query=q, n_markers=len(mq), best_coverage=round(best_cov, 4),
                best_panel=best_panel, gate_needed=gate_needed, returned=s_panel,
                served_coverage=s_cov,
                scope="", shipped_artifacts=ship[0], shipped_traits=ship[1],
                n_models=0, models="", measured_lo="",
                measured_hi="", n_measured=0,
                outcome="ranked, no accuracy measured"))
    write("fig5_c_coverage.tsv", cov_rows,
          ["query", "panel", "coverage", "n_query_markers", "n_panel_markers",
           "n_common"])
    # lane 用：每个 (面板, 性状) 的承诺 / 交付 / 自建
    lanes = []
    for q, name, src in LANE_META:
        for r in rd(os.path.join(DOCS, src)):
            if r["dst"] != q:
                continue
            lanes.append(dict(query=q, panel=name, trait=r["trait"],
                              model=SHORT.get(r["model"], r["model"]),
                              expected=num(r["r_expected"]),
                              delivered=num(r["r_cross"]),
                              own=num(r["r_dstCV"]),
                              n=int(float(r["n_cross"]))))
    write("fig5_c_lanes.tsv", lanes,
          ["query", "panel", "trait", "model", "expected", "delivered", "own", "n"])
    write("fig5_c_match_ledger.tsv", rows,
          ["query", "n_markers", "best_coverage", "best_panel", "gate_needed",
           "returned", "served_coverage", "scope", "shipped_artifacts",
           "shipped_traits", "n_models", "models", "measured_lo", "measured_hi",
           "n_measured", "outcome"])
    for r in rows:
        print("  c  %-26s best %.4f gate %.2f -> %-30s %s"
              % (r["query"], r["best_coverage"], r["gate_needed"],
                 r["returned"], r["outcome"]))
    return rows


def panel_offer():
    """The catalogue each lane sits in front of: one row per (trait, model) artifact.

    The lane's middle zone draws one dot per artifact on offer, which is what a
    matched pack actually hands over. The study can only verify the four or five
    traits it phenotyped, so the offer is drawn for those traits and the pack's
    full size is carried as a count.
    """
    led = {r["query"]: r for r in rd(os.path.join(OUT, "fig5_c_match_ledger.tsv"))}
    ln = rd(os.path.join(OUT, "fig5_c_lanes.tsv"))
    idx = rd(os.path.join(MODELS, "index.tsv"))
    rows = []
    for r in ln:
        pack = led[r["query"]]["returned"]
        for a in idx:
            if a["panel"] != pack or a["trait"] != r["trait"]:
                continue
            v = num(a["r_value"])
            if v is None:
                continue
            short = SHORT.get(a["model"], a["model"])
            rows.append(dict(query=r["query"], panel=r["panel"], trait=r["trait"],
                             model=short, r=round(v, 4),
                             used=int(short == r["model"])))
    write("fig5_c_offer.tsv", rows,
          ["query", "panel", "trait", "model", "r", "used"])
    span = defaultdict(list)
    for r in rows:
        span[(r["query"], r["trait"])].append(r["r"])
    for k, v in list(span.items())[:3]:
        print("  offer %-22s %-42s %d models %.3f-%.3f"
              % (k[0][:22], k[1][:42], len(v), min(v), max(v)))
    return rows


def panel_served():
    """Eleven panels outside the library: coverage, status, and the alternative.

    The heavy lifting (coverage against 31 packs, and a kernel RR-BLUP trained on
    each refused panel) is in scripts/fig5_served.py; this only puts it on the
    drawing layer.
    """
    rows = []
    for r in rd(os.path.join(DOCS, "fig5_served.tsv")):
        rows.append(dict(
            panel=r["panel"], label=r["label"],
            n_lines=int(float(r["n_lines"])),
            n_markers=int(float(r["n_markers"])),
            best_coverage=float(r["best_coverage"]), best_panel=r["best_panel"],
            served_coverage=(num(r["served_coverage"])
                             if r["served_coverage"] else ""),
            served_panel=r["served_panel"],
            status=r["status"],
            self_train_cv=(num(r["self_train_cv"])
                           if r["self_train_cv"] else ""),
            self_train_trait=r["self_train_trait"],
            borrowed_lo=(num(r["borrowed_lo"]) if r["borrowed_lo"] else ""),
            borrowed_hi=(num(r["borrowed_hi"]) if r["borrowed_hi"] else "")))
    write("fig5_served.tsv", rows,
          ["panel", "label", "n_lines", "n_markers", "best_coverage",
           "best_panel", "served_coverage", "served_panel", "status",
           "self_train_cv", "self_train_trait", "borrowed_lo", "borrowed_hi"])
    st = Counter(r["status"] for r in rows)
    print("  b  %d outside the library: %s" % (len(rows), dict(st)))
    return rows


# ------------------------------------------------------------------ d
def panel_d():
    """The nine merge directions that were not refused, one row each."""
    rows = []
    for r in rd(os.path.join(DOCS, "fig5_merge_verdicts.tsv")):
        if r["verdict"] == "cannot":
            continue
        rows.append(dict(target=r["target"], donor=r["donor"],
                         L1=r["L1"], L2=r["L2"], L3=r["L3"], L4=r["L4"],
                         verdict=r["verdict"],
                         depth=round(num(r["kp90"]) or 0, 4),
                         delta=round(float(r["truth_mean_delta"]), 4),
                         n_units=int(float(r["truth_n_units"]))))
    order = {"can_pool": 0, "passes_but_no_gain": 1, "same_individuals": 2,
             "cannot_tell": 3}
    rows.sort(key=lambda r: (order[r["verdict"]], -r["delta"]))
    write("fig5_f_merge_ledger.tsv", rows,
          ["target", "donor", "L1", "L2", "L3", "L4", "verdict", "depth",
           "delta", "n_units"])
    print("  d  merge ledger: %s" % dict(Counter(r["verdict"] for r in rows)))
    return rows


# ------------------------------------------------------------------ e
def panel_e():
    """Coverage thinning on every pair we measured, not just one.

    Same protocol per pair (see scripts/fig5_gradient_all.py), so the three
    curves are one experiment repeated, not three experiments pooled. Delta is
    taken against that pair's own coverage, which is why the top of each curve
    is 0 by construction.
    """
    rows = []
    for r in rd(os.path.join(DOCS, "fig5_gradient_pairs.tsv")):
        own = num(r["own_cv"])
        rows.append(dict(pair=r["pair"], tier=r["tier"],
                         level=float(r["level"]),
                         coverage=float(r["coverage"]), trait=r["trait"],
                         column=r["column"], model=r["model"],
                         n=int(float(r["n"])), r=float(r["r"]),
                         own_cv="" if own is None else round(own, 4),
                         baseline=num(r["baseline"]) if r["baseline"] else "",
                         delta=num(r["delta"]) if r["delta"] else "",
                         retention=(num(r["retention"])
                                    if r["retention"] else "")))
    write("fig5_e_coverage.tsv", rows,
          ["pair", "tier", "level", "coverage", "trait", "column", "model", "n",
           "r", "own_cv", "baseline", "delta", "retention"])
    by = defaultdict(list)
    for r in rows:
        by[r["pair"]].append(r)
    for pair, sub in by.items():
        lv = defaultdict(list)
        for r in sub:
            if r["delta"] != "":
                lv[r["coverage"]].append(r["delta"])
        print("  e  %-30s %s" % (pair[:30], " | ".join(
            "%.3f %+.3f" % (c, np.mean(v)) for c, v in sorted(lv.items(),
                                                              reverse=True))))
    return rows


# ------------------------------------------------------------------ g
def panel_g():
    """The rule's verdict against the delta that was actually measured."""
    rows = []
    for r in rd(os.path.join(DOCS, "fig5_merge_verdicts.tsv")):
        d = num(r["truth_mean_delta"])
        if d is None:
            continue
        v = r["verdict"]
        group = ("passed" if v in ("can_pool", "passes_but_no_gain") else
                 "same lines" if v == "same_individuals" else
                 "unmeasured" if v == "cannot_tell" else "refused")
        rows.append(dict(target=r["target"], donor=r["donor"], verdict=v,
                         group=group, blocked_at=r["blocked_at"],
                         n_units=int(float(r["truth_n_units"])),
                         mean_delta=round(d, 4),
                         median_delta=round(float(r["truth_median_delta"]), 4),
                         share_up=num(r["truth_share_up"]),
                         kp90=num(r["kp90"]),
                         n_common_lines=num(r["n_common_lines"])))
    write("fig5_g_verdicts.tsv", rows,
          ["target", "donor", "verdict", "group", "blocked_at", "n_units",
           "mean_delta", "median_delta", "share_up", "kp90", "n_common_lines"])
    g = defaultdict(list)
    for r in rows:
        g[r["group"]].append(r["mean_delta"])
    print("  g  " + " | ".join("%s n=%d med %.3f" % (k, len(v), np.median(v))
                               for k, v in sorted(g.items())))
    return rows


def panel_kp90():
    """The kinship gate: the only knob that gets worse when tightened past a point.

    Lives in Fig6 (merge) but is computed here so both figures read one data layer.
    """
    rows = []
    for r in rd(os.path.join(DOCS, "fig5_threshold_sweep.tsv")):
        if r["gate"] != "min_kp90":
            continue
        n_kept = int(float(r["n_kept"]))
        n_drop = int(float(r["n_dropped"]))
        rows.append(dict(threshold=float(r["threshold"]), n_kept=n_kept,
                         n_dropped=n_drop,
                         share_kept=round(n_kept / float(n_kept + n_drop), 4),
                         mean_delta_kept=float(r["mean_delta_kept"]),
                         share_positive_kept=float(r["share_positive_kept"])))
    rows.sort(key=lambda r: r["threshold"])
    write("fig6_d_kp90.tsv", rows,
          ["threshold", "n_kept", "n_dropped", "share_kept", "mean_delta_kept",
           "share_positive_kept"])
    best = max(rows, key=lambda r: r["mean_delta_kept"])
    print("  fig6 d  kp90 optimum %.2f -> %+.4f on %d units"
          % (best["threshold"], best["mean_delta_kept"], best["n_kept"]))
    return rows


def main():
    print("Fig5 data layer ->", OUT)
    panel_g()
    panel_a()
    panel_b()
    panel_c()
    panel_served()     # the vertical ledger in band 2
    panel_offer()      # the catalogue behind each lane
    panel_d()          # merge ledger
    panel_e()          # coverage gradient, three pairs (Fig5 e)
    panel_kp90()       # Fig6 d
    return 0


if __name__ == "__main__":
    sys.exit(main())
