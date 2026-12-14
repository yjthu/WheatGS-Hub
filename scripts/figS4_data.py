# -*- coding: utf-8 -*-
"""Fig. S4 数据层：Fig. 6 判定规则的依据（四格）。

S4a  四种距离对 Δr 的单变量线性解释力（kp90 / Fst / Nei / 标记 Jaccard）
S4b  逐门损耗 856 → 186 → 184 → 178（单元）与 73 个方向级判定（方向）
S4c  表型可比性三分：R3 252 / 同名太少 430 / 无同名 174
S4d  L4 个案：CIMMYT_GCA1205 ← CIMMYT_130K，共用 524 条个体，+0.078 不可引用

统计单位（写进图注，不许混）：
  单元 unit      = (target, donor, trait_token) 三元组，共 856 个
  方向 direction = (target, donor)，共 73 个；每个方向含若干单元，sum(n_units)=856
  Δr             = 带供体信息的合并模型 r − 只用目标面板的 r，正数=借来的有用

⚠️ 这里的 L2 是 **same marker platform**（同一芯片平台），
   不是 `wheatgs_integrate` 的 L2（共同标记 ≥ MIN_ALIGN=1000 即可对齐）。
   两者语义不同，不可互换，见图注。
"""
import csv
import json
import os
import sys

import numpy as np

ROOT = "."
for i, a in enumerate(sys.argv):
    if a == "--root":
        ROOT = sys.argv[i + 1]
DOCS = os.path.join(ROOT, "docs")
DATA = os.path.join(ROOT, "work", "_figbuild", "data")


def rd(name):
    with open(os.path.join(DOCS, name), encoding="utf-8") as fh:
        return list(csv.DictReader(fh, delimiter="\t"))


def wr(name, rows, fields=None):
    os.makedirs(DATA, exist_ok=True)
    fields = fields or list(rows[0])
    with open(os.path.join(DATA, name), "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, delimiter="\t",
                           lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    print("wrote %s (%d rows)" % (name, len(rows)))


def fnum(v):
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    return x if np.isfinite(x) else None


def ols_r2(x, y):
    """一元线性回归的 R² 与斜率；返回 (r2, slope, n)。"""
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    if len(x) < 3:
        return None, None, int(len(x))
    b, a = np.polyfit(x, y, 1)
    pred = a + b * x
    ss_res = float(((y - pred) ** 2).sum())
    ss_tot = float(((y - y.mean()) ** 2).sum())
    return (1.0 - ss_res / ss_tot if ss_tot > 0 else None), float(b), int(len(x))


def main():
    lopo = rd("d6_decision_rule_lopo.tsv")
    comp = {r["target"] + "|" + r["donor"] + "|" + r["trait_token"]: r
            for r in rd("d6_phenotype_comparability.tsv")}
    links = rd("d6_panel_links.tsv")
    fun = rd("d6_merge_funnel.tsv")

    # ---- 配对距离：Jaccard 由 panel_links 按 (a,b) 双向取 ----
    jac = {}
    for r in links:
        j = fnum(r["jaccard_markers"])
        if j is None:
            continue
        jac[(r["panel_a"], r["panel_b"])] = j
        jac[(r["panel_b"], r["panel_a"])] = j

    # ---- 每个单元补齐 abs_d / same_plat / jaccard / 是否过三道门 ----
    unit = []
    for r in lopo:
        key = r["target"] + "|" + r["donor"] + "|" + r["trait_token"]
        c = comp.get(key)
        if c is None:
            raise SystemExit("comparability 缺行: " + key)
        abs_d = fnum(c["abs_cohen_d"])
        same_plat = c["same_plat"] in ("1", "1.0", "True", "true")
        kp90 = fnum(r["kp90"])
        # 漏斗的定义（d6_recommendation_v2.py）：ph_ok = rule==R3 **且** |d| < PH_MAX。
        # 只判 |d| 会多放进 34 个"有同名列但共享个体太少"的单元（实测 220 vs 178）。
        ph_ok = (c["rule"] == "R3" and abs_d is not None and abs_d < 0.20)
        kp_ok = kp90 is not None and kp90 > 0.10
        unit.append(dict(
            target=r["target"], donor=r["donor"], trait=r["trait_token"],
            delta=fnum(r["delta"]), kp90=kp90, fst=fnum(r["fst"]),
            nei=fnum(r["nei"]), jaccard=jac.get((r["target"], r["donor"])),
            abs_d=abs_d, same_plat=same_plat, rule=c["rule"],
            passed=bool(ph_ok and same_plat and kp_ok), ph_ok=bool(ph_ok)))

    n_pass = sum(1 for u in unit if u["passed"])
    assert n_pass == int([r for r in fun if r["layer"].startswith("L3")][0]["n"]), \
        "重算的 178 与漏斗表不一致：%d" % n_pass

    # ---- S4a 四种距离的线性 R²（全 856 与过门 178 两套）----
    rows_a = []
    for m in ("kp90", "fst", "nei", "jaccard"):
        xa = [u[m] for u in unit]
        ya = [u["delta"] for u in unit]
        r2a, ba, na = ols_r2(xa, ya)
        sub = [u for u in unit if u["passed"]]
        r2s, bs, ns = ols_r2([u[m] for u in sub], [u["delta"] for u in sub])
        rows_a.append(dict(metric=m, r2_all=round(r2a, 4), n_all=na,
                           slope_all=round(ba, 4),
                           r2_passed=(None if r2s is None else round(r2s, 4)),
                           n_passed=ns,
                           slope_passed=(None if bs is None else round(bs, 4))))
    wr("figS4_a_distances.tsv", rows_a)

    # ---- S4b 漏斗：每层掉多少、为什么 ----
    rows_b = []
    REASON = {"L1": "phenotype not comparable (|d| >= 0.20 or no matched column)",
              "L2": "different marker platform",
              "L3": "kp90 <= 0.10"}
    prev = None
    for r in fun:
        n = int(r["n"])
        layer = r["layer"].split()[0]          # L0 / L1 / L2 / L3
        rows_b.append(dict(layer=layer, condition=r["layer"], n=n,
                           share_of_all=round(n / 856.0, 4),
                           dropped=(None if prev is None else prev - n),
                           dropped_reason=("" if prev is None
                                           else REASON.get(layer, "")),
                           median_delta_r=round(float(r["median"]), 4)))
        prev = n
    wr("figS4_b_funnel.tsv", rows_b)

    # 方向级：73 个 (target, donor)，各自含多少单元、最终是否过门
    d = {}
    for u in unit:
        k = (u["target"], u["donor"])
        e = d.setdefault(k, dict(target=u["target"], donor=u["donor"],
                                 n_units=0, n_passed=0))
        e["n_units"] += 1
        e["n_passed"] += int(u["passed"])
    rows_dir = sorted(d.values(), key=lambda e: -e["n_units"])
    assert len(rows_dir) == 73, len(rows_dir)
    assert sum(e["n_units"] for e in rows_dir) == 856
    wr("figS4_b_directions.tsv", rows_dir)
    n_dir_surv = sum(1 for e in rows_dir if e["n_passed"] > 0)

    # ---- S4c 表型可比性三分 + 与 L1 的嵌套 ----
    rows_c = []
    LAB = {"R3": "comparable (|d| < 0.20 also required)",
           "R3_too_few": "matched column, too few shared lines",
           "R4_not_comparable": "no matched column pair"}
    for rule in ("R3", "R3_too_few", "R4_not_comparable"):
        sel = [u for u in unit if u["rule"] == rule]
        rows_c.append(dict(rule=rule, label=LAB[rule], n=len(sel),
                           share_of_all=round(len(sel) / 856.0, 4),
                           n_passing_d=sum(1 for u in sel if u["ph_ok"]),
                           n_in_funnel=sum(1 for u in sel if u["passed"])))
    wr("figS4_c_comparability.tsv", rows_c)

    # ---- S4d L4 个案 ----
    pair = [r for r in links
            if {r["panel_a"], r["panel_b"]} == {"CIMMYT_130K", "CIMMYT_GCA1205"}][0]
    case = [u for u in unit if {u["target"], u["donor"]} ==
            {"CIMMYT_130K", "CIMMYT_GCA1205"}]
    assert len(case) == 14, len(case)
    deltas = [u["delta"] for u in case]
    rows_d = [dict(
        target="CIMMYT_GCA1205", donor="CIMMYT_130K",
        n_common_lines=int(pair["n_common_lines"]),
        n_common_markers=int(pair["n_common_markers"]),
        jaccard=round(float(pair["jaccard_markers"]), 4),
        nei=round(float(pair["nei_distance"]), 4),
        kp90=round(float(case[0]["kp90"]), 4),
        median_abs_d=round(float(np.median([u["abs_d"] for u in case])), 4),
        n_units=len(case),
        mean_delta_r=round(float(np.mean(deltas)), 4),
        median_delta_r=round(float(np.median(deltas)), 4),
        share_up=round(float(np.mean([x > 0 for x in deltas])), 4))]
    wr("figS4_d_case.tsv", rows_d)

    summary = dict(n_units=856, n_directions=73,
                   n_directions_with_a_surviving_unit=n_dir_surv,
                   funnel=[r["n"] for r in rows_b],
                   comparability={r["rule"]: r["n"] for r in rows_c},
                   r2={r["metric"]: r["r2_all"] for r in rows_a},
                   l4=rows_d[0])
    with open(os.path.join(DATA, "figS4_summary.json"), "w",
              encoding="utf-8") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=1)
    print(json.dumps(summary, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
