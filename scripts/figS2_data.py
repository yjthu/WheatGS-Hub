# -*- coding: utf-8 -*-
"""Data layer for Fig. S2 -- how complex the phenotype side is.

Three tables, all derived from curated metadata (no re-reading of raw phenotype
files yet; the quantile band, if it survives review, gets its own script):

    figS2_a_categories.tsv   category -> number of curated columns
    figS2_b_valuelevels.tsv  panel x value_level -> number of curated columns
    figS2_c_traits.tsv       one row per CO trait: n_obs, n_study, n_mat_env

Coverage caveat that must travel with the figure: the type metadata
(category + value_level) exists for 12 of the 31 phenotype-bearing panels.
"""
import csv
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DOCS = os.path.join(ROOT, "docs")
OUT = os.path.join(ROOT, "work/_figbuild/data")

CAT_ORDER = ["病害", "农艺形态", "产量及构成", "物候发育", "品质加工", "试验元数据", "矿质营养"]
CAT_EN = {"病害": "disease", "农艺形态": "agronomy / morphology",
          "产量及构成": "yield and components", "物候发育": "phenology",
          "品质加工": "quality", "试验元数据": "trial metadata",
          "矿质营养": "mineral nutrition"}
VL_ORDER = ["env_mean", "BLUE", "raw_replicate", "BLUP", "mean_of_replicates",
            "metadata", "raw_plot"]


def rd(path):
    with open(path, encoding="utf-8") as fh:
        return list(csv.DictReader(fh, delimiter="\t"))


def write(path, cols, rows):
    with open(path, "w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh, delimiter="\t", lineterminator="\n")
        w.writerow(cols)
        for r in rows:
            w.writerow([r.get(c, "") for c in cols])


def main():
    dic = rd(os.path.join(DOCS, "panel_phenotype_dictionary.tsv"))
    dic = [r for r in dic if (r.get("category") or "").strip()]

    # a: category totals
    cat = {}
    for r in dic:
        cat[r["category"]] = cat.get(r["category"], 0) + 1
    rows_a = [dict(category=c, category_en=CAT_EN.get(c, c), n_columns=cat[c])
              for c in CAT_ORDER if c in cat]
    rows_a.sort(key=lambda r: -r["n_columns"])

    # b: panel x value_level
    order = CAT_ORDER
    pv = {}
    for r in dic:
        pv.setdefault(r["panel"], {}).setdefault(r["value_level"], 0)
        pv[r["panel"]][r["value_level"]] += 1
    rows_b = []
    for p in sorted(pv, key=lambda k: (-sum(pv[k].values()), k)):
        for vl in VL_ORDER:
            if vl in pv[p]:
                rows_b.append(dict(panel=p, value_level=vl, n_columns=pv[p][vl]))
    # 排序键沿用面板总数列

    # c: per-trait scale
    qc = rd(os.path.join(DOCS, "qc_trait_summary.tsv"))
    rows_c = []
    for r in qc:
        rows_c.append(dict(
            co_id=r["co_id"], trait_label=r["trait_label"], unit=r["unit"],
            n_obs=r["n_obs"], n_material=r["n_material"], n_study=r["n_study"],
            n_mat_env=r["n_mat_env"], n_missing=r["n_missing"],
            n_zero=r["n_zero"], n_negative=r["n_negative"], flags=r["flags"]))
    rows_c.sort(key=lambda r: -float(r["n_obs"]))

    write(os.path.join(OUT, "figS2_a_categories.tsv"),
          ["category", "category_en", "n_columns"], rows_a)
    write(os.path.join(OUT, "figS2_b_valuelevels.tsv"),
          ["panel", "value_level", "n_columns"], rows_b)
    write(os.path.join(OUT, "figS2_c_traits.tsv"),
          ["co_id", "trait_label", "unit", "n_obs", "n_material", "n_study",
           "n_mat_env", "n_missing", "n_zero", "n_negative", "flags"], rows_c)

    nobs = sorted(float(r["n_obs"]) for r in rows_c)
    summary = dict(
        curated_columns=len(dic),
        curated_panels=len({r["panel"] for r in dic}),
        categories={c: cat[c] for c in CAT_ORDER if c in cat},
        value_levels={v: sum(pv[p].get(v, 0) for p in pv) for v in VL_ORDER},
        traits=len(rows_c),
        n_obs_min=int(nobs[0]), n_obs_median=int(nobs[len(nobs) // 2]),
        n_obs_max=int(nobs[-1]),
        traits_below_100=sum(1 for v in nobs if v < 100),
        single_study_traits=sum(1 for r in rows_c if r["n_study"] == "1"),
    )
    with open(os.path.join(OUT, "figS2_summary.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=2)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
