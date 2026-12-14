# -*- coding: utf-8 -*-
"""Data layer for Fig. S1 -- what the library contains, and where it comes from.

Four tables, one per panel:

    figS1_a_points.tsv    every trial, one row each (the map)
    figS1_b_packs.tsv     the 42 delivered packs: lines, markers, tier, region
    figS1_c_sites.tsv     trials grouped by distinct coordinate (site reuse)
    (platform grouping is a column of the packs table, used by panel d)

Provider region is deliberately absent: Fig. 1b already plots it from this same
table (source region, 42 packs), so a supplement panel would redraw it.

Two denominators are deliberately kept apart and must not be mixed:

    trials  9,143 rows of docs/t3_env.tsv -- where a trial was sown
    packs   42 delivered archives       -- what a user actually downloads

Provider region is not tabulated here: Fig. 1b plots it from the same table, and
the per-pack (21/11/4/4/1/1) versus per-source-panel (25/4/4/5/3/1/1) trap is
documented in docs/supplementary_plan.md instead.
"""
import csv
import json
import os
from collections import Counter, defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DOCS = os.path.join(ROOT, "docs")
DATA = os.path.join(ROOT, "work/_figbuild/data")
SITE_BINS = [(1, 1, "1"), (2, 4, "2\u20134"), (5, 19, "5\u201319"),
             (20, 99, "20\u201399"), (100, 999, "\u2265100")]


def rd(path):
    with open(path, encoding="utf-8") as fh:
        return list(csv.DictReader(fh, delimiter="\t"))


def core_markers(panel):
    """Rows of gs_core/markers_gs_core.tsv -- the marker set the models actually see.

    Returns None when the pack has no core genotype matrix (HWWAMP_SRPN,
    NAMparents): those two get NA rather than a made-up count.
    """
    for d in (panel, panel + "_v1"):
        f = os.path.join(ROOT, "gsready", d, "gs_core", "markers_gs_core.tsv")
        if os.path.exists(f):
            with open(f, encoding="utf-8") as fh:
                return sum(1 for _ in fh) - 1
    return None


def w(name, rows, cols):
    p = os.path.join(DATA, name)
    with open(p, "w", encoding="utf-8", newline="") as fh:
        wr = csv.writer(fh, delimiter="\t", lineterminator="\n")
        wr.writerow(cols)
        for r in rows:
            wr.writerow([r[c] for c in cols])
    return len(rows)


def main():
    env = rd(os.path.join(DOCS, "t3_env.tsv"))
    packs = rd(os.path.join(DATA, "gsready_panels.tsv"))
    tiers = {r["panel"]: r for r in rd(os.path.join(DOCS, "panel_quality_tiers.tsv"))}
    with_model = {r["panel"] for r in rd(os.path.join(ROOT, "models/index.tsv"))}

    # ---- a: one row per trial, so the map draws one circle per trial --------
    # ⚠️ t3_env.tsv 里 44 行美国试验的经度写成了正数：+111.774 / 43.632（爱达荷）、
    # +110.504 / 47.937（蒙大拿）。这些点在原样作图时落到内蒙古，所以这里把美国行的
    # 正经度翻回负值，并把翻转行数写进表（lon_fixed）与断言。**源表不改**。
    rows_a = []
    for r in env:
        lon = float(r["longitude"])
        fixed = 1 if (r["country"] == "USA" and lon > 0) else 0
        rows_a.append(dict(lon="%.3f" % (-lon if fixed else lon),
                           lat="%.3f" % float(r["latitude"]),
                           usa="1" if r["country"] == "USA" else "0",
                           country=r["country"].strip() or "NA",
                           lon_fixed=fixed))
    n_fixed = sum(r["lon_fixed"] for r in rows_a)
    assert n_fixed == 44, n_fixed
    assert all(r["country"] == "USA" for r in rows_a if r["lon_fixed"])
    # 翻正后：美国经度必须回到西半球，全球最东点应是埃塞俄比亚 39E
    assert max(float(r["lon"]) for r in rows_a if r["usa"] == "1") < -70
    assert max(float(r["lon"]) for r in rows_a) == 39.0
    assert min(float(r["lon"]) for r in rows_a) == -123.2

    # ---- b: the 42 packs ----------------------------------------------------
    # gsready_panels.n_markers is unusable: nine packs are blank there and
    # HWWAMP_SRPN / NAMparents both carry the same 2,889,790 copied from elsewhere.
    # The modelling set (markers_gs_core.tsv rows) is one definition for all 42.
    # 平台名里的"未记录"有两种写法（not recorded / undeclared），合并成一组；
    # "iSelect 90K + 9K" 去掉空格，避免图上标签过长。
    PLAT_ALIAS = {"not recorded": "not stated", "undeclared": "not stated",
                  "iSelect 90K + 9K": "iSelect 90K+9K"}
    rows_b = []
    for r in packs:
        t = tiers.get(r["gsready"], {})
        n = core_markers(r["gsready"])
        rows_b.append(dict(
            panel=r["gsready"], region=r["region"], tier=t.get("tier", "NA"),
            platform=PLAT_ALIAS.get(r["platform"], r["platform"]),
            n_lines=int(float(r["n_lines"])),
            n_markers="NA" if n is None else n,
            has_model="1" if r["gsready"] in with_model else "0"))
    rows_b.sort(key=lambda d: -1 if d["n_markers"] == "NA" else -d["n_markers"])

    # ---- c: site reuse ------------------------------------------------------
    # 站点去重必须用改正后的经度，否则同一个爱达荷站点会被当成内蒙古的一个站点
    site = Counter((r["lat"], r["lon"]) for r in rows_a)
    val = sorted(site.values(), reverse=True)
    rows_c = [dict(bin=lab, n_sites=sum(1 for x in val if lo <= x <= hi),
                   n_trials=sum(x for x in val if lo <= x <= hi))
              for lo, hi, lab in SITE_BINS]

    # ---- assertions: everything the figure or the caption prints -----------
    n_all = len(env)
    n_usa = sum(1 for r in env if r["country"] == "USA")
    n_blank = sum(1 for r in env if not r["country"].strip())
    assert n_all == 9143, n_all
    assert n_usa == 8976, n_usa
    assert n_blank == 26, n_blank
    assert n_all - n_usa == 167, n_all - n_usa
    assert len(packs) == 42, len(packs)
    assert len(site) == 420, len(site)
    half, cum = None, 0
    for i, x in enumerate(val, 1):
        cum += x
        if half is None and cum >= 0.5 * n_all:
            half = i
    assert half == 49, half
    assert sum(x["n_sites"] for x in rows_c) == 420
    assert sum(x["n_trials"] for x in rows_c) == n_all
    assert [x["bin"] for x in rows_c] == ["1", "2\u20134", "5\u201319",
                                          "20\u201399", "\u2265100"]
    assert [x["n_sites"] for x in rows_c] == [57, 99, 125, 124, 15]
    assert sum(1 for r in rows_b if r["has_model"] == "1") == 31
    assert sorted({r["tier"] for r in rows_b}) == ["A", "B", "C", "R"]
    assert sum(1 for r in rows_b if r["tier"] == "A") == 29
    assert sum(1 for r in rows_b if r["tier"] == "R") == 2
    na = [r["panel"] for r in rows_b if r["n_markers"] == "NA"]
    assert sorted(na) == ["T3_TCAP90K_HWWAMP_SRPN", "T3_TCAP90K_NAMparents"], na
    assert len([r for r in rows_b if r["n_markers"] != "NA"]) == 40
    plat = Counter(r["platform"] for r in rows_b)
    assert len(plat) == 12, len(plat)
    assert plat["iSelect 90K"] == 13 and plat["not stated"] == 9, plat
    assert plat["GBS"] == 5 and plat["iSelect 9K"] == 4, plat
    band = [r for r in rows_b if r["n_markers"] != "NA"
            and 4900 <= int(r["n_markers"]) <= 5300]
    assert len(band) == 7, len(band)

    n = {}
    n["a"] = w("figS1_a_points.tsv", rows_a,
               ["lon", "lat", "usa", "country", "lon_fixed"])
    n["b"] = w("figS1_b_packs.tsv", rows_b,
               ["panel", "region", "tier", "platform", "n_lines", "n_markers",
                "has_model"])
    n["c"] = w("figS1_c_sites.tsv", rows_c, ["bin", "n_sites", "n_trials"])

    summary = dict(trials=n_all, usa=n_usa, outside=n_all - n_usa,
                   platforms=dict(plat), band_4900_5300=len(band),
                   lon_fixed=n_fixed,
                   blank_country=n_blank, sites=len(site),
                   sites_for_half=half, packs=len(packs), with_model=31, rows=n)
    with open(os.path.join(DATA, "figS1_summary.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=1, sort_keys=True)
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
