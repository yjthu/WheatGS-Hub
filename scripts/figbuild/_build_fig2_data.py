"""把 42 个包的质控统计聚合成两张表，供 Fig 2 面板 b/d/f 使用。

输出（在 work/_figbuild/data/ 下）：
  fig2_panel_qc.tsv   —— 每包一行：规模、MAF、缺失、杂合度、编码域、插补、可用列
  fig2_maf_hist.tsv   —— 每包一行 × 20 个 MAF 分箱（0–0.5，宽 0.025）的标记占比

口径说明：
- marker_maf / marker_missing / sample_missing / sample_het 来自各包 `_audit_stats.npz`（交付后的值）
- 编码域来自 `docs/d6_allele_coding.tsv`（min_code / max_code）
- 可用列来自各包 `pheno_column_flags.tsv` 的 status 计数
"""
import csv
import os
from collections import Counter

import numpy as np

R = str(Path(__file__).resolve().parents[2])
OUT = os.path.join(R, "work/_figbuild/data")
NBIN = 20
EDGES = np.linspace(0.0, 0.5, NBIN + 1)


def fnum(x):
    try:
        return float(x)
    except Exception:
        return None


def read(path, **kw):
    with open(path, encoding="utf-8") as fh:
        return list(csv.DictReader(fh, delimiter="\t", **kw))


def main():
    gsp = read(os.path.join(R, "work/_figbuild/data/gsready_panels.tsv"))
    tiers = {r["panel"]: r for r in read(os.path.join(R, "docs/panel_quality_tiers.tsv"))}
    def line_count(path):
        """流式数行，避开 2.89M 行的大文件。"""
        n = 0
        with open(path, "rb") as fh:
            for _ in fh:
                n += 1
        return n

    def domain(panel):
        """gs_core 的真实取值域（抽样 2000 行即可）。

        2026-11-17 起交付矩阵是 float32 且缺失码为 NaN（旧 int8 名字已移入
        backup/renamed_20261117/），所以这里必须先排除 NaN 再取唯一值；
        −1 仍然是真实编码（"无调用"，14 个面板含它），不能当缺失删掉。
        """
        base = os.path.join(R, "gsready", panel + "_v1/gs_core")
        p = None
        for cand in ("geno_core_f32.npy", "geno_core_int8.npy"):
            q = os.path.join(base, cand)
            if os.path.exists(q):
                p = q
                break
        if p is None:
            return ""
        a = np.load(p, mmap_mode="r")
        step = max(1, a.shape[0] // 2000)
        sub = np.asarray(a[::step], dtype=float)
        sub = sub[np.isfinite(sub)]
        if not sub.size:
            return ""
        vals = sorted({int(v) for v in np.unique(sub) if int(v) > -9})
        return ",".join(str(v) for v in vals)

    rows, hists = [], []
    for g in gsp:
        p = g["gsready"]
        zp = os.path.join(R, "gsready", p + "_v1/_audit_stats.npz")
        maf = miss_m = smiss = shet = np.array([])
        if os.path.exists(zp):
            z = np.load(zp, allow_pickle=True)
            maf = np.asarray(z["marker_maf"], float)
            miss_m = np.asarray(z["marker_missing"], float)
            smiss = np.asarray(z["sample_missing"], float)
            shet = np.asarray(z["sample_het"], float)
        maf = maf[np.isfinite(maf)]
        hist = np.histogram(maf, bins=EDGES)[0]
        frac = hist / hist.sum() if hist.sum() else np.zeros(NBIN)
        hists.append([p] + ["%.4f" % v for v in frac])

        # 表型列状态
        cf = os.path.join(R, "gsready", p + "_v1/pheno_column_flags.tsv")
        st = Counter()
        if os.path.exists(cf):
            for r in read(cf):
                st[r.get("status", "?")] += 1
        t = tiers.get(p, {})
        rows.append(dict(
            panel=p,
            tier=t.get("tier", "?"),
            n_lines=g.get("n_lines", ""),
            n_markers=(line_count(os.path.join(R, "gsready", p + "_v1/marker_coords.tsv")) - 1
                       if os.path.exists(os.path.join(R, "gsready", p + "_v1/marker_coords.tsv")) else ""),
            maf_med="%.4f" % float(np.median(maf)) if maf.size else "",
            maf_gt05="%.4f" % float((maf > 0.05).mean()) if maf.size else "",
            miss_marker_med="%.5f" % float(np.median(miss_m)) if miss_m.size else "",
            miss_sample_med="%.5f" % float(np.median(smiss)) if smiss.size else "",
            het_med="%.4f" % float(np.median(shet)) if shet.size else "",
            het_p05="%.4f" % float(np.percentile(shet, 5)) if shet.size else "",
            het_p95="%.4f" % float(np.percentile(shet, 95)) if shet.size else "",
            coding=domain(p),
            imp_share=t.get("imputation_share", ""),
            exact=t.get("exact_match", ""),
            usable_cols=st.get("usable", 0),
            sparse_cols=st.get("too_sparse", 0),
            single_cols=st.get("single_obs", 0),
            const_cols=st.get("constant", 0),
            total_cols=sum(st.values()),
        ))

    os.makedirs(OUT, exist_ok=True)
    keys = list(rows[0].keys())
    with open(os.path.join(OUT, "fig2_panel_qc.tsv"), "w", encoding="utf-8") as fh:
        fh.write("\t".join(keys) + "\n")
        for r in rows:
            fh.write("\t".join(str(r[k]) for k in keys) + "\n")
    with open(os.path.join(OUT, "fig2_maf_hist.tsv"), "w", encoding="utf-8") as fh:
        fh.write("panel\t" + "\t".join("b%d" % i for i in range(NBIN)) + "\n")
        for h in hists:
            fh.write("\t".join(h) + "\n")

    uc = sum(r["usable_cols"] for r in rows)
    tc = sum(r["total_cols"] for r in rows)
    print("wrote %d panels | usable %d / %d = %.1f%%" % (len(rows), uc, tc, 100 * uc / tc))
    print("coding domains:", Counter(r["coding"] for r in rows).most_common())
    print("median maf_gt05: %.3f | panels with imp_share>0: %d" % (
        float(np.median([float(r["maf_gt05"]) for r in rows if r["maf_gt05"]])),
        sum(1 for r in rows if fnum(r["imp_share"]) and fnum(r["imp_share"]) > 0)))


if __name__ == "__main__":
    main()
