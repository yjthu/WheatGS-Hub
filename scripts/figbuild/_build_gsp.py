"""建 GS-ready 面板的权威表：gsready 目录名 -> 源面板名 -> 平台 / 装配 / 区域。

三套命名互不相同，不能靠字符串匹配：
  gsready 目录    T3_WDP / SC224 / OV-J1 / WW_AGRO_GWAS
  元数据 panel    T3_WorldwideDiversityPanel_9K / Sichuan224 / USDA_OverleyJagger ...
  current_genome_versions 用的是 gsready 名
"""
import os
import re
import pandas as pd

R = str(Path(__file__).resolve().parents[2])

# gsready 名 -> (源面板名, 类型)
MAP = {
    "Brazil_Panel": ("Brazil_Panel", "source"),
    "CIMMYT_130K": ("CIMMYT_130K", "source"),
    "CIMMYT_GBS24k": ("CIMMYT_GBS24k", "source"),
    "CIMMYT_GCA1205": ("CIMMYT_GCA1205", "source"),
    "CN_Landrace272": ("CN_Landrace272", "source"),
    "EU_TG344": ("EU_TG344", "source"),
    "GABI_35K": ("GABI_35K", "source"),
    "GABI_90K": ("GABI_90K", "source"),
    "GABI_TROST_135K": ("GABI_TROST_135K", "source"),
    "GDP_Durum": ("GDP_Durum_imp", "source"),
    "GP502_4K": ("GP502_4K", "source"),
    "GP502_90K": ("GP502_90K", "source"),
    "GP503_4K": ("GP503_4K", "source"),
    "IARI_35K": ("IARI_35K", "source"),
    "OV-J1": ("USDA_OverleyJagger", "renamed"),
    "OV-P1": ("USDA_Overley_parents", "renamed"),
    "Roseworthy_AGT": ("Roseworthy_AGT", "source"),
    "SC224": ("Sichuan224", "renamed"),
    "SC2": ("Sichuan2_flagleaf", "renamed"),
    "T3_NSGCwheat9K_4X": ("T3_NSGCwheat9K_4X", "source"),
    "T3_NSGCwheat9K_spring": ("T3_NSGCwheat9K_spring", "source"),
    "T3_NSGCwheat9K_winter_fac": ("T3_NSGCwheat9K_winter_fac", "source"),
    "T3_TCAP90K_CSRVAL14": ("T3_TCAP90K_CSRVAL14", "source"),
    "T3_TCAP90K_HWWAMP": ("T3_TCAP90K_HWWAMP", "source"),
    "T3_TCAP90K_HWWAMP_SRPN": ("T3_TCAP90K_HWWAMP_SRPN", "source"),
    "T3_TCAP90K_LeafRustPanel": ("T3_TCAP90K_LeafRustPanel", "source"),
    "T3_TCAP90K_NAMparents": ("T3_TCAP90K_NAMparents", "source"),
    "T3_TCAP90K_SWWpanel": ("T3_TCAP90K_SWWpanel", "source"),
    "T3_TCAP90K_SpringAM_panel": ("T3_TCAP90K_SpringAM_panel", "source"),
    "T3_TCAP90K_YQV14": ("T3_TCAP90K_YQV14", "source"),
    "T3_WDP": ("T3_WorldwideDiversityPanel_9K", "renamed"),
    "USDA_WW264": ("USDA_WW264", "source"),
    "WW_AGRO_GWAS": ("WW_Agronomic_GWAS", "renamed"),
    # BGLR benchmark 系列：各自独立，不是彼此的派生或子集
    #   Wheat599 = benchmark_gp/wheat.RData（Crossa 2010 的 CIMMYT 599 系）
    #   Wheat_1..6 = wheat_tl/Wheat_N.RData（连续两年一窗的 GY 试验序列，1,301x4,897）
    "Wheat599": ("Wheat599", "source"),
    "Wheat_1": ("Wheat_1", "source"), "Wheat_2": ("Wheat_2", "source"),
    "Wheat_3": ("Wheat_3", "source"), "Wheat_4": ("Wheat_4", "source"),
    "Wheat_5": ("Wheat_5", "source"), "Wheat_6": ("Wheat_6", "source"),
    "MERGED_WDP_plus_HWWAMP": ("T3_WDP + T3_TCAP90K_HWWAMP", "merged"),
    "MERGED_WDP_plus_SpringAM_panel": ("T3_WDP + T3_TCAP90K_SpringAM_panel", "merged"),
}

PLAT_RULES = [
    (r"820\s*K", "820K Axiom"), (r"660\s*K", "660K Axiom"),
    (r"135\s*K", "135K Axiom"), (r"55\s*K", "55K Axiom"),
    (r"35\s*K", "35K Axiom"), (r"4\s*K", "4K GBS"),
    (r"90\s*K", "iSelect 90K"), (r"9\s*K", "iSelect 9K"), (r"GBS", "GBS"),
    (r"120K|capture", "120K capture"),
    (r"35[,\.]?143|Breeder's Array", "35K Axiom"),
    (r"Axiom|iSelect", "Axiom (size unstated)"),
    (r"未声明|not stated|no assembly", "undeclared"),
]


def basis_tag(b):
    """把 current_genome_versions.basis 的长句压成短标签（依据类型，与装配名分开）。"""
    x = str(b or "").strip().lower()
    if not x:
        return "n/a"
    if x.startswith("inherited"):
        return "inherited"
    if "marker_index_placeholder" in x or "not_physical" in x:
        return "no physical position"
    if "coordinate_fit" in x or "measured_from_coordinates" in x:
        return "coordinate fit"
    if x.startswith("source_declared") or x.startswith("source_declaration"):
        return "source declared"
    if "shared ax-" in x:
        return "shared marker IDs"
    return "other"


def norm_platform(s, panel=""):
    s = str(s or "")
    if "90K/9K" in s or ("90K" in s and "9K" in s):
        # 源方未到芯片级，只按面板名标注：按面板名落到具体阵列
        if "90K" in panel:
            return "iSelect 90K"
        if "9K" in panel:
            return "iSelect 9K"
        return "iSelect 90K/9K"
    for pat, lab in PLAT_RULES:
        if re.search(pat, s, re.I):
            return lab
    return "undeclared"



import re as _re


def assembly_tag(gv, basis):
    """长段落 -> 短装配标签；取标签中最先出现的装配名（结论在句首）。"""
    g, b = str(gv).lower(), str(basis).lower()
    t = g + " " + b
    if "jagger" in t:
        return "Jagger"
    if "svevo" in t:
        return "Svevo v1"
    if "marker_index_placeholder" in b or "pseudo" in t or "not_physical" in b:
        return "pseudo"
    if any(k in t for k in ("no physical coordinates", "no coordinates are published",
                            "unassigned_no_coordinates", "assembly_unassigned")):
        return "none"
    m = _re.search(r"v2\.x|v2\.1|v2\.0|v1\.0", g)
    if not m:
        return "UNKNOWN"
    return {"v2.x": "v2.0", "v2.0": "v2.0", "v2.1": "v2.1", "v1.0": "v1.0"}[m.group(0)]


meta = pd.read_csv(f"{R}/docs/backup_geno_panel_meta_2026-11-04c.tsv", sep="\t", dtype=str)
mx = meta.set_index("panel")
cgv = pd.read_csv(f"{R}/docs/current_genome_versions.tsv", sep="\t", dtype=str)
cx = cgv.set_index("panel")
prov = pd.read_csv(f"{R}/work/_figbuild/data/panel_provenance.tsv", sep="\t", dtype=str)
px = prov.set_index("panel")

dirs = sorted(x for x in os.listdir(f"{R}/gsready") if os.path.isdir(f"{R}/gsready/{x}"))
rows, missing = [], []
for d in dirs:
    g = d[:-3] if d.endswith("_v1") else d
    if g not in MAP:
        missing.append(g)
        continue
    src, kind = MAP[g]
    m = mx.loc[src] if src in mx.index else None
    p = px.loc[src] if src in px.index else None
    # 派生/合并包继承父面板；Wheat599 系列的平台在源表里确实没有记录（不猜）
    WTL = {"Wheat599", "Wheat_1", "Wheat_2", "Wheat_3", "Wheat_4", "Wheat_5", "Wheat_6"}
    if kind == "merged":
        # 双亲一个 9K、一个 90K，合并集同时含两种阵列的标记
        plat = "iSelect 90K + 9K"
    elif g in WTL:
        plat = "not recorded"          # Wheat599 是 DArT；Wheat_1..6 是 4,897 个带 bp 的标记，芯片名未声明
    elif m is not None:
        plat = norm_platform(m.platform, g + " " + str(src))   # T3_WDP 的原名含 9K，gsready 名不含
    else:
        plat = "n/a"
    # 区域继承：Wheat599 是 Crossa 2010 全球小麦群体（CIMMYT 协调），合并包两侧都是美国
    if g in WTL:
        # Wheat599 是 CIMMYT/Crossa 2010；Wheat_1..6 的 BGLR 说明里没有写区域，沿用 CIMMYT 归属
        reg, inst = "Latin America", "CIMMYT (Crossa et al. 2010)"
    elif kind == "merged":
        reg, inst = "North America", "T3 panels"
    elif p is not None:
        # Global 保留为独立类别：T3_WDP（Worldwide Diversity Panel）由 USDA-ARS/T3 托管，
        # 但材料本身是全球多样性集合，折进 North America 会把来源讲错。
        reg = p.region
        inst = p.institution
    else:
        reg, inst = "unreported", "not stated"
    rows.append(dict(
        gsready=g, source_panel=src, kind=kind,
        platform=plat,
        platform_raw=(m.platform if m is not None else ""),
        genome=(assembly_tag(cx.loc[g].genome_version_current, cx.loc[g].basis)
                if g in cx.index else "n/a"),
        genome_basis=(basis_tag(cx.loc[g].basis) if g in cx.index else "n/a"),
        assembly_long=(cx.loc[g].genome_version_current if g in cx.index else ""),
        region=reg,
        institution=inst,
        n_samples=(m.n_samples if m is not None else ""),
        n_lines=(sum(1 for _ in open(os.path.join(R, "gsready", d, "sample_order.txt"),
                                     encoding="utf-8"))
                 if os.path.exists(os.path.join(R, "gsready", d, "sample_order.txt")) else ""),
        composition=("merged by us" if kind == "merged" else "as published"),
        n_markers=(m.n_markers if m is not None else ""),
        source_doi=(m.source_doi if m is not None else ""),
    ))
if missing:
    raise SystemExit("gsready 目录未映射：%s" % missing)

out = pd.DataFrame(rows)
out.to_csv(f"{R}/work/_figbuild/data/gsready_panels.tsv", sep="\t", index=False,
           encoding="utf-8")
print("rows", len(out))
print("\n--- kind ---")
print(out.kind.value_counts().to_dict())
print("\n--- platform (normalised) ---")
print(out.platform.value_counts().to_dict())
print("\n--- platform raw values that fell through ---")
bad = out[out.platform == "undeclared"]
for _, r in bad.iterrows():
    print("   %-24s %s" % (r.gsready, str(r.platform_raw)[:80]))
print("\n--- region (GS-ready only) ---")
print(out.region.value_counts().to_dict())
print("\n--- assembly label ---")
print(out.genome.value_counts().to_dict())
print("\nwrote work/_figbuild/data/gsready_panels.tsv")
