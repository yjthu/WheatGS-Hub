"""Fig 1：三条带（学术版）。

风格要点（与 Fig 2-6 一致，不做 dashboard）：
- 面板标签用 figstyle.panel_letter 的小写字母，无黑底方块
- 不用圆角卡片；带与带之间只用一条 0.4 pt 细线分隔
- 数字左对齐成网格，不居中做"英雄数字"

版面：总高 176 mm（原 232 mm）。三条带 a/b/c = 36 / 93 / 44 mm，
b 的格子高 42 mm、两行间距 4 mm；c 去掉原底部 26 mm 空档。
"""
import argparse
import csv
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import PathPatch, Polygon, Rectangle
from matplotlib.transforms import Affine2D

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import figstyle as S
import icons
import basemap_conus as BM

W, H = 180.0, 192.0
Y0 = 16.0      # 视窗下沿；设计纵向范围固定 160 单位，物理高度 192 mm = 1.2 倍纵向拉伸
INK, MUTE, FAINT = "#12283f", "#5a6672", "#9aa7b3"
ICON_C, RULE = "#bcc6cf", "#dfe4ea"
ACC, AMBER = "#1b3f66", "#c8873f"
ENTRY_COLS = ["#1b3f66", "#5b87ab", "#9dc0b2", "#d9c6a4", "#b0b6bc"]


def read_tsv(p):
    with open(p, encoding="utf-8") as fh:
        rows = list(csv.reader(fh, delimiter="\t"))
    return rows[0], rows[1:]


def fnum(x):
    try:
        return float(str(x).replace(",", ""))
    except Exception:
        return None


VSTRETCH = 192.0 / 160.0        # 纵轴把 160 个数据单位画成 192 mm，图标要按 1/1.2 压回去


def icon(ax, name, cx, cy, size, color=ICON_C, lw_u=0.75):
    s = size / 24.0
    sy = s / VSTRETCH            # 纵向补偿，否则 24x24 的图标在纸上被拉高 20%
    lw = lw_u * (size / 25.4 * 72 / 24.0)
    for p in icons.paths(name):
        ax.add_patch(PathPatch(
            p.transformed(Affine2D().scale(s, sy).translate(cx - size / 2,
                                                            cy - 12 * sy)),
            facecolor="none", edgecolor=color, lw=lw, capstyle="round",
            joinstyle="round", transform=ax.transData, zorder=3))


def rule(ax, y, x0=2.0, x1=178.0):
    ax.plot([x0, x1], [y, y], color=RULE, lw=0.5, zorder=2)


FLOOR = 6.0


def F(v):
    """统一字号：设计稿里的 3–10 pt 正文按 (v−3)×0.60 + 5.8 抬上来。

    v3.4→6.0、v3.9→6.3、v4.6→6.8、v5.4→7.2、v6.6→8.0；大于 10 pt 的主数字
    （A 带的 "27"）保持原样，避免把强调数字压小。下限 5.8 是 2026-11-23 从 5.0 抬起：
    5 pt 字在 400 dpi 下只有 1.8 mm 字高，打印出来偏小。
    """
    if v >= 10:
        return v
    return round(max(FLOOR, FLOOR + (v - 3.0) * 0.60), 2)


def band_head(ax, y_top, letter, title):
    S.remember(letter, title)
    letter = letter.upper()
    ax.text(2.0, y_top, letter, fontsize=S.FS["panel"], fontweight="bold", color="black",
            va="top", ha="left", zorder=20)
    # 带标题不得大过面板字母（Fig4/5/6 都是"字母 > 标题"）；6.0 的字号下限会把
    # F(6.6) 推到 8.16，压住 8.0 的字母，故在此封顶
    ax.text(8.0, y_top, title, fontsize=min(F(6.6), S.FS["panel"] - 0.2), color=INK,
            va="top", ha="left", fontweight="bold", zorder=20)


def bars(ax, items, xlim, fmt="%d", hi=None, fs_lab=4.8, colors=None):
    n = len(items)
    for i, (lab, v) in enumerate(items):
        yy = n - i
        if colors is not None:
            c = colors[i % len(colors)]
        else:
            c = ACC if (hi is None or lab in hi) else "#cdd5dd"
        ax.barh(yy, v, height=0.74, color=c, edgecolor="none", zorder=3)
        ax.text(v + xlim * 0.02, yy, fmt % v, fontsize=F(4.6), color=MUTE, va="center",
                zorder=4)
    ax.set_xlim(0, xlim)
    ax.set_ylim(0.4, n + 0.6)
    ax.set_yticks([n - i for i in range(n)])
    ax.set_yticklabels([lab for lab, _ in items], fontsize=F(fs_lab))
    ax.tick_params(axis="y", length=0, pad=2.0)
    ax.set_xticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)


def load(root):
    d = {}
    h, r = read_tsv(os.path.join(root, "work/_figbuild/data/gsready_panels.tsv"))
    ix = {c: i for i, c in enumerate(h)}
    d["gs"] = [dict(name=x[ix["gsready"]], region=x[ix["region"]],
                    platform=x[ix["platform"]], genome=x[ix["genome"]],
                    kind=x[ix["kind"]], comp=x[ix["composition"]],
                    nl=fnum(x[ix["n_lines"]]), ns=fnum(x[ix["n_samples"]]))
               for x in r]
    h, r = read_tsv(os.path.join(root, "docs/trait_dictionary_v2.tsv"))
    ix = {c: i for i, c in enumerate(h)}
    EN = {"病害": "Disease", "农艺形态": "Agronomic morphology",
          "遥感生理": "Remote-sensing physiology", "品质加工": "Quality and processing",
          "产量及构成": "Yield and components", "虫害及动物伤害": "Pest and animal damage",
          "矿质营养": "Mineral nutrition", "物候发育": "Phenology and development",
          "试验元数据": "Trial metadata"}
    cat = {}
    co = set()
    for x in r:
        raw = (x[ix["trait_category"]] or "").strip()
        k = EN.get(raw, raw or "(none)")
        cat[k] = cat.get(k, 0) + 1
        if (x[ix["co_id"]] or "").strip():
            co.add(x[ix["co_id"]].strip())
    d["trait_cat"] = sorted(cat.items(), key=lambda z: -z[1])
    d["n_co"] = len(co)
    h, r = read_tsv(os.path.join(root, "docs/t3_env.tsv"))
    ix = {c: i for i, c in enumerate(h)}
    yr, ob, la, lo, cty = [], [], [], [], []
    n_flip = 0
    for x in r:
        y, o = fnum(x[ix["year"]]), fnum(x[ix["n_obs"]])
        a, b = fnum(x[ix["latitude"]]), fnum(x[ix["longitude"]])
        c = (x[ix["country"]] or "").strip()
        if y is not None and o is not None:
            yr.append(int(y)); ob.append(o)
        if a is not None and b is not None:
            # 与 figS1_data.py 同一条规则：t3_env.tsv 有 44 行美国试验的经度写成正数
            # （爱达荷 +111.774 / 43.632、蒙大拿 +110.504 / 47.937）。原样作图时它们落到
            # 内蒙古、又被窗口筛掉，窗内站点数因此少 2。这里翻回负值；**源表不改**。
            if c == "USA" and b > 0:
                b = -b
                n_flip += 1
            la.append(a); lo.append(b)
        if c:
            cty.append(c)
    assert n_flip == 44, n_flip      # 源表若再增删这类行，这里先炸，别悄悄少画点
    d["env_year"] = (np.array(yr), np.array(ob))
    d["env_pos"] = (np.array(la), np.array(lo))
    d["env_country"] = cty        # 地图角标的国家占比由它算，不再写死
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--png-dpi", type=int, default=400)
    ap.add_argument("--index", default=None,
                    help="model-artifact table describing the library; default is the "
                         "candidate library (docs/platform_tables_next/model_artifact.tsv) "
                         "when present, else models/index.tsv")
    a = ap.parse_args()
    root, out = a.root, a.out or os.path.join(a.root, "work/_figbuild/out")
    os.makedirs(out, exist_ok=True)
    S.apply_style()
    d = load(root)

    fig = plt.figure(figsize=(W * S.MM, H * S.MM), dpi=300)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W); ax.set_ylim(Y0, Y0 + 160.0); ax.set_axis_off()

    def fy(y, h):           # 设计坐标 -> figure 分数（纵向按 160 单位算，故有 1.2 倍拉伸）
        return (y - Y0) / 160.0, h / 160.0

    # ================= a  data resources =================
    band_head(ax, 172.5, "a", "Data resources")
    rule(ax, 170.0)
    # 左：raw。整块自 2026-11-23 起右移 5 mm：原来图标压在画布左沿（6.4 mm），
    # 而右侧留了 30 mm 空档；右移后左留白 11.4、右留白约 18，视觉重心回到中间。
    AX = 5.0
    icon(ax, "database", 6.4 + AX, 158.5, 9.2)
    icon(ax, "wheat", 16.2 + AX, 158.5, 8.0)
    ax.text(21.4 + AX, 161.5, "27", fontsize=F(14.0), color=ACC, fontweight="bold",
            va="center")
    ax.text(21.4 + AX, 154.8, "public datasets", fontsize=F(5.0), color=MUTE, va="center")
    ax.text(21.4 + AX, 151.2, "genotypes and phenotypes,\nas distributed by providers",
            fontsize=F(4.3), color=MUTE, va="top", linespacing=1.4)
    # 箭头
    ax.annotate("", xy=(52.0 + AX, 158.5), xytext=(45.5 + AX, 158.5),
                arrowprops=dict(arrowstyle="-|>", lw=0.7, color=FAINT, shrinkA=0,
                                shrinkB=0))
    # 标注放箭头上方：字号抬起后，两行标注的下沿会压到 "genotypes and phenotypes," 的首行
    ax.text(48.7 + AX, 159.8, "harmonise,\nQC and impute", fontsize=F(4.2), color=MUTE,
            ha="center", va="bottom", linespacing=1.35)
    ax.plot([57.0 + AX, 57.0 + AX], [143.5, 168.5], color=RULE, lw=0.5)
    # 右：GS-ready 全指标（两列网格）
    ax.text(60.0 + AX, 167.5, "GS-ready library", fontsize=F(5.4), color=INK,
            fontweight="bold", va="center")
    # 模型层的四个数从工件表算出来，不再手写：库一换，图自己跟着走。
    # 2026-11-24 候选库（240 件 DNNGP 重训）把 1,797 变成 1,772。
    idx = a.index or os.path.join(root, "models_candidate_20261126/index.tsv")
    if not os.path.exists(idx):
        idx = os.path.join(root, "docs/platform_tables_next/model_artifact.tsv")
    if not os.path.exists(idx):
        idx = os.path.join(root, "models/index.tsv")
    _h, art = read_tsv(idx)
    _ix = {c: i for i, c in enumerate(_h)}
    _pk = "panel_id" if "panel_id" in _ix else "panel"
    _tk = "trait_id" if "trait_id" in _ix else "trait"
    # AWN and Awn are the same trait spelled differently by two providers; the
    # catalogue canonicalises to the upper-case form, so the count follows.
    _trait = [x[_ix[_tk]].strip().upper() for x in art]
    n_mod = len(art)
    n_pan = len({x[_ix[_pk]] for x in art})
    n_tra = len(set(_trait))
    n_pair = len({(x[_ix[_pk]], t) for x, t in zip(art, _trait)})
    n_alg = len({x[_ix["model"]] for x in art})
    # 左列＝库里有什么（集合层），右列＝模型层；两列各 5 / 4 项，语义分组而非凑数
    GRID = [("42", "panels"), ("51,954", "panel material entries"),
            ("10", "genotyping platforms"), ("5", "reference assemblies"),
            ("9,143", "field trials"),
            ("31", "panels with a model"), ("{:,}".format(n_tra), "traits with a model"),
            ("{:,}".format(n_pair), "panel\u2013trait pairs"), ("{:,}".format(n_mod), "prebuilt models"),
            ("{:,}".format(n_alg), "algorithms")]
    for k, (num, lab) in enumerate(GRID):
        cx = 60.0 + AX + (k // 5) * 58.0
        cy = 163.6 - (k % 5) * 4.4
        ax.text(cx, cy, num, fontsize=F(7.0), color=INK, fontweight="bold", va="center")
        ax.text(cx + 13.0, cy, lab, fontsize=F(4.6), color=MUTE, va="center")
    # 漏斗说明（215,697 源样本 -> 51,954 交付行）写在图注文档里，图上不占位

    # ================= b  composition =================
    band_head(ax, 138.5, "b", "Composition of the GS-ready library")
    rule(ax, 136.0)
    # 六格：2 行 x 3 列（格高 42 mm，行间距 4 mm）
    CW, CH = 54.0, 42.0
    XS = [4.0, 62.0, 120.0]
    YS = [92.0, 48.0]
    LBL = 21.0          # 标签区宽
    def sub(i, j):
        x, y = XS[j], YS[i]
        b, h = fy(y, CH - 6.0)
        return fig.add_axes([(x + LBL) / W, b, (CW - LBL) / W, h])
    def stitle(x, y, txt):
        ax.text(x, y + CH - 2.0, txt, fontsize=F(5.2), color=INK, va="top", fontweight="bold")

    reg = {}
    for g in d["gs"]:
        reg[g["region"]] = reg.get(g["region"], 0) + 1
    ax1 = sub(0, 0)
    bars(ax1, sorted(reg.items(), key=lambda z: -z[1]),
         max(reg.values()) * 1.55, "%d", hi={"North America"}, fs_lab=4.7)
    stitle(XS[0], YS[0], "source region")

    PL = {"not recorded": "not stated", "undeclared": "not stated"}
    plat = {}
    for g in d["gs"]:
        k = PL.get(g["platform"], g["platform"])
        plat[k] = plat.get(k, 0) + 1
    ax2 = sub(0, 1)
    bars(ax2, sorted(plat.items(), key=lambda z: -z[1]),
         max(plat.values()) * 1.35, "%d", hi={"iSelect 90K"}, fs_lab=4.5)
    stitle(XS[1], YS[0], "genotyping platform")

    tc = d["trait_cat"]
    ax3 = sub(0, 2)
    bars(ax3, tc, max(v for _, v in tc) * 1.9, "%d", hi={tc[0][0]}, fs_lab=4.4)
    stitle(XS[2], YS[0], "trait class (%d groups, %d CO IDs)"
           % (sum(v for _, v in tc), d["n_co"]))

    asm = {}
    # 只列装配/坐标状态；「依据类型」（源声明/坐标拟合/继承）归 Fig 2c，不在本格混写
    # 装配标签用版本号的通用名：v1.0/v2.1/v2.0 都是 IWGSC RefSeq（面包小麦，CS），
    # 而 Svevo 是硬粒小麦、Jagger 是美国冬麦，只写版本号会让人以为是同一套参考。
    GM = {"pseudo": "pseudo-coordinates", "none": "unassigned",
          "v1.0": "IWGSC v1.0", "v2.1": "IWGSC v2.1",
          "v2.0": "IWGSC v2.0", "Svevo v1": "Svevo v1.0"}
    for g in d["gs"]:
        k = GM.get(g["genome"], g["genome"])
        asm[k] = asm.get(k, 0) + 1
    ax4 = sub(1, 0)
    bars(ax4, sorted(asm.items(), key=lambda z: -z[1]),
         max(asm.values()) * 1.5, "%d", hi={"IWGSC v1.0"}, fs_lab=4.7)
    stitle(XS[0], YS[1], "reference assembly")

    # 交付行数：源面板样本数 != 交付矩阵的行数（只有配对行进矩阵），这里画真实交付量
    NAME = {"CIMMYT_GBS24k": "CIMMYT GBS", "CIMMYT_130K": "CIMMYT 130K",
            "T3_WDP": "T3 WDP", "T3_NSGCwheat9K_spring": "NSGC spring",
            "T3_NSGCwheat9K_winter_fac": "NSGC winter",
            "T3_TCAP90K_HWWAMP": "TCAP HWWAMP", "Roseworthy_AGT": "Roseworthy",
            "Wheat_2": "BGLR Wheat_2"}
    ln = [(NAME.get(g["name"], g["name"]), int(g["nl"] or 0)) for g in d["gs"]]
    ln.sort(key=lambda z: -z[1])
    tot_lines = sum(v for _, v in ln)
    big, rest = ln[:7], tot_lines - sum(v for _, v in ln[:7])
    items = big + [("other %d panels" % (len(ln) - len(big)), rest)]
    ax5 = sub(1, 1)
    bars(ax5, items, max(v for _, v in items) * 1.32, "%d", hi={big[0][0]}, fs_lab=4.4)
    stitle(XS[1], YS[1], "lines per panel")

    # 环境：年份曲线（上）+ 试验站点（下）。9,143 个试验只落在 420 个地点上
    # 纵轴画「每年开始的试验数」，直接加总等于 A 带的 9,143，读者能对账；
    # 不画 n_obs（那是「材料×性状」的观测记录数，单年 1.4M 只会让人怀疑数字错了）
    yr, _ob = d["env_year"]
    yrs = np.arange(yr.min(), yr.max() + 1)
    tot = np.array([(yr == y).sum() for y in yrs], float)
    stitle(XS[2], YS[1], "field trials")
    b6, h6 = fy(73.0, 8.4)
    MX, MW = XS[2] + 8.0, 45.0      # 环境格不需要 LBL 的标签区，向左侧对齐并加宽
    ax6 = fig.add_axes([MX / W, b6, MW / W, h6])
    # 2024 起仍在录入：面积与线在这段转为虚线/淡填充（不写字，靠线型表达"未完成"）
    LAST_FULL = 2023
    ax6.fill_between(yrs, 0, tot, where=yrs <= LAST_FULL, color=ACC, alpha=0.18,
                     zorder=2)
    ax6.fill_between(yrs, 0, tot, where=yrs >= LAST_FULL, color=ACC, alpha=0.07,
                     zorder=2)
    ax6.plot(yrs[yrs <= LAST_FULL], tot[yrs <= LAST_FULL], color=ACC, lw=0.6, zorder=3)
    ax6.plot(yrs[yrs >= LAST_FULL], tot[yrs >= LAST_FULL], color=ACC, lw=0.6,
             ls=(0, (2.2, 1.4)), zorder=3)
    ax6.set_xlim(1966, 2028)
    ax6.set_ylim(0, tot.max() * 1.12)
    ax6.set_yticks([0, 200, 400, 600])
    ax6.set_yticklabels(["0", "200", "400", "600"], fontsize=F(3.6))
    ax6.set_xticks([1970, 2000, 2025])
    ax6.set_xticklabels(["1970", "2000", "2025"], fontsize=F(3.6))
    ax6.tick_params(pad=0.5, length=1.6)
    S.despine(ax6)
    for sp in ax6.spines.values():          # 轴线压到 0.35 pt，和全图细线一致
        sp.set_linewidth(0.35); sp.set_color("#9aa7b3")
    # 6.3 pt 下整句会顶出 180 mm 画布（实测 181.9）；拆两行又会压到上面的 "field trials"，
    # 故缩成 45 字符以内的单行靠线型表达"未完成"，完整说法留在图注
    ax.text(MX, YS[1] + 35.0,
            "trials by year (n = 9,143) \u00b7 2024\u201326 dashed",
            fontsize=F(3.9), color=MUTE, va="bottom")

    la, lo = d["env_pos"]
    site = {}
    for a_, b_ in zip(la, lo):
        k = (round(a_, 3), round(b_, 3))
        site[k] = site.get(k, 0) + 1
    X0, X1, Y_0, Y_1 = -126.0, -64.0, 24.0, 50.0
    view = [(k, v) for k, v in site.items()
            if Y_0 <= k[0] <= Y_1 and X0 <= k[1] <= X1]
    n_in = sum(v for _, v in view)
    nmax = max(v for v in site.values())
    mh = MW * (Y_1 - Y_0) / (X1 - X0)             # 保住经纬度比例，不拉伸地图
    bm, hm = fy(48.6, mh)
    axm = fig.add_axes([MX / W, bm, MW / W, hm])
    for ring in BM.LAND:                      # Natural Earth 110m，public domain
        axm.add_patch(Polygon(ring, closed=True, facecolor="#f1f4f7",
                              edgecolor="#c2ced9", lw=0.32, zorder=1))
    # 每个点 = 一个试验地点，等径：33 mm 宽里气泡面积差（0.35–0.87 mm）读不出来，
    # 站点复用程度改由图注文字交代（前 4 个站点承担 8% 的试验）
    axm.scatter([k[1] for k, _ in view], [k[0] for k, _ in view],
                s=2.0, color=ACC, alpha=0.5, linewidths=0, zorder=3)
    axm.set_xlim(X0, X1); axm.set_ylim(Y_0, Y_1)
    axm.set_xticks([-120, -100, -80])
    axm.set_xticklabels(["120\u00b0W", "100\u00b0W", "80\u00b0W"])
    axm.set_yticks([30, 40, 50])
    axm.set_yticklabels(["30\u00b0N", "40\u00b0N", "50\u00b0N"])
    axm.tick_params(axis="both", length=1.4, width=0.3, pad=1.0, labelsize=F(3.4),
                    colors="#9aa7b3", labelcolor=MUTE)
    for sp in axm.spines.values():
        sp.set_linewidth(0.3); sp.set_color("#d5dbe2")
    # 只写 "412 shown" 会让读者以为总共 412 个地点；实际 420 个，8 个落在视窗外。
    ax.text(MX, 48.6 + mh + 0.8, "trial sites (%d of %d shown)" % (len(view), len(site)),
            fontsize=F(4.0), color=MUTE, va="bottom")
    _cy = d["env_country"]
    _usa = sum(1 for c in _cy if c.upper() in ("USA", "US", "UNITED STATES"))
    _pct = int(round(100.0 * _usa / len(_cy))) if _cy else 0
    ax.text(MX + MW, 48.6 + mh + 0.8, "%d%% USA" % _pct, fontsize=F(3.9),
            color=MUTE, va="bottom", ha="right")

    # ================= c  tools =================
    band_head(ax, 45.0, "c", "Tool modules")
    rule(ax, 42.5)
    # 顺序 = 用户实际走一遍平台的顺序：备数据 → 拼面板 → 选模型 → 出预测 → 自训模型
    # 六个模块 = 平台实际的六个工具；顺序即用户走一遍的顺序。
    TOOLS = [("dna", "Genotype QC",
              "check missingness and\nallele frequency; report\ngaps, filter in folds"),
             ("chart-column", "Phenotype QC",
              "screen outliers; build\nBLUEs where replicates\nexist, else keep as is"),
             ("network", "Align & $h^2$",
              "join on the exact\nmaterial key; optional\nSNP-based $h^2$"),
             ("layers", "Merge & split",
              "test whether two panels\npool; split a package\ninto train and test"),
             ("brain-circuit", "Train & evaluate",
              "fit six families inside\nthe training package;\nreport CV and test\nseparately"),
             ("target", "Match & predict",
              "match a genotype to a\nreleased panel; return\na percentile")]
    step = 28.6
    x = 4.0
    for k, (ic, name, desc) in enumerate(TOOLS):
        icon(ax, ic, x + 2.6, 34.0, 6.2)
        ax.text(x + 6.8, 34.0, name, fontsize=F(4.4), color=INK, fontweight="bold",
                va="center")
        ax.text(x, 27.6, desc, fontsize=F(3.4), color=MUTE, va="top", linespacing=1.35)
        if k < len(TOOLS) - 1:
            ax.plot([x + step - 0.8, x + step - 0.8], [22.0, 38.0], color=RULE, lw=0.5)
        x += step

    stem = "Fig1_overview"
    S.save(fig, out, stem, png_dpi=a.png_dpi)
    print("saved", os.path.join(out, stem + ".png"))


if __name__ == "__main__":
    main()
