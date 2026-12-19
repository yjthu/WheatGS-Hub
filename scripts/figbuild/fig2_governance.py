"""Fig 2：数据治理与质控评估（6 面板 180 × 200 mm）。

a 治理流程（基因型/表型双通道 → 配对 → 分级）
b 基因型分布：MAF 谱 / 标记缺失 / 残余杂合度 / 编码值域
c 插补准确性：share × exact_match + r2 按 MAF 分层
d 表型分布：列可用性构成 + 每性状观测数
e 跨面板整合：规则 + 两个合并包的实数
f 质控总览：42 包 × 5 指标
"""
import argparse
import csv
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, PathPatch, Rectangle
from matplotlib.ticker import MaxNLocator
from matplotlib.transforms import Affine2D

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import figstyle as S
import icons

W, H = 180.0, 200.0
INK, MUTE, FAINT = "#12283f", "#5a6672", "#9aa7b3"

_DENY = ['2 of the 42', '67 of 73', '40 of 42 panels', '26 traits carry negative',
         'Phenotype columns: retention', 'Quality metrics for the 42']
if os.environ.get("FIG_ANNOT", "1") == "0":
    import matplotlib.pyplot as _plt
    _orig_ax_text = _plt.Axes.text
    def _ax_text(self, x, y, s, *a, **kw):
        t = str(s)
        if any(d in t for d in _DENY):
            s = ""
        return _orig_ax_text(self, x, y, s, *a, **kw)
    _plt.Axes.text = _ax_text
EDGE, RULE, ACC = "#c5d0da", "#dfe4ea", "#1b3f66"
WARN = "#8a6d3b"

A_TOP, B_TOP, CD_TOP, EF_TOP = 200.0, 152.0, 104.0, 56.0
FIG = None


def rd(path):
    with open(path, encoding="utf-8") as fh:
        return list(csv.DictReader(fh, delimiter="\t"))


def fnum(x):
    try:
        return float(x)
    except Exception:
        return None


def gv(x):
    """只有缺失才返回 NaN；真实的 0 必须保留。"""
    v = fnum(x)
    return np.nan if v is None else float(v)


FLOOR = 5.6


def F(v):
    """统一字号：低于 4.2 pt 的正文按印刷下限抬到 4.2，小字提升约 40%，标题基本不动。

    matplotlib 的 fontsize 是 pt，与画布 mm 无关；3 pt 在 100% 输出时字高约 1.1 mm，
    低于多数期刊 5 pt / 2 mm 的图内文字下限，因此这里统一抬底。
    """
    return round(max(FLOOR, FLOOR + (v - 3.0) * 0.60), 2)


def fig_ax(rect):
    return FIG.add_axes(rect)


def icon(ax, name, cx, cy, size, color=FAINT, lw_u=0.75):
    s = size / 24.0
    lw = lw_u * (size / 25.4 * 72 / 24.0)
    for p in icons.paths(name):
        ax.add_patch(PathPatch(
            p.transformed(Affine2D().scale(s).translate(cx - size / 2, cy - size / 2)),
            facecolor="none", edgecolor=color, lw=lw, capstyle="round",
            joinstyle="round", transform=ax.transData, zorder=3))


def band(ax, y_top, letter, title, sub=None):
    S.remember(letter, title)
    letter = letter.upper()
    if letter:
        ax.text(2.0, min(y_top, H - 0.9), letter, fontsize=S.FS["panel"], fontweight="bold",
                color="black", va="top", ha="left", zorder=20)
    if os.environ.get("FIG_TITLES", "1") != "0":
        ax.text(7.0, y_top - 0.4, title, fontsize=F(6.0), color=INK, va="top",
                ha="left", fontweight="bold", zorder=20)
    if sub:
        ax.text(178.0, y_top - 0.8, sub, fontsize=F(4.2), color=MUTE, va="top",
                ha="right", zorder=20)


_STEP_TEXT = []          # (text artist, 格内可用左界, 右界)：main 末尾统一校越界


def step(ax, x, y, w, h, title, sub, note=None, accent=False, sub_size=None):
    ax.add_patch(Rectangle((x, y), w, h, facecolor="white",
                           edgecolor=ACC if accent else EDGE,
                           lw=0.7 if accent else 0.5, zorder=2))
    ttl = ax.text(x + 1.8, y + h - 2.1, title, fontsize=F(4.7), color=INK,
                  va="center", fontweight="bold", zorder=3)
    t = ax.text(x + 1.8, y + h - 6.8, sub,
                fontsize=(F(3.7) if sub_size is None else sub_size), color=MUTE,
                va="center", zorder=3, linespacing=1.25)
    # 副标题左对齐、从 x+1.8 起画，比格子宽就会压到右边框（impute 与 allele coding
    # 曾各超 ~3 mm）。把 artist 连同格子的可用宽度记下来，main 末尾按实际渲染尺寸校一遍。
    _STEP_TEXT.append((t, x + 1.8, x + w - 1.2))
    # the bold title obeys the same box width; only the subtitle was checked before
    _STEP_TEXT.append((ttl, x + 1.8, x + w - 1.2))
    if note:
        ha = "right" if x + w > 176 else "center"
        ax.text(x + w - 1.2 if ha == "right" else x + w / 2, y - 1.2, note,
                fontsize=F(3.5), color=MUTE, va="top", ha=ha, zorder=3)


def arrow(ax, x0, x1, y, color=FAINT, scale=5):
    ax.add_patch(FancyArrowPatch((x0, y), (x1, y), arrowstyle="-|>", lw=0.6,
                                 color=color, shrinkA=0, shrinkB=0,
                                 mutation_scale=scale, zorder=3))


# ------------------------------------------------------------------ panels
def panel_a(ax, root):
    y = A_TOP
    band(ax, y, "a", "Processing tracks and the pairing step")
    icon(ax, "database", 6.4, y - 18.0, 7.4)
    ax.text(6.4, y - 23.6, "27", fontsize=F(8.6), color=ACC, fontweight="bold",
            ha="center", va="center")
    ax.text(6.4, y - 27.2, "datasets", fontsize=F(3.8), color=MUTE, ha="center",
            va="center")
    ax.plot([13.6, 13.6], [y - 33.0, y - 14.0], color=EDGE, lw=0.5, zorder=1)
    arrow(ax, 13.6, 15.6, y - 14.0)
    arrow(ax, 13.6, 15.6, y - 33.0)

    GW, GH = 27.0, 10.0
    gx = [16.0, 47.5, 79.0, 110.5]
    GY = y - 19.0
    ax.text(14.6, GY + GH + 1.4, "genotype", fontsize=F(4.4), color=ACC,
            fontweight="bold")
    step(ax, gx[0], GY, GW, GH, "markers & assembly",
         "IDs and positions;\n5 assemblies", note="36 / 42 panels have bp")
    step(ax, gx[1], GY, GW, GH, "allele coding",
         "one domain per panel;\nmissing = NaN", note="33 panels use 0/1/2")
    step(ax, gx[2], GY, GW, GH, "filter",
         "missing and MAF cuts,\nsame for every panel",
         note="MAF \u2265 0.05, missing \u2264 5%")
    step(ax, gx[3], GY, GW, GH, "assess imputation",
         "provider-imputed;\naccuracy by masking",
         note="32 panels, all checked")
    for x in gx[:-1]:
        arrow(ax, x + GW + 0.8, x + GW + 3.2, GY + GH / 2)

    PY = y - 38.0
    ax.text(14.6, PY + GH + 1.4, "phenotype", fontsize=F(4.4), color=ACC,
            fontweight="bold")
    step(ax, gx[0], PY, GW, GH, "trait columns",
         "every trait \u00d7 statistic\n\u00d7 environment", note="94,725 columns")
    _td = rd(os.path.join(root, "docs/trait_dictionary_v2.tsv"))
    _co = {r["co_id"].strip() for r in _td if r["co_id"].strip()}
    step(ax, gx[1], PY, GW, GH, "trait & unit",
         "trait + unit mapped\nto a CO term",
         note="%d groups \u2192 %d CO IDs" % (len(_td), len(_co)))
    step(ax, gx[2], PY, GW, GH, "drop unusable",
         "constant, sparse or\nsingle observation",
         note="14,632 usable (15.4%)")
    step(ax, gx[3], PY, GW, GH, "flag",
         "outliers as flags,\nnever filled",
         note="no imputed phenotype")
    for x in gx[:-1]:
        arrow(ax, x + GW + 0.8, x + GW + 3.2, PY + GH / 2)

    # 42 个面板里有 2 个由本库合并（同平台、标记取交、材料不重叠）；合并发生在配对之前，
    # 不是流水线的一步，图上用一行注记交代，避免画出会让人以为"所有包都要合并"的分支
    ax.text(14.6, PY - 5.2,
            "2 of the 42 are pooled from a donor panel in this study; the other 40 are "
            "delivered as published", fontsize=F(3.2), color=MUTE, va="center")

    mid = (PY + GH + GY) / 2
    ax.plot([138.0, 138.0], [PY + GH / 2, GY + GH / 2], color=EDGE, lw=0.5)
    arrow(ax, 137.9, 140.1, mid)
    step(ax, 140.2, mid - 4.3, 17.6, 8.6, "pair", "material_key",
         accent=True, note="51,954\nlines")
    arrow(ax, 158.0, 160.2, mid)
    # the last box was 15.2 mm and its bold title needed more: it ran off the canvas
    step(ax, 160.4, mid - 4.3, 18.2, 8.6, "split & grade", "folds; tier",
         accent=True, note="42 panels\n(2 pooled)", sub_size=F(3.4))


def panel_b(ax, qc, maf_hist):
    y = B_TOP
    band(ax, y, "b", "Genotype quality across the 42 panels")
    top, bot = y - 6.5, y - 36.0

    # b1 MAF spectrum
    # 四格等宽 36.6 + 间距 6.6，正好铺到 175.8。原来 35/31/34/36 且末段空了 15 mm，
    # 前紧后松；b2 只有三根柱，给 31 mm 是浪费。
    a1 = fig_ax([9.5 / W, bot / H, 36.6 / W, (top - bot) / H])
    mat = np.array([[gv(r["b%d" % i]) for i in range(20)] for r in maf_hist])
    cen = (np.arange(20) + 0.5) * 0.025
    p25, p50, p75 = (np.percentile(mat, q, axis=0) for q in (25, 50, 75))
    a1.fill_between(cen, p25, p75, color=ACC, alpha=0.15, lw=0)
    a1.plot(cen, p50, color=ACC, lw=0.8)
    a1.set_xlim(0, 0.5)
    ytop = max(p75) * 1.12                       # 刻度要铺满纵轴，不能只标到 5%
    a1.set_ylim(0, ytop)
    a1.set_xticks([0, 0.25, 0.5])
    # 四格的 x 刻度字号必须一致：刻度字高决定 xlabel 被推下的距离，
    # 一格里用 3.6、另一格用 3.3，xlabel 基线就差 1 mm，四个标签会参差。
    a1.set_xticklabels(["0", "0.25", "0.5"], fontsize=F(3.4))
    # 刻度线的 pad 也要与 a2/a3/a4 一致：默认 3.5 pt 会把 xlabel 多推下 1 mm
    a1.tick_params(axis="x", length=1.4, pad=1.0)
    yb = np.arange(0, ytop + 1e-9, 0.05)
    a1.set_yticks(yb)
    a1.set_yticklabels(["0"] + ["%d%%" % int(round(100 * v)) for v in yb[1:]],
                       fontsize=F(3.4))
    a1.tick_params(axis="y", length=1.4, pad=1.0)
    a1.set_ylabel("share of markers", fontsize=F(3.7), labelpad=2)
    a1.set_xlabel("minor allele frequency", fontsize=F(3.7), labelpad=2)
    S.despine(a1)
    ax.text(9.5, top + 0.8, "MAF spectrum", fontsize=F(4.6), color=INK,
            fontweight="bold", va="bottom")
    ly = bot - 9.2                      # centre of the legend row
    ax.add_patch(Rectangle((9.5, ly - 1.15), 6.0, 2.3, facecolor=ACC,
                           alpha=0.15, edgecolor="none", zorder=2))
    ax.text(16.3, ly, "p25\u2013p75", fontsize=F(3.4), color=MUTE, va="center",
            ha="left")
    ax.plot([26.6, 32.0], [ly, ly], color=ACC, lw=0.8, solid_capstyle="butt",
            zorder=3)
    ax.text(32.8, ly, "median", fontsize=F(3.4), color=MUTE, va="center",
            ha="left")

    # b2 marker missingness（按类别计数，给出 y 轴）
    a2 = fig_ax([52.7 / W, bot / H, 36.6 / W, (top - bot) / H])
    mm = np.array([gv(r["miss_marker_med"]) for r in qc])
    cats = [("0", mm == 0), ("0\u20131%", (mm > 0) & (mm <= 0.01)), (">1%", mm > 0.01)]
    vals = [int(m.sum()) for _, m in cats]
    xs_b = np.arange(len(cats))
    a2.bar(xs_b, vals, width=0.52, color=[ACC] + ["#9dc0b2"] * 2,
           edgecolor="none", zorder=3)
    for i, v in enumerate(vals):
        a2.text(i, v + 0.6, "%d" % v, fontsize=F(3.5), color=MUTE, ha="center",
                va="bottom")
    a2.set_xticks(xs_b)
    a2.set_xticklabels([c for c, _ in cats], fontsize=F(3.3))
    a2.set_ylim(0, max(vals) * 1.22)
    a2.set_yticks([v for v in range(0, int(max(vals) * 1.22) + 1, 10)])
    a2.tick_params(axis="both", length=1.4, pad=1.0, labelsize=F(3.4))
    a2.set_ylabel("panels", fontsize=F(3.7), labelpad=2)
    a2.set_xlabel("missing cells per marker", fontsize=F(3.7), labelpad=2)
    S.despine(a2)
    ax.text(52.7, top + 0.8, "residual marker missingness", fontsize=F(4.6),
            color=INK, fontweight="bold", va="bottom")

    # b3 每包残余杂合度：42 个点的一维分布（同值堆叠，避免零值压成一条实线）
    BX, BW = 95.9, 36.6
    a3 = fig_ax([BX / W, bot / H, BW / W, (top - bot) / H])
    a3.set_xlim(0, 1); a3.set_ylim(0, 1)
    het = np.array([gv(r["het_med"]) for r in qc])
    nm = [r["panel"] for r in qc]
    # 只有 0/1/2 这一族有"杂合"这一类；"-1,0,1,2" 在缺失码统一为 NaN 后已不存在
    dmax = ("0,1,2",)
    # 空心点 = 矩阵没有"杂合"这一类（0/1 显性、0/2 纯合重编码），或源方 LD-KNN 插补
    # （USDA_WW264）：它们的值与其他包不可比，不能读成杂合度。
    solid = np.array([(r["coding"] or "").strip() in dmax and r["panel"] != "USDA_WW264"
                      for r in qc])

    # 横轴：0 附近线性、0.01% 以上按对数（symlog）。0 值直接落在原点，无需断轴。
    def hx(v):
        if not np.isfinite(v) or v <= 0:
            k = 0.0
        else:
            k = 1.0 + min(4.0, np.log10(v / 1e-4))
        return 0.035 + k / 5.35 * 0.935

    xp = np.array([hx(v) for v in het])
    yp = np.zeros(len(het))
    seen = []
    STEP = 0.050                                   # 纵向点距 ≈ 1.48 mm
    for i in np.argsort(xp):
        k = 0
        while k < 90:
            cand = 0.52 + (0.0 if k == 0 else STEP * ((k + 1) // 2) * (1 if k % 2 else -1))
            if 0.09 <= cand <= 0.95 and all(
                    abs(cand - qy) * 29.5 > 1.42 or abs(xp[i] - qx) * BW > 1.55
                    for qx, qy in seen):
                break
            k += 1
        yp[i] = cand
        seen.append((xp[i], cand))
    G1 = hx(0.01)
    a3.plot([G1, G1], [0.04, 0.96], color=WARN, lw=0.55, ls=(0, (2, 1.4)),
            zorder=1)
    for i in range(len(het)):
        col = ACC if solid[i] else WARN
        a3.scatter([xp[i]], [yp[i]], s=6.2, linewidths=0.55,
                   facecolor=col if solid[i] else "white", edgecolor=col,
                   zorder=4)
    tpos = [hx(0), hx(1e-4), hx(1e-3), hx(1e-2), hx(1e-1)]
    a3.set_xticks(tpos)
    a3.set_xticklabels(["0%", "0.01%", "0.1%", "1%", "10%"], fontsize=F(3.4))
    a3.set_xlabel("share of called cells", fontsize=F(3.7), labelpad=2)
    a3.set_yticks([])
    for sp in ("top", "right", "left"):
        a3.spines[sp].set_visible(False)
    a3.tick_params(axis="x", length=1.6, pad=1.2)
    for lb in a3.get_xticklabels():
        if lb.get_text() == "1%":
            lb.set_color(WARN); lb.set_fontweight("bold")
    # 0 值列与对数段之间是 symlog 的线性区（0 → 0.01%），不放断轴标记
    ax.text(BX, top + 0.8, "residual heterozygosity", fontsize=F(4.6), color=INK,
            fontweight="bold", va="bottom")
    ly3 = bot - 9.2
    ax.scatter([BX + 1.1], [ly3], s=6.8, color=ACC, linewidths=0, zorder=4)
    ax.text(BX + 2.8, ly3, "panel", fontsize=F(3.1), color=MUTE, va="center",
            ha="left")
    xo = BX + 10.6
    ax.scatter([xo], [ly3], s=6.8, facecolor="white", edgecolor=WARN,
               linewidths=0.55, zorder=4)
    ax.text(xo + 1.7, ly3, "no het class / source-imputed", fontsize=F(3.1),
            color=MUTE, va="center", ha="left")

    # 编码族：三族 + 无 gs_core 层。2026-11-18 起交付 gs_core 的缺失码统一为 NaN，
    # 不再有 −1 哨兵，所以这里只按"哪些取值构成本面板的剂量刻度"分类，
    # 不再区分"带不带 −1"（那个区分已经不成立，画出来只会误导）。
    fam = {"dosage": 0, "biallelic": 0, "dominant": 0, "none": 0}
    for r in qc:
        c = (r["coding"] or "").strip()
        if not c:
            fam["none"] += 1
            continue
        if c in ("0,1"):
            k = "dominant"            # DArT 显性：0/1 是有无，不是剂量
        elif c in ("0,2", "-1,0,2"):
            k = "biallelic"           # 自交系纯合：没有杂合类
        else:
            k = "dosage"
        fam[k] += 1

    a4 = fig_ax([139.2 / W, bot / H, 36.6 / W, (top - bot) / H])
    rows4 = [("0/1/2 dosage", fam["dosage"]), ("0/2 only", fam["biallelic"]),
             ("0/1 only", fam["dominant"])]
    for i, (lab, n) in enumerate(rows4):
        yy = len(rows4) - i
        a4.barh(yy, n, height=0.58, color=ACC, edgecolor="none", zorder=3)
        a4.text(n + 0.9, yy, "%d" % n, fontsize=F(3.2), color=MUTE, va="center")
    a4.set_xlim(0, 40)
    a4.set_ylim(0.50, len(rows4) + 0.60)
    a4.set_yticks([len(rows4) - i for i in range(len(rows4))])
    a4.set_yticklabels([lab for lab, _ in rows4], fontsize=F(3.2))
    a4.tick_params(axis="y", length=0, pad=1.2)
    # 这格原来四面轴全关、刻度也清空，只剩三根条悬在空白里，读起来像一张没画完的表。
    # 底轴与刻度补回来后，它和 b1/b2/b3 一样有可读的参照；上/右/左仍去掉（y 是类别，不需要轴）。
    a4.set_xticks([0, 20, 40])
    a4.tick_params(axis="x", length=1.4, pad=1.0, labelsize=F(3.4))
    a4.set_xlabel("panels", fontsize=F(3.7), labelpad=2)
    for sp in ("top", "right", "left"):
        a4.spines[sp].set_visible(False)
    a4.spines["bottom"].set_visible(True)
    a4.spines["bottom"].set_color(INK)
    a4.spines["bottom"].set_linewidth(0.7)
    ax.text(139.2, top + 0.8, "genotype encoding", fontsize=F(4.4), color=INK,
            fontweight="bold", va="bottom")
    ax.text(176.0, top + 0.8, "40 of 42 panels", fontsize=F(3.1), color=MUTE,
            va="bottom", ha="right")
    ax.text(139.2, bot - 8.2, "0/1 = presence (DArT), not dosage",
            fontsize=F(3.1), color=WARN, va="top")


def panel_c(ax, imp, ldb):
    y = CD_TOP
    band(ax, y, "c", "Imputation accuracy across the 32 masked panels")
    top, bot = y - 6.5, y - 39.0
    # Use the headings for the middle and right y quantities to keep both gutters clear.
    a1 = fig_ax([14.5 / W, bot / H, 37.0 / W, (top - bot) / H])
    aM = fig_ax([59.0 / W, bot / H, 22.0 / W, (top - bot) / H])
    a2 = fig_ax([90.5 / W, bot / H, 27.5 / W, (top - bot) / H])

    sh = np.array([gv(r["imputation_share"]) for r in imp])
    ex = np.array([gv(r["exact_match"]) for r in imp])
    ok = np.isfinite(sh) & np.isfinite(ex)
    xs = np.linspace(0.004, 1.0, 300)
    # 曲线标签贴在各自等误差线下方，且 x 错开：0.1% 线在右上几乎与顶边重合，
    # 往上放会跑出坐标框并压到右上角的注释。
    # dy 各自给：字号抬起后 2% 那条的标签会贴到 0.1% 的标签上，往下多压 0.017
    for err, lab, xl, dy in ((0.001, "0.1% error", 0.60, 0.009),
                             (0.02, "2% error", 0.99, 0.026)):
        a1.plot(xs, 1 - err / xs, color=FAINT, lw=0.5, ls=(0, (2, 1.4)))
        a1.text(xl, 1 - err / xl - dy, lab, fontsize=F(3.1), color=MUTE,
                ha="right", va="top")
    a1.scatter(sh[ok], ex[ok], s=7, color=ACC, alpha=0.7, linewidths=0)
    a1.set_xscale("log"); a1.set_xlim(0.004, 1.0); a1.set_ylim(0.55, 1.02)
    a1.set_xticks([0.01, 0.1, 1.0])
    a1.set_xticklabels(["1%", "10%", "100%"], fontsize=F(3.6))
    a1.set_yticks([0.6, 0.8, 1.0])
    a1.set_yticklabels(["60%", "80%", "100%"], fontsize=F(3.6))
    a1.set_ylabel("exact match", fontsize=F(3.8), labelpad=2)
    a1.set_xlabel("share of cells imputed", fontsize=F(3.6), labelpad=1.2)
    S.despine(a1)
    # 只标真正的端点：OV-J1 补全 52.9%（31 个里最高）、GABI_35K exact 0.778（最低）。
    # 原来的 CIMMYT_GBS24k（6.2% / 0.959）两头都不极端，标了只是占版面。
    # OV-J1 在 x 轴 88.5% 处，往右只有 4.6 mm，标签向右必然顶到框；改到左下（那一带是空的）
    for lb, dx, dy in (("OV-J1", -3, -9), ("GABI_35K", 5, -7)):
        for r in imp:
            if r["panel"] == lb and fnum(r["exact_match"]):
                a1.annotate(lb, (fnum(r["imputation_share"]),
                                 fnum(r["exact_match"])), fontsize=4.2,
                            color=INK, xytext=(dx, dy), textcoords="offset points")
    ax.text(11.5, top + 0.8, "imputed vs exact match", fontsize=F(4.6), color=INK,
            fontweight="bold", va="bottom")
    # （原来这里有一行 "31 imputed panels, all masked-checked"，与 band 标题重复，删）

    # c1b 补全 r^2 按标记频率分档。这一档必须画：c1 的 exact match 落在 0.92-0.99，
    # 读者会读成"补全几乎完美"，而 r^2 随 MAF 从 0.94 掉到 0.85 —— 稀有标记之所以
    # 补得准，是因为它们近乎恒定，填一个常数就能"中"，不是因为邻域信息强。
    # 最低一档只有 25 个面板：6 个包没有 MAF<5% 的标记，所以三档的 n 不等。
    _rng = np.random.default_rng(11)
    bands = (("r2_maf_lo", "<5%"), ("r2_maf_mid", "5-20%"), ("r2_maf_hi", ">20%"))
    _meds = []
    for _i, (_col, _lab) in enumerate(bands):
        _v = np.array([gv(r[_col]) for r in imp])
        _v = _v[np.isfinite(_v)]
        _meds.append(float(np.median(_v)))
        aM.scatter(np.full(_v.size, _i) + _rng.normal(0, 0.06, _v.size), _v,
                   s=5, color=ACC, alpha=0.5, linewidths=0, zorder=2)
        aM.plot([_i - 0.25, _i + 0.25], [_meds[-1]] * 2, color=INK, lw=1.1, zorder=5)
        aM.text(_i, 1.0, "n=%d" % _v.size, fontsize=F(2.8), color=MUTE,
                ha="center", va="bottom")
    aM.set_xlim(-0.5, 2.5); aM.set_ylim(0.2, 1.05)
    aM.set_xticks(range(3))
    aM.set_xticklabels([b[1] for b in bands], fontsize=F(3.2))
    aM.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
    aM.set_yticklabels(["0.2", "0.4", "0.6", "0.8", "1.0"], fontsize=F(3.3))
    aM.tick_params(axis="y", length=1.4, pad=1.0)
    aM.set_xlabel("MAF band", fontsize=F(3.5), labelpad=1.2)
    S.despine(aM)
    ax.text(59.0, top + 0.8, "imputation $r^2$ by MAF", fontsize=F(4.4), color=INK,
            fontweight="bold", va="bottom")

    # c2 局部 LD 与逐标记 exact match：11 面板 / 114,313 标记，单调关系
    xb = np.array([gv(r["bin_center"]) for r in ldb])
    md = np.array([gv(r["median_exact"]) for r in ldb])
    q25 = np.array([gv(r["q25"]) for r in ldb])
    q75 = np.array([gv(r["q75"]) for r in ldb])
    a2.fill_between(xb, q25, q75, color=ACC, alpha=0.13, lw=0, zorder=2)
    a2.plot(xb, md, color=ACC, lw=0.9, zorder=4)
    a2.vlines(xb, q25, q75, color=ACC, lw=0.55, zorder=3)
    a2.scatter(xb, md, s=7, color=ACC, zorder=5)
    for i, r in enumerate(ldb):
        a2.text(max(xb[i], 0.07), max(1.005, md[i] + 0.012), "%.0fk" % (gv(r["n_markers"]) / 1000.0),
                fontsize=F(3.0), color=MUTE, ha="center", va="bottom")
    a2.set_xlim(0, 1); a2.set_ylim(0.62, 1.05)
    a2.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
    a2.set_xticklabels(["0", "0.25", "0.5", "0.75", "1"], fontsize=F(3.3))
    a2.set_yticks([0.7, 0.8, 0.9, 1.0])
    a2.set_yticklabels(["70%", "80%", "90%", "100%"],
                                                      fontsize=F(3.5))
    a2.tick_params(axis="y", length=1.4, pad=1.0)
    a2.set_xlabel("local LD (max $r^2$)", fontsize=F(3.6), labelpad=1.2)
    S.despine(a2)
    # 左对齐到本格左边界，与 c1/c2 两个标题的起点一致
    ax.text(90.5, top + 0.8, "exact match vs LD", fontsize=F(4.0), color=INK,
            fontweight="bold", va="bottom")
    # 顶部那排 19k/10k/7k/8k/19k/52k 是每个 LD 分箱的 marker 数，
    # 原来只有图注交代，图上完全没有单位。
    ax.text(119.3, top + 0.8, "n markers", fontsize=F(2.4), color=MUTE,
            va="bottom", ha="right")
    # 原来这里有个 "n=11"：c3 标题右移到 90.5 之后与它相撞，而图注已写 11 panels，删掉



def panel_d(ax, qc, traits):
    y = CD_TOP
    x0 = 121.0
    ax.text(x0 + 1.0, y, "D", fontsize=S.FS["panel"], fontweight="bold", va="top")
    _t = "Phenotype columns: retention and size"
    S.remember("d", _t)
    if os.environ.get("FIG_TITLES", "1") != "0":
        ax.text(x0 + 6.0, y - 0.4, _t, fontsize=F(6.0), color=INK,
                va="top", fontweight="bold")
    ax.text(x0 + 1.0, y - 4.2, "94,725 trait \u00d7 statistic \u00d7 environment columns",
            fontsize=F(3.5), color=MUTE, va="top")

    tot = {k: sum(int(r[k]) for r in qc) for k in
           ("usable_cols", "sparse_cols", "single_cols", "const_cols")}
    order = [("usable_cols", "usable", ACC),
             ("sparse_cols", "sparse", "#9dc0b2"),
             ("single_cols", "single", "#d9c6a4"),
             ("const_cols", "const", "#dde2e7")]
    n = sum(tot.values())
    left, wide = x0 + 1.0, 56.0
    yy, hh = y - 14.0, 7.0
    for k, lab, col in order:
        w = wide * tot[k] / n
        ax.add_patch(Rectangle((left, yy), w, hh, facecolor=col,
                               edgecolor="white", lw=0.6, zorder=3))
        if w > 7.4:                      # 只在放得下时把百分比写进色块
            ax.text(left + w / 2, yy + hh / 2, "%.1f%%" % (100 * tot[k] / n),
                    fontsize=F(3.2), color="white" if k == "usable_cols" else INK,
                    ha="center", va="center", fontweight="bold", zorder=4)
        left += w
    lx = x0 + 1.0
    for k, lab, col in order:
        ax.add_patch(Rectangle((lx, yy - 3.9), 1.7, 1.7, facecolor=col,
                               edgecolor=EDGE, lw=0.3, zorder=3))
        pct = 100 * tot[k] / n
        txt = lab if wide * tot[k] / n > 7.4 else "%s %.1f%%" % (lab, pct)
        ax.text(lx + 2.3, yy - 3.0, txt, fontsize=F(3.1), color=MUTE, va="center")
        lx += 13.4

    # 两个并列直方图。环境数才 (d) 最该给的信息：每个性状的试验数中位只有 5、
    # 跨度 1-7,643，直接决定能不能留出一套环境做交叉验证（Fig3 的 fold_env 只有
    # 34 个面板，就是因为大量性状只有一个环境，无法留出）。
    _obs_v = [fnum(r["n_obs"]) for r in traits if fnum(r["n_obs"])]
    _env_v = [fnum(r["n_study"]) for r in traits if fnum(r["n_study"])]
    # 两格必须共用一个 y 上限：右格不标刻度，若各自 scale，读者会把"看起来一样高"
    # 读成"数量一样多"—— 这两个分布的量级本来就不相同。
    _ymax = max(int(np.histogram(np.log10(np.clip(np.array(v, dtype=float), 1, None)),
                                 bins=13)[0].max()) for v in (_obs_v, _env_v))

    def _hist(x0h, vals, ticks, labs, col, title, left_median, ylab=None):
        a = fig_ax([x0h / W, (y - 39.0) / H, 21.0 / W, 16.0 / H])
        v = np.clip(np.array(vals, dtype=float), 1, None)
        a.hist(np.log10(v), bins=13, color=col, alpha=0.6, edgecolor="white", lw=0.4)
        a.axvline(np.log10(np.median(v)), color=WARN, lw=0.7, ls=(0, (2, 1.4)))
        a.set_xticks(ticks); a.set_xticklabels(labs, fontsize=F(3.1))
        a.set_yticks(np.arange(0, _ymax + 1, 10))
        a.set_ylim(0, _ymax * 1.06)
        a.tick_params(axis="y", length=1.4, pad=1.0, labelsize=F(3.1))
        # 两格都标刻度值：上限虽然共用（高度可比），但只画刻度线不给数字，
        # 读者没法读值 —— 一开始就是这么做的，是过度合并。
        if ylab:
            a.set_ylabel(ylab, fontsize=F(3.6), labelpad=2)
        S.despine(a)
        # 直方图两端通常空着：中位数标注放空的那一侧，否则压在最高的柱子上
        # 中位数只画虚线、不写数字：两格都只剩柱子高到边，文字放哪儿都压柱；
        # 数值在图注里（median 1,964 / median 5），图上读虚线位置即可。
        ax.text(x0h, y - 22.2, title, fontsize=F(3.9), color=INK,
                va="bottom", fontweight="bold")

    _hist(x0 + 9.0, _obs_v, [0, 2, 4, 6], ["1", "100", "10k", "1M"], ACC,
          "observations", True, "traits")
    _hist(x0 + 34.0, _env_v, [0, 1, 2, 3], ["1", "10", "100", "1k"], "#9dc0b2",
          "environments", False)

    # 异常值记账：这两项是治理链上必须点名的
    nneg = sum(1 for r in traits if (fnum(r["n_negative"]) or 0) > 0)
    nmis = sum(1 for r in traits if (fnum(r["n_missing"]) or 0) > 0)
    ax.text(x0 + 1.0, y - 44.2,   # 6.0 pt 后再下移 0.8 mm：原先压在直方图的 x 刻度标签上
            "%d traits carry negative values, %d carry missing cells" % (nneg, nmis),
            fontsize=F(3.2), color=MUTE, va="center")


def panel_e(ax, merged, gate):
    y = EF_TOP
    band(ax, y, "e", "Panel pooling: screening steps and realised gain")

    # 左：合并筛选流程（四道门，数字是主角，判据挂在其后的短句里）
    cascade = [("73", "directional comparisons"),
               ("37", "same genotyping platform"),
               ("6", "directions passing all four criteria"),
               ("2", "panels built: kp90 > 0.10, no shared lines, gain > 0")]
    cy = [50.4, 46.2, 42.0, 37.8]
    for i, (n, crit) in enumerate(cascade):
        ax.text(7.0, cy[i], n, fontsize=F(7.4), color=ACC if i < 3 else INK,
                fontweight="bold", ha="left", va="center")
        ax.text(15.4, cy[i], crit, fontsize=F(3.2), color=MUTE, ha="left",
                va="center")
        if i < 3:                      # 竖向箭头：从上一行指到下一行
            ax.add_patch(FancyArrowPatch((10.0, cy[i] - 1.7), (10.0, cy[i + 1] + 1.7),
                                         arrowstyle="-|>", lw=0.6, color=FAINT,
                                         shrinkA=0, shrinkB=0, mutation_scale=4,
                                         zorder=3))

    # 左一：表型距离（252 个可比单元，按同/跨平台堆叠）
    edges = np.arange(0.0, 1.01, 0.1)
    h1s, _ = np.histogram(gate["d_same"], bins=edges)
    h1c, _ = np.histogram(gate["d_cross"], bins=edges)
    a2 = fig_ax([9.0 / W, 12.6 / H, 21.0 / W, 19.5 / H])
    cen = (edges[:-1] + edges[1:]) / 2
    a2.bar(cen, h1s, width=0.084, color=ACC, edgecolor="none", zorder=3)
    a2.bar(cen, h1c, bottom=h1s, width=0.084, color="#cbd8e2", edgecolor="none",
           zorder=3)
    a2.axvline(0.2, color=WARN, lw=0.7, ls=(0, (2, 1.4)), zorder=4)
    a2.set_xlim(0, 1.0); a2.set_ylim(0, max(h1s + h1c) * 1.30)
    a2.set_xticks([0, 0.2, 0.6, 1.0])
    a2.set_xticklabels(["0", "0.2", "0.6", "1.0"], fontsize=F(3.0))
    # 两格原来都把 y 刻度清空了：没有刻度线、没有刻度值、也没有 label，
    # 读者不知道柱高是什么单位，也无法读出任何一根柱的值。
    a2.yaxis.set_major_locator(MaxNLocator(nbins=3, integer=True))
    a2.tick_params(axis="both", length=1.3, pad=0.9, labelsize=F(3.0))
    a2.set_ylabel("units", fontsize=F(3.2), labelpad=1.5)
    S.despine(a2)
    ax.text(9.0, 32.7, "phenotype distance", fontsize=F(3.6), color=INK,
            fontweight="bold", va="bottom")

    # 左二：亲缘距离（73 个比较）
    ke = np.arange(-0.04, 0.181, 0.02)
    hk, _ = np.histogram(gate["kp"], bins=ke)
    kc = (ke[:-1] + ke[1:]) / 2
    a3 = fig_ax([38.0 / W, 12.6 / H, 16.0 / W, 19.5 / H])
    a3.bar(kc, hk, width=0.018,
           color=[ACC if c > 0.10 else "#cbd8e2" for c in kc],
           edgecolor="none", zorder=3)
    a3.axvline(0.10, color=WARN, lw=0.7, ls=(0, (2, 1.4)), zorder=4)
    a3.set_xlim(-0.04, 0.18); a3.set_ylim(0, hk.max() * 1.30)
    a3.set_xticks([0, 0.10])
    a3.set_xticklabels(["0", "0.10"], fontsize=F(3.0))
    a3.yaxis.set_major_locator(MaxNLocator(nbins=3, integer=True))
    a3.tick_params(axis="both", length=1.3, pad=0.9, labelsize=F(3.0))
    a3.set_ylabel("comparisons", fontsize=F(3.2), labelpad=1.5)
    S.despine(a3)
    ax.text(38.0, 32.7, "relatedness (kp90)", fontsize=F(3.6), color=INK,
            fontweight="bold", va="bottom")

    # 两图共用的图例 + 两个通过率
    ax.add_patch(Rectangle((9.0, 7.4), 1.5, 1.5, facecolor=ACC, edgecolor="none"))
    ax.text(11.0, 8.15, "same platform", fontsize=F(3.0), color=MUTE, va="center")
    ax.add_patch(Rectangle((30.5, 7.4), 1.5, 1.5, facecolor="#cbd8e2",
                           edgecolor="none"))
    ax.text(32.5, 8.15, "cross platform", fontsize=F(3.0), color=MUTE, va="center")

    # 右：同一对面板、两个方向的增益（点图；一条线连起正反两向）
    SHORT = {"T3_WDP": "WDP", "T3_TCAP90K_HWWAMP": "HWWAMP",
             "T3_TCAP90K_SpringAM_panel": "SpringAM",
             "T3_NSGCwheat9K_spring": "NSGC spring",
             "T3_NSGCwheat9K_winter_fac": "NSGC winter"}
    units = [r for r in gate["pm"] if (fnum(r["n_traits_usable"]) or 0) > 0]
    grouped = {}
    for r in units:
        key = tuple(sorted((r["target"], r["donor"])))
        grouped.setdefault(key, {})[r["target"]] = fnum(r["mean_delta_usable"])
    ordered = sorted(grouped.items(),
                     key=lambda kv: -max(v for v in kv[1].values() if v is not None))

    # Reserve a column between the histograms and the paired gains for the category labels.
    bx, bw = 85.5, 30.5
    a4 = fig_ax([bx / W, 20.0 / H, bw / W, 22.0 / H])
    a4.axvline(0, color=WARN, lw=0.6, ls=(0, (2, 1.4)), zorder=2)
    pair_labels = []
    for i, (key, dd) in enumerate(ordered):
        yy = len(ordered) - 1 - i
        lo, hi = key
        v1, v2 = dd.get(lo), dd.get(hi)
        if v1 is not None and v2 is not None:
            a4.plot([v1, v2], [yy, yy], color="#c5d0da", lw=1.0, zorder=3)
        # 两个方向几乎相同（如 NSGC 对）时，两个点会重合，只标一个数，避免两个标签叠在一起
        same = (v1 is not None and v2 is not None and abs(v1 - v2) < 0.02)
        # 但"几乎相同"以上、"足够远"以下还有一段：两个数只差 0.03 左右时，
        # 各自的标签仍会在同一高度叠在一起（NSGC 的 +0.00 与 -0.02 就是这样）。
        # 这一段改成上下错开：较大的标在点上方，较小的标在下方。
        close = (v1 is not None and v2 is not None and abs(v1 - v2) < 0.08)
        for v, col in ((v1, ACC), (v2, "#c8873f")):
            if v is None:
                continue
            a4.scatter([v], [yy], s=13, color=col, zorder=4, linewidths=0)
        if same:
            a4.text(0.055, yy, "%+.2f both ways" % v1, fontsize=F(3.0),
                    color=MUTE, ha="left", va="center")
        else:
            _hi = max(x for x in (v1, v2) if x is not None)
            for v, col in ((v1, ACC), (v2, "#c8873f")):
                if v is None:
                    continue
                if close:
                    up = v >= _hi
                    # 这两个数就落在 0 附近，零线会从字中间穿过去；加白底挡住
                    a4.text(v, yy + (0.30 if up else -0.30), "%+.2f" % v,
                            fontsize=F(3.0), color=col, ha="center",
                            va="bottom" if up else "top",
                            bbox=dict(facecolor="white", edgecolor="none",
                                      pad=0.35), zorder=6)
                else:
                    a4.text(v, yy + 0.26, "%+.2f" % v, fontsize=F(3.0),
                            color=col, ha="center", va="bottom")
        if lo.startswith("T3_NSGC"):
            lab = "%s / %s" % (SHORT.get(lo, lo).replace("NSGC ", ""),
                               SHORT.get(hi, hi).replace("NSGC ", ""))
            lab = "NSGC " + lab
        else:
            lab = "%s + %s" % (SHORT.get(hi, hi), SHORT.get(lo, lo))
        pair_labels.append(lab)
    a4.set_xlim(-0.105, 0.50); a4.set_ylim(-1.05, len(ordered) - 0.10)
    a4.set_xticks([0, 0.2, 0.4])
    a4.set_xticklabels(["0", "0.2", "0.4"], fontsize=F(3.0))
    a4.set_yticks(range(len(ordered)), pair_labels[::-1], fontsize=F(3.2), color=INK)
    a4.tick_params(axis="y", length=0, pad=2.2)
    a4.tick_params(axis="x", length=1.3, pad=1.0)
    S.despine(a4)
    ax.text(66.0, 43.4, "pooling gain", fontsize=F(3.8),
            color=INK, fontweight="bold", va="bottom")
    ax.text(bx + bw / 2, 16.2, "$\\Delta r$ of the pooled panel", fontsize=F(3.2),
            color=MUTE, ha="center", va="top")
    ax.scatter([84.0], [11.0], s=10, color=ACC, clip_on=False, zorder=4)
    ax.text(85.6, 11.0, "first-named", fontsize=F(3.0), color=MUTE, va="center")
    ax.scatter([99.4], [11.0], s=10, color="#c8873f", clip_on=False, zorder=4)
    ax.text(101.0, 11.0, "second-named", fontsize=F(3.0), color=MUTE, va="center")
    # pm 是 main() 的局部变量，panel_e 只能从 gate 里取
    _pm = gate["pm"]
    _n_used = sum(1 for r in _pm if r["verdict"] in ("can_pool", "passes_but_no_gain"))
    ax.text(66.0, 7.2, "%d of %d directions did not pass all four criteria"
            % (len(_pm) - _n_used, len(_pm)),
            fontsize=F(3.0), color=MUTE, va="center")


def panel_f(ax, qc, have_model):
    """42 包 × 5 指标的条带。行 = 面板（按质量分层排序），列 = 指标。"""
    y = EF_TOP
    x0 = 121.0
    ax.text(x0 + 1.0, y, "F", fontsize=S.FS["panel"], fontweight="bold", va="top")
    _t = "Quality metrics for the 42 panels"
    S.remember("f", _t)
    if os.environ.get("FIG_TITLES", "1") != "0":
        ax.text(x0 + 6.0, y - 0.4, _t, fontsize=F(6.0),
                color=INK, va="top", fontweight="bold")

    order = {"A": 0, "B": 1, "C": 2, "R": 3, "?": 4}
    rows = sorted(qc, key=lambda r: (order.get(r["tier"], 9),
                                     -int(r["n_lines"] or 0)))
    n = len(rows)
    spec = [("imputed", lambda r: (fnum(r["imp_share"]) or 0) * 100),
            ("exact", lambda r: gv(r["exact"]) * 100),
            ("usable", lambda r: 100 * int(r["usable_cols"])
             / max(1, int(r["total_cols"]))),
            ("lines", lambda r: np.log10(max(1, int(r["n_lines"] or 1)))),
            ("markers", lambda r: np.log10(max(1, int(r["n_markers"] or 1))))]
    top, bot = y - 8.6, y - 42.0
    rh = (top - bot) / n
    cw = 8.2
    tcol = {"A": "#1b3f66", "B": "#5b87ab", "C": "#c8873f", "R": "#b03a2e",
            "?": "#cdd5dd"}

    # 行轴：42 个面板，按 tier 分块，块左标出字母与包数
    blocks = []
    for t in ("A", "B", "C", "R", "?"):
        idx = [i for i, r in enumerate(rows) if r["tier"] == t]
        if idx:
            blocks.append((t, idx[0], idx[-1], len(idx)))
    for t, i0_, i1_, cnt in blocks:
        y_hi = top - i0_ * rh
        y_lo = top - (i1_ + 1) * rh
        ax.add_patch(Rectangle((x0 + 6.6, y_lo), 2.3, (i1_ - i0_ + 1) * rh - rh * 0.1,
                               facecolor=tcol[t], edgecolor="none", zorder=3))
        ax.text(x0 + 5.8, (y_hi + y_lo) / 2, t, fontsize=F(4.2), color=tcol[t],
                ha="right", va="center", fontweight="bold")
    ax.text(x0 + 5.2, top + 0.8, "tier", fontsize=F(3.2), color=INK, ha="right",
            va="bottom")

    # 列轴：5 个指标，各自归一化后上色
    for j, (lab, get) in enumerate(spec):
        cx = x0 + 9.8 + j * cw
        vals = [get(r) for r in rows]
        fin = [v for v in vals if v is not None and np.isfinite(v)]
        lo, hi = min(fin), max(fin)
        for i, r in enumerate(rows):
            v = vals[i]
            col = "#ffffff"
            if v is not None and np.isfinite(v):
                t = 0 if hi == lo else (v - lo) / (hi - lo)
                col = plt.cm.Blues(0.10 + 0.78 * t)
            ax.add_patch(Rectangle((cx, top - (i + 1) * rh), cw - 0.5, rh * 0.9,
                                   facecolor=col, edgecolor="white", lw=0.25,
                                   zorder=3))
        ax.text(cx + (cw - 0.5) / 2, top + 0.8, lab, fontsize=F(3.0), color=INK,
                ha="center", va="bottom")

    # 无预建模型的面板：行首短横线
    mx = x0 + 54.0
    ax.text(mx + 2.0, top + 0.8, "model", fontsize=F(3.0), color=INK, ha="right",
            va="bottom")
    for i, r in enumerate(rows):
        has = have_model.get(r["panel"], False)
        ax.add_patch(Rectangle((mx, top - (i + 1) * rh + rh * 0.12), 1.9, rh * 0.66,
                               facecolor=ACC if has else "white",
                               edgecolor=ACC if has else "#c5d0da", lw=0.35,
                               zorder=3))
    cnts = {t: c for t, _, _, c in blocks}
    ax.text(x0 + 1.0, bot - 0.6, "rows: 42 panels \u00b7 A %d / B %d / C %d / R %d"
            % (cnts.get("A", 0), cnts.get("B", 0), cnts.get("C", 0), cnts.get("R", 0)),
            fontsize=F(3.2), color=MUTE, va="top")
    # 色深图例：每列各自归一化，故不给绝对刻度，只给 low/high
    gy, gw, gh = bot - 4.4, 0.34, 1.2
    for k in range(36):
        ax.add_patch(Rectangle((x0 + 1.0 + k * gw, gy), gw, gh,
                               facecolor=plt.cm.Blues(0.10 + 0.78 * k / 35),
                               edgecolor="none", zorder=3))
    ax.text(x0 + 1.0 + 36 * gw + 1.8, gy + gh / 2,
            "shading: low \u2192 high within each column", fontsize=F(3.1),
            color=MUTE, va="center")
    ax.text(x0 + 1.0, bot - 7.0, "model: filled = prebuilt model present, open = none (11)",
            fontsize=F(3.1), color=MUTE, va="top")


def main():
    global FIG
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--png-dpi", type=int, default=400)
    a = ap.parse_args()
    root, out = a.root, a.out or os.path.join(a.root, "work/_figbuild/out")
    os.makedirs(out, exist_ok=True)
    S.apply_style()

    qc = rd(os.path.join(root, "work/_figbuild/data/fig2_panel_qc.tsv"))
    maf_hist = rd(os.path.join(root, "work/_figbuild/data/fig2_maf_hist.tsv"))
    ldb = rd(os.path.join(root, "work/_figbuild/data/fig2_ld_bins.tsv"))
    imp_all = rd(os.path.join(root, "docs/imputation_accuracy.tsv"))
    # 只保留真正插补过（share > 0）的包：CIMMYT_130K 由供方插补、本库无掩码校验，不进图
    imp = [r for r in imp_all if (fnum(r["imputation_share"]) or 0) > 0]
    traits = rd(os.path.join(root, "docs/qc_trait_summary.tsv"))
    mi = rd(os.path.join(root, "models/index.tsv"))
    have_model = {r["panel"]: True for r in mi}
    merged = [dict(name="T3_WDP + T3_TCAP90K_HWWAMP", common=3454, kept=3332,
                   lines=1025, traits=41, gain=0.391,
                   rule="3,454 markers in common; no line shared"),
              dict(name="T3_WDP + T3_TCAP90K_SpringAM", common=4232, kept=3974,
                   lines=978, traits=47, gain=0.305,
                   rule="4,232 markers in common; no line shared")]
    pm = rd(os.path.join(root, "docs/d6_merge_pair_matrix.tsv"))
    pc = rd(os.path.join(root, "docs/d6_phenotype_comparability.tsv"))

    def platform(p):                      # 与 scripts/d6_merge_answers.py 同一判据
        p = str(p)
        if p.startswith("CIMMYT"):
            return "CIMMYT"
        if "NSGCwheat9K" in p:
            return "NSGC9K"
        if "TCAP90K" in p or p == "T3_WDP":
            return "TCAP90K"
        return "other"

    splat = {(r["target"], r["donor"]):
             platform(r["target"]) == platform(r["donor"]) for r in pm}
    # 表型距离只在真正比过表型的单元上有值（rule == R3），共 252 个
    r3 = [r for r in pc if r["rule"] == "R3" and fnum(r["abs_d_new"]) is not None]
    d_same = np.array([fnum(r["abs_d_new"]) for r in r3
                       if splat.get((r["target"], r["donor"]), False)])
    d_cross = np.array([fnum(r["abs_d_new"]) for r in r3
                        if not splat.get((r["target"], r["donor"]), False)])
    kp = np.array([fnum(r["mean_kp90"]) for r in pm if fnum(r["mean_kp90"]) is not None])
    gate = dict(d_same=d_same, d_cross=d_cross, kp=kp, pm=pm,
                n_units=len(r3), n_pairs=len(pm))

    FIG = plt.figure(figsize=(W * S.MM, H * S.MM), dpi=300)
    ax = FIG.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W); ax.set_ylim(0, H); ax.set_axis_off()

    panel_a(ax, root)
    panel_b(ax, qc, maf_hist)
    panel_c(ax, imp, ldb)
    panel_d(ax, qc, traits)
    panel_e(ax, merged, gate)
    panel_f(ax, qc, have_model)

    # 格子里的字必须真的在格子里：按实际渲染尺寸校一遍，超了就当场报错，
    # 而不是等人在 400 dpi 图上用肉眼发现。容差 0.05 mm。
    FIG.canvas.draw()
    _mm = FIG.dpi / 25.4
    _over = []
    for t, xl, xr in _STEP_TEXT:
        bb = t.get_window_extent(FIG.canvas.get_renderer())
        if bb.x0 / _mm < xl - 0.05 or bb.x1 / _mm > xr + 0.05:
            _over.append((t.get_text().split("\n")[0],
                          round(bb.x1 / _mm - xr, 2)))
    assert not _over, "step() 文字越出格子（首行, 右溢 mm）: %r" % (_over,)

    S.save(FIG, out, "Fig2_governance", png_dpi=a.png_dpi)
    print("saved", os.path.join(out, "Fig2_governance.png"))


if __name__ == "__main__":
    main()
