# -*- coding: utf-8 -*-
"""唯一样式源（figstyle）。所有图共用：字体 / 字号 / 线宽 / 颜色 / 保存。

原则
----
1. 尺寸单位一律 mm；A4 正文宽 = 210 − 2×15 = 180 mm（与规格书一致）。
2. 字体 Arial（服务器已确认存在），嵌入 PDF（fonttype 42）。
3. 六方法颜色全文一致：同方法在任何图里同色，禁止各图自定。
4. 无面板标题（期刊风格），只有面板字母；调试时用 FIG_SUBTITLE=1 打开。
"""
import json
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyArrowPatch

MM = 1.0 / 25.4                     # mm -> inch
W_PAGE = 180.0                      # A4 正文宽 (210 - 2*15)
GAP = 1.6                           # 行/列间隙 mm

FONT = "Arial"

# PDF 里塞 CreationDate 会让每次渲染的 md5 都不同；置空后矢量件也可逐字节复现
PDF_META = {"CreationDate": None, "Creator": "WheatGS-Hub figbuild"}
FS = {"panel": 8.0, "axis": 7.0, "tick": 6.0, "note": 5.5, "tiny": 5.0, "big": 9.0}
LW = {"axis": 0.5, "data": 0.7, "thin": 0.3, "err": 0.5, "arrow": 0.6}

# ---- 六方法：顺序固定，颜色固定 ----
METHOD_ORDER = ["rrblup", "rkhs", "rf", "lightgbm", "menet", "dnngp"]
METHOD_LABEL = {"rrblup": "RR-BLUP", "rkhs": "RKHS", "rf": "RF",
                "lightgbm": "LightGBM", "menet": "MLP", "dnngp": "DNNGP"}
METHOD_COLOR = {"rrblup": "#1b3f66", "rkhs": "#2e7fbf", "rf": "#b03a2e",
                "lightgbm": "#e07b39", "menet": "#6c3d8f", "dnngp": "#1e7a6b"}

SCHEME_ORDER = ["fold_random", "fold_grouped", "fold_env"]
SCHEME_LABEL = {"fold_random": "random", "fold_grouped": "grouped", "fold_env": "env"}
SCHEME_COLOR = {"fold_random": "#2c6e9b", "fold_grouped": "#d9822b", "fold_env": "#4f7f4f"}

TIER_ORDER = ["A", "B", "C", "R"]
TIER_COLOR = {"A": "#2c7a4b", "B": "#8fb85c", "C": "#e0a33c", "R": "#a8443a"}

# ---- 结构色（用于方差分解等"成分"图）----
COMP_COLOR = {"panel": "#1b3f66", "trait": "#4e79a7", "scheme": "#d9822b",
              "model": "#b03a2e", "resid": "#b8b8b8", "acc": "#7a7a7a"}

GREY = "#4d4d4d"
LGREY = "#d9d9d9"

_SUBTITLE = os.environ.get("FIG_SUBTITLE", "0") == "1"


def apply_style():
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": [FONT, "Liberation Sans", "Nimbus Sans", "DejaVu Sans"],
        "font.size": FS["axis"],
        "axes.titlesize": FS["axis"],
        "axes.labelsize": FS["axis"],
        "xtick.labelsize": FS["tick"],
        "ytick.labelsize": FS["tick"],
        "legend.fontsize": FS["tick"],
        "axes.linewidth": LW["axis"],
        "axes.edgecolor": "black",
        "axes.labelcolor": "black",
        "text.color": "black",
        "xtick.color": "black",
        "ytick.color": "black",
        "xtick.direction": "out",
        "ytick.direction": "out",
        "xtick.major.width": LW["axis"],
        "ytick.major.width": LW["axis"],
        "xtick.minor.width": LW["thin"],
        "ytick.minor.width": LW["thin"],
        "xtick.major.size": 2.2,
        "ytick.major.size": 2.2,
        "xtick.minor.size": 1.3,
        "ytick.minor.size": 1.3,
        "axes.grid": False,
        "grid.color": "#e6e6e6",
        "grid.linewidth": LW["thin"],
        "legend.frameon": False,
        "legend.handlelength": 1.4,
        "legend.handletextpad": 0.4,
        "legend.labelspacing": 0.25,
        "legend.borderpad": 0.2,
        "legend.columnspacing": 0.9,
        "lines.linewidth": LW["data"],
        "lines.markersize": 2.2,
        "patch.linewidth": 0.3,
        "savefig.dpi": 400,
        "savefig.transparent": False,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "axes.unicode_minus": True,
        "mathtext.fontset": "dejavusans",
        "figure.autolayout": False,
    })


def despine(ax, left=False, bottom=False, top=True, right=True):
    for s, off in (("top", top), ("right", right), ("left", left), ("bottom", bottom)):
        ax.spines[s].set_visible(not off)


def panel_letter(ax, s, dx=0.008, dy=0.994, size=None, boxed=True):
    """面板字母：左上角，可加白底（热图/栅格上必须有）。"""
    kw = dict(transform=ax.transAxes, ha="left", va="top",
              fontsize=size or FS["panel"], fontweight="bold", color="black", zorder=60)
    if boxed:
        kw["bbox"] = dict(facecolor="white", edgecolor="none", pad=0.5, alpha=0.85)
    ax.text(dx, dy, s, **kw)


def subtitle(ax, s):
    if _SUBTITLE:
        ax.set_title(s, fontsize=FS["small"] if "small" in FS else FS["tick"],
                     color="#8a8a8a", pad=1.2, loc="right")


def zero_vline(ax, x=0.0, **kw):
    kw.setdefault("color", "#9a9a9a")
    kw.setdefault("lw", LW["thin"])
    kw.setdefault("ls", (0, (2, 1.5)))
    kw.setdefault("zorder", 1)
    ax.axvline(x, **kw)


def zero_hline(ax, y=0.0, **kw):
    kw.setdefault("color", "#9a9a9a")
    kw.setdefault("lw", LW["thin"])
    kw.setdefault("ls", (0, (2, 1.5)))
    kw.setdefault("zorder", 1)
    ax.axhline(y, **kw)


def pending(ax, label):
    """未绘制面板的占位（诚实地写 pending，不假装已画）。"""
    ax.set_axis_off()
    ax.add_patch(Rectangle((0, 0), 1, 1, transform=ax.transAxes,
                           facecolor="#f2f2f2", edgecolor="#cfcfcf",
                           lw=0.4, ls=(0, (2, 2)), zorder=0))
    ax.text(0.5, 0.5, f"{label}  pending", transform=ax.transAxes,
            ha="center", va="center", fontsize=FS["note"], color="#8a8a8a", zorder=2)


FIG_TITLES = {}


def remember(letter, title):
    """登记面板标题，随图导出一份 <stem>.titles.json。

    图注（docs/legends/*.md）与图内标题是两份文件，改一边忘另一边是最常见的失同步。
    导出后 check_figure_sync.py 至少能保证「字母集合一致」，人也能直接 diff 两版标题。
    """
    FIG_TITLES[letter] = title


def dump_titles(outdir, stem):
    if not FIG_TITLES:
        return None
    p = os.path.join(outdir, stem + ".titles.json")
    with open(p, "w", encoding="utf-8") as fh:
        json.dump(dict(sorted(FIG_TITLES.items())), fh, ensure_ascii=False, indent=1)
        fh.write("\n")
    return p


def save(fig, outdir, stem, also_png=True, png_dpi=400):
    os.makedirs(outdir, exist_ok=True)
    dump_titles(outdir, stem)
    from publication_typography import enlarge_labels

    enlarge_labels(fig, stem, outdir)
    pdf = os.path.join(outdir, stem + ".pdf")
    fig.savefig(pdf, format="pdf", facecolor="white", metadata=PDF_META)
    out = [pdf]
    if also_png:
        png = os.path.join(outdir, stem + ".png")
        fig.savefig(png, format="png", dpi=png_dpi, facecolor="white")
        out.append(png)
    return out
