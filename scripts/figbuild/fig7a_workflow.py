# -*- coding: utf-8 -*-
"""Fig. 7a: six stages of the external-panel workflow."""
import os
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle, Circle, Polygon

import argparse as _ap
_parser = _ap.ArgumentParser(description=__doc__)
_parser.add_argument("--out", default=".", help="directory for inputs/outputs")
OUT = _parser.parse_args().out
MM = 1 / 25.4
W, H = 180.0, 44.0
DY = -20.0

INK, MUTE, FAINT = "#12283f", "#5a6672", "#9aa7b3"
RULE, ACC, WARN, TINT = "#dfe4ea", "#1b3f66", "#8a6d3b", "#fbf4ea"
FACE = "#f7f9fb"

FS_H, FS_SET, FS_RES, FS_NOTE = 6.9, 6.2, 6.7, 5.7
LH = lambda fs: fs * 1.55 * 0.3528

fig = plt.figure(figsize=(W * MM, H * MM))
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(2.0, 46.0); ax.axis("off")
plt.rcParams.update({"font.size": 6.0, "pdf.fonttype": 42, "text.color": INK})


# ---------------------------------------------------------------- icons
def _stroke(color=MUTE, lw=0.65):
    return dict(facecolor="none", edgecolor=color, lw=lw, zorder=3)

def icon_qc(cx, cy, color=MUTE):
    """A marker grid with one call missing: what genotype QC looks at."""
    for r in range(3):
        for c in range(3):
            hollow = (r == 1 and c == 2)
            ax.add_patch(Rectangle((cx - 2.6 + c * 1.85, cy + 1.9 - r * 1.85), 1.35, 1.35,
                                   facecolor="none" if hollow else color,
                                   alpha=0.55 if hollow else 0.30 + 0.1 * ((r + c) % 3),
                                   edgecolor=color if hollow else "none",
                                   lw=0.5 if hollow else 0, linestyle=(0, (1, 1)) if hollow else "-",
                                   zorder=3))

def icon_hist(cx, cy, color=MUTE):
    """A distribution whose tails are the part QC acts on."""
    heights = (1.4, 2.6, 3.6, 2.6, 1.4)
    for k, hgt in enumerate(heights):
        tail = k in (0, 4)
        ax.add_patch(Rectangle((cx - 2.6 + k * 1.15, cy - 2.0), 0.95, hgt,
                               facecolor=color, alpha=0.22 if tail else 0.55,
                               edgecolor="none", zorder=3))
    ax.plot([cx - 2.7, cx + 2.7], [cy - 2.0, cy - 2.0], color=color, lw=0.55, zorder=3)

def icon_join(cx, cy, color=MUTE):
    """Two keyed columns lining up: a join on material ID."""
    for k in range(3):
        y = cy + 1.9 - k * 1.9
        ax.add_patch(Circle((cx - 2.2, y), 0.5, facecolor=color, edgecolor="none", alpha=0.65, zorder=3))
        ax.add_patch(Circle((cx + 2.2, y), 0.5, facecolor=color, edgecolor="none", alpha=0.65, zorder=3))
        ax.plot([cx - 1.4, cx + 1.4], [y, y], color=color, lw=0.5, alpha=0.7, zorder=3)

def icon_split(cx, cy, color=MUTE):
    ax.plot([cx - 4.0, cx], [cy, cy], color=color, lw=0.8, solid_capstyle="round", zorder=3)
    ax.plot([cx, cx + 3.4], [cy, cy + 2.4], color=color, lw=0.8, solid_capstyle="round", zorder=3)
    ax.plot([cx, cx + 3.4], [cy, cy - 2.4], color=color, lw=0.8, solid_capstyle="round", zorder=3)


def icon_gate(cx, cy, color=MUTE):
    """Two overlapping circles: the intersection is the match."""
    for dx in (-0.95, 0.95):
        ax.add_patch(Circle((cx + dx, cy + 0.2), 1.85, facecolor=color, alpha=0.30,
                            edgecolor=color, lw=0.9, zorder=3))

def icon_chart(cx, cy, color=MUTE):
    """Predicted against observed: points around the one-to-one line."""
    ax.plot([cx - 2.5, cx - 2.5, cx + 2.5], [cy + 2.2, cy - 2.2, cy - 2.2], color=color, lw=0.55, zorder=3)
    ax.plot([cx - 2.2, cx + 2.2], [cy - 2.0, cy + 2.0], color=color, lw=0.5, linestyle=(0, (1.4, 1.2)),
            alpha=0.75, zorder=3)
    for dx, dy in ((-2.0, -1.3), (-1.6, -0.6), (-0.9, 0.4), (-0.2, -1.0), (0.8, 1.3), (1.6, 0.9)):
        ax.add_patch(Circle((cx + dx, cy + dy), 0.42, facecolor=color, edgecolor="none", alpha=0.8, zorder=3))

def card(x, top, w, num, label, setting, result, note="", face=FACE, edge=RULE, warm=False,
         bot=None, icon=None):
    y = top - 11.7
    ax.plot([x + 3.2, x + w - 3.2], [top - 9.4, top - 9.4], color=RULE, lw=0.6, zorder=3)
    if num:
        ax.text(x + 3.2, top - 3.4, num, fontsize=7.3, color=ACC if not warm else WARN,
                fontweight="bold", ha="left", va="center", zorder=3)
    if icon and not num:
        icon(x + 4.9, top - 4.5, WARN if warm else MUTE)
    for li, line in enumerate(label.upper().split("\n")):
        ax.text(x + (9.0 if (icon and not num) else (8.0 if num else 3.2)),
                top - (3.0 if "\n" in label else 4.5) - 3.0 * li,
                line, fontsize=FS_H, color=MUTE, ha="left", va="center", zorder=3)
    if icon and num:
        icon(x + w - 6.8, top - 3.8, WARN if warm else MUTE)
    if setting:
        ax.text(x + 3.2, y, setting, fontsize=FS_SET, color=MUTE, ha="left", va="top",
                linespacing=1.5, zorder=3)
        y -= LH(FS_SET) * (setting.count("\n") + 1) + 1.8
    ax.text(x + 3.2, y, result, fontsize=FS_RES, color=INK, ha="left", va="top",
            linespacing=1.5, zorder=3)
    y -= LH(FS_RES) * (result.count("\n") + 1) + 1.4
    if note:
        ax.text(x + 3.2, y, note, fontsize=FS_NOTE, color=FAINT, ha="left", va="top",
                linespacing=1.5, zorder=3)
        y -= LH(FS_NOTE) * (note.count("\n") + 1)
    h = top - (y - 3.2)
    if bot is not None:
        h = top - bot
    ax.add_patch(FancyBboxPatch((x, top - h), w, h, boxstyle="round,pad=0,rounding_size=2.0",
                                facecolor=face, edgecolor=edge, lw=0.9, zorder=2))
    return dict(x=x, top=top, w=w, h=h, bot=top - h, right=x + w)

def arrow(pts, color=FAINT):
    for a, b in zip(pts[:-1], pts[1:]):
        ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=5.5, lw=0.7,
                                     color=color, shrinkA=0, shrinkB=0, zorder=3))

# ---- six stages in one row, matching the platform's tool order
FS_H, FS_SET, FS_RES, FS_NOTE = 6.7, 6.5, 7.05, 6.0
STEP, W0 = 29.4, 27.6
cards = []
SPEC = [("", "Phenotype\nQC", "BLUE per env.", "D1  4 BLUEs", "D2  86 trait × env.", "", icon_hist),
        ("", "Align", "Exact material ID", "D1  3,731 matched", "D2  142 matched", "", icon_join),
        ("", "Split", "By material", "80:20 split", "", "", icon_split),
        ("", "Genotype\nQC", "Input markers", "D1  9,045", "D2  12,502", "", icon_qc),
        ("", "Train &\nevaluate", "6 models\ntrain / val. per fold", "D1  2,388 / 597", "D2  91 / 23", "", icon_chart),
        ("", "Match &\npredict", "Coverage ≥ 0.90", "No library match", "Use fitted model", "", icon_gate)]
TOP = 36.5
def _need(setting, result, note):
    y = TOP - 11.7
    if setting:
        y -= LH(FS_SET) * (setting.count("\n") + 1) + 1.8
    y -= LH(FS_RES) * (result.count("\n") + 1) + 1.4
    if note:
        y -= LH(FS_NOTE) * (note.count("\n") + 1)
    return TOP - (y - 3.2)


H_ROW = max(_need(sp[2], "\n".join(v for v in (sp[3], sp[4]) if v), sp[5]) for sp in SPEC)
for k, (num, name, setting, r1, r2, note, ic) in enumerate(SPEC):
    x = 2.6 + k * STEP
    _res = "\n".join(v for v in (r1, r2) if v)
    cards.append(card(x, TOP, W0, num, name, setting, _res, note=note,
                      face=FACE, edge=RULE, warm=(k == 5), icon=ic, bot=TOP - H_ROW))
low = min(c["bot"] for c in cards) - 0.8
ax.set_ylim(low, 46.0)
fig.set_size_inches(W * MM, (46.0 - low) * MM)
mid = (cards[0]["top"] + cards[0]["bot"]) / 2.0
for a, b in zip(cards[:-1], cards[1:]):
    arrow([(a["right"], mid), (b["x"], mid)])

ax.text(2.6, 41.4, "A", fontsize=9.5, color=INK, fontweight="bold", ha="left", va="bottom")
if os.environ.get("FIG_TITLES", "1") != "0":
    ax.text(8.0, 41.6, "Analysis workflow",
        fontsize=8.4, color=INK, ha="left", va="bottom")

from matplotlib.transforms import Bbox
fig.canvas.draw()
_bb = fig.get_tightbbox(fig.canvas.get_renderer())
_crop = Bbox.from_extents(0.0, _bb.y0 - 0.045, fig.get_figwidth(), _bb.y1 + 0.045)
for ext in ("pdf", "png"):
    fig.savefig(os.path.join(OUT, "Fig7a_pipeline." + ext), bbox_inches=_crop, pad_inches=0.01,
                dpi=400 if ext == "png" else None,
                metadata={"CreationDate": None} if ext == "pdf" else None)
print("wrote Fig7a")
