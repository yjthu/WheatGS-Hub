"""Increase publication label sizes with rendered bounds as layout constraints."""
from pathlib import Path
import json
import os
import re

import numpy as np
from matplotlib.text import Text

FIGURE_TARGETS = {
    "Fig1_overview": (7.6, 1.17),
    "Fig2_governance": (7.3, 1.26),
    "Fig3_model_library": (7.5, 1.25),
    "Fig4_evaluation": (7.5, 1.24),
    "Fig5_match": (7.4, 1.23),
    "Fig6_merge": (7.5, 1.22),
    "FigS1_assets": (7.6, 1.28),
    "FigS2_phenotype": (7.5, 1.23),
    "FigS3_dnngp": (7.6, 1.31),
    "FigS4_coverage": (7.3, 1.22),
    "FigS4_criteria": (7.5, 1.25),
}


def _bounds(artist, renderer):
    return np.asarray(artist.get_window_extent(renderer).extents, dtype=float)


def _overlap(box, others):
    left = np.maximum(box[:2], others[:, :2])
    right = np.minimum(box[2:], others[:, 2:])
    return np.maximum(right - left, 0).prod(axis=1)


def enlarge_labels(fig, stem, outdir):
    """Use each label's available space without introducing text collisions."""
    if stem not in FIGURE_TARGETS or os.environ.get("FIG_TYPOGRAPHY", "1") == "0":
        return
    target, limit = FIGURE_TARGETS[stem]
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    page = np.asarray(fig.bbox.extents)
    point = fig.dpi / 72
    axes_labels = {label for ax in fig.axes if ax.axison for label in (
        ax.xaxis.label, ax.yaxis.label, *ax.get_xticklabels(), *ax.get_yticklabels()
    )}
    legend_labels = {
        label for ax in fig.axes if ax.get_legend() is not None
        for label in ax.get_legend().get_texts()
    } | {label for legend in fig.legends for label in legend.get_texts()}
    artists = []
    boxes = []
    for artist in fig.findobj(match=Text):
        if not artist.get_visible() or not artist.get_text().strip():
            continue
        box = _bounds(artist, renderer)
        if not np.isfinite(box).all() or np.any(box[2:] <= box[:2]):
            continue
        if np.any(box[2:] <= page[:2]) or np.any(box[:2] >= page[2:]):
            continue
        artists.append(artist)
        boxes.append(box)
    if not boxes:
        return
    reference = np.stack(boxes)
    occupied = reference.copy()
    before = [artist.get_fontsize() for artist in artists]
    priority = sorted(range(len(artists)), key=lambda i: (
        artists[i] not in axes_labels and artists[i] not in legend_labels, before[i]
    ))
    for i in priority:
        artist = artists[i]
        original = before[i]
        if original < 4.4 or original >= 10:
            continue
        raw = artist.get_text().strip()
        if stem == "Fig3_model_library" and re.fullmatch(r"[−-]?0\.\d{3}", raw):
            continue  # Small cells keep the original three-decimal values legible.
        is_panel_letter = len(raw) == 1 and raw in "abcdefghijkl" and artist.get_weight() in ("bold", 700)
        upper = min(max(target, 9.1 if is_panel_letter else target), original * limit)
        if upper - original < 0.18:
            continue
        peers = np.arange(len(artists)) != i
        padding_pt = 1.8 if stem in {"Fig2_governance", "Fig3_model_library"} else 0.0
        padding = np.array([-padding_pt, -0.3, padding_pt, 0.3]) * point
        previous_overlap = _overlap(reference[i] + padding, reference[peers])
        original_left = np.minimum(reference[i, :2], page[:2] + 1.4 * point)
        original_right = np.maximum(reference[i, 2:], page[2:] - 1.4 * point)
        for candidate in np.arange(round(upper, 2), original + 0.15, -0.16):
            artist.set_fontsize(float(round(candidate, 2)))
            trial = _bounds(artist, renderer)
            if np.any(trial[:2] < original_left) or np.any(trial[2:] > original_right):
                continue
            current_overlap = _overlap(trial + padding, occupied[peers])
            tolerance = 0.65 * point * point
            if np.any(current_overlap > previous_overlap + tolerance):
                continue
            occupied[i] = trial
            break
        else:
            artist.set_fontsize(original)
    if os.environ.get("FIG_TYPE_REPORT") == "1":
        after = [artist.get_fontsize() for artist in artists]
        report = {
            "figure": stem,
            "labels_inspected": len(artists),
            "labels_enlarged": sum(new > old for old, new in zip(before, after)),
            "median_before_pt": round(float(np.median(before)), 2),
            "median_after_pt": round(float(np.median(after)), 2),
            "axis_and_legend_labels_enlarged": sum(
                artist in (axes_labels | legend_labels) and new > old
                for artist, old, new in zip(artists, before, after)
            ),
        }
        path = Path(outdir) / (stem + ".typography.json")
        path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
