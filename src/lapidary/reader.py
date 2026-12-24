"""Offline inscription reader: enhance, segment, and match Noto glyph templates."""

from __future__ import annotations

import json
import unicodedata
from dataclasses import asdict, dataclass, field
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import (
    binary_closing,
    binary_erosion,
    binary_opening,
    gaussian_filter,
    grey_closing,
    grey_opening,
    label,
)

from lapidary.analyze import _line_box, clahe, enhance_inscription
from lapidary.catalog import get_script
from lapidary.fonts import cmap_for, font_key_for_char, pil_font
from lapidary.transliterate import reverse_phonetic

PATCH = 40
AUTO_SCRIPTS = (
    "latin",
    "greek",
    "runic",
    "egyptian",
    "phoenician",
    "gothic",
    "coptic",
    "old_italic",
    "ugaritic",
    "ogham",
    "lycian",
    "cypriot",
    "old_persian",
    "linear_b",
    "aramaic",
    "avestan",
    "qumran-hebrew",
    "paleo-hebrew",
    "syriac",
    "geez",
    "samaritan",
    "phoenician",
)


@dataclass
class GlyphHit:
    char: str
    confidence: float
    bbox: list[int]
    script: str


@dataclass
class ReadResult:
    script: str
    script_confidence: float
    direction: str
    unicode: str
    transliteration: str
    confidence: float
    glyphs: list[GlyphHit] = field(default_factory=list)
    mode: str = "offline"
    pronunciation_status: str = ""
    vision: dict | None = None
    notes: str = ""

    def to_dict(self) -> dict:
        payload = asdict(self)
        return payload

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, indent=2)


def _load_rgb(path: str | Path) -> np.ndarray:
    image = Image.open(path).convert("RGB")
    return np.asarray(image, dtype=np.float32) / 255.0


def _clean_mask(raw: np.ndarray) -> np.ndarray:
    raw = binary_opening(np.asarray(raw) > 0.5, iterations=1)
    raw = binary_closing(raw, iterations=1)
    labeled, count = label(raw)
    mask = np.zeros(raw.shape, dtype=np.float32)
    min_area = max(8, int(0.00006 * raw.size))
    max_area = int(0.18 * raw.size)
    for idx in range(1, count + 1):
        component = labeled == idx
        area = int(component.sum())
        if min_area <= area <= max_area:
            mask[component] = 1.0
    return reject_speckles(mask)


def reject_speckles(mask: np.ndarray) -> np.ndarray:
    """Drop marble grain and keep components that belong to the inscription."""
    boxes = _component_boxes(mask, min_area=6)
    if not boxes:
        return np.zeros_like(mask)
    max_area = max(box[4] for box in boxes)
    substantial = [box for box in boxes if box[4] >= max(12, 0.16 * max_area)]
    if not substantial:
        substantial = boxes
    med_area = float(np.median([box[4] for box in substantial]))
    med_h = float(np.median([box[3] - box[1] for box in substantial]))
    kept = np.zeros_like(mask)
    labeled, count = label(mask > 0.5)
    for idx in range(1, count + 1):
        component = labeled == idx
        ys, xs = np.where(component)
        if ys.size == 0:
            continue
        height = int(ys.max() - ys.min() + 1)
        area = int(ys.size)
        if area >= 0.10 * med_area or (height >= 0.42 * med_h and area >= 0.06 * med_area):
            kept[component] = 1.0
    return kept


def _stroke_field(gray: np.ndarray, blur: float, size: int) -> np.ndarray:
    equalized = clahe(gray)
    smooth = gaussian_filter(equalized, sigma=blur)
    dark = grey_closing(smooth, size=size) - smooth
    bright = smooth - grey_opening(smooth, size=size)
    if float(np.percentile(dark, 99)) >= float(np.percentile(bright, 99)):
        return dark.astype(np.float32)
    return bright.astype(np.float32)


def _mask_score(mask: np.ndarray, field: np.ndarray | None = None) -> float:
    labeled, count = label(mask > 0.5)
    heights: list[int] = []
    areas: list[int] = []
    for idx in range(1, count + 1):
        ys, _xs = np.where(labeled == idx)
        if ys.size < 8:
            continue
        heights.append(int(ys.max() - ys.min() + 1))
        areas.append(int(ys.size))
    if not heights:
        return -1e9
    hs = np.asarray(heights, dtype=np.float32)
    med_h = float(np.median(hs))
    similar = float(np.mean(np.abs(hs - med_h) <= 0.55 * max(med_h, 1.0)))
    coverage = float(mask.mean())
    score = similar + min(med_h, 48.0) / 60.0
    if not (0.008 <= coverage <= 0.20):
        score -= 1.6
    if not (1 <= len(heights) <= 120):
        score -= 1.4
    tiny = sum(
        1 for h, a in zip(heights, areas, strict=True) if h < 0.28 * med_h and a < 0.2 * float(np.median(areas))
    )
    score -= 0.04 * tiny
    if field is not None and mask.any():
        inside = float(field[mask > 0.5].mean())
        outside = float(field[mask < 0.5].mean())
        score += 1.8 * max(0.0, inside - outside)
    # Reward masks whose ink forms a few horizontal bands rather than speckles.
    row = mask.mean(axis=1)
    active = row > max(0.01, float(row.max()) * 0.2)
    bands = int(np.sum(active[1:] & ~active[:-1]) + (1 if active[0] else 0))
    if 1 <= bands <= 8:
        score += 0.25
    return score


def build_reader_mask(gray: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """CLAHE, top-hat / bottom-hat, and adaptive thresholding for glyph segmentation."""
    enhanced, analyze_mask = enhance_inscription(gray)
    field = _stroke_field(gray, blur=0.8, size=9)
    candidates: list[tuple[float, np.ndarray]] = []
    cleaned_analyze = reject_speckles(analyze_mask)
    candidates.append((_mask_score(cleaned_analyze, field), cleaned_analyze))
    for blur, size in ((0.7, 7), (1.0, 11), (0.55, 5)):
        stroke = _stroke_field(gray, blur=blur, size=size)
        # Adaptive threshold: a pixel is ink when it stands above its neighbourhood.
        local = gaussian_filter(stroke, sigma=6.0)
        adaptive = stroke > (local + 0.035)
        for percentile in (93.5, 95.5, 97.2):
            cut = max(0.04, float(np.percentile(stroke, percentile)))
            mask = _clean_mask((stroke > cut) | (adaptive & (stroke > cut * 0.78)))
            candidates.append((_mask_score(mask, stroke), mask))
    dark = _dark_ink_mask(gray)
    candidates.append((_mask_score(dark, field), dark))
    limestone = _limestone_mask(gray)
    candidates.append((_mask_score(limestone, field), limestone))
    refined: list[tuple[float, np.ndarray]] = []
    for _score, mask in candidates:
        cleaned = refine_inscription_mask(mask)
        refined.append((_mask_score(cleaned, field) + _coherence_score(cleaned), cleaned))
    refined.sort(key=lambda item: item[0], reverse=True)
    return enhanced, refined[0][1]


def _coherence_score(mask: np.ndarray) -> float:
    """Reward a mask whose tall strokes share one inscription band."""
    boxes = _component_boxes(mask, min_area=12)
    if not boxes:
        return -2.0
    max_h = max(box[3] - box[1] for box in boxes)
    tall = [box for box in boxes if (box[3] - box[1]) >= 0.55 * max_h]
    if not tall:
        return -1.5
    centers = np.asarray([(box[1] + box[3]) / 2 for box in tall], dtype=np.float32)
    heights = np.asarray([box[3] - box[1] for box in tall], dtype=np.float32)
    align = 1.0 - min(1.0, float(np.std(centers)) / max(float(np.median(heights)), 1.0))
    similar = 1.0 - min(1.0, float(np.std(heights)) / max(float(np.median(heights)), 1.0))
    score = 0.8 * align + 0.5 * similar
    if 1 <= len(tall) <= 48:
        score += 0.4
    else:
        score -= 0.8
    # A field of short grit with no dominant letters is not an inscription.
    if max_h < 0.08 * mask.shape[0] and len(boxes) > 12:
        score -= 1.2
    return score


def _dark_ink_mask(gray: np.ndarray) -> np.ndarray:
    """Adaptive dark-groove mask for textured limestone and granite."""
    equalized = clahe(gray)
    smooth = gaussian_filter(equalized, sigma=1.15)
    local = gaussian_filter(smooth, sigma=16.0)
    ink = smooth < (local - 0.06)
    return _clean_mask(ink)


def _limestone_mask(gray: np.ndarray) -> np.ndarray:
    """Stronger dark-groove mask for high-relief limestone grain."""
    equalized = clahe(gray)
    smooth = gaussian_filter(equalized, sigma=1.25)
    local = gaussian_filter(smooth, sigma=22.0)
    ink = smooth < (local - 0.10)
    return reject_speckles(_clean_mask(ink))


def refine_inscription_mask(mask: np.ndarray) -> np.ndarray:
    """Keep letter-scale strokes and drop stone grit outside the inscription bands."""
    mask = reject_speckles(mask)
    boxes = _component_boxes(mask, min_area=8)
    if len(boxes) >= 3:
        areas = np.asarray([box[4] for box in boxes], dtype=np.float32)
        heights = np.asarray([box[3] - box[1] for box in boxes], dtype=np.float32)
        order = np.argsort(areas)[::-1]
        top = order[: max(3, len(order) // 5)]
        ref_h = float(np.median(heights[top]))
        ref_area = float(np.median(areas[top]))
        if ref_h >= 8:
            labeled, count = label(mask > 0.5)
            tall_boxes = [
                box for box in boxes if (box[3] - box[1]) >= 0.55 * ref_h
            ]
            kept = np.zeros_like(mask)
            for idx in range(1, count + 1):
                component = labeled == idx
                ys, xs = np.where(component)
                if ys.size == 0:
                    continue
                height = int(ys.max() - ys.min() + 1)
                width = int(xs.max() - xs.min() + 1)
                x0, x1 = int(xs.min()), int(xs.max()) + 1
                y0, y1 = int(ys.min()), int(ys.max()) + 1
                attached = False
                for tall in tall_boxes:
                    overlap = _overlap_1d(x0, x1, tall[0], tall[2])
                    gap = max(0, max(y0, tall[1]) - min(y1, tall[3]))
                    if overlap >= 0.35 * min(width, tall[2] - tall[0]) and gap <= 0.22 * ref_h:
                        attached = True
                        break
                if (
                    height >= 0.36 * ref_h
                    or (height >= 0.26 * ref_h and ys.size >= 0.10 * ref_area)
                    or attached
                ):
                    kept[component] = 1.0
            mask = kept
    return reject_speckles(mask)


def _component_boxes(mask: np.ndarray, min_area: int = 8) -> list[list[int]]:
    labeled, count = label(mask > 0.5)
    boxes: list[list[int]] = []
    for idx in range(1, count + 1):
        ys, xs = np.where(labeled == idx)
        if ys.size < min_area:
            continue
        boxes.append([int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1, int(ys.size)])
    return boxes


def _union(a: list[int], b: list[int]) -> list[int]:
    return [min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3]), a[4] + b[4]]


def _overlap_1d(a0: int, a1: int, b0: int, b1: int) -> int:
    return max(0, min(a1, b1) - max(a0, b0))


def _cluster_fragments(boxes: list[list[int]], scale: float) -> list[list[int]]:
    """Join stroke fragments that belong to one glyph, without fusing neighbours."""
    if not boxes:
        return []
    widths = [max(1, box[2] - box[0]) for box in boxes]
    heights = [max(1, box[3] - box[1]) for box in boxes]
    glyph_w = float(np.median(widths))
    glyph_h = float(np.median(heights))
    scale = max(scale, glyph_h, 8.0)
    boxes = sorted(boxes, key=lambda b: (b[0], b[1]))
    changed = True
    while changed:
        changed = False
        merged: list[list[int]] = []
        used = [False] * len(boxes)
        for i, box in enumerate(boxes):
            if used[i]:
                continue
            current = box[:]
            used[i] = True
            for j in range(i + 1, len(boxes)):
                if used[j]:
                    continue
                other = boxes[j]
                gap_x = max(0, max(current[0], other[0]) - min(current[2], other[2]))
                overlap_x = _overlap_1d(current[0], current[2], other[0], other[2])
                overlap_y = _overlap_1d(current[1], current[3], other[1], other[3])
                h1 = current[3] - current[1]
                h2 = other[3] - other[1]
                w1 = current[2] - current[0]
                w2 = other[2] - other[0]
                complete_a = h1 >= 0.62 * glyph_h and w1 >= 0.45 * glyph_w
                complete_b = h2 >= 0.62 * glyph_h and w2 >= 0.45 * glyph_w
                # Fragments of one sign overlap in x, or sit a few pixels apart.
                same_column = overlap_x >= 0.28 * min(w1, w2)
                close = gap_x <= max(2.0, 0.18 * glyph_w) and overlap_y >= 0.18 * min(h1, h2)
                stacked = overlap_x >= 0.35 * min(w1, w2) and (
                    max(current[1], other[1]) - min(current[3], other[3]) <= 0.22 * scale
                )
                if complete_a and complete_b and not same_column:
                    continue
                if same_column or close or stacked:
                    current = _union(current, other)
                    used[j] = True
                    changed = True
            merged.append(current)
        boxes = merged
    return boxes


def _split_wide(mask: np.ndarray, box: list[int], median_w: float) -> list[list[int]]:
    x0, y0, x1, y1, _area = box
    width = x1 - x0
    if median_w <= 0 or width < 1.48 * median_w:
        return [box]
    band = mask[y0:y1, x0:x1] > 0.5
    proj = band.mean(axis=0)
    cuts = [0]
    cursor = int(0.55 * median_w)
    while cursor < width - int(0.42 * median_w):
        window = proj[cursor : min(width, cursor + int(0.75 * median_w))]
        if window.size == 0:
            break
        cut = cursor + int(np.argmin(window))
        if cut - cuts[-1] >= 0.42 * median_w and (
            proj[cut] <= 0.42 * max(float(proj.max()), 1e-3) or cut - cuts[-1] >= 1.2 * median_w
        ):
            cuts.append(cut)
            cursor = cut + int(0.42 * median_w)
        else:
            cursor += 1
    cuts.append(width)
    pieces: list[list[int]] = []
    for start, end in zip(cuts, cuts[1:], strict=False):
        if end - start < 3:
            continue
        sub = band[:, start:end]
        ys, xs = np.where(sub)
        if ys.size < 8:
            continue
        pieces.append(
            [
                x0 + start + int(xs.min()),
                y0 + int(ys.min()),
                x0 + start + int(xs.max()) + 1,
                y0 + int(ys.max()) + 1,
                int(ys.size),
            ]
        )
    return pieces or [box]


def _close_gaps(active: np.ndarray, radius: int) -> np.ndarray:
    """Fill short holes in a 1-D occupancy mask so thin stems stay inside a glyph."""
    if radius <= 0 or active.size == 0:
        return active
    closed = active.copy()
    n = len(active)
    i = 0
    while i < n:
        if closed[i]:
            i += 1
            continue
        j = i
        while j < n and not closed[j]:
            j += 1
        if i > 0 and j < n and (j - i) <= radius:
            closed[i:j] = True
        i = j
    return closed


def _projection_runs(active: np.ndarray, min_gap: int) -> list[tuple[int, int]]:
    runs: list[tuple[int, int]] = []
    start = None
    gap = 0
    for i, flag in enumerate(active):
        if flag:
            if start is None:
                start = i
            gap = 0
        elif start is not None:
            gap += 1
            if gap >= min_gap:
                runs.append((start, i - gap + 1))
                start = None
                gap = 0
    if start is not None:
        runs.append((start, len(active)))
    return runs


def _split_run(proj: np.ndarray, start: int, end: int, expected_w: float) -> list[tuple[int, int]]:
    width = end - start
    if expected_w <= 2 or width <= 1.55 * expected_w:
        return [(start, end)]
    peak = max(float(proj[start:end].max()), 1e-3)
    pieces: list[tuple[int, int]] = []
    cursor = start
    while end - cursor > 1.55 * expected_w:
        lo = cursor + int(0.42 * expected_w)
        hi = min(end - int(0.38 * expected_w), cursor + int(1.40 * expected_w))
        if hi <= lo:
            break
        cut = lo + int(np.argmin(proj[lo:hi]))
        if cut - cursor < 0.38 * expected_w:
            break
        # Internal strokes, such as the valley of ᛖ, stay inside one glyph.
        if float(proj[cut]) > 0.30 * peak and (end - cursor) < 2.15 * expected_w:
            break
        pieces.append((cursor, cut))
        cursor = cut
    pieces.append((cursor, end))
    return pieces


def _boxes_from_runs(mask: np.ndarray, y0: int, y1: int, runs: list[tuple[int, int]], min_h: float) -> list[list[int]]:
    boxes: list[list[int]] = []
    band = mask[y0:y1] > 0.5
    for start, end in runs:
        sub = band[:, start:end]
        ys, xs = np.where(sub)
        if ys.size < 10:
            continue
        height = int(ys.max() - ys.min() + 1)
        if height < min_h:
            continue
        boxes.append(
            [
                start + int(xs.min()),
                y0 + int(ys.min()),
                start + int(xs.max()) + 1,
                y0 + int(ys.max()) + 1,
                int(ys.size),
            ]
        )
    return boxes


def segment_reader_lines(mask: np.ndarray) -> list[dict[str, int]]:
    """Find inscription lines, closing thin outline rows that split a carved letter."""
    if mask.size == 0 or not mask.any():
        return []
    row = gaussian_filter(mask.mean(axis=1), sigma=1.15)
    peak = float(row.max())
    active = row > max(0.006, peak * 0.10)
    active = _close_gaps(active, radius=max(3, mask.shape[0] // 45))
    runs = _projection_runs(active, min_gap=max(4, mask.shape[0] // 42))
    lines: list[dict[str, int]] = []
    for y0, y1 in runs:
        if y1 - y0 < 6:
            continue
        box = _line_box(mask, y0, y1)
        if box["x1"] > box["x0"] and box["y1"] > box["y0"]:
            lines.append(box)
    return _merge_lines(lines)


def _grow_boxes(mask: np.ndarray, boxes: list[list[int]], y0: int, y1: int) -> list[list[int]]:
    """Extend a glyph box through detached stems that stay inside its columns."""
    grown: list[list[int]] = []
    for box in boxes:
        x0, _by0, x1, _by1, _area = box
        sub = mask[y0:y1, x0:x1] > 0.5
        ys, xs = np.where(sub)
        if ys.size < 10:
            grown.append(box)
            continue
        grown.append(
            [
                x0 + int(xs.min()),
                y0 + int(ys.min()),
                x0 + int(xs.max()) + 1,
                y0 + int(ys.max()) + 1,
                int(ys.size),
            ]
        )
    return grown


def _merge_stacked(boxes: list[list[int]], line_h: float) -> list[list[int]]:
    """Join a detached base or stem that belongs to the glyph above it."""
    if len(boxes) < 2:
        return boxes
    boxes = [box[:] for box in boxes]
    changed = True
    while changed:
        changed = False
        merged: list[list[int]] = []
        used = [False] * len(boxes)
        for i, box in enumerate(boxes):
            if used[i]:
                continue
            current = box[:]
            used[i] = True
            for j in range(i + 1, len(boxes)):
                if used[j]:
                    continue
                other = boxes[j]
                overlap = _overlap_1d(current[0], current[2], other[0], other[2])
                min_w = max(1, min(current[2] - current[0], other[2] - other[0]))
                gap = max(0, max(current[1], other[1]) - min(current[3], other[3]))
                if overlap >= 0.40 * min_w and gap <= max(4.0, 0.20 * line_h):
                    current = _union(current, other)
                    used[j] = True
                    changed = True
            merged.append(current)
        boxes = merged
    return boxes


def _merge_lines(lines: list[dict[str, int]]) -> list[dict[str, int]]:
    if not lines:
        return []
    heights = [max(1, line["y1"] - line["y0"]) for line in lines]
    tall = float(np.median(sorted(heights)[len(heights) // 2 :])) if heights else 8.0
    kept = [line for line, height in zip(lines, heights, strict=True) if height >= 0.42 * tall or len(lines) == 1]
    if not kept:
        kept = lines
    merged = [dict(kept[0])]
    for line in kept[1:]:
        prev = merged[-1]
        gap = line["y0"] - prev["y1"]
        if gap <= max(4, int(0.28 * max(prev["y1"] - prev["y0"], 8))):
            prev["x0"] = min(prev["x0"], line["x0"])
            prev["x1"] = max(prev["x1"], line["x1"])
            prev["y1"] = max(prev["y1"], line["y1"])
        else:
            merged.append(dict(line))
    return merged


def segment_glyphs(mask: np.ndarray, direction: str) -> list[list[list[int]]]:
    """Return glyph boxes grouped into lines or columns, in visual order."""
    if direction == "vertical":
        return _segment_columns(mask)
    lines = segment_reader_lines(mask)
    if not lines and mask.any():
        lines = [{"x0": 0, "y0": 0, "x1": mask.shape[1], "y1": mask.shape[0]}]
    grouped: list[list[list[int]]] = []
    for line in lines:
        raw_h = max(8, line["y1"] - line["y0"])
        y0 = max(0, line["y0"] - 2)
        # Include descenders such as the tail of Q.
        y1 = min(mask.shape[0], line["y1"] + int(0.32 * raw_h))
        band = mask[y0:y1] > 0.5
        if not band.any():
            continue
        proj = band.mean(axis=0)
        active = _close_gaps(proj > 0.012, radius=max(2, raw_h // 18))
        min_gap = max(3, int(0.06 * raw_h))
        runs = _projection_runs(active, min_gap)
        widths = [end - start for start, end in runs if end - start >= 3]
        substantial = [width for width in widths if width >= 0.28 * raw_h]
        expected = float(np.median(substantial or widths)) if widths else float(raw_h)
        expected = max(expected, 0.42 * raw_h)
        # If most runs are single letters, the median is a good width prior.
        if widths and expected > 1.15 * raw_h:
            expected = 0.78 * raw_h
        split_runs: list[tuple[int, int]] = []
        for start, end in runs:
            split_runs.extend(_split_run(proj, start, end, expected))
        boxes = _boxes_from_runs(mask, y0, y1, split_runs, min_h=0.18 * raw_h)
        boxes = _merge_stacked(boxes, raw_h)
        boxes = _grow_boxes(mask, boxes, y0, y1)
        boxes.sort(key=lambda b: b[0])
        if boxes:
            grouped.append(boxes)
    return grouped


def _segment_columns(mask: np.ndarray) -> list[list[list[int]]]:
    col = mask.mean(axis=0)
    active = _close_gaps(col > max(0.01, float(col.max()) * 0.18), radius=2)
    columns = _projection_runs(active, min_gap=max(3, mask.shape[1] // 80))
    grouped: list[list[list[int]]] = []
    for x0, x1 in columns:
        band = mask[:, x0:x1] > 0.5
        if not band.any():
            continue
        proj = band.mean(axis=1)
        row_active = _close_gaps(proj > 0.012, radius=2)
        runs = _projection_runs(row_active, min_gap=max(3, (x1 - x0) // 8))
        boxes: list[list[int]] = []
        for start, end in runs:
            sub = band[start:end]
            ys, xs = np.where(sub)
            if ys.size < 10:
                continue
            boxes.append(
                [
                    x0 + int(xs.min()),
                    start + int(ys.min()),
                    x0 + int(xs.max()) + 1,
                    start + int(ys.max()) + 1,
                    int(ys.size),
                ]
            )
        boxes.sort(key=lambda b: b[1])
        if boxes:
            grouped.append(boxes)
    return grouped


def _resize(patch: np.ndarray, height: int, width: int) -> np.ndarray:
    image = Image.fromarray(np.clip(patch * 255.0, 0, 255).astype(np.uint8))
    image = image.resize((max(1, width), max(1, height)), Image.Resampling.BILINEAR)
    return np.asarray(image, dtype=np.float32) / 255.0


def normalize_patch(patch: np.ndarray, size: int = PATCH) -> tuple[np.ndarray, float]:
    height, width = patch.shape
    scale = (size - 4) / max(height, width, 1)
    nh = max(1, int(round(height * scale)))
    nw = max(1, int(round(width * scale)))
    resized = _resize(patch.astype(np.float32), nh, nw)
    canvas = np.zeros((size, size), dtype=np.float32)
    y0 = (size - nh) // 2
    x0 = (size - nw) // 2
    canvas[y0 : y0 + nh, x0 : x0 + nw] = resized
    vector = canvas - float(canvas.mean())
    norm = float(np.linalg.norm(vector))
    return vector / (norm + 1e-8), width / max(height, 1)


def _render_template(ch: str, key: str, size: int = 56, outline: bool = False) -> np.ndarray:
    font = pil_font(key, size)
    image = Image.new("L", (size * 3, size * 3), 0)
    draw = ImageDraw.Draw(image)
    draw.text((size, size), ch, font=font, fill=255)
    arr = np.asarray(image, dtype=np.float32) / 255.0
    ink = arr > 0.18
    if outline and ink.any():
        ink = np.logical_xor(ink, binary_erosion(ink, iterations=1))
        arr = ink.astype(np.float32)
    if not ink.any():
        return arr
    ys, xs = np.where(ink)
    return arr[int(ys.min()) : int(ys.max()) + 1, int(xs.min()) : int(xs.max()) + 1]


def _parse_ranges(block: str) -> list[tuple[int, int]]:
    ranges: list[tuple[int, int]] = []
    for part in block.replace("/", " ").split():
        if ".." not in part or not part.startswith("U+"):
            continue
        left, right = part.split("..", 1)
        try:
            ranges.append((int(left[2:], 16), int(right[2:], 16)))
        except ValueError:
            continue
    return ranges


def script_charset(script_id: str) -> list[str]:
    info = get_script(script_id)
    script_id = info.id
    if info.font_key == "svg":
        return []
    if info.id == "paleo-hebrew":
        from lapidary.vector_scripts import paleo_charset

        return paleo_charset()
    if info.id == "oracle-bone":
        from lapidary.vector_scripts import oracle_charset

        return oracle_charset()
    cmap = cmap_for(info.font_key)
    chars: list[str] = []
    if script_id == "latin":
        # Roman lapidary capitals; lowercase is not the carved inscription hand.
        points = list(range(ord("A"), ord("Z") + 1))
    elif script_id == "greek":
        points = list(range(0x0370, 0x0400)) + list(range(0x1F00, 0x2000))
    elif script_id == "coptic":
        points = list(range(0x2C80, 0x2D00)) + list(range(0x03E2, 0x03F0))
    else:
        points = []
        for start, end in _parse_ranges(info.unicode_block):
            points.extend(range(start, end + 1))
        if not points:
            points = [cp for cp in cmap if cp > 0x20]
    for cp in points:
        if cp not in cmap:
            continue
        ch = chr(cp)
        category = unicodedata.category(ch)
        # Match letters and syllabic signs. Accents and punctuation are not glyphs.
        if category[0] != "L" and script_id not in {"egyptian", "cuneiform", "linear_a", "linear_b", "phaistos"}:
            continue
        if category.startswith("C") or ch.isspace():
            continue
        chars.append(ch)
    return chars


@lru_cache(maxsize=64)
def script_templates(script_id: str) -> tuple[tuple[str, np.ndarray, float], ...]:
    info = get_script(script_id)
    script_id = info.id
    templates: list[tuple[str, np.ndarray, float]] = []
    if info.id in {"paleo-hebrew", "oracle-bone"}:
        from lapidary.vector_scripts import raster_oracle_bone, raster_paleo_hebrew

        for ch in script_charset(script_id):
            if info.id == "paleo-hebrew":
                glyph = raster_paleo_hebrew(ch, 96, 96, margin=0.08)
            else:
                glyph = raster_oracle_bone(ch, 72, 72, margin=0.08)
            ink = glyph.mask > 0.18
            if not ink.any():
                continue
            ys, xs = np.where(ink)
            patch = glyph.mask[int(ys.min()) : int(ys.max()) + 1, int(xs.min()) : int(xs.max()) + 1]
            vector, aspect = normalize_patch(patch)
            templates.append((ch, vector, aspect))
            templates.append((ch, vector, aspect))
        return tuple(templates)
    for ch in script_charset(script_id):
        key = font_key_for_char(ch, info.font_key) or info.font_key
        for outline in (False, True):
            try:
                patch = _render_template(ch, key, outline=outline)
            except OSError:
                continue
            if patch.size == 0 or float(np.max(patch)) < 0.1:
                continue
            vector, aspect = normalize_patch(patch)
            templates.append((ch, vector, aspect))
    return tuple(templates)


def _rank_patch(patch: np.ndarray, script_id: str) -> list[tuple[float, str]]:
    vector, aspect = normalize_patch(patch)
    ranked: list[tuple[float, str]] = []
    for ch, template, tmpl_aspect in script_templates(script_id):
        ncc = float(np.dot(vector.ravel(), template.ravel()))
        aspect_score = 1.0 - min(1.0, abs(np.log((aspect + 1e-3) / (tmpl_aspect + 1e-3))))
        score = 0.84 * ncc + 0.16 * aspect_score
        ranked.append((score, ch))
    ranked.sort(reverse=True)
    return ranked


def _prefer_epigraphic(script_id: str, ranked: list[tuple[float, str]]) -> tuple[float, str]:
    best_score, best_char = ranked[0]
    if script_id not in {"latin", "greek"}:
        return best_score, best_char

    def canon(ch: str) -> str:
        folded = unicodedata.normalize("NFD", ch)
        base = "".join(part for part in folded if unicodedata.category(part) != "Mn")
        if base == "ϒ":
            return "Υ"
        return base.upper()

    # Keep a lowercase polytonic reading when that template already wins.
    if best_char.isalpha() and best_char.islower():
        return best_score, best_char
    target = canon(best_char)
    chosen_score, chosen = best_score, best_char
    for score, ch in ranked:
        if best_score - score > 0.12:
            break
        if ch == target or (len(ch) == 1 and ch.isupper() and canon(ch) == target):
            chosen_score, chosen = score, ch
            break
    return chosen_score, chosen


@lru_cache(maxsize=64)
def _stretch_templates(script_id: str, size: int = 56) -> tuple[tuple[str, np.ndarray], ...]:
    info = get_script(script_id)
    packed: list[tuple[str, np.ndarray]] = []
    seen: set[str] = set()
    for ch in script_charset(script_id):
        if ch in seen:
            continue
        seen.add(ch)
        key = font_key_for_char(ch, info.font_key) or info.font_key
        try:
            template = _render_template(ch, key, outline=False)
        except OSError:
            continue
        if template.size == 0 or float(np.max(template)) < 0.1:
            continue
        stretched = _resize(template.astype(np.float32), size, size)
        vector = stretched - float(stretched.mean())
        norm = float(np.linalg.norm(vector))
        packed.append((ch, vector / (norm + 1e-8)))
    return tuple(packed)


def _stretch_scores(patch: np.ndarray, script_id: str, size: int = 56) -> dict[str, float]:
    if patch.size == 0 or float(np.max(patch)) <= 0:
        return {}
    stretched = _resize(np.clip(patch, 0, 1).astype(np.float32), size, size)
    vector = stretched - float(stretched.mean())
    norm = float(np.linalg.norm(vector))
    vector = vector / (norm + 1e-8)
    return {ch: float(np.dot(vector.ravel(), template.ravel())) for ch, template in _stretch_templates(script_id, size)}


def match_glyph(
    patch: np.ndarray,
    script_id: str,
    stroke_patch: np.ndarray | None = None,
) -> tuple[str, float]:
    ranked = _rank_patch(patch, script_id)
    if not ranked:
        return "?", 0.0
    ncc_score, ncc_char = _prefer_epigraphic(script_id, ranked)
    ncc_conf = float(np.clip((ncc_score + 0.05) / 1.05, 0.0, 1.0))
    chosen, confidence = ncc_char, ncc_conf
    # Outline grooves can lose to a look-alike under plain NCC. Re-rank weak hits
    # by stretching the crop onto the filled Noto template.
    if ncc_conf < 0.84:
        mask_stretch = _stretch_scores(patch, script_id)
        stroke_stretch = _stretch_scores(stroke_patch, script_id) if stroke_patch is not None else {}
        ncc_map: dict[str, float] = {}
        for score, ch in ranked:
            ncc_map[ch] = max(ncc_map.get(ch, -1.0), score)
        chars = {ch for _score, ch in ranked[:16]}
        if mask_stretch:
            chars.update(sorted(mask_stretch, key=mask_stretch.get, reverse=True)[:6])
        combined: list[tuple[float, str]] = []
        for ch in chars:
            score = 0.35 * ncc_map.get(ch, 0.0) + 0.65 * mask_stretch.get(ch, 0.0)
            if stroke_stretch:
                score = (
                    0.30 * ncc_map.get(ch, 0.0)
                    + 0.30 * mask_stretch.get(ch, 0.0)
                    + 0.40 * stroke_stretch.get(ch, 0.0)
                )
            combined.append((score, ch))
        combined.sort(reverse=True)
        if combined and combined[0][0] >= 0.42:
            chosen = combined[0][1]
            confidence = float(np.clip((combined[0][0] + 0.15) / 1.15, 0.0, 1.0))
    if script_id == "greek":
        stroke_stretch = (
            _stretch_scores(stroke_patch, script_id)
            if stroke_patch is not None
            else _stretch_scores(patch, script_id)
        )
        chosen, confidence = _disambiguate_greek_round(chosen, confidence, stroke_stretch)
    if script_id == "latin":
        chosen = _canonical_capital(chosen)
        confidence = max(confidence, ncc_conf if chosen == _canonical_capital(ncc_char) else confidence)
    elif script_id == "greek":
        chosen = _canonical_greek(chosen)
    if script_id == "latin" and chosen in {"O", "C", "G", "U"} and _has_descender(patch):
        stretch = _stretch_scores(patch, "latin")
        if stretch.get("Q", -1.0) + 0.01 >= stretch.get(chosen, -1.0):
            chosen, confidence = "Q", max(confidence, 0.72)
    return chosen, confidence


def _canonical_greek(ch: str) -> str:
    folded = unicodedata.normalize("NFD", ch)
    base = "".join(part for part in folded if unicodedata.category(part) != "Mn")
    if base in {"ϒ", "ϓ", "ϔ"}:
        return "Υ" if ch[:1].isupper() else "υ"
    return base or ch


def _canonical_capital(ch: str) -> str:
    if ch == "ϒ":
        return "Υ"
    folded = unicodedata.normalize("NFD", ch)
    base = "".join(part for part in folded if unicodedata.category(part) != "Mn")
    if base == "ϒ":
        return "Υ"
    if len(base) == 1 and base.isalpha():
        return base.upper()
    return ch


def _has_descender(patch: np.ndarray) -> bool:
    ink = np.asarray(patch) > 0.5
    if ink.size == 0 or not ink.any():
        return False
    height = ink.shape[0]
    bowl = ink[: max(1, int(0.78 * height))]
    tail = ink[int(0.78 * height) :]
    if not bowl.any() or not tail.any():
        return False
    bowl_rows = np.where(bowl.any(axis=1))[0]
    if bowl_rows.size == 0:
        return False
    bowl_bottom = int(bowl_rows.max())
    # A Q tail continues below the round bowl and stays narrower than the bowl.
    bowl_width = int(bowl[bowl_bottom].sum()) if bowl_bottom < bowl.shape[0] else int(bowl.any(axis=0).sum())
    tail_width = int(tail.any(axis=0).sum())
    return tail_width <= max(3, int(0.55 * max(bowl_width, 1))) and float(tail.mean()) > 0.01


def _disambiguate_greek_round(chosen: str, confidence: float, stroke_stretch: dict[str, float]) -> tuple[str, float]:
    theta = max(stroke_stretch.get("Θ", -1.0), stroke_stretch.get("θ", -1.0))
    omicron = max(stroke_stretch.get("Ο", -1.0), stroke_stretch.get("ο", -1.0))
    if chosen in {"Ο", "ο", "ϴ", "θ", "Θ", "ϲ"}:
        if theta >= omicron + 0.08:
            return "Θ", float(np.clip(0.55 + 0.4 * max(theta, 0.0), 0.0, 1.0))
        if omicron >= theta + 0.04:
            return "Ο", float(np.clip(0.55 + 0.4 * max(omicron, 0.0), 0.0, 1.0))
    return chosen, confidence


def _glyph_patch(mask: np.ndarray, enhanced: np.ndarray, box: list[int]) -> np.ndarray:
    x0, y0, x1, y1, _area = box
    pad = 1
    y0 = max(0, y0 - pad)
    x0 = max(0, x0 - pad)
    y1 = min(mask.shape[0], y1 + pad)
    x1 = min(mask.shape[1], x1 + pad)
    ink = mask[y0:y1, x0:x1]
    if float(ink.mean()) < 0.04:
        ink = 1.0 - enhanced[y0:y1, x0:x1]
    return ink


def _line_direction(direction: str, line_index: int) -> str:
    if direction == "boustrophedon":
        return "rtl" if line_index % 2 else "ltr"
    if direction == "rtl":
        return "rtl"
    return "ltr"


def _assemble(lines: list[list[GlyphHit]], direction: str) -> tuple[str, list[GlyphHit]]:
    ordered: list[GlyphHit] = []
    rows: list[str] = []
    if direction == "vertical":
        # Egyptian columns are read right to left; glyphs top to bottom.
        columns = list(reversed(lines))
        for column in columns:
            column_hits = sorted(column, key=lambda hit: hit.bbox[1])
            ordered.extend(column_hits)
            rows.append("".join(hit.char for hit in column_hits))
        return "\n".join(rows), ordered
    for index, line in enumerate(lines):
        reading = _line_direction(direction, index)
        hits = sorted(line, key=lambda hit: hit.bbox[0], reverse=(reading == "rtl"))
        chars: list[str] = []
        prev = None
        widths = [hit.bbox[2] - hit.bbox[0] for hit in hits] or [1]
        median_w = float(np.median(widths))
        visual = sorted(line, key=lambda hit: hit.bbox[0])
        gaps = []
        for left, right in zip(visual, visual[1:], strict=False):
            gaps.append(right.bbox[0] - left.bbox[2])
        typical_gap = float(np.median(gaps)) if gaps else 0.0
        space_gap = max(typical_gap * 1.85, median_w * 0.55, 8.0)
        for hit in hits:
            if prev is not None:
                gap = abs(hit.bbox[0] - prev.bbox[2]) if reading == "ltr" else abs(prev.bbox[0] - hit.bbox[2])
                if gap >= space_gap:
                    chars.append(" ")
            chars.append(hit.char)
            ordered.append(hit)
            prev = hit
        rows.append("".join(chars))
    return "\n".join(rows), ordered


def detect_direction(mask: np.ndarray, requested: str, script_id: str) -> str:
    if requested != "auto":
        return requested
    info = get_script(script_id)
    lines = segment_reader_lines(mask)
    boxes = _component_boxes(mask)
    if len(boxes) >= 2:
        xs = np.array([(b[0] + b[2]) / 2 for b in boxes])
        ys = np.array([(b[1] + b[3]) / 2 for b in boxes])
        if float(np.std(xs)) < 0.55 * float(np.std(ys) + 1e-3) and len(lines) <= 1:
            return "vertical"
    return info.default_direction or "ltr"


def _score_script(
    mask: np.ndarray,
    enhanced: np.ndarray,
    groups: list[list[list[int]]],
    script_id: str,
    stroke: np.ndarray | None = None,
    reference: np.ndarray | None = None,
) -> float:
    if not script_templates(script_id):
        return -1.0
    scores: list[float] = []
    for group in groups:
        for box in group:
            if reference is not None and stroke is not None:
                _char, confidence, _bbox = _match_box(mask, reference, enhanced, stroke, box, script_id)
            else:
                x0, y0, x1, y1 = box[:4]
                stroke_patch = None if stroke is None else stroke[y0:y1, x0:x1]
                tight = mask[y0:y1, x0:x1]
                _char, confidence = match_glyph(tight, script_id, stroke_patch)
            scores.append(confidence)
    if not scores:
        return -1.0
    return float(np.mean(scores))


def choose_script(
    mask: np.ndarray,
    enhanced: np.ndarray,
    groups: list[list[list[int]]],
    stroke: np.ndarray | None = None,
    reference: np.ndarray | None = None,
) -> tuple[str, float]:
    ranked: list[tuple[float, str]] = []
    for script_id in AUTO_SCRIPTS:
        ranked.append((_score_script(mask, enhanced, groups, script_id, stroke, reference), script_id))
    ranked.sort(reverse=True)
    best_score, best_script = ranked[0]
    runner = ranked[1][0] if len(ranked) > 1 else 0.0
    confidence = float(np.clip(0.55 * best_score + 0.45 * max(0.0, best_score - runner + 0.15), 0.0, 1.0))
    return best_script, confidence


def _safe_reverse(script_id: str, glyphs: str) -> str:
    try:
        return reverse_phonetic(script_id, glyphs)
    except ValueError:
        return glyphs


def _reference_mask(gray: np.ndarray) -> np.ndarray:
    _enhanced, analyze_mask = enhance_inscription(gray)
    return refine_inscription_mask(reject_speckles(analyze_mask))


def _reference_extent(reference: np.ndarray, box: list[int]) -> list[int]:
    """Grow a clipped box through reference ink that continues the same glyph."""
    x0, y0, x1, y1 = box[:4]
    height = max(1, y1 - y0)
    ya = max(0, y0 - int(0.20 * height))
    yb = min(reference.shape[0], y1 + int(0.55 * height))
    band = reference[ya:yb, x0:x1] > 0.5
    if not band.any():
        return [x0, y0, x1, y1]
    rows = band.any(axis=1)
    # Keep the run of reference rows that touches the original box.
    touch0 = max(0, y0 - ya)
    touch1 = min(len(rows), y1 - ya)
    if not rows[touch0:touch1].any():
        return [x0, y0, x1, y1]
    start = touch0
    while start > 0 and rows[start - 1]:
        start -= 1
    end = touch1
    while end < len(rows) and rows[end]:
        end += 1
    cols = np.where(band[start:end].any(axis=0))[0]
    if cols.size == 0:
        return [x0, y0, x1, y1]
    return [x0 + int(cols.min()), ya + start, x0 + int(cols.max()) + 1, ya + end]


def _match_box(
    mask: np.ndarray,
    reference: np.ndarray,
    enhanced: np.ndarray,
    stroke: np.ndarray,
    box: list[int],
    script_id: str,
) -> tuple[str, float, list[int]]:
    x0, y0, x1, y1 = box[:4]
    tight = mask[y0:y1, x0:x1]
    if float(tight.mean()) < 0.04:
        tight = _glyph_patch(mask, enhanced, box)
    char, confidence = match_glyph(tight, script_id, stroke_patch=stroke[y0:y1, x0:x1])
    extent = _reference_extent(reference, box)
    if extent[3] - extent[1] > (y1 - y0) + 4 or extent[2] - extent[0] > (x1 - x0) + 4:
        ex0, ey0, ex1, ey1 = extent
        crop = np.maximum(mask, reference)[ey0:ey1, ex0:ex1]
        alt_char, alt_conf = match_glyph(crop, script_id, stroke_patch=stroke[ey0:ey1, ex0:ex1])
        if alt_conf >= confidence + 0.04:
            return alt_char, alt_conf, extent
    return char, confidence, [x0, y0, x1, y1]


def _fold_greek_line(hits: list[GlyphHit]) -> None:
    letters = [hit.char for hit in hits if hit.char.isalpha()]
    if not letters:
        return
    lower = sum(1 for ch in letters if ch.islower())
    if lower >= max(2, int(0.6 * len(letters))):
        for hit in hits:
            if hit.char.isalpha():
                hit.char = hit.char.lower()


def read_image(
    source: str | Path,
    script: str = "auto",
    direction: str = "auto",
) -> tuple[ReadResult, np.ndarray, np.ndarray]:
    rgb = _load_rgb(source)
    gray = rgb.mean(axis=2)
    enhanced, mask = build_reader_mask(gray)
    mask = reject_speckles(mask)
    reference = _reference_mask(gray)
    stroke = _stroke_field(gray, blur=0.7, size=7)
    stroke = stroke / max(float(stroke.max()), 1e-6)
    # Segment once in a neutral left-to-right line order; reading order is applied later.
    groups = segment_glyphs(mask, "ltr" if direction != "vertical" else "vertical")
    if script == "auto":
        script_id, script_confidence = choose_script(mask, enhanced, groups, stroke, reference)
    else:
        script_id = get_script(script).id
        script_confidence = 1.0
    resolved_direction = detect_direction(mask, direction, script_id)
    if resolved_direction == "vertical" and direction != "vertical":
        groups = segment_glyphs(mask, "vertical")
    lines: list[list[GlyphHit]] = []
    for group in groups:
        hits: list[GlyphHit] = []
        for box in group:
            char, confidence, bbox = _match_box(mask, reference, enhanced, stroke, box, script_id)
            hits.append(GlyphHit(char=char, confidence=confidence, bbox=bbox, script=script_id))
        if script_id == "greek":
            _fold_greek_line(hits)
        lines.append(hits)
    unicode_text, ordered = _assemble(lines, resolved_direction)
    confidences = [hit.confidence for hit in ordered]
    overall = float(np.mean(confidences)) if confidences else 0.0
    info = get_script(script_id)
    result = ReadResult(
        script=script_id,
        script_confidence=script_confidence if script == "auto" else overall,
        direction=resolved_direction,
        unicode=unicode_text,
        transliteration=_safe_reverse(script_id, unicode_text),
        confidence=overall,
        glyphs=ordered,
        mode="offline",
        pronunciation_status="undeciphered" if info.kind == "undeciphered" else "conventional",
        notes="Offline Noto template match. Confidence is normalized cross-correlation plus aspect ratio.",
    )
    return result, rgb, enhanced


def render_overlay(rgb: np.ndarray, result: ReadResult) -> np.ndarray:
    image = Image.fromarray(np.clip(rgb * 255.0, 0, 255).astype(np.uint8))
    draw = ImageDraw.Draw(image)
    try:
        latin_font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 12)
    except OSError:
        latin_font = ImageFont.load_default()
    info = get_script(result.script)
    try:
        glyph_font = pil_font(info.font_key if info.font_key != "svg" else "sans", 14)
    except OSError:
        glyph_font = latin_font
    for hit in result.glyphs:
        x0, y0, x1, y1 = hit.bbox
        draw.rectangle((x0, y0, x1, y1), outline=(220, 48, 36), width=1)
        label_y = max(0, y0 - 16)
        draw.text((x0, label_y), hit.char, fill=(255, 236, 160), font=glyph_font)
        draw.text((x0 + 16, label_y), f"{hit.confidence:.2f}", fill=(255, 236, 160), font=latin_font)
    return np.asarray(image, dtype=np.float32) / 255.0


def write_read_outputs(
    result: ReadResult,
    rgb: np.ndarray,
    out_json: str | Path | None = None,
    out_overlay: str | Path | None = None,
) -> None:
    if out_json:
        Path(out_json).write_text(result.to_json(), encoding="utf-8")
    if out_overlay:
        overlay = render_overlay(rgb, result)
        Image.fromarray(np.clip(overlay * 255.0, 0, 255).astype(np.uint8)).save(out_overlay)
