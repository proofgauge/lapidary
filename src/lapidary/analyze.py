"""Photo analysis: raking-light enhancement and epigraphic tracing."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import binary_opening, gaussian_filter, grey_closing, grey_opening, label

from lapidary.perspective import save_rgb


def _load_gray(path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    image = Image.open(path).convert("RGB")
    rgb = np.asarray(image, dtype=np.float32) / 255.0
    gray = rgb.mean(axis=2)
    return rgb, gray


def clahe(gray: np.ndarray, clip: float = 2.4, tiles: int = 8) -> np.ndarray:
    """Contrast-limited adaptive histogram equalization."""
    h, w = gray.shape
    tiles = max(2, tiles)
    th = int(np.ceil(h / tiles))
    tw = int(np.ceil(w / tiles))
    maps = np.zeros((tiles, tiles, 256), dtype=np.float32)
    src = np.clip(gray * 255.0, 0, 255).astype(np.uint8)
    for ty in range(tiles):
        for tx in range(tiles):
            patch = src[ty * th : min(h, (ty + 1) * th), tx * tw : min(w, (tx + 1) * tw)]
            hist = np.bincount(patch.ravel(), minlength=256).astype(np.float32)
            limit = max(1.0, clip * patch.size / 256.0)
            excess = np.maximum(hist - limit, 0).sum()
            hist = np.minimum(hist, limit) + excess / 256.0
            cdf = np.cumsum(hist)
            cdf = (cdf - cdf.min()) / max(float(cdf.max() - cdf.min()), 1.0)
            maps[ty, tx] = cdf
    out = np.zeros_like(gray)
    for y in range(h):
        gy = (y / max(h - 1, 1)) * (tiles - 1)
        y0 = int(np.floor(gy))
        y1 = min(tiles - 1, y0 + 1)
        fy = gy - y0
        for x in range(w):
            gx = (x / max(w - 1, 1)) * (tiles - 1)
            x0 = int(np.floor(gx))
            x1 = min(tiles - 1, x0 + 1)
            fx = gx - x0
            v = int(src[y, x])
            top = maps[y0, x0, v] * (1 - fx) + maps[y0, x1, v] * fx
            bot = maps[y1, x0, v] * (1 - fx) + maps[y1, x1, v] * fx
            out[y, x] = top * (1 - fy) + bot * fy
    return out.astype(np.float32)


def enhance_inscription(gray: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return an enhanced grayscale image and a stroke mask."""
    equalized = clahe(gray)
    # Top-hat lifts bright ridges; bottom-hat lifts dark grooves.
    bright = equalized - grey_opening(equalized, size=9)
    dark = grey_closing(equalized, size=9) - equalized
    relief = np.maximum(bright, dark)
    relief = gaussian_filter(relief, sigma=0.5)
    # Prefer the stronger polarity: dark grooves or bright ridges.
    dark_score = float(np.percentile(dark, 98))
    bright_score = float(np.percentile(bright, 98))
    stroke_field = dark if dark_score >= bright_score else bright
    stroke_field = gaussian_filter(stroke_field, sigma=0.4)
    cutoff = max(0.035, float(np.percentile(stroke_field, 90)))
    raw = stroke_field > cutoff
    raw = binary_opening(raw, iterations=1)
    labeled, count = label(raw)
    mask = np.zeros_like(raw, dtype=np.float32)
    min_area = max(8, int(0.00018 * raw.size))
    max_area = int(0.04 * raw.size)
    for idx in range(1, count + 1):
        component = labeled == idx
        area = int(component.sum())
        if min_area <= area <= max_area:
            mask[component] = 1.0
    stroke = relief / max(float(relief.max()), 1e-4)
    # Keep the photograph polarity: dark grooves stay dark, with lifted local contrast.
    enhanced = np.clip(0.72 * equalized + 0.28 * (1.0 - stroke), 0, 1)
    enhanced = np.clip(enhanced - 0.18 * mask, 0, 1)
    return enhanced.astype(np.float32), mask


def segment_lines(mask: np.ndarray) -> list[dict[str, int]]:
    """Group stroke pixels into inscription lines by horizontal projection."""
    row = mask.mean(axis=1)
    active = row > max(0.01, float(row.max()) * 0.18)
    lines: list[dict[str, int]] = []
    start = None
    for i, flag in enumerate(active):
        if flag and start is None:
            start = i
        elif not flag and start is not None:
            lines.append(_line_box(mask, start, i))
            start = None
    if start is not None:
        lines.append(_line_box(mask, start, len(active)))
    return [box for box in lines if box["x1"] > box["x0"] and box["y1"] > box["y0"]]


def _line_box(mask: np.ndarray, y0: int, y1: int) -> dict[str, int]:
    band = mask[y0:y1]
    cols = np.where(band.max(axis=0) > 0.5)[0]
    if cols.size == 0:
        return {"x0": 0, "y0": y0, "x1": 0, "y1": y1}
    return {"x0": int(cols[0]), "y0": int(y0), "x1": int(cols[-1]) + 1, "y1": int(y1)}


_MOORE = ((1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1), (0, -1), (1, -1))


def _moore_contour(component: np.ndarray) -> list[tuple[int, int]]:
    """Clockwise Moore-neighbour trace of one binary component."""
    h, w = component.shape
    ys, xs = np.where(component)
    if ys.size == 0:
        return []
    start_y = int(ys.min())
    start_x = int(xs[ys == start_y].min())
    contour = [(start_x, start_y)]
    # Enter from the west, then walk clockwise.
    px, py = start_x - 1, start_y
    cx, cy = start_x, start_y
    for _ in range(h * w * 2):
        # Direction from previous boundary pixel to current.
        back = None
        for i, (dx, dy) in enumerate(_MOORE):
            if cx + dx == px and cy + dy == py:
                back = i
                break
        if back is None:
            back = 4
        found = None
        for step in range(1, 9):
            dx, dy = _MOORE[(back + step) % 8]
            nx, ny = cx + dx, cy + dy
            if 0 <= nx < w and 0 <= ny < h and component[ny, nx]:
                found = (nx, ny)
                break
        if found is None:
            break
        px, py = cx, cy
        cx, cy = found
        if (cx, cy) == (start_x, start_y) and len(contour) > 2:
            break
        contour.append((cx, cy))
        if len(contour) > h * w:
            break
    return contour


def _contour_paths(mask: np.ndarray) -> list[str]:
    """Trace outer boundaries of stroke components as SVG paths."""
    labeled, count = label(mask > 0.5)
    paths: list[str] = []
    for idx in range(1, count + 1):
        component = labeled == idx
        if int(component.sum()) < 8:
            continue
        border = _moore_contour(component)
        if len(border) < 6:
            continue
        step = max(1, len(border) // 120)
        pts = border[::step]
        d = [f"M {pts[0][0]:.1f} {pts[0][1]:.1f}"]
        for x, y in pts[1:]:
            d.append(f"L {x:.1f} {y:.1f}")
        d.append("Z")
        paths.append(" ".join(d))
    return paths


def trace_svg(
    mask: np.ndarray,
    width_mm: float = 120.0,
    scale_bar: bool = True,
) -> str:
    h, w = mask.shape
    paths = _contour_paths(mask)
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">',
        '<rect width="100%" height="100%" fill="#f7f4ee"/>',
        '<g fill="none" stroke="#1a1612" stroke-width="1.1" stroke-linejoin="round">',
    ]
    for d in paths:
        parts.append(f'<path d="{d}"/>')
    parts.append("</g>")
    if scale_bar:
        px_per_mm = w / max(width_mm, 1.0)
        bar = 50.0 * px_per_mm if width_mm >= 80 else 20.0 * px_per_mm
        x0, y0 = 16, h - 28
        parts.append(f'<rect x="{x0}" y="{y0}" width="{bar:.1f}" height="8" fill="#1a1612"/>')
        parts.append(
            f'<text x="{x0}" y="{y0 - 4}" font-size="12" font-family="sans-serif" fill="#1a1612">5 cm</text>'
        )
    parts.append("</svg>")
    return "\n".join(parts)


def analyze_photo(
    source: str | Path,
    out_enhanced: str | Path | None = None,
    out_svg: str | Path | None = None,
    out_json: str | Path | None = None,
    width_mm: float = 120.0,
    scale_bar: bool = True,
) -> dict:
    rgb, gray = _load_gray(source)
    enhanced, mask = enhance_inscription(gray)
    lines = segment_lines(mask)
    contrast = float(enhanced.std())
    meta = {
        "source": str(source),
        "width": int(gray.shape[1]),
        "height": int(gray.shape[0]),
        "line_count": len(lines),
        "lines": lines,
        "stroke_coverage": float(mask.mean()),
        "contrast_score": contrast,
        "width_mm": width_mm,
    }
    if out_enhanced:
        preview = np.repeat(enhanced[..., None], 3, axis=2)
        # Keep a little of the original colour so the photo stays readable.
        preview = np.clip(0.72 * preview + 0.28 * rgb, 0, 1)
        save_rgb(str(out_enhanced), preview)
    if out_svg:
        Path(out_svg).write_text(trace_svg(mask, width_mm=width_mm, scale_bar=scale_bar), encoding="utf-8")
    if out_json:
        Path(out_json).write_text(json.dumps(meta, indent=2), encoding="utf-8")
    meta["enhanced"] = enhanced
    meta["mask"] = mask
    meta["rgb"] = rgb
    return meta
