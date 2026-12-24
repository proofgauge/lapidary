"""Procedural Greek Biblical majuscule renderer inspired by Codex Sinaiticus.

These illustrative design choices are not measured tracings of the manuscript:
- Zero modern serifs or feet.
- Rounded lunate epsilon (Є) and lunate sigma (Ϲ).
- Wide, low rounded uncial omega shaped like ω (not modern Ω).
- Calligraphic contrast: thick vertical strokes, hairline/thin horizontal strokes
  produced by a nearly horizontal broad nib (~8 deg).
- Scriptio continua (no word spaces), uniform square-ish majuscule height, 4x ROI supersampling.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import gaussian_filter

from lapidary.fonts import pil_font
from lapidary.glyphs import GlyphMask

UNCIAL_SUPERSAMPLE = 4


@dataclass(frozen=True)
class UncialStroke:
    """Cubic Bezier stroke in normalized majuscule coordinates (y=0 cap-top, y=1 baseline)."""

    points: tuple[tuple[float, float], ...]
    nib_scale: float = 1.0
    thin_override: bool = False  # True for thin up-right diagonals (e.g. left leg of Α, Δ, Λ)


@dataclass(frozen=True)
class UncialGlyph:
    """Procedural glyph definition for the manuscript-inspired Greek majuscule style."""

    width: float
    strokes: tuple[UncialStroke, ...]


def _arc_beziers(
    cx: float,
    cy: float,
    rx: float,
    ry: float,
    start_deg: float,
    end_deg: float,
    segments: int = 3,
    nib_scale: float = 1.0,
) -> tuple[UncialStroke, ...]:
    """Approximate an elliptical arc with smooth cubic Bezier segments."""
    angles = np.linspace(np.deg2rad(start_deg), np.deg2rad(end_deg), segments + 1)
    out: list[UncialStroke] = []
    for i in range(segments):
        a0 = float(angles[i])
        a1 = float(angles[i + 1])
        da = a1 - a0
        k = (4.0 / 3.0) * float(np.tan(da / 4.0))
        c0, s0 = float(np.cos(a0)), float(np.sin(a0))
        c1, s1 = float(np.cos(a1)), float(np.sin(a1))
        p0 = (cx + rx * c0, cy + ry * s0)
        p1 = (cx + rx * (c0 - k * s0), cy + ry * (s0 + k * c0))
        p2 = (cx + rx * (c1 + k * s1), cy + ry * (s1 - k * c1))
        p3 = (cx + rx * c1, cy + ry * s1)
        out.append(UncialStroke((p0, p1, p2, p3), nib_scale=nib_scale))
    return tuple(out)


def _line(x0: float, y0: float, x1: float, y1: float, nib_scale: float = 1.0, thin: bool = False) -> UncialStroke:
    return UncialStroke(
        (
            (x0, y0),
            (x0 + (x1 - x0) / 3.0, y0 + (y1 - y0) / 3.0),
            (x0 + 2.0 * (x1 - x0) / 3.0, y0 + 2.0 * (y1 - y0) / 3.0),
            (x1, y1),
        ),
        nib_scale=nib_scale,
        thin_override=thin,
    )


# Illustrative Greek majuscule alphabet (zero serifs, lunate Є/Ϲ, ω-shaped Ω).
SINAITICUS_GLYPHS: dict[str, UncialGlyph] = {
    "Α": UncialGlyph(
        width=0.90,
        strokes=(
            _line(0.46, 0.04, 0.08, 0.96, nib_scale=0.95, thin=True),
            _line(0.46, 0.04, 0.82, 0.96, nib_scale=1.05),
            _line(0.20, 0.66, 0.70, 0.66, nib_scale=0.90),
        ),
    ),
    "Β": UncialGlyph(
        width=0.78,
        strokes=(
            _line(0.14, 0.04, 0.14, 0.96, nib_scale=1.02),
            UncialStroke(((0.14, 0.06), (0.56, 0.02), (0.64, 0.24), (0.56, 0.40)), 0.96),
            UncialStroke(((0.56, 0.40), (0.48, 0.48), (0.30, 0.48), (0.14, 0.48)), 0.94),
            UncialStroke(((0.14, 0.48), (0.62, 0.46), (0.72, 0.70), (0.60, 0.90)), 1.00),
            UncialStroke(((0.60, 0.90), (0.50, 0.98), (0.30, 0.97), (0.14, 0.96)), 0.95),
        ),
    ),
    "Γ": UncialGlyph(
        width=0.70,
        strokes=(
            _line(0.16, 0.04, 0.16, 0.96, nib_scale=1.05),
            _line(0.16, 0.05, 0.64, 0.05, nib_scale=0.95),
        ),
    ),
    "Δ": UncialGlyph(
        width=0.90,
        strokes=(
            _line(0.45, 0.04, 0.08, 0.95, nib_scale=0.95, thin=True),
            _line(0.45, 0.04, 0.82, 0.95, nib_scale=1.05),
            _line(0.06, 0.95, 0.84, 0.95, nib_scale=0.95),
        ),
    ),
    # Lunate Epsilon (Є): rounded C-shaped bowl + hairline horizontal middle tongue.
    "Ε": UncialGlyph(
        width=0.82,
        strokes=(
            *_arc_beziers(0.47, 0.50, 0.37, 0.46, 308.0, 52.0, segments=4, nib_scale=1.04),
            _line(0.12, 0.50, 0.76, 0.50, nib_scale=0.95),
        ),
    ),
    "Ζ": UncialGlyph(
        width=0.78,
        strokes=(
            _line(0.10, 0.05, 0.70, 0.05, nib_scale=0.95),
            _line(0.70, 0.05, 0.10, 0.95, nib_scale=1.02),
            _line(0.08, 0.95, 0.72, 0.95, nib_scale=0.95),
        ),
    ),
    "Η": UncialGlyph(
        width=0.84,
        strokes=(
            _line(0.14, 0.04, 0.14, 0.96, nib_scale=1.04),
            _line(0.70, 0.04, 0.70, 0.96, nib_scale=1.04),
            _line(0.14, 0.49, 0.70, 0.49, nib_scale=0.95),
        ),
    ),
    "Θ": UncialGlyph(
        width=0.92,
        strokes=(
            *_arc_beziers(0.46, 0.50, 0.38, 0.46, 0.0, 360.0, segments=4, nib_scale=1.02),
            _line(0.08, 0.50, 0.84, 0.50, nib_scale=0.95),
        ),
    ),
    "Ι": UncialGlyph(
        width=0.34,
        strokes=(_line(0.17, 0.04, 0.17, 0.96, nib_scale=1.06),),
    ),
    "Κ": UncialGlyph(
        width=0.80,
        strokes=(
            _line(0.15, 0.04, 0.15, 0.96, nib_scale=1.05),
            _line(0.68, 0.05, 0.18, 0.52, nib_scale=0.95, thin=True),
            _line(0.24, 0.46, 0.72, 0.96, nib_scale=1.05),
        ),
    ),
    "Λ": UncialGlyph(
        width=0.86,
        strokes=(
            _line(0.43, 0.04, 0.08, 0.96, nib_scale=0.95, thin=True),
            _line(0.43, 0.04, 0.78, 0.96, nib_scale=1.05),
        ),
    ),
    "Μ": UncialGlyph(
        width=0.98,
        strokes=(
            UncialStroke(((0.12, 0.96), (0.12, 0.62), (0.13, 0.32), (0.16, 0.05)), 1.02),
            UncialStroke(((0.16, 0.05), (0.28, 0.34), (0.38, 0.62), (0.49, 0.86)), 1.00),
            UncialStroke(((0.49, 0.86), (0.60, 0.62), (0.70, 0.34), (0.82, 0.05)), 0.92, thin_override=True),
            UncialStroke(((0.82, 0.05), (0.85, 0.32), (0.86, 0.62), (0.86, 0.96)), 1.04),
        ),
    ),
    "Ν": UncialGlyph(
        width=0.84,
        strokes=(
            _line(0.14, 0.04, 0.14, 0.96, nib_scale=1.02),
            _line(0.15, 0.06, 0.69, 0.94, nib_scale=1.05),
            _line(0.70, 0.04, 0.70, 0.96, nib_scale=1.02),
        ),
    ),
    "Ξ": UncialGlyph(
        width=0.78,
        strokes=(
            _line(0.10, 0.06, 0.68, 0.06, nib_scale=0.96),
            _line(0.16, 0.50, 0.62, 0.50, nib_scale=0.96),
            _line(0.10, 0.94, 0.68, 0.94, nib_scale=0.96),
        ),
    ),
    "Ο": UncialGlyph(
        width=0.92,
        strokes=_arc_beziers(0.46, 0.50, 0.38, 0.46, 0.0, 360.0, segments=4, nib_scale=1.04),
    ),
    "Π": UncialGlyph(
        width=0.86,
        strokes=(
            _line(0.14, 0.05, 0.14, 0.96, nib_scale=1.04),
            _line(0.72, 0.05, 0.72, 0.96, nib_scale=1.04),
            _line(0.12, 0.05, 0.74, 0.05, nib_scale=0.95),
        ),
    ),
    "Ρ": UncialGlyph(
        width=0.74,
        strokes=(
            _line(0.16, 0.04, 0.16, 1.14, nib_scale=1.04),
            UncialStroke(((0.16, 0.05), (0.58, 0.02), (0.68, 0.24), (0.62, 0.44)), 1.00),
            UncialStroke(((0.62, 0.44), (0.56, 0.56), (0.36, 0.56), (0.16, 0.55)), 0.95),
        ),
    ),
    # Lunate Sigma (Ϲ): rounded C-shaped arc, zero serifs.
    "Ϲ": UncialGlyph(
        width=0.80,
        strokes=_arc_beziers(0.47, 0.50, 0.37, 0.46, 306.0, 54.0, segments=4, nib_scale=1.05),
    ),
    "Τ": UncialGlyph(
        width=0.82,
        strokes=(
            _line(0.06, 0.05, 0.76, 0.05, nib_scale=0.95),
            _line(0.41, 0.05, 0.41, 0.96, nib_scale=1.06),
        ),
    ),
    "Υ": UncialGlyph(
        width=0.82,
        strokes=(
            _line(0.10, 0.04, 0.41, 0.52, nib_scale=1.04),
            _line(0.72, 0.04, 0.41, 0.52, nib_scale=0.95, thin=True),
            _line(0.41, 0.50, 0.41, 1.12, nib_scale=1.04),
        ),
    ),
    "Φ": UncialGlyph(
        width=0.92,
        strokes=(
            *_arc_beziers(0.46, 0.50, 0.36, 0.34, 0.0, 360.0, segments=4, nib_scale=1.00),
            _line(0.46, -0.14, 0.46, 1.14, nib_scale=1.04),
        ),
    ),
    "Χ": UncialGlyph(
        width=0.82,
        strokes=(
            _line(0.10, 0.05, 0.72, 0.95, nib_scale=1.05),
            _line(0.72, 0.05, 0.10, 0.95, nib_scale=0.95, thin=True),
        ),
    ),
    "Ψ": UncialGlyph(
        width=0.88,
        strokes=(
            _line(0.44, -0.06, 0.44, 1.12, nib_scale=1.04),
            UncialStroke(((0.10, 0.08), (0.10, 0.44), (0.24, 0.62), (0.44, 0.62)), 1.00),
            UncialStroke(((0.44, 0.62), (0.64, 0.62), (0.78, 0.44), (0.78, 0.08)), 1.00),
        ),
    ),
    # Uncial Omega (ω-shaped): wide, low two-bowl rounded form, zero modern Ω pedestal feet!
    "Ω": UncialGlyph(
        width=1.06,
        strokes=(
            # Left rounded bowl descending from upper-left to bottom and rising to central cusp
            UncialStroke(((0.22, 0.12), (0.06, 0.28), (0.06, 0.88), (0.29, 0.95)), 1.04),
            UncialStroke(((0.29, 0.95), (0.44, 0.96), (0.52, 0.74), (0.53, 0.46)), 1.00),
            # Right rounded bowl descending from central cusp to bottom and rising to upper-right
            UncialStroke(((0.53, 0.46), (0.54, 0.74), (0.62, 0.96), (0.77, 0.95)), 1.00),
            UncialStroke(((0.77, 0.95), (1.00, 0.88), (1.00, 0.28), (0.84, 0.12)), 1.04),
        ),
    ),
}

# Aliases so both Ε/Є and Σ/Ϲ render identically in this illustrative style.
SINAITICUS_GLYPHS["Є"] = SINAITICUS_GLYPHS["Ε"]
SINAITICUS_GLYPHS["Σ"] = SINAITICUS_GLYPHS["Ϲ"]


def _eval_bezier(pts: tuple[tuple[float, float], ...], n: int) -> tuple[np.ndarray, np.ndarray]:
    p0, p1, p2, p3 = pts
    t = np.linspace(0.0, 1.0, n, dtype=np.float32)
    u = 1.0 - t
    xs = u * u * u * p0[0] + 3 * u * u * t * p1[0] + 3 * u * t * t * p2[0] + t * t * t * p3[0]
    ys = u * u * u * p0[1] + 3 * u * u * t * p1[1] + 3 * u * t * t * p2[1] + t * t * t * p3[1]
    return xs, ys


def _render_uncial_glyph(ch: str, body_h: int, ss: int) -> tuple[Image.Image, int, int, int]:
    """Render one procedural majuscule glyph at supersampled resolution.

    Returns (glyph_img, draw_w, top_offset_y, pad).
    """
    spec = SINAITICUS_GLYPHS.get(ch)
    if spec is None:
        # Clean sans-serif fallback for any non-Greek character (zero serifs).
        font = pil_font("sans", int(round(body_h * 1.32)))
        bbox = font.getbbox(ch)
        pad = 3 * ss
        gw = max(2, bbox[2] - bbox[0] + 2 * pad)
        gh = max(2, bbox[3] - bbox[1] + 2 * pad)
        im = Image.new("L", (gw, gh), 0)
        ImageDraw.Draw(im).text((pad - bbox[0], pad - bbox[1]), ch, font=font, fill=255)
        return im, max(ss, bbox[2] - bbox[0]), 0, pad

    pad = max(3 * ss, int(round(body_h * 0.14)))
    min_x, max_x = 0.0, spec.width
    min_y, max_y = 0.0, 1.0
    for st in spec.strokes:
        for px, py in st.points:
            min_x = min(min_x, px)
            max_x = max(max_x, px)
            min_y = min(min_y, py)
            max_y = max(max_y, py)

    ox = -min_x * body_h + pad
    oy = -min_y * body_h + pad
    gw = max(4, int(np.ceil((max_x - min_x) * body_h)) + 2 * pad)
    gh = max(4, int(np.ceil((max_y - min_y) * body_h)) + 2 * pad)

    glyph = Image.new("L", (gw, gh), 0)
    draw = ImageDraw.Draw(glyph)

    # Nearly horizontal broad nib (~7 deg): thick verticals, hairline horizontals!
    ang = np.deg2rad(7.0)
    ca, sa = float(np.cos(ang)), float(np.sin(ang))
    base_rx = max(1.6, body_h * 0.062)
    base_ry = max(0.8, body_h * 0.0185)
    n_poly = 12
    thetas = np.linspace(0.0, 2.0 * np.pi, n_poly, endpoint=False)
    cos_t = np.cos(thetas)
    sin_t = np.sin(thetas)

    for st in spec.strokes:
        n_samples = max(28, int(body_h * 0.95))
        xs, ys = _eval_bezier(st.points, n_samples)
        if st.thin_override:
            # Illustrative thin up-right diagonal (left leg of Α, Δ, Λ, Χ).
            rx = max(0.9, body_h * 0.023) * st.nib_scale
            ry = max(0.9, body_h * 0.023) * st.nib_scale
            off_x = rx * cos_t
            off_y = ry * sin_t
        else:
            rx = base_rx * st.nib_scale
            ry = base_ry * st.nib_scale
            off_x = rx * cos_t * ca - ry * sin_t * sa
            off_y = rx * cos_t * sa + ry * sin_t * ca

        pxs = xs * body_h + ox
        pys = ys * body_h + oy
        for idx in range(n_samples):
            cx = float(pxs[idx])
            cy = float(pys[idx])
            poly = [(cx + float(off_x[k]), cy + float(off_y[k])) for k in range(n_poly)]
            draw.polygon(poly, fill=255)

    draw_w = max(ss, int(round(spec.width * body_h)))
    top_offset = int(round(min_y * body_h))
    return glyph, draw_w, top_offset, pad


def _measure_uncial_line(line: str, body_h: float, tracking: float) -> float:
    total = 0.0
    for ch in line:
        if ch.isspace():
            total += body_h * 0.35
            continue
        spec = SINAITICUS_GLYPHS.get(ch)
        w = spec.width if spec is not None else 0.72
        total += w * body_h + body_h * tracking
    return max(0.0, total - body_h * tracking)


def raster_greek_uncial(
    text: str,
    width: int,
    height: int,
    seed: int = 11,
    margin: float = 0.11,
    supersample: int = UNCIAL_SUPERSAMPLE,
) -> GlyphMask:
    """Render Sinaiticus-inspired Greek majuscule with ROI 4x supersampling."""
    ss = max(3, int(supersample))
    lines = [ln for ln in text.splitlines() if ln.strip()]
    if not lines:
        raise ValueError("Inscription text is empty")

    tracking = 0.085
    inner_w = width * (1.0 - 2.0 * margin)
    inner_h = height * (1.0 - 2.0 * margin)
    body_h_1x = max(14.0, inner_h / (len(lines) * 1.55))
    for _ in range(30):
        widest = max(_measure_uncial_line(ln, body_h_1x, tracking) for ln in lines)
        if widest <= inner_w and body_h_1x * len(lines) * 1.48 <= inner_h:
            break
        body_h_1x = max(10.0, body_h_1x * 0.92)

    body_h_hi = max(ss * 6, int(round(body_h_1x * ss)))
    line_gap_1x = int(round(body_h_1x * 1.52))
    block_h_1x = line_gap_1x * (len(lines) - 1) + int(round(body_h_1x))
    start_y_1x = max(int(height * margin), (height - block_h_1x) // 2)

    rng = np.random.default_rng(seed + 404)
    mask = np.zeros((height, width), dtype=np.float32)
    boxes: list[tuple[int, int, int, int]] = []
    glyph_boxes: list[tuple[int, int, int, int]] = []
    track_hi = max(ss, int(round(body_h_hi * tracking)))
    space_hi = max(ss * 3, int(round(body_h_hi * 0.35)))
    roi_pad_hi = max(4 * ss, int(round(body_h_hi * 0.12)))

    # Cache rendered glyphs per character at this size for speed.
    glyph_cache: dict[str, tuple[Image.Image, int, int, int]] = {}

    for li, line in enumerate(lines):
        y_1x = start_y_1x + li * line_gap_1x
        y_hi = y_1x * ss
        line_w_1x = _measure_uncial_line(line, body_h_1x, tracking)
        x_start_hi = int(round(((width - line_w_1x) / 2.0) * ss))
        cursor = x_start_hi
        placements: list[tuple[Image.Image, int, int]] = []

        for ch in line:
            if ch.isspace():
                cursor += space_hi
                continue
            cached = glyph_cache.get(ch)
            if cached is None:
                cached = _render_uncial_glyph(ch, body_h_hi, ss)
                glyph_cache[ch] = cached
            base_im, draw_w, top_off, pad = cached

            # Illustrative ink-density and placement micro-variation (not calibrated to measured ink).
            density = float(rng.uniform(0.90, 1.0))
            jitter_y = int(round(rng.uniform(-0.35, 0.35) * ss))
            arr = np.asarray(base_im, dtype=np.float32) * density
            im = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="L")

            px = cursor - pad
            py = y_hi + top_off - pad + jitter_y
            placements.append((im, px, py))
            glyph_boxes.append(
                (
                    max(0, cursor // ss),
                    max(0, y_1x),
                    min(width, (cursor + draw_w) // ss),
                    min(height, y_1x + int(round(body_h_1x))),
                )
            )
            cursor += draw_w + track_hi

        boxes.append((max(0, x_start_hi // ss), y_1x, min(width, cursor // ss), y_1x + int(round(body_h_1x))))
        if not placements:
            continue

        raw_x0 = min(px for _, px, _ in placements) - roi_pad_hi
        raw_y0 = min(py for _, _, py in placements) - roi_pad_hi
        raw_x1 = max(px + im.width for im, px, _ in placements) + roi_pad_hi
        raw_y1 = max(py + im.height for im, _, py in placements) + roi_pad_hi

        x0_1x = max(0, raw_x0 // ss)
        y0_1x = max(0, raw_y0 // ss)
        x1_1x = min(width, (raw_x1 + ss - 1) // ss)
        y1_1x = min(height, (raw_y1 + ss - 1) // ss)
        if x1_1x <= x0_1x or y1_1x <= y0_1x:
            continue

        roi_x0 = x0_1x * ss
        roi_y0 = y0_1x * ss
        roi_w = (x1_1x - x0_1x) * ss
        roi_h = (y1_1x - y0_1x) * ss

        roi_canvas = Image.new("L", (roi_w, roi_h), 0)
        for im, px, py in placements:
            roi_canvas.paste(im, (px - roi_x0, py - roi_y0), im)

        roi_mask = np.asarray(roi_canvas, dtype=np.float32) / 255.0
        roi_mask = gaussian_filter(roi_mask, sigma=0.50)
        roi_img = Image.fromarray(np.clip(roi_mask * 255.0, 0, 255).astype(np.uint8), mode="L")
        lo_img = roi_img.resize((x1_1x - x0_1x, y1_1x - y0_1x), Image.Resampling.LANCZOS)
        lo_arr = np.asarray(lo_img, dtype=np.float32) / 255.0
        np.maximum(mask[y0_1x:y1_1x, x0_1x:x1_1x], lo_arr, out=mask[y0_1x:y1_1x, x0_1x:x1_1x])

    # Subtle parchment ink absorption.
    bleed = gaussian_filter(mask, sigma=0.38)
    mask = np.clip(np.maximum(mask, bleed * 0.22), 0, 1)
    return GlyphMask(
        mask=mask.astype(np.float32),
        width=width,
        height=height,
        baseline_boxes=boxes,
        direction="ltr",
        glyph_boxes=glyph_boxes,
        align="center",
    )
