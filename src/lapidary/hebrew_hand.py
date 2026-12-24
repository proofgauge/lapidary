"""Qumran Herodian book-hand: reed-pen contrast, sirtut hanging, and organic jitter."""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import gaussian_filter, map_coordinates

from lapidary.fonts import assert_text_covered, pil_font
from lapidary.glyphs import GlyphMask, _measure

NIB_DEGREES = 38.0
HEBREW_FINALS = {"כ": "ך", "מ": "ם", "נ": "ן", "פ": "ף", "צ": "ץ"}
HEBREW_MEDIAL = {v: k for k, v in HEBREW_FINALS.items()}


def apply_final_forms(text: str) -> str:
    """Use Hebrew final forms at the end of each word."""
    words = []
    for word in text.split(" "):
        chars = list(word)
        if chars:
            last = chars[-1]
            chars[-1] = HEBREW_FINALS.get(last, last)
            chars[:-1] = [HEBREW_MEDIAL.get(ch, ch) for ch in chars[:-1]]
        words.append("".join(chars))
    return " ".join(words)


def _reed_pen(mask: np.ndarray, degrees: float = NIB_DEGREES) -> np.ndarray:
    """Broad horizontal / narrow vertical contrast of a reed nib held near 35–40°."""
    angle = np.deg2rad(degrees)
    # Sample a short anisotropic neighbourhood: thick across the nib, thin along it.
    thick = 1.55
    thin = 0.62
    h, w = mask.shape
    yy, xx = np.mgrid[0:h, 0:w]
    acc = mask.astype(np.float32).copy()
    for dist, weight in ((1.0, 0.55), (2.0, 0.28)):
        dx = np.cos(angle) * dist * thick
        dy = np.sin(angle) * dist * thick
        for sign in (-1.0, 1.0):
            coords = np.array([yy + sign * dy, xx + sign * dx])
            sampled = map_coordinates(mask, coords, order=1, mode="constant")
            acc = np.maximum(acc, sampled * weight + mask * (1.0 - weight * 0.35))
        # Pinch the orthogonal axis so verticals stay narrow.
        ox = -np.sin(angle) * dist * thin
        oy = np.cos(angle) * dist * thin
        coords = np.array([yy + oy, xx + ox])
        sampled = map_coordinates(mask, coords, order=1, mode="constant")
        acc = np.minimum(np.maximum(acc, mask), np.maximum(mask, sampled + 0.15))
    return np.clip(acc, 0, 1).astype(np.float32)


def _keraiai(mask: np.ndarray, size: int) -> np.ndarray:
    """Triangular Herodian serifs at the tops of vertical stems."""
    ink = mask > 0.35
    if not ink.any():
        return mask
    image = Image.fromarray(np.clip(mask * 255, 0, 255).astype(np.uint8), mode="L")
    draw = ImageDraw.Draw(image)
    ys, xs = np.where(ink)
    # Sample stem tops: local maxima in y (smallest y) along occupied columns.
    cols = {}
    for y, x in zip(ys, xs, strict=False):
        prev = cols.get(int(x))
        if prev is None or y < prev:
            cols[int(x)] = int(y)
    horn = max(2, size // 18)
    step = max(3, size // 10)
    xs_sorted = sorted(cols)
    for i, x in enumerate(xs_sorted):
        if i % step:
            continue
        y = cols[x]
        draw.polygon([(x - horn, y + 1), (x + horn, y + 1), (x, y - horn)], fill=230)
    out = np.asarray(image, dtype=np.float32) / 255.0
    return np.clip(np.maximum(mask, out), 0, 1)


def _organic_jitter(mask: np.ndarray, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    noise = gaussian_filter(rng.normal(0.0, 1.0, mask.shape).astype(np.float32), sigma=1.4)
    jittered = np.clip(mask + 0.08 * noise * (mask > 0.08), 0, 1)
    return jittered.astype(np.float32)


def raster_qumran_hebrew(
    text: str,
    width: int,
    height: int,
    preferred: str = "hebrew",
    seed: int = 11,
    margin: float = 0.12,
) -> GlyphMask:
    """Hang Herodian square Hebrew from dry-point sirtut lines, right aligned."""
    text = apply_final_forms(text)
    assert_text_covered(text, preferred)
    lines = [ln for ln in text.splitlines() if ln.strip()]
    if not lines:
        raise ValueError("Inscription text is empty")
    image = Image.new("L", (width, height), 0)
    draw = ImageDraw.Draw(image)
    inner_w = int(width * (1 - 2 * margin))
    inner_h = int(height * (1 - 2 * margin))
    size = max(14, int(inner_h / (len(lines) * 1.55)))
    for _ in range(24):
        widest = max(_measure(ln, size, preferred)[0] for ln in lines)
        if widest <= inner_w and size * len(lines) * 1.45 <= inner_h:
            break
        size = max(10, int(size * 0.92))
    line_gap = int(size * 1.48)
    block_h = line_gap * len(lines)
    y = (height - block_h) // 2 + int(size * 0.18)
    font = pil_font(preferred, size)
    boxes: list[tuple[int, int, int, int]] = []
    glyph_boxes: list[tuple[int, int, int, int]] = []
    rng = np.random.default_rng(seed)
    right = int(width * (1 - margin))
    for line in lines:
        # Draw shaped RTL so the first logical letter sits at the right margin.
        bbox = font.getbbox(line, direction="rtl")
        run_w = max(1, bbox[2] - bbox[0])
        x = right - run_w
        baseline_jitter = int(rng.integers(-1, 2))
        draw.text((x, y + baseline_jitter), line, font=font, fill=255, direction="rtl")
        # Record logical glyph boxes from the right.
        cursor = right
        for ch in line:
            if ch.isspace():
                cursor -= max(size // 3, 4)
                continue
            cb = font.getbbox(ch)
            gw = max(1, cb[2] - cb[0])
            glyph_boxes.append((cursor - gw, y, cursor, y + size))
            cursor -= gw + max(1, size // 18)
        boxes.append((x, y, right, y + size))
        y += line_gap
    mask = np.asarray(image, dtype=np.float32) / 255.0
    mask = _reed_pen(mask)
    mask = _keraiai(mask, size)
    mask = _organic_jitter(mask, seed)
    mask = gaussian_filter(mask, sigma=0.35)
    return GlyphMask(
        mask=np.clip(mask, 0, 1),
        width=width,
        height=height,
        baseline_boxes=boxes,
        direction="rtl",
        glyph_boxes=glyph_boxes,
        align="right",
    )
