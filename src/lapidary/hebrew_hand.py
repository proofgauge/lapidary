"""Qumran Herodian book-hand: reed-pen contrast, sirtut hanging, and organic jitter."""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import gaussian_filter, map_coordinates

from lapidary.fonts import assert_text_covered, pil_font
from lapidary.glyphs import GlyphMask, _measure

NIB_DEGREES = 36.0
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


def reed_pen(mask: np.ndarray, degrees: float = NIB_DEGREES, nib: float = 2.4) -> np.ndarray:
    """Broad-nib reed contrast: thick roofs, thinner verticals, open counters."""
    angle = np.deg2rad(degrees)
    h, w = mask.shape
    yy, xx = np.mgrid[0:h, 0:w]
    acc = mask.astype(np.float32).copy()
    steps = max(5, int(nib * 4))
    for t in np.linspace(-nib, nib, steps):
        dx = float(np.cos(angle) * t)
        dy = float(np.sin(angle) * t)
        sampled = map_coordinates(mask, np.array([yy + dy, xx + dx]), order=1, mode="constant")
        acc = np.maximum(acc, sampled)
    # A little extra weight on the upper roof, as a calamus lays ink.
    roof = map_coordinates(mask, np.array([yy + 1.1, xx + 0.4]), order=1, mode="constant")
    acc = np.maximum(acc, roof * 0.42)
    return np.clip(acc, 0, 1).astype(np.float32)


def _keraiai(mask: np.ndarray, size: int) -> np.ndarray:
    """Small Herodian keraiai at stem tops."""
    ink = mask > 0.35
    if not ink.any():
        return mask
    image = Image.fromarray(np.clip(mask * 255, 0, 255).astype(np.uint8), mode="L")
    draw = ImageDraw.Draw(image)
    ys, xs = np.where(ink)
    cols: dict[int, int] = {}
    for y, x in zip(ys, xs, strict=False):
        prev = cols.get(int(x))
        if prev is None or y < prev:
            cols[int(x)] = int(y)
    horn = max(2, size // 22)
    step = max(4, size // 9)
    for i, x in enumerate(sorted(cols)):
        if i % step:
            continue
        y = cols[x]
        draw.polygon([(x - horn, y + 1), (x + horn, y + 1), (x, y - horn)], fill=210)
    out = np.asarray(image, dtype=np.float32) / 255.0
    return np.clip(np.maximum(mask, out), 0, 1)


def _draw_hand_letter(
    canvas: Image.Image,
    ch: str,
    xy: tuple[int, int],
    font,
    rng: np.random.Generator,
) -> None:
    """Paste one letter with tiny rotation, scale, and ink-density variation."""
    bbox = font.getbbox(ch)
    gw = max(2, bbox[2] - bbox[0] + 8)
    gh = max(2, bbox[3] - bbox[1] + 8)
    glyph = Image.new("L", (gw, gh), 0)
    ImageDraw.Draw(glyph).text((4 - bbox[0], 4 - bbox[1]), ch, font=font, fill=255)
    scale = float(rng.uniform(0.96, 1.045))
    angle = float(rng.uniform(-1.8, 1.8))
    glyph = glyph.resize((max(2, int(gw * scale)), max(2, int(gh * scale))), Image.Resampling.BICUBIC)
    glyph = glyph.rotate(angle, resample=Image.Resampling.BICUBIC, expand=True)
    density = float(rng.uniform(0.84, 1.0))
    arr = np.asarray(glyph, dtype=np.float32) * density
    glyph = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="L")
    canvas.paste(glyph, xy, glyph)


def raster_qumran_hebrew(
    text: str,
    width: int,
    height: int,
    preferred: str = "hebrew",
    seed: int = 11,
    margin: float = 0.12,
) -> GlyphMask:
    """Hang a hand-written Herodian line from faint dry-point ruling."""
    text = apply_final_forms(text)
    assert_text_covered(text, preferred)
    lines = [ln for ln in text.splitlines() if ln.strip()]
    if not lines:
        raise ValueError("Inscription text is empty")
    image = Image.new("L", (width, height), 0)
    inner_w = int(width * (1 - 2 * margin))
    inner_h = int(height * (1 - 2 * margin))
    size = max(16, int(inner_h / (len(lines) * 1.55)))
    for _ in range(24):
        widest = max(_measure(ln, size, preferred)[0] for ln in lines)
        if widest <= inner_w and size * len(lines) * 1.45 <= inner_h:
            break
        size = max(12, int(size * 0.92))
    spacing = max(16, height // 14)
    line_gap = int(size * 1.48)
    block_h = line_gap * len(lines)
    y = (height - block_h) // 2
    # Snap the first line so letter tops hang from a ruling line.
    y = max(spacing, (y // spacing) * spacing + 2)
    font = pil_font(preferred, size)
    boxes: list[tuple[int, int, int, int]] = []
    glyph_boxes: list[tuple[int, int, int, int]] = []
    rng = np.random.default_rng(seed)
    right = int(width * (1 - margin))
    for line in lines:
        cursor = right
        left = right
        for ch in line:
            if ch.isspace():
                cursor -= max(size // 3, 4)
                continue
            cb = font.getbbox(ch)
            gw = max(1, cb[2] - cb[0])
            cursor -= gw
            jitter_y = int(rng.integers(-1, 2))
            jitter_x = int(rng.integers(-1, 2))
            _draw_hand_letter(image, ch, (cursor - 4 + jitter_x, y + jitter_y - 4), font, rng)
            glyph_boxes.append((cursor, y, cursor + gw, y + size))
            left = min(left, cursor)
            cursor -= max(1, size // 16)
        boxes.append((left, y, right, y + size))
        y += line_gap
    mask = np.asarray(image, dtype=np.float32) / 255.0
    mask = reed_pen(mask, nib=2.6 + size / 80.0)
    mask = _keraiai(mask, size)
    # Carbon bleed into the parchment grain.
    bleed = gaussian_filter(mask, sigma=0.65)
    mask = np.clip(np.maximum(mask, bleed * 0.38), 0, 1)
    return GlyphMask(
        mask=mask.astype(np.float32),
        width=width,
        height=height,
        baseline_boxes=boxes,
        direction="rtl",
        glyph_boxes=glyph_boxes,
        align="right",
    )
