"""Raster and vector layout of inscription glyphs."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np
from fontTools.pens.svgPathPen import SVGPathPen
from fontTools.ttLib import TTFont
from PIL import Image, ImageDraw, ImageFont, ImageOps, features
from scipy.ndimage import gaussian_filter, maximum_filter

from lapidary.fonts import assert_text_covered, font_key_for_char, font_path, pil_font

GLYPH_DIR = Path(__file__).resolve().parent / "data" / "glyphs"


@dataclass
class GlyphMask:
    mask: np.ndarray
    width: int
    height: int
    baseline_boxes: list[tuple[int, int, int, int]]
    direction: str = "ltr"
    glyph_boxes: list[tuple[int, int, int, int]] | None = None
    align: str = "center"

    def __post_init__(self) -> None:
        if self.glyph_boxes is None:
            self.glyph_boxes = []


def _line_direction(direction: str) -> str:
    return "rtl" if direction == "rtl" else "ltr"


def needs_shaping(text: str) -> bool:
    """Brahmi and other combining scripts must be drawn as shaped runs, not isolated code points."""
    for ch in text:
        cp = ord(ch)
        if (
            0x11000 <= cp <= 0x1107F
            or 0x10A00 <= cp <= 0x10A5F
            or 0x0800 <= cp <= 0x083F
            or 0x0300 <= cp <= 0x036F
            or 0x0590 <= cp <= 0x05FF
            or 0x0700 <= cp <= 0x074F
        ):
            return True
    return False


def _raqm() -> bool:
    return bool(features.check("raqm"))


def _shaped_bbox(text: str, size: int, key: str, direction: str = "ltr") -> tuple[int, int, int, int]:
    font = pil_font(key, size)
    if _raqm():
        return font.getbbox(text, direction="rtl" if direction == "rtl" else "ltr")
    return font.getbbox(text)


def _measure(text: str, size: int, preferred: str | None) -> tuple[int, int]:
    if not text:
        return 0, size
    if needs_shaping(text):
        key = preferred or font_key_for_char(next(ch for ch in text if not ch.isspace()), preferred) or "sans"
        bbox = _shaped_bbox(text, size, key)
        return max(1, bbox[2] - bbox[0]), max(size, bbox[3] - bbox[1] + size // 4)
    width = 0
    height = size
    for ch in text:
        if ch in "\n\r":
            continue
        key = font_key_for_char(ch, preferred) or "sans"
        font = pil_font(key, size)
        bbox = font.getbbox(ch)
        width += max(bbox[2] - bbox[0], int(size * 0.35)) + max(1, size // 18)
        height = max(height, bbox[3] - bbox[1] + size // 4)
    return width, height


def _draw_shaped(
    draw: ImageDraw.ImageDraw,
    text: str,
    xy: tuple[float, float],
    size: int,
    key: str,
    direction: str = "ltr",
) -> int:
    font = pil_font(key, size)
    if _raqm():
        draw.text(xy, text, font=font, fill=255, direction="rtl" if direction == "rtl" else "ltr")
        bbox = font.getbbox(text, direction="rtl" if direction == "rtl" else "ltr")
    else:
        draw.text(xy, text, font=font, fill=255)
        bbox = font.getbbox(text)
    return max(1, bbox[2] - bbox[0])


def _draw_run(
    draw: ImageDraw.ImageDraw,
    text: str,
    xy: tuple[int, int],
    size: int,
    preferred: str | None,
    direction: str,
) -> int:
    if needs_shaping(text):
        key = preferred or "brahmi"
        return _draw_shaped(draw, text, xy, size, key, direction)
    x, y = xy
    chars = list(text)
    if direction == "rtl":
        chars = list(reversed(chars))
    advances: list[tuple[str, ImageFont.FreeTypeFont, int]] = []
    total = 0
    for ch in chars:
        if ch in "\n\r":
            continue
        key = font_key_for_char(ch, preferred) or "sans"
        font = pil_font(key, size)
        bbox = font.getbbox(ch if ch != " " else "n")
        adv = max(bbox[2] - bbox[0], int(size * 0.28)) + max(1, size // 18)
        if ch == " ":
            adv = max(size // 3, 4)
        advances.append((ch, font, adv))
        total += adv
    cursor = x
    for ch, font, adv in advances:
        if ch != " ":
            draw.text((cursor, y), ch, font=font, fill=255)
        cursor += adv
    return total


def _glyph_boxes_for_line(
    text: str,
    x: int,
    y: int,
    size: int,
    preferred: str | None,
    direction: str,
) -> list[tuple[int, int, int, int]]:
    """Logical-order boxes: first letter is leftmost for LTR and rightmost for RTL."""
    chars = [ch for ch in text if ch not in "\n\r"]
    boxes: list[tuple[int, int, int, int]] = []
    advances: list[tuple[str, int]] = []
    for ch in chars:
        if ch == " ":
            advances.append((ch, max(size // 3, 4)))
            continue
        key = font_key_for_char(ch, preferred) or "sans"
        bbox = pil_font(key, size).getbbox(ch)
        adv = max(bbox[2] - bbox[0], int(size * 0.28)) + max(1, size // 18)
        advances.append((ch, adv))
    if direction == "rtl":
        cursor = x + sum(adv for _ch, adv in advances)
        for ch, adv in advances:
            cursor -= adv
            if ch != " ":
                boxes.append((cursor, y, cursor + adv, y + size))
    else:
        cursor = x
        for ch, adv in advances:
            if ch != " ":
                boxes.append((cursor, y, cursor + adv, y + size))
            cursor += adv
    return boxes


def embolden_mask(mask: np.ndarray, radius: int = 1) -> np.ndarray:
    """Thicken outline-font strokes so a V-cut reads as carved relief."""
    if radius <= 0:
        return mask
    thick = maximum_filter(mask, size=radius * 2 + 1)
    return np.clip(np.maximum(mask, thick * 0.92), 0, 1).astype(np.float32)


def raster_lines(
    text: str,
    width: int,
    height: int,
    preferred: str | None,
    direction: str = "ltr",
    margin: float = 0.10,
    cartouche: bool = False,
) -> GlyphMask:
    assert_text_covered(text, preferred)
    lines = [ln for ln in text.splitlines() if ln.strip()]
    if not lines:
        raise ValueError("Inscription text is empty")
    image = Image.new("L", (width, height), 0)
    draw = ImageDraw.Draw(image)
    inner_w = int(width * (1 - 2 * margin))
    inner_h = int(height * (1 - 2 * margin))
    size = max(12, int(inner_h / (len(lines) * 1.35)))
    # Shrink until every line fits.
    for _ in range(24):
        widest = max(_measure(ln, size, preferred)[0] for ln in lines)
        if widest <= inner_w and size * len(lines) * 1.25 <= inner_h:
            break
        size = max(10, int(size * 0.92))
    line_gap = int(size * 1.28)
    block_h = line_gap * len(lines)
    y = (height - block_h) // 2
    boxes: list[tuple[int, int, int, int]] = []
    glyph_boxes: list[tuple[int, int, int, int]] = []
    align = "right" if direction == "rtl" else "left"
    for line in lines:
        lw, _ = _measure(line, size, preferred)
        # Keep the inscription optically centred; reading order still starts at the
        # right for RTL and at the left for LTR.
        x = (width - lw) // 2
        if direction == "rtl":
            _draw_run(draw, line, (x, y), size, preferred, "rtl")
        else:
            _draw_run(draw, line, (x, y), size, preferred, "ltr")
        boxes.append((x, y, x + lw, y + size))
        glyph_boxes.extend(_glyph_boxes_for_line(line, x, y, size, preferred, direction))
        y += line_gap
    # Text that already contains cartouche signs is framed by those glyphs.
    if cartouche and boxes and "𓍹" not in text and "𓍺" not in text:
        x0 = min(b[0] for b in boxes) - size // 3
        y0 = min(b[1] for b in boxes) - size // 4
        x1 = min(width - size // 3, max(b[2] for b in boxes) + size // 3)
        y1 = max(b[3] for b in boxes) + size // 5
        stroke = max(2, size // 14)
        draw.rounded_rectangle((x0, y0, x1, y1), radius=size // 2, outline=255, width=stroke)
    mask = np.asarray(image, dtype=np.float32) / 255.0
    mask = gaussian_filter(mask, sigma=0.45)
    return GlyphMask(
        mask=np.clip(mask, 0, 1),
        width=width,
        height=height,
        baseline_boxes=boxes,
        direction=direction,
        glyph_boxes=glyph_boxes,
        align=align,
    )


MIRROR_SCRIPTS = {"greek", "latin", "old_italic", "anatolian"}


def _wrap_lines(text: str, width_chars: int) -> list[str]:
    if "\n" in text:
        return [ln for ln in text.splitlines() if ln.strip()]
    words = text.split()
    if len(words) > 1:
        lines: list[str] = []
        current = ""
        for word in words:
            trial = word if not current else current + " " + word
            if len(trial) <= width_chars:
                current = trial
            else:
                if current:
                    lines.append(current)
                current = word
        if current:
            lines.append(current)
        return lines or [text]
    chars = [ch for ch in text if not ch.isspace()]
    if len(chars) <= width_chars:
        return [text]
    return ["".join(chars[i : i + width_chars]) for i in range(0, len(chars), width_chars)]


def _char_advance(ch: str, size: int, preferred: str | None) -> int:
    if ch == " ":
        return max(size // 3, 4)
    key = font_key_for_char(ch, preferred) or "sans"
    bbox = pil_font(key, size).getbbox(ch)
    return max(bbox[2] - bbox[0], int(size * 0.28)) + max(1, size // 18)


def _draw_mirrored_run(
    image: Image.Image,
    text: str,
    xy: tuple[int, int],
    size: int,
    preferred: str | None,
) -> int:
    """Draw a right-to-left run with each letter mirrored, as on archaic boustrophedon stone."""
    x, y = xy
    cursor = x
    for ch in reversed(list(text)):
        adv = _char_advance(ch, size, preferred)
        if ch != " ":
            key = font_key_for_char(ch, preferred) or "sans"
            font = pil_font(key, size)
            bbox = font.getbbox(ch)
            gw = max(1, bbox[2] - bbox[0])
            gh = max(1, bbox[3] - bbox[1])
            glyph = Image.new("L", (gw + 4, gh + 4), 0)
            ImageDraw.Draw(glyph).text((2 - bbox[0], 2 - bbox[1]), ch, font=font, fill=255)
            glyph = ImageOps.mirror(glyph)
            image.paste(glyph, (int(cursor), int(y + bbox[1] - 2)), glyph)
        cursor += adv
    return cursor - x


def raster_boustrophedon(
    text: str,
    width: int,
    height: int,
    preferred: str | None,
    script: str = "",
    start_rtl: bool = False,
    margin: float = 0.10,
) -> GlyphMask:
    """Alternate line direction, reversing and optionally mirroring the return lines."""
    assert_text_covered(text, preferred)
    lines = _wrap_lines(text, 14)
    if not lines:
        raise ValueError("Inscription text is empty")
    image = Image.new("L", (width, height), 0)
    draw = ImageDraw.Draw(image)
    inner_w = int(width * (1 - 2 * margin))
    inner_h = int(height * (1 - 2 * margin))
    size = max(12, int(inner_h / (len(lines) * 1.35)))
    for _ in range(24):
        widest = max(_measure(ln, size, preferred)[0] for ln in lines)
        if widest <= inner_w and size * len(lines) * 1.25 <= inner_h:
            break
        size = max(10, int(size * 0.92))
    line_gap = int(size * 1.28)
    block_h = line_gap * len(lines)
    y = (height - block_h) // 2
    boxes: list[tuple[int, int, int, int]] = []
    mirror = script in MIRROR_SCRIPTS
    for i, line in enumerate(lines):
        rtl = start_rtl ^ (i % 2 == 1)
        lw, _ = _measure(line, size, preferred)
        if rtl:
            x = (width - lw) // 2
            if mirror:
                _draw_mirrored_run(image, line, (x, y), size, preferred)
            else:
                _draw_run(draw, line, (x, y), size, preferred, "rtl")
        else:
            x = (width - lw) // 2
            _draw_run(draw, line, (x, y), size, preferred, "ltr")
        boxes.append((x, y, x + lw, y + size))
        y += line_gap
    mask = np.asarray(image, dtype=np.float32) / 255.0
    mask = gaussian_filter(mask, sigma=0.45)
    return GlyphMask(mask=np.clip(mask, 0, 1), width=width, height=height, baseline_boxes=boxes)


def raster_vertical(
    text: str,
    width: int,
    height: int,
    preferred: str | None,
    columns_rtl: bool = True,
    upward: bool = False,
    margin: float = 0.10,
) -> GlyphMask:
    """Stack glyphs in vertical columns. Egyptian columns run right to left; Ogham reads upward."""
    assert_text_covered(text, preferred)
    if "\n" in text:
        columns = [ln.replace(" ", "") for ln in text.splitlines() if ln.strip()]
    else:
        chars = [ch for ch in text if not ch.isspace()]
        col_h = max(1, min(8, len(chars)))
        columns = ["".join(chars[i : i + col_h]) for i in range(0, len(chars), col_h)]
    if not columns:
        raise ValueError("Inscription text is empty")
    image = Image.new("L", (width, height), 0)
    inner_h = int(height * (1 - 2 * margin))
    longest = max(len(col) for col in columns)
    size = max(12, int(inner_h / (longest * 1.22)))
    for _ in range(16):
        if size * longest * 1.18 <= inner_h and size * len(columns) * 1.35 <= width * (1 - 2 * margin):
            break
        size = max(10, int(size * 0.92))
    glyph_h = int(size * 1.16)
    block_h = glyph_h * longest
    col_w = int(size * 1.28)
    y0 = (height - block_h) // 2
    right = int(width * (1 - margin))
    left = int(width * margin)
    boxes: list[tuple[int, int, int, int]] = []
    glyph_boxes: list[tuple[int, int, int, int]] = []
    for col_index, column in enumerate(columns):
        if columns_rtl:
            # First column starts at the right margin.
            x_left = right - (col_index + 1) * col_w
        else:
            x_left = left + col_index * col_w
        cx = x_left + col_w // 2
        for gi, ch in enumerate(column):
            row = (longest - 1 - gi) if upward else gi
            cy = y0 + row * glyph_h + glyph_h // 2
            _draw_glyph_centered(ImageDraw.Draw(image), ch, cx, cy, size, preferred)
            glyph_boxes.append((x_left, y0 + row * glyph_h, x_left + col_w, y0 + (row + 1) * glyph_h))
        boxes.append((x_left, y0, x_left + col_w, y0 + block_h))
    mask = np.asarray(image, dtype=np.float32) / 255.0
    mask = gaussian_filter(mask, sigma=0.42)
    return GlyphMask(
        mask=np.clip(mask, 0, 1),
        width=width,
        height=height,
        baseline_boxes=boxes,
        direction="vertical",
        glyph_boxes=glyph_boxes,
        align="right" if columns_rtl else "left",
    )


_OGHAM_GROUPS = {
    "ᚁ": ("right", 1),
    "ᚂ": ("right", 2),
    "ᚃ": ("right", 3),
    "ᚄ": ("right", 4),
    "ᚅ": ("right", 5),
    "ᚆ": ("left", 1),
    "ᚇ": ("left", 2),
    "ᚈ": ("left", 3),
    "ᚉ": ("left", 4),
    "ᚊ": ("left", 5),
    "ᚋ": ("across", 1),
    "ᚌ": ("across", 2),
    "ᚍ": ("across", 3),
    "ᚎ": ("across", 4),
    "ᚏ": ("across", 5),
    "ᚐ": ("notch", 1),
    "ᚑ": ("notch", 2),
    "ᚒ": ("notch", 3),
    "ᚓ": ("notch", 4),
    "ᚔ": ("notch", 5),
}


def raster_ogham_stem(
    text: str,
    width: int,
    height: int,
    preferred: str | None,
) -> GlyphMask:
    """Draw Ogham on a vertical stem, reading upward as on a standing stone."""
    cleaned = "".join(ch for ch in text if not ch.isspace())
    if preferred:
        assert_text_covered(cleaned, preferred)
    letters = [ch for ch in cleaned if ch in _OGHAM_GROUPS or ch in {"᚛", "᚜"}]
    if not letters:
        raise ValueError("Ogham text is empty")
    image = Image.new("L", (width, height), 0)
    draw = ImageDraw.Draw(image)
    margin = int(height * 0.07)
    stem_top = margin
    stem_bot = height - margin
    cx = width // 2
    stroke = max(3, min(width, height) // 70)
    reach = max(16, min(width, height) // 9)
    draw.line((cx, stem_top, cx, stem_bot), fill=255, width=stroke)
    usable = stem_bot - stem_top - stroke * 4
    slot = usable / max(len(letters), 1)
    glyph_boxes: list[tuple[int, int, int, int]] = []
    # Read upward: the first letter sits at the bottom of the stem.
    for i, ch in enumerate(letters):
        y = int(stem_bot - stroke * 2 - (i + 0.5) * slot)
        if ch in {"᚛", "᚜"}:
            # Feather marks open away from the text block.
            tip = -1 if ch == "᚛" else 1
            draw.line((cx, y, cx - reach, y + tip * reach // 2), fill=255, width=stroke)
            draw.line((cx, y, cx + reach, y + tip * reach // 2), fill=255, width=stroke)
            draw.line((cx, y, cx - reach // 2, y + tip * reach), fill=255, width=stroke)
            draw.line((cx, y, cx + reach // 2, y + tip * reach), fill=255, width=stroke)
        else:
            side, count = _OGHAM_GROUPS[ch]
            span = max(stroke * 2, int(slot * 0.62))
            start = y + span // 2
            gap = max(stroke + 1, span // max(count, 1))
            for k in range(count):
                yy = start - k * gap
                if side == "right":
                    draw.line((cx, yy, cx + reach, yy), fill=255, width=stroke)
                elif side == "left":
                    draw.line((cx - reach, yy, cx, yy), fill=255, width=stroke)
                elif side == "across":
                    draw.line((cx - reach, yy, cx + reach, yy), fill=255, width=stroke)
                else:
                    draw.line((cx - stroke, yy, cx + stroke, yy), fill=255, width=stroke + 1)
        glyph_boxes.append((cx - reach, y - int(slot // 2), cx + reach, y + int(slot // 2)))
    mask = np.asarray(image, dtype=np.float32) / 255.0
    mask = gaussian_filter(mask, sigma=0.35)
    ink = mask > 0.2
    boxes: list[tuple[int, int, int, int]] = []
    if ink.any():
        ys, xs = np.where(ink)
        boxes.append((int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1))
    return GlyphMask(
        mask=np.clip(mask, 0, 1),
        width=width,
        height=height,
        baseline_boxes=boxes,
        direction="vertical",
        glyph_boxes=glyph_boxes,
        align="center",
    )


def _archimedes_samples(
    cx: float,
    cy: float,
    r_outer: float,
    r_inner: float,
    turns: float,
    theta0: float,
    count: int = 2400,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    theta1 = theta0 + turns * 2 * math.pi
    theta = np.linspace(theta0, theta1, count)
    b = (r_inner - r_outer) / (theta1 - theta0)
    a = r_outer - b * theta0
    radius = a + b * theta
    xs = cx + radius * np.cos(theta)
    ys = cy + radius * np.sin(theta)
    step = np.hypot(np.diff(xs), np.diff(ys))
    arc = np.concatenate([[0.0], np.cumsum(step)])
    return theta, xs, ys, arc


def _interp_spiral(
    arc_target: float,
    theta: np.ndarray,
    xs: np.ndarray,
    ys: np.ndarray,
    arc: np.ndarray,
) -> tuple[float, float, float]:
    idx = int(np.searchsorted(arc, arc_target, side="left"))
    idx = min(max(idx, 1), len(arc) - 1)
    span = float(arc[idx] - arc[idx - 1]) or 1.0
    t = float(np.clip((arc_target - arc[idx - 1]) / span, 0, 1))
    x = float(xs[idx - 1] + (xs[idx] - xs[idx - 1]) * t)
    y = float(ys[idx - 1] + (ys[idx] - ys[idx - 1]) * t)
    th = float(theta[idx - 1] + (theta[idx] - theta[idx - 1]) * t)
    return x, y, th


def raster_spiral(
    text: str,
    width: int,
    height: int,
    preferred: str | None,
) -> GlyphMask:
    """Place Phaistos signs on an inward Archimedes spiral with a stamped channel and group dividers."""
    assert_text_covered(text, preferred)
    groups = [g for g in text.split() if g]
    image = Image.new("L", (width, height), 0)
    draw = ImageDraw.Draw(image)
    cx, cy = width / 2.0, height / 2.0
    extent = float(min(width, height))
    r_outer = extent * 0.400
    r_inner = extent * 0.070
    turns = 4.65
    theta0 = -math.pi / 2
    theta, xs, ys, arc = _archimedes_samples(cx, cy, r_outer, r_inner, turns, theta0)
    total_arc = float(arc[-1])
    band = max(12.0, (r_outer - r_inner) / turns)
    n_signs = max(sum(len(g) for g in groups), 1)
    n_dividers = max(len(groups) - 1, 0)
    usable = total_arc * 0.96
    cursor = total_arc * 0.02
    sign_span = usable / (n_signs + n_dividers * 0.28)
    target = max(14.0, min(band * 0.70, sign_span * 0.86))
    size = max(18, int(target * 1.35))

    # One incised spiral groove. Signs are stamped in the band just inside it.
    rail = max(2, int(target // 8))
    outer_pts = list(zip(xs.tolist(), ys.tolist(), strict=True))
    draw.line(outer_pts, fill=190, width=rail, joint="curve")
    b = (r_inner - r_outer) / (turns * 2 * math.pi)
    a = r_outer - b * theta0

    divider_marks: list[tuple[float, float, float]] = []
    for gi, group in enumerate(groups):
        for ch in group:
            cursor += sign_span * 0.5
            x, y, th = _interp_spiral(cursor, theta, xs, ys, arc)
            radius = math.hypot(x - cx, y - cy)
            seat = max(r_inner * 0.7, radius - band * 0.46)
            x = cx + seat * math.cos(th)
            y = cy + seat * math.sin(th)
            key = font_key_for_char(ch, preferred) or "phaistos"
            font = pil_font(key, size)
            bbox = font.getbbox(ch)
            gw = max(1, bbox[2] - bbox[0])
            gh = max(1, bbox[3] - bbox[1])
            pad = 4
            glyph = Image.new("L", (gw + pad * 2, gh + pad * 2), 0)
            gd = ImageDraw.Draw(glyph)
            gd.text((pad - bbox[0], pad - bbox[1]), ch, font=font, fill=255)
            scale = target / max(gw, gh)
            glyph = glyph.resize(
                (max(2, int(round(glyph.size[0] * scale))), max(2, int(round(glyph.size[1] * scale)))),
                Image.Resampling.BICUBIC,
            )
            # Signs stand radially, feet toward the centre, as on the fired disc.
            angle = math.degrees(th) + 90.0
            rotated = glyph.rotate(-angle, resample=Image.Resampling.BICUBIC, expand=True)
            px = int(round(x - rotated.size[0] / 2))
            py = int(round(y - rotated.size[1] / 2))
            image.paste(rotated, (px, py), rotated)
            cursor += sign_span * 0.5
        if gi < len(groups) - 1:
            cursor += sign_span * 0.28
            divider_marks.append(_interp_spiral(min(cursor, total_arc), theta, xs, ys, arc))

    for _x, _y, th in divider_marks:
        radius = a + b * th
        inner = max(r_inner * 0.62, radius - band * 0.98)
        outer = min(r_outer * 1.01, radius + band * 0.08)
        x0 = cx + inner * math.cos(th)
        y0 = cy + inner * math.sin(th)
        x1 = cx + outer * math.cos(th)
        y1 = cy + outer * math.sin(th)
        draw.line((x0, y0, x1, y1), fill=235, width=max(2, int(target // 8)))

    rim = int(extent * 0.468)
    inner_rim = int(extent * 0.448)
    draw.ellipse((cx - rim, cy - rim, cx + rim, cy + rim), outline=230, width=max(3, int(target // 5)))
    draw.ellipse(
        (cx - inner_rim, cy - inner_rim, cx + inner_rim, cy + inner_rim),
        outline=170,
        width=max(2, int(target // 12)),
    )
    mask = np.asarray(image, dtype=np.float32) / 255.0
    mask = embolden_mask(mask, radius=1)
    mask = gaussian_filter(mask, sigma=0.32)
    return GlyphMask(mask=np.clip(mask, 0, 1), width=width, height=height, baseline_boxes=[])


def _draw_glyph_centered(
    draw: ImageDraw.ImageDraw,
    ch: str,
    cx: float,
    cy: float,
    size: int,
    preferred: str | None,
) -> None:
    key = font_key_for_char(ch, preferred) or "egyptian"
    font = pil_font(key, size)
    bbox = font.getbbox(ch)
    gw = bbox[2] - bbox[0]
    gh = bbox[3] - bbox[1]
    draw.text((cx - gw / 2 - bbox[0], cy - gh / 2 - bbox[1]), ch, font=font, fill=255)


def _draw_shen_knot(draw: ImageDraw.ImageDraw, cx: int, bar_y: int, stroke: int, span: int) -> None:
    """Tied rope ends of a cartouche: a crossbar, two loops, and a central knot."""
    half = max(span // 2, stroke * 6)
    draw.line((cx - half, bar_y, cx + half, bar_y), fill=255, width=stroke)
    loop = max(7, stroke * 3)
    # Left and right rope loops hanging from the bar.
    draw.arc(
        (cx - half - loop // 3, bar_y - loop // 4, cx - half + loop, bar_y + loop),
        200,
        70,
        fill=255,
        width=max(2, stroke - 1),
    )
    draw.arc(
        (cx + half - loop, bar_y - loop // 4, cx + half + loop // 3, bar_y + loop),
        110,
        340,
        fill=255,
        width=max(2, stroke - 1),
    )
    knot_w = max(8, stroke * 4)
    knot_h = max(7, stroke * 3)
    draw.ellipse(
        (cx - knot_w, bar_y - knot_h // 3, cx + knot_w, bar_y + knot_h),
        outline=255,
        width=max(2, stroke - 1),
    )
    draw.line(
        (cx - knot_w // 2, bar_y + knot_h, cx - knot_w, bar_y + knot_h + loop),
        fill=255,
        width=max(2, stroke - 1),
    )
    draw.line(
        (cx + knot_w // 2, bar_y + knot_h, cx + knot_w, bar_y + knot_h + loop),
        fill=255,
        width=max(2, stroke - 1),
    )
    draw.arc(
        (cx - knot_w - loop // 2, bar_y + knot_h // 2, cx, bar_y + knot_h + loop + stroke),
        10,
        170,
        fill=255,
        width=max(2, stroke - 1),
    )
    draw.arc(
        (cx, bar_y + knot_h // 2, cx + knot_w + loop // 2, bar_y + knot_h + loop + stroke),
        10,
        170,
        fill=255,
        width=max(2, stroke - 1),
    )


def raster_cartouche(
    text: str,
    width: int,
    height: int,
    preferred: str | None,
    orient: str = "horizontal",
) -> GlyphMask:
    """Wrap a royal name in a carved oval cartouche with a knotted rope base."""
    cleaned = "".join(ch for ch in text if ch not in "𓍹𓍺" and not ch.isspace())
    if not cleaned:
        raise ValueError("Cartouche text is empty")
    assert_text_covered(cleaned, preferred)
    image = Image.new("L", (width, height), 0)
    draw = ImageDraw.Draw(image)
    stroke = max(3, min(width, height) // 78)
    margin = int(min(width, height) * 0.08)

    if orient == "vertical":
        size = max(16, int(min(width * 0.28, (height - 2 * margin) / (len(cleaned) * 1.22 + 1.6))))
        for _ in range(12):
            widest = 0
            for ch in cleaned:
                key = font_key_for_char(ch, preferred) or "egyptian"
                bbox = pil_font(key, size).getbbox(ch)
                widest = max(widest, bbox[2] - bbox[0])
            if widest <= width * 0.34 and size * len(cleaned) * 1.18 <= height * 0.62:
                break
            size = max(12, int(size * 0.92))
        glyph_h = int(size * 1.16)
        block_h = glyph_h * len(cleaned)
        oval_w = int(max(size * 1.55, width * 0.28))
        oval_h = int(block_h + size * 1.15)
        x0 = (width - oval_w) // 2
        y0 = max(margin, (height - oval_h - size) // 2)
        box = (x0, y0, x0 + oval_w, y0 + oval_h)
        draw.rounded_rectangle(box, radius=oval_w // 2, outline=255, width=stroke)
        cy = y0 + (oval_h - block_h) // 2 + glyph_h // 2
        for ch in cleaned:
            _draw_glyph_centered(draw, ch, width / 2, cy, size, preferred)
            cy += glyph_h
        bar_y = min(height - stroke * 8, box[3] + stroke)
        _draw_shen_knot(draw, width // 2, bar_y, stroke, oval_w)
    else:
        size = max(18, int(height * 0.34))
        inner_limit = int(width * 0.62)
        for _ in range(14):
            lw, _ = _measure(cleaned, size, preferred)
            if lw <= inner_limit and size <= height * 0.42:
                break
            size = max(12, int(size * 0.92))
        lw, _ = _measure(cleaned, size, preferred)
        oval_w = int(min(width - 2 * margin, lw + size * 1.15))
        oval_h = int(min(height * 0.52, size * 1.72))
        x0 = (width - oval_w) // 2
        y0 = (height - oval_h) // 2 - size // 8
        box = (x0, y0, x0 + oval_w, y0 + oval_h)
        draw.rounded_rectangle(box, radius=oval_h // 2, outline=255, width=stroke)
        # Draw the name as a centred run, optically inside the oval.
        x = (width - lw) // 2
        y = y0 + (oval_h - size) // 2
        _draw_run(draw, cleaned, (x, y), size, preferred, "ltr")
        bar_y = min(height - stroke * 8, box[3] + stroke)
        _draw_shen_knot(draw, width // 2, bar_y, stroke, int(oval_w * 0.92))

    mask = np.asarray(image, dtype=np.float32) / 255.0
    mask = embolden_mask(mask, radius=1)
    mask = gaussian_filter(mask, sigma=0.38)
    return GlyphMask(mask=np.clip(mask, 0, 1), width=width, height=height, baseline_boxes=[box])


def _parse_svg_signs(path: Path) -> dict[str, list[str]]:
    tree = ET.parse(path)
    root = tree.getroot()
    ns = {"svg": "http://www.w3.org/2000/svg"}
    signs: dict[str, list[str]] = {}
    for group in root.findall("svg:g", ns):
        gid = group.get("id")
        if not gid:
            continue
        paths: list[str] = []
        for el in list(group):
            tag = el.tag.split("}")[-1]
            if tag == "path" and el.get("d"):
                paths.append(el.get("d", ""))
            elif tag == "circle":
                cx = float(el.get("cx", "0"))
                cy = float(el.get("cy", "0"))
                r = float(el.get("r", "1"))
                paths.append(
                    f"M {cx - r} {cy} A {r} {r} 0 1 0 {cx + r} {cy} A {r} {r} 0 1 0 {cx - r} {cy}"
                )
            elif tag == "ellipse":
                cx = float(el.get("cx", "0"))
                cy = float(el.get("cy", "0"))
                rx = float(el.get("rx", "1"))
                ry = float(el.get("ry", "1"))
                paths.append(
                    f"M {cx - rx} {cy} A {rx} {ry} 0 1 0 {cx + rx} {cy} A {rx} {ry} 0 1 0 {cx - rx} {cy}"
                )
        signs[gid] = paths
    return signs


def raster_svg_sequence(
    text: str,
    width: int,
    height: int,
    script: str,
    direction: str = "ltr",
) -> GlyphMask:
    svg_name = "rongorongo.svg" if script == "rongorongo" else "indus.svg"
    signs = _parse_svg_signs(GLYPH_DIR / svg_name)
    tokens = text.split()
    missing = [tok for tok in tokens if tok not in signs]
    if missing:
        raise ValueError(f"Unknown vector signs: {', '.join(missing)}")
    image = Image.new("L", (width, height), 0)
    draw = ImageDraw.Draw(image)
    n = len(tokens)
    cell = int(min(width * 0.8 / max(n, 1), height * 0.28))
    total_w = cell * n
    x = (width - total_w) // 2
    y = (height - cell) // 2
    order = list(reversed(tokens)) if direction == "rtl" else tokens
    # Simple path raster: sample SVG commands poorly, so stamp via PIL polygons approximated
    # by drawing the source SVG at cell scale using a tiny raster fallback.
    for tok in order:
        _stamp_svg_group(draw, signs[tok], x, y, cell)
        x += cell
    mask = np.asarray(image, dtype=np.float32) / 255.0
    mask = gaussian_filter(mask, sigma=0.5)
    return GlyphMask(mask=np.clip(mask, 0, 1), width=width, height=height, baseline_boxes=[])


def _stamp_svg_group(
    draw: ImageDraw.ImageDraw,
    paths: list[str],
    x: int,
    y: int,
    cell: int,
    stroke: int | None = None,
) -> None:
    # Map the 100x100 design cell used by the bundled SVG groups into the target cell.
    scale = cell / 100.0
    width = stroke if stroke is not None else max(2, cell // 18)
    for d in paths:
        points = _flatten_path(d)
        if len(points) < 2:
            continue
        mapped = [(x + px * scale, y + py * scale) for px, py in points]
        draw.line(mapped, fill=255, width=width)


_TOKEN = re.compile(r"[MmLlHhVvCcQqAaZz]|-?\d*\.?\d+(?:e[-+]?\d+)?")


def _flatten_path(d: str) -> list[tuple[float, float]]:
    tokens = _TOKEN.findall(d)
    pts: list[tuple[float, float]] = []
    i = 0
    cx = cy = 0.0
    start = (0.0, 0.0)
    cmd = "M"
    while i < len(tokens):
        tok = tokens[i]
        if re.fullmatch(r"[MmLlHhVvCcQqAaZz]", tok):
            cmd = tok
            i += 1
            if cmd in "Zz":
                pts.append(start)
            continue
        if cmd in "Mm":
            x = float(tokens[i])
            y = float(tokens[i + 1])
            i += 2
            if cmd == "m":
                x += cx
                y += cy
            cx, cy = x, y
            start = (cx, cy)
            pts.append((cx, cy))
            cmd = "L" if cmd == "M" else "l"
        elif cmd in "Ll":
            x = float(tokens[i])
            y = float(tokens[i + 1])
            i += 2
            if cmd == "l":
                x += cx
                y += cy
            cx, cy = x, y
            pts.append((cx, cy))
        elif cmd in "Hh":
            x = float(tokens[i])
            i += 1
            if cmd == "h":
                x += cx
            cx = x
            pts.append((cx, cy))
        elif cmd in "Vv":
            y = float(tokens[i])
            i += 1
            if cmd == "v":
                y += cy
            cy = y
            pts.append((cx, cy))
        elif cmd in "Cc":
            nums = [float(tokens[i + k]) for k in range(6)]
            i += 6
            if cmd == "c":
                nums = [
                    nums[0] + cx,
                    nums[1] + cy,
                    nums[2] + cx,
                    nums[3] + cy,
                    nums[4] + cx,
                    nums[5] + cy,
                ]
            pts.extend(_cubic((cx, cy), (nums[0], nums[1]), (nums[2], nums[3]), (nums[4], nums[5])))
            cx, cy = nums[4], nums[5]
        elif cmd in "Qq":
            nums = [float(tokens[i + k]) for k in range(4)]
            i += 4
            if cmd == "q":
                nums = [nums[0] + cx, nums[1] + cy, nums[2] + cx, nums[3] + cy]
            pts.extend(_quad((cx, cy), (nums[0], nums[1]), (nums[2], nums[3])))
            cx, cy = nums[2], nums[3]
        elif cmd in "Aa":
            # rx ry rot large sweep x y
            rx = float(tokens[i])
            ry = float(tokens[i + 1])
            x = float(tokens[i + 5])
            y = float(tokens[i + 6])
            i += 7
            if cmd == "a":
                x += cx
                y += cy
            pts.extend(_arc((cx, cy), (x, y), rx, ry))
            cx, cy = x, y
        else:
            i += 1
    return pts


def _cubic(p0, p1, p2, p3, n: int = 12) -> list[tuple[float, float]]:
    out = []
    for i in range(1, n + 1):
        t = i / n
        u = 1 - t
        x = u**3 * p0[0] + 3 * u**2 * t * p1[0] + 3 * u * t**2 * p2[0] + t**3 * p3[0]
        y = u**3 * p0[1] + 3 * u**2 * t * p1[1] + 3 * u * t**2 * p2[1] + t**3 * p3[1]
        out.append((x, y))
    return out


def _quad(p0, p1, p2, n: int = 10) -> list[tuple[float, float]]:
    out = []
    for i in range(1, n + 1):
        t = i / n
        u = 1 - t
        x = u**2 * p0[0] + 2 * u * t * p1[0] + t**2 * p2[0]
        y = u**2 * p0[1] + 2 * u * t * p1[1] + t**2 * p2[1]
        out.append((x, y))
    return out


def _arc(p0, p1, rx, ry, n: int = 16) -> list[tuple[float, float]]:
    # Approximate with a semicircle-like quadratic through the offset midpoint.
    mx = (p0[0] + p1[0]) / 2
    my = (p0[1] + p1[1]) / 2
    dx = p1[0] - p0[0]
    dy = p1[1] - p0[1]
    length = math.hypot(dx, dy) or 1.0
    nx, ny = -dy / length, dx / length
    bulge = max(rx, ry)
    ctrl = (mx + nx * bulge, my + ny * bulge)
    return _quad(p0, ctrl, p1, n=n)


def glyph_svg_paths(text: str, preferred: str | None, size: float = 64.0) -> list[str]:
    """Return SVG path strings for Unicode text, y-down, using font outlines."""
    assert_text_covered(text, preferred)
    paths: list[str] = []
    cursor = 0.0
    fonts: dict[str, TTFont] = {}
    for ch in text:
        if ch == "\n":
            continue
        if ch == " ":
            cursor += size * 0.35
            continue
        key = font_key_for_char(ch, preferred) or "sans"
        if key not in fonts:
            fonts[key] = TTFont(font_path(key))
        font = fonts[key]
        glyph_set = font.getGlyphSet()
        cmap = font.getBestCmap() or {}
        name = cmap.get(ord(ch))
        if not name:
            continue
        pen = SVGPathPen(glyph_set)
        glyph_set[name].draw(pen)
        commands = pen.getCommands()
        upem = font["head"].unitsPerEm
        scale = size / upem
        # Font y is up; SVG y is down. Also translate by cursor.
        transformed = _transform_svg_path(commands, scale, cursor, size * 0.85)
        if transformed:
            paths.append(transformed)
        advance = glyph_set[name].width * scale
        cursor += advance + size * 0.04
    return paths


def _transform_svg_path(commands: str, scale: float, tx: float, ty: float) -> str:
    tokens = _TOKEN.findall(commands)
    out: list[str] = []
    i = 0
    cmd = ""
    while i < len(tokens):
        tok = tokens[i]
        if re.fullmatch(r"[MmLlHhVvCcQqAaZz]", tok):
            cmd = tok
            out.append(tok.upper() if tok.islower() else tok)
            i += 1
            continue
        # Pairwise coordinates for M/L, sextuples for C, etc. Simpler: transform every number pair.
        # SVGPathPen emits absolute commands.
        if cmd in "ML":
            x = float(tokens[i]) * scale + tx
            y = ty - float(tokens[i + 1]) * scale
            out.append(f"{x:.2f}")
            out.append(f"{y:.2f}")
            i += 2
        elif cmd == "C":
            for _ in range(3):
                x = float(tokens[i]) * scale + tx
                y = ty - float(tokens[i + 1]) * scale
                out.append(f"{x:.2f}")
                out.append(f"{y:.2f}")
                i += 2
        elif cmd == "Q":
            for _ in range(2):
                x = float(tokens[i]) * scale + tx
                y = ty - float(tokens[i + 1]) * scale
                out.append(f"{x:.2f}")
                out.append(f"{y:.2f}")
                i += 2
        elif cmd == "H":
            x = float(tokens[i]) * scale + tx
            out.append(f"{x:.2f}")
            i += 1
        elif cmd == "V":
            y = ty - float(tokens[i]) * scale
            out.append(f"{y:.2f}")
            i += 1
        elif cmd == "Z":
            pass
        else:
            out.append(tok)
            i += 1
    return " ".join(out)
