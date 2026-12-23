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
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import gaussian_filter

from lapidary.fonts import assert_text_covered, font_key_for_char, font_path, pil_font

GLYPH_DIR = Path(__file__).resolve().parent / "data" / "glyphs"


@dataclass
class GlyphMask:
    mask: np.ndarray
    width: int
    height: int
    baseline_boxes: list[tuple[int, int, int, int]]


def _line_direction(direction: str) -> str:
    return "rtl" if direction == "rtl" else "ltr"


def _measure(text: str, size: int, preferred: str | None) -> tuple[int, int]:
    if not text:
        return 0, size
    width = 0
    height = size
    for ch in text:
        key = font_key_for_char(ch, preferred) or "sans"
        font = pil_font(key, size)
        bbox = font.getbbox(ch)
        width += max(bbox[2] - bbox[0], int(size * 0.35)) + max(1, size // 18)
        height = max(height, bbox[3] - bbox[1] + size // 4)
    return width, height


def _draw_run(
    draw: ImageDraw.ImageDraw,
    text: str,
    xy: tuple[int, int],
    size: int,
    preferred: str | None,
    direction: str,
) -> int:
    x, y = xy
    chars = list(text)
    if direction == "rtl":
        chars = list(reversed(chars))
    advances: list[tuple[str, ImageFont.FreeTypeFont, int]] = []
    total = 0
    for ch in chars:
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
    for line in lines:
        lw, _ = _measure(line, size, preferred)
        if direction == "rtl":
            x = (width + lw) // 2
            # Draw RTL by placing the run so its right edge matches.
            run_w = _draw_run(draw, line, (0, 0), size, preferred, "ltr")
            x = (width - run_w) // 2
            _draw_run(draw, line, (x, y), size, preferred, "rtl")
        else:
            x = (width - lw) // 2
            _draw_run(draw, line, (x, y), size, preferred, "ltr")
        boxes.append((x, y, x + lw, y + size))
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
    return GlyphMask(mask=np.clip(mask, 0, 1), width=width, height=height, baseline_boxes=boxes)


def raster_spiral(
    text: str,
    width: int,
    height: int,
    preferred: str | None,
) -> GlyphMask:
    assert_text_covered(text, preferred)
    signs = [ch for ch in text if not ch.isspace()]
    image = Image.new("L", (width, height), 0)
    cx, cy = width / 2.0, height / 2.0
    radius = min(width, height) * 0.40
    size = max(32, int(min(width, height) * 0.135))
    # Place signs along an inward spiral with roughly even arc spacing.
    n = max(len(signs), 1)
    turns = 2.65
    for i, ch in enumerate(signs):
        t = (i + 0.5) / n
        theta = -math.pi / 2 + turns * 2 * math.pi * t
        r = radius * (0.96 - 0.62 * t)
        x = cx + r * math.cos(theta)
        y = cy + r * math.sin(theta)
        key = font_key_for_char(ch, preferred) or "phaistos"
        font = pil_font(key, size)
        canvas = size * 3
        glyph = Image.new("L", (canvas, canvas), 0)
        gd = ImageDraw.Draw(glyph)
        bbox = font.getbbox(ch)
        gw = max(1, bbox[2] - bbox[0])
        gh = max(1, bbox[3] - bbox[1])
        gd.text(((canvas - gw) / 2 - bbox[0], (canvas - gh) / 2 - bbox[1]), ch, font=font, fill=255)
        angle = math.degrees(theta) + 90.0
        rotated = glyph.rotate(-angle, resample=Image.Resampling.BICUBIC, expand=False)
        px = int(round(x - rotated.size[0] / 2))
        py = int(round(y - rotated.size[1] / 2))
        image.paste(rotated, (px, py), rotated)
    # Disc rim and central boss guide, lightly present in the stamp mask.
    draw = ImageDraw.Draw(image)
    rim = int(min(width, height) * 0.46)
    draw.ellipse((cx - rim, cy - rim, cx + rim, cy + rim), outline=180, width=max(2, size // 8))
    mask = np.asarray(image, dtype=np.float32) / 255.0
    mask = gaussian_filter(mask, sigma=0.4)
    return GlyphMask(mask=np.clip(mask, 0, 1), width=width, height=height, baseline_boxes=[])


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
) -> None:
    # Map the 100x100 design cell used by the bundled SVG groups into the target cell.
    scale = cell / 100.0
    for d in paths:
        points = _flatten_path(d)
        if len(points) < 2:
            continue
        mapped = [(x + px * scale, y + py * scale) for px, py in points]
        draw.line(mapped, fill=255, width=max(2, cell // 18))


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
