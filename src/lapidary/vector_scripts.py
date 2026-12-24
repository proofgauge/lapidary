"""Dedicated vector rasters for Paleo-Hebrew and oracle-bone graphs."""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import gaussian_filter

from lapidary.glyphs import GLYPH_DIR, GlyphMask, _parse_svg_signs, _stamp_svg_group

PALEO_FROM_PHOENICIAN = {chr(0x10900 + i): f"PH{i:02d}" for i in range(22)}
PALEO_FROM_HEBREW = {
    "א": "PH00",
    "ב": "PH01",
    "ג": "PH02",
    "ד": "PH03",
    "ה": "PH04",
    "ו": "PH05",
    "ז": "PH06",
    "ח": "PH07",
    "ט": "PH08",
    "י": "PH09",
    "כ": "PH10",
    "ך": "PH10",
    "ל": "PH11",
    "מ": "PH12",
    "ם": "PH12",
    "נ": "PH13",
    "ן": "PH13",
    "ס": "PH14",
    "ע": "PH15",
    "פ": "PH16",
    "ף": "PH16",
    "צ": "PH17",
    "ץ": "PH17",
    "ק": "PH18",
    "ר": "PH19",
    "ש": "PH20",
    "ת": "PH21",
}
PALEO_FROM_LATIN = {
    "a": "PH00",
    "b": "PH01",
    "g": "PH02",
    "d": "PH03",
    "h": "PH04",
    "w": "PH05",
    "u": "PH05",
    "z": "PH06",
    "H": "PH07",
    "T": "PH08",
    "y": "PH09",
    "i": "PH09",
    "k": "PH10",
    "l": "PH11",
    "m": "PH12",
    "n": "PH13",
    "s": "PH14",
    "o": "PH15",
    "p": "PH16",
    "S": "PH17",
    "q": "PH18",
    "r": "PH19",
    "c": "PH20",
    "t": "PH21",
}

ORACLE_FROM_HAN = {
    "日": "OB-RI",
    "月": "OB-YUE",
    "王": "OB-WANG",
    "人": "OB-REN",
    "大": "OB-DA",
    "天": "OB-TIAN",
    "子": "OB-ZI",
    "女": "OB-NV",
    "田": "OB-TIAN2",
    "山": "OB-SHAN",
    "水": "OB-SHUI",
    "火": "OB-HUO",
    "木": "OB-MU",
    "牛": "OB-NIU",
    "羊": "OB-YANG",
    "馬": "OB-MA",
    "犬": "OB-QUAN",
    "目": "OB-MU2",
    "口": "OB-KOU",
    "卜": "OB-BU",
    "貞": "OB-ZHEN",
    "其": "OB-QI",
    "不": "OB-BU4",
    "于": "OB-YU",
    "在": "OB-ZAI",
    "癸": "OB-GUI",
    "卯": "OB-MAO",
    "帝": "OB-DI",
    "雨": "OB-YU3",
}

ORACLE_READINGS = {
    "OB-RI": "ri",
    "OB-YUE": "yue",
    "OB-WANG": "wang",
    "OB-REN": "ren",
    "OB-DA": "da",
    "OB-TIAN": "tian",
    "OB-ZI": "zi",
    "OB-NV": "nü",
    "OB-TIAN2": "tian",
    "OB-SHAN": "shan",
    "OB-SHUI": "shui",
    "OB-HUO": "huo",
    "OB-MU": "mu",
    "OB-NIU": "niu",
    "OB-YANG": "yang",
    "OB-MA": "ma",
    "OB-QUAN": "quan",
    "OB-MU2": "mu",
    "OB-KOU": "kou",
    "OB-BU": "bu",
    "OB-ZHEN": "zhen",
    "OB-QI": "qi",
    "OB-BU4": "bu",
    "OB-YU": "yu",
    "OB-ZAI": "zai",
    "OB-GUI": "gui",
    "OB-MAO": "mao",
    "OB-DI": "di",
    "OB-YU3": "yu",
}


def paleo_tokens(text: str) -> list[str]:
    tokens: list[str] = []
    for ch in text:
        if ch.isspace() or ch in {"·", "𐤟"}:
            tokens.append(" ")
            continue
        token = PALEO_FROM_PHOENICIAN.get(ch) or PALEO_FROM_HEBREW.get(ch) or PALEO_FROM_LATIN.get(ch)
        if token is None:
            raise ValueError(f"No Paleo-Hebrew vector for {ch!r} U+{ord(ch):04X}")
        tokens.append(token)
    return tokens


def oracle_tokens(text: str) -> list[str]:
    raw = text.replace("\n", " ").split()
    if raw and all(tok.startswith("OB-") or tok in ORACLE_FROM_HAN for tok in raw):
        return [tok if tok.startswith("OB-") else ORACLE_FROM_HAN[tok] for tok in raw]
    tokens: list[str] = []
    for ch in text:
        if ch.isspace():
            continue
        if ch.startswith("OB-"):
            tokens.append(ch)
            continue
        token = ORACLE_FROM_HAN.get(ch)
        if token is None:
            raise ValueError(f"No oracle-bone vector for {ch!r}")
        tokens.append(token)
    if not tokens:
        raise ValueError("Oracle-bone text is empty")
    return tokens


def raster_paleo_hebrew(
    text: str,
    width: int,
    height: int,
    margin: float = 0.12,
) -> GlyphMask:
    signs = _parse_svg_signs(GLYPH_DIR / "paleo_hebrew.svg")
    lines = [ln for ln in text.splitlines() if ln.strip()]
    image = Image.new("L", (width, height), 0)
    draw = ImageDraw.Draw(image)
    inner_h = int(height * (1 - 2 * margin))
    inner_w = int(width * (1 - 2 * margin))
    size = max(16, int(inner_h / (max(len(lines), 1) * 1.45)))
    for _ in range(16):
        widest = 0
        for line in lines:
            tokens = paleo_tokens(line)
            letters = sum(1 for tok in tokens if tok != " ")
            spaces = sum(1 for tok in tokens if tok == " ")
            widest = max(widest, size * letters + max(size // 3, 4) * spaces)
        if widest <= inner_w:
            break
        size = max(12, int(size * 0.88))
    line_gap = int(size * 1.4)
    block_h = line_gap * len(lines)
    y = (height - block_h) // 2
    right = int(width * (1 - margin))
    boxes: list[tuple[int, int, int, int]] = []
    glyph_boxes: list[tuple[int, int, int, int]] = []
    for line in lines:
        tokens = [tok for tok in paleo_tokens(line) if tok != " "]
        spaces = line.count(" ")
        cell = size
        run_w = cell * len(tokens) + max(size // 3, 4) * spaces
        x = right - run_w
        cursor = right
        # Logical order is RTL: first letter at the right.
        seq = paleo_tokens(line)
        for tok in seq:
            if tok == " ":
                cursor -= max(size // 3, 4)
                continue
            cursor -= cell
            _stamp_svg_group(draw, signs[tok], cursor, y, cell)
            glyph_boxes.append((cursor, y, cursor + cell, y + cell))
        boxes.append((x, y, right, y + size))
        y += line_gap
    mask = gaussian_filter(np.asarray(image, dtype=np.float32) / 255.0, sigma=0.4)
    return GlyphMask(
        mask=np.clip(mask, 0, 1),
        width=width,
        height=height,
        baseline_boxes=boxes,
        direction="rtl",
        glyph_boxes=glyph_boxes,
        align="right",
    )


def raster_oracle_bone(
    text: str,
    width: int,
    height: int,
    margin: float = 0.10,
) -> GlyphMask:
    """Top-to-bottom columns that start at the right margin."""
    signs = _parse_svg_signs(GLYPH_DIR / "oracle_bone.svg")
    if "\n" in text:
        columns = [oracle_tokens(ln) for ln in text.splitlines() if ln.strip()]
    else:
        tokens = oracle_tokens(text)
        col_h = max(1, min(8, len(tokens)))
        columns = [tokens[i : i + col_h] for i in range(0, len(tokens), col_h)]
    image = Image.new("L", (width, height), 0)
    draw = ImageDraw.Draw(image)
    longest = max(len(col) for col in columns)
    inner_h = int(height * (1 - 2 * margin))
    cell = max(16, int(inner_h / (longest * 1.15)))
    col_w = int(cell * 1.2)
    block_h = int(cell * 1.12) * longest
    y0 = (height - block_h) // 2
    right = int(width * (1 - margin))
    boxes: list[tuple[int, int, int, int]] = []
    glyph_boxes: list[tuple[int, int, int, int]] = []
    for col_index, column in enumerate(columns):
        # First column is the rightmost.
        x = right - (col_index + 1) * col_w
        for row, tok in enumerate(column):
            if tok not in signs:
                raise ValueError(f"Unknown oracle-bone sign {tok}")
            y = y0 + row * int(cell * 1.12)
            _stamp_svg_group(draw, signs[tok], x, y, cell)
            glyph_boxes.append((x, y, x + cell, y + cell))
        boxes.append((x, y0, x + col_w, y0 + block_h))
    mask = gaussian_filter(np.asarray(image, dtype=np.float32) / 255.0, sigma=0.4)
    return GlyphMask(
        mask=np.clip(mask, 0, 1),
        width=width,
        height=height,
        baseline_boxes=boxes,
        direction="vertical",
        glyph_boxes=glyph_boxes,
        align="right",
    )


def paleo_charset() -> list[str]:
    return [chr(0x10900 + i) for i in range(22)]


def oracle_charset() -> list[str]:
    return list(ORACLE_READINGS)
