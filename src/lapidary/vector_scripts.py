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


_TOKEN_TO_PHOENICIAN = {f"PH{i:02d}": chr(0x10900 + i) for i in range(22)}


def paleo_unicode(text: str) -> str:
    """Normalize Paleo-Hebrew input to Phoenician/Paleo-Hebrew Unicode letters."""
    out: list[str] = []
    for tok in paleo_tokens(text):
        out.append(" " if tok == " " else _TOKEN_TO_PHOENICIAN[tok])
    return "".join(out)


def raster_paleo_hebrew(
    text: str,
    width: int,
    height: int,
    margin: float = 0.12,
) -> GlyphMask:
    """Render authentic Paleo-Hebrew with the bundled Phoenician face and a reed nib."""
    from lapidary.fonts import pil_font
    from lapidary.hebrew_hand import reed_pen

    lines = [paleo_unicode(ln) for ln in text.splitlines() if ln.strip()]
    image = Image.new("L", (width, height), 0)
    draw = ImageDraw.Draw(image)
    inner_h = int(height * (1 - 2 * margin))
    inner_w = int(width * (1 - 2 * margin))
    size = max(18, int(inner_h / (max(len(lines), 1) * 1.35)))
    font = pil_font("phoenician", size)
    for _ in range(16):
        widest = max(font.getbbox(ln)[2] - font.getbbox(ln)[0] for ln in lines)
        if widest <= inner_w:
            break
        size = max(12, int(size * 0.9))
        font = pil_font("phoenician", size)
    line_gap = int(size * 1.35)
    block_h = line_gap * len(lines)
    y = (height - block_h) // 2
    right = int(width * (1 - margin))
    boxes: list[tuple[int, int, int, int]] = []
    glyph_boxes: list[tuple[int, int, int, int]] = []
    for line in lines:
        bbox = font.getbbox(line)
        run_w = max(1, bbox[2] - bbox[0])
        x = right - run_w
        draw.text((right, y), line, font=font, fill=255, direction="rtl", anchor="ra")
        cursor = right
        for ch in line:
            if ch.isspace():
                cursor -= max(size // 3, 4)
                continue
            cb = font.getbbox(ch)
            gw = max(1, cb[2] - cb[0])
            cursor -= gw + max(1, size // 18)
            glyph_boxes.append((cursor, y, cursor + gw, y + size))
        boxes.append((x, y, right, y + size))
        y += line_gap
    mask = reed_pen(np.asarray(image, dtype=np.float32) / 255.0, degrees=35.0)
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


def raster_oracle_bone(
    text: str,
    width: int,
    height: int,
    margin: float = 0.06,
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
    inner_w = int(width * (1 - 2 * margin))
    cell = max(22, int(inner_h / (longest * 1.08)))
    col_w = int(cell * 1.22)
    while cell > 18 and (col_w * len(columns) > inner_w or int(cell * 1.08) * longest > inner_h):
        cell -= 1
        col_w = int(cell * 1.22)
    block_h = int(cell * 1.10) * longest
    block_w = col_w * len(columns)
    y0 = (height - block_h) // 2
    # Keep column order right-to-left, but centre the block on the plate.
    right = (width + block_w) // 2
    boxes: list[tuple[int, int, int, int]] = []
    glyph_boxes: list[tuple[int, int, int, int]] = []
    for col_index, column in enumerate(columns):
        # First column is the rightmost.
        x = right - (col_index + 1) * col_w
        for row, tok in enumerate(column):
            if tok not in signs:
                raise ValueError(f"Unknown oracle-bone sign {tok}")
            y = y0 + row * int(cell * 1.10)
            _stamp_svg_group(draw, signs[tok], x, y, cell, stroke=max(2, cell // 16))
            glyph_boxes.append((x, y, x + cell, y + cell))
        boxes.append((x, y0, x + col_w, y0 + block_h))
    mask = gaussian_filter(np.asarray(image, dtype=np.float32) / 255.0, sigma=0.35)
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
