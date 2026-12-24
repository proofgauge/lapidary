"""Font discovery, fallback, and missing-glyph (tofu) checks."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np
from fontTools.ttLib import TTFont
from PIL import Image, ImageDraw, ImageFont

PACKAGE_ROOT = Path(__file__).resolve().parent
BUNDLED_FONT_DIR = PACKAGE_ROOT / "data" / "fonts"

FONT_FILES = {
    "egyptian": "NotoSansEgyptianHieroglyphs-Regular.ttf",
    "cuneiform": "NotoSansCuneiform-Regular.ttf",
    "linear_a": "NotoSansLinearA-Regular.ttf",
    "linear_b": "NotoSansLinearB-Regular.ttf",
    "phaistos": "NotoSansSymbols2-Regular.ttf",
    "runic": "NotoSansRunic-Regular.ttf",
    "phoenician": "NotoSansPhoenician-Regular.ttf",
    "aramaic": "NotoSansImperialAramaic-Regular.ttf",
    "cypriot": "NotoSansCypriot-Regular.ttf",
    "old_persian": "NotoSansOldPersian-Regular.ttf",
    "brahmi": "NotoSansBrahmi-Regular.ttf",
    "ugaritic": "NotoSansUgaritic-Regular.ttf",
    "ogham": "NotoSansOgham-Regular.ttf",
    "old_italic": "NotoSansOldItalic-Regular.ttf",
    "gothic": "NotoSansGothic-Regular.ttf",
    "coptic": "NotoSansCoptic-Regular.ttf",
    "old_turkic": "NotoSansOldTurkic-Regular.ttf",
    "anatolian": "NotoSansAnatolianHieroglyphs-Regular.ttf",
    "kharoshthi": "NotoSansKharoshthi-Regular.ttf",
    "lycian": "NotoSansLycian-Regular.ttf",
    "lydian": "NotoSansLydian-Regular.ttf",
    "carian": "NotoSansCarian-Regular.ttf",
    "old_south_arabian": "NotoSansOldSouthArabian-Regular.ttf",
    "old_north_arabian": "NotoSansOldNorthArabian-Regular.ttf",
    "nabataean": "NotoSansNabataean-Regular.ttf",
    "palmyrene": "NotoSansPalmyrene-Regular.ttf",
    "hatran": "NotoSansHatran-Regular.ttf",
    "meroitic": "NotoSansMeroitic-Regular.ttf",
    "glagolitic": "NotoSansGlagolitic-Regular.ttf",
    "old_hungarian": "NotoSansOldHungarian-Regular.ttf",
    "avestan": "NotoSansAvestan-Regular.ttf",
    "pahlavi": "NotoSansInscriptionalPahlavi-Regular.ttf",
    "parthian": "NotoSansInscriptionalParthian-Regular.ttf",
    "samaritan": "NotoSansSamaritan-Regular.ttf",
    "elymaic": "NotoSansElymaic-Regular.ttf",
    "manichaean": "NotoSansManichaean-Regular.ttf",
    "old_sogdian": "NotoSansOldSogdian-Regular.ttf",
    "sogdian": "NotoSansSogdian-Regular.ttf",
    "old_permic": "NotoSansOldPermic-Regular.ttf",
    "tifinagh": "NotoSansTifinagh-Regular.ttf",
    "psalter_pahlavi": "NotoSansPsalterPahlavi-Regular.ttf",
    "hebrew": "NotoSansHebrew-Regular.ttf",
    "hebrew_serif": "NotoSerifHebrew-Regular.ttf",
    "syriac": "NotoSansSyriac-Regular.ttf",
    "geez": "NotoSerifEthiopic-Regular.ttf",
    "serif": "NotoSerif-Regular.ttf",
    "sans": "NotoSans-Regular.ttf",
}

SYSTEM_FONT_DIRS = (
    Path("/usr/share/fonts/truetype/noto"),
    Path("/usr/local/share/fonts"),
    Path.home() / ".local/share/fonts",
)

FALLBACK_ORDER = (
    "egyptian",
    "cuneiform",
    "linear_a",
    "linear_b",
    "phaistos",
    "runic",
    "phoenician",
    "aramaic",
    "cypriot",
    "old_persian",
    "brahmi",
    "ugaritic",
    "ogham",
    "old_italic",
    "gothic",
    "coptic",
    "old_turkic",
    "anatolian",
    "kharoshthi",
    "lycian",
    "lydian",
    "carian",
    "old_south_arabian",
    "old_north_arabian",
    "nabataean",
    "palmyrene",
    "hatran",
    "meroitic",
    "glagolitic",
    "old_hungarian",
    "avestan",
    "pahlavi",
    "parthian",
    "samaritan",
    "elymaic",
    "manichaean",
    "old_sogdian",
    "sogdian",
    "old_permic",
    "tifinagh",
    "psalter_pahlavi",
    "hebrew",
    "syriac",
    "geez",
    "serif",
    "sans",
)


class FontError(RuntimeError):
    """Raised when a required font or glyph is missing."""


def font_path(key: str) -> Path:
    filename = FONT_FILES[key]
    bundled = BUNDLED_FONT_DIR / filename
    if bundled.is_file():
        return bundled
    for directory in SYSTEM_FONT_DIRS:
        candidate = directory / filename
        if candidate.is_file():
            return candidate
    raise FontError(f"Font {filename} not found in package data or system font directories")


@lru_cache(maxsize=32)
def cmap_for(key: str) -> frozenset[int]:
    font = TTFont(font_path(key))
    points: set[int] = set()
    for table in font["cmap"].tables:
        points.update(table.cmap.keys())
    return frozenset(points)


@lru_cache(maxsize=64)
def pil_font(key: str, size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(str(font_path(key)), size=size)


def font_key_for_char(ch: str, preferred: str | None = None) -> str | None:
    if ch.isspace():
        return preferred or "sans"
    cp = ord(ch)
    if preferred and preferred in FONT_FILES and cp in cmap_for(preferred):
        return preferred
    for key in FALLBACK_ORDER:
        if cp in cmap_for(key):
            return key
    return None


def missing_glyphs(text: str, preferred: str | None = None) -> list[str]:
    missing: list[str] = []
    for ch in text:
        if ch.isspace() or ch in "\n\t":
            continue
        if font_key_for_char(ch, preferred) is None:
            missing.append(ch)
    return missing


def assert_text_covered(text: str, preferred: str | None = None) -> None:
    missing = missing_glyphs(text, preferred)
    if missing:
        shown = " ".join(f"U+{ord(ch):04X}" for ch in missing)
        raise FontError(f"Missing glyphs (tofu risk): {shown}")


def glyph_ink_ratio(ch: str, key: str, size: int = 64) -> float:
    font = pil_font(key, size)
    image = Image.new("L", (size * 3, size * 3), 0)
    draw = ImageDraw.Draw(image)
    draw.text((size // 2, size // 2), ch, font=font, fill=255)
    ink = float(np.asarray(image, dtype=np.float32).sum())
    return ink / (255.0 * image.size[0] * image.size[1])


def looks_like_tofu(ch: str, preferred: str | None = None) -> bool:
    """Return True if the character has no real outline in available fonts."""
    if ch.isspace():
        return False
    key = font_key_for_char(ch, preferred)
    if key is None:
        return True
    # Compare against the font's .notdef by rendering a private-use codepoint
    # that the font does not contain, then checking that the real glyph inks.
    real = glyph_ink_ratio(ch, key)
    missing = glyph_ink_ratio("\uFFFF", key)
    if real <= 0.0005:
        return True
    if abs(real - missing) < 1e-6 and real > 0:
        # Identical coverage to .notdef is treated as tofu.
        return True
    return False


def cjk_font(size: int) -> ImageFont.ImageFont:
    candidates = [
        Path("/tmp/fonts/NotoSansJP-Regular.otf"),
        Path("/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf"),
        Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"),
        font_path("sans"),
    ]
    for path in candidates:
        if path.is_file():
            try:
                return ImageFont.truetype(str(path), size=size)
            except OSError:
                continue
    return ImageFont.load_default()
