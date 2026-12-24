"""Period-accurate orthography: historical scripts, pointing, and 4th-c. Greek Biblical Uncial."""

from __future__ import annotations

import re
import unicodedata

HEBREW_CANTILLATION = range(0x0591, 0x05B0)
HEBREW_NIQQUD = range(0x05B0, 0x05C8)
SYRIAC_POINTS = range(0x0730, 0x074B)
FINALS_TO_MEDIAL = {"ך": "כ", "ם": "מ", "ן": "נ", "ף": "פ", "ץ": "צ"}
MEDIAL_TO_FINAL = {v: k for k, v in FINALS_TO_MEDIAL.items()}
HEBREW_LETTERS = set("אבגדהוזחטיכךלמםנןסעפףצץקרשת")

DEFAULT_PERIOD = {
    "qumran-hebrew": "hasmonean",
    "paleo-hebrew": "paleo",
    "syriac": "estrangela",
    "greek": "classical",
    "latin": "classical",
    "old_italic": "archaic",
}

QUMRAN_PERIODS = {"hasmonean", "herodian", "qumran"}
POINTED_PERIODS = {"masoretic", "pointed", "serto", "vocalized"}
GREEK_UNCIAL_PERIODS = {"uncial-4c", "biblical-uncial", "uncial", "sinaiticus", "vaticanus"}
GREEK_LUNATE_SIGMA = "Ϲ"  # Ϲ — authentic 4th-century Biblical Uncial lunate sigma


def default_period(script: str) -> str:
    return DEFAULT_PERIOD.get(script, "classical")


def is_greek_uncial_period(period: str | None) -> bool:
    return (period or "").strip().lower() in GREEK_UNCIAL_PERIODS


def is_hebrew_point(ch: str) -> bool:
    cp = ord(ch)
    return cp in HEBREW_CANTILLATION or cp in HEBREW_NIQQUD


def strip_hebrew_points(text: str) -> str:
    return "".join(ch for ch in text if not is_hebrew_point(ch))


def strip_syriac_points(text: str) -> str:
    return "".join(ch for ch in text if ord(ch) not in SYRIAC_POINTS)


def _apply_final_forms_word(word: str) -> str:
    chars = list(word)
    letter_indexes = [i for i, ch in enumerate(chars) if ch in HEBREW_LETTERS]
    for idx in letter_indexes[:-1]:
        chars[idx] = FINALS_TO_MEDIAL.get(chars[idx], chars[idx])
    if letter_indexes:
        last = letter_indexes[-1]
        chars[last] = MEDIAL_TO_FINAL.get(chars[last], chars[last])
    return "".join(chars)


def apply_final_forms(text: str) -> str:
    """Apply Hebrew final forms to the last letter of each word, respecting line breaks."""
    out_lines: list[str] = []
    for line in text.split("\n"):
        parts = re.split(r"([ \t]+)", line)
        out_lines.append("".join(p if p.isspace() else _apply_final_forms_word(p) for p in parts))
    return "\n".join(out_lines)


def strip_final_forms(text: str) -> str:
    return "".join(FINALS_TO_MEDIAL.get(ch, ch) for ch in text)


def apply_scriptio_continua(text: str) -> str:
    kept = []
    for ch in text:
        if ch == "\n":
            kept.append(ch)
            continue
        if ch.isspace():
            continue
        category = unicodedata.category(ch)
        if category.startswith("P") and ch not in {"·", "𐤟"}:
            continue
        kept.append(ch)
    return "".join(kept)


def to_greek_biblical_uncial(text: str, scriptio_continua: bool = True) -> str:
    """Convert Greek text to 4th-century Biblical Uncial (majuscule, unaccented, lunate sigma)."""
    decomposed = unicodedata.normalize("NFD", text)
    stripped = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    upper = stripped.upper()
    # Replace modern sigma with authentic 4th-century lunate sigma (Ϲ, U+03F9).
    upper = upper.replace("Σ", GREEK_LUNATE_SIGMA).replace("ς", GREEK_LUNATE_SIGMA)
    if scriptio_continua:
        return apply_scriptio_continua(upper)
    # Still strip modern punctuation in uncial even if spaces were explicitly kept.
    out = []
    for ch in upper:
        if ch == "\n" or ch.isspace():
            out.append(ch)
            continue
        if unicodedata.category(ch).startswith("P"):
            continue
        out.append(ch)
    return "".join(out)


def paleo_word_dividers(text: str) -> str:
    lines = []
    for line in text.splitlines():
        words = [w for w in line.replace("·", " ").split() if w]
        lines.append("·".join(words) if words else line)
    return "\n".join(lines)


def apply_orthography(
    script: str,
    text: str,
    period: str | None = None,
    vocalization: str | None = None,
    scriptio_continua: bool = False,
) -> str:
    """Return inscription text that matches the requested historical period."""
    period = (period or default_period(script)).lower()
    vocalization = (vocalization or "").lower() or None
    pointed = vocalization == "pointed" or period in POINTED_PERIODS

    if script in {"qumran-hebrew", "paleo-hebrew"}:
        if not pointed:
            text = strip_hebrew_points(text)
        if script == "paleo-hebrew" or period == "paleo":
            text = strip_final_forms(text)
            if not scriptio_continua and "·" not in text:
                text = paleo_word_dividers(text)
        else:
            text = apply_final_forms(text)

    if script == "syriac" and not pointed:
        text = strip_syriac_points(text)

    if script == "greek" and period in GREEK_UNCIAL_PERIODS:
        return to_greek_biblical_uncial(text, scriptio_continua=True)

    if scriptio_continua:
        text = apply_scriptio_continua(text)
    return text
