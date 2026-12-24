"""Period-accurate orthography: strip medieval pointing unless it is requested."""

from __future__ import annotations

import unicodedata

HEBREW_CANTILLATION = range(0x0591, 0x05B0)
HEBREW_NIQQUD = range(0x05B0, 0x05C8)
SYRIAC_POINTS = range(0x0730, 0x074B)
FINALS_TO_MEDIAL = {"ך": "כ", "ם": "מ", "ן": "נ", "ף": "פ", "ץ": "צ"}
MEDIAL_TO_FINAL = {v: k for k, v in FINALS_TO_MEDIAL.items()}
HEBREW_LETTERS = set("אבגדהוזחטיכךלמםנןסעפףצץקרשת")

DEFAULT_PERIOD = {
    "qumran-hebrew": "qumran",
    "paleo-hebrew": "paleo",
    "syriac": "estrangela",
    "greek": "classical",
    "latin": "classical",
    "old_italic": "archaic",
}

POINTED_PERIODS = {"masoretic", "pointed", "serto", "vocalized"}


def default_period(script: str) -> str:
    return DEFAULT_PERIOD.get(script, "classical")


def is_hebrew_point(ch: str) -> bool:
    cp = ord(ch)
    return cp in HEBREW_CANTILLATION or cp in HEBREW_NIQQUD


def strip_hebrew_points(text: str) -> str:
    return "".join(ch for ch in text if not is_hebrew_point(ch))


def strip_syriac_points(text: str) -> str:
    return "".join(ch for ch in text if ord(ch) not in SYRIAC_POINTS)


def apply_final_forms(text: str) -> str:
    """Apply Hebrew final forms to the last letter of each word, leaving points in place."""
    words = []
    for word in text.split(" "):
        chars = list(word)
        letter_indexes = [i for i, ch in enumerate(chars) if ch in HEBREW_LETTERS]
        for idx in letter_indexes[:-1]:
            chars[idx] = FINALS_TO_MEDIAL.get(chars[idx], chars[idx])
        if letter_indexes:
            last = letter_indexes[-1]
            chars[last] = MEDIAL_TO_FINAL.get(chars[last], chars[last])
        words.append("".join(chars))
    return " ".join(words)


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

    if scriptio_continua:
        text = apply_scriptio_continua(text)
    return text
