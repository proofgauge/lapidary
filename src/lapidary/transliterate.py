"""Arbitrary English, Romaji, and kana transliteration into ancient scripts."""

from __future__ import annotations

import json
import re
import unicodedata
from dataclasses import asdict, dataclass

from lapidary.catalog import get_script
from lapidary.fonts import assert_text_covered, missing_glyphs

UNDECIPHERED = {"linear_a", "phaistos", "rongorongo", "indus"}

# Hepburn-style kana to romaji. Longest keys first at lookup time.
_KANA = {
    "きゃ": "kya", "きゅ": "kyu", "きょ": "kyo", "しゃ": "sha", "しゅ": "shu", "しょ": "sho",
    "ちゃ": "cha", "ちゅ": "chu", "ちょ": "cho", "にゃ": "nya", "にゅ": "nyu", "にょ": "nyo",
    "ひゃ": "hya", "ひゅ": "hyu", "ひょ": "hyo", "みゃ": "mya", "みゅ": "myu", "みょ": "myo",
    "りゃ": "rya", "りゅ": "ryu", "りょ": "ryo", "ぎゃ": "gya", "ぎゅ": "gyu", "ぎょ": "gyo",
    "じゃ": "ja", "じゅ": "ju", "じょ": "jo", "びゃ": "bya", "びゅ": "byu", "びょ": "byo",
    "ぴゃ": "pya", "ぴゅ": "pyu", "ぴょ": "pyo",
    "キャ": "kya", "キュ": "kyu", "キョ": "kyo", "シャ": "sha", "シュ": "shu", "ショ": "sho",
    "チャ": "cha", "チュ": "chu", "チョ": "cho", "ニャ": "nya", "ニュ": "nyu", "ニョ": "nyo",
    "ヒャ": "hya", "ヒュ": "hyu", "ヒョ": "hyo", "ミャ": "mya", "ミュ": "myu", "ミョ": "myo",
    "リャ": "rya", "リュ": "ryu", "リョ": "ryo", "ギャ": "gya", "ギュ": "gyu", "ギョ": "gyo",
    "ジャ": "ja", "ジュ": "ju", "ジョ": "jo", "ビャ": "bya", "ビュ": "byu", "ビョ": "byo",
    "ピャ": "pya", "ピュ": "pyu", "ピョ": "pyo",
    "あ": "a", "い": "i", "う": "u", "え": "e", "お": "o",
    "か": "ka", "き": "ki", "く": "ku", "け": "ke", "こ": "ko",
    "さ": "sa", "し": "shi", "す": "su", "せ": "se", "そ": "so",
    "た": "ta", "ち": "chi", "つ": "tsu", "て": "te", "と": "to",
    "な": "na", "に": "ni", "ぬ": "nu", "ね": "ne", "の": "no",
    "は": "ha", "ひ": "hi", "ふ": "fu", "へ": "he", "ほ": "ho",
    "ま": "ma", "み": "mi", "む": "mu", "め": "me", "も": "mo",
    "や": "ya", "ゆ": "yu", "よ": "yo",
    "ら": "ra", "り": "ri", "る": "ru", "れ": "re", "ろ": "ro",
    "わ": "wa", "を": "o", "ん": "n",
    "が": "ga", "ぎ": "gi", "ぐ": "gu", "げ": "ge", "ご": "go",
    "ざ": "za", "じ": "ji", "ず": "zu", "ぜ": "ze", "ぞ": "zo",
    "だ": "da", "ぢ": "ji", "づ": "zu", "で": "de", "ど": "do",
    "ば": "ba", "び": "bi", "ぶ": "bu", "べ": "be", "ぼ": "bo",
    "ぱ": "pa", "ぴ": "pi", "ぷ": "pu", "ぺ": "pe", "ぽ": "po",
    "ぁ": "a", "ぃ": "i", "ぅ": "u", "ぇ": "e", "ぉ": "o", "っ": "",
    "ア": "a", "イ": "i", "ウ": "u", "エ": "e", "オ": "o",
    "カ": "ka", "キ": "ki", "ク": "ku", "ケ": "ke", "コ": "ko",
    "サ": "sa", "シ": "shi", "ス": "su", "セ": "se", "ソ": "so",
    "タ": "ta", "チ": "chi", "ツ": "tsu", "テ": "te", "ト": "to",
    "ナ": "na", "ニ": "ni", "ヌ": "nu", "ネ": "ne", "ノ": "no",
    "ハ": "ha", "ヒ": "hi", "フ": "fu", "ヘ": "he", "ホ": "ho",
    "マ": "ma", "ミ": "mi", "ム": "mu", "メ": "me", "モ": "mo",
    "ヤ": "ya", "ユ": "yu", "ヨ": "yo",
    "ラ": "ra", "リ": "ri", "ル": "ru", "レ": "re", "ロ": "ro",
    "ワ": "wa", "ヲ": "o", "ン": "n",
    "ガ": "ga", "ギ": "gi", "グ": "gu", "ゲ": "ge", "ゴ": "go",
    "ザ": "za", "ジ": "ji", "ズ": "zu", "ゼ": "ze", "ゾ": "zo",
    "ダ": "da", "ヂ": "ji", "ヅ": "zu", "デ": "de", "ド": "do",
    "バ": "ba", "ビ": "bi", "ブ": "bu", "ベ": "be", "ボ": "bo",
    "パ": "pa", "ピ": "pi", "プ": "pu", "ペ": "pe", "ポ": "po",
    "ァ": "a", "ィ": "i", "ゥ": "u", "ェ": "e", "ォ": "o", "ッ": "",
    "ー": "", "　": " ",
}


@dataclass
class Mapping:
    source: str
    phonetic: str
    glyph: str
    note: str = ""


@dataclass
class Transliteration:
    script: str
    source: str
    normalized: str
    glyphs: str
    mappings: list[Mapping]
    historical: bool
    label: str

    def to_json(self) -> str:
        payload = asdict(self)
        return json.dumps(payload, ensure_ascii=False, indent=2)

    def table(self) -> str:
        lines = [
            f"script: {self.script}",
            f"source: {self.source}",
            f"normalized: {self.normalized}",
            f"glyphs: {self.glyphs}",
            f"status: {self.label}",
            "source\tphonetic\tglyph\tnote",
        ]
        for item in self.mappings:
            lines.append(f"{item.source}\t{item.phonetic}\t{item.glyph}\t{item.note}")
        return "\n".join(lines)


def kana_to_romaji(text: str) -> str:
    out: list[str] = []
    i = 0
    keys = sorted(_KANA, key=len, reverse=True)
    while i < len(text):
        matched = False
        for key in keys:
            if text.startswith(key, i):
                out.append(_KANA[key])
                i += len(key)
                matched = True
                break
        if not matched:
            out.append(text[i])
            i += 1
    return "".join(out)


def normalize_input(text: str) -> str:
    text = kana_to_romaji(text)
    text = unicodedata.normalize("NFKD", text)
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    return text


def _contains_script_glyphs(script: str, text: str) -> bool:
    info = get_script(script)
    script = info.id
    if info.font_key == "svg":
        tokens = text.split()
        return bool(tokens) and all(tok[:2] in {"RR", "IN"} for tok in tokens)
    if info.id == "oracle-bone":
        tokens = text.replace("\n", " ").split()
        return bool(tokens) and all(tok.startswith("OB-") or tok in "日月王人大夫子" for tok in tokens)
    if info.id == "paleo-hebrew":
        letters = [ch for ch in text if not ch.isspace() and ch not in {"·", "𐤟"}]
        return bool(letters) and all(
            0x10900 <= ord(ch) <= 0x10915 or "\u05d0" <= ch <= "\u05ea" or ch in "ךםןףץ" for ch in letters
        )
    ranges = {
        "egyptian": (0x13000, 0x1342F),
        "cuneiform": (0x12000, 0x123FF),
        "runic": (0x16A0, 0x16FF),
        "greek": (0x0370, 0x03FF),
        "latin": (0x0041, 0x007A),
        "phoenician": (0x10900, 0x1091F),
        "aramaic": (0x10840, 0x1085F),
        "linear_a": (0x10600, 0x10767),
        "phaistos": (0x101D0, 0x101FF),
        "old_persian": (0x103A0, 0x103DF),
        "linear_b": (0x10000, 0x100FF),
        "brahmi": (0x11000, 0x1107F),
        "cypriot": (0x10800, 0x1083F),
        "ugaritic": (0x10380, 0x1039F),
        "ogham": (0x1680, 0x169F),
        "old_italic": (0x10300, 0x1032F),
        "gothic": (0x10330, 0x1034F),
        "coptic": (0x2C80, 0x2CFF),
        "old_turkic": (0x10C00, 0x10C4F),
        "anatolian": (0x14400, 0x1467F),
        "kharoshthi": (0x10A00, 0x10A5F),
        "lycian": (0x10280, 0x1029F),
        "lydian": (0x10920, 0x1093F),
        "carian": (0x102A0, 0x102DF),
        "old_south_arabian": (0x10A60, 0x10A7F),
        "old_north_arabian": (0x10A80, 0x10A9F),
        "nabataean": (0x10880, 0x108AF),
        "palmyrene": (0x10860, 0x1087F),
        "hatran": (0x108E0, 0x108FF),
        "meroitic": (0x10980, 0x109FF),
        "glagolitic": (0x2C00, 0x2C5F),
        "old_hungarian": (0x10C80, 0x10CFF),
        "avestan": (0x10B00, 0x10B3F),
        "pahlavi": (0x10B60, 0x10B7F),
        "parthian": (0x10B40, 0x10B5F),
        "samaritan": (0x0800, 0x083F),
        "elymaic": (0x10FE0, 0x10FFF),
        "manichaean": (0x10AC0, 0x10AFF),
        "old_sogdian": (0x10F00, 0x10F2F),
        "sogdian": (0x10F30, 0x10F6F),
        "old_permic": (0x10350, 0x1037F),
        "tifinagh": (0x2D30, 0x2D7F),
        "psalter_pahlavi": (0x10B80, 0x10BAF),
        "qumran-hebrew": (0x0590, 0x05FF),
        "paleo-hebrew": (0x10900, 0x10915),
        "syriac": (0x0700, 0x074F),
        "geez": (0x1200, 0x137F),
    }
    lo, hi = ranges.get(script, (0, 0))
    letters = [ch for ch in text if not ch.isspace()]
    if not letters:
        return False
    return all(lo <= ord(ch) <= hi or ch in "𓍹𓍺" for ch in letters)


def needs_transliteration(script: str, text: str) -> bool:
    if script == "latin":
        return False
    return not _contains_script_glyphs(script, text)


def _emit(mappings: list[Mapping], source: str, phonetic: str, glyph: str, note: str = "") -> None:
    mappings.append(Mapping(source=source, phonetic=phonetic, glyph=glyph, note=note))


def _map_letters(text: str, table: dict[str, str], note: str = "") -> tuple[str, list[Mapping]]:
    mappings: list[Mapping] = []
    glyphs: list[str] = []
    keys = sorted(table, key=len, reverse=True)
    i = 0
    lower = text.lower()
    while i < len(text):
        ch = text[i]
        if ch.isspace():
            glyphs.append(" ")
            _emit(mappings, ch, "space", " ")
            i += 1
            continue
        matched = False
        for key in keys:
            if lower.startswith(key, i):
                glyph = table[key]
                glyphs.append(glyph)
                _emit(mappings, text[i : i + len(key)], key, glyph, note)
                i += len(key)
                matched = True
                break
        if not matched:
            _emit(mappings, ch, "unmapped", "", "dropped")
            i += 1
    return "".join(glyphs), mappings


def _latin(text: str) -> tuple[str, list[Mapping]]:
    table = {chr(c): chr(c).upper() for c in range(ord("a"), ord("z") + 1)}
    table["u"] = "V"
    table["j"] = "I"
    return _map_letters(text, table, "Classical lapidary capitals; V stands for U.")


def _greek(text: str) -> tuple[str, list[Mapping]]:
    table = {
        "th": "Θ", "ph": "Φ", "ch": "Χ", "ps": "Ψ", "kh": "Χ",
        "a": "Α", "b": "Β", "g": "Γ", "d": "Δ", "e": "Ε", "z": "Ζ", "ē": "Η", "h": "Η",
        "i": "Ι", "k": "Κ", "c": "Κ", "l": "Λ", "m": "Μ", "n": "Ν", "x": "Ξ", "o": "Ο",
        "p": "Π", "r": "Ρ", "s": "Σ", "t": "Τ", "y": "Υ", "u": "Υ", "ō": "Ω", "w": "Ω",
        "q": "Κ", "v": "Β", "f": "Φ",
    }
    return _map_letters(text, table, "Epigraphic Greek capitals.")


def _runic(text: str) -> tuple[str, list[Mapping]]:
    table = {
        "th": "ᚦ", "ng": "ᛜ", "ing": "ᛜ",
        "f": "ᚠ", "u": "ᚢ", "v": "ᚢ", "a": "ᚨ", "r": "ᚱ", "k": "ᚲ", "c": "ᚲ", "q": "ᚲ",
        "g": "ᚷ", "w": "ᚹ", "h": "ᚺ", "n": "ᚾ", "i": "ᛁ", "j": "ᛃ", "y": "ᛁ",
        "p": "ᛈ", "z": "ᛉ", "s": "ᛊ", "t": "ᛏ", "b": "ᛒ", "e": "ᛖ", "m": "ᛗ",
        "l": "ᛚ", "d": "ᛞ", "o": "ᛟ", "x": "ᚲᛊ",
    }
    return _map_letters(text, table, "Elder Futhark.")


def _abjad(text: str, table: dict[str, str], label: str) -> tuple[str, list[Mapping]]:
    return _map_letters(text, table, label)


_PHOENICIAN = {
    "sh": "𐤔", "kh": "𐤇", "ts": "𐤑",
    "a": "𐤀", "b": "𐤁", "g": "𐤂", "d": "𐤃", "h": "𐤄", "e": "𐤄", "w": "𐤅", "u": "𐤅", "o": "𐤅",
    "z": "𐤆", "y": "𐤉", "i": "𐤉", "k": "𐤊", "c": "𐤊", "q": "𐤒", "l": "𐤋", "m": "𐤌", "n": "𐤍",
    "s": "𐤎", "p": "𐤐", "f": "𐤐", "r": "𐤓", "t": "𐤕", "v": "𐤁", "x": "𐤊𐤎",
}
_ARAMAIC = {
    "sh": "𐡔", "kh": "𐡇", "ts": "𐡑",
    "a": "𐡀", "b": "𐡁", "g": "𐡂", "d": "𐡃", "h": "𐡄", "e": "𐡄", "w": "𐡅", "u": "𐡅", "o": "𐡅",
    "z": "𐡆", "y": "𐡉", "i": "𐡉", "k": "𐡊", "c": "𐡊", "q": "𐡒", "l": "𐡋", "m": "𐡌", "n": "𐡍",
    "s": "𐡎", "p": "𐡐", "f": "𐡐", "r": "𐡓", "t": "𐡕", "v": "𐡁", "x": "𐡊𐡎",
}
_UGARITIC = {
    "sh": "𐎌", "kh": "𐎃", "gh": "𐎙", "th": "𐎘",
    "a": "𐎀", "b": "𐎁", "g": "𐎂", "d": "𐎄", "h": "𐎅", "e": "𐎛", "w": "𐎆", "u": "𐎜", "o": "𐎜",
    "z": "𐎇", "y": "𐎊", "i": "𐎛", "k": "𐎋", "c": "𐎋", "q": "𐎖", "l": "𐎍", "m": "𐎎", "n": "𐎐",
    "s": "𐎒", "p": "𐎔", "f": "𐎔", "r": "𐎗", "t": "𐎚", "v": "𐎁", "x": "𐎋𐎒",
}
_EGYPTIAN = {
    "sh": "𓈙", "kh": "𓐍",
    "a": "𓄿", "i": "𓇋", "y": "𓇌", "e": "𓇋", "w": "𓅱", "u": "𓅱", "o": "𓅱",
    "b": "𓃀", "p": "𓊪", "f": "𓆑", "m": "𓅓", "n": "𓈖", "r": "𓂋", "l": "𓂋",
    "h": "𓉔", "s": "𓋴", "k": "𓎡", "c": "𓎡", "q": "𓈎", "g": "𓎼",
    "t": "𓏏", "d": "𓂧", "z": "𓊃", "x": "𓐍", "v": "𓆑", "j": "𓆓",
}
_OGHAM = {
    "ng": "ᚍ",
    "b": "ᚁ", "l": "ᚂ", "f": "ᚃ", "v": "ᚃ", "s": "ᚄ", "n": "ᚅ", "h": "ᚆ",
    "d": "ᚇ", "t": "ᚈ", "c": "ᚉ", "k": "ᚉ", "q": "ᚊ", "m": "ᚋ", "g": "ᚌ",
    "r": "ᚏ", "a": "ᚐ", "o": "ᚑ", "u": "ᚒ", "e": "ᚓ", "i": "ᚔ", "y": "ᚔ",
    "p": "ᚚ", "w": "ᚒ", "z": "ᚎ", "x": "ᚉᚄ",
}
_OLD_ITALIC = {
    "th": "𐌈", "ph": "𐌘", "kh": "𐌙",
    "a": "𐌀", "b": "𐌁", "c": "𐌂", "k": "𐌊", "d": "𐌃", "e": "𐌄", "v": "𐌅", "w": "𐌅",
    "z": "𐌆", "h": "𐌇", "i": "𐌉", "l": "𐌋", "m": "𐌌", "n": "𐌍", "o": "𐌏", "p": "𐌐",
    "q": "𐌒", "r": "𐌓", "s": "𐌔", "t": "𐌕", "u": "𐌖", "f": "𐌚", "x": "𐌗", "g": "𐌂", "y": "𐌉",
}
_GOTHIC = {
    "th": "𐌸", "hw": "𐍈", "kh": "𐍇",
    "a": "𐌰", "b": "𐌱", "g": "𐌲", "d": "𐌳", "e": "𐌴", "q": "𐌵", "z": "𐌶", "h": "𐌷",
    "i": "𐌹", "k": "𐌺", "c": "𐌺", "l": "𐌻", "m": "𐌼", "n": "𐌽", "j": "𐌾", "y": "𐌾",
    "u": "𐌿", "p": "𐍀", "r": "𐍂", "s": "𐍃", "t": "𐍄", "w": "𐍅", "f": "𐍆", "o": "𐍉",
    "v": "𐍅", "x": "𐍇",
}
_COPTIC = {
    "sh": "ϣ", "kh": "ⲭ", "ph": "ⲫ", "th": "ⲑ", "ps": "ⲯ",
    "a": "ⲁ", "b": "ⲃ", "g": "ⲅ", "d": "ⲇ", "e": "ⲉ", "z": "ⲍ", "ē": "ⲏ", "h": "ϩ",
    "i": "ⲓ", "k": "ⲕ", "c": "ⲕ", "l": "ⲗ", "m": "ⲙ", "n": "ⲛ", "x": "ⲝ", "o": "ⲟ",
    "p": "ⲡ", "r": "ⲣ", "s": "ⲥ", "t": "ⲧ", "y": "ⲩ", "u": "ⲩ", "f": "ϥ", "w": "ⲱ", "ō": "ⲱ",
    "q": "ⲕ", "v": "ⲃ", "j": "ϫ",
}


def _syllabary(
    text: str, vowels: str, table: dict[str, str], lone: dict[str, str], note: str
) -> tuple[str, list[Mapping]]:
    mappings: list[Mapping] = []
    glyphs: list[str] = []
    lower = text.lower()
    i = 0
    while i < len(text):
        ch = text[i]
        if ch.isspace():
            glyphs.append(" ")
            _emit(mappings, ch, "space", " ")
            i += 1
            continue
        # Longest consonant cluster + vowel.
        matched = False
        for width in (3, 2, 1):
            chunk = lower[i : i + width]
            if chunk in table:
                glyphs.append(table[chunk])
                _emit(mappings, text[i : i + width], chunk, table[chunk], note)
                i += width
                matched = True
                break
        if matched:
            continue
        if lower[i] in lone:
            # Bare consonant: supply the default vowel sign used by the syllabary.
            key = lower[i] + "a" if lower[i] not in vowels else lower[i]
            glyph = table.get(key) or lone[lower[i]]
            glyphs.append(glyph)
            _emit(mappings, ch, key, glyph, note + " Bare consonants take the default vowel.")
            i += 1
            continue
        _emit(mappings, ch, "unmapped", "", "dropped")
        i += 1
    return "".join(glyphs), mappings


def _linear_b_table() -> tuple[dict[str, str], dict[str, str]]:
    pairs = {
        "a": "𐀀", "e": "𐀁", "i": "𐀂", "o": "𐀃", "u": "𐀄",
        "da": "𐀅", "de": "𐀆", "di": "𐀇", "do": "𐀈", "du": "𐀉",
        "ja": "𐀊", "je": "𐀋", "jo": "𐀍", "ju": "𐀎",
        "ka": "𐀏", "ke": "𐀐", "ki": "𐀑", "ko": "𐀒", "ku": "𐀓",
        "ma": "𐀔", "me": "𐀕", "mi": "𐀖", "mo": "𐀗", "mu": "𐀘",
        "na": "𐀙", "ne": "𐀚", "ni": "𐀛", "no": "𐀜", "nu": "𐀝",
        "pa": "𐀞", "pe": "𐀟", "pi": "𐀠", "po": "𐀡", "pu": "𐀢",
        "qa": "𐀣", "qe": "𐀤", "qi": "𐀥", "qo": "𐀦",
        "ra": "𐀨", "re": "𐀩", "ri": "𐀪", "ro": "𐀫", "ru": "𐀬",
        "sa": "𐀭", "se": "𐀮", "si": "𐀯", "so": "𐀰", "su": "𐀱",
        "ta": "𐀲", "te": "𐀳", "ti": "𐀴", "to": "𐀵", "tu": "𐀶",
        "wa": "𐀷", "we": "𐀸", "wi": "𐀹", "wo": "𐀺",
        "za": "𐀼", "ze": "𐀽", "zo": "𐀿",
    }
    # Linear B writes Greek l- with r- signs, and has no separate b/g/ph series beyond p/k/q approximations.
    for src, dst in (("l", "r"), ("b", "p"), ("g", "k"), ("c", "k"), ("f", "p"), ("v", "w"), ("h", "")):
        for vowel in "aeiou":
            if dst and dst + vowel in pairs:
                pairs[src + vowel] = pairs[dst + vowel]
            elif dst and dst + "a" in pairs:
                pairs[src + vowel] = pairs[dst + "a"]
        if dst and dst + "a" in pairs:
            pairs[src] = pairs[dst + "a"]
    lone = {ch: pairs.get(ch, pairs.get(ch + "a", "")) for ch in "aeioubcdfghjklmnpqrstvwxyz"}
    return pairs, {k: v for k, v in lone.items() if v}


def _cypriot_table() -> tuple[dict[str, str], dict[str, str]]:
    pairs = {
        "a": "𐠀", "e": "𐠁", "i": "𐠂", "o": "𐠃", "u": "𐠄",
        "ja": "𐠅", "jo": "𐠈",
        "ka": "𐠊", "ke": "𐠋", "ki": "𐠌", "ko": "𐠍", "ku": "𐠎",
        "la": "𐠏", "le": "𐠐", "li": "𐠑", "lo": "𐠒", "lu": "𐠓",
        "ma": "𐠔", "me": "𐠕", "mi": "𐠖", "mo": "𐠗", "mu": "𐠘",
        "na": "𐠙", "ne": "𐠚", "ni": "𐠛", "no": "𐠜", "nu": "𐠝",
        "pa": "𐠞", "pe": "𐠟", "pi": "𐠠", "po": "𐠡", "pu": "𐠢",
        "ra": "𐠣", "re": "𐠤", "ri": "𐠥", "ro": "𐠦", "ru": "𐠧",
        "sa": "𐠨", "se": "𐠩", "si": "𐠪", "so": "𐠫", "su": "𐠬",
        "ta": "𐠭", "te": "𐠮", "ti": "𐠯", "to": "𐠰", "tu": "𐠱",
        "wa": "𐠲", "we": "𐠳", "wi": "𐠴", "wo": "𐠵",
        "xa": "𐠷", "xe": "𐠸", "za": "𐠼", "zo": "𐠿",
    }
    for src, dst in (
        ("b", "p"),
        ("g", "k"),
        ("c", "k"),
        ("d", "t"),
        ("f", "p"),
        ("h", ""),
        ("l", "l"),
        ("q", "k"),
        ("v", "w"),
    ):
        for vowel in "aeiou":
            if dst and dst + vowel in pairs:
                pairs[src + vowel] = pairs[dst + vowel]
            elif dst and dst + "a" in pairs:
                pairs[src + vowel] = pairs[dst + "a"]
    lone = {ch: pairs.get(ch, pairs.get(ch + "a", "")) for ch in "abcdefghijklmnopqrstuvwxyz"}
    return pairs, {k: v for k, v in lone.items() if v}


def _old_persian(text: str) -> tuple[str, list[Mapping]]:
    pairs = {
        "a": "𐎠", "i": "𐎡", "u": "𐎢", "e": "𐎡", "o": "𐎢",
        "ka": "𐎣", "ku": "𐎤", "ki": "𐎣", "ke": "𐎣", "ko": "𐎤",
        "ga": "𐎥", "gu": "𐎦", "gi": "𐎥", "ge": "𐎥", "go": "𐎦",
        "xa": "𐎧", "ca": "𐎨", "ja": "𐎩", "ji": "𐎪",
        "ta": "𐎫", "tu": "𐎬", "ti": "𐎫", "te": "𐎫", "to": "𐎬",
        "da": "𐎭", "di": "𐎮", "du": "𐎯", "de": "𐎮", "do": "𐎯",
        "tha": "𐎰", "pa": "𐎱", "ba": "𐎲", "fa": "𐎳",
        "na": "𐎴", "nu": "𐎵", "ni": "𐎴", "ne": "𐎴", "no": "𐎵",
        "ma": "𐎶", "mi": "𐎷", "mu": "𐎸", "me": "𐎷", "mo": "𐎸",
        "ya": "𐎹", "va": "𐎺", "vi": "𐎻", "vu": "𐎺",
        "ra": "𐎼", "ru": "𐎽", "ri": "𐎼", "re": "𐎼", "ro": "𐎽",
        "la": "𐎾", "sa": "𐎿", "za": "𐏀", "sha": "𐏁", "ssa": "𐏂", "ha": "𐏃",
    }
    # Fill remaining CV guesses from the nearest attested Old Persian sign.
    for cons, fallback in (
        ("k", "ka"), ("g", "ga"), ("t", "ta"), ("d", "da"), ("p", "pa"), ("b", "ba"),
        ("n", "na"), ("m", "ma"), ("r", "ra"), ("l", "la"), ("s", "sa"), ("z", "za"),
        ("h", "ha"), ("y", "ya"), ("w", "va"), ("v", "va"), ("f", "fa"), ("c", "ca"),
        ("j", "ja"), ("q", "ka"), ("x", "xa"),
    ):
        for vowel in "aeiou":
            pairs.setdefault(cons + vowel, pairs[fallback])
        pairs.setdefault(cons, pairs[fallback])
    lone = {v: pairs[v] for v in "aeiou"}
    glyphs, mappings = _syllabary(text.replace("sh", "sha"), "aeiou", pairs, lone, "Old Persian semi-syllabary.")
    # Word divider between spaces.
    glyphs = glyphs.replace(" ", " 𐏐 ")
    return glyphs, mappings


def _brahmi(text: str) -> tuple[str, list[Mapping]]:
    cons = {
        "kh": "𑀔", "gh": "𑀖", "ch": "𑀙", "jh": "𑀛", "th": "𑀣", "dh": "𑀥",
        "ph": "𑀨", "bh": "𑀪", "sh": "𑀰",
        "k": "𑀓", "g": "𑀕", "c": "𑀘", "j": "𑀚", "t": "𑀢", "d": "𑀤", "n": "𑀦",
        "p": "𑀧", "b": "𑀩", "m": "𑀫", "y": "𑀬", "r": "𑀭", "l": "𑀮", "v": "𑀯", "w": "𑀯",
        "s": "𑀲", "h": "𑀳", "f": "𑀨", "q": "𑀓", "z": "𑀚", "x": "𑀓𑁆𑀰",
    }
    vowels = {"a": "𑀅", "i": "𑀇", "u": "𑀉", "e": "𑀏", "o": "𑀑"}
    marks = {"a": "", "i": "𑀺", "u": "𑀼", "e": "𑁂", "o": "𑁄"}
    mappings: list[Mapping] = []
    glyphs: list[str] = []
    lower = text.lower()
    i = 0
    keys = sorted(cons, key=len, reverse=True)
    while i < len(text):
        if text[i].isspace():
            glyphs.append(" ")
            _emit(mappings, text[i], "space", " ")
            i += 1
            continue
        matched = None
        for key in keys:
            if lower.startswith(key, i):
                matched = key
                break
        if matched:
            vowel = "a"
            take = len(matched)
            if i + take < len(lower) and lower[i + take] in marks:
                vowel = lower[i + take]
                take += 1
            glyph = cons[matched] + marks[vowel]
            glyphs.append(glyph)
            _emit(mappings, text[i : i + take], matched + vowel, glyph, "Brahmi akshara.")
            i += take
            continue
        if lower[i] in vowels:
            glyphs.append(vowels[lower[i]])
            _emit(mappings, text[i], lower[i], vowels[lower[i]], "Independent Brahmi vowel.")
            i += 1
            continue
        _emit(mappings, text[i], "unmapped", "", "dropped")
        i += 1
    return "".join(glyphs), mappings


def _old_turkic(text: str) -> tuple[str, list[Mapping]]:
    front = set("eiöü")
    mappings: list[Mapping] = []
    glyphs: list[str] = []
    lower = text.lower()
    # Determine local harmony from the nearest vowel.
    def is_front(index: int) -> bool:
        for j in range(index, len(lower)):
            if lower[j] in "aeiouöüı":
                return lower[j] in front or lower[j] == "i"
        for j in range(index - 1, -1, -1):
            if lower[j] in "aeiouöüı":
                return lower[j] in front or lower[j] == "i"
        return False

    table_back = {
        "a": "𐰀", "i": "𐰃", "o": "𐰆", "u": "𐰆", "e": "𐰃",
        "b": "𐰉", "g": "𐰍", "d": "𐰑", "k": "𐰴", "q": "𐰴", "l": "𐰞", "n": "𐰣",
        "r": "𐰺", "s": "𐰽", "t": "𐱃", "y": "𐰖", "m": "𐰢", "p": "𐰯", "z": "𐰔",
        "w": "𐰆", "v": "𐰉", "f": "𐰯", "h": "𐰴", "c": "𐰱", "j": "𐰖", "x": "𐰴",
    }
    table_front = dict(table_back)
    table_front.update({
        "b": "𐰋", "g": "𐰏", "d": "𐰓", "k": "𐰚", "l": "𐰠", "n": "𐰤",
        "r": "𐰼", "s": "𐰾", "t": "𐱅", "y": "𐰘", "o": "𐰇", "u": "𐰇",
    })
    i = 0
    while i < len(text):
        if text[i].isspace():
            glyphs.append(" ")
            _emit(mappings, text[i], "space", " ")
            i += 1
            continue
        if lower.startswith("sh", i):
            glyph = "𐱁" if is_front(i) else "𐰿"
            glyphs.append(glyph)
            _emit(mappings, text[i : i + 2], "sh", glyph, "Orkhon sibilant.")
            i += 2
            continue
        if lower.startswith("ng", i):
            glyphs.append("𐰭")
            _emit(mappings, text[i : i + 2], "ng", "𐰭", "Orkhon eng.")
            i += 2
            continue
        ch = lower[i]
        table = table_front if is_front(i) else table_back
        if ch in table:
            glyphs.append(table[ch])
            harmony = "front" if is_front(i) else "back"
            _emit(mappings, text[i], ch, table[ch], f"Orkhon {harmony}-vowel series.")
        else:
            _emit(mappings, text[i], "unmapped", "", "dropped")
        i += 1
    return "".join(glyphs), mappings


def _anatolian(text: str) -> tuple[str, list[Mapping]]:
    pairs = {
        "a": "𔗷", "i": "𔓯", "u": "𔑺", "e": "𔓯", "o": "𔑺",
        "ha": "𔓶", "hu": "𔕙", "hi": "𔓯", "he": "𔓯", "ho": "𔕙",
        "ka": "𔗧", "ki": "𔗳", "ku": "𔗜", "ke": "𔗳", "ko": "𔗜",
        "la": "𔗲", "li": "𔔹", "lu": "𔗲", "le": "𔔹", "lo": "𔗲",
        "ma": "𔒄", "mi": "𔖻", "mu": "𔑾", "me": "𔖻", "mo": "𔑾",
        "na": "𔐤", "ni": "𔗐", "nu": "𔒴", "ne": "𔗐", "no": "𔒴",
        "pa": "𔕸", "pi": "𔑈", "pu": "𔕸", "pe": "𔑈", "po": "𔕸",
        "ra": "𔖱", "ri": "𔖱", "ru": "𔖱", "re": "𔖱", "ro": "𔖱",
        "sa": "𔗔", "su": "𔖢", "si": "𔗔", "se": "𔗔", "so": "𔖢",
        "ta": "𔑯", "ti": "𔑣", "tu": "𔑯", "te": "𔑣", "to": "𔑯",
        "wa": "𔗬", "wi": "𔗬", "wu": "𔗬", "we": "𔗬", "wo": "𔗬",
        "za": "𔖩", "zi": "𔕠", "zu": "𔖩", "ze": "𔕠", "zo": "𔖩",
    }
    for src, dst in (("b", "p"), ("g", "k"), ("c", "k"), ("d", "t"), ("f", "p"), ("q", "k"), ("v", "w"), ("y", "i")):
        for vowel in "aeiou":
            pairs[src + vowel] = pairs.get(dst + vowel) or pairs.get(dst) or pairs[dst + "a"]
    lone = {v: pairs[v] for v in "aeiou"}
    for cons in "bcdfghjklmnpqrstvwxyz":
        lone[cons] = pairs.get(cons + "a", pairs.get(cons + "i", ""))
    return _syllabary(
        text,
        "aeiou",
        pairs,
        {k: v for k, v in lone.items() if v},
        "Hieroglyphic Luwian phonetic approximation, not a full logographic spelling.",
    )


def _kharoshthi(text: str) -> tuple[str, list[Mapping]]:
    cons = {
        "kh": "𐨑", "gh": "𐨓", "ch": "𐨖", "th": "𐨠", "dh": "𐨢", "ph": "𐨥", "bh": "𐨧", "sh": "𐨭",
        "k": "𐨐", "g": "𐨒", "c": "𐨕", "j": "𐨗", "t": "𐨟", "d": "𐨡", "n": "𐨣",
        "p": "𐨤", "b": "𐨦", "m": "𐨨", "y": "𐨩", "r": "𐨪", "l": "𐨫", "v": "𐨬", "w": "𐨬",
        "s": "𐨯", "h": "𐨱", "f": "𐨥", "q": "𐨐", "z": "𐨗", "x": "𐨐𐨯",
    }
    vowels = {"a": "𐨀", "i": "𐨀𐨁", "u": "𐨀𐨂", "e": "𐨀𐨅", "o": "𐨀𐨆"}
    marks = {"a": "", "i": "𐨁", "u": "𐨂", "e": "𐨅", "o": "𐨆"}
    mappings: list[Mapping] = []
    glyphs: list[str] = []
    lower = text.lower()
    i = 0
    keys = sorted(cons, key=len, reverse=True)
    while i < len(text):
        if text[i].isspace():
            glyphs.append(" ")
            _emit(mappings, text[i], "space", " ")
            i += 1
            continue
        matched = None
        for key in keys:
            if lower.startswith(key, i):
                matched = key
                break
        if matched:
            vowel = "a"
            take = len(matched)
            if i + take < len(lower) and lower[i + take] in marks:
                vowel = lower[i + take]
                take += 1
            glyph = cons[matched] + marks[vowel]
            glyphs.append(glyph)
            _emit(mappings, text[i : i + take], matched + vowel, glyph, "Kharoshthi akshara.")
            i += take
            continue
        if lower[i] in vowels:
            glyphs.append(vowels[lower[i]])
            _emit(mappings, text[i], lower[i], vowels[lower[i]], "Independent Kharoshthi vowel.")
            i += 1
            continue
        _emit(mappings, text[i], "unmapped", "", "dropped")
        i += 1
    return "".join(glyphs), mappings


def _meroitic(text: str) -> tuple[str, list[Mapping]]:
    table = {
        "kh": "𐦭", "sh": "𐦯",
        "a": "𐦠", "e": "𐦡", "i": "𐦢", "o": "𐦣", "u": "𐦣",
        "y": "𐦤", "w": "𐦥", "b": "𐦦", "p": "𐦧", "m": "𐦨", "n": "𐦩",
        "r": "𐦫", "l": "𐦬", "h": "𐦮", "s": "𐦯", "k": "𐦲", "c": "𐦲",
        "q": "𐦳", "t": "𐦴", "d": "𐦷", "g": "𐦲", "f": "𐦧", "v": "𐦦",
        "j": "𐦤", "z": "𐦯", "x": "𐦭",
    }
    return _map_letters(text, table, "Meroitic cursive alphasyllabary; consonants carry an inherent vowel.")


_LYCIAN = {
    "th": "𐊉",
    "a": "𐊀", "e": "𐊁", "b": "𐊂", "g": "𐊄", "d": "𐊅", "i": "𐊆", "w": "𐊇", "z": "𐊈",
    "j": "𐊊", "k": "𐊋", "c": "𐊋", "q": "𐊌", "l": "𐊍", "m": "𐊎", "n": "𐊏", "u": "𐊒",
    "p": "𐊓", "r": "𐊕", "s": "𐊖", "t": "𐊗", "h": "𐊛", "x": "𐊜", "y": "𐊆", "v": "𐊂", "f": "𐊓",
}
_LYDIAN = {
    "a": "𐤠", "b": "𐤡", "g": "𐤢", "d": "𐤣", "e": "𐤤", "v": "𐤥", "w": "𐤥", "i": "𐤦",
    "y": "𐤧", "k": "𐤨", "c": "𐤹", "l": "𐤩", "m": "𐤪", "n": "𐤫", "o": "𐤬", "r": "𐤭",
    "t": "𐤯", "u": "𐤰", "f": "𐤱", "q": "𐤲", "s": "𐤳", "x": "𐤨𐤳", "h": "𐤨", "p": "𐤡", "z": "𐤳",
}
_CARIAN = {
    "sh": "𐊮",
    "a": "𐊠", "d": "𐊢", "l": "𐊣", "r": "𐊥", "b": "𐊩", "m": "𐊪", "o": "𐊫", "t": "𐊭",
    "s": "𐊰", "u": "𐊲", "n": "𐊵", "p": "𐊷", "i": "𐊹", "e": "𐊺", "k": "𐊼", "c": "𐊼",
    "g": "𐋀", "x": "𐊴", "q": "𐊨", "w": "𐊲", "y": "𐊹", "h": "𐊼", "f": "𐊷", "v": "𐊩", "z": "𐊰",
}
_OLD_SOUTH_ARABIAN = {
    "sh": "𐩦", "kh": "𐩭", "gh": "𐩶", "th": "𐩻", "dh": "𐩹",
    "h": "𐩠", "l": "𐩡", "m": "𐩣", "q": "𐩤", "w": "𐩥", "u": "𐩥", "o": "𐩥",
    "r": "𐩧", "b": "𐩨", "t": "𐩩", "k": "𐩫", "c": "𐩫", "n": "𐩬", "s": "𐩪",
    "f": "𐩰", "p": "𐩰", "a": "𐩱", "e": "𐩱", "y": "𐩺", "i": "𐩺", "g": "𐩴",
    "d": "𐩵", "z": "𐩸", "v": "𐩨", "x": "𐩭",
}
_OLD_NORTH_ARABIAN = {
    "sh": "𐪆", "kh": "𐪍", "gh": "𐪖", "th": "𐪛", "dh": "𐪙",
    "h": "𐪀", "l": "𐪁", "m": "𐪃", "q": "𐪄", "w": "𐪅", "u": "𐪅", "o": "𐪅",
    "r": "𐪇", "b": "𐪈", "t": "𐪉", "k": "𐪋", "c": "𐪋", "n": "𐪌", "s": "𐪊",
    "f": "𐪐", "p": "𐪐", "a": "𐪑", "e": "𐪑", "y": "𐪚", "i": "𐪚", "g": "𐪔",
    "d": "𐪕", "z": "𐪘", "v": "𐪈", "x": "𐪍",
}
_NABATAEAN = {
    "sh": "𐢝", "kh": "𐢊",
    "a": "𐢁", "b": "𐢃", "g": "𐢄", "d": "𐢅", "h": "𐢇", "e": "𐢇", "w": "𐢈", "u": "𐢈", "o": "𐢈",
    "z": "𐢉", "y": "𐢍", "i": "𐢍", "k": "𐢏", "c": "𐢏", "l": "𐢑", "m": "𐢓", "n": "𐢕",
    "s": "𐢖", "p": "𐢘", "f": "𐢘", "q": "𐢚", "r": "𐢛", "t": "𐢞", "v": "𐢃", "x": "𐢏𐢖",
}
_PALMYRENE = {
    "sh": "𐡵", "kh": "𐡧",
    "a": "𐡠", "b": "𐡡", "g": "𐡢", "d": "𐡣", "h": "𐡤", "e": "𐡤", "w": "𐡥", "u": "𐡥", "o": "𐡥",
    "z": "𐡦", "y": "𐡩", "i": "𐡩", "k": "𐡪", "c": "𐡪", "l": "𐡫", "m": "𐡬", "n": "𐡮",
    "s": "𐡯", "p": "𐡱", "f": "𐡱", "q": "𐡳", "r": "𐡴", "t": "𐡶", "v": "𐡡", "x": "𐡪𐡯",
}
_HATRAN = {
    "sh": "𐣴", "kh": "𐣧",
    "a": "𐣠", "b": "𐣡", "g": "𐣢", "d": "𐣣", "h": "𐣤", "e": "𐣤", "w": "𐣥", "u": "𐣥", "o": "𐣥",
    "z": "𐣦", "y": "𐣩", "i": "𐣩", "k": "𐣪", "c": "𐣪", "l": "𐣫", "m": "𐣬", "n": "𐣭",
    "s": "𐣮", "p": "𐣰", "f": "𐣰", "q": "𐣲", "r": "𐣣", "t": "𐣵", "v": "𐣡", "x": "𐣪𐣮",
}
_GLAGOLITIC = {
    "sh": "Ⱎ", "ch": "Ⱍ", "zh": "Ⰶ",
    "a": "Ⰰ", "b": "Ⰱ", "v": "Ⰲ", "w": "Ⰲ", "g": "Ⰳ", "d": "Ⰴ", "e": "Ⰵ", "z": "Ⰸ",
    "i": "Ⰹ", "k": "Ⰽ", "c": "Ⱌ", "l": "Ⰾ", "m": "Ⰿ", "n": "Ⱀ", "o": "Ⱁ", "p": "Ⱂ",
    "r": "Ⱃ", "s": "Ⱄ", "t": "Ⱅ", "u": "Ⱆ", "f": "Ⱇ", "h": "Ⱈ", "y": "Ⱛ", "x": "Ⱈ", "q": "Ⰽ",
}
_OLD_HUNGARIAN = {
    "sz": "𐲥", "zs": "𐲰", "cs": "𐲆", "gy": "𐲎", "ly": "𐲗", "ny": "𐲚", "ty": "𐲨",
    "a": "𐲀", "b": "𐲂", "c": "𐲄", "d": "𐲇", "e": "𐲉", "f": "𐲌", "g": "𐲍", "h": "𐲏",
    "i": "𐲐", "j": "𐲒", "k": "𐲓", "l": "𐲖", "m": "𐲘", "n": "𐲙", "o": "𐲛", "p": "𐲠",
    "r": "𐲢", "s": "𐲤", "t": "𐲦", "u": "𐲪", "v": "𐲮", "w": "𐲮", "z": "𐲯", "y": "𐲐",
    "q": "𐲓", "x": "𐲓𐲥",
}
_AVESTAN = {
    "sh": "𐬱", "zh": "𐬲", "kh": "𐬑", "gh": "𐬖", "th": "𐬚", "dh": "𐬜",
    "a": "𐬀", "ā": "𐬁", "e": "𐬈", "o": "𐬊", "i": "𐬌", "u": "𐬎",
    "k": "𐬐", "c": "𐬗", "g": "𐬔", "j": "𐬘", "t": "𐬙", "d": "𐬛", "p": "𐬞",
    "f": "𐬟", "b": "𐬠", "n": "𐬥", "m": "𐬨", "y": "𐬫", "v": "𐬬", "w": "𐬬",
    "r": "𐬭", "l": "𐬭", "s": "𐬯", "z": "𐬰", "h": "𐬵", "q": "𐬐", "x": "𐬑",
}
_PAHLAVI = {
    "sh": "𐭱",
    "a": "𐭠", "b": "𐭡", "g": "𐭢", "d": "𐭣", "h": "𐭤", "e": "𐭤", "w": "𐭥", "u": "𐭥",
    "o": "𐭥", "r": "𐭥", "z": "𐭦", "y": "𐭩", "i": "𐭩", "k": "𐭪", "c": "𐭪", "l": "𐭫",
    "m": "𐭬", "q": "𐭬", "n": "𐭭", "s": "𐭮", "p": "𐭯", "f": "𐭯", "t": "𐭲", "v": "𐭡", "x": "𐭪𐭮",
}
_PARTHIAN = {
    "sh": "𐭔",
    "a": "𐭀", "b": "𐭁", "g": "𐭂", "d": "𐭃", "h": "𐭄", "e": "𐭄", "w": "𐭅", "u": "𐭅", "o": "𐭅",
    "z": "𐭆", "y": "𐭉", "i": "𐭉", "k": "𐭊", "c": "𐭊", "l": "𐭋", "m": "𐭌", "n": "𐭍",
    "s": "𐭎", "p": "𐭐", "f": "𐭐", "q": "𐭒", "r": "𐭓", "t": "𐭕", "v": "𐭁", "x": "𐭊𐭎",
}
_SAMARITAN = {
    "sh": "ࠔ",
    "a": "ࠀ", "b": "ࠁ", "g": "ࠂ", "d": "ࠃ", "h": "ࠄ", "e": "ࠄ", "w": "ࠅ", "u": "ࠅ", "o": "ࠅ",
    "z": "ࠆ", "y": "ࠉ", "i": "ࠉ", "k": "ࠊ", "c": "ࠊ", "l": "ࠋ", "m": "ࠌ", "n": "ࠍ",
    "s": "ࠎ", "p": "ࠐ", "f": "ࠐ", "q": "ࠒ", "r": "ࠓ", "t": "ࠕ", "v": "ࠁ", "x": "ࠊࠎ",
}
_ELYMAIC = {
    "sh": "𐿴",
    "a": "𐿠", "b": "𐿡", "g": "𐿢", "d": "𐿣", "h": "𐿤", "e": "𐿤", "w": "𐿥", "u": "𐿥", "o": "𐿥",
    "z": "𐿦", "y": "𐿩", "i": "𐿩", "k": "𐿪", "c": "𐿪", "l": "𐿫", "m": "𐿬", "n": "𐿭",
    "s": "𐿮", "p": "𐿰", "f": "𐿰", "q": "𐿲", "r": "𐿳", "t": "𐿵", "v": "𐿡", "x": "𐿪𐿮",
}
_MANICHAEAN = {
    "sh": "𐫢", "kh": "𐫒",
    "a": "𐫀", "b": "𐫁", "g": "𐫃", "d": "𐫅", "h": "𐫆", "e": "𐫆", "w": "𐫇", "u": "𐫇", "o": "𐫇",
    "z": "𐫉", "y": "𐫏", "i": "𐫏", "k": "𐫐", "c": "𐫐", "l": "𐫓", "m": "𐫖", "n": "𐫗",
    "s": "𐫘", "p": "𐫛", "f": "𐫜", "q": "𐫞", "r": "𐫡", "t": "𐫤", "v": "𐫁", "x": "𐫒",
}
_OLD_SOGDIAN = {
    "sh": "𐼙",
    "a": "𐼀", "b": "𐼂", "g": "𐼄", "d": "𐼘", "h": "𐼅", "e": "𐼅", "w": "𐼇", "u": "𐼇", "o": "𐼇",
    "z": "𐼈", "y": "𐼊", "i": "𐼊", "k": "𐼋", "c": "𐼋", "l": "𐼌", "m": "𐼍", "n": "𐼎",
    "s": "𐼑", "p": "𐼔", "f": "𐼔", "q": "𐼋", "r": "𐼘", "t": "𐼚", "v": "𐼂", "x": "𐼋𐼑",
}
_SOGDIAN = {
    "sh": "𐽁",
    "a": "𐼰", "b": "𐼱", "g": "𐼲", "d": "𐽀", "h": "𐼳", "e": "𐼳", "w": "𐼴", "u": "𐼴", "o": "𐼴",
    "z": "𐼵", "y": "𐼷", "i": "𐼷", "k": "𐼸", "c": "𐼸", "l": "𐼹", "m": "𐼺", "n": "𐼻",
    "s": "𐼼", "p": "𐼾", "f": "𐽃", "q": "𐼸", "r": "𐽀", "t": "𐽂", "v": "𐼱", "x": "𐼸𐼼",
}
_OLD_PERMIC = {
    "sh": "𐍥",
    "a": "𐍐", "b": "𐍑", "g": "𐍒", "d": "𐍓", "e": "𐍔", "z": "𐍗", "i": "𐍙", "k": "𐍚",
    "c": "𐍭", "l": "𐍛", "m": "𐍜", "n": "𐍝", "o": "𐍩", "p": "𐍟", "r": "𐍠", "s": "𐍡",
    "t": "𐍢", "u": "𐍣", "v": "𐍮", "w": "𐍮", "f": "𐍫", "h": "𐍬", "y": "𐍨", "q": "𐍚", "x": "𐍚𐍡",
}
_TIFINAGH = {
    "sh": "ⵛ", "kh": "ⵅ", "gh": "ⵖ",
    "a": "ⴰ", "b": "ⴱ", "g": "ⴳ", "d": "ⴷ", "e": "ⴻ", "f": "ⴼ", "k": "ⴽ", "c": "ⵛ",
    "h": "ⵀ", "i": "ⵉ", "j": "ⵊ", "l": "ⵍ", "m": "ⵎ", "n": "ⵏ", "p": "ⵒ", "q": "ⵇ",
    "r": "ⵔ", "s": "ⵙ", "t": "ⵜ", "u": "ⵓ", "o": "ⵓ", "w": "ⵡ", "y": "ⵢ", "z": "ⵣ",
    "v": "ⴱ", "x": "ⵅ",
}
_HEBREW = {
    "sh": "ש", "kh": "ח", "ts": "צ", "tz": "צ",
    "a": "א", "b": "ב", "g": "ג", "d": "ד", "h": "ה", "e": "ה", "w": "ו", "u": "ו", "o": "ו", "v": "ו",
    "z": "ז", "y": "י", "i": "י", "k": "כ", "c": "כ", "q": "ק", "l": "ל", "m": "מ", "n": "נ",
    "s": "ס", "p": "פ", "f": "פ", "r": "ר", "t": "ת", "x": "כס",
}
_PALEO = {
    "sh": "𐤔", "kh": "𐤇", "ts": "𐤑",
    "a": "𐤀", "b": "𐤁", "g": "𐤂", "d": "𐤃", "h": "𐤄", "e": "𐤄", "w": "𐤅", "u": "𐤅", "o": "𐤅",
    "z": "𐤆", "y": "𐤉", "i": "𐤉", "k": "𐤊", "c": "𐤊", "q": "𐤒", "l": "𐤋", "m": "𐤌", "n": "𐤍",
    "s": "𐤎", "p": "𐤐", "f": "𐤐", "r": "𐤓", "t": "𐤕", "v": "𐤁", "x": "𐤊𐤎",
}
_SYRIAC = {
    "sh": "ܫ", "kh": "ܚ",
    "a": "ܐ", "b": "ܒ", "g": "ܓ", "d": "ܕ", "h": "ܗ", "e": "ܗ", "w": "ܘ", "u": "ܘ", "o": "ܘ",
    "z": "ܙ", "y": "ܝ", "i": "ܝ", "k": "ܟ", "c": "ܟ", "q": "ܩ", "l": "ܠ", "m": "ܡ", "n": "ܢ",
    "s": "ܣ", "p": "ܦ", "f": "ܦ", "r": "ܪ", "t": "ܬ", "v": "ܒ", "x": "ܟܣ",
}
_GEEZ = {
    "ha": "ሀ", "hu": "ሁ", "hi": "ሂ", "haa": "ሃ", "he": "ሄ", "h": "ህ", "ho": "ሆ",
    "la": "ለ", "lu": "ሉ", "li": "ሊ", "laa": "ላ", "le": "ሌ", "l": "ል", "lo": "ሎ",
    "a": "አ", "u": "ኡ", "i": "ኢ", "aa": "ኣ", "e": "ኤ", "o": "ኦ",
    "ba": "በ", "sa": "ሰ", "ma": "መ", "na": "ነ", "qa": "ቀ", "ta": "ተ", "wa": "ወ", "ya": "የ",
    "ka": "ከ", "ra": "ረ",
}
_PSALTER_PAHLAVI = {
    "sh": "𐮐",
    "a": "𐮀", "b": "𐮁", "g": "𐮂", "d": "𐮃", "h": "𐮄", "e": "𐮄", "w": "𐮅", "u": "𐮅",
    "o": "𐮅", "r": "𐮅", "z": "𐮆", "y": "𐮈", "i": "𐮈", "k": "𐮉", "c": "𐮉", "l": "𐮊",
    "m": "𐮋", "q": "𐮋", "n": "𐮌", "s": "𐮍", "p": "𐮎", "f": "𐮎", "t": "𐮑", "v": "𐮁", "x": "𐮉𐮍",
}


def _oracle_tokens(text: str) -> tuple[str, list[Mapping]]:
    table = {
        "ri": "OB-RI", "sun": "OB-RI", "yue": "OB-YUE", "wang": "OB-WANG", "king": "OB-WANG",
        "ren": "OB-REN", "bu": "OB-BU", "zhen": "OB-ZHEN", "gui": "OB-GUI", "mao": "OB-MAO",
    }
    mappings: list[Mapping] = []
    tokens: list[str] = []
    for word in text.lower().split():
        glyph = table.get(word, "OB-BU")
        tokens.append(glyph)
        _emit(mappings, word, word, glyph, "Conventional oracle-bone graph token.")
    return " ".join(tokens), mappings


def _decorative_cipher(script: str, text: str) -> tuple[str, list[Mapping]]:
    inventories = {
        "linear_a": list("𐘀𐘁𐘂𐘃𐘄𐘅𐘆𐘇𐘈𐘉𐘊𐘋𐘌𐘍𐘎𐘏𐘐𐘑𐘒𐘓𐘔𐘕𐘖𐘗𐘘𐘙"),
        "phaistos": list("𐇐𐇑𐇒𐇓𐇔𐇕𐇖𐇗𐇘𐇙𐇚𐇛𐇜𐇝𐇞𐇟𐇠𐇡𐇢𐇣𐇤𐇥𐇦𐇧𐇨𐇩"),
        "rongorongo": [f"RR{i:02d}" for i in range(1, 9)],
        "indus": [f"IN{i:02d}" for i in range(1, 8)],
    }
    signs = inventories[script]
    mappings: list[Mapping] = []
    glyphs: list[str] = []
    for ch in text:
        if ch.isspace():
            glyphs.append(" ")
            _emit(mappings, ch, "space", " ")
            continue
        idx = (ord(ch.lower()) - ord("a")) % len(signs) if ch.isalpha() else (ord(ch) % len(signs))
        glyph = signs[idx]
        glyphs.append(glyph)
        _emit(mappings, ch, "cipher", glyph, "NON-HISTORICAL decorative cipher.")
    joiner = " " if script in {"rongorongo", "indus"} else ""
    # SVG scripts need space-separated tokens.
    if script in {"rongorongo", "indus"}:
        rendered = " ".join(g for g in glyphs if g != " ")
    else:
        rendered = joiner.join(glyphs) if joiner else "".join(glyphs)
    return rendered, mappings


def transliterate(script: str, text: str, decorative_cipher: bool = False) -> Transliteration:
    info = get_script(script)
    script = info.id
    normalized = normalize_input(text)
    if info.kind == "undeciphered" or script in UNDECIPHERED:
        if not decorative_cipher:
            raise ValueError(
                f"{info.name} is undeciphered. Use a scholarly preset, or pass --decorative-cipher "
                "for a clearly labelled non-historical cipher."
            )
        glyphs, mappings = _decorative_cipher(script, normalized)
        result = Transliteration(
            script=script,
            source=text,
            normalized=normalized,
            glyphs=glyphs,
            mappings=mappings,
            historical=False,
            label="NON-HISTORICAL decorative cipher; the script remains undeciphered.",
        )
    else:
        handlers = {
            "latin": _latin,
            "greek": _greek,
            "runic": _runic,
            "phoenician": lambda s: _abjad(s, _PHOENICIAN, "Phoenician abjad; vowels use matres lectionis."),
            "aramaic": lambda s: _abjad(s, _ARAMAIC, "Imperial Aramaic abjad; vowels use matres lectionis."),
            "ugaritic": lambda s: _abjad(s, _UGARITIC, "Ugaritic alphabet; aleph signs carry the vowels."),
            "egyptian": lambda s: _abjad(s, _EGYPTIAN, "Egyptian uniliteral signs, suitable for a cartouche."),
            "ogham": lambda s: _abjad(s, _OGHAM, "Ogham letter names."),
            "old_italic": lambda s: _abjad(s, _OLD_ITALIC, "Old Italic / Etruscan letters."),
            "gothic": lambda s: _abjad(s, _GOTHIC, "Gothic alphabet."),
            "coptic": lambda s: _abjad(s, _COPTIC, "Coptic letters."),
            "linear_b": lambda s: _syllabary(s, "aeiou", *_linear_b_table(), "Linear B syllabary."),
            "cypriot": lambda s: _syllabary(s, "aeiou", *_cypriot_table(), "Cypriot syllabary."),
            "old_persian": _old_persian,
            "brahmi": _brahmi,
            "old_turkic": _old_turkic,
            "anatolian": _anatolian,
            "cuneiform": lambda s: _abjad(
                s,
                {chr(c): "𒀀" for c in range(ord("a"), ord("z") + 1)},
                "Sumero-Akkadian is logo-syllabic; arbitrary Latin is not auto-spelled. Use a scholarly preset.",
            ),
            "kharoshthi": _kharoshthi,
            "lycian": lambda s: _abjad(s, _LYCIAN, "Lycian alphabet."),
            "lydian": lambda s: _abjad(s, _LYDIAN, "Lydian alphabet."),
            "carian": lambda s: _abjad(s, _CARIAN, "Carian alphabet."),
            "old_south_arabian": lambda s: _abjad(s, _OLD_SOUTH_ARABIAN, "Old South Arabian musnad."),
            "old_north_arabian": lambda s: _abjad(s, _OLD_NORTH_ARABIAN, "Old North Arabian alphabet."),
            "nabataean": lambda s: _abjad(s, _NABATAEAN, "Nabataean abjad."),
            "palmyrene": lambda s: _abjad(s, _PALMYRENE, "Palmyrene abjad."),
            "hatran": lambda s: _abjad(s, _HATRAN, "Hatran abjad; resh shares the daleth letter."),
            "meroitic": _meroitic,
            "glagolitic": lambda s: _abjad(s, _GLAGOLITIC, "Glagolitic capitals."),
            "old_hungarian": lambda s: _abjad(s, _OLD_HUNGARIAN, "Old Hungarian rovás capitals."),
            "avestan": lambda s: _abjad(s, _AVESTAN, "Avestan alphabet."),
            "pahlavi": lambda s: _abjad(s, _PAHLAVI, "Inscriptional Pahlavi abjad."),
            "parthian": lambda s: _abjad(s, _PARTHIAN, "Inscriptional Parthian abjad."),
            "samaritan": lambda s: _abjad(s, _SAMARITAN, "Samaritan letters."),
            "elymaic": lambda s: _abjad(s, _ELYMAIC, "Elymaic abjad."),
            "manichaean": lambda s: _abjad(s, _MANICHAEAN, "Manichaean abjad."),
            "old_sogdian": lambda s: _abjad(s, _OLD_SOGDIAN, "Old Sogdian letters."),
            "sogdian": lambda s: _abjad(s, _SOGDIAN, "Sogdian letters."),
            "old_permic": lambda s: _abjad(s, _OLD_PERMIC, "Old Permic alphabet."),
            "tifinagh": lambda s: _abjad(s, _TIFINAGH, "Tifinagh letters."),
            "psalter_pahlavi": lambda s: _abjad(s, _PSALTER_PAHLAVI, "Psalter Pahlavi abjad."),
            "qumran-hebrew": lambda s: _abjad(s, _HEBREW, "Unpointed Hebrew abjad; final forms are applied later."),
            "paleo-hebrew": lambda s: _abjad(s, _PALEO, "Paleo-Hebrew / Phoenician letters."),
            "syriac": lambda s: _abjad(s, _SYRIAC, "Unpointed Syriac Estrangela."),
            "geez": lambda s: _abjad(s, _GEEZ, "Ge'ez syllabic approximations for Latin input."),
            "oracle-bone": lambda s: _oracle_tokens(s),
        }
        if script == "cuneiform":
            raise ValueError(
                "Sumero-Akkadian cuneiform is logo-syllabic. Use a scholarly preset or native cuneiform text."
            )
        script = info.id
        if script not in handlers:
            raise ValueError(f"No transliterator for script {script!r}")
        glyphs, mappings = handlers[script](normalized)
        glyphs = re.sub(r" +", " ", glyphs).strip()
        result = Transliteration(
            script=script,
            source=text,
            normalized=normalized,
            glyphs=glyphs,
            mappings=mappings,
            historical=True,
            label="Phonetic transliteration for inscription; not a claim of ancient orthography for modern names.",
        )
    preferred = None if info.font_key in {"svg", "paleo", "oracle"} else info.font_key
    if info.font_key not in {"svg", "paleo", "oracle"}:
        missing = missing_glyphs(result.glyphs, preferred)
        if missing:
            raise ValueError(f"Transliteration produced uncovered glyphs: {missing}")
        assert_text_covered(result.glyphs, preferred)
    if not result.glyphs.strip():
        raise ValueError("Transliteration produced no glyphs")
    return result


def _invert_table(table: dict[str, str]) -> dict[str, str]:
    """Prefer the shortest Latin key when several keys share one glyph."""
    inverted: dict[str, str] = {}
    for key, glyph in table.items():
        if len(glyph) != 1:
            continue
        previous = inverted.get(glyph)
        if previous is None or len(key) < len(previous):
            inverted[glyph] = key
    return inverted


_GREEK_REVERSE = {
    "Α": "a", "Β": "b", "Γ": "g", "Δ": "d", "Ε": "e", "Ζ": "z", "Η": "ē", "Θ": "th",
    "Ι": "i", "Κ": "k", "Λ": "l", "Μ": "m", "Ν": "n", "Ξ": "x", "Ο": "o", "Π": "p",
    "Ρ": "r", "Σ": "s", "Τ": "t", "Υ": "y", "Φ": "ph", "Χ": "ch", "Ψ": "ps", "Ω": "ō",
    "α": "a", "β": "b", "γ": "g", "δ": "d", "ε": "e", "ζ": "z", "η": "ē", "θ": "th",
    "ι": "i", "κ": "k", "λ": "l", "μ": "m", "ν": "n", "ξ": "x", "ο": "o", "π": "p",
    "ρ": "r", "σ": "s", "ς": "s", "τ": "t", "υ": "y", "φ": "ph", "χ": "ch", "ψ": "ps", "ω": "ō",
}

_EGYPTIAN_REVERSE = {glyph: key for key, glyph in _EGYPTIAN.items() if len(glyph) == 1}
_EGYPTIAN_REVERSE.update(
    {
        "𓋹": "ꜥnḫ",
        "𓍑": "wḏꜣ",
        "𓋴": "snb",
        "𓄤": "nfr",
        "𓌷": "mꜣꜥ",
        "𓏏": "t",
        "𓁦": "",
    }
)


def reverse_phonetic(script: str, glyphs: str) -> str:
    """Map glyphs back to the phonetic keys used by the transliterator, where unique."""
    script = get_script(script).id
    if script == "oracle-bone":
        from lapidary.vector_scripts import ORACLE_READINGS, oracle_tokens

        try:
            tokens = oracle_tokens(glyphs)
        except ValueError:
            tokens = glyphs.split()
        return " ".join(ORACLE_READINGS.get(tok, tok) for tok in tokens)
    tables: dict[str, dict[str, str]] = {
        "runic": {
            "ᚠ": "f", "ᚢ": "u", "ᚦ": "th", "ᚨ": "a", "ᚱ": "r", "ᚲ": "k", "ᚷ": "g", "ᚹ": "w",
            "ᚺ": "h", "ᚾ": "n", "ᛁ": "i", "ᛃ": "j", "ᛇ": "ï", "ᛈ": "p", "ᛉ": "z", "ᛊ": "s",
            "ᛏ": "t", "ᛒ": "b", "ᛖ": "e", "ᛗ": "m", "ᛚ": "l", "ᛜ": "ng", "ᛞ": "d", "ᛟ": "o",
        },
        "phoenician": _invert_table(_PHOENICIAN),
        "aramaic": _invert_table(_ARAMAIC),
        "ugaritic": _invert_table(_UGARITIC),
        "gothic": _invert_table(_GOTHIC),
        "old_italic": _invert_table(_OLD_ITALIC),
        "ogham": _invert_table(_OGHAM),
        "coptic": _invert_table(_COPTIC),
        "lycian": _invert_table(_LYCIAN),
        "avestan": _invert_table(_AVESTAN),
        "latin": {chr(c): chr(c).lower() for c in range(ord("A"), ord("Z") + 1)}
        | {chr(c): chr(c) for c in range(ord("a"), ord("z") + 1)}
        | {"V": "u", "v": "u"},
        "greek": dict(_GREEK_REVERSE),
        "egyptian": dict(_EGYPTIAN_REVERSE),
        "qumran-hebrew": _invert_table(_HEBREW)
        | {"ך": "k", "ם": "m", "ן": "n", "ף": "p", "ץ": "ts", "ח": "ḥ", "ט": "ṭ", "ע": "ʿ", "צ": "ṣ", "ש": "š"},
        "paleo-hebrew": _invert_table(_PALEO),
        "syriac": _invert_table(_SYRIAC),
        "geez": _invert_table(_GEEZ),
        "samaritan": _invert_table(_SAMARITAN),
        "glagolitic": _invert_table(_GLAGOLITIC),
        "meroitic": {},
        "tifinagh": _invert_table(_TIFINAGH),
        "old_persian": {},
        "brahmi": {},
        "kharoshthi": {},
        "cypriot": {},
        "old_turkic": {},
    }
    table = tables.get(script)
    if table is None:
        # Unknown scripts still return a readable fallback rather than failing the reader.
        return glyphs
    if script == "egyptian":
        parts: list[str] = []
        for ch in glyphs:
            if ch == "\n":
                parts.append("\n")
                continue
            if ch.isspace():
                parts.append(" ")
                continue
            reading = table.get(ch)
            if reading is None:
                folded = unicodedata.normalize("NFD", ch)
                base = "".join(part for part in folded if unicodedata.category(part) != "Mn")
                reading = table.get(base, "?")
            if reading:
                parts.append(reading)
        text = ""
        for part in parts:
            if part in {"\n", " "}:
                text = text.rstrip() + part
            else:
                if text and text[-1] not in {"\n", " "}:
                    text += " "
                text += part
        return text.strip()
    out: list[str] = []
    for ch in glyphs:
        if ch.isspace():
            out.append(ch)
            continue
        folded = unicodedata.normalize("NFD", ch)
        base = "".join(part for part in folded if unicodedata.category(part) != "Mn")
        if ch in table:
            out.append(table[ch])
        elif base in table:
            out.append(table[base])
        elif script == "greek" and base.upper() in table:
            out.append(table[base.upper()])
        else:
            out.append("?")
    return "".join(out)
