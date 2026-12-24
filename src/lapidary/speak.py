"""Reconstructed ancient pronunciation and offline or pluggable speech synthesis."""

from __future__ import annotations

import io
import json
import os
import shutil
import subprocess
import tempfile
import urllib.error
import urllib.request
import wave
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from scipy.signal import lfilter

from lapidary.catalog import get_preset, get_script
from lapidary.transliterate import reverse_phonetic, transliterate

SAMPLE_RATE = 22050

# Scripts with a conventional or reconstructed reading. Undeciphered scripts stay silent.
DECIPHERED = {
    "latin": "Classical Latin, reconstructed school pronunciation",
    "greek": "Ancient Greek, reconstructed Attic/Koine",
    "egyptian": "Ancient Egyptian, conventional Egyptological pronunciation",
    "cuneiform": "Akkadian, conventional Assyriological reading of the transliteration",
    "phoenician": "Phoenician, conventional Semitic reading with supplied vowels",
    "runic": "Elder Futhark / early Old Norse",
    "gothic": "Gothic, reconstructed Wulfilian pronunciation",
    "coptic": "Coptic, conventional scholarly pronunciation",
    "old_persian": "Old Persian, conventional reading",
    "brahmi": "Brahmi, Sanskrit/Prakrit conventional reading",
    "kharoshthi": "Kharoshthi, Prakrit conventional reading",
    "aramaic": "Imperial Aramaic, conventional reading with supplied vowels",
    "old_turkic": "Old Turkic, conventional Orkhon reading",
    "ugaritic": "Ugaritic, conventional reading",
    "ogham": "Ogham / Primitive Irish, conventional letter values",
    "old_italic": "Old Italic / Etruscan, conventional letter values",
    "linear_b": "Linear B, Mycenaean Greek syllabic reading",
    "cypriot": "Cypriot syllabary, Arcado-Cypriot reading",
    "lycian": "Lycian, conventional Anatolian reading",
    "avestan": "Avestan, conventional reading",
    "qumran-hebrew": "Second Temple / Qumran Hebrew, reconstructed with pharyngeals and emphatics",
    "paleo-hebrew": "Iron Age and Qumran Hebrew, reconstructed consonantal reading",
    "syriac": "Classical Syriac, Estrangela conventional reading",
    "geez": "Classical Ethiopic / Ge'ez, conventional reading",
    "samaritan": "Samaritan Hebrew, conventional reading",
    "glagolitic": "Old Church Slavonic in Glagolitic, conventional reading",
    "meroitic": "Meroitic, conventional letter values",
    "tifinagh": "Tifinagh / Libyco-Berber, conventional letter values",
    "oracle-bone": "Shang oracle-bone graphs, conventional identifications; phonology not certain",
}

UNDECIPHERED = {"linear_a", "phaistos", "rongorongo", "indus"}

# Egyptological conventional readings for common signs and formulae.
_EGYPTIAN_WORDS = {
    "𓋹": "ankh",
    "𓍑": "wedja",
    "𓋴": "seneb",
    "𓄤": "nefer",
    "𓌷": "maat",
    "𓏏": "t",
    "𓋹𓍑𓋴": "ankh wedja seneb",
}

_LATIN_IPA = {
    "a": "a", "e": "e", "i": "i", "o": "o", "u": "u", "y": "y",
    "b": "b", "c": "k", "d": "d", "f": "f", "g": "g", "h": "h",
    "k": "k", "l": "l", "m": "m", "n": "n", "p": "p", "q": "k",
    "r": "r", "s": "s", "t": "t", "v": "w", "x": "ks", "z": "z",
}

_GREEK_IPA = {
    "α": "a", "β": "b", "γ": "g", "δ": "d", "ε": "e", "ζ": "zd",
    "η": "ɛː", "θ": "tʰ", "ι": "i", "κ": "k", "λ": "l", "μ": "m",
    "ν": "n", "ξ": "ks", "ο": "o", "π": "p", "ρ": "r", "σ": "s",
    "ς": "s", "τ": "t", "υ": "y", "φ": "pʰ", "χ": "kʰ", "ψ": "ps",
    "ω": "ɔː",
}

# Formant targets: F1, F2, F3, voiced, duration scale.
_VOWELS = {
    "a": (750, 1200, 2600, 1.0),
    "ɑ": (750, 1100, 2500, 1.0),
    "e": (500, 1800, 2600, 0.95),
    "ɛ": (560, 1750, 2550, 0.95),
    "i": (320, 2300, 3000, 0.9),
    "o": (500, 900, 2500, 0.95),
    "ɔ": (600, 950, 2500, 0.95),
    "u": (340, 800, 2300, 0.9),
    "y": (320, 1800, 2400, 0.9),
    "ə": (500, 1500, 2500, 0.7),
}

_CONSONANTS = {
    "p": ("burst", 0.07, False),
    "b": ("burst", 0.07, True),
    "t": ("burst", 0.06, False),
    "d": ("burst", 0.06, True),
    "k": ("burst", 0.07, False),
    "g": ("burst", 0.07, True),
    "m": ("nasal", 0.08, True),
    "n": ("nasal", 0.07, True),
    "f": ("fric", 0.09, False),
    "v": ("fric", 0.08, True),
    "s": ("fric", 0.10, False),
    "z": ("fric", 0.09, True),
    "ʃ": ("fric", 0.10, False),
    "h": ("fric", 0.07, False),
    "ħ": ("fric", 0.10, False),
    "ʕ": ("fric", 0.09, True),
    "ʔ": ("burst", 0.04, False),
    "q": ("burst", 0.07, False),
    "tˤ": ("burst", 0.07, False),
    "sˤ": ("fric", 0.10, False),
    "x": ("fric", 0.09, False),
    "θ": ("fric", 0.08, False),
    "l": ("liquid", 0.07, True),
    "r": ("liquid", 0.06, True),
    "w": ("glide", 0.06, True),
    "j": ("glide", 0.06, True),
}


@dataclass
class SpeakResult:
    script: str
    pronunciation_status: str
    system: str
    text: str
    transliteration: str
    ipa: str
    speakable: str
    wav: str
    reverb: str
    tts_provider: str
    notes: str

    def to_dict(self) -> dict:
        return asdict(self)

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, indent=2)


def pronunciation_status(script: str) -> str:
    info = get_script(script)
    script = info.id
    if script in UNDECIPHERED or info.kind == "undeciphered":
        return "undeciphered"
    if script in DECIPHERED:
        return "conventional"
    return "conventional" if info.kind == "deciphered" else "undeciphered"


def _looks_like_glyphs(script: str, text: str) -> bool:
    info = get_script(script)
    if info.font_key == "svg":
        return True
    letters = [ch for ch in text if not ch.isspace()]
    if not letters:
        return False
    ascii_letters = sum(1 for ch in letters if ord(ch) < 128)
    return ascii_letters < 0.6 * len(letters)


def _egyptian_speakable(text: str) -> str:
    compact = "".join(ch for ch in text if not ch.isspace())
    if compact in _EGYPTIAN_WORDS:
        return _EGYPTIAN_WORDS[compact]
    words: list[str] = []
    for ch in text:
        if ch.isspace():
            continue
        words.append(_EGYPTIAN_WORDS.get(ch, reverse_phonetic("egyptian", ch)))
    return " ".join(word for word in words if word and word != "?")


def resolve_utterance(
    script: str,
    text: str | None = None,
    preset: str | None = None,
    do_transliterate: bool = False,
) -> tuple[str, str, str]:
    """Return (source text, transliteration, speakable conventional reading)."""
    if preset:
        item = get_preset(preset)
        if item.script != script:
            raise ValueError(f"Preset {preset} belongs to {item.script}, not {script}")
        source = item.text
        translit = item.transliteration
    elif text:
        source = text
        translit = ""
    else:
        raise ValueError("speak needs --text or --preset")

    if do_transliterate and text and not preset:
        converted = transliterate(script, text)
        source = converted.glyphs
        translit = converted.normalized

    if script == "egyptian":
        speakable = _egyptian_speakable(source) if _looks_like_glyphs(script, source) else source
        if not translit:
            translit = reverse_phonetic("egyptian", source) if _looks_like_glyphs(script, source) else source
        return source, translit, speakable

    if not translit:
        if _looks_like_glyphs(script, source):
            translit = reverse_phonetic(script, source)
        else:
            translit = source
    speakable = translit if translit and "?" not in translit else source
    if script == "latin" and source.replace(" ", "").upper() == "SPQR":
        speakable = "senatus populusque romanus"
        translit = translit or "Senatus Populusque Romanus"
    return source, translit, speakable


def _strip_marks(text: str) -> str:
    import unicodedata

    folded = unicodedata.normalize("NFD", text.lower())
    return "".join(ch for ch in folded if unicodedata.category(ch) != "Mn")


_HEBREW_IPA = {
    "א": "ʔ", "ב": "b", "ג": "g", "ד": "d", "ה": "h", "ו": "w", "ז": "z", "ח": "ħ",
    "ט": "tˤ", "י": "j", "כ": "k", "ך": "k", "ל": "l", "מ": "m", "ם": "m", "נ": "n",
    "ן": "n", "ס": "s", "ע": "ʕ", "פ": "p", "ף": "p", "צ": "sˤ", "ץ": "sˤ", "ק": "q",
    "ר": "r", "ש": "ʃ", "ת": "t",
    "ʾ": "ʔ", "ʿ": "ʕ", "ḥ": "ħ", "ṭ": "tˤ", "ṣ": "sˤ", "š": "ʃ", "ś": "ʃ",
    "a": "a", "e": "e", "i": "i", "o": "o", "u": "u",
}


def _hebrew_ipa(speakable: str) -> str:
    out: list[str] = []
    for ch in speakable:
        if ch.isspace() or ch in "/·":
            out.append(" ")
            continue
        if ch in _HEBREW_IPA:
            out.append(_HEBREW_IPA[ch])
            continue
        folded = ch.lower()
        out.append(_HEBREW_IPA.get(folded, folded if folded.isalpha() else ""))
    return " ".join("".join(out).split())


def to_ipa(script: str, speakable: str) -> str:
    plain = _strip_marks(speakable)
    if script == "greek":
        # Accept either Greek letters or the Romanization produced by the reader.
        roman = {
            "th": "tʰ", "ph": "pʰ", "kh": "kʰ", "ps": "ps",
            "ē": "ɛː", "ō": "ɔː", "y": "y",
        }
        out: list[str] = []
        i = 0
        greek = any("\u0370" <= ch <= "\u03ff" or "\u1f00" <= ch <= "\u1fff" for ch in speakable)
        source = _strip_marks(speakable) if greek else plain
        table_keys = sorted(roman, key=len, reverse=True)
        while i < len(source):
            ch = source[i]
            if ch.isspace() or ch in "/-":
                out.append(" ")
                i += 1
                continue
            if greek and ch in _GREEK_IPA:
                out.append(_GREEK_IPA[ch])
                i += 1
                continue
            matched = False
            for key in table_keys:
                if source.startswith(key, i):
                    out.append(roman[key])
                    i += len(key)
                    matched = True
                    break
            if matched:
                continue
            out.append(_LATIN_IPA.get(ch, ch if ch.isalpha() else ""))
            i += 1
        return " ".join("".join(out).split())

    if script in {"qumran-hebrew", "paleo-hebrew"}:
        return _hebrew_ipa(speakable)

    # Default: classical-style letter values, keeping word spaces.
    out = []
    i = 0
    digraphs = {"kh": "x", "sh": "ʃ", "th": "t", "ph": "p", "ch": "k", "dj": "dʒ", "qu": "kw"}
    keys = sorted(digraphs, key=len, reverse=True)
    while i < len(plain):
        ch = plain[i]
        if ch.isspace():
            out.append(" ")
            i += 1
            continue
        matched = False
        for key in keys:
            if plain.startswith(key, i):
                out.append(digraphs[key])
                i += len(key)
                matched = True
                break
        if matched:
            continue
        if script == "latin":
            out.append(_LATIN_IPA.get(ch, ch if ch.isalpha() else ""))
        else:
            out.append(ch if ch.isalpha() else "")
        i += 1
    ipa = "".join(out)
    return " ".join(ipa.split())


def _phonemes(ipa: str) -> list[str]:
    phones: list[str] = []
    i = 0
    multi = ("tʰ", "pʰ", "kʰ", "tˤ", "sˤ", "dʒ", "ɛː", "ɔː", "ks", "ps")
    while i < len(ipa):
        if ipa[i].isspace():
            phones.append(" ")
            i += 1
            continue
        matched = False
        for token in multi:
            if ipa.startswith(token, i):
                phones.append(token)
                i += len(token)
                matched = True
                break
        if matched:
            continue
        phones.append(ipa[i])
        i += 1
    return phones


def _resonator(signal: np.ndarray, freq: float, bandwidth: float, sr: int) -> np.ndarray:
    radius = float(np.exp(-np.pi * bandwidth / sr))
    coeff = 2.0 * radius * float(np.cos(2.0 * np.pi * freq / sr))
    a = np.array([1.0, -coeff, radius * radius], dtype=np.float64)
    b = np.array([1.0 - radius], dtype=np.float64)
    return lfilter(b, a, signal)


def _glottal(n: int, f0: float, sr: int) -> np.ndarray:
    t = np.arange(n) / sr
    # Band-limited pulse train with a light jitter so the tone is not a pure buzz.
    phase = np.cumsum(np.full(n, f0 / sr))
    pulse = (phase % 1.0) < 0.08
    source = pulse.astype(np.float64)
    source += 0.02 * np.sin(2 * np.pi * f0 * t)
    return source


def _vowel(phone: str, duration: float, f0: float, sr: int) -> np.ndarray:
    key = phone.replace("ː", "")
    f1, f2, f3, scale = _VOWELS.get(key, _VOWELS["ə"])
    n = max(8, int(duration * scale * sr))
    source = _glottal(n, f0, sr)
    voiced = _resonator(source, f1, 80, sr)
    voiced = _resonator(voiced, f2, 100, sr)
    voiced = _resonator(voiced, f3, 140, sr)
    env = np.hanning(n)
    return voiced * env


def _consonant(phone: str, duration: float, f0: float, sr: int, rng: np.random.Generator) -> np.ndarray:
    kind, _dur, voiced = _CONSONANTS.get(phone, ("fric", 0.06, False))
    n = max(8, int(duration * sr))
    noise = rng.normal(0.0, 1.0, n)
    if kind == "burst":
        silence = int(0.45 * n)
        burst = np.zeros(n)
        burst[silence:] = noise[silence:] * np.linspace(1.0, 0.1, n - silence)
        if voiced:
            burst += 0.25 * _glottal(n, f0, sr)
        return burst * 0.4
    if kind == "fric":
        shaped = _resonator(noise, 3500 if phone in {"s", "z"} else 1800, 800, sr)
        if voiced:
            shaped = 0.65 * shaped + 0.35 * _glottal(n, f0, sr)
        return shaped * np.hanning(n) * 0.35
    if kind == "nasal":
        tone = _resonator(_glottal(n, f0, sr), 280, 80, sr)
        return tone * np.hanning(n)
    # liquids and glides
    tone = _vowel("ə" if phone in {"l", "r"} else ("u" if phone == "w" else "i"), duration, f0, sr)
    return tone


def synthesize_formant(ipa: str, rate: float = 1.0, seed: int = 7) -> np.ndarray:
    """Pure NumPy/SciPy formant speech. Always available offline."""
    rate = float(np.clip(rate, 0.6, 1.4))
    rng = np.random.default_rng(seed)
    chunks: list[np.ndarray] = []
    f0 = 118.0
    for phone in _phonemes(ipa):
        if phone == " ":
            chunks.append(np.zeros(int(0.09 * SAMPLE_RATE / rate)))
            continue
        base = phone.replace("ː", "").replace("ʰ", "")
        long = "ː" in phone
        if base in _VOWELS or phone.replace("ː", "") in _VOWELS:
            dur = (0.16 if long else 0.11) / rate
            chunks.append(_vowel(phone, dur, f0, SAMPLE_RATE))
        elif base in _CONSONANTS or phone in {"tʰ", "pʰ", "kʰ"}:
            key = {"tʰ": "t", "pʰ": "p", "kʰ": "k", "dʒ": "d"}.get(phone, base)
            dur = _CONSONANTS.get(key, ("fric", 0.07, False))[1] / rate
            chunks.append(_consonant(key, dur, f0, SAMPLE_RATE, rng))
        elif phone.isalpha():
            chunks.append(_vowel("ə", 0.08 / rate, f0, SAMPLE_RATE))
        f0 = max(96.0, f0 - 0.15)
    if not chunks:
        chunks.append(np.zeros(int(0.2 * SAMPLE_RATE)))
    audio = np.concatenate(chunks)
    peak = float(np.max(np.abs(audio))) or 1.0
    return (0.86 * audio / peak).astype(np.float32)


def _comb(signal: np.ndarray, delay: int, feedback: float) -> np.ndarray:
    a = np.zeros(delay + 1, dtype=np.float64)
    a[0] = 1.0
    a[delay] = -feedback
    return lfilter([1.0], a, signal)


def _allpass(signal: np.ndarray, delay: int, gain: float) -> np.ndarray:
    b = np.zeros(delay + 1, dtype=np.float64)
    a = np.zeros(delay + 1, dtype=np.float64)
    b[0] = -gain
    b[delay] = 1.0
    a[0] = 1.0
    a[delay] = -gain
    return lfilter(b, a, signal)


def apply_reverb(signal: np.ndarray, mode: str, sr: int = SAMPLE_RATE) -> np.ndarray:
    """Schroeder reverberator: parallel feedback combs, then series allpass diffusers."""
    if mode == "none":
        return np.asarray(signal, dtype=np.float32)
    if mode not in {"temple", "cave"}:
        raise ValueError("reverb must be none, temple, or cave")
    dry = np.asarray(signal, dtype=np.float64)
    if mode == "temple":
        delays = (1553, 1613, 1697, 1783)
        feedback = 0.78
        wet = 0.42
        allpass = ((225, 0.7), (341, 0.7), (441, 0.65))
    else:
        delays = (2203, 2333, 2477, 2659)
        feedback = 0.84
        wet = 0.55
        allpass = ((347, 0.72), (509, 0.7), (661, 0.68))
    acc = np.zeros_like(dry)
    for delay in delays:
        acc += _comb(dry, delay, feedback)
    acc /= len(delays)
    for delay, gain in allpass:
        acc = _allpass(acc, delay, gain)
    mixed = (1.0 - wet) * dry + wet * acc
    peak = float(np.max(np.abs(mixed))) or 1.0
    if peak > 0.98:
        mixed = mixed * (0.98 / peak)
    return mixed.astype(np.float32)


def write_wav(path: str | Path, signal: np.ndarray, sr: int = SAMPLE_RATE) -> None:
    pcm = np.clip(np.asarray(signal) * 32767.0, -32768, 32767).astype(np.int16)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(sr)
        handle.writeframes(pcm.tobytes())


def read_wav(path: str | Path) -> tuple[np.ndarray, int]:
    with wave.open(str(path), "rb") as handle:
        sr = handle.getframerate()
        frames = handle.readframes(handle.getnframes())
        width = handle.getsampwidth()
        channels = handle.getnchannels()
    if width != 2:
        raise RuntimeError("Only 16-bit PCM WAV is supported")
    data = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
    if channels > 1:
        data = data.reshape(-1, channels).mean(axis=1)
    return data, sr


def _espeak_wav(speakable: str, rate: float) -> np.ndarray | None:
    binary = shutil.which("espeak-ng") or shutil.which("espeak")
    if not binary:
        return None
    speed = int(np.clip(130 * rate, 80, 220))
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "speech.wav"
        subprocess.run(
            [binary, "-w", str(out), "-s", str(speed), speakable],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        audio, sr = read_wav(out)
    if sr != SAMPLE_RATE and audio.size:
        # Linear resample to the library rate.
        duration = audio.size / sr
        target = max(1, int(duration * SAMPLE_RATE))
        audio = np.interp(np.linspace(0, audio.size - 1, target), np.arange(audio.size), audio).astype(np.float32)
    return audio


def _tts_key() -> str:
    key = os.environ.get("LAPIDARY_TTS_API_KEY") or os.environ.get("OPENAI_API_KEY", "")
    if not key:
        raise RuntimeError("OpenAI-compatible TTS needs OPENAI_API_KEY or LAPIDARY_TTS_API_KEY")
    return key


def synthesize_openai(
    speakable: str,
    model: str | None = None,
    voice: str | None = None,
    base_url: str | None = None,
) -> np.ndarray:
    base = (base_url or "https://api.openai.com/v1").rstrip("/")
    if base.endswith("/audio/speech"):
        url = base
    elif base.endswith("/v1"):
        url = base + "/audio/speech"
    else:
        url = base + "/v1/audio/speech"
    payload = {
        "model": model or "tts-1",
        "voice": voice or "alloy",
        "input": speakable,
        "response_format": "wav",
    }
    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {_tts_key()}"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            body = response.read()
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"TTS API HTTP {exc.code}: {detail[:400]}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"TTS API request failed: {exc.reason}") from exc
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "tts.wav"
        path.write_bytes(body)
        audio, sr = read_wav(path)
    if sr != SAMPLE_RATE and audio.size:
        target = max(1, int(audio.size * SAMPLE_RATE / sr))
        audio = np.interp(np.linspace(0, audio.size - 1, target), np.arange(audio.size), audio).astype(np.float32)
    return audio


def speak(
    script: str,
    text: str | None = None,
    preset: str | None = None,
    do_transliterate: bool = False,
    out: str | Path | None = None,
    tts_provider: str = "offline",
    tts_voice: str | None = None,
    tts_model: str | None = None,
    tts_base_url: str | None = None,
    reverb: str = "none",
    rate: float = 1.0,
) -> SpeakResult:
    info = get_script(script)
    script = info.id
    status = pronunciation_status(script)
    if status == "undeciphered":
        source = text or (get_preset(preset).text if preset else "")
        return SpeakResult(
            script=script,
            pronunciation_status="undeciphered",
            system="none",
            text=source,
            transliteration="",
            ipa="",
            speakable="",
            wav="",
            reverb=reverb,
            tts_provider=tts_provider,
            notes=(
                f"{info.name} is undeciphered. No conventional pronunciation is known, "
                "so lapidary does not synthesize speech for this script."
            ),
        )

    source, translit, speakable = resolve_utterance(script, text, preset, do_transliterate)
    ipa = to_ipa(script, speakable)
    provider = tts_provider
    audio: np.ndarray | None = None
    used = provider
    if provider in {"openai", "openai-compatible"}:
        audio = synthesize_openai(speakable, model=tts_model, voice=tts_voice, base_url=tts_base_url)
    elif provider in {"offline", "espeak"}:
        if provider == "espeak" or provider == "offline":
            audio = _espeak_wav(speakable, rate)
            if audio is not None:
                used = "espeak"
        if audio is None:
            if provider == "espeak":
                raise RuntimeError("espeak/espeak-ng is not installed")
            audio = synthesize_formant(ipa, rate=rate)
            used = "formant"
    else:
        raise ValueError("tts provider must be offline, espeak, openai, or openai-compatible")

    audio = apply_reverb(audio, reverb)
    wav_path = ""
    if out:
        write_wav(out, audio)
        wav_path = str(out)
    system = DECIPHERED.get(script, f"{info.name}, conventional reading")
    return SpeakResult(
        script=script,
        pronunciation_status=status,
        system=system,
        text=source,
        transliteration=translit,
        ipa=ipa,
        speakable=speakable,
        wav=wav_path,
        reverb=reverb,
        tts_provider=used,
        notes=system,
    )


def wav_bytes(signal: np.ndarray, sr: int = SAMPLE_RATE) -> bytes:
    buffer = io.BytesIO()
    pcm = np.clip(np.asarray(signal) * 32767.0, -32768, 32767).astype(np.int16)
    with wave.open(buffer, "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(sr)
        handle.writeframes(pcm.tobytes())
    return buffer.getvalue()
