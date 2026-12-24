"""v5 offline reader, vision mocks, and reconstructed speech."""

from __future__ import annotations

import io
import json
import wave
from pathlib import Path

import numpy as np
import pytest

from lapidary.cli import main
from lapidary.perspective import save_rgb
from lapidary.pipeline import RenderRequest, render_still
from lapidary.reader import read_image
from lapidary.speak import apply_reverb, read_wav, speak, synthesize_formant, to_ipa
from lapidary.vision import transcribe_inscription


def _render(tmp_path: Path, script: str, preset: str, name: str, **kwargs) -> Path:
    result = render_still(
        RenderRequest(
            script=script,
            preset=preset,
            width=kwargs.get("width", 640),
            height=kwargs.get("height", 320),
            seed=3,
        )
    )
    path = tmp_path / name
    save_rgb(path, result.rgb)
    return path


def _wav_rms(path: Path) -> float:
    audio, sr = read_wav(path)
    assert sr == 22050
    return float(np.sqrt(np.mean(np.square(audio))))


class _FakeResponse:
    def __init__(self, payload: bytes):
        self._payload = payload

    def read(self) -> bytes:
        return self._payload

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


def test_read_roundtrip_latin_greek_runic_egyptian(tmp_path: Path):
    latin = read_image(_render(tmp_path, "latin", "spqr", "latin.png", height=360), script="latin")[0]
    assert latin.unicode.replace(" ", "") == "SENATVS\nPOPVLVSQVE\nROMANVS\nSPQR"
    assert "spqr" in latin.transliteration
    assert latin.confidence > 0.7
    assert all(hit.confidence > 0.4 for hit in latin.glyphs)

    greek_path = _render(tmp_path, "greek", "gnothi-seauton", "greek.png", width=720, height=280)
    greek = read_image(greek_path, script="greek")[0]
    assert "ΓΝΩΘΙ" in greek.unicode
    assert "ΣΕΑΥΤΟΝ" in greek.unicode
    assert "γνωθι" in greek.unicode
    assert greek.direction == "ltr"

    runic = read_image(_render(tmp_path, "runic", "ek-erilaz", "runic.png", height=280), script="runic")[0]
    assert runic.unicode.replace(" ", "") == "ᛖᚲᛖᚱᛁᛚᚨᛉ"
    assert runic.transliteration == "ek erilaz"

    egyptian = read_image(
        _render(tmp_path, "egyptian", "ankh-wedja-seneb", "egy.png", height=360),
        script="egyptian",
    )[0]
    assert egyptian.unicode.replace(" ", "") == "𓋹𓍑𓋴"
    assert "ꜥnḫ" in egyptian.transliteration
    assert "wḏꜣ" in egyptian.transliteration
    assert egyptian.direction in {"rtl", "ltr"}


def test_read_auto_script_and_overlay(tmp_path: Path):
    path = _render(tmp_path, "runic", "ek-erilaz", "auto.png", height=280)
    result, rgb, _enhanced = read_image(path, script="auto")
    assert result.script == "runic"
    assert result.script_confidence > 0.4
    overlay = tmp_path / "overlay.png"
    from lapidary.reader import write_read_outputs

    write_read_outputs(result, rgb, out_overlay=overlay)
    assert overlay.is_file() and overlay.stat().st_size > 1000


def test_read_directions_rtl_and_boustrophedon(tmp_path: Path):
    phoenician = render_still(
        RenderRequest(script="phoenician", text="𐤀𐤓𐤍", width=480, height=220, seed=3, direction="rtl")
    )
    path = tmp_path / "phoen.png"
    save_rgb(path, phoenician.rgb)
    reading = read_image(path, script="phoenician", direction="rtl")[0]
    assert reading.direction == "rtl"
    assert len(reading.glyphs) >= 2

    bous = render_still(
        RenderRequest(
            script="greek",
            preset="bous-greek",
            width=640,
            height=360,
            seed=3,
            direction="boustrophedon",
        )
    )
    bous_path = tmp_path / "bous.png"
    save_rgb(bous_path, bous.rgb)
    bous_read = read_image(bous_path, script="greek", direction="boustrophedon")[0]
    assert bous_read.direction == "boustrophedon"
    assert bous_read.unicode


def test_vision_openai_compatible_mocked(monkeypatch, tmp_path: Path):
    captured = {}

    def fake_urlopen(request, timeout=60):
        captured["url"] = request.full_url
        captured["body"] = json.loads(request.data.decode("utf-8"))
        payload = {
            "choices": [
                {
                    "message": {
                        "content": json.dumps(
                            {
                                "script": "latin",
                                "transcription": "SPQR",
                                "transliteration": "SPQR",
                                "translation": "元老院とローマ人民",
                                "notes": "Roman lapidary capitals.",
                            }
                        )
                    }
                }
            ]
        }
        return _FakeResponse(json.dumps(payload).encode("utf-8"))

    monkeypatch.setenv("LAPIDARY_VISION_API_KEY", "test-key")
    monkeypatch.setattr("lapidary.vision.urllib.request.urlopen", fake_urlopen)
    image = np.zeros((32, 48, 3), dtype=np.float32)
    result = transcribe_inscription(
        image,
        provider="openai-compatible",
        model="local-vision",
        base_url="http://127.0.0.1:9/v1",
        target_lang="ja",
    )
    assert captured["url"] == "http://127.0.0.1:9/v1/chat/completions"
    assert captured["body"]["model"] == "local-vision"
    assert result["transcription"] == "SPQR"
    assert result["translation"] == "元老院とローマ人民"
    assert result["target_lang"] == "ja"


def test_vision_anthropic_and_gemini_mocked(monkeypatch):
    def fake_anthropic(request, timeout=60):
        payload = {
            "content": [
                {
                    "type": "text",
                    "text": json.dumps(
                        {
                            "script": "greek",
                            "transcription": "ΓΝΩΘΙ",
                            "transliteration": "gnōthi",
                            "translation": "know",
                            "notes": "Delphic maxim.",
                        }
                    ),
                }
            ]
        }
        return _FakeResponse(json.dumps(payload).encode("utf-8"))

    monkeypatch.setenv("ANTHROPIC_API_KEY", "anth-key")
    monkeypatch.setattr("lapidary.vision.urllib.request.urlopen", fake_anthropic)
    greek = transcribe_inscription(np.zeros((16, 16), dtype=np.float32), provider="anthropic", target_lang="en")
    assert greek["transcription"] == "ΓΝΩΘΙ"

    def fake_gemini(request, timeout=60):
        payload = {
            "candidates": [
                {
                    "content": {
                        "parts": [
                            {
                                "text": json.dumps(
                                    {
                                        "script": "egyptian",
                                        "transcription": "𓋹𓍑𓋴",
                                        "transliteration": "ankh wedja seneb",
                                        "translation": "life, prosperity, health",
                                        "notes": "Conventional blessing.",
                                    }
                                )
                            }
                        ]
                    }
                }
            ]
        }
        return _FakeResponse(json.dumps(payload).encode("utf-8"))

    monkeypatch.setenv("GEMINI_API_KEY", "gem-key")
    monkeypatch.setattr("lapidary.vision.urllib.request.urlopen", fake_gemini)
    egyptian = transcribe_inscription(np.zeros((16, 16), dtype=np.float32), provider="gemini")
    assert "𓋹" in egyptian["transcription"]


def test_speak_ipa_and_wav(tmp_path: Path):
    ipa = to_ipa("egyptian", "ankh wedja seneb")
    assert "a" in ipa
    out = tmp_path / "ankh.wav"
    result = speak("egyptian", preset="ankh-wedja-seneb", out=out, tts_provider="offline", reverb="none")
    assert result.pronunciation_status == "conventional"
    assert "ankh" in result.speakable
    assert result.ipa
    assert out.is_file()
    with wave.open(str(out), "rb") as handle:
        assert handle.getnchannels() == 1
        assert handle.getsampwidth() == 2
        assert handle.getframerate() == 22050
        assert handle.getnframes() > 1000
    assert _wav_rms(out) > 0.01

    latin = speak("latin", text="SPQR", out=tmp_path / "spqr.wav", tts_provider="offline")
    assert latin.pronunciation_status == "conventional"
    assert "senatus" in latin.speakable
    assert _wav_rms(tmp_path / "spqr.wav") > 0.01


def test_speak_temple_reverb_changes_tail():
    dry = synthesize_formant(to_ipa("latin", "senatus"), rate=1.0)
    wet = apply_reverb(dry, "temple")
    cave = apply_reverb(dry, "cave")
    assert wet.shape[0] == dry.shape[0]
    assert float(np.mean(np.abs(wet - dry))) > 1e-4
    assert float(np.mean(np.abs(cave - wet))) > 1e-4
    # The reverberant tail after the dry utterance should stay above silence.
    tail = wet[int(0.85 * len(wet)) :]
    assert float(np.sqrt(np.mean(np.square(tail)))) > 1e-4


def test_speak_openai_compatible_mocked(monkeypatch, tmp_path: Path):
    tone = synthesize_formant("a e i o u", rate=1.0)
    pcm = np.clip(tone * 32767, -32768, 32767).astype(np.int16)
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(22050)
        handle.writeframes(pcm.tobytes())
    wav_payload = buffer.getvalue()

    def fake_urlopen(request, timeout=60):
        assert request.full_url.endswith("/v1/audio/speech")
        body = json.loads(request.data.decode("utf-8"))
        assert body["input"]
        assert body["response_format"] == "wav"
        return _FakeResponse(wav_payload)

    monkeypatch.setenv("LAPIDARY_TTS_API_KEY", "tts-key")
    monkeypatch.setattr("lapidary.speak.urllib.request.urlopen", fake_urlopen)
    out = tmp_path / "remote.wav"
    result = speak(
        "latin",
        text="SPQR",
        out=out,
        tts_provider="openai-compatible",
        tts_base_url="http://127.0.0.1:8880/v1",
        tts_model="kokoro",
        tts_voice="af_heart",
    )
    assert result.tts_provider == "openai-compatible"
    assert _wav_rms(out) > 0.01


def test_undeciphered_scripts_refuse_speech(tmp_path: Path):
    linear = speak("linear_a", text="𐘀𐘁", out=tmp_path / "linear.wav")
    assert linear.pronunciation_status == "undeciphered"
    assert linear.wav == ""
    assert not (tmp_path / "linear.wav").exists()
    assert "undeciphered" in linear.notes.lower()

    phaistos = speak("phaistos", preset="phaistos-side-a", out=tmp_path / "disc.wav")
    assert phaistos.pronunciation_status == "undeciphered"
    assert phaistos.ipa == ""
    assert not (tmp_path / "disc.wav").exists()


def test_cli_read_and_speak(tmp_path: Path):
    image = _render(tmp_path, "latin", "spqr", "cli-latin.png", height=360)
    overlay = tmp_path / "cli-overlay.png"
    report = tmp_path / "cli-read.json"
    assert (
        main(
            [
                "read",
                "--in",
                str(image),
                "--script",
                "latin",
                "--out-json",
                str(report),
                "--out-overlay",
                str(overlay),
            ]
        )
        == 0
    )
    payload = json.loads(report.read_text(encoding="utf-8"))
    assert payload["script"] == "latin"
    assert "SPQR" in payload["unicode"]
    assert overlay.is_file()

    wav = tmp_path / "cli-speak.wav"
    assert (
        main(
            [
                "speak",
                "--script",
                "egyptian",
                "--preset",
                "ankh-wedja-seneb",
                "--out",
                str(wav),
                "--reverb",
                "temple",
            ]
        )
        == 0
    )
    assert wav.is_file()
    assert main(["speak", "--script", "linear_a", "--text", "𐘁", "--json"]) == 2


@pytest.mark.parametrize("script", ["rongorongo", "indus"])
def test_other_undeciphered_scripts(script: str):
    result = speak(script, text="sign")
    assert result.pronunciation_status == "undeciphered"
