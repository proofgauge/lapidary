"""Source consistency at the read CLI boundary; no provider calls or speech synthesis."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

from lapidary import cli, reader, vision
from lapidary.reader import GlyphHit, ReadResult


@pytest.fixture
def offline(monkeypatch):
    result = ReadResult(
        script="latin",
        script_confidence=0.81,
        direction="ltr",
        unicode="A",
        transliteration="a",
        confidence=0.74,
        glyphs=[GlyphHit("A", 0.74, [1, 1, 3, 5], "latin")],
        pronunciation_status="conventional",
        notes="Offline template notes",
    )
    rgb = np.zeros((8, 8, 3), dtype=np.float32)
    monkeypatch.setattr(cli, "read_image", lambda *_a, **_kw: (result, rgb, rgb[:, :, 0]))
    return result.to_dict()


def mock_provider(monkeypatch, fields):
    monkeypatch.setenv("LAPIDARY_VISION_API_KEY", "mock")
    answer = {"choices": [{"message": {"content": json.dumps(fields)}}]}
    monkeypatch.setattr(vision, "_post_json", lambda *_a, **_kw: answer)


@pytest.mark.parametrize(
    "fields",
    [
        {"script": "greek", "transcription": "Β", "transliteration": "b", "notes": "Vision notes"},
        {"notes": "No confident reading"},
        {"transcription": None, "translation": None},
        {},
    ],
)
def test_report_keeps_the_evidence_with_its_source(offline, monkeypatch, tmp_path, capsys, fields):
    mock_provider(monkeypatch, fields)
    seen = {}

    def overlay(rgb, result):
        seen["overlay"] = (result.script, result.unicode, [hit.char for hit in result.glyphs])
        return rgb

    def fake_speak(script, *, text, out, **_kw):
        seen["speak"] = (script, text)
        return SimpleNamespace(pronunciation_status="conventional", wav=out)

    monkeypatch.setattr(reader, "render_overlay", overlay)
    monkeypatch.setattr(cli, "speak", fake_speak)
    report = tmp_path / "result.json"
    image = tmp_path / "overlay.png"
    assert cli.main([
        "read", "--in", "fixture.png", "--vision-provider", "openai",
        "--out-json", str(report), "--out-overlay", str(image), "--speak", "mock.wav", "--json",
    ]) == 0
    captured = capsys.readouterr()
    actual = json.loads(captured.out)
    assert json.loads(report.read_text(encoding="utf-8")) == actual
    assert "mock.wav" in captured.err
    assert image.is_file()
    assert seen == {"overlay": ("latin", "A", ["A"]), "speak": ("latin", "A")}
    extra = actual.pop("vision")
    assert extra["provider"] == "openai"
    for field in ("script", "transcription", "transliteration", "translation", "notes"):
        assert extra[field] == (fields.get(field) or "")
    assert actual == {k: v for k, v in offline.items() if k != "vision"}


def test_human_display_separates_the_readings(offline, monkeypatch, capsys):
    mock_provider(monkeypatch, {"transcription": "Β", "translation": "sample"})
    assert cli.main(["read", "--in", "fixture.png", "--vision-provider", "openai"]) == 0
    offline_text, vision_text = capsys.readouterr().out.split("Vision interpretation (")
    assert "Offline template reading:\nA\na\n" in offline_text
    assert "confidence=0.740" in offline_text
    assert "\nΒ\n" in vision_text and "translation: sample" in vision_text
    assert "confidence=" not in vision_text


def test_offline_only_output_remains_unchanged(offline, monkeypatch, capsys):
    def unexpected_provider(*_a, **_kw):
        pytest.fail("offline reading must not request a provider")

    monkeypatch.setattr(cli, "transcribe_inscription", unexpected_provider)
    assert cli.main(["read", "--in", "fixture.png", "--json"]) == 0
    assert json.loads(capsys.readouterr().out) == offline
    assert cli.main(["read", "--in", "fixture.png"]) == 0
    assert capsys.readouterr().out == "A\na\nlatin  confidence=0.740  direction=ltr\n"


@pytest.mark.parametrize("value", [False, 12, ["A"], {"text": "A"}])
def test_nontext_model_values_are_not_fabricated_as_transcriptions(offline, monkeypatch, capsys, value):
    mock_provider(monkeypatch, {"transcription": value})
    assert cli.main(["read", "--in", "fixture.png", "--vision-provider", "openai", "--json"]) == 1
    captured = capsys.readouterr()
    assert not captured.out
    assert "transcription" in captured.err and "string or null" in captured.err
