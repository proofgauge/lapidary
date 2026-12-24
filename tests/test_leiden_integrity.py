"""Leiden editorial nodes survive display normalization and conversion."""

from types import SimpleNamespace
from xml.etree import ElementTree as ET

import numpy as np
import pytest

from lapidary import cli, pipeline
from lapidary.epidoc import epidoc_xml
from lapidary.leiden import parse_leiden
from lapidary.orthography import apply_orthography
from lapidary.pipeline import RenderRequest, render_still

TEI = {"t": "http://www.tei-c.org/ns/1.0"}
SVG = {"s": "http://www.w3.org/2000/svg"}
GREEK = "Ἐν [ἀρχῇ] [[λόγος]] ⟨θεόν⟩ <ἐν> {α} (β) [---]\nϲ\u0323"


def test_uncial_keeps_leiden_nodes_and_raw_input():
    request = RenderRequest(
        script="greek", text=GREEK, period="uncial-4c", width=700, height=240, seed=3,
    )
    result = render_still(request)
    assert result.leiden == GREEK
    edition = result.leiden_edition
    assert edition is not None and edition.source == GREEK
    nodes = [(seg.kind, seg.text) for seg in edition.segments if seg.kind != "plain"]
    assert nodes == [
        ("supplied", "ΑΡΧΗ"),
        ("erased", "ΛΟΓΟϹ"),
        ("supplied", "ΘΕΟΝ"),
        ("corrected", "ΕΝ"),
        ("superfluous", "Α"),
        ("abbreviation", "Β"),
        ("lost", ""),
        ("unclear", "Ϲ"),
    ]
    assert result.text == edition.plain == "ΕΝΑΡΧΗΘΕΟΝΕΝΑΒ\nϹ"
    assert result.gaps
    assert "Ϲ\u0323" in edition.leiden
    root = ET.fromstring(epidoc_xml(result, request))
    ab = root.find(".//t:div[@type='edition']/t:ab", TEI)
    assert ab is not None
    assert [node.text for node in ab.findall("t:supplied", TEI)] == ["ΑΡΧΗ", "ΘΕΟΝ"]
    assert ab.findtext("t:del", namespaces=TEI) == "ΛΟΓΟϹ"
    assert ab.findtext("t:corr", namespaces=TEI) == "ΕΝ"
    assert ab.findtext("t:surplus", namespaces=TEI) == "Α"
    assert ab.findtext("t:expan/t:ex", namespaces=TEI) == "Β"
    assert ab.find("t:gap", TEI) is not None
    assert ab.findtext("t:unclear", namespaces=TEI) == "Ϲ"
    assert root.findtext(".//t:editorialDecl/t:p/t:seg", namespaces=TEI) == GREEK


def test_latin_continua_keeps_supplied_gap_and_unclear():
    raw = "SEN[A] [---] A\u0323"
    request = RenderRequest(
        script="latin", text=raw, scriptio_continua=True, width=360, height=180,
    )
    result = render_still(request)
    assert result.leiden == raw and result.leiden_edition is not None
    assert result.text == "SENAA"
    assert result.gaps
    document = ET.fromstring(epidoc_xml(result, request))
    assert document.findtext(".//t:supplied", namespaces=TEI) == "A"
    assert document.find(".//t:gap", TEI) is not None
    assert document.findtext(".//t:unclear", namespaces=TEI) == "A"


def test_unmarked_uncial_still_uses_the_existing_uncial_renderer(monkeypatch):
    calls = []
    real = pipeline.raster_greek_uncial

    def record(text, *args, **kwargs):
        calls.append(text)
        return real(text, *args, **kwargs)

    def unexpected(*_args, **_kwargs):
        raise AssertionError("unmarked text must not enter the Leiden renderer")

    monkeypatch.setattr(pipeline, "raster_greek_uncial", record)
    monkeypatch.setattr(pipeline, "raster_leiden", unexpected)
    raw = "Ἐν ἀρχῇ"
    expected = apply_orthography("greek", raw, period="uncial-4c")
    opts = dict(script="greek", period="uncial-4c", width=340, height=190, seed=7)
    result = render_still(RenderRequest(text=raw, **opts))
    normalized = render_still(RenderRequest(text=expected, **opts))
    assert calls == [expected, expected]
    assert result.text == expected and result.leiden_edition is None and result.leiden == ""
    np.testing.assert_array_equal(result.rgb, normalized.rgb)
    np.testing.assert_array_equal(result.mask, normalized.mask)


def test_transformed_segments_and_drawing_export_share_one_edition(monkeypatch, tmp_path):
    raw = "ab [cd] [[ef]] [---]\ngh\u0323"
    tokens = {"a": "ᚨ", "b": "ᛒ", "c": "ᚲ", "d": "ᛞ", "e": "ᛖ", "f": "ᚠ", "g": "ᚷ", "h": "ᚺ"}
    calls = []

    def convert(_script, text, **_kwargs):
        assert text and text == text.strip()
        calls.append(text)
        return SimpleNamespace(
            glyphs="".join(tokens[ch] for ch in text), normalized=text, mappings=[],
            historical=True, label="Generated phonetic transliteration",
        )

    monkeypatch.setattr(pipeline, "transliterate", convert)
    request = RenderRequest(
        script="runic", text=raw, transliterate=True, width=420, height=180,
    )
    result = render_still(request)
    edition = result.leiden_edition
    assert edition is not None and edition.source == result.leiden == raw
    assert calls == ["ab", "cd", "ef", "g", "h"]
    assert " ".join(result.transliteration.split()) == "ab cd gh"
    assert result.text == edition.plain and "ᛖᚠ" not in result.text
    assert "ᚨᛒ ᚲᛞ" in result.text and "\nᚷᚺ" in result.text
    assert result.gaps
    document = ET.fromstring(epidoc_xml(result, request))
    assert document.findtext(".//t:supplied", namespaces=TEI) == "ᚲᛞ"
    assert document.findtext(".//t:del", namespaces=TEI) == "ᛖᚠ"
    assert document.findtext(".//t:unclear", namespaces=TEI) == "ᚺ"
    assert document.findtext(".//t:editorialDecl/t:p/t:seg", namespaces=TEI) == raw

    monkeypatch.setattr(cli, "render_still", lambda _request: result)
    path = tmp_path / "drawing.svg"
    assert cli.main(["drawing", "--script", "runic", "--text", raw, "--svg", str(path)]) == 0
    svg = ET.parse(path).getroot()
    labels = [node.text for node in svg.findall(".//s:text", SVG)]
    assert edition.leiden in labels and raw not in labels


@pytest.mark.parametrize(
    ("script", "period", "continua", "raw", "display", "abbreviation"),
    [
        ("greek", "uncial-4c", False, "Α(Β)Γ", "ΑΒΓ", "Β"),
        ("latin", "classical", True, "A(B)C", "ABC", "B"),
    ],
)
def test_standalone_abbreviation_detected_in_protected_paths(
    script, period, continua, raw, display, abbreviation,
):
    opts = dict(
        script=script, period=period, scriptio_continua=continua,
        text=raw, width=320, height=160, seed=7,
    )
    automatic = render_still(RenderRequest(**opts))
    explicit = render_still(RenderRequest(leiden=True, **opts))
    assert automatic.leiden_edition is not None
    assert automatic.leiden_edition == explicit.leiden_edition
    assert automatic.leiden == raw and automatic.text == display
    assert [(seg.kind, seg.text) for seg in automatic.leiden_edition.segments if seg.kind != "plain"] == [
        ("abbreviation", abbreviation),
    ]
    assert ET.fromstring(epidoc_xml(automatic, RenderRequest(**opts))).findtext(
        ".//t:expan/t:ex", namespaces=TEI,
    ) == abbreviation
    np.testing.assert_array_equal(automatic.mask, explicit.mask)


@pytest.mark.parametrize("raw", ["α\u0301\u0323", "α\u0323\u0301", "ά\u0323"])
def test_unclear_letter_keeps_its_base_with_intervening_accents(raw):
    parsed = parse_leiden(raw)
    assert len(parsed.segments) == 1 and parsed.segments[0].kind == "unclear"
    assert parsed.segments[0].text.startswith(("α", "ά"))
    request = RenderRequest(script="greek", period="uncial-4c", text=raw, width=260, height=160)
    result = render_still(request)
    assert result.leiden == raw
    assert result.leiden_edition is not None
    assert [(seg.kind, seg.text) for seg in result.leiden_edition.segments] == [("unclear", "Α")]
    assert result.text == "Α" and result.mask.max() > 0
    xml = ET.fromstring(epidoc_xml(result, request))
    assert xml.findtext(".//t:unclear", namespaces=TEI) == "Α"
    assert xml.findtext(".//t:editorialDecl/t:p/t:seg", namespaces=TEI) == raw


@pytest.mark.parametrize("continua", [False, True])
def test_explicit_latin_leiden_recognizes_canonical_dot_below(continua):
    results = []
    for raw in ("Ạ", "A\u0323"):
        request = RenderRequest(
            script="latin", text=raw, leiden=True, scriptio_continua=continua,
            width=260, height=160, seed=5,
        )
        result = render_still(request)
        assert result.leiden == raw and result.leiden_edition is not None
        assert [(seg.kind, seg.text) for seg in result.leiden_edition.segments] == [("unclear", "A")]
        assert result.text == "A"
        document = ET.fromstring(epidoc_xml(result, request))
        assert document.findtext(".//t:unclear", namespaces=TEI) == "A"
        assert document.findtext(".//t:editorialDecl/t:p/t:seg", namespaces=TEI) == raw
        results.append(result)
    np.testing.assert_array_equal(results[0].mask, results[1].mask)


@pytest.mark.parametrize("continua", [False, True])
def test_precomposed_transcription_letter_stays_plain_without_explicit_leiden(continua):
    raw = "Ṣ"
    request = RenderRequest(script="latin", text=raw, scriptio_continua=continua, width=260, height=160)
    result = render_still(request)
    assert result.text == raw and result.leiden_edition is None and not result.leiden
    assert parse_leiden(raw).segments[0].kind == "plain"
