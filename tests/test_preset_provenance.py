"""Catalog attribution describes the text actually used, not rendering defaults."""

from dataclasses import replace
from types import SimpleNamespace
from xml.etree import ElementTree as ET

import numpy as np
import pytest

from lapidary import cli, pipeline, stele
from lapidary.catalog import DEFAULT_PRESET, get_preset
from lapidary.epidoc import epidoc_xml
from lapidary.pipeline import RenderRequest, render_still

TEI = {"t": "http://www.tei-c.org/ns/1.0"}
SVG = {"s": "http://www.w3.org/2000/svg"}


def _latin(**kwargs):
    return render_still(RenderRequest(script="latin", width=260, height=180, seed=4, **kwargs))


def _no_catalog_claim(result):
    assert result.text_origin == "user-supplied"
    assert not result.content_preset_id
    assert not result.source and not result.source_notes
    assert not result.gloss_en and not result.gloss_ja
    assert "Historical source unverified" in result.source_description


@pytest.fixture(scope="module")
def catalog_latin():
    return _latin(preset="spqr")


@pytest.fixture(scope="module")
def custom_latin():
    return _latin(preset="spqr", text="SALVE")


def test_explicit_and_default_catalog_attribution(catalog_latin):
    default = _latin()
    for result, preset_id in ((catalog_latin, "spqr"), (default, DEFAULT_PRESET["latin"])):
        p = get_preset(preset_id)
        assert result.text_origin == "catalog"
        assert result.content_preset_id == result.style_preset_id == p.id
        assert (result.title, result.source, result.source_notes) == (p.title, p.source, p.notes)
        assert (result.transliteration, result.gloss_en, result.gloss_ja) == (
            p.transliteration, p.gloss_en, p.gloss_ja,
        )
        assert p.source in result.source_description
        assert "not a verified facsimile" in result.source_description
        assert "not independently verified" in result.source_description
    xml = ET.fromstring(epidoc_xml(default, RenderRequest(script="latin")))
    assert xml.findtext(".//t:title", namespaces=TEI) == default.title
    assert xml.findtext(".//t:sourceDesc/t:p", namespaces=TEI) == default.source_description


def test_same_manual_text_keeps_style_and_pixels_not_historical_claim(catalog_latin):
    preset = get_preset("spqr")
    manual = _latin(preset="spqr", text=preset.text)
    _no_catalog_claim(manual)
    assert manual.style_preset_id == preset.id
    assert manual.title != preset.title and not manual.transliteration
    for name in ("text", "script", "surface", "technique", "period", "direction", "align", "glyph_boxes"):
        assert getattr(manual, name) == getattr(catalog_latin, name)
    for name in ("rgb", "height", "mask"):
        np.testing.assert_array_equal(getattr(manual, name), getattr(catalog_latin, name))


def test_different_manual_text_keeps_period_direction_and_technique(custom_latin):
    _no_catalog_claim(custom_latin)
    assert custom_latin.style_preset_id == "spqr"
    assert custom_latin.text == "SALVE" and not custom_latin.transliteration
    preset = get_preset("war-scroll")
    rtl = render_still(RenderRequest(
        script="qumran-hebrew", preset=preset.id, text="שלום", width=320, height=180,
    ))
    _no_catalog_claim(rtl)
    assert rtl.style_preset_id == preset.id and rtl.title != preset.title
    assert (rtl.period, rtl.direction, rtl.technique, rtl.surface) == (
        preset.period, preset.direction, preset.technique, preset.surface,
    )
    plain = _latin(text="SALVE")
    _no_catalog_claim(plain)
    assert not plain.style_preset_id


def test_epidoc_ignores_later_request_preset(custom_latin):
    # The exporter may receive a request different from the one used to render.
    request = RenderRequest(script="latin", preset="spqr")
    p = get_preset("spqr")
    document = ET.fromstring(epidoc_xml(custom_latin, request))
    assert document.findtext(".//t:title", namespaces=TEI) == custom_latin.title != p.title
    assert document.findtext(".//t:sourceDesc/t:p", namespaces=TEI) == custom_latin.source_description
    assert document.findtext(".//t:div[@type='edition']/t:ab", namespaces=TEI) == "SALVE"
    assert p.source not in ET.tostring(document, encoding="unicode")
    assert p.gloss_en not in ET.tostring(document, encoding="unicode")


def test_cli_svg_and_tei_use_same_escaped_result_metadata(monkeypatch, tmp_path, catalog_latin):
    result = replace(catalog_latin, title="Catalog <A> & B", source="Record <1> & 2",
                     source_notes="Note & <uncertain>")
    monkeypatch.setattr(cli, "render_still", lambda _request: result)
    target = tmp_path / "plate.svg"
    assert cli.main(["export-print", "--script", "latin", "--text", "INPUT", "--svg", str(target)]) == 0
    root = ET.parse(target).getroot()
    assert root.findtext("s:title", namespaces=SVG) == result.title
    assert root.findtext("s:desc", namespaces=SVG) == result.source_description

    target = tmp_path / "drawing.svg"
    tei = tmp_path / "drawing.xml"
    assert cli.main([
        "drawing", "--script", "latin", "--text", "INPUT", "--svg", str(target), "--epidoc", str(tei),
    ]) == 0
    drawing = ET.parse(target).getroot()
    document = ET.parse(tei).getroot()
    assert drawing.findtext("s:title", namespaces=SVG) == document.findtext(".//t:title", namespaces=TEI)
    assert drawing.findtext("s:desc", namespaces=SVG) == document.findtext(".//t:sourceDesc/t:p", namespaces=TEI)
    assert drawing.findtext("s:desc", namespaces=SVG) == result.source_description


def test_custom_svg_does_not_restore_style_preset_title(monkeypatch, tmp_path, custom_latin):
    monkeypatch.setattr(cli, "render_still", lambda _request: custom_latin)
    target = tmp_path / "custom.svg"
    assert cli.main([
        "export-print", "--script", "latin", "--preset", "spqr", "--text", "SALVE", "--svg", str(target),
    ]) == 0
    root = ET.parse(target).getroot()
    assert root.findtext("s:title", namespaces=SVG) == custom_latin.title
    assert root.findtext("s:desc", namespaces=SVG) == custom_latin.source_description
    assert get_preset("spqr").gloss_en not in ET.tostring(root, encoding="unicode")


def test_converted_catalog_input_is_not_an_attributed_catalog_reading(monkeypatch):
    p = get_preset(DEFAULT_PRESET["linear_a"])
    conversion = SimpleNamespace(
        glyphs="𐘀𐘁", normalized="example", mappings=[], historical=False,
        label="NON-HISTORICAL decorative cipher",
    )
    monkeypatch.setattr(pipeline, "transliterate", lambda *_args, **_kwargs: conversion)
    result = render_still(RenderRequest(
        script="linear_a", preset=p.id, decorative_cipher=True, width=260, height=180,
    ))
    assert result.text_origin == "catalog-derived"
    assert result.text_conversion == "decorative-cipher"
    assert result.content_preset_id == p.id
    assert result.title != p.title
    assert not result.source and not result.source_notes
    assert not result.gloss_en and not result.gloss_ja
    assert "Non-historical decorative cipher" in result.source_description


def test_procedural_stele_does_not_claim_an_external_source(monkeypatch):
    rgb = np.zeros((20, 20, 3), dtype=np.float32)
    plane = np.zeros((20, 20), dtype=np.float32)
    monkeypatch.setattr(stele, "render_stele", lambda **_kwargs: (rgb, plane, plane))
    request = RenderRequest(script="egyptian", layout="stele", width=20, height=20)
    result = render_still(request)
    assert result.text_origin == "procedural"
    assert not result.content_preset_id and not result.source
    document = ET.fromstring(epidoc_xml(result, request))
    assert "illustrative composite" in document.findtext(".//t:sourceDesc/t:p", namespaces=TEI)
