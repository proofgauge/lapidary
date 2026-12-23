from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np
from PIL import Image

from lapidary.catalog import get_preset, get_script
from lapidary.cli import main
from lapidary.epidoc import write_epidoc
from lapidary.fonts import looks_like_tofu, missing_glyphs
from lapidary.glyphs import raster_boustrophedon, raster_lines, raster_vertical
from lapidary.mesh import is_watertight
from lapidary.pipeline import RenderRequest, render_still
from lapidary.rti import RTI_AZIMUTHS, depth_u16, write_rti
from lapidary.shapes import plaque_mesh
from lapidary.transliterate import reverse_phonetic, transliterate

NEW_PRESETS = (
    "baal-ugart",
    "maqqi-mucoi",
    "mi-larthias",
    "atta-unsar",
    "penjoeis",
    "turk-budun",
    "ego-mi",
    "bous-greek",
)


def test_new_scripts_have_iso_and_no_tofu():
    for preset_id in NEW_PRESETS:
        preset = get_preset(preset_id)
        info = get_script(preset.script)
        assert info.iso15924
        assert missing_glyphs(preset.text) == []
        assert [ch for ch in preset.text if looks_like_tofu(ch)] == []


def test_transliteration_round_trip_and_undeciphered_guard():
    runes = transliterate("runic", "FUTHARK")
    assert runes.glyphs == "ᚠᚢᚦᚨᚱᚲ"
    assert reverse_phonetic("runic", runes.glyphs) == "futhark"
    kana = transliterate("runic", "らぴだり")
    assert kana.glyphs
    egyptian = transliterate("egyptian", "CLEOPATRA")
    assert missing_glyphs(egyptian.glyphs) == []
    try:
        transliterate("linear_a", "account")
        raise AssertionError("undeciphered script should refuse phonetic transliteration")
    except ValueError as exc:
        assert "undeciphered" in str(exc)
    cipher = transliterate("phaistos", "ABC", decorative_cipher=True)
    assert cipher.historical is False
    assert "NON-HISTORICAL" in cipher.label


def test_leiden_lacuna_changes_the_stone():
    intact = render_still(RenderRequest(script="latin", text="SENATVS POPVLVS", width=280, height=180, seed=2))
    broken = render_still(
        RenderRequest(script="latin", text="SENATVS [...]", leiden=True, width=280, height=180, seed=2)
    )
    assert broken.leiden.startswith("SENATVS")
    assert float(np.abs(intact.rgb - broken.rgb).mean()) > 0.01
    assert float(broken.height.min()) < float(intact.height.min()) + 0.02


def test_rubbing_and_squeeze_from_heightfield():
    stone = render_still(RenderRequest(script="latin", preset="spqr", width=240, height=160, seed=3))
    rubbing = render_still(
        RenderRequest(script="latin", preset="spqr", surface="rubbing", width=240, height=160, seed=3)
    )
    squeeze = render_still(
        RenderRequest(script="latin", preset="spqr", surface="squeeze", width=240, height=160, seed=3)
    )
    groove = stone.mask > 0.35
    paper = stone.mask < 0.05
    assert groove.any() and paper.any()
    rub_lum = rubbing.rgb.mean(axis=2)
    # Raised stone takes black ink; carved recesses stay lighter paper.
    assert float(rub_lum[paper].mean()) < float(rub_lum[groove].mean())
    assert float(squeeze.rgb.mean()) > 0.55
    assert squeeze.display == "squeeze"
    assert rubbing.display == "rubbing"


def test_reading_directions_change_layout():
    text = "ΑΒΓΔΕΖΗΘ"
    ltr = raster_lines(text, 320, 160, "serif", direction="ltr")
    rtl = raster_lines(text, 320, 160, "serif", direction="rtl")
    assert not np.allclose(ltr.mask, rtl.mask)
    bous = raster_boustrophedon("ΑΒΓΔ\nΕΖΗΘ", 320, 200, "serif", script="greek")
    vertical = raster_vertical(text, 200, 320, "serif", columns_rtl=True)
    assert float(bous.mask.max()) > 0.4
    assert float(vertical.mask.max()) > 0.4
    rendered = render_still(
        RenderRequest(script="greek", preset="bous-greek", direction="boustrophedon", width=280, height=200)
    )
    assert rendered.direction == "boustrophedon"
    egyptian = render_still(
        RenderRequest(script="egyptian", text="𓋹𓍑𓋴", direction="vertical", width=200, height=280)
    )
    assert egyptian.direction == "vertical"
    assert float(egyptian.mask.max()) > 0.3


def test_rti_normal_depth_and_epidoc(tmp_path: Path):
    req = RenderRequest(script="latin", preset="spqr", width=160, height=120, seed=1)
    paths = write_rti(req, tmp_path / "rti")
    names = {path.name for path in paths}
    for azimuth in RTI_AZIMUTHS:
        assert f"rti-{azimuth}.png" in names
    assert "normal.png" in names
    assert "depth16.png" in names
    depth = Image.open(tmp_path / "rti" / "depth16.png")
    assert depth.mode in {"I;16", "I"}
    result = render_still(req)
    assert depth_u16(result.height).dtype == np.uint16
    xml_path = write_epidoc(tmp_path / "edition.xml", result, req, width_mm=120, height_mm=90)
    root = ET.parse(xml_path).getroot()
    assert root.tag.endswith("TEI")
    blob = xml_path.read_text(encoding="utf-8")
    assert "Latn" in blob
    assert "120.0" in blob
    assert "SENATVS" in blob or result.text[:4] in blob


def test_scale_bar_and_watertight_stl():
    plain = render_still(RenderRequest(script="latin", preset="spqr", width=240, height=160, seed=4))
    barred = render_still(
        RenderRequest(script="latin", preset="spqr", width=240, height=160, seed=4, scale_bar=True, width_mm=120)
    )
    assert float(np.abs(plain.rgb - barred.rgb).mean()) > 0.002
    mesh = plaque_mesh(plain.height, mesh_cols=40, mesh_rows=30)
    assert is_watertight(mesh)


def test_cli_transliterate_and_render(tmp_path: Path):
    assert main(["transliterate", "--script", "runic", "--text", "LAPIDARY"]) == 0
    out = tmp_path / "rubbing.png"
    xml = tmp_path / "spqr.xml"
    code = main(
        [
            "render",
            "--script",
            "latin",
            "--preset",
            "spqr",
            "--surface",
            "rubbing",
            "--width",
            "200",
            "--height",
            "140",
            "--scale-bar",
            "--epidoc",
            str(xml),
            "--out",
            str(out),
        ]
    )
    assert code == 0
    assert out.is_file() and xml.is_file()
    ET.parse(xml)
