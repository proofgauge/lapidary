from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np
from PIL import Image

from lapidary.analyze import analyze_photo, clahe
from lapidary.catalog import get_preset, get_script
from lapidary.cli import main
from lapidary.drawing import drawing_svg, render_drawing
from lapidary.epidoc import leiden_to_epidoc, write_epidoc
from lapidary.fonts import looks_like_tofu, missing_glyphs
from lapidary.glb import read_glb_header, write_glb
from lapidary.leiden import parse_leiden
from lapidary.mesh import is_watertight
from lapidary.pipeline import RenderRequest, render_still
from lapidary.rti_html import write_rti_html
from lapidary.shapes import cushion_tablet_mesh, obelisk_mesh
from lapidary.transliterate import transliterate
from lapidary.weathering import apply_pigment, apply_weathering

V4_PRESETS = (
    "kharoshthi-ashoka",
    "lycian-ebe",
    "lydian-artimus",
    "carian-name",
    "sabaean-mlk",
    "north-arabian-mlk",
    "nabataean-mlk",
    "palmyrene-mlk",
    "hatran-mlk",
    "meroitic-qore",
    "glagolitic-gospodi",
    "old-hungarian-egy",
    "avestan-ashem",
    "pahlavi-shah",
    "parthian-shah",
    "samaritan-shema",
    "elymaic-mlk",
    "manichaean-father",
    "old-sogdian-bg",
    "sogdian-bg",
    "old-permic-an",
    "tifinagh-azul",
    "psalter-mlk",
)


def test_v4_scripts_have_iso_and_no_tofu():
    for preset_id in V4_PRESETS:
        preset = get_preset(preset_id)
        info = get_script(preset.script)
        assert info.iso15924
        assert missing_glyphs(preset.text) == []
        assert [ch for ch in preset.text if looks_like_tofu(ch)] == []


def test_v4_transliteration_covers_new_scripts():
    for script in (
        "kharoshthi",
        "lycian",
        "old_south_arabian",
        "nabataean",
        "avestan",
        "samaritan",
        "tifinagh",
        "linear_b",
        "old_persian",
        "brahmi",
        "aramaic",
        "cypriot",
    ):
        result = transliterate(script, "lapidary")
        assert result.glyphs.strip()
        assert missing_glyphs(result.glyphs) == []


def test_leiden_plus_and_epidoc_markup():
    edition = parse_leiden("AB[C][[D]]<E>{F}[---]")
    kinds = [seg.kind for seg in edition.segments]
    assert kinds == ["plain", "supplied", "erased", "corrected", "superfluous", "lost"]
    assert edition.plain == "ABCEF"
    xml = leiden_to_epidoc(edition.source)
    assert "<supplied>C</supplied>" in xml
    assert '<del rend="erasure">D</del>' in xml
    assert "<corr>E</corr>" in xml
    assert "<surplus>F</surplus>" in xml
    assert '<gap reason="lost"' in xml


def test_epidoc_file_is_well_formed(tmp_path: Path):
    req = RenderRequest(script="latin", text="SENATVS [POPVLVS] [---]", leiden=True, width=220, height=140)
    result = render_still(req)
    path = write_epidoc(tmp_path / "edition.xml", result, req)
    root = ET.parse(path).getroot()
    assert root.tag.endswith("TEI")
    blob = path.read_text(encoding="utf-8")
    assert "<supplied>POPVLVS</supplied>" in blob
    assert "gap reason=" in blob


def test_polychromy_and_weathering_change_the_surface():
    plain = render_still(RenderRequest(script="latin", preset="spqr", width=220, height=150, seed=3))
    painted = render_still(
        RenderRequest(
            script="latin",
            preset="spqr",
            width=220,
            height=150,
            seed=3,
            pigment="cinnabar",
            pigment_wear=0.2,
        )
    )
    weathered = render_still(
        RenderRequest(
            script="latin",
            preset="spqr",
            width=220,
            height=150,
            seed=3,
            cracks=0.6,
            chips=0.5,
            lichen=0.4,
            water_streaks=0.5,
        )
    )
    assert float(np.abs(plain.rgb - painted.rgb).mean()) > 0.01
    groove = plain.mask > 0.4
    raised = plain.mask < 0.05
    red = painted.rgb[..., 0] - painted.rgb[..., 2]
    assert float(red[groove].mean()) > float(red[raised].mean())
    assert float(np.abs(plain.rgb - weathered.rgb).mean()) > 0.01
    assert float(np.abs(weathered.height - plain.height).mean()) > 0.001
    pigmented = apply_pigment(plain.rgb, plain.height, plain.mask, "gold-leaf", wear=0.3)
    worn, height = apply_weathering(pigmented, plain.height, cracks_amt=0.4, chips_amt=0.3, seed=3)
    assert worn.shape == plain.rgb.shape
    assert height.shape == plain.height.shape


def test_academic_drawing_svg_has_hatching_and_scale():
    result = render_still(
        RenderRequest(
            script="latin",
            text="SPQR [---]",
            leiden=True,
            surface="drawing",
            width=240,
            height=160,
            width_mm=120,
        )
    )
    assert result.display == "drawing"
    assert result.gaps
    svg = drawing_svg(result.mask, gaps=result.gaps, width_mm=120)
    assert "<svg" in svg
    assert "5 cm" in svg
    assert "<line " in svg
    preview = render_drawing(result.mask, gaps=result.gaps, width_mm=120)
    assert preview.shape[2] == 3
    assert float(preview.mean()) > 0.5


def test_analyze_pipeline_exports(tmp_path: Path):
    rendered = render_still(RenderRequest(script="latin", preset="spqr", width=200, height=140, seed=2))
    source = tmp_path / "photo.png"
    Image.fromarray(np.clip(rendered.rgb * 255, 0, 255).astype(np.uint8)).save(source)
    enhanced = tmp_path / "enhanced.png"
    svg = tmp_path / "trace.svg"
    meta_path = tmp_path / "meta.json"
    meta = analyze_photo(source, out_enhanced=enhanced, out_svg=svg, out_json=meta_path, width_mm=120)
    assert enhanced.is_file() and svg.is_file() and meta_path.is_file()
    assert meta["line_count"] >= 1
    assert meta["contrast_score"] > 0
    assert meta["lines"]
    assert "<svg" in svg.read_text(encoding="utf-8")
    gray = rendered.rgb.mean(axis=2)
    assert clahe(gray).shape == gray.shape


def test_rti_html_is_self_contained(tmp_path: Path):
    path = write_rti_html(
        RenderRequest(script="latin", preset="spqr", width=120, height=90, seed=1),
        tmp_path / "rti.html",
    )
    html = path.read_text(encoding="utf-8")
    assert "data:image/png;base64," in html
    assert html.count("data:image/png;base64,") == 2
    assert "Specular Enhancement" in html
    assert "Download PNG" in html
    assert "webgl" in html
    assert "touchstart" in html


def test_cushion_obelisk_and_glb(tmp_path: Path):
    result = render_still(RenderRequest(script="cuneiform", preset="lugal-dingir", width=180, height=120, seed=2))
    cushion = cushion_tablet_mesh(result.height, mesh_cols=28, mesh_rows=20)
    obelisk = obelisk_mesh(result.height, mesh_cols=10, mesh_rows=24)
    assert is_watertight(cushion)
    assert is_watertight(obelisk)
    glb = write_glb(tmp_path / "tablet.glb", cushion, result.rgb, result.height)
    header = read_glb_header(glb)
    assert header["length"] == glb.stat().st_size
    payload = header["json"]
    assert payload["asset"]["version"] == "2.0"
    assert payload["materials"][0]["pbrMetallicRoughness"]["baseColorTexture"]["index"] == 0
    assert payload["materials"][0]["normalTexture"]["index"] == 1
    assert payload["meshes"][0]["primitives"][0]["attributes"]["POSITION"] == 0
    assert header["bin_length"] > 0
    data = glb.read_bytes()
    assert data[:4] == b"glTF"
    assert data[16:20] == b"JSON"


def test_cli_v4_commands(tmp_path: Path):
    photo = tmp_path / "in.png"
    rendered = render_still(RenderRequest(script="latin", preset="spqr", width=160, height=110, seed=1))
    Image.fromarray(np.clip(rendered.rgb * 255, 0, 255).astype(np.uint8)).save(photo)
    assert (
        main(
            [
                "analyze",
                "--in",
                str(photo),
                "--out-enhanced",
                str(tmp_path / "enh.png"),
                "--out-svg",
                str(tmp_path / "trace.svg"),
                "--out-json",
                str(tmp_path / "meta.json"),
            ]
        )
        == 0
    )
    html = tmp_path / "viewer.html"
    assert (
        main(
            [
                "rti",
                "--script",
                "latin",
                "--preset",
                "spqr",
                "--width",
                "120",
                "--height",
                "90",
                "--html",
                str(html),
            ]
        )
        == 0
    )
    assert html.is_file()
    svg = tmp_path / "draw.svg"
    png = tmp_path / "draw.png"
    assert (
        main(
            [
                "drawing",
                "--script",
                "latin",
                "--text",
                "SPQR [---]",
                "--leiden",
                "--width",
                "180",
                "--height",
                "120",
                "--svg",
                str(svg),
                "--out",
                str(png),
            ]
        )
        == 0
    )
    assert "5 cm" in svg.read_text(encoding="utf-8")
    glb = tmp_path / "obelisk.glb"
    assert (
        main(
            [
                "export-3d",
                "--script",
                "egyptian",
                "--preset",
                "ankh-wedja-seneb",
                "--shape",
                "obelisk",
                "--width",
                "140",
                "--height",
                "220",
                "--mesh-cols",
                "12",
                "--mesh-rows",
                "28",
                "--glb",
                str(glb),
            ]
        )
        == 0
    )
    assert read_glb_header(glb)["json"]["asset"]["generator"] == "lapidary"
    painted = tmp_path / "painted.png"
    assert (
        main(
            [
                "render",
                "--script",
                "latin",
                "--preset",
                "spqr",
                "--pigment",
                "egyptian-blue",
                "--pigment-wear",
                "0.3",
                "--cracks",
                "0.2",
                "--width",
                "160",
                "--height",
                "110",
                "--out",
                str(painted),
            ]
        )
        == 0
    )
    assert painted.is_file()
