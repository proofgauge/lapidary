"""v0.6 Dead Sea Scrolls, orthography, direction, EpiDoc, sign tables, and studio."""

from __future__ import annotations

import json
import threading
import urllib.request
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np

from lapidary.catalog import get_script
from lapidary.cli import main
from lapidary.epidoc import leiden_to_epidoc
from lapidary.fonts import looks_like_tofu, missing_glyphs
from lapidary.glyphs import raster_lines, raster_ogham_stem, raster_vertical
from lapidary.hebrew_hand import raster_qumran_hebrew
from lapidary.leiden import parse_leiden
from lapidary.materials import make_surface
from lapidary.orthography import apply_orthography, strip_hebrew_points
from lapidary.pipeline import RenderRequest, build_layout, render_still
from lapidary.speak import speak, to_ipa
from lapidary.studio import serve_studio
from lapidary.vector_scripts import raster_oracle_bone, raster_paleo_hebrew

POINTED = "חֲזוֹן יְשַׁעְיָהוּ"


def test_qumran_strips_medieval_niqqud_by_default():
    stripped = apply_orthography("qumran-hebrew", POINTED)
    assert "\u05b0" not in stripped and "\u05b8" not in stripped
    assert "חזון" in stripped.replace(" ", "") or "חזון" in stripped
    kept = apply_orthography("qumran-hebrew", POINTED, period="masoretic")
    assert any("\u05b0" <= ch <= "\u05c7" for ch in kept)
    pointed = apply_orthography("qumran-hebrew", POINTED, vocalization="pointed")
    assert any("\u05b0" <= ch <= "\u05c7" for ch in pointed)
    rendered = render_still(
        RenderRequest(script="qumran-hebrew", text=POINTED, width=420, height=180, seed=2)
    )
    assert not any("\u0591" <= ch <= "\u05c7" for ch in rendered.text)
    masoretic = render_still(
        RenderRequest(
            script="hebrew",
            text=POINTED,
            width=420,
            height=180,
            seed=2,
            period="masoretic",
        )
    )
    assert any("\u05b0" <= ch <= "\u05c7" for ch in masoretic.text)


def test_paleo_period_drops_final_forms_and_can_mark_words():
    text = apply_orthography("paleo-hebrew", "שלום מלך")
    assert "ם" not in text and "ך" not in text
    assert "·" in text
    continua = apply_orthography("paleo-hebrew", "שלום מלך", scriptio_continua=True)
    assert " " not in continua and "·" not in continua


def test_scriptio_continua_for_archaic_greek_and_latin():
    greek = apply_orthography("greek", "ΓΝΩΘΙ ΣΕΑΥΤΟΝ", scriptio_continua=True)
    assert greek == "ΓΝΩΘΙΣΕΑΥΤΟΝ"
    latin = apply_orthography("latin", "SENATVS POPVLVSQVE", scriptio_continua=True)
    assert " " not in latin


def test_aliases_and_zero_tofu():
    assert get_script("dss").id == "qumran-hebrew"
    assert get_script("old-hebrew").id == "paleo-hebrew"
    assert get_script("etruscan").id == "old_italic"
    for _script, text in (
        ("qumran-hebrew", "חזון ישעיהו"),
        ("syriac", "ܐܒܘܢ ܕܒܫܡܝܐ"),
        ("geez", "በስመ አብ"),
    ):
        assert missing_glyphs(text) == []
        assert [ch for ch in text if looks_like_tofu(ch)] == []
    paleo = raster_paleo_hebrew("𐤉𐤄𐤅𐤄", 240, 120)
    oracle = raster_oracle_bone("OB-GUI OB-MAO OB-BU", 240, 240)
    assert paleo.mask.max() > 0.2
    assert oracle.mask.max() > 0.2


def test_writing_direction_metadata_and_layout():
    rtl_scripts = [
        "qumran-hebrew",
        "paleo-hebrew",
        "aramaic",
        "syriac",
        "phoenician",
        "samaritan",
        "kharoshthi",
        "old_turkic",
        "meroitic",
        "cypriot",
        "old_italic",
    ]
    for script in rtl_scripts:
        assert get_script(script).default_direction == "rtl", script
    for script in ("geez", "coptic", "gothic", "glagolitic", "old_persian", "ugaritic", "brahmi", "tifinagh"):
        assert get_script(script).default_direction == "ltr", script
    assert get_script("oracle-bone").default_direction == "vertical"
    assert get_script("ogham").default_direction == "vertical"

    hebrew = raster_qumran_hebrew("אבג", 360, 140, seed=1)
    assert hebrew.direction == "rtl" and hebrew.align == "right"
    assert hebrew.glyph_boxes[0][0] > hebrew.glyph_boxes[-1][0]
    assert hebrew.baseline_boxes[0][2] > 360 * 0.7

    latin = raster_lines("ABC", 360, 140, "serif", direction="ltr")
    assert latin.align == "left"
    assert latin.glyph_boxes[0][0] < latin.glyph_boxes[-1][0]
    assert latin.glyph_boxes[0][0] < latin.glyph_boxes[-1][2]

    phoen = raster_lines("𐤀𐤁𐤂", 360, 140, "phoenician", direction="rtl")
    assert phoen.glyph_boxes[0][0] > phoen.glyph_boxes[-1][0]

    oracle = raster_oracle_bone("OB-RI OB-YUE OB-WANG OB-REN OB-DA OB-TIAN OB-ZI OB-NV OB-BU", 280, 420)
    assert oracle.direction == "vertical"
    assert oracle.baseline_boxes[0][0] > oracle.baseline_boxes[-1][0]
    first_col = [box for box in oracle.glyph_boxes if box[0] == oracle.glyph_boxes[0][0]]
    assert first_col[0][1] < first_col[-1][1]

    ogham = raster_ogham_stem("᚛ᚋᚐᚊᚔᚋᚒᚉᚑᚔ᚜", 180, 420, "ogham")
    assert ogham.direction == "vertical"
    ink = ogham.mask > 0.2
    ys = np.where(ink)[0]
    assert ys.max() > ys.min()

    vertical = raster_vertical("ABCDEFGHIJ", 280, 360, "serif", columns_rtl=True, upward=False)
    assert len(vertical.baseline_boxes) >= 2
    assert vertical.baseline_boxes[0][0] > vertical.baseline_boxes[-1][0]


def test_upgraded_parchment_and_papyrus_have_structure():
    parchment = make_surface("parchment", 180, 140, seed=4)
    papyrus = make_surface("papyrus", 180, 140, seed=4)
    qumran = make_surface("qumran-scroll", 180, 140, seed=4)
    bronze = make_surface("bronze", 180, 140, seed=4)
    assert float(parchment.albedo.std()) > 0.02
    # Horizontal recto fibres dominate papyrus row-to-row change less than column change? 
    row_var = float(np.mean(np.abs(np.diff(papyrus.albedo.mean(axis=2), axis=0))))
    col_var = float(np.mean(np.abs(np.diff(papyrus.albedo.mean(axis=2), axis=1))))
    assert row_var > col_var * 0.8
    assert float(qumran.height.std()) > 0.004
    # No harsh centre seam: the middle column stays close to its neighbours.
    mid = float(qumran.albedo[:, qumran.albedo.shape[1] // 2].mean())
    near = float(qumran.albedo[:, qumran.albedo.shape[1] // 2 - 8].mean())
    assert abs(mid - near) < 0.04
    assert bronze.kind == "metal"


def test_leiden_abbreviation_underdot_and_epidoc_cli(tmp_path: Path):
    edition = parse_leiden("SENATVS (POPVLVS) A\u0323 [---]")
    kinds = [seg.kind for seg in edition.segments]
    assert "abbreviation" in kinds
    assert "unclear" in kinds
    xml = leiden_to_epidoc(edition.source)
    assert "<expan>" in xml and "<unclear>A</unclear>" in xml
    out = tmp_path / "edition.xml"
    code = main(
        [
            "epidoc",
            "--script",
            "latin",
            "--text",
            "SENATVS [POPVLVS] A\u0323 [---]",
            "--leiden",
            "--width",
            "240",
            "--height",
            "140",
            "--out",
            str(out),
        ]
    )
    assert code == 0
    root = ET.parse(out).getroot()
    assert root.tag.endswith("TEI")
    blob = out.read_text(encoding="utf-8")
    assert "<supplied>POPVLVS</supplied>" in blob
    assert "<unclear>A</unclear>" in blob


def test_publication_scale_and_sign_table(tmp_path: Path):
    plain = render_still(RenderRequest(script="latin", preset="spqr", width=240, height=160, seed=3))
    scaled = render_still(
        RenderRequest(script="latin", preset="spqr", width=240, height=160, seed=3, scale_bar_mm=120)
    )
    assert float(np.abs(plain.rgb - scaled.rgb).mean()) > 0.002
    png = tmp_path / "signs.png"
    svg = tmp_path / "signs.svg"
    js = tmp_path / "signs.json"
    assert main(["sign-table", "qumran-hebrew", "--png", str(png), "--svg", str(svg), "--json", str(js)]) == 0
    payload = json.loads(js.read_text(encoding="utf-8"))
    assert payload["direction"] == "rtl"
    assert any(row["id"] == "U+05D0" for row in payload["signs"])
    linear = tmp_path / "linear.json"
    assert main(["sign-table", "linear_a", "--json", str(linear)]) == 0
    undec = json.loads(linear.read_text(encoding="utf-8"))
    assert all(row["phonetic"] == "undeciphered" for row in undec["signs"])


def test_speak_qumran_ipa_and_read_roundtrip(tmp_path: Path):
    ipa = to_ipa("qumran-hebrew", "חזון")
    assert "ħ" in ipa or "h" in ipa
    wav = tmp_path / "isaiah.wav"
    spoken = speak("dss", preset="isaiah-scroll", out=wav, tts_provider="offline")
    assert spoken.pronunciation_status == "conventional"
    assert wav.is_file()
    plate = tmp_path / "hebrew.png"
    assert (
        main(
            [
                "render",
                "--script",
                "qumran-hebrew",
                "--preset",
                "isaiah-scroll",
                "--width",
                "480",
                "--height",
                "220",
                "--out",
                str(plate),
            ]
        )
        == 0
    )
    read_json = tmp_path / "read.json"
    assert main(["read", "--in", str(plate), "--script", "qumran-hebrew", "--out-json", str(read_json)]) == 0
    reading = json.loads(read_json.read_text(encoding="utf-8"))
    assert reading["direction"] == "rtl"
    assert reading["unicode"]


def test_studio_ephemeral_preview():
    server = serve_studio(host="127.0.0.1", port=0, open_browser=False)
    host, port = server.server_address
    try:
        with urllib.request.urlopen(f"http://{host}:{port}/api/scripts", timeout=5) as response:
            scripts = json.loads(response.read().decode("utf-8"))
        assert any(item["id"] == "qumran-hebrew" for item in scripts["scripts"])
        payload = json.dumps(
            {
                "script": "qumran-hebrew",
                "text": "שלום",
                "surface": "qumran-scroll",
                "period": "qumran",
                "width": 240,
                "height": 140,
                "scale_bar_mm": 120,
            }
        ).encode("utf-8")
        request = urllib.request.Request(
            f"http://{host}:{port}/api/preview",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=20) as response:
            body = response.read()
        assert body[:8] == b"\x89PNG\r\n\x1a\n"
        with urllib.request.urlopen(f"http://{host}:{port}/", timeout=5) as response:
            html = response.read().decode("utf-8")
        assert "Lapidary Studio" in html
    finally:
        server.shutdown()
        server.server_close()


def test_cli_period_flags(tmp_path: Path):
    out = tmp_path / "pointed.png"
    code = main(
        [
            "render",
            "--script",
            "qumran-hebrew",
            "--text",
            POINTED,
            "--period",
            "masoretic",
            "--vocalization",
            "pointed",
            "--width",
            "320",
            "--height",
            "140",
            "--out",
            str(out),
        ]
    )
    assert code == 0 and out.is_file()
    continua = tmp_path / "continua.png"
    assert (
        main(
            [
                "render",
                "--script",
                "latin",
                "--text",
                "SENATVS POPVLVS",
                "--scriptio-continua",
                "--width",
                "280",
                "--height",
                "120",
                "--out",
                str(continua),
            ]
        )
        == 0
    )


def test_build_layout_exposes_boxes():
    from lapidary.catalog import get_preset

    info = get_script("qumran-hebrew")
    preset = get_preset("isaiah-scroll")
    request = RenderRequest(script="qumran-hebrew", preset="isaiah-scroll", width=400, height=200)
    mask, _gaps, glyph = build_layout(request, preset.text, info, preset, "rtl")
    assert mask.max() > 0.2
    assert glyph.glyph_boxes
    assert strip_hebrew_points(POINTED) != POINTED
    assert threading.current_thread() is not None
