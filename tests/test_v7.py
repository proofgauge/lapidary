"""v0.7 palaeography & rendering accuracy: 4x Hebrew, blind ruling, Hasmonean/Herodian, 4th-c Greek Uncial."""

from __future__ import annotations

import unicodedata

import numpy as np

from lapidary import __version__
from lapidary.catalog import get_preset, get_script
from lapidary.hebrew_hand import SUPERSAMPLE, raster_qumran_hebrew, resolve_hebrew_hand
from lapidary.materials import make_surface, qumran_ruling_lines
from lapidary.orthography import (
    GREEK_LUNATE_SIGMA,
    apply_orthography,
    to_greek_biblical_uncial,
)
from lapidary.pipeline import RenderRequest, render_still


def test_version_is_at_least_070():
    assert tuple(int(p) for p in __version__.split(".")) >= (0, 7, 0)


def test_hebrew_supersampling_is_at_least_3x_and_smooth():
    assert SUPERSAMPLE >= 3
    glyph = raster_qumran_hebrew("חזון ישעיהו בן אמוץ", 480, 240, seed=7, period="hasmonean")
    assert glyph.mask.shape == (240, 480)
    assert glyph.mask.max() > 0.7
    # Anti-aliased supersampled mask must have smooth intermediate values (not binary jagged steps).
    mid_tones = np.logical_and(glyph.mask > 0.15, glyph.mask < 0.85)
    assert int(mid_tones.sum()) > 120
    # Left margin respected (no letter clipping off the left edge).
    assert glyph.baseline_boxes[0][0] >= int(480 * 0.08)


def test_blind_ruled_parchment_has_subtle_grooves_not_black_lines():
    surf = make_surface("qumran-scroll", 360, 240, seed=4)
    grooves = qumran_ruling_lines(240)
    assert len(grooves) >= 5
    # Verify upper groove shadow + lower pale highlight on albedo are subtle (never dark notebook ink).
    mid_x = slice(60, 300)
    g = grooves[len(grooves) // 2]
    above = float(surf.albedo[g - 2, mid_x].mean())
    at_groove = float(surf.albedo[g, mid_x].mean())
    below_hi = float(surf.albedo[g + 1, mid_x].mean())
    assert 0.0 < (above - at_groove) < 0.08
    assert below_hi > at_groove

    # Verify shaded render does NOT turn blind-ruled grooves into dark ink lines.
    res = render_still(
        RenderRequest(
            script="qumran-hebrew",
            text="חזון",
            surface="qumran-scroll",
            width=360,
            height=240,
            seed=4,
        )
    )
    # Check an uninked left region across a groove row vs 3px above it.
    uninked_x = slice(36, 96)
    lum_above = float(res.rgb[g - 3, uninked_x].mean())
    lum_groove = float(res.rgb[g, uninked_x].mean())
    assert abs(lum_above - lum_groove) < 0.12


def test_qumran_hebrew_lines_hang_from_blind_ruled_grooves():
    glyph = raster_qumran_hebrew(
        "חזון ישעיהו\nאשר חזה",
        480,
        340,
        seed=5,
        period="hasmonean",
    )
    grooves = set(qumran_ruling_lines(340))
    assert len(glyph.baseline_boxes) == 2
    for box in glyph.baseline_boxes:
        assert box[1] in grooves


def test_hasmonean_and_herodian_are_distinct_and_1qisa_is_hasmonean():
    isaiah = get_preset("isaiah-scroll")
    war = get_preset("war-scroll")
    assert isaiah.period == "hasmonean"
    assert "Hasmonean" in isaiah.source
    assert "Herodian" not in isaiah.source
    assert war.period == "herodian"
    assert "Herodian" in war.source

    assert resolve_hebrew_hand("hasmonean") == "hasmonean"
    assert resolve_hebrew_hand("herodian") == "herodian"
    assert resolve_hebrew_hand("qumran") == "hasmonean"
    assert "Hasmonean" in get_script("qumran-hebrew").name

    hasm = render_still(
        RenderRequest(
            script="qumran-hebrew",
            text="חזון ישעיהו",
            period="hasmonean",
            width=360,
            height=200,
            seed=9,
        )
    )
    hero = render_still(
        RenderRequest(
            script="qumran-hebrew",
            text="חזון ישעיהו",
            period="herodian",
            width=360,
            height=200,
            seed=9,
        )
    )
    assert hasm.period == "hasmonean"
    assert hero.period == "herodian"
    assert float(np.abs(hasm.mask - hero.mask).mean()) > 0.005


def test_greek_4th_century_biblical_uncial_orthography_and_render():
    polytonic = "Ἐν ἀρχῇ ἦν ὁ λόγος,\nκαὶ ὁ λόγος ἦν πρὸς τὸν θεόν."
    uncial = to_greek_biblical_uncial(polytonic)
    assert uncial == (
        f"ΕΝΑΡΧΗΗΝΟΛΟΓΟ{GREEK_LUNATE_SIGMA}\n"
        f"ΚΑΙΟΛΟΓΟ{GREEK_LUNATE_SIGMA}ΗΝΠΡΟ{GREEK_LUNATE_SIGMA}ΤΟΝΘΕΟΝ"
    )
    # Zero combining marks, zero lowercase, zero spaces, zero modern punctuation.
    for ch in uncial:
        if ch == "\n":
            continue
        assert not unicodedata.combining(ch)
        assert not ch.isspace()
        assert ch == ch.upper()
        assert not unicodedata.category(ch).startswith("P")

    # Works through apply_orthography for both uncial-4c and biblical-uncial aliases.
    for p in ("uncial-4c", "biblical-uncial"):
        out = apply_orthography("greek", "γνῶθι σεαυτόν\nμηδὲν ἄγαν", period=p)
        assert out == f"ΓΝΩΘΙ{GREEK_LUNATE_SIGMA}ΕΑΥΤΟΝ\nΜΗΔΕΝΑΓΑΝ"

    # Preset renders cleanly with uncial-4c period.
    res = render_still(
        RenderRequest(script="greek", preset="greek-uncial", width=420, height=220, seed=12)
    )
    assert res.period == "uncial-4c"
    assert " " not in res.text
    assert GREEK_LUNATE_SIGMA in res.text
    assert res.mask.max() > 0.5
