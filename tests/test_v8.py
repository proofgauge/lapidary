"""v0.8 tests: multiline final forms, Hasmonean/Herodian skeletons, Sinaiticus uncial, 1QM opening, ROI speed."""

from __future__ import annotations

import time

import numpy as np

from lapidary import __version__
from lapidary.catalog import get_preset
from lapidary.greek_uncial import SINAITICUS_GLYPHS, _render_uncial_glyph, raster_greek_uncial
from lapidary.hebrew_hand import (
    DIAGNOSTIC_LETTERS,
    PERIOD_SKELETONS,
    raster_qumran_hebrew,
)
from lapidary.hebrew_hand import apply_final_forms as hand_apply_final_forms
from lapidary.orthography import apply_final_forms as ortho_apply_final_forms
from lapidary.pipeline import RenderRequest, render_still


def test_version_is_080():
    assert __version__ == "0.8.0"


def test_apply_final_forms_multiline_preserves_finals_before_newline():
    for fn in (hand_apply_final_forms, ortho_apply_final_forms):
        # Exact regression from isaiah-scroll: ץ before \n must NOT become medial צ.
        assert fn("אמוץ\nאשר") == "אמוץ\nאשר"
        # Medial form before \n must become final form.
        assert fn("אמוצ\nאשר") == "אמוץ\nאשר"
        # All 5 final forms before newlines.
        assert fn("מלכ\nשלומ\nבנ\nכפ\nאמוצ") == "מלך\nשלום\nבן\nכף\nאמוץ"
        assert fn("מלך\nשלום\nבן\nכף\nאמוץ") == "מלך\nשלום\nבן\nכף\nאמוץ"
        # Punctuation before newline still preserves final form.
        assert fn("אמוץ,\nאשר.") == "אמוץ,\nאשר."
        # Full Great Isaiah Scroll preset preserves ץ at end of line 1 and ם at end of line 2.
        isaiah = get_preset("isaiah-scroll").text
        out = fn(isaiah)
        lines = out.split("\n")
        assert len(lines) == 2
        assert lines[0].endswith("אמוץ")
        assert lines[1].endswith("וירושלם")


def test_hasmonean_and_herodian_have_distinct_diagnostic_skeletons():
    for ch in DIAGNOSTIC_LETTERS:
        assert ch in PERIOD_SKELETONS["hasmonean"]
        assert ch in PERIOD_SKELETONS["herodian"]
        assert PERIOD_SKELETONS["hasmonean"][ch] != PERIOD_SKELETONS["herodian"][ch]

        # Render each diagnostic letter in medial position (followed by א so מ does not become final ם).
        sample = f"{ch}א"
        h_mask = raster_qumran_hebrew(sample, 240, 180, seed=11, period="hasmonean").mask
        r_mask = raster_qumran_hebrew(sample, 240, 180, seed=11, period="herodian").mask
        assert h_mask.max() > 0.75
        assert r_mask.max() > 0.75
        diff = float(np.abs(h_mask - r_mask).mean())
        assert diff > 0.008, f"Diagnostic letter {ch} barely differs between Hasmonean and Herodian ({diff:.4f})"


def test_sinaiticus_greek_uncial_glyphs_and_calligraphic_contrast():
    # All 24 Greek capitals plus lunate sigma and lunate epsilon are defined.
    for ch in "ΑΒΓΔΕΖΗΘΙΚΛΜΝΞΟΠΡϹΤΥΦΧΨΩЄΣ":
        assert ch in SINAITICUS_GLYPHS

    # Check thick vertical vs thin horizontal calligraphic contrast on Η (Eta).
    eta_img, _, _, _ = _render_uncial_glyph("Η", body_h=240, ss=4)
    arr = np.asarray(eta_img) > 128
    mid_x = arr.shape[1] // 2
    # Vertical stem width measured at 25% height (left half of glyph).
    vert_px = int(arr[arr.shape[0] // 4, :mid_x].sum())
    # Horizontal crossbar thickness measured at center x.
    horiz_px = int(arr[:, mid_x].sum())
    assert vert_px > horiz_px * 2.0, f"Expected thick vertical ({vert_px}) vs thin horizontal ({horiz_px})"

    # Omega must be open at the top (ω-shaped), not closed like modern Ω arch.
    omega_img, _, _, _ = _render_uncial_glyph("Ω", body_h=240, ss=4)
    w_arr = np.asarray(omega_img) > 128
    rows = np.where(w_arr.any(axis=1))[0]
    cols = np.where(w_arr.any(axis=0))[0]
    top_band = w_arr[rows[0] : rows[0] + max(4, (rows[-1] - rows[0]) // 5), (cols[0] + cols[-1]) // 2]
    assert int(top_band.sum()) == 0, "Uncial Omega should be open at the top center like ω"

    # Full pipeline render for greek-uncial uses the manuscript-inspired renderer.
    res = render_still(RenderRequest(script="greek", preset="greek-uncial", width=480, height=240, seed=7))
    assert res.period == "uncial-4c"
    assert res.mask.max() > 0.75
    g = raster_greek_uncial("ΕΝΑΡΧΗΗΝΟΛΟΓΟϹ\nΩΕϹ", 420, 220, seed=3)
    assert g.mask.shape == (220, 420)
    assert g.mask.max() > 0.75


def test_greek_uncial_preset_labels_reference_and_unchanged_excerpt():
    preset = get_preset("greek-uncial")
    assert "Sinaiticus-inspired" in preset.title and "excerpt" in preset.title
    assert "first two clauses of John 1:1" in preset.source
    assert "Add MS 43725, f.247r" in preset.source
    assert "does not attest" in preset.source
    assert "not a diplomatic transcription or verified facsimile" in preset.notes
    assert "modern two-line layout" in preset.notes
    assert "not independently verified" in preset.notes
    # Metadata-only correction: retain the existing text, line breaks and rendering choices.
    assert preset.text == "Ἐν ἀρχῇ ἦν ὁ λόγος\nκαὶ ὁ λόγος ἦν πρὸς τὸν θεόν"
    assert (preset.period, preset.direction, preset.technique, preset.surface) == (
        "uncial-4c", "ltr", "ink", "parchment",
    )


def test_war_scroll_uses_genuine_1qm_col1_opening():
    war = get_preset("war-scroll")
    assert "למשכיל" in war.text
    assert "סרך המלחמה" in war.text
    assert "בני אור" in war.text
    assert "בני חושך" in war.text
    assert "1QM" in war.title or "1QM" in war.source
    assert war.period == "herodian"


def test_hebrew_roi_4x_rendering_is_fast_at_1920px():
    t0 = time.perf_counter()
    g = raster_qumran_hebrew(
        "חזון ישעיהו בן אמוץ\nאשר חזה על יהודה וירושלם",
        1920,
        1080,
        seed=11,
        period="hasmonean",
    )
    elapsed = time.perf_counter() - t0
    assert g.mask.shape == (1080, 1920)
    assert g.mask.max() > 0.75
    # Was ~36s before ROI 4x; must now be well under 10s.
    assert elapsed < 10.0, f"1920px Hebrew rasterization too slow: {elapsed:.2f}s"
