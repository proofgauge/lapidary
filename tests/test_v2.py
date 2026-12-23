from pathlib import Path

import numpy as np

from lapidary.catalog import get_preset
from lapidary.fonts import looks_like_tofu, missing_glyphs
from lapidary.mesh import is_watertight, stl_is_watertight, write_stl
from lapidary.pipeline import RenderRequest, render_still
from lapidary.shapes import cylinder_seal_mesh, disc_mesh, plaque_mesh
from lapidary.video import render_video


def test_new_scripts_have_no_tofu():
    for preset_id in (
        "darius-king",
        "potnia-athana",
        "devanampiya",
        "phaistos-side-a",
        "ahiram",
        "tabnit",
        "aramaic-peace",
    ):
        preset = get_preset(preset_id)
        assert missing_glyphs(preset.text) == []
        assert [ch for ch in preset.text if looks_like_tofu(ch)] == []
    for text in ("ΒΑΣΙΛΕΥΣ ΠΤΟΛΕΜΑΙΟΣ", "REX PTOLEMAEVS", "A KING, A GOD", "𓋹𓍑𓋴"):
        assert missing_glyphs(text) == []
        assert [ch for ch in text if looks_like_tofu(ch)] == []


def test_brahmi_is_drawn_as_shaped_text():
    from lapidary.glyphs import needs_shaping, raster_lines

    preset = get_preset("devanampiya")
    assert needs_shaping(preset.text)
    shaped = raster_lines(preset.text, 640, 280, "brahmi")
    # Unshaped Brahmi vowel signs render as dotted circles and spread the line wider.
    assert float(shaped.mask.mean()) > 0.01
    assert shaped.mask.shape == (280, 640)


def test_cartouche_and_spiral_masks_are_nonempty():
    cartouche = render_still(
        RenderRequest(
            script="egyptian",
            text="𓇳𓎟𓁦",
            cartouche=True,
            width=240,
            height=180,
        )
    )
    spiral = render_still(
        RenderRequest(script="phaistos", preset="phaistos-side-a", width=240, height=240)
    )
    assert float(cartouche.mask.max()) > 0.4
    assert float(spiral.mask.max()) > 0.4


def test_stele_renders():
    result = render_still(RenderRequest(script="egyptian", layout="stele", width=240, height=360))
    assert result.rgb.shape == (360, 240, 3)
    assert float(result.rgb.std()) > 0.02


def test_shapes_are_watertight(tmp_path: Path):
    plaque = render_still(RenderRequest(script="latin", preset="spqr", width=160, height=120))
    disc = render_still(RenderRequest(script="phaistos", preset="phaistos-side-a", width=160, height=160))
    seal = render_still(RenderRequest(script="cuneiform", preset="lugal-dingir", width=180, height=80))
    meshes = {
        "plaque": plaque_mesh(plaque.height, mesh_cols=48, mesh_rows=36, hanging_hole=True),
        "disc": disc_mesh(disc.height, rings=14, sectors=32),
        "seal": cylinder_seal_mesh(seal.height, segments=36, rows=16),
    }
    for name, mesh in meshes.items():
        assert mesh.triangle_count > 50, name
        assert is_watertight(mesh), name
        out = tmp_path / f"{name}.stl"
        write_stl(out, mesh)
        assert out.stat().st_size > 84
        assert stl_is_watertight(out), name
    hole = meshes["plaque"]
    cx, cy, radius = 60.0, 90.0 * 0.86, 3.2
    top = hole.vertices[hole.vertices[:, 2] > 1.0]
    dist = np.hypot(top[:, 0] - cx, top[:, 1] - cy)
    assert float(dist.min()) > radius * 0.85


def test_animate_torch_mp4(tmp_path: Path):
    out = tmp_path / "torch.mp4"
    render_video(
        RenderRequest(script="egyptian", preset="ankh-wedja-seneb", width=160, height=120, preview=True),
        out,
        fps=4,
        seconds=1.0,
        reveal=False,
        light_sweep=True,
        torch=True,
        pan=False,
    )
    assert out.is_file() and out.stat().st_size > 400


def test_perspective_quad_changes_background():
    from lapidary.perspective import warp_onto

    overlay = np.full((30, 40, 3), 0.7, dtype=np.float32)
    background = np.full((70, 90, 3), 0.25, dtype=np.float32)
    quad = np.array([[8, 8], [70, 10], [66, 52], [10, 50]], dtype=np.float64)
    out = warp_onto(overlay, background, quad)
    assert out.shape == background.shape
    assert float(np.abs(out - background).mean()) > 0.01
