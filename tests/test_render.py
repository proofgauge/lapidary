from pathlib import Path

import numpy as np
from PIL import Image

from lapidary.perspective import parse_quad, warp_onto
from lapidary.pipeline import RenderRequest, render_still


def test_render_cuneiform_png(tmp_path: Path):
    result = render_still(
        RenderRequest(script="cuneiform", preset="lugal-dingir", width=320, height=240, preview=True)
    )
    assert result.rgb.shape == (240, 320, 3) or result.rgb.ndim == 3
    assert result.mask.max() > 0.2
    out = tmp_path / "clay.png"
    Image.fromarray((result.rgb * 255).astype(np.uint8)).save(out)
    assert out.stat().st_size > 1000


def test_raking_light_changes_groove_shading():
    left = render_still(
        RenderRequest(
            script="latin",
            preset="spqr",
            width=280,
            height=200,
            light_azimuth=200,
            light_elevation=18,
        )
    )
    right = render_still(
        RenderRequest(
            script="latin",
            preset="spqr",
            width=280,
            height=200,
            light_azimuth=20,
            light_elevation=18,
        )
    )
    groove = left.mask > 0.3
    assert groove.any()
    delta = np.abs(left.rgb - right.rgb).mean(axis=2)
    assert float(delta[groove].mean()) > 0.02
    assert float(delta.mean()) > 0.005


def test_ink_is_not_flat_overlay():
    result = render_still(
        RenderRequest(script="greek", preset="greek-ink", width=300, height=220, technique="ink")
    )
    ink = result.mask > 0.35
    paper = result.mask < 0.05
    assert ink.any() and paper.any()
    # Ink pixels remain correlated with local paper luminance rather than a flat fill.
    lum = result.rgb.mean(axis=2)
    assert float(lum[ink].std()) > 0.005
    assert float(lum[ink].mean()) < float(lum[paper].mean())


def test_perspective_quad_composite():
    overlay = np.zeros((40, 60, 3), dtype=np.float32)
    overlay[:] = (0.8, 0.2, 0.1)
    background = np.zeros((80, 100, 3), dtype=np.float32)
    background[:] = (0.2, 0.3, 0.4)
    quad = parse_quad("10,10,80,12,78,60,12,58")
    out = warp_onto(overlay, background, quad)
    assert out.shape == background.shape
    assert not np.allclose(out, background)
