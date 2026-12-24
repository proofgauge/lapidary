"""Regression checks for the opt-in interior view of Qumran parchment."""

from __future__ import annotations

import json
import urllib.request
from pathlib import Path

import numpy as np
import pytest
from scipy.ndimage import gaussian_filter

from lapidary import materials, video
from lapidary.cli import main
from lapidary.materials import make_surface
from lapidary.pipeline import RenderRequest, render_still
from lapidary.rti import RTI_AZIMUTHS, render_rti_views
from lapidary.studio import serve_studio


def _legacy_qumran_reference(w: int, h: int, seed: int) -> materials.Surface:
    """Frozen edge compositing recipe from 511b21a; unchanged noise/ruling helpers."""
    leather = materials._warped_fbm(h, w, seed, octaves=6, scale=28, warp=10)
    fine = materials._warped_fbm(h, w, seed + 1, octaves=4, scale=7, warp=3)
    mottling = materials._warped_fbm(h, w, seed + 4, octaves=3, scale=72, warp=14)
    follicles = materials._follicle_field(h, w, seed + 2)
    folds = materials._soft_folds(h, w, seed + 9)
    torn = materials._torn_edges(h, w, seed + 18)
    yy = np.linspace(0, 1, h, dtype=np.float32)[:, None]
    xx = np.linspace(0, 1, w, dtype=np.float32)[None, :]
    edge = np.clip(np.minimum(np.minimum(yy, 1 - yy), np.minimum(xx, 1 - xx)) / 0.11, 0, 1)
    height = gaussian_filter(0.018 * leather - 0.022 * folds - 0.020 * torn, sigma=4.6)
    albedo = materials._rgb(h, w, (0.74, 0.61, 0.40))
    albedo *= (0.89 + 0.14 * leather)[..., None]
    albedo *= (0.95 + 0.07 * fine)[..., None]
    albedo[..., 0] *= 0.95 + 0.07 * mottling
    albedo[..., 1] *= 0.94 + 0.06 * mottling
    albedo[..., 0] *= 0.84 + 0.16 * edge
    albedo[..., 1] *= 0.76 + 0.24 * edge
    albedo[..., 2] *= 0.62 + 0.38 * edge
    albedo *= (1.0 - 0.018 * follicles)[..., None]
    albedo *= (1.0 - 0.09 * folds)[..., None]
    albedo *= (1.0 - 0.30 * torn)[..., None]
    surf = materials.Surface(
        "qumran-scroll", np.clip(albedo, 0, 1), height.astype(np.float32), 0.56 + 0.18 * leather, "paper"
    )
    materials._apply_blind_ruling(surf, seed)
    surf.albedo[..., 0] = np.clip(surf.albedo[..., 0] * 1.04, 0, 1)
    surf.albedo[..., 2] = np.clip(surf.albedo[..., 2] * 0.92, 0, 1)
    return surf


@pytest.mark.parametrize(("w", "h", "seed"), [(180, 140, 4), (240, 160, 11)])
def test_crop_removes_only_outer_edge_treatment(w: int, h: int, seed: int):
    expected = _legacy_qumran_reference(w, h, seed)
    old = make_surface("qumran-scroll", w, h, seed)
    for name in ("qumran-scroll", "qumran_scroll", "dead-sea-parchment"):
        legacy = make_surface(name, w, h, seed)
        assert legacy.name == "qumran-scroll"
        assert legacy.kind == expected.kind
        for field in ("albedo", "height", "roughness"):
            np.testing.assert_array_equal(getattr(legacy, field), getattr(expected, field))

    cropped = make_surface("qumran-scroll-crop", w, h, seed)
    again = make_surface("qumran-scroll-crop", w, h, seed)
    assert cropped.name == "qumran-scroll-crop"
    assert cropped.kind == "paper"
    assert cropped.albedo.shape == (h, w, 3)
    for field in ("albedo", "height", "roughness"):
        data = getattr(cropped, field)
        assert np.isfinite(data).all()
        np.testing.assert_array_equal(data, getattr(again, field))
    # Identical seeded center and roughness; only the legacy edge aging is suppressed.
    center = (slice(h // 4, 3 * h // 4), slice(w // 4, 3 * w // 4))
    np.testing.assert_array_equal(cropped.albedo[center], old.albedo[center])
    np.testing.assert_array_equal(cropped.height[center], old.height[center])
    np.testing.assert_array_equal(cropped.roughness, old.roughness)
    assert (cropped.albedo >= old.albedo).all()
    assert float(cropped.albedo[0, :, :].mean()) > float(old.albedo[0, :, :].mean())
    assert not np.array_equal(cropped.height, old.height)


def _request(surface: str | None) -> RenderRequest:
    return RenderRequest(
        script="qumran-hebrew", preset="isaiah-scroll", surface=surface, width=360, height=220, seed=4
    )


def test_crop_preserves_text_layout_and_default():
    legacy = render_still(_request("qumran-scroll"))
    default = render_still(_request(None))
    cropped = render_still(_request("qumran-scroll-crop"))
    assert default.surface == legacy.surface == "qumran-scroll"
    assert cropped.surface == "qumran-scroll-crop"
    np.testing.assert_array_equal(default.rgb, legacy.rgb)
    np.testing.assert_array_equal(cropped.mask, legacy.mask)
    assert cropped.glyph_boxes == legacy.glyph_boxes
    assert cropped.text == legacy.text
    assert cropped.transliteration == legacy.transliteration
    assert cropped.direction == legacy.direction
    assert cropped.period == legacy.period
    assert cropped.technique == legacy.technique == "ink"
    assert np.isfinite(cropped.rgb).all()
    assert not np.array_equal(cropped.rgb, legacy.rgb)


def test_crop_rti_uses_same_surface_for_all_views():
    req = RenderRequest(script="qumran-hebrew", text="שלום", surface="qumran-scroll-crop", width=180, height=140)
    results = render_rti_views(req)
    assert set(results) == set(RTI_AZIMUTHS)
    first = next(iter(results.values()))
    for result in results.values():
        assert result.surface == "qumran-scroll-crop"
        np.testing.assert_array_equal(result.mask, first.mask)
        assert np.isfinite(result.rgb).all()


def test_crop_video_surface_with_encoder_mocked(monkeypatch, tmp_path: Path):
    selected = []
    frames = []
    actual_make = video.make_surface

    def capture_surface(name, *args, **kwargs):
        selected.append(name)
        return actual_make(name, *args, **kwargs)

    monkeypatch.setattr(video, "make_surface", capture_surface)
    monkeypatch.setattr(video.shutil, "which", lambda _name: "ffmpeg")
    monkeypatch.setattr(video, "save_rgb", lambda _path, rgb: frames.append(rgb.copy()))
    monkeypatch.setattr(video.subprocess, "run", lambda *args, **kwargs: None)
    request = RenderRequest(
        script="qumran-hebrew", text="שלום", surface="qumran-scroll-crop", width=180, height=140
    )
    video.render_video(
        request, tmp_path / "output.mp4", fps=4, seconds=0.5, reveal=False, light_sweep=False, pan=False
    )
    assert selected == ["qumran-scroll-crop"]
    assert len(frames) == 2
    assert frames[0].shape == (140, 180, 3)
    assert np.isfinite(frames[0]).all()


def test_crop_cli_and_studio_preview(tmp_path: Path):
    out = tmp_path / "crop.png"
    assert main(
        [
            "render", "--script", "qumran-hebrew", "--text", "שלום",
            "--surface", "qumran-scroll-crop", "--width", "180", "--height", "140",
            "--out", str(out),
        ]
    ) == 0
    assert out.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"

    server = serve_studio(host="127.0.0.1", port=0, open_browser=False)
    host, port = server.server_address
    try:
        with urllib.request.urlopen(f"http://{host}:{port}/", timeout=5) as response:
            assert 'value="qumran-scroll-crop"' in response.read().decode("utf-8")
        payload = json.dumps(
            {"script": "qumran-hebrew", "text": "שלום", "surface": "qumran-scroll-crop",
             "width": 180, "height": 140}
        ).encode("utf-8")
        request = urllib.request.Request(
            f"http://{host}:{port}/api/preview",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=20) as response:
            assert response.read()[:8] == b"\x89PNG\r\n\x1a\n"
    finally:
        server.shutdown()
        server.server_close()
