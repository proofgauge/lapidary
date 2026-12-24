"""Animated inscription reveal and raking-light sweep."""

from __future__ import annotations

import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt

from lapidary.inscribe import render_inscribed
from lapidary.materials import make_surface
from lapidary.perspective import load_rgb, parse_quad, save_rgb, warp_onto
from lapidary.pipeline import RenderRequest, _choose, _prepare_text, build_layout, render_still, resolve_direction

ALLOWED_FPS = {4, 8, 12, 24, 30, 60}


def reveal_mask(mask: np.ndarray, progress: float) -> np.ndarray:
    """Reveal strokes progressively from the first inked or cut point."""
    progress = float(np.clip(progress, 0.0, 1.0))
    solid = mask > 0.2
    if not np.any(solid):
        return np.zeros_like(mask)
    ys, xs = np.where(solid)
    seed = np.zeros_like(solid)
    seed[int(ys.min()), int(xs[ys == ys.min()].min())] = True
    dist = distance_transform_edt(~seed)
    limit = float(dist[solid].max()) * progress
    visible = solid & (dist <= limit + 1e-3)
    return (mask * visible.astype(np.float32)).astype(np.float32)


def render_video(
    request: RenderRequest,
    out_path: str | Path,
    fps: int = 24,
    seconds: float = 3.0,
    reveal: bool = True,
    light_sweep: bool = True,
    pan: bool = True,
    torch: bool = False,
) -> Path:
    if fps not in ALLOWED_FPS:
        raise ValueError(f"FPS must be one of {sorted(ALLOWED_FPS)}")
    if shutil.which("ffmpeg") is None:
        raise RuntimeError("ffmpeg is required to write MP4 video")
    if request.preview:
        request.width = min(request.width, 480)
        request.height = min(request.height, 360)
        seconds = min(seconds, 1.5)
    stele = request.layout == "stele"
    if stele:
        still = render_still(request)
        surface = make_surface(still.surface, request.width, request.height, seed=request.seed)
        mask = still.mask
        technique = "carve"
    else:
        info, preset, text, technique, surface_name, _display = _choose(request)
        text, _translit, _leiden, _mapping, edition = _prepare_text(request, info, preset, text)
        surface = make_surface(surface_name, request.width, request.height, seed=request.seed)
        direction = resolve_direction(request, info, preset)
        mask, _gaps, _glyph = build_layout(request, text, info, preset, direction, edition=edition)
    frames = max(2, int(round(fps * seconds)))
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    background = load_rgb(request.background) if request.background and request.quad else None
    quad = parse_quad(request.quad) if background is not None and request.quad else None
    with tempfile.TemporaryDirectory(prefix="lapidary-frames-") as tmp:
        tmp_dir = Path(tmp)
        for i in range(frames):
            t = i / (frames - 1)
            azimuth = request.light_azimuth
            elevation = request.light_elevation
            if light_sweep or torch:
                azimuth = 210.0 - 160.0 * t
                elevation = 16.0 + 6.0 * np.sin(np.pi * t)
            frame_mask = reveal_mask(mask, t) if reveal else mask
            if stele:
                frame_req = RenderRequest(
                    script=request.script,
                    layout="stele",
                    surface=request.surface,
                    width=request.width,
                    height=request.height,
                    seed=request.seed,
                    light_azimuth=azimuth,
                    light_elevation=elevation,
                )
                still = render_still(frame_req)
                rgb = still.rgb
                if reveal:
                    rgb = rgb * (0.35 + 0.65 * frame_mask[..., None]) + surface.albedo * (
                        0.65 * (1.0 - frame_mask[..., None])
                    )
                    rgb = np.clip(rgb, 0, 1)
            else:
                rgb, _height = render_inscribed(
                    surface,
                    frame_mask,
                    technique,
                    light_azimuth_deg=azimuth,
                    light_elevation_deg=elevation,
                )
            if torch:
                rgb = _torch_spot(rgb, t)
            if background is not None and quad is not None:
                rgb = warp_onto(rgb, background, quad, mask=frame_mask, technique=technique)
            elif pan:
                rgb = _pan(rgb, t)
            save_rgb(str(tmp_dir / f"frame_{i:04d}.png"), rgb)
        cmd = [
            "ffmpeg",
            "-y",
            "-framerate",
            str(fps),
            "-i",
            str(tmp_dir / "frame_%04d.png"),
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-crf",
            "18",
            str(out_path),
        ]
        subprocess.run(cmd, check=True, capture_output=True)
    return out_path


def _torch_spot(rgb: np.ndarray, t: float) -> np.ndarray:
    """Warm moving pool of light, so groove shadows travel with the flame."""
    h, w = rgb.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w]
    cx = w * (0.18 + 0.64 * t)
    cy = h * (0.42 + 0.08 * np.sin(2 * np.pi * t))
    dist = np.hypot((xx - cx) / (w * 0.42), (yy - cy) / (h * 0.48))
    pool = np.clip(1.15 - dist, 0.35, 1.15)
    warm = np.array([1.08, 0.96, 0.78], dtype=np.float32)
    lit = rgb * pool[..., None] * warm
    return np.clip(lit, 0, 1).astype(np.float32)


def _pan(rgb: np.ndarray, t: float) -> np.ndarray:
    h, w = rgb.shape[:2]
    margin_x = max(1, w // 28)
    margin_y = max(1, h // 28)
    x0 = int(round(margin_x * t))
    y0 = int(round(margin_y * (0.5 - 0.5 * np.cos(np.pi * t))))
    crop = rgb[y0 : h - (margin_y - y0), x0 : w - (margin_x - x0)]
    image = Image.fromarray(np.clip(crop * 255, 0, 255).astype(np.uint8))
    image = image.resize((w, h), Image.Resampling.BICUBIC)
    return np.asarray(image, dtype=np.float32) / 255.0
