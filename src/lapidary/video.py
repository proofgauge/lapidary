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
from lapidary.perspective import save_rgb
from lapidary.pipeline import RenderRequest, _choose, build_mask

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
) -> Path:
    if fps not in ALLOWED_FPS:
        raise ValueError(f"FPS must be one of {sorted(ALLOWED_FPS)}")
    if shutil.which("ffmpeg") is None:
        raise RuntimeError("ffmpeg is required to write MP4 video")
    if request.preview:
        request.width = min(request.width, 480)
        request.height = min(request.height, 360)
        seconds = min(seconds, 1.5)
    info, preset, text, technique, surface_name = _choose(request)
    surface = make_surface(surface_name, request.width, request.height, seed=request.seed)
    mask = build_mask(request, text, info, preset)
    frames = max(2, int(round(fps * seconds)))
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="lapidary-frames-") as tmp:
        tmp_dir = Path(tmp)
        for i in range(frames):
            t = i / (frames - 1)
            azimuth = request.light_azimuth
            if light_sweep:
                azimuth = 205.0 - 150.0 * t
            frame_mask = reveal_mask(mask, t) if reveal else mask
            rgb, _height = render_inscribed(
                surface,
                frame_mask,
                technique,
                light_azimuth_deg=azimuth,
                light_elevation_deg=request.light_elevation,
            )
            if pan:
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
