"""Reflectance Transformation Imaging: raking lights, normals, and depth."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from lapidary.fonts import pil_font
from lapidary.lighting import height_normals
from lapidary.perspective import save_rgb
from lapidary.pipeline import RenderRequest, RenderResult, render_still

# Lamp azimuths in the shade() convention: 0° is light from the right, 90° from the bottom.
# N means the lamp stands at the top of the image.
RTI_AZIMUTHS: dict[str, float] = {
    "N": 270.0,
    "NE": 315.0,
    "E": 0.0,
    "SE": 45.0,
    "S": 90.0,
    "SW": 135.0,
    "W": 180.0,
    "NW": 225.0,
}


def normal_map(height: np.ndarray, strength: float = 22.0) -> np.ndarray:
    normals = height_normals(height, strength=strength)
    rgb = np.zeros_like(normals)
    rgb[..., 0] = normals[..., 0] * 0.5 + 0.5
    # Image +Y is down; tangent-space maps store +Y up.
    rgb[..., 1] = -normals[..., 1] * 0.5 + 0.5
    rgb[..., 2] = normals[..., 2] * 0.5 + 0.5
    return np.clip(rgb, 0, 1).astype(np.float32)


def depth_u16(height: np.ndarray) -> np.ndarray:
    lo = float(height.min())
    hi = float(height.max())
    if hi - lo < 1e-8:
        scaled = np.zeros_like(height, dtype=np.float32)
    else:
        scaled = (height - lo) / (hi - lo)
    return np.clip(np.round(scaled * 65535.0), 0, 65535).astype(np.uint16)


def write_depth_png(path: str | Path, height: np.ndarray) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(depth_u16(height)).save(path)
    return path


def render_rti_views(request: RenderRequest, elevation: float = 16.0) -> dict[str, RenderResult]:
    views: dict[str, RenderResult] = {}
    for name, azimuth in RTI_AZIMUTHS.items():
        lit = replace(request, light_azimuth=azimuth, light_elevation=elevation)
        views[name] = render_still(lit)
    return views


def write_rti(
    request: RenderRequest,
    out_dir: str | Path,
    elevation: float = 16.0,
) -> list[Path]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    views = render_rti_views(request, elevation=elevation)
    written: list[Path] = []
    for name, result in views.items():
        path = out / f"rti-{name}.png"
        save_rgb(str(path), result.rgb)
        written.append(path)
    base = next(iter(views.values()))
    normal_path = out / "normal.png"
    save_rgb(str(normal_path), normal_map(base.height))
    written.append(normal_path)
    depth_path = write_depth_png(out / "depth16.png", base.height)
    written.append(depth_path)
    sheet = rti_sheet(views, base.height)
    sheet_path = out / "rti-sheet.png"
    sheet.save(sheet_path)
    written.append(sheet_path)
    return written


def rti_sheet(views: dict[str, RenderResult], height: np.ndarray, tile: int = 220) -> Image.Image:
    names = list(RTI_AZIMUTHS)
    cols = 4
    rows = 3
    pad = 16
    header = 48
    sheet = Image.new("RGB", (cols * tile + (cols + 1) * pad, header + rows * (tile + 28) + pad), (232, 226, 216))
    draw = ImageDraw.Draw(sheet)
    draw.text((pad, 12), "RTI raking light, normal map, 16-bit depth", font=pil_font("serif", 22), fill=(28, 24, 20))
    font = pil_font("sans", 16)
    for i, name in enumerate(names):
        r, c = divmod(i, cols)
        tile_img = Image.fromarray(np.clip(views[name].rgb * 255, 0, 255).astype(np.uint8)).resize((tile, tile))
        x = pad + c * (tile + pad)
        y = header + r * (tile + 28)
        sheet.paste(tile_img, (x, y))
        draw.text((x, y + tile + 4), f"Light {name}", font=font, fill=(32, 28, 24))
    extras = [
        ("Normal map", normal_map(height)),
        ("Depth", np.repeat((depth_u16(height).astype(np.float32) / 65535.0)[..., None], 3, axis=2)),
    ]
    for i, (caption, rgb) in enumerate(extras):
        tile_img = Image.fromarray(np.clip(rgb * 255, 0, 255).astype(np.uint8)).resize((tile, tile))
        x = pad + i * (tile + pad)
        y = header + 2 * (tile + 28)
        sheet.paste(tile_img, (x, y))
        draw.text((x, y + tile + 4), caption, font=font, fill=(32, 28, 24))
    return sheet
