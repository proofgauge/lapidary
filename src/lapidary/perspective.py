"""Perspective quad mapping and surface colour matching."""

from __future__ import annotations

import numpy as np
from PIL import Image


def parse_quad(text: str) -> np.ndarray:
    parts = [float(p) for p in text.replace(" ", "").split(",") if p]
    if len(parts) != 8:
        raise ValueError("Quad must be x1,y1,x2,y2,x3,y3,x4,y4")
    return np.array(parts, dtype=np.float64).reshape(4, 2)


def homography(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """Solve a 3x3 homography mapping src points to dst points."""
    a = []
    for (x, y), (u, v) in zip(src, dst, strict=True):
        a.append([-x, -y, -1, 0, 0, 0, x * u, y * u, u])
        a.append([0, 0, 0, -x, -y, -1, x * v, y * v, v])
    _, _, vh = np.linalg.svd(np.asarray(a, dtype=np.float64))
    h = vh[-1].reshape(3, 3)
    return h / h[2, 2]


def warp_onto(
    overlay: np.ndarray,
    background: np.ndarray,
    quad: np.ndarray,
) -> np.ndarray:
    """Warp overlay (H,W,3) onto background using destination quad corners TL,TR,BR,BL."""
    oh, ow = overlay.shape[:2]
    bh, bw = background.shape[:2]
    src = np.array([[0, 0], [ow - 1, 0], [ow - 1, oh - 1], [0, oh - 1]], dtype=np.float64)
    hmat = homography(src, quad)
    inv = np.linalg.inv(hmat)
    yy, xx = np.mgrid[0:bh, 0:bw]
    ones = np.ones_like(xx, dtype=np.float64)
    dest = np.stack((xx, yy, ones), axis=0).reshape(3, -1)
    mapped = inv @ dest
    mapped /= mapped[2]
    mx = mapped[0].reshape(bh, bw)
    my = mapped[1].reshape(bh, bw)
    inside = (mx >= 0) & (mx <= ow - 1) & (my >= 0) & (my <= oh - 1)
    # Bilinear sample.
    x0 = np.floor(mx).astype(np.int32)
    y0 = np.floor(my).astype(np.int32)
    x1 = np.clip(x0 + 1, 0, ow - 1)
    y1 = np.clip(y0 + 1, 0, oh - 1)
    x0 = np.clip(x0, 0, ow - 1)
    y0 = np.clip(y0, 0, oh - 1)
    wx = (mx - x0).astype(np.float32)
    wy = (my - y0).astype(np.float32)
    sampled = (
        overlay[y0, x0] * (1 - wx)[..., None] * (1 - wy)[..., None]
        + overlay[y0, x1] * wx[..., None] * (1 - wy)[..., None]
        + overlay[y1, x0] * (1 - wx)[..., None] * wy[..., None]
        + overlay[y1, x1] * wx[..., None] * wy[..., None]
    )
    out = background.copy()
    # Match overlay mean to the destination patch so the insert shares colour temperature.
    matched = match_surface_color(sampled, background, quad)
    out[inside] = matched[inside]
    return out


def match_surface_color(overlay: np.ndarray, background: np.ndarray, quad: np.ndarray) -> np.ndarray:
    bh, bw = background.shape[:2]
    xs = np.clip(quad[:, 0], 0, bw - 1)
    ys = np.clip(quad[:, 1], 0, bh - 1)
    x0, x1 = int(xs.min()), int(xs.max())
    y0, y1 = int(ys.min()), int(ys.max())
    patch = background[y0 : y1 + 1, x0 : x1 + 1]
    if patch.size == 0:
        return overlay
    target = patch.reshape(-1, 3).mean(axis=0)
    source = overlay.reshape(-1, 3).mean(axis=0)
    scale = np.divide(target, np.maximum(source, 1e-3))
    scale = np.clip(scale, 0.65, 1.45)
    return np.clip(overlay * scale, 0, 1)


def load_rgb(path: str) -> np.ndarray:
    image = Image.open(path).convert("RGB")
    return np.asarray(image, dtype=np.float32) / 255.0


def save_rgb(path: str, rgb: np.ndarray, dpi: int | None = None) -> None:
    arr = np.clip(rgb * 255.0, 0, 255).astype(np.uint8)
    image = Image.fromarray(arr, mode="RGB")
    if dpi:
        image.save(path, dpi=(dpi, dpi))
    else:
        image.save(path)
