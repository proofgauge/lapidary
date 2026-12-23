"""Perspective quad mapping and surface colour matching."""

from __future__ import annotations

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter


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


def _sample(overlay: np.ndarray, mx: np.ndarray, my: np.ndarray) -> np.ndarray:
    oh, ow = overlay.shape[:2]
    x0 = np.floor(mx).astype(np.int32)
    y0 = np.floor(my).astype(np.int32)
    x1 = np.clip(x0 + 1, 0, ow - 1)
    y1 = np.clip(y0 + 1, 0, oh - 1)
    x0 = np.clip(x0, 0, ow - 1)
    y0 = np.clip(y0, 0, oh - 1)
    wx = (mx - np.floor(mx)).astype(np.float32)
    wy = (my - np.floor(my)).astype(np.float32)
    return (
        overlay[y0, x0] * (1 - wx)[..., None] * (1 - wy)[..., None]
        + overlay[y0, x1] * wx[..., None] * (1 - wy)[..., None]
        + overlay[y1, x0] * (1 - wx)[..., None] * wy[..., None]
        + overlay[y1, x1] * wx[..., None] * wy[..., None]
    )


def _sample_scalar(field: np.ndarray, mx: np.ndarray, my: np.ndarray) -> np.ndarray:
    sampled = _sample(field[..., None], mx, my)
    return sampled[..., 0]


def _project(overlay_shape: tuple[int, int], background_shape: tuple[int, int], quad: np.ndarray):
    oh, ow = overlay_shape
    bh, bw = background_shape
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
    return mx, my, inside


def warp_onto(
    overlay: np.ndarray,
    background: np.ndarray,
    quad: np.ndarray,
    mask: np.ndarray | None = None,
    technique: str | None = None,
) -> np.ndarray:
    """Warp carved or inked text onto a background quad and seat it in the local surface."""
    mx, my, inside = _project(overlay.shape[:2], background.shape[:2], quad)
    sampled = _sample(overlay, mx, my)
    matched = match_surface_color(sampled, background, quad)
    if mask is not None and float(np.max(mask)) > 0.05:
        warped_mask = _sample_scalar(mask.astype(np.float32), mx, my)
        warped_mask = np.where(inside, warped_mask, 0.0)
        halo = gaussian_filter(warped_mask, sigma=1.1)
        alpha = np.clip(halo * 1.35, 0, 1)
        # Ambient occlusion hugs the stroke, not a pasted rectangle.
        rim = np.clip(gaussian_filter(alpha, sigma=2.2) - alpha, 0, 1)
        ao = 1.0 - 0.34 * rim
        if technique == "ink":
            absorb = np.clip(alpha * (0.88 + 0.12 * background.mean(axis=2)), 0, 1)
            ink = np.array([0.10, 0.08, 0.06], dtype=np.float32)
            seated = background * (1.0 - 0.92 * absorb[..., None]) + ink * (0.92 * absorb[..., None])
            seated *= ao[..., None]
            out = background * (1.0 - absorb[..., None]) + seated * absorb[..., None]
            return np.clip(out, 0, 1).astype(np.float32)
        seated = matched * ao[..., None]
        bg_lum = background.mean(axis=2, keepdims=True)
        seated = np.clip(seated * (0.78 + 0.22 * bg_lum / max(float(bg_lum.mean()), 1e-3)), 0, 1)
        out = background * (1.0 - alpha[..., None]) + seated * alpha[..., None]
        return np.clip(out, 0, 1).astype(np.float32)

    # Soft edge so a full plaque insert does not sit as a hard pasted rectangle.
    alpha = gaussian_filter(inside.astype(np.float32), sigma=1.4)
    alpha = np.clip(alpha, 0, 1)
    rim = np.clip(gaussian_filter(inside.astype(np.float32), sigma=3.0) - inside.astype(np.float32), 0, 1)
    ao = 1.0 - 0.28 * rim
    seated = matched * ao[..., None]
    bg_lum = background.mean(axis=2, keepdims=True)
    seated = np.clip(seated * (0.82 + 0.18 * bg_lum / max(float(bg_lum.mean()), 1e-3)), 0, 1)
    out = background * (1.0 - alpha[..., None]) + seated * alpha[..., None]
    return np.clip(out, 0, 1).astype(np.float32)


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
    matched = overlay * scale
    # Local luminance match: shift overlay brightness toward the destination patch.
    target_l = float(patch.mean())
    source_l = float(matched.mean()) or 1e-3
    matched = matched * np.clip(target_l / source_l, 0.7, 1.35)
    return np.clip(matched, 0, 1)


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
