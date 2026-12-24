"""Museum rubbing, wet-paper squeeze, and physical scale bars."""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import gaussian_filter

from lapidary.fonts import pil_font
from lapidary.lighting import shade
from lapidary.noise import fbm, normalize


def _paper(height: int, width: int, seed: int, tone: tuple[float, float, float]) -> np.ndarray:
    fiber = fbm(height, width, seed, octaves=5, scale=18)
    laid = fbm(height, width, seed + 3, octaves=3, scale=7)
    sheet = np.zeros((height, width, 3), dtype=np.float32)
    grain = 0.90 + 0.10 * fiber
    sheet[..., 0] = tone[0] * grain
    sheet[..., 1] = tone[1] * (0.92 + 0.08 * laid)
    sheet[..., 2] = tone[2] * (0.90 + 0.08 * fiber)
    return np.clip(sheet, 0, 1)


def render_rubbing(height_field: np.ndarray, seed: int = 11) -> np.ndarray:
    """Black-ink stone rubbing: raised stone takes ink, carved recesses stay paper-white."""
    h, w = height_field.shape
    paper = _paper(h, w, seed + 21, (0.94, 0.91, 0.84))
    # Local relief, so coarse stone undulation does not decide where the ink sits.
    baseline = gaussian_filter(height_field, sigma=7.0)
    relief = height_field - baseline
    recess = np.clip(-relief / 0.045, 0, 1)
    recess = gaussian_filter(recess, sigma=0.45)
    contact = 1.0 - recess
    pressure = 0.86 + 0.14 * fbm(h, w, seed + 8, octaves=4, scale=28)
    ink_amt = np.clip(contact * pressure, 0, 1)
    # Keep a soft inked margin around the cut so letters read as white reserves.
    ink = np.array([0.06, 0.055, 0.05], dtype=np.float32)
    rgb = paper * (1.0 - 0.94 * ink_amt)[..., None] + ink * (0.94 * ink_amt)[..., None]
    fiber = fbm(h, w, seed + 14, octaves=3, scale=8)
    rgb *= (0.94 + 0.06 * fiber)[..., None]
    return np.clip(rgb, 0, 1).astype(np.float32)


def render_squeeze(height_field: np.ndarray, seed: int = 11) -> np.ndarray:
    """Wet-paper squeeze: carved grooves become raised paper ridges."""
    h, w = height_field.shape
    paper = _paper(h, w, seed + 5, (0.97, 0.965, 0.95))
    # Invert local relief so carved grooves become raised paper ridges.
    baseline = gaussian_filter(height_field, sigma=7.0)
    relief = -(height_field - baseline)
    damp = 0.03 * normalize(gaussian_filter(np.clip(relief, 0, None), sigma=1.2))
    paper *= (1.0 - damp)[..., None]
    rgb = shade(
        paper,
        relief,
        light_azimuth_deg=142.0,
        light_elevation_deg=34.0,
        ambient=0.62,
        specular=0.02,
        normal_strength=18.0,
    )
    return np.clip(rgb, 0, 1).astype(np.float32)


def draw_scale_bar(rgb: np.ndarray, width_mm: float = 120.0) -> np.ndarray:
    """Draw a black-and-white centimetre bar matching the physical width of the image."""
    if width_mm <= 0:
        raise ValueError("width_mm must be positive")
    h, w = rgb.shape[:2]
    px_per_mm = w / float(width_mm)
    if width_mm >= 80:
        bar_mm = 50.0
        unit = "cm"
        major = 10.0
    else:
        bar_mm = 20.0
        unit = "mm"
        major = 5.0
    bar_px = max(24, int(round(bar_mm * px_per_mm)))
    bar_h = max(8, h // 48)
    margin = max(10, w // 40)
    x0 = margin
    y0 = h - margin - bar_h - 16
    image = Image.fromarray(np.clip(rgb * 255, 0, 255).astype(np.uint8), mode="RGB")
    draw = ImageDraw.Draw(image)
    segments = int(round(bar_mm / major))
    seg_w = bar_px / max(segments, 1)
    for i in range(segments):
        xa = int(round(x0 + i * seg_w))
        xb = int(round(x0 + (i + 1) * seg_w))
        fill = (18, 16, 14) if i % 2 == 0 else (245, 242, 234)
        draw.rectangle((xa, y0, xb, y0 + bar_h), fill=fill, outline=(18, 16, 14))
    draw.rectangle((x0, y0, x0 + bar_px, y0 + bar_h), outline=(18, 16, 14))
    font = pil_font("sans", max(11, h // 42))
    label = f"{int(bar_mm / 10) if unit == 'cm' else int(bar_mm)} {unit}"
    draw.text((x0, y0 - max(14, h // 36)), label, font=font, fill=(18, 16, 14))
    # Millimetre ticks under the bar.
    tick_step = px_per_mm if unit == "mm" else px_per_mm
    ticks = int(bar_mm)
    for i in range(ticks + 1):
        tx = int(round(x0 + i * tick_step))
        tick_h = 5 if i % int(major) == 0 else 3
        draw.line((tx, y0 + bar_h, tx, y0 + bar_h + tick_h), fill=(18, 16, 14), width=1)
    return np.asarray(image, dtype=np.float32) / 255.0


def draw_publication_scale(rgb: np.ndarray, width_mm: float = 120.0) -> np.ndarray:
    """Publication plate: alternating mm/cm bar plus a five-step grayscale strip."""
    barred = draw_scale_bar(rgb, width_mm=width_mm)
    h, w = barred.shape[:2]
    image = Image.fromarray(np.clip(barred * 255, 0, 255).astype(np.uint8), mode="RGB")
    draw = ImageDraw.Draw(image)
    steps = 5
    strip_w = max(40, w // 8)
    strip_h = max(8, h // 48)
    margin = max(10, w // 40)
    x0 = w - margin - strip_w
    y0 = h - margin - strip_h - 16
    cell = strip_w / steps
    for i in range(steps):
        tone = int(round(255 * i / (steps - 1)))
        xa = int(round(x0 + i * cell))
        xb = int(round(x0 + (i + 1) * cell))
        draw.rectangle((xa, y0, xb, y0 + strip_h), fill=(tone, tone, tone), outline=(18, 16, 14))
    font = pil_font("sans", max(10, h // 48))
    draw.text((x0, y0 - max(12, h // 40)), "0–4", font=font, fill=(18, 16, 14))
    return np.asarray(image, dtype=np.float32) / 255.0
