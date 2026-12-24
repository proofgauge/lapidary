"""Publication-ready academic epigraphic drawings."""

from __future__ import annotations

from pathlib import Path
from xml.sax.saxutils import escape

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import binary_erosion

from lapidary.fonts import pil_font
from lapidary.leiden import LeidenEdition, parse_leiden


def _hatch_mask(mask: np.ndarray, spacing: int = 5) -> np.ndarray:
    h, w = mask.shape
    yy, xx = np.mgrid[0:h, 0:w]
    hatch = ((xx + yy) % spacing) == 0
    interior = binary_erosion(mask > 0.35, iterations=1)
    return (interior & hatch).astype(np.float32)


def render_drawing(
    mask: np.ndarray,
    edition: LeidenEdition | None = None,
    gaps: list[tuple[int, int, int, int]] | None = None,
    width_mm: float = 120.0,
) -> np.ndarray:
    """Black-and-white drawing with hatching depth cues."""
    h, w = mask.shape
    paper = np.ones((h, w, 3), dtype=np.float32)
    ink = np.clip(mask, 0, 1)
    hatch = _hatch_mask(mask, spacing=4)
    paper *= (1.0 - 0.94 * ink)[..., None]
    paper *= (1.0 - 0.72 * hatch)[..., None]
    if gaps:
        yy, xx = np.mgrid[0:h, 0:w]
        for x0, y0, x1, y1 in gaps:
            region = (xx >= x0) & (xx < x1) & (yy >= y0) & (yy < y1)
            diag = ((xx - yy) % 5) == 0
            paper[region] = np.minimum(paper[region], 0.92)
            paper[region & diag] = 0.08
    image = Image.fromarray(np.clip(paper * 255, 0, 255).astype(np.uint8), mode="RGB")
    draw = ImageDraw.Draw(image)
    _draw_scale(draw, w, h, width_mm)
    if edition is not None:
        font = pil_font("sans", max(14, h // 22))
        draw.text((12, 8), edition.leiden[:80], font=font, fill=(20, 18, 16))
    return np.asarray(image, dtype=np.float32) / 255.0


def _draw_scale(draw: ImageDraw.ImageDraw, w: int, h: int, width_mm: float) -> None:
    px_per_mm = w / max(width_mm, 1.0)
    bar_mm = 50.0 if width_mm >= 80 else 20.0
    bar = bar_mm * px_per_mm
    x0, y0 = 16, h - 28
    segs = 5
    for i in range(segs):
        xa = x0 + bar * i / segs
        xb = x0 + bar * (i + 1) / segs
        fill = (20, 18, 16) if i % 2 == 0 else (250, 248, 242)
        draw.rectangle((xa, y0, xb, y0 + 8), fill=fill, outline=(20, 18, 16))
    label = "5 cm" if bar_mm == 50 else "20 mm"
    draw.text((x0, y0 - 14), label, font=pil_font("sans", 12), fill=(20, 18, 16))


def drawing_svg(
    mask: np.ndarray,
    edition: LeidenEdition | None = None,
    gaps: list[tuple[int, int, int, int]] | None = None,
    width_mm: float = 120.0,
    title: str | None = None,
    description: str | None = None,
) -> str:
    h, w = mask.shape
    # Sample mask edges as short horizontal runs for a compact vector drawing.
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">',
    ]
    if title:
        parts.append(f"<title>{escape(title)}</title>")
    if description:
        parts.append(f"<desc>{escape(description)}</desc>")
    parts.extend([
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        '<g stroke="#111111" stroke-width="0.8" fill="none">',
    ])
    solid = mask > 0.4
    for y in range(0, h, 2):
        x = 0
        while x < w:
            if not solid[y, x]:
                x += 1
                continue
            x0 = x
            while x < w and solid[y, x]:
                x += 1
            parts.append(f'<line x1="{x0}" y1="{y}" x2="{x}" y2="{y}"/>')
    parts.append("</g>")
    parts.append('<g stroke="#333333" stroke-width="0.6">')
    hatch = _hatch_mask(mask, spacing=6)
    ys, xs = np.where(hatch > 0.5)
    for y, x in zip(ys[::3].tolist(), xs[::3].tolist(), strict=True):
        parts.append(f'<line x1="{x}" y1="{y}" x2="{x + 3}" y2="{y + 3}"/>')
    parts.append("</g>")
    if gaps:
        parts.append('<g stroke="#111111" stroke-width="0.7">')
        for x0, y0, x1, y1 in gaps:
            parts.append(
                f'<rect x="{x0}" y="{y0}" width="{max(1, x1 - x0)}" height="{max(1, y1 - y0)}" '
                'fill="none" stroke="#111111"/>'
            )
            for t in range(x0 - (y1 - y0), x1, 6):
                parts.append(f'<line x1="{t}" y1="{y1}" x2="{t + (y1 - y0)}" y2="{y0}"/>')
        parts.append("</g>")
    px_per_mm = w / max(width_mm, 1.0)
    bar = (50.0 if width_mm >= 80 else 20.0) * px_per_mm
    parts.append(f'<rect x="16" y="{h - 28}" width="{bar:.1f}" height="8" fill="#111111"/>')
    parts.append(
        f'<text x="16" y="{h - 32}" font-size="12" font-family="sans-serif">5 cm</text>'
    )
    if edition is not None:
        parts.append(
            f'<text x="12" y="20" font-size="14" font-family="sans-serif">{escape(edition.leiden)}</text>'
        )
    parts.append("</svg>")
    return "\n".join(parts)


def write_drawing_svg(path: str | Path, svg: str) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(svg, encoding="utf-8")
    return path


def edition_or_plain(text: str, leiden: bool) -> LeidenEdition | None:
    if leiden or any(token in text for token in ("[", "]", "<", ">", "{", "}")):
        return parse_leiden(text)
    return None
