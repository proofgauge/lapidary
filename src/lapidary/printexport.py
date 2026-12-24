"""Print-ready 300 DPI PNG and vector SVG export."""

from __future__ import annotations

from pathlib import Path
from xml.sax.saxutils import escape

import numpy as np
from PIL import Image

from lapidary.catalog import ScriptInfo, get_script
from lapidary.glyphs import glyph_svg_paths
from lapidary.perspective import save_rgb


def save_print_png(path: str | Path, rgb: np.ndarray, dpi: int = 300) -> None:
    save_rgb(str(path), rgb, dpi=dpi)
    # Pillow writes pHYs when dpi is supplied; confirm by reopening if needed.
    with Image.open(path) as image:
        image.save(path, dpi=(dpi, dpi))


def write_svg(
    path: str | Path,
    text: str,
    script: str,
    width_px: int = 1800,
    height_px: int = 1200,
    title: str | None = None,
    transliteration: str | None = None,
    gloss: str | None = None,
    description: str | None = None,
) -> None:
    info: ScriptInfo = get_script(script)
    preferred = None if info.font_key == "svg" else info.font_key
    lines = [ln for ln in text.splitlines() if ln.strip()]
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width_px}" height="{height_px}" '
        f'viewBox="0 0 {width_px} {height_px}">',
        "<rect width='100%' height='100%' fill='#f4efe4'/>",
        f"<title>{escape(title or info.name)}</title>",
    ]
    if description:
        parts.append(f"<desc>{escape(description)}</desc>")
    y = 160
    if info.font_key == "svg":
        parts.append(
            f"<text x='80' y='{y}' font-size='28' font-family='serif'>{escape(text)}</text>"
        )
    else:
        for line in lines:
            paths = glyph_svg_paths(line, preferred, size=72)
            parts.append(f"<g transform='translate(80,{y})' fill='#2a2118'>")
            for d in paths:
                parts.append(f"<path d='{d}'/>")
            parts.append("</g>")
            y += 120
    meta_y = height_px - 140
    if transliteration:
        parts.append(
            f"<text x='80' y='{meta_y}' font-size='28' font-family='serif'>"
            f"{escape(transliteration)}</text>"
        )
    if gloss:
        parts.append(
            f"<text x='80' y='{meta_y + 40}' font-size='24' font-family='serif'>"
            f"{escape(gloss)}</text>"
        )
    parts.append("</svg>")
    Path(path).write_text("\n".join(parts), encoding="utf-8")
