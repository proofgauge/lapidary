"""Museum proof sheets for visual verification."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from lapidary.fonts import pil_font
from lapidary.pipeline import RenderRequest, render_still

PANELS = [
    ("cuneiform", "shulgi-bagara", "clay", "impress", "(a) Cuneiform in baked clay"),
    ("egyptian", "nebmaatre", "sandstone", "carve", "(b) Hieroglyphs in weathered sandstone"),
    ("linear_a", "ht13", "minoan_clay", "impress", "(c) Linear A in Minoan clay"),
    ("phaistos", "phaistos-side-a", "terracotta", "stamp", "(d) Phaistos Disc in terracotta"),
    ("runic", "ek-erilaz", "granite", "carve", "(e) Elder Futhark in dark granite"),
    ("greek", "greek-ink", "parchment", "ink", "(f) Greek ink on aged parchment"),
]


def _label(draw: ImageDraw.ImageDraw, xy: tuple[int, int], text: str, size: int = 22) -> None:
    font = pil_font("sans", size)
    draw.text(xy, text, font=font, fill=(32, 28, 24))


def museum_sheet(path: str | Path, panel_w: int = 720, panel_h: int = 540) -> Path:
    cols, rows = 3, 2
    pad = 28
    header = 70
    footer = 36
    sheet_w = cols * panel_w + (cols + 1) * pad
    sheet_h = header + rows * (panel_h + 54) + (rows + 1) * pad + footer
    sheet = Image.new("RGB", (sheet_w, sheet_h), (236, 230, 220))
    draw = ImageDraw.Draw(sheet)
    title_font = pil_font("serif", 32)
    draw.text((pad, 18), "Lapidary museum sheet — physically grounded inscriptions", font=title_font, fill=(28, 24, 20))
    for i, (script, preset, surface, technique, caption) in enumerate(PANELS):
        r, c = divmod(i, cols)
        result = render_still(
            RenderRequest(
                script=script,
                preset=preset,
                surface=surface,
                technique=technique,
                width=panel_w,
                height=panel_h,
                seed=20 + i,
                light_azimuth=128,
                light_elevation=22,
            )
        )
        tile = Image.fromarray(np.clip(result.rgb * 255, 0, 255).astype(np.uint8))
        x = pad + c * (panel_w + pad)
        y = header + pad + r * (panel_h + 54 + pad)
        sheet.paste(tile, (x, y))
        _label(draw, (x, y + panel_h + 8), caption, 20)
        gloss = result.gloss_en
        _label(draw, (x, y + panel_h + 30), gloss[:78], 16)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(path)
    return path


def raking_comparison(path: str | Path, width: int = 900, height: int = 680) -> Path:
    left = render_still(
        RenderRequest(
            script="egyptian",
            preset="ankh-wedja-seneb",
            surface="sandstone",
            technique="carve",
            width=width,
            height=height,
            seed=4,
            light_azimuth=200,
            light_elevation=14,
        )
    )
    right = render_still(
        RenderRequest(
            script="egyptian",
            preset="ankh-wedja-seneb",
            surface="sandstone",
            technique="carve",
            width=width,
            height=height,
            seed=4,
            light_azimuth=20,
            light_elevation=14,
        )
    )
    pad = 24
    header = 64
    sheet = Image.new("RGB", (width * 2 + pad * 3, height + header + 70), (232, 228, 220))
    draw = ImageDraw.Draw(sheet)
    draw.text(
        (pad, 16),
        "Raking light: groove shadows reverse when the lamp moves",
        font=pil_font("serif", 28),
        fill=(28, 24, 20),
    )
    sheet.paste(Image.fromarray(np.clip(left.rgb * 255, 0, 255).astype(np.uint8)), (pad, header))
    sheet.paste(
        Image.fromarray(np.clip(right.rgb * 255, 0, 255).astype(np.uint8)),
        (pad * 2 + width, header),
    )
    _label(draw, (pad, header + height + 12), "Light from the left", 22)
    _label(draw, (pad * 2 + width, header + height + 12), "Light from the right", 22)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(path)
    return path


def write_proofs(out_dir: str | Path) -> list[Path]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    return [
        museum_sheet(out / "scripts-museum-sheet.png"),
        raking_comparison(out / "raking-light-comparison.png"),
    ]
