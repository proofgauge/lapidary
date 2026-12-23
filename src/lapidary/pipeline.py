"""High-level still rendering pipeline."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from lapidary.catalog import get_script, resolve_text
from lapidary.glyphs import raster_lines, raster_spiral, raster_svg_sequence
from lapidary.inscribe import render_inscribed
from lapidary.materials import make_surface
from lapidary.perspective import load_rgb, parse_quad, warp_onto

TECHNIQUES = {"carve", "impress", "stamp", "ink"}
SURFACES = {
    "sandstone",
    "limestone",
    "marble",
    "granite",
    "clay",
    "minoan_clay",
    "terracotta",
    "papyrus",
    "parchment",
    "notebook",
    "wood",
    "steatite",
}


@dataclass
class RenderRequest:
    script: str
    preset: str | None = None
    text: str | None = None
    surface: str | None = None
    technique: str | None = None
    width: int = 960
    height: int = 720
    seed: int = 11
    light_azimuth: float = 140.0
    light_elevation: float = 26.0
    background: str | None = None
    quad: str | None = None
    preview: bool = False


@dataclass
class RenderResult:
    rgb: np.ndarray
    height: np.ndarray
    mask: np.ndarray
    script: str
    surface: str
    technique: str
    text: str
    transliteration: str
    gloss_en: str
    gloss_ja: str


def _choose(request: RenderRequest):
    info, preset, text = resolve_text(request.script, request.preset, request.text)
    technique = request.technique or (
        preset.technique if preset and preset.technique != "auto" else info.default_technique
    )
    surface = request.surface or (
        preset.surface if preset and preset.surface != "auto" else info.default_surface
    )
    if technique not in TECHNIQUES:
        raise ValueError(f"Unknown technique {technique!r}")
    if surface not in SURFACES:
        raise ValueError(f"Unknown surface {surface!r}")
    return info, preset, text, technique, surface


def build_mask(request: RenderRequest, text: str, info, preset) -> np.ndarray:
    preferred = None if info.font_key == "svg" else info.font_key
    direction = preset.direction if preset else "ltr"
    layout = preset.layout if preset else "lines"
    if info.font_key == "svg":
        glyph = raster_svg_sequence(text, request.width, request.height, info.id, direction=direction)
    elif layout == "spiral":
        glyph = raster_spiral(text, request.width, request.height, preferred)
    else:
        cartouche = "𓍹" in text or "𓍺" in text
        glyph = raster_lines(
            text,
            request.width,
            request.height,
            preferred,
            direction=direction,
            cartouche=cartouche,
        )
    return glyph.mask


def render_still(request: RenderRequest) -> RenderResult:
    if request.preview:
        request.width = min(request.width, 480)
        request.height = min(request.height, 360)
    info, preset, text, technique, surface_name = _choose(request)
    surface = make_surface(surface_name, request.width, request.height, seed=request.seed)
    mask = build_mask(request, text, info, preset)
    rgb, height = render_inscribed(
        surface,
        mask,
        technique,
        light_azimuth_deg=request.light_azimuth,
        light_elevation_deg=request.light_elevation,
    )
    if request.background and request.quad:
        background = load_rgb(request.background)
        rgb = warp_onto(rgb, background, parse_quad(request.quad))
    return RenderResult(
        rgb=rgb,
        height=height,
        mask=mask,
        script=info.id,
        surface=surface_name,
        technique=technique,
        text=text,
        transliteration=preset.transliteration if preset else "",
        gloss_en=preset.gloss_en if preset else "",
        gloss_ja=preset.gloss_ja if preset else "",
    )


def default_request_for(script: str) -> RenderRequest:
    get_script(script)
    return RenderRequest(script=script)
