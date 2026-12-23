"""High-level still rendering pipeline."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from lapidary.catalog import get_script, resolve_text
from lapidary.glyphs import embolden_mask, raster_cartouche, raster_lines, raster_spiral, raster_svg_sequence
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
    "granodiorite",
    "basalt",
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
    cartouche: bool = False
    orient: str = "horizontal"
    layout: str | None = None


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
    elif request.cartouche or layout == "cartouche":
        glyph = raster_cartouche(
            text,
            request.width,
            request.height,
            preferred,
            orient=request.orient,
        )
    elif layout == "spiral" or request.layout == "spiral":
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
    mask = glyph.mask
    already_thick = request.cartouche or layout in {"spiral", "cartouche"} or request.layout == "spiral"
    if not already_thick and (info.font_key in {"egyptian", "phaistos"} or info.id in {"greek", "latin"}):
        mask = embolden_mask(mask, radius=1)
    return mask


def render_still(request: RenderRequest) -> RenderResult:
    if request.preview:
        request.width = min(request.width, 480)
        request.height = min(request.height, 360)
    if request.layout == "stele":
        from lapidary.stele import render_stele

        rgb, height, mask = render_stele(
            width=request.width,
            height=request.height,
            seed=request.seed,
            light_azimuth=request.light_azimuth,
            surface_name=request.surface or "granodiorite",
            light_elevation=request.light_elevation,
        )
        if request.background and request.quad:
            background = load_rgb(request.background)
            rgb = warp_onto(rgb, background, parse_quad(request.quad), mask=mask, technique="carve")
        return RenderResult(
            rgb=rgb,
            height=height,
            mask=mask,
            script="stele",
            surface=request.surface or "granodiorite",
            technique="carve",
            text="hieroglyphs / Greek / Latin",
            transliteration="Rosetta-style trilingual stele",
            gloss_en="Hieroglyphs, Ancient Greek, and a Latin gloss on one weathered stele.",
            gloss_ja="聖刻文字、古代ギリシア語、ラテン語訳を一つの風化した石碑に重ねる。",
        )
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
        rgb = warp_onto(
            rgb,
            background,
            parse_quad(request.quad),
            mask=mask,
            technique=technique,
        )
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
