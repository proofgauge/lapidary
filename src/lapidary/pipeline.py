"""High-level still rendering pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from lapidary.catalog import canonical_script, get_script, resolve_text
from lapidary.epigraphy import draw_publication_scale, draw_scale_bar, render_rubbing, render_squeeze
from lapidary.glyphs import (
    embolden_mask,
    raster_boustrophedon,
    raster_cartouche,
    raster_lines,
    raster_ogham_stem,
    raster_spiral,
    raster_svg_sequence,
    raster_vertical,
)
from lapidary.greek_uncial import raster_greek_uncial
from lapidary.hebrew_hand import raster_qumran_hebrew
from lapidary.inscribe import render_inscribed
from lapidary.leiden import (
    LeidenEdition,
    LeidenSegment,
    apply_lacunae,
    display_edition,
    parse_leiden,
    raster_leiden,
)
from lapidary.materials import make_surface
from lapidary.orthography import apply_orthography, default_period, is_greek_uncial_period
from lapidary.perspective import load_rgb, parse_quad, warp_onto
from lapidary.transliterate import needs_transliteration, transliterate
from lapidary.vector_scripts import raster_oracle_bone, raster_paleo_hebrew
from lapidary.weathering import PIGMENTS, apply_pigment, apply_weathering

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
    "bone",
    "steatite",
    "granodiorite",
    "basalt",
    "qumran-scroll",
    "qumran_scroll",
    "dead-sea-parchment",
    "bronze",
}
DISPLAY_SURFACES = {"rubbing", "squeeze", "drawing"}
DIRECTIONS = {"ltr", "rtl", "vertical", "boustrophedon"}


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
    transliterate: bool = False
    decorative_cipher: bool = False
    leiden: bool = False
    direction: str | None = None
    scale_bar: bool = False
    width_mm: float = 120.0
    pigment: str = "none"
    pigment_wear: float = 0.35
    cracks: float = 0.0
    chips: float = 0.0
    lichen: float = 0.0
    water_streaks: float = 0.0
    period: str | None = None
    vocalization: str | None = None
    scriptio_continua: bool = False
    scale_bar_mm: float | None = None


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
    leiden: str = ""
    direction: str = "ltr"
    display: str = ""
    mapping: list[dict[str, str]] = field(default_factory=list)
    gaps: list[tuple[int, int, int, int]] = field(default_factory=list)
    glyph_boxes: list[tuple[int, int, int, int]] = field(default_factory=list)
    align: str = "center"
    period: str = ""
    text_origin: str = "unknown"
    content_preset_id: str = ""
    style_preset_id: str = ""
    title: str = ""
    source: str = ""
    source_notes: str = ""
    text_conversion: str = ""
    leiden_edition: LeidenEdition | None = None

    @property
    def source_description(self) -> str:
        """Describe the rendered text's origin without authenticating a historical reading."""
        if self.text_origin == "catalog":
            parts = [
                f"Text derived from catalog preset {self.content_preset_id}.",
                "Generated reconstruction, not a verified facsimile.",
            ]
            if self.source:
                parts.append(f"Catalog source: {self.source}")
            if self.source_notes:
                parts.append(f"Catalog notes: {self.source_notes}")
            parts.append("Catalog attribution and readings are not independently verified.")
            return " ".join(parts)
        if self.text_origin in {"user-supplied", "catalog-derived"}:
            if self.text_origin == "catalog-derived":
                parts = [
                    f"Generated text converted from catalog preset {self.content_preset_id}.",
                    "The catalog reading, reference and translation do not attest the converted output.",
                ]
            else:
                parts = ["User-supplied inscription text. Historical source unverified."]
                if self.style_preset_id:
                    parts.append(f"Preset {self.style_preset_id} supplies rendering defaults only.")
            if self.text_conversion == "decorative-cipher":
                parts.append("Non-historical decorative cipher; the script remains undeciphered.")
            elif self.text_conversion == "phonetic":
                parts.append("Generated phonetic transliteration, not an authenticated ancient reading.")
            parts.append("Generated rendering, not a verified facsimile.")
            return " ".join(parts)
        if self.text_origin == "procedural":
            return "Built-in illustrative composite. Generated reconstruction, not a verified facsimile."
        return "Inscription text origin unknown. Historical source unverified."


def _looks_like_leiden(text: str) -> bool:
    return any(token in text for token in ("[", "]", "...", "…", "⟨", "⟩", "<", ">", "{", "}"))


def _has_leiden_abbreviation(text: str) -> bool:
    # Use the actual parser's abbreviation nodes; nested syntax is not supported.
    if "(" not in text or ")" not in text:
        return False
    return any(
        seg.kind == "abbreviation" and seg.text.strip() and "(" not in seg.text and ")" not in seg.text
        for seg in parse_leiden(text).segments
    )


def resolve_direction(request: RenderRequest, info, preset) -> str:
    if request.direction:
        if request.direction not in DIRECTIONS:
            raise ValueError(f"Unknown direction {request.direction!r}")
        return request.direction
    if preset and preset.direction:
        return preset.direction
    return info.default_direction or "ltr"


def _choose(request: RenderRequest):
    request.script = canonical_script(request.script)
    info, preset, text = resolve_text(request.script, request.preset, request.text)
    technique = request.technique or (
        preset.technique if preset and preset.technique != "auto" else info.default_technique
    )
    requested = request.surface
    display = requested if requested in DISPLAY_SURFACES else ""
    surface = None if display else requested
    surface = surface or (
        preset.surface if preset and preset.surface != "auto" else info.default_surface
    )
    if technique not in TECHNIQUES:
        raise ValueError(f"Unknown technique {technique!r}")
    if surface in {"qumran_scroll", "dead-sea-parchment"}:
        surface = "qumran-scroll"
    if surface not in SURFACES:
        raise ValueError(f"Unknown surface {surface!r}")
    if request.pigment not in PIGMENTS:
        raise ValueError(f"Unknown pigment {request.pigment!r}")
    return info, preset, text, technique, surface, display


def _resolve_period(request: RenderRequest, info, preset) -> str:
    if request.period:
        return request.period
    if preset and getattr(preset, "period", ""):
        return preset.period
    return default_period(info.id)


def _prepare_text_with_provenance(
    request: RenderRequest, info, preset, text: str
) -> tuple[str, str, str, list[dict[str, str]], object, str]:
    """Return render text, transliteration, Leiden source, mapping, edition and conversion kind."""
    effective_period = _resolve_period(request, info, preset)
    raw_text = text

    def normalize(value: str) -> str:
        return apply_orthography(
            info.id,
            value,
            period=effective_period,
            vocalization=request.vocalization,
            scriptio_continua=request.scriptio_continua,
        )

    # Greek uncial / Greek or Latin scriptio continua can remove Leiden syntax.
    # Normalize the typed content, not the markup. Other scripts (notably Hebrew
    # with word-final forms) retain their existing whole-string normalization.
    protect = info.id in {"greek", "latin"} and (
        request.scriptio_continua or (info.id == "greek" and is_greek_uncial_period(effective_period))
    )
    raw_leiden_on = request.leiden or _looks_like_leiden(raw_text) or (
        protect and ("\u0323" in raw_text or _has_leiden_abbreviation(raw_text))
    )
    # Complete precomposed dot-below letters can be ordinary transliteration.
    # Recognize their editorial meaning only on explicit Latin/Greek Leiden input.
    canonical_underdots = request.leiden and info.id in {"greek", "latin"}
    if protect and raw_leiden_on:
        original = parse_leiden(raw_text, canonical_underdots=canonical_underdots)
        edition = display_edition(
            raw_text, [LeidenSegment(seg.kind, normalize(seg.text)) for seg in original.segments]
        )
    else:
        text = normalize(raw_text)
        leiden_on = request.leiden or _looks_like_leiden(text)
        edition = parse_leiden(text, canonical_underdots=canonical_underdots) if leiden_on else None
        if edition is not None:
            # Keep the unmodified input while retaining the existing display markup.
            edition.source = raw_text
    working = edition.plain if edition else text
    # A preset may supply rendering defaults without supplying the inscription text.
    translit = preset.transliteration if preset and request.text is None else ""
    mapping: list[dict[str, str]] = []
    conversion = ""
    should_transliterate = info.id != "latin" and (
        request.transliterate
        or request.decorative_cipher
        or (request.text is not None and needs_transliteration(info.id, working))
    )
    if should_transliterate:
        if edition:
            rebuilt: list[LeidenSegment] = []
            translit_parts: list[str] = []
            cipher_label = ""
            for seg in edition.segments:
                if seg.kind == "lost" or not seg.text.strip():
                    rebuilt.append(seg)
                    if seg.kind not in {"lost", "erased"}:
                        translit_parts.append(seg.text)
                    continue
                # Transliteration strips exterior whitespace. Restore it to keep
                # rendered word/line boundaries across separate editorial segments.
                leading = seg.text[: len(seg.text) - len(seg.text.lstrip())]
                trailing = seg.text[len(seg.text.rstrip()) :]
                converted = transliterate(
                    info.id, seg.text.strip(), decorative_cipher=request.decorative_cipher
                )
                conversion = "phonetic" if converted.historical else "decorative-cipher"
                rebuilt.append(LeidenSegment(seg.kind, leading + converted.glyphs + trailing))
                mapping.extend(
                    {"source": m.source, "phonetic": m.phonetic, "glyph": m.glyph, "note": m.note}
                    for m in converted.mappings
                )
                if seg.kind != "erased":
                    translit_parts.append(leading + converted.normalized + trailing)
                if not converted.historical:
                    cipher_label = converted.label
            edition = display_edition(edition.source, rebuilt)
            working = edition.plain
            translit = cipher_label or "".join(translit_parts).strip()
        else:
            converted = transliterate(info.id, working, decorative_cipher=request.decorative_cipher)
            conversion = "phonetic" if converted.historical else "decorative-cipher"
            working = converted.glyphs
            translit = converted.normalized
            mapping = [
                {"source": m.source, "phonetic": m.phonetic, "glyph": m.glyph, "note": m.note}
                for m in converted.mappings
            ]
            if not converted.historical:
                translit = converted.label
    # Public raw input remains distinct from the typed display edition.
    leiden_src = edition.source if edition else ""
    return working, translit, leiden_src, mapping, edition, conversion


def _prepare_text(
    request: RenderRequest, info, preset, text: str
) -> tuple[str, str, str, list[dict[str, str]], object]:
    """Keep the existing text-preparation interface used by the video renderer."""
    working, translit, leiden_src, mapping, edition, _conversion = _prepare_text_with_provenance(
        request, info, preset, text
    )
    return working, translit, leiden_src, mapping, edition


def build_layout(request: RenderRequest, text: str, info, preset, direction: str, edition=None):
    preferred = None if info.font_key in {"svg", "paleo", "oracle"} else info.font_key
    layout = preset.layout if preset else "lines"
    gaps: list[tuple[int, int, int, int]] = []
    if edition is not None:
        glyph, gaps = raster_leiden(
            edition,
            request.width,
            request.height,
            preferred,
            direction="rtl" if direction == "rtl" else "ltr",
        )
    elif info.id == "qumran-hebrew":
        effective_period = _resolve_period(request, info, preset)
        glyph = raster_qumran_hebrew(
            text,
            request.width,
            request.height,
            preferred or "hebrew_serif",
            seed=request.seed,
            period=effective_period,
        )
    elif info.id == "greek" and is_greek_uncial_period(_resolve_period(request, info, preset)):
        glyph = raster_greek_uncial(text, request.width, request.height, seed=request.seed)
    elif info.id == "paleo-hebrew":
        glyph = raster_paleo_hebrew(text, request.width, request.height)
    elif info.id == "oracle-bone":
        glyph = raster_oracle_bone(text, request.width, request.height)
    elif info.font_key == "svg":
        glyph = raster_svg_sequence(text, request.width, request.height, info.id, direction=direction)
    elif request.cartouche or layout == "cartouche":
        glyph = raster_cartouche(
            text,
            request.width,
            request.height,
            preferred,
            orient="vertical" if direction == "vertical" or request.orient == "vertical" else request.orient,
        )
    elif layout == "spiral" or request.layout == "spiral":
        glyph = raster_spiral(text, request.width, request.height, preferred)
    elif direction == "vertical" and info.id == "ogham":
        glyph = raster_ogham_stem(text, request.width, request.height, preferred)
    elif direction == "vertical":
        glyph = raster_vertical(
            text,
            request.width,
            request.height,
            preferred,
            columns_rtl=info.id in {"egyptian", "oracle-bone"} or info.default_direction in {"rtl", "vertical"},
            upward=info.id == "ogham",
        )
    elif direction == "boustrophedon":
        start_rtl = info.default_direction == "rtl" or info.id == "anatolian"
        glyph = raster_boustrophedon(
            text,
            request.width,
            request.height,
            preferred,
            script=info.id,
            start_rtl=start_rtl,
        )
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
    is_greek_uncial_ink = (
        info.id == "greek"
        and is_greek_uncial_period(_resolve_period(request, info, preset))
        and (request.technique == "ink" or (preset is not None and preset.technique == "ink"))
    )
    if (
        not already_thick
        and not is_greek_uncial_ink
        and (info.font_key in {"egyptian", "phaistos"} or info.id in {"greek", "latin"})
    ):
        mask = embolden_mask(mask, radius=1)
    if info.id in {"old_persian", "geez"}:
        mask = embolden_mask(mask, radius=1)
    return mask, gaps, glyph


def build_mask(request: RenderRequest, text: str, info, preset) -> np.ndarray:
    direction = resolve_direction(request, info, preset)
    mask, _gaps, _glyph = build_layout(request, text, info, preset, direction)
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
        if request.scale_bar:
            rgb = draw_scale_bar(rgb, request.width_mm)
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
            text_origin="procedural",
            title="Rosetta-style trilingual stele",
        )
    info, preset, text, technique, surface_name, display = _choose(request)
    input_preset = preset if request.text is None else None
    text, translit, leiden_src, mapping, edition, conversion = _prepare_text_with_provenance(
        request, info, preset, text
    )
    content_preset = input_preset if not conversion else None
    text_origin = "catalog" if content_preset else "catalog-derived" if input_preset else "user-supplied"
    direction = resolve_direction(request, info, preset)
    surface = make_surface(surface_name, request.width, request.height, seed=request.seed)
    mask, gaps, glyph = build_layout(request, text, info, preset, direction, edition=edition)
    if info.id in {"qumran-hebrew", "paleo-hebrew"} and surface.kind == "paper":
        mask = _carbon_flake(mask, request.seed)
    rgb, height = render_inscribed(
        surface,
        mask,
        technique,
        light_azimuth_deg=request.light_azimuth,
        light_elevation_deg=request.light_elevation,
    )
    if gaps:
        rgb, height = apply_lacunae(rgb, height, gaps, seed=request.seed, clay=surface.kind == "clay")
    if display == "drawing":
        from lapidary.drawing import render_drawing

        rgb = render_drawing(mask, edition=edition, gaps=gaps, width_mm=request.width_mm)
    else:
        rgb = apply_pigment(
            rgb,
            height,
            mask,
            pigment=request.pigment,
            wear=request.pigment_wear,
            seed=request.seed,
        )
        rgb, height = apply_weathering(
            rgb,
            height,
            cracks_amt=request.cracks,
            chips_amt=request.chips,
            lichen_amt=request.lichen,
            streaks_amt=request.water_streaks,
            seed=request.seed,
        )
        if display == "rubbing":
            rgb = render_rubbing(height, seed=request.seed)
        elif display == "squeeze":
            rgb = render_squeeze(height, seed=request.seed)
    if request.scale_bar_mm:
        rgb = draw_publication_scale(rgb, request.scale_bar_mm)
    elif request.scale_bar and display != "drawing":
        rgb = draw_scale_bar(rgb, request.width_mm)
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
        transliteration=translit,
        gloss_en=content_preset.gloss_en if content_preset else "",
        gloss_ja=content_preset.gloss_ja if content_preset else "",
        leiden=leiden_src,
        direction=direction,
        display=display,
        mapping=mapping,
        gaps=gaps,
        glyph_boxes=list(glyph.glyph_boxes or []),
        align=glyph.align,
        period=_resolve_period(request, info, preset),
        text_origin=text_origin,
        content_preset_id=input_preset.id if input_preset else "",
        style_preset_id=preset.id if preset else "",
        title=content_preset.title if content_preset else f"{info.name} inscription",
        source=content_preset.source if content_preset else "",
        source_notes=content_preset.notes if content_preset else "",
        text_conversion=conversion,
        leiden_edition=edition,
    )


def _carbon_flake(mask: np.ndarray, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed + 41)
    flake = rng.random(mask.shape) > 0.997
    pooled = np.clip(mask * (1.02 + 0.06 * (mask > 0.55)), 0, 1)
    pooled[flake & (mask > 0.45)] *= 0.72
    return pooled.astype(np.float32)


def default_request_for(script: str) -> RenderRequest:
    get_script(script)
    return RenderRequest(script=canonical_script(script))
