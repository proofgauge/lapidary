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


def _notebook_composite(width: int, height: int) -> np.ndarray:
    from lapidary.materials import make_surface
    from lapidary.perspective import warp_onto

    page = make_surface("notebook", width, height, seed=3)
    background = np.clip(page.albedo * 0.92, 0, 1)
    ink = render_still(
        RenderRequest(
            script="greek",
            preset="greek-ink",
            surface="notebook",
            technique="ink",
            width=int(width * 0.72),
            height=int(height * 0.62),
            seed=8,
        )
    )
    quad = np.array(
        [
            [width * 0.30, height * 0.20],
            [width * 0.78, height * 0.14],
            [width * 0.94, height * 0.80],
            [width * 0.12, height * 0.90],
        ],
        dtype=np.float64,
    )
    return warp_onto(ink.rgb, background, quad, mask=ink.mask, technique="ink")


def pinnacle_sheet(path: str | Path, panel_w: int = 760, panel_h: int = 560) -> Path:
    panels: list[tuple[str, np.ndarray]] = []
    phaistos = render_still(
        RenderRequest(
            script="phaistos",
            preset="phaistos-side-a",
            width=panel_w,
            height=panel_h,
            seed=5,
            light_azimuth=132,
            light_elevation=20,
        )
    )
    panels.append(("(a) Spiral Phaistos Disc, terracotta medallion", phaistos.rgb))
    cartouche = render_still(
        RenderRequest(
            script="egyptian",
            text="𓇳𓎟𓁦",
            surface="sandstone",
            technique="carve",
            cartouche=True,
            orient="horizontal",
            width=panel_w,
            height=panel_h,
            seed=6,
            light_azimuth=150,
            light_elevation=18,
        )
    )
    panels.append(("(b) Royal cartouche of Nebmaatre on sandstone", cartouche.rgb))
    stele = render_still(
        RenderRequest(
            script="egyptian",
            layout="stele",
            width=panel_w,
            height=panel_h,
            seed=9,
            light_azimuth=140,
        )
    )
    panels.append(("(c) Rosetta-style trilingual granodiorite stele", stele.rgb))
    panels.append(("(d) Notebook ink seated by perspective quad", _notebook_composite(panel_w, panel_h)))

    cols, rows = 2, 2
    pad = 28
    header = 68
    sheet = Image.new(
        "RGB",
        (cols * panel_w + (cols + 1) * pad, header + rows * (panel_h + 48) + (rows + 1) * pad),
        (236, 230, 220),
    )
    draw = ImageDraw.Draw(sheet)
    draw.text((pad, 16), "Lapidary v2 — museum layouts", font=pil_font("serif", 30), fill=(28, 24, 20))
    for i, (caption, rgb) in enumerate(panels):
        r, c = divmod(i, cols)
        tile = Image.fromarray(np.clip(rgb * 255, 0, 255).astype(np.uint8)).resize((panel_w, panel_h))
        x = pad + c * (panel_w + pad)
        y = header + pad + r * (panel_h + 48 + pad)
        sheet.paste(tile, (x, y))
        _label(draw, (x, y + panel_h + 10), caption, 20)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(path)
    return path


def stl_preview_sheet(path: str | Path) -> Path:
    from lapidary.preview3d import render_mesh_preview
    from lapidary.shapes import cylinder_seal_mesh, disc_mesh, plaque_mesh

    plaque = render_still(
        RenderRequest(script="cuneiform", preset="lugal-dingir", width=280, height=200, seed=2)
    )
    disc = render_still(
        RenderRequest(script="phaistos", preset="phaistos-side-a", width=520, height=520, seed=3)
    )
    seal = render_still(
        RenderRequest(script="cuneiform", preset="shulgi-bagara", width=420, height=220, seed=4)
    )
    meshes = [
        ("Plaque tablet", plaque_mesh(plaque.height, mesh_cols=96, mesh_rows=72, hanging_hole=True), 36.0, 32.0),
        ("Phaistos disc", disc_mesh(disc.height, rings=72, sectors=140, depth_mm=2.1), 24.0, 52.0),
        ("Cylinder seal", cylinder_seal_mesh(seal.height, segments=110, rows=48, depth_mm=1.35), 22.0, 68.0),
    ]
    tile_w, tile_h = 460, 340
    pad = 24
    sheet = Image.new("RGB", (3 * tile_w + 4 * pad, tile_h + 110), (236, 230, 220))
    draw = ImageDraw.Draw(sheet)
    draw.text((pad, 14), "Lapidary v2 — watertight STL previews", font=pil_font("serif", 28), fill=(28, 24, 20))
    for i, (caption, mesh, yaw, pitch) in enumerate(meshes):
        preview = render_mesh_preview(mesh, tile_w, tile_h, yaw_deg=yaw, pitch_deg=pitch)
        tile = Image.fromarray(np.clip(preview * 255, 0, 255).astype(np.uint8))
        x = pad + i * (tile_w + pad)
        sheet.paste(tile, (x, 58))
        _label(draw, (x, 58 + tile_h + 8), caption, 20)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(path)
    return path


def _tile(rgb: np.ndarray, width: int, height: int) -> Image.Image:
    return Image.fromarray(np.clip(rgb * 255, 0, 255).astype(np.uint8)).resize((width, height))


def archaeology_sheet(path: str | Path) -> Path:
    """v3 proof: Leiden, RTI, new scripts, transliteration, rubbing, and reading direction."""
    from lapidary.rti import RTI_AZIMUTHS, normal_map, render_rti_views

    pad = 22
    header = 64
    tile_w, tile_h = 360, 260
    sheet_w = 4 * tile_w + 5 * pad
    sheet_h = header + 4 * (tile_h + 46) + 5 * pad
    sheet = Image.new("RGB", (sheet_w, sheet_h), (236, 230, 220))
    draw = ImageDraw.Draw(sheet)
    draw.text(
        (pad, 16),
        "Lapidary v3 — archaeologist and epigrapher edition",
        font=pil_font("serif", 28),
        fill=(28, 24, 20),
    )

    panels: list[tuple[str, np.ndarray]] = []
    leiden = render_still(
        RenderRequest(
            script="latin",
            text="SENATVS [...] POPVLVSQVE",
            leiden=True,
            scale_bar=True,
            width_mm=120,
            width=tile_w * 2,
            height=tile_h * 2,
            seed=3,
            light_azimuth=136,
            light_elevation=18,
        )
    )
    panels.append(("(a) Leiden lacuna and 5 cm scale bar", leiden.rgb))

    rti_req = RenderRequest(
        script="latin",
        text="SPQR",
        width=280,
        height=200,
        seed=4,
        light_elevation=14,
    )
    views = render_rti_views(rti_req, elevation=14.0)
    rti_canvas = Image.new("RGB", (tile_w, tile_h), (40, 36, 32))
    cell_w, cell_h = tile_w // 4, tile_h // 2
    for i, name in enumerate(RTI_AZIMUTHS):
        r, c = divmod(i, 4)
        view = Image.fromarray(np.clip(views[name].rgb * 255, 0, 255).astype(np.uint8))
        # Crop the carved centre so each azimuth stays legible on the sheet.
        cw, ch = view.size
        crop = view.crop((cw // 6, ch // 5, cw - cw // 6, ch - ch // 5)).resize((cell_w, cell_h))
        rti_canvas.paste(crop, (c * cell_w, r * cell_h))
    panels.append(("(b) RTI raking light, eight azimuths", np.asarray(rti_canvas, dtype=np.float32) / 255.0))
    panels.append(("(b) Tangent-space normal map", normal_map(views["N"].height)))

    ogham = render_still(
        RenderRequest(script="ogham", preset="maqqi-mucoi", width=tile_w, height=tile_h, seed=5, light_azimuth=150)
    )
    panels.append(("(c) Ogham on a granite standing stone", ogham.rgb))
    ugaritic = render_still(
        RenderRequest(script="ugaritic", preset="baal-ugart", width=tile_w, height=tile_h, seed=6)
    )
    panels.append(("(c) Ugaritic alphabetic cuneiform in clay", ugaritic.rgb))
    gothic = render_still(
        RenderRequest(script="gothic", preset="atta-unsar", width=tile_w, height=tile_h, seed=7)
    )
    panels.append(("(c) Gothic ink on parchment", gothic.rgb))
    coptic = render_still(
        RenderRequest(script="coptic", preset="penjoeis", width=tile_w, height=tile_h, seed=8)
    )
    panels.append(("(c) Coptic ink on papyrus", coptic.rgb))
    turkic = render_still(
        RenderRequest(script="old_turkic", preset="turk-budun", width=tile_w, height=tile_h, seed=9, light_azimuth=148)
    )
    panels.append(("(c) Old Turkic on granite, right to left", turkic.rgb))

    cartouche = render_still(
        RenderRequest(
            script="egyptian",
            text="CLEOPATRA",
            transliterate=True,
            cartouche=True,
            width=tile_w,
            height=tile_h,
            seed=10,
            light_azimuth=142,
        )
    )
    panels.append(("(d) Transliterated Cleopatra cartouche", cartouche.rgb))
    runes = render_still(
        RenderRequest(
            script="runic",
            text="LAPIDARY",
            transliterate=True,
            width=tile_w,
            height=tile_h,
            seed=11,
            light_azimuth=150,
        )
    )
    panels.append(("(d) Elder Futhark from the name Lapidary", runes.rgb))

    rubbing = render_still(
        RenderRequest(
            script="latin",
            preset="spqr",
            surface="rubbing",
            width=tile_w,
            height=tile_h,
            seed=12,
        )
    )
    panels.append(("Ink rubbing on mulberry paper", rubbing.rgb))
    squeeze = render_still(
        RenderRequest(
            script="latin",
            preset="spqr",
            surface="squeeze",
            width=tile_w,
            height=tile_h,
            seed=12,
        )
    )
    panels.append(("Wet-paper epigraphic squeeze", squeeze.rgb))
    bous = render_still(
        RenderRequest(
            script="greek",
            preset="bous-greek",
            direction="boustrophedon",
            width=tile_w,
            height=tile_h,
            seed=13,
            light_azimuth=140,
        )
    )
    panels.append(("Boustrophedon archaic Greek", bous.rgb))
    vertical = render_still(
        RenderRequest(
            script="egyptian",
            text="𓋹𓍑𓋴𓄤𓌷",
            direction="vertical",
            width=tile_w,
            height=tile_h,
            seed=14,
        )
    )
    panels.append(("Egyptian vertical columns", vertical.rgb))

    cols = 4
    for i, (caption, rgb) in enumerate(panels):
        r, c = divmod(i, cols)
        x = pad + c * (tile_w + pad)
        y = header + pad + r * (tile_h + 46 + pad)
        sheet.paste(_tile(rgb, tile_w, tile_h), (x, y))
        _label(draw, (x, y + tile_h + 8), caption, 16)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(path)
    return path


def _relight_preview(
    albedo: np.ndarray, height: np.ndarray, azimuth: float = 0.9, elevation: float = 22.0
) -> np.ndarray:
    from lapidary.rti import normal_map

    normals = normal_map(height) * 2.0 - 1.0
    el = np.deg2rad(elevation)
    light = np.array([np.cos(el) * np.cos(azimuth), np.cos(el) * np.sin(azimuth), np.sin(el)], dtype=np.float32)
    ndotl = np.clip((normals * light).sum(axis=2), 0, 1)
    half = light + np.array([0.0, 0.0, 1.0], dtype=np.float32)
    half /= max(float(np.linalg.norm(half)), 1e-6)
    spec = np.clip((normals * half).sum(axis=2), 0, 1) ** 28 * 0.45
    lit = albedo * (0.18 + 0.82 * ndotl)[..., None] + spec[..., None]
    return np.clip(lit, 0, 1).astype(np.float32)


def _trace_preview(mask: np.ndarray) -> np.ndarray:
    paper = np.ones((*mask.shape, 3), dtype=np.float32) * np.array([0.97, 0.95, 0.92], dtype=np.float32)
    ink = np.clip(mask, 0, 1)
    paper *= (1.0 - 0.9 * ink)[..., None]
    return paper


def pinnacle_v4_sheet(path: str | Path) -> Path:
    """v4 proof: polychromy, analysis, new scripts, academic drawing, 3D, and RTI."""
    from tempfile import TemporaryDirectory

    from lapidary.analyze import analyze_photo
    from lapidary.drawing import render_drawing
    from lapidary.leiden import parse_leiden
    from lapidary.perspective import save_rgb
    from lapidary.preview3d import render_mesh_preview
    from lapidary.shapes import cushion_tablet_mesh, obelisk_mesh

    pad = 20
    header = 62
    tile_w, tile_h = 300, 220
    cols = 4
    rows = 6
    sheet = Image.new(
        "RGB",
        (cols * tile_w + (cols + 1) * pad, header + rows * (tile_h + 42) + (rows + 1) * pad),
        (236, 230, 220),
    )
    draw = ImageDraw.Draw(sheet)
    draw.text(
        (pad, 16),
        "Lapidary v4 — museum and academic pinnacle edition",
        font=pil_font("serif", 28),
        fill=(28, 24, 20),
    )
    panels: list[tuple[str, np.ndarray]] = []

    pigments = [
        ("(a) Cinnabar in carved grooves", "cinnabar", 0.25, 0.0, 0.0, 0.0, 0.0),
        ("(a) Egyptian blue with lichen", "egyptian-blue", 0.3, 0.0, 0.0, 0.55, 0.0),
        ("(a) Gold leaf, worn raised stone", "gold-leaf", 0.55, 0.2, 0.25, 0.0, 0.0),
        ("(a) Ochre, cracks, chips, runoff", "ochre", 0.4, 0.55, 0.5, 0.25, 0.6),
    ]
    for i, (caption, pigment, wear, cracks, chips, lichen, streaks) in enumerate(pigments):
        result = render_still(
            RenderRequest(
                script="latin",
                preset="spqr",
                width=tile_w,
                height=tile_h,
                seed=20 + i,
                light_azimuth=138,
                light_elevation=18,
                pigment=pigment,
                pigment_wear=wear,
                cracks=min(1.0, cracks + 0.15) if cracks else 0.0,
                chips=min(1.0, chips + 0.15) if chips else 0.0,
                lichen=min(1.0, lichen + 0.25) if lichen else 0.0,
                water_streaks=min(1.0, streaks + 0.15) if streaks else 0.0,
            )
        )
        panels.append((caption, result.rgb))

    photo_src = render_still(
        RenderRequest(script="greek", preset="gnothi-seauton", width=tile_w, height=tile_h, seed=8, light_azimuth=150)
    )
    degraded = np.clip(photo_src.rgb * 0.55 + 0.18, 0, 1)
    noise = np.random.default_rng(4).normal(0, 0.04, degraded.shape).astype(np.float32)
    degraded = np.clip(degraded + noise, 0, 1)
    panels.append(("(b) Analyze: degraded inscription photo", degraded))
    with TemporaryDirectory() as tmp:
        src = Path(tmp) / "photo.png"
        save_rgb(str(src), degraded)
        meta = analyze_photo(src, width_mm=120.0)
        enhanced = np.repeat(meta["enhanced"][..., None], 3, axis=2)
        panels.append(("(b) Analyze: CLAHE and top-hat enhancement", enhanced))
        panels.append(("(b) Analyze: epigraphic SVG tracing", _trace_preview(meta["mask"])))
        boxed = enhanced.copy()
        for box in meta["lines"]:
            y0, y1 = box["y0"], max(box["y0"] + 1, box["y1"] - 1)
            x0, x1 = box["x0"], max(box["x0"] + 1, box["x1"] - 1)
            boxed[y0 : y0 + 2, x0:x1] = (0.72, 0.16, 0.12)
            boxed[y1 - 1 : y1 + 1, x0:x1] = (0.72, 0.16, 0.12)
            boxed[y0:y1, x0 : x0 + 2] = (0.72, 0.16, 0.12)
            boxed[y0:y1, x1 - 1 : x1 + 1] = (0.72, 0.16, 0.12)
        panels.append(("(b) Analyze: contrast and line boxes", boxed))

    scripts = [
        ("(c) Linear B palace syllabary", "linear_b", "potnia-athana"),
        ("(c) Old Persian cuneiform", "old_persian", "darius-king"),
        ("(c) Ashokan Brahmi", "brahmi", "devanampiya"),
        ("(c) Kharoshthi of the northwest", "kharoshthi", "kharoshthi-ashoka"),
        ("(c) Imperial Aramaic", "aramaic", "aramaic-peace"),
        ("(c) Cypriot syllabary", "cypriot", "pasileuse"),
        ("(c) Lycian tomb formula", "lycian", "lycian-ebe"),
        ("(c) Avestan Ashem Vohu", "avestan", "avestan-ashem"),
    ]
    for i, (caption, script, preset) in enumerate(scripts):
        result = render_still(
            RenderRequest(script=script, preset=preset, width=tile_w, height=tile_h, seed=30 + i, light_azimuth=142)
        )
        panels.append((caption, result.rgb))

    edition = parse_leiden("SPQR [REX]\n[[LEX]] <PAX> [---]")
    drawing = render_still(
        RenderRequest(
            script="latin",
            text=edition.source,
            leiden=True,
            surface="drawing",
            width=tile_w,
            height=tile_h,
            seed=4,
            width_mm=120,
        )
    )
    panels.append(("(d) Academic drawing, hatching, Leiden+ lacunae", drawing.rgb))
    plain_draw = render_drawing(drawing.mask, edition=edition, gaps=drawing.gaps, width_mm=120)
    panels.append(("(d) Metric scale bar and editorial marks", plain_draw))

    tablet = render_still(
        RenderRequest(script="cuneiform", preset="lugal-dingir", width=280, height=200, seed=2)
    )
    obelisk_src = render_still(
        RenderRequest(script="egyptian", preset="ankh-wedja-seneb", width=180, height=320, seed=5)
    )
    cushion = render_mesh_preview(
        cushion_tablet_mesh(tablet.height, mesh_cols=64, mesh_rows=46), tile_w, tile_h, yaw_deg=32, pitch_deg=28
    )
    shaft_mesh = obelisk_mesh(obelisk_src.height, mesh_cols=16, mesh_rows=48)
    upright = shaft_mesh.vertices.copy()
    upright = np.stack([upright[:, 0], upright[:, 2], -upright[:, 1]], axis=1)
    shaft_mesh = type(shaft_mesh)(vertices=upright, faces=shaft_mesh.faces)
    shaft = render_mesh_preview(shaft_mesh, tile_w, tile_h, yaw_deg=28, pitch_deg=18)
    panels.append(("(e) Cushion clay tablet mesh", cushion))
    panels.append(("(e) Tapered four-sided obelisk", shaft))

    rti = render_still(
        RenderRequest(script="latin", preset="spqr", width=tile_w, height=tile_h, seed=6, pigment="cinnabar")
    )
    panels.append(("(f) RTI HTML viewer: lit relighting", _relight_preview(rti.rgb, rti.height, 0.4, 18)))
    panels.append(("(f) RTI HTML viewer: raking opposite lamp", _relight_preview(rti.rgb, rti.height, 2.4, 14)))

    for i, (caption, rgb) in enumerate(panels):
        r, c = divmod(i, cols)
        x = pad + c * (tile_w + pad)
        y = header + pad + r * (tile_h + 42 + pad)
        sheet.paste(_tile(rgb, tile_w, tile_h), (x, y))
        _label(draw, (x, y + tile_h + 8), caption, 15)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(path)
    return path


def dss_v6_sheet(path: str | Path) -> Path:
    """v6 proof: Qumran parchment, papyrus, Paleo-Hebrew, and added ancient scripts."""
    pad = 18
    header = 58
    tile_w, tile_h = 480, 340
    cols = 4
    panels_spec = [
        ("Hasmonean 1QIsa^a (late 2nd c. BCE)", "qumran-hebrew", "isaiah-scroll", "qumran-scroll"),
        ("Herodian 1QM War Scroll (1st c. BCE-CE)", "qumran-hebrew", "war-scroll", "qumran-scroll"),
        ("Paleo-Hebrew Tetragrammaton", "paleo-hebrew", "paleo-yhwh", "qumran-scroll"),
        ("Paleo-Leviticus fragment", "paleo-hebrew", "paleo-leviticus", "qumran-scroll"),
        ("Sinaiticus-inspired Greek, John 1:1 excerpt", "greek", "greek-uncial", "parchment"),
        ("Imperial Aramaic on papyrus", "aramaic", "aramaic-peace", "papyrus"),
        ("Syriac Estrangela", "syriac", "syriac-abun", "parchment"),
        ("Phoenician Ahiram", "phoenician", "ahiram", "limestone"),
        ("Samaritan Shema", "samaritan", "samaritan-shema", "parchment"),
        ("Ge'ez Trinitarian opening", "geez", "geez-besme", "parchment"),
        ("Coptic ink on papyrus", "coptic", "penjoeis", "papyrus"),
        ("Gothic Atta unsar", "gothic", "atta-unsar", "parchment"),
        ("Glagolitic prayer", "glagolitic", "glagolitic-gospodi", "parchment"),
        ("Ogham stem", "ogham", "maqqi-mucoi", "granite"),
        ("Etruscan ownership", "old_italic", "mi-larthias", "limestone"),
        ("Old Persian Darius", "old_persian", "darius-king", "limestone"),
        ("Ugaritic Baal", "ugaritic", "baal-ugart", "clay"),
        ("Ashokan Brahmi", "brahmi", "devanampiya", "sandstone"),
        ("Kharoshthi edict", "kharoshthi", "kharoshthi-ashoka", "sandstone"),
        ("Oracle-bone divination", "oracle-bone", "oracle-divination", "bone"),
        ("Old Turkic budun", "old_turkic", "turk-budun", "granite"),
        ("Meroitic qore", "meroitic", "meroitic-qore", "sandstone"),
        ("Cypriot basileus", "cypriot", "pasileuse", "limestone"),
        ("Tifinagh azul", "tifinagh", "tifinagh-azul", "sandstone"),
        ("Greek majuscule style on simulated scroll", "greek", "greek-uncial", "qumran-scroll"),
        ("Bronze plate", "latin", "spqr", "bronze"),
    ]
    rows = (len(panels_spec) + 1 + cols - 1) // cols
    sheet = Image.new(
        "RGB",
        (cols * tile_w + (cols + 1) * pad, header + rows * (tile_h + 40) + (rows + 1) * pad),
        (236, 230, 220),
    )
    draw = ImageDraw.Draw(sheet)
    draw.text(
        (pad, 16),
        "Lapidary v0.8 — Hasmonean/Herodian skeletons, Sinaiticus-inspired Greek, 1QM Col. I",
        font=pil_font("serif", 26),
        fill=(28, 24, 20),
    )
    rendered: list[tuple[str, np.ndarray]] = []
    carved_contrast = {"ogham", "old_persian", "oracle-bone", "phoenician", "old_italic", "old_turkic"}
    for i, (caption, script, preset, surface) in enumerate(panels_spec):
        result = render_still(
            RenderRequest(
                script=script,
                preset=preset,
                surface=surface,
                width=tile_w,
                height=tile_h,
                seed=40 + i,
                light_azimuth=142 if script in carved_contrast else 128,
                light_elevation=11 if script in carved_contrast else 16,
            )
        )
        rendered.append((caption, result.rgb))
    detail = render_still(
        RenderRequest(
            script="qumran-hebrew",
            preset="isaiah-scroll",
            surface="qumran-scroll",
            width=tile_w,
            height=tile_h,
            seed=7,
            light_azimuth=200,
            light_elevation=12,
            scale_bar_mm=120,
        )
    )
    rendered.append(("RTI / raking detail with publication scale", detail.rgb))
    for i, (caption, rgb) in enumerate(rendered):
        r, c = divmod(i, cols)
        x = pad + c * (tile_w + pad)
        y = header + pad + r * (tile_h + 40 + pad)
        tile = Image.fromarray(np.clip(rgb * 255, 0, 255).astype(np.uint8)).resize((tile_w, tile_h))
        sheet.paste(tile, (x, y))
        _label(draw, (x, y + tile_h + 8), caption, 14)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(path)
    return path


def write_proofs(
    out_dir: str | Path, v2: bool = False, v3: bool = False, v4: bool = False, v6: bool = False
) -> list[Path]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    if v6:
        return [dss_v6_sheet(out / "v6-dss-sheet.png")]
    if v4:
        return [pinnacle_v4_sheet(out / "v4-pinnacle-sheet.png")]
    if v3:
        return [archaeology_sheet(out / "v3-archaeology-sheet.png")]
    if v2:
        return [
            pinnacle_sheet(out / "v2-pinnacle-sheet.png"),
            stl_preview_sheet(out / "v2-stl-preview.png"),
        ]
    return [
        museum_sheet(out / "scripts-museum-sheet.png"),
        raking_comparison(out / "raking-light-comparison.png"),
    ]
