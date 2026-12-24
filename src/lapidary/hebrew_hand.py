"""Qumran Square Hebrew book-hands (Hasmonean & Herodian): 4x supersampled reed-pen & sirtut hanging."""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import gaussian_filter, map_coordinates

from lapidary.fonts import assert_text_covered, pil_font
from lapidary.glyphs import GlyphMask, _measure
from lapidary.materials import qumran_ruling_lines

SUPERSAMPLE = 4
NIB_DEGREES = 34.0
HEBREW_FINALS = {"כ": "ך", "מ": "ם", "נ": "ן", "פ": "ף", "צ": "ץ"}
HEBREW_MEDIAL = {v: k for k, v in HEBREW_FINALS.items()}

# Hand profiles separating Hasmonean (late 2nd-1st c. BCE, e.g. 1QIsa^a)
# from formal Herodian bookhand (1st c. BCE-1st c. CE, e.g. 1QM / 4QSam^a).
HAND_PROFILES: dict[str, dict[str, float]] = {
    "hasmonean": {
        "nib_deg": 34.0,
        "nib_scale": 1.05,
        "roof_weight": 0.36,
        "scale_min": 0.945,
        "scale_max": 1.055,
        "angle_max": 1.9,
        "jitter_y": 0.85,
        "jitter_x": 0.95,
        "density_min": 0.85,
        "tracking": 0.065,
    },
    "herodian": {
        "nib_deg": 40.0,
        "nib_scale": 0.92,
        "roof_weight": 0.30,
        "scale_min": 0.985,
        "scale_max": 1.018,
        "angle_max": 0.75,
        "jitter_y": 0.30,
        "jitter_x": 0.45,
        "density_min": 0.90,
        "tracking": 0.055,
    },
}


def resolve_hebrew_hand(period: str | None) -> str:
    """Resolve historical period name to 'hasmonean' or 'herodian'."""
    p = (period or "").strip().lower()
    if p == "herodian":
        return "herodian"
    return "hasmonean"


def apply_final_forms(text: str) -> str:
    """Use Hebrew final forms at the end of each word."""
    words = []
    for word in text.split(" "):
        chars = list(word)
        if chars:
            last = chars[-1]
            chars[-1] = HEBREW_FINALS.get(last, last)
            chars[:-1] = [HEBREW_MEDIAL.get(ch, ch) for ch in chars[:-1]]
        words.append("".join(chars))
    return " ".join(words)


def reed_pen(
    mask: np.ndarray,
    degrees: float = NIB_DEGREES,
    nib: float = 2.4,
    roof_weight: float = 0.34,
) -> np.ndarray:
    """Broad-nib reed contrast: smooth thick roofs, thinner verticals, open counters."""
    angle = np.deg2rad(degrees)
    h, w = mask.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    acc = mask.astype(np.float32).copy()
    steps = max(7, int(nib * 3))
    for t in np.linspace(-nib, nib, steps):
        dx = float(np.cos(angle) * t)
        dy = float(np.sin(angle) * t)
        sampled = map_coordinates(mask, np.array([yy + dy, xx + dx]), order=1, mode="constant")
        acc = np.maximum(acc, sampled)
    # Smooth extra ink weight on the horizontal upper roof as a calamus lays ink.
    roof_shift = max(1.0, nib * 0.42)
    roof = map_coordinates(
        mask,
        np.array([yy + roof_shift, xx + roof_shift * 0.35]),
        order=1,
        mode="constant",
    )
    acc = np.maximum(acc, roof * roof_weight)
    return np.clip(acc, 0, 1).astype(np.float32)


def _draw_hand_letter(
    canvas: Image.Image,
    ch: str,
    x_right: int,
    groove_y: int,
    ref_top: int,
    font,
    rng: np.random.Generator,
    profile: dict[str, float],
    ss: int,
) -> tuple[int, int, int, int]:
    """Draw one letter at supersampled resolution, hanging its roof from groove_y."""
    bbox = font.getbbox(ch)
    pad = 4 * ss
    gw = max(2, bbox[2] - bbox[0] + 2 * pad)
    gh = max(2, bbox[3] - bbox[1] + 2 * pad)
    glyph = Image.new("L", (gw, gh), 0)
    ImageDraw.Draw(glyph).text((pad - bbox[0], pad - bbox[1]), ch, font=font, fill=255)

    scale = float(rng.uniform(profile["scale_min"], profile["scale_max"]))
    angle = float(rng.uniform(-profile["angle_max"], profile["angle_max"]))
    new_w = max(2, int(round(gw * scale)))
    new_h = max(2, int(round(gh * scale)))
    glyph = glyph.resize((new_w, new_h), Image.Resampling.BICUBIC)
    glyph = glyph.rotate(angle, resample=Image.Resampling.BICUBIC, expand=True)

    density = float(rng.uniform(profile["density_min"], 1.0))
    arr = np.asarray(glyph, dtype=np.float32) * density
    glyph = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="L")

    # Align the letter's roof to hang right beneath groove_y; lamed's ascender rises above.
    letter_top_offset = int(round((bbox[1] - ref_top) * scale))
    jitter_x = int(round(rng.uniform(-profile["jitter_x"], profile["jitter_x"]) * ss))
    jitter_y = int(round(rng.uniform(-profile["jitter_y"], profile["jitter_y"]) * ss))

    draw_w = max(1, int(round((bbox[2] - bbox[0]) * scale)))
    paste_x = x_right - draw_w - pad + jitter_x
    paste_y = groove_y + int(round(1.2 * ss)) + letter_top_offset - pad + jitter_y
    canvas.paste(glyph, (paste_x, paste_y), glyph)
    return (
        max(0, (x_right - draw_w) // ss),
        max(0, groove_y // ss),
        min(canvas.width // ss, x_right // ss),
        min(canvas.height // ss, (groove_y + new_h) // ss),
    )


def _pick_groove_positions(height: int, n_lines: int, size: int) -> list[int]:
    """Choose dry-point sirtut grooves so every Hebrew line hangs directly from a groove."""
    grooves = qumran_ruling_lines(height)
    if not grooves:
        gap = int(size * 1.48)
        top = max(8, (height - gap * n_lines) // 2)
        return [top + i * gap for i in range(n_lines)]
    spacing = grooves[1] - grooves[0] if len(grooves) > 1 else max(18, height // 12)
    min_gap = max(spacing, int(round(size * 1.38)))
    step_grooves = max(1, int(np.ceil(min_gap / spacing)))
    total_span = (n_lines - 1) * step_grooves * spacing + int(size * 1.1)
    start_target = max(grooves[0], (height - total_span) // 2)
    start_idx = min(range(len(grooves)), key=lambda i: abs(grooves[i] - start_target))
    # Keep last line inside the lower margin.
    while start_idx > 0 and grooves[start_idx] + (n_lines - 1) * step_grooves * spacing + size > height - 10:
        start_idx -= 1
    chosen: list[int] = []
    for i in range(n_lines):
        idx = start_idx + i * step_grooves
        if idx < len(grooves):
            chosen.append(grooves[idx])
        else:
            chosen.append(grooves[-1] + (idx - len(grooves) + 1) * spacing)
    return chosen


def raster_qumran_hebrew(
    text: str,
    width: int,
    height: int,
    preferred: str = "hebrew_serif",
    seed: int = 11,
    margin: float = 0.12,
    period: str | None = None,
    supersample: int = SUPERSAMPLE,
) -> GlyphMask:
    """Hang a 4x-supersampled Qumran Hebrew hand (Hasmonean or Herodian) from dry-point ruling."""
    ss = max(3, int(supersample))
    hand = resolve_hebrew_hand(period)
    profile = HAND_PROFILES[hand]
    font_key = "hebrew_serif" if preferred in {"hebrew", "hebrew_serif", ""} else preferred

    text = apply_final_forms(text)
    assert_text_covered(text, font_key)
    lines = [ln for ln in text.splitlines() if ln.strip()]
    if not lines:
        raise ValueError("Inscription text is empty")

    inner_w = int(width * (1 - 2 * margin))
    inner_h = int(height * (1 - 2 * margin))
    size = max(16, int(inner_h / (len(lines) * 1.55)))
    for _ in range(28):
        widest = max(
            _measure(ln, size, font_key)[0] + int(len(ln) * size * profile["tracking"] * 1.35)
            for ln in lines
        )
        if widest <= inner_w and size * len(lines) * 1.45 <= inner_h:
            break
        size = max(12, int(size * 0.92))

    groove_ys = _pick_groove_positions(height, len(lines), size)

    # Render entire Hebrew layer at >=3x (default 4x) supersampling for silky-smooth edges.
    hi_w = width * ss
    hi_h = height * ss
    hi_canvas = Image.new("L", (hi_w, hi_h), 0)
    hi_font = pil_font(font_key, size * ss)
    ref_top = hi_font.getbbox("ח")[1]

    boxes: list[tuple[int, int, int, int]] = []
    glyph_boxes: list[tuple[int, int, int, int]] = []
    rng = np.random.default_rng(seed + (101 if hand == "herodian" else 0))
    right_hi = int(hi_w * (1 - margin))
    space_hi = max(int(size * ss * 0.34), 4 * ss)
    track_hi = max(ss, int(round(size * ss * profile["tracking"])))

    for line, gy in zip(lines, groove_ys, strict=False):
        cursor = right_hi
        left_hi = right_hi
        gy_hi = gy * ss
        for ch in line:
            if ch.isspace():
                cursor -= space_hi
                continue
            cb = hi_font.getbbox(ch)
            gw = max(ss, cb[2] - cb[0])
            gbox = _draw_hand_letter(hi_canvas, ch, cursor, gy_hi, ref_top, hi_font, rng, profile, ss)
            glyph_boxes.append(gbox)
            cursor -= gw
            left_hi = min(left_hi, cursor)
            cursor -= track_hi
        boxes.append((left_hi // ss, gy, right_hi // ss, gy + size))

    hi_mask = np.asarray(hi_canvas, dtype=np.float32) / 255.0
    nib_px = (1.35 + size / 110.0) * profile["nib_scale"] * ss
    hi_mask = reed_pen(
        hi_mask,
        degrees=profile["nib_deg"],
        nib=nib_px,
        roof_weight=profile["roof_weight"],
    )
    # Gentle pre-filter at supersampled resolution, then LANCZOS downsample to target size.
    hi_mask = gaussian_filter(hi_mask, sigma=0.55)
    hi_img = Image.fromarray(np.clip(hi_mask * 255.0, 0, 255).astype(np.uint8), mode="L")
    lo_img = hi_img.resize((width, height), Image.Resampling.LANCZOS)
    mask = np.asarray(lo_img, dtype=np.float32) / 255.0

    # Subtle carbon-ink absorption into parchment grain.
    bleed = gaussian_filter(mask, sigma=0.45)
    mask = np.clip(np.maximum(mask, bleed * 0.25), 0, 1)
    return GlyphMask(
        mask=mask.astype(np.float32),
        width=width,
        height=height,
        baseline_boxes=boxes,
        direction="rtl",
        glyph_boxes=glyph_boxes,
        align="right",
    )
