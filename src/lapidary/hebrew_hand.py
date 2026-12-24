"""Qumran Square Hebrew book-hands (Hasmonean & Herodian): period skeletons, ROI 4x reed-pen, sirtut."""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import gaussian_filter

from lapidary.fonts import assert_text_covered, pil_font
from lapidary.glyphs import GlyphMask, _measure
from lapidary.materials import qumran_ruling_lines

SUPERSAMPLE = 4
NIB_DEGREES = 34.0
HEBREW_FINALS = {"כ": "ך", "מ": "ם", "נ": "ן", "פ": "ף", "צ": "ץ"}
HEBREW_MEDIAL = {v: k for k, v in HEBREW_FINALS.items()}
HEBREW_LETTERS = set("אבגדהוזחטיכךלמםנןסעפףצץקרשת")
DIAGNOSTIC_LETTERS = ("א", "ה", "ל", "מ", "ק", "ש", "ת")

# Hand profiles separating Hasmonean (late 2nd-1st c. BCE, e.g. 1QIsa^a)
# from formal Herodian bookhand (1st c. BCE-1st c. CE, e.g. 1QM / 4QSam^a).
HAND_PROFILES: dict[str, dict[str, float]] = {
    "hasmonean": {
        "nib_deg": 32.0,
        "nib_scale": 1.04,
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
        "nib_deg": 39.0,
        "nib_scale": 0.90,
        "roof_weight": 0.28,
        "scale_min": 0.985,
        "scale_max": 1.018,
        "angle_max": 0.70,
        "jitter_y": 0.28,
        "jitter_x": 0.42,
        "density_min": 0.90,
        "tracking": 0.055,
    },
}


@dataclass(frozen=True)
class StrokeSpec:
    """Cubic Bezier stroke in normalized glyph coordinates (y=0 ceiling/sirtut, y=1 baseline)."""

    points: tuple[tuple[float, float], ...]
    weight: float = 1.0


@dataclass(frozen=True)
class LetterSkeleton:
    """Period-specific palaeographical skeleton for one Hebrew letter."""

    width: float
    strokes: tuple[StrokeSpec, ...]
    nib_deg: float = 28.0


# Diagnostic Dead Sea Scrolls letter skeletons for Hasmonean (1QIsa^a, late 2nd c. BCE)
# vs formal Herodian (1QM, late 1st c. BCE - 1st c. CE), following Cross & Yardeni.
# Coordinates: x in [0, width] (relative to body height H), y=0 at sirtut groove, y=1 at baseline.
PERIOD_SKELETONS: dict[str, dict[str, LetterSkeleton]] = {
    "hasmonean": {
        # 1QIsa^a Alef: wide dynamic diagonal with S-curve, curving right arm,
        # lower-left leg flaring outward to the left.
        "א": LetterSkeleton(
            width=0.96,
            nib_deg=26.0,
            strokes=(
                StrokeSpec(((0.14, 0.05), (0.36, 0.34), (0.62, 0.64), (0.86, 0.95)), 1.05),
                StrokeSpec(((0.84, 0.06), (0.76, 0.26), (0.64, 0.38), (0.52, 0.46)), 0.95),
                StrokeSpec(((0.45, 0.44), (0.28, 0.62), (0.14, 0.78), (0.05, 0.95)), 0.95),
            ),
        ),
        # 1QIsa^a He: thick slightly arched roof overhanging left, slightly angled legs, wide open gap.
        "ה": LetterSkeleton(
            width=0.96,
            nib_deg=24.0,
            strokes=(
                StrokeSpec(((0.03, 0.09), (0.30, 0.04), (0.62, 0.04), (0.90, 0.07)), 1.15),
                StrokeSpec(((0.83, 0.07), (0.85, 0.38), (0.85, 0.68), (0.82, 0.96)), 0.96),
                StrokeSpec(((0.22, 0.36), (0.20, 0.56), (0.18, 0.76), (0.16, 0.96)), 0.92),
            ),
        ),
        # 1QIsa^a Lamed: tall slender hook/mast rising well above ceiling + small rounded belly.
        "ל": LetterSkeleton(
            width=0.78,
            nib_deg=28.0,
            strokes=(
                StrokeSpec(((0.28, -0.52), (0.36, -0.46), (0.40, -0.22), (0.40, 0.24)), 0.92),
                StrokeSpec(((0.38, 0.24), (0.64, 0.24), (0.74, 0.42), (0.62, 0.72)), 1.00),
                StrokeSpec(((0.62, 0.72), (0.54, 0.86), (0.40, 0.94), (0.24, 0.92)), 0.90),
            ),
        ),
        # 1QIsa^a Mem: narrower archaic body, slanted top-left horn, noticeably open base.
        "מ": LetterSkeleton(
            width=0.92,
            nib_deg=26.0,
            strokes=(
                # Slanted top-left nose/horn entering roof
                StrokeSpec(((0.10, -0.04), (0.18, 0.04), (0.26, 0.10), (0.32, 0.14)), 0.92),
                # Curved roof + bowed right leg sweeping inward with open bottom-left gap
                StrokeSpec(((0.28, 0.10), (0.52, 0.04), (0.74, 0.06), (0.82, 0.18)), 1.08),
                StrokeSpec(((0.82, 0.18), (0.86, 0.46), (0.80, 0.78), (0.68, 0.93)), 0.98),
                StrokeSpec(((0.68, 0.93), (0.58, 0.97), (0.48, 0.97), (0.38, 0.95)), 0.95),
                # Open left diagonal stroke
                StrokeSpec(((0.28, 0.15), (0.22, 0.34), (0.14, 0.50), (0.08, 0.66)), 0.90),
            ),
        ),
        # 1QIsa^a Qof: broad open head + long curving descender below baseline.
        "ק": LetterSkeleton(
            width=0.92,
            nib_deg=26.0,
            strokes=(
                StrokeSpec(((0.06, 0.09), (0.34, 0.04), (0.64, 0.04), (0.85, 0.09)), 1.12),
                StrokeSpec(((0.83, 0.09), (0.86, 0.28), (0.76, 0.48), (0.50, 0.56)), 0.96),
                StrokeSpec(((0.22, 0.24), (0.22, 0.62), (0.20, 1.04), (0.12, 1.42)), 0.92),
            ),
        ),
        # 1QIsa^a Shin: wide archaic 3-pronged rounded bowl.
        "ש": LetterSkeleton(
            width=1.14,
            nib_deg=26.0,
            strokes=(
                StrokeSpec(((0.08, 0.06), (0.12, 0.48), (0.26, 0.86), (0.52, 0.94)), 1.00),
                StrokeSpec(((0.52, 0.94), (0.78, 0.88), (0.98, 0.54), (1.04, 0.06)), 1.00),
                StrokeSpec(((0.54, 0.10), (0.50, 0.34), (0.42, 0.56), (0.32, 0.74)), 0.92),
            ),
        ),
        # 1QIsa^a Tav: broad roof, slightly uneven legs, long sweeping curved left foot.
        "ת": LetterSkeleton(
            width=0.98,
            nib_deg=24.0,
            strokes=(
                StrokeSpec(((0.16, 0.08), (0.42, 0.04), (0.68, 0.05), (0.89, 0.08)), 1.12),
                StrokeSpec(((0.86, 0.08), (0.88, 0.38), (0.86, 0.68), (0.84, 0.93)), 0.96),
                StrokeSpec(((0.28, 0.10), (0.28, 0.44), (0.26, 0.76), (0.18, 0.91)), 0.94),
                StrokeSpec(((0.18, 0.91), (0.12, 0.97), (0.06, 0.98), (0.01, 0.96)), 0.94),
            ),
        ),
    },
    "herodian": {
        # 1QM Alef: formal upright square bookhand, sharp top-left keraia, straighter vertical left leg + foot.
        "א": LetterSkeleton(
            width=0.86,
            nib_deg=36.0,
            strokes=(
                # Top-left keraia tick
                StrokeSpec(((0.12, 0.02), (0.16, 0.05), (0.19, 0.07), (0.22, 0.09)), 0.90),
                # Straight formal diagonal
                StrokeSpec(((0.18, 0.06), (0.38, 0.36), (0.58, 0.66), (0.78, 0.96)), 1.00),
                # Sharp upper-right arm with inward hook
                StrokeSpec(((0.76, 0.04), (0.74, 0.22), (0.66, 0.34), (0.50, 0.42)), 0.92),
                # Upright left leg dropping vertically + crisp foot
                StrokeSpec(((0.38, 0.42), (0.26, 0.56), (0.22, 0.76), (0.22, 0.96)), 0.92),
                StrokeSpec(((0.14, 0.96), (0.18, 0.96), (0.22, 0.96), (0.28, 0.96)), 0.85),
            ),
        ),
        # 1QM He: flat crisp horizontal roof with sharp top-left keraia horn, upright parallel legs.
        "ה": LetterSkeleton(
            width=0.88,
            nib_deg=36.0,
            strokes=(
                # Ornamental top-left keraia
                StrokeSpec(((0.08, -0.02), (0.11, 0.02), (0.13, 0.05), (0.15, 0.07)), 0.88),
                # Flat roof
                StrokeSpec(((0.12, 0.06), (0.36, 0.06), (0.60, 0.06), (0.80, 0.06)), 1.08),
                # Straight vertical right leg
                StrokeSpec(((0.78, 0.06), (0.78, 0.36), (0.78, 0.66), (0.78, 0.96)), 0.94),
                # Straight vertical left leg aligned tightly under roof
                StrokeSpec(((0.17, 0.28), (0.17, 0.50), (0.17, 0.74), (0.17, 0.96)), 0.92),
            ),
        ),
        # 1QM Lamed: shorter sturdy ascender with pronounced keraia flag + wide angular lower body.
        "ל": LetterSkeleton(
            width=0.82,
            nib_deg=36.0,
            strokes=(
                # Triangular keraia flag at top of ascender
                StrokeSpec(((0.18, -0.36), (0.24, -0.40), (0.30, -0.38), (0.34, -0.32)), 0.96),
                # Sturdy upright mast
                StrokeSpec(((0.32, -0.38), (0.32, -0.16), (0.32, 0.08), (0.32, 0.30)), 0.94),
                # Sharp horizontal shoulder at body top
                StrokeSpec(((0.16, 0.30), (0.36, 0.30), (0.56, 0.30), (0.74, 0.30)), 1.06),
                # Crisp angular lower body
                StrokeSpec(((0.74, 0.30), (0.72, 0.56), (0.64, 0.78), (0.52, 0.95)), 0.96),
                StrokeSpec(((0.52, 0.95), (0.42, 0.96), (0.32, 0.96), (0.22, 0.95)), 0.90),
            ),
        ),
        # 1QM Mem: compact square closed bookhand, upright top-left keraia horn, flat horizontal base.
        "מ": LetterSkeleton(
            width=0.94,
            nib_deg=36.0,
            strokes=(
                # Upright keraia horn at top-left
                StrokeSpec(((0.18, -0.05), (0.20, 0.02), (0.22, 0.09), (0.24, 0.16)), 0.90),
                # Flat roof
                StrokeSpec(((0.24, 0.06), (0.44, 0.06), (0.64, 0.06), (0.82, 0.06)), 1.06),
                # Straight vertical right leg
                StrokeSpec(((0.81, 0.06), (0.81, 0.36), (0.81, 0.66), (0.81, 0.94)), 0.95),
                # Flat horizontal base with a crisp Herodian bottom-left opening
                StrokeSpec(((0.81, 0.94), (0.64, 0.94), (0.48, 0.94), (0.32, 0.94)), 1.00),
                # Crisp left downstroke stopping cleanly above the base
                StrokeSpec(((0.23, 0.14), (0.19, 0.32), (0.15, 0.50), (0.12, 0.67)), 0.92),
            ),
        ),
        # 1QM Qof: compact closed-ish head, top-left keraia, straight vertical descender.
        "ק": LetterSkeleton(
            width=0.84,
            nib_deg=36.0,
            strokes=(
                StrokeSpec(((0.06, -0.01), (0.10, 0.03), (0.13, 0.05), (0.16, 0.06)), 0.88),
                StrokeSpec(((0.10, 0.06), (0.34, 0.06), (0.58, 0.06), (0.78, 0.06)), 1.08),
                StrokeSpec(((0.77, 0.06), (0.77, 0.24), (0.70, 0.44), (0.40, 0.48)), 0.94),
                StrokeSpec(((0.21, 0.22), (0.21, 0.58), (0.21, 0.94), (0.21, 1.32)), 0.92),
            ),
        ),
        # 1QM Shin: narrower upright angular bookhand with keraiai on prongs.
        "ש": LetterSkeleton(
            width=0.96,
            nib_deg=36.0,
            strokes=(
                # Left upright with top-left keraia
                StrokeSpec(((0.06, 0.01), (0.10, 0.05), (0.13, 0.08), (0.15, 0.10)), 0.88),
                StrokeSpec(((0.12, 0.06), (0.14, 0.36), (0.16, 0.66), (0.20, 0.92)), 0.96),
                # Crisp angled base
                StrokeSpec(((0.20, 0.92), (0.38, 0.94), (0.56, 0.94), (0.76, 0.92)), 1.02),
                # Straighter right upright
                StrokeSpec(((0.86, 0.06), (0.84, 0.36), (0.80, 0.66), (0.76, 0.92)), 0.96),
                # Middle prong with top tick
                StrokeSpec(((0.48, 0.06), (0.44, 0.32), (0.38, 0.56), (0.30, 0.78)), 0.90),
            ),
        ),
        # 1QM Tav: symmetrical crisp square bookhand, top-left keraia, short sharp horizontal left foot.
        "ת": LetterSkeleton(
            width=0.90,
            nib_deg=36.0,
            strokes=(
                StrokeSpec(((0.12, -0.01), (0.16, 0.03), (0.19, 0.05), (0.22, 0.06)), 0.88),
                StrokeSpec(((0.16, 0.06), (0.38, 0.06), (0.60, 0.06), (0.82, 0.06)), 1.08),
                StrokeSpec(((0.80, 0.06), (0.80, 0.36), (0.80, 0.66), (0.80, 0.95)), 0.95),
                StrokeSpec(((0.22, 0.06), (0.22, 0.36), (0.22, 0.66), (0.22, 0.94)), 0.94),
                StrokeSpec(((0.06, 0.94), (0.11, 0.94), (0.16, 0.94), (0.22, 0.94)), 0.94),
            ),
        ),
    },
}


def resolve_hebrew_hand(period: str | None) -> str:
    """Resolve historical period name to 'hasmonean' or 'herodian'."""
    p = (period or "").strip().lower()
    if p == "herodian":
        return "herodian"
    return "hasmonean"


def _apply_final_forms_word(word: str) -> str:
    chars = list(word)
    letter_indexes = [i for i, ch in enumerate(chars) if ch in HEBREW_LETTERS]
    for idx in letter_indexes[:-1]:
        chars[idx] = HEBREW_MEDIAL.get(chars[idx], chars[idx])
    if letter_indexes:
        last = letter_indexes[-1]
        chars[last] = HEBREW_FINALS.get(chars[last], chars[last])
    return "".join(chars)


def apply_final_forms(text: str) -> str:
    """Use Hebrew final forms at the end of each word, respecting line breaks and punctuation."""
    out_lines: list[str] = []
    for line in text.split("\n"):
        parts = re.split(r"([ \t]+)", line)
        out_lines.append("".join(p if p.isspace() else _apply_final_forms_word(p) for p in parts))
    return "\n".join(out_lines)


def _bilinear_shift(arr: np.ndarray, dy: float, dx: float) -> np.ndarray:
    """Exact order=1 bilinear shift with zero-padding (matches scipy map_coordinates order=1)."""
    h, w = arr.shape
    iy = int(np.floor(dy))
    ix = int(np.floor(dx))
    fy = float(dy - iy)
    fx = float(dx - ix)
    out = np.zeros((h, w), dtype=np.float32)

    for oy, wy in ((0, 1.0 - fy), (1, fy)):
        if wy == 0.0:
            continue
        sy = iy + oy
        src_y0 = max(0, sy)
        src_y1 = min(h, h + sy)
        dst_y0 = max(0, -sy)
        dst_y1 = dst_y0 + (src_y1 - src_y0)
        if src_y1 <= src_y0:
            continue
        for ox, wx in ((0, 1.0 - fx), (1, fx)):
            weight = wy * wx
            if weight == 0.0:
                continue
            sx = ix + ox
            src_x0 = max(0, sx)
            src_x1 = min(w, w + sx)
            dst_x0 = max(0, -sx)
            dst_x1 = dst_x0 + (src_x1 - src_x0)
            if src_x1 <= src_x0:
                continue
            out[dst_y0:dst_y1, dst_x0:dst_x1] += arr[src_y0:src_y1, src_x0:src_x1] * weight
    return out


def reed_pen(
    mask: np.ndarray,
    degrees: float = NIB_DEGREES,
    nib: float = 2.4,
    roof_weight: float = 0.34,
) -> np.ndarray:
    """Broad-nib reed contrast: smooth thick roofs, thinner verticals, open counters."""
    angle = np.deg2rad(degrees)
    base = mask.astype(np.float32, copy=False)
    acc = base.copy()
    steps = max(7, int(nib * 2.5))
    for t in np.linspace(-nib, nib, steps):
        dx = float(np.cos(angle) * t)
        dy = float(np.sin(angle) * t)
        sampled = _bilinear_shift(base, dy, dx)
        np.maximum(acc, sampled, out=acc)
    # Smooth extra ink weight on the horizontal upper roof as a calamus lays ink.
    roof_shift = max(1.0, nib * 0.42)
    roof = _bilinear_shift(base, roof_shift, roof_shift * 0.35)
    np.maximum(acc, roof * roof_weight, out=acc)
    return np.clip(acc, 0, 1).astype(np.float32)


def _eval_cubic_bezier(
    pts: tuple[tuple[float, float], ...], n_samples: int
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate a 4-point cubic Bezier curve at n_samples evenly spaced t values."""
    p0, p1, p2, p3 = pts
    t = np.linspace(0.0, 1.0, n_samples, dtype=np.float32)
    u = 1.0 - t
    b0 = u * u * u
    b1 = 3.0 * u * u * t
    b2 = 3.0 * u * t * t
    b3 = t * t * t
    xs = b0 * p0[0] + b1 * p1[0] + b2 * p2[0] + b3 * p3[0]
    ys = b0 * p0[1] + b1 * p1[1] + b2 * p2[1] + b3 * p3[1]
    return xs, ys


def _render_skeleton_glyph(
    skeleton: LetterSkeleton,
    body_h: int,
    ss: int,
) -> tuple[Image.Image, int, int, int]:
    """Render a period-specific Hebrew letter skeleton with a broad-nib calamus stroke.

    Returns (glyph_image_L, draw_w, top_offset_from_ceiling, pad).
    """
    pad = max(4 * ss, int(round(body_h * 0.16)))
    min_x = 0.0
    max_x = skeleton.width
    min_y = 0.0
    max_y = 1.0
    for st in skeleton.strokes:
        for px, py in st.points:
            min_x = min(min_x, px)
            max_x = max(max_x, px)
            min_y = min(min_y, py)
            max_y = max(max_y, py)

    origin_x = -min_x * body_h + pad
    origin_y = -min_y * body_h + pad
    gw = max(4, int(np.ceil((max_x - min_x) * body_h)) + 2 * pad)
    gh = max(4, int(np.ceil((max_y - min_y) * body_h)) + 2 * pad)

    glyph = Image.new("L", (gw, gh), 0)
    draw = ImageDraw.Draw(glyph)

    # Angled broad-nib ellipse polygon stamped densely along each Bezier stroke.
    ang = np.deg2rad(skeleton.nib_deg)
    ca, sa = float(np.cos(ang)), float(np.sin(ang))
    base_rx = max(1.5, body_h * 0.068)
    base_ry = max(1.0, body_h * 0.036)
    n_poly = 12
    thetas = np.linspace(0.0, 2.0 * np.pi, n_poly, endpoint=False)
    cos_t = np.cos(thetas)
    sin_t = np.sin(thetas)

    for st in skeleton.strokes:
        n_samples = max(28, int(body_h * 0.9))
        xs, ys = _eval_cubic_bezier(st.points, n_samples)
        rx = base_rx * st.weight
        ry = base_ry * st.weight
        # Precompute rotated nib offsets around origin.
        ox = rx * cos_t * ca - ry * sin_t * sa
        oy = rx * cos_t * sa + ry * sin_t * ca
        pxs = xs * body_h + origin_x
        pys = ys * body_h + origin_y
        # Slight natural pressure taper at stroke ends (last/first 8%).
        for idx in range(n_samples):
            frac = idx / max(1, n_samples - 1)
            taper = 1.0
            if frac < 0.08:
                taper = 0.82 + 0.18 * (frac / 0.08)
            elif frac > 0.92:
                taper = 0.82 + 0.18 * ((1.0 - frac) / 0.08)
            cx = float(pxs[idx])
            cy = float(pys[idx])
            poly = [(cx + float(ox[k]) * taper, cy + float(oy[k]) * taper) for k in range(n_poly)]
            draw.polygon(poly, fill=255)

    draw_w = max(ss, int(round(skeleton.width * body_h)))
    top_offset = int(round(min_y * body_h))
    return glyph, draw_w, top_offset, pad


def _build_hand_letter(
    ch: str,
    x_right: int,
    groove_y: int,
    ref_top: int,
    body_h: int,
    font,
    rng: np.random.Generator,
    profile: dict[str, float],
    hand: str,
    ss: int,
    hi_w: int,
    hi_h: int,
) -> tuple[Image.Image, int, int, int, tuple[int, int, int, int]]:
    """Build one supersampled letter bitmap and its placement coordinates.

    Returns (glyph_img, paste_x, paste_y, advance_w_hi, glyph_box_1x).
    """
    skeleton = PERIOD_SKELETONS.get(hand, {}).get(ch)
    if skeleton is not None:
        glyph, base_draw_w, raw_top_offset, pad = _render_skeleton_glyph(skeleton, body_h, ss)
        gw, gh = glyph.size
    else:
        bbox = font.getbbox(ch)
        pad = 4 * ss
        gw = max(2, bbox[2] - bbox[0] + 2 * pad)
        gh = max(2, bbox[3] - bbox[1] + 2 * pad)
        glyph = Image.new("L", (gw, gh), 0)
        ImageDraw.Draw(glyph).text((pad - bbox[0], pad - bbox[1]), ch, font=font, fill=255)
        base_draw_w = max(ss, bbox[2] - bbox[0])
        raw_top_offset = bbox[1] - ref_top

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
    letter_top_offset = int(round(raw_top_offset * scale))
    jitter_x = int(round(rng.uniform(-profile["jitter_x"], profile["jitter_x"]) * ss))
    jitter_y = int(round(rng.uniform(-profile["jitter_y"], profile["jitter_y"]) * ss))

    draw_w = max(ss, int(round(base_draw_w * scale)))
    paste_x = x_right - draw_w - int(round(pad * scale)) + jitter_x
    paste_y = groove_y + int(round(1.2 * ss)) + letter_top_offset - int(round(pad * scale)) + jitter_y

    box_1x = (
        max(0, (x_right - draw_w) // ss),
        max(0, groove_y // ss),
        min(hi_w // ss, x_right // ss),
        min(hi_h // ss, (groove_y + glyph.height) // ss),
    )
    return glyph, paste_x, paste_y, base_draw_w, box_1x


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
    """Hang a 4x-supersampled Qumran Hebrew hand (Hasmonean or Herodian) from dry-point ruling.

    Uses per-line tight ROI 4x supersampling so high-resolution canvases render fast without
    sacrificing anti-aliased reed-pen quality.
    """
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

    hi_w = width * ss
    hi_h = height * ss
    hi_font = pil_font(font_key, size * ss)
    ref_bbox = hi_font.getbbox("ח")
    ref_top = ref_bbox[1]
    body_h = max(ss * 4, ref_bbox[3] - ref_bbox[1])

    boxes: list[tuple[int, int, int, int]] = []
    glyph_boxes: list[tuple[int, int, int, int]] = []
    rng = np.random.default_rng(seed + (101 if hand == "herodian" else 0))
    right_hi = int(hi_w * (1 - margin))
    space_hi = max(int(size * ss * 0.34), 4 * ss)
    track_hi = max(ss, int(round(size * ss * profile["tracking"])))
    nib_px = (1.35 + size / 110.0) * profile["nib_scale"] * ss
    roi_pad_hi = int(np.ceil(nib_px * 1.6 + 4 * ss))

    mask = np.zeros((height, width), dtype=np.float32)

    for line, gy in zip(lines, groove_ys, strict=False):
        cursor = right_hi
        left_hi = right_hi
        gy_hi = gy * ss
        placements: list[tuple[Image.Image, int, int]] = []

        for ch in line:
            if ch.isspace():
                cursor -= space_hi
                continue
            glyph_img, px, py, adv_w, gbox = _build_hand_letter(
                ch, cursor, gy_hi, ref_top, body_h, hi_font, rng, profile, hand, ss, hi_w, hi_h
            )
            placements.append((glyph_img, px, py))
            glyph_boxes.append(gbox)
            cursor -= adv_w
            left_hi = min(left_hi, cursor)
            cursor -= track_hi
        boxes.append((left_hi // ss, gy, right_hi // ss, gy + size))

        if not placements:
            continue

        # Compute tight 4x ROI aligned to integer multiples of ss so downsampling has zero shift.
        raw_x0 = min(px for _, px, _ in placements) - roi_pad_hi
        raw_y0 = min(py for _, _, py in placements) - roi_pad_hi
        raw_x1 = max(px + im.width for im, px, _ in placements) + roi_pad_hi
        raw_y1 = max(py + im.height for im, _, py in placements) + roi_pad_hi

        x0_1x = max(0, raw_x0 // ss)
        y0_1x = max(0, raw_y0 // ss)
        x1_1x = min(width, (raw_x1 + ss - 1) // ss)
        y1_1x = min(height, (raw_y1 + ss - 1) // ss)
        if x1_1x <= x0_1x or y1_1x <= y0_1x:
            continue

        roi_x0 = x0_1x * ss
        roi_y0 = y0_1x * ss
        roi_w = (x1_1x - x0_1x) * ss
        roi_h = (y1_1x - y0_1x) * ss

        roi_canvas = Image.new("L", (roi_w, roi_h), 0)
        for im, px, py in placements:
            roi_canvas.paste(im, (px - roi_x0, py - roi_y0), im)

        roi_mask = np.asarray(roi_canvas, dtype=np.float32) / 255.0
        roi_mask = reed_pen(
            roi_mask,
            degrees=profile["nib_deg"],
            nib=nib_px,
            roof_weight=profile["roof_weight"],
        )
        roi_mask = gaussian_filter(roi_mask, sigma=0.55)
        roi_img = Image.fromarray(np.clip(roi_mask * 255.0, 0, 255).astype(np.uint8), mode="L")
        lo_img = roi_img.resize((x1_1x - x0_1x, y1_1x - y0_1x), Image.Resampling.LANCZOS)
        lo_arr = np.asarray(lo_img, dtype=np.float32) / 255.0
        np.maximum(mask[y0_1x:y1_1x, x0_1x:x1_1x], lo_arr, out=mask[y0_1x:y1_1x, x0_1x:x1_1x])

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
