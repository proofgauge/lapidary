"""Leiden Conventions parser and physical lacuna rendering."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import gaussian_filter

from lapidary.glyphs import GlyphMask, _draw_run, _measure
from lapidary.noise import fbm


@dataclass
class LeidenSegment:
    kind: str
    text: str


@dataclass
class LeidenEdition:
    source: str
    plain: str
    segments: list[LeidenSegment]
    leiden: str


_TOKEN = re.compile(
    r"\[---\]|\[\.\.\.\]|\[…\]|\.\.\.|…"
    r"|\[\[(?P<erased>[^\]]*)\]\]"
    r"|\[(?P<supplied>[^\]]*)\]"
    r"|⟨(?P<supplied2>[^⟩]*)⟩"
    r"|<(?P<corr>[^>]*)>"
    r"|\{(?P<superfluous>[^}]*)\}"
    r"|\((?P<abbrev>[^)]*)\)"
    r"|(?P<plain>[^\[\]⟨⟩<>{}()]+)"
)


def parse_leiden(text: str, *, canonical_underdots: bool = False) -> LeidenEdition:
    """Parse Leiden markings; opt in to precomposed underdots for editorial input."""
    segments: list[LeidenSegment] = []
    for match in _TOKEN.finditer(text):
        raw = match.group(0)
        if raw in {"...", "…", "[...]", "[…]", "[---]"}:
            segments.append(LeidenSegment("lost", ""))
        elif match.group("erased") is not None:
            segments.append(LeidenSegment("erased", match.group("erased")))
        elif match.group("supplied") is not None:
            body = match.group("supplied")
            if body.strip(".- ") == "":
                segments.append(LeidenSegment("lost", ""))
            else:
                segments.append(LeidenSegment("supplied", body))
        elif match.group("supplied2") is not None:
            segments.append(LeidenSegment("supplied", match.group("supplied2")))
        elif match.group("corr") is not None:
            segments.append(LeidenSegment("corrected", match.group("corr")))
        elif match.group("superfluous") is not None:
            segments.append(LeidenSegment("superfluous", match.group("superfluous")))
        elif match.group("abbrev") is not None:
            segments.append(LeidenSegment("abbreviation", match.group("abbrev")))
        else:
            plain_text = match.group("plain") or ""
            segments.extend(_split_underdots(plain_text, canonical_underdots=canonical_underdots))
    return LeidenEdition(source=text, plain=_plain_from_segments(segments), segments=segments, leiden=text)


def _plain_from_segments(segments: list[LeidenSegment]) -> str:
    return "".join(
        _strip_underdots(seg.text) for seg in segments if seg.kind not in {"lost", "erased"}
    )


def display_edition(source: str, segments: list[LeidenSegment]) -> LeidenEdition:
    """Build a normalized/converted display edition; keep the original input separately."""
    # This label is for human display. Consumers should use the typed segments,
    # not reparse the label (e.g. a transformed unclear segment may be multi-glyph).
    delimiters = {
        "supplied": ("[", "]"),
        "restored": ("[", "]"),
        "erased": ("[[", "]]"),
        "corrected": ("<", ">"),
        "superfluous": ("{", "}"),
        "abbreviation": ("(", ")"),
    }
    label = []
    for seg in segments:
        if seg.kind == "lost":
            label.append("[---]")
        elif seg.kind == "unclear":
            label.append("".join(
                run if run[0].isspace() or unicodedata.category(run[0]).startswith("M")
                else run + "\u0323"
                for run in _combining_runs(seg.text)
            ))
        else:
            delimit = delimiters.get(seg.kind, ("", ""))
            label.append(delimit[0] + seg.text + delimit[1])
    return LeidenEdition(
        source=source, plain=_plain_from_segments(segments), segments=segments, leiden="".join(label)
    )


def _strip_underdots(text: str) -> str:
    return text.replace("\u0323", "")


def _combining_runs(text: str) -> list[str]:
    """Group a codepoint with trailing combining marks (not general grapheme segmentation)."""
    runs: list[str] = []
    i = 0
    while i < len(text):
        end = i + 1
        while end < len(text) and unicodedata.category(text[end]).startswith("M"):
            end += 1
        runs.append(text[i:end])
        i = end
    return runs


def _split_underdots(text: str, *, canonical_underdots: bool = False) -> list[LeidenSegment]:
    """Recognize dot-below on a base letter even when other accents intervene."""
    if not canonical_underdots and "\u0323" not in text:
        return [LeidenSegment("plain", text)] if text else []
    segments: list[LeidenSegment] = []
    buf: list[str] = []
    for run in _combining_runs(text):
        # Complete precomposed dot-below characters may be ordinary letters in
        # phonetic transcription. Only callers with explicit editorial intent
        # opt in to canonical equivalence. Non-unclear runs stay unmodified.
        candidate = unicodedata.normalize("NFD", run) if canonical_underdots else run
        if "\u0323" in candidate[1:] and not unicodedata.category(candidate[0]).startswith("M"):
            if buf:
                segments.append(LeidenSegment("plain", "".join(buf)))
                buf = []
            segments.append(LeidenSegment("unclear", _strip_underdots(candidate)))
            continue
        buf.append(run)
    if buf:
        segments.append(LeidenSegment("plain", "".join(buf)))
    return segments


def _edition_lines(edition: LeidenEdition) -> list[list[tuple[str, str]]]:
    lines: list[list[tuple[str, str]]] = [[]]
    for seg in edition.segments:
        if seg.kind == "lost":
            lines[-1].append(("lost", ""))
            continue
        parts = seg.text.split("\n")
        for i, part in enumerate(parts):
            if part:
                lines[-1].append((seg.kind, part))
            if i < len(parts) - 1:
                lines.append([])
    return [line for line in lines if line]


def _line_width(line: list[tuple[str, str]], size: int, gap_w: int, preferred: str | None) -> int:
    total = 0
    for kind, text in line:
        total += int(gap_w * 1.7) if kind == "lost" else _measure(text, size, preferred)[0]
    return total


def raster_leiden(
    edition: LeidenEdition,
    width: int,
    height: int,
    preferred: str | None,
    direction: str = "ltr",
) -> tuple[GlyphMask, list[tuple[int, int, int, int]]]:
    """Lay out an edition and return gap boxes for lost passages."""
    if not edition.plain.strip() and not any(seg.kind == "lost" for seg in edition.segments):
        raise ValueError("Leiden edition is empty")
    image = Image.new("L", (width, height), 0)
    draw = ImageDraw.Draw(image)
    lines = _edition_lines(edition)
    size = max(16, int(height * 0.16))
    gap_w = size
    for _ in range(16):
        widest = max((_line_width(line, size, gap_w, preferred) for line in lines), default=0)
        if widest <= width * 0.86 and size * len(lines) * 1.35 <= height * 0.82:
            break
        size = max(12, int(size * 0.9))
        gap_w = size
    line_gap = int(size * 1.35)
    block_h = line_gap * len(lines)
    y = (height - block_h) // 2
    gaps: list[tuple[int, int, int, int]] = []
    boxes: list[tuple[int, int, int, int]] = []
    draw_dir = "rtl" if direction == "rtl" else "ltr"
    for line in lines:
        total = _line_width(line, size, gap_w, preferred)
        x = max(8, (width - total) // 2)
        ordered = list(reversed(line)) if draw_dir == "rtl" else line
        if draw_dir == "rtl":
            x = min(width - 8, (width + total) // 2)
        for kind, text in ordered:
            if kind == "lost":
                lost_w = int(gap_w * 1.7)
                if draw_dir == "rtl":
                    x -= lost_w
                    gaps.append((x, y - size // 4, x + lost_w, y + size + size // 4))
                else:
                    gaps.append((x, y - size // 4, x + lost_w, y + size + size // 4))
                    x += lost_w
                continue
            lw, _ = _measure(text, size, preferred)
            if draw_dir == "rtl":
                x -= lw
                _draw_run(draw, text, (x, y), size, preferred, "rtl")
                boxes.append((x, y, x + lw, y + size))
            else:
                _draw_run(draw, text, (x, y), size, preferred, "ltr")
                boxes.append((x, y, x + lw, y + size))
                x += lw
            if kind in {"superfluous", "erased"} and boxes:
                x0, y0, x1, y1 = boxes[-1]
                draw.line((x0, (y0 + y1) // 2, x1, (y0 + y1) // 2), fill=220, width=max(2, size // 16))
            if kind in {"restored", "supplied", "corrected", "abbreviation"} and boxes:
                x0, _y0, x1, y1 = boxes[-1]
                draw.line((x0, y1 + 2, x1, y1 + 2), fill=160, width=1)
            if kind == "unclear" and boxes:
                x0, _y0, x1, y1 = boxes[-1]
                cx = (x0 + x1) // 2
                draw.ellipse((cx - 1, y1 + 2, cx + 2, y1 + 5), fill=200)
        y += line_gap
    mask = np.asarray(image, dtype=np.float32) / 255.0
    mask = gaussian_filter(mask, sigma=0.4)
    return GlyphMask(mask=np.clip(mask, 0, 1), width=width, height=height, baseline_boxes=boxes), gaps


def apply_lacunae(
    rgb: np.ndarray,
    height: np.ndarray,
    gaps: list[tuple[int, int, int, int]],
    seed: int = 5,
    clay: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Turn lost passages into weathered chips or eroded clay."""
    if not gaps:
        return rgb, height
    h, w = height.shape
    rgb = rgb.copy()
    height = height.copy()
    for i, (x0, y0, x1, y1) in enumerate(gaps):
        x0 = max(0, x0)
        y0 = max(0, y0)
        x1 = min(w, x1)
        y1 = min(h, y1)
        if x1 <= x0 or y1 <= y0:
            continue
        gh, gw = y1 - y0, x1 - x0
        noise = fbm(gh, gw, seed + 17 * i, octaves=4, scale=10)
        chip = np.clip((noise - 0.38) * 2.2, 0, 1)
        chip = gaussian_filter(chip, sigma=0.8)
        if clay:
            rgb[y0:y1, x0:x1] *= (1.0 - 0.35 * chip)[..., None]
            height[y0:y1, x0:x1] -= 0.10 * chip
        else:
            broken = np.array([0.28, 0.26, 0.24], dtype=np.float32)
            patch = rgb[y0:y1, x0:x1]
            rgb[y0:y1, x0:x1] = patch * (1.0 - 0.88 * chip)[..., None] + broken * (0.88 * chip)[..., None]
            height[y0:y1, x0:x1] -= 0.32 * chip
    return np.clip(rgb, 0, 1), height
