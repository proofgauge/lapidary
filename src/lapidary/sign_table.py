"""Paleographic sign tables for working epigraphers."""

from __future__ import annotations

import json
from pathlib import Path
from xml.sax.saxutils import escape

from PIL import Image, ImageDraw

from lapidary.catalog import get_script
from lapidary.fonts import cjk_font, pil_font
from lapidary.reader import script_charset
from lapidary.transliterate import reverse_phonetic
from lapidary.vector_scripts import ORACLE_READINGS

PERIODS = {
    "qumran-hebrew": "Qumran / Herodian, 2nd c. BCE–1st c. CE",
    "paleo-hebrew": "Iron Age to Qumran Paleo-Hebrew",
    "syriac": "Estrangela, early centuries CE",
    "geez": "Aksumite and later Classical Ethiopic",
    "oracle-bone": "Late Shang, c. 1250–1050 BCE",
    "phoenician": "Iron Age Phoenician",
    "aramaic": "Achaemenid Imperial Aramaic",
    "samaritan": "Samaritan Pentateuch tradition",
}


def sign_rows(script: str) -> list[dict[str, str]]:
    info = get_script(script)
    script = info.id
    rows: list[dict[str, str]] = []
    if info.kind == "undeciphered":
        chars = script_charset(script) or []
        if info.font_key == "svg":
            if script == "rongorongo":
                chars = [f"RR{i:02d}" for i in range(1, 9)]
            else:
                chars = [f"IN{i:02d}" for i in range(1, 8)]
        for ch in chars:
            rows.append(
                {
                    "glyph": ch,
                    "id": ch if info.font_key == "svg" else f"U+{ord(ch):04X}",
                    "direction": info.default_direction,
                    "period": PERIODS.get(script, "see catalog"),
                    "transliteration": "undeciphered",
                    "phonetic": "undeciphered",
                }
            )
        return rows
    chars = script_charset(script)
    if script == "oracle-bone":
        chars = list(ORACLE_READINGS)
    for ch in chars:
        reading = reverse_phonetic(script, ch)
        ident = ch if script in {"oracle-bone", "rongorongo", "indus"} else f"U+{ord(ch):04X}"
        rows.append(
            {
                "glyph": ch,
                "id": ident,
                "direction": info.default_direction,
                "period": PERIODS.get(script, info.description),
                "transliteration": reading,
                "phonetic": reading,
            }
        )
    return rows


def write_sign_table(
    script: str,
    png: str | Path | None = None,
    svg: str | Path | None = None,
    json_path: str | Path | None = None,
) -> dict[str, str]:
    info = get_script(script)
    rows = sign_rows(info.id)
    payload = {
        "script": info.id,
        "name": info.name,
        "direction": info.default_direction,
        "kind": info.kind,
        "signs": rows,
    }
    written: dict[str, str] = {}
    if json_path:
        path = Path(json_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        written["json"] = str(path)
    if svg:
        path = Path(svg)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(_svg(info.name, rows), encoding="utf-8")
        written["svg"] = str(path)
    if png:
        path = Path(png)
        path.parent.mkdir(parents=True, exist_ok=True)
        _png(info, rows).save(path)
        written["png"] = str(path)
    return written


def _svg(title: str, rows: list[dict[str, str]]) -> str:
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="900" height="{80 + 28 * len(rows)}">',
        "<rect width='100%' height='100%' fill='#f4efe4'/>",
        f"<text x='24' y='36' font-size='22'>{escape(title)} sign table</text>",
    ]
    y = 68
    for row in rows:
        line = f"{row['glyph']}  {row['id']}  {row['direction']}  {row['transliteration']}  {row['phonetic']}"
        parts.append(f"<text x='24' y='{y}' font-size='16'>{escape(line)}</text>")
        y += 28
    parts.append("</svg>")
    return "\n".join(parts)


def _png(info, rows: list[dict[str, str]]) -> Image.Image:
    cols = 6
    cell_w, cell_h = 140, 92
    n = max(1, len(rows))
    grid_rows = (n + cols - 1) // cols
    image = Image.new("RGB", (cols * cell_w + 40, 70 + grid_rows * cell_h), (244, 239, 228))
    draw = ImageDraw.Draw(image)
    draw.text((20, 16), f"{info.name}  ·  {info.default_direction}", font=pil_font("serif", 22), fill=(32, 28, 24))
    glyph_font = None
    if info.font_key not in {"svg", "paleo", "oracle"}:
        try:
            glyph_font = pil_font(info.font_key, 28)
        except Exception:
            glyph_font = cjk_font(28)
    label = pil_font("sans", 12)
    for i, row in enumerate(rows):
        r, c = divmod(i, cols)
        x = 20 + c * cell_w
        y = 56 + r * cell_h
        draw.rectangle((x, y, x + cell_w - 10, y + cell_h - 10), outline=(90, 80, 70))
        shown = row["glyph"] if len(row["glyph"]) <= 6 else row["id"]
        draw.text((x + 8, y + 8), shown, font=glyph_font or label, fill=(24, 20, 16))
        draw.text((x + 8, y + 46), row["id"], font=label, fill=(60, 52, 44))
        draw.text((x + 8, y + 62), row["transliteration"][:16], font=label, fill=(60, 52, 44))
    return image
