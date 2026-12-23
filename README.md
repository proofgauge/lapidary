# lapidary

CPU-first Python library and CLI that inscribes **real ancient scripts** and **authentic undeciphered scripts** onto physical surfaces: clay tablets, weathered stone, papyrus, parchment, and notebook paper.

Glyphs are cut, pressed, stamped, or absorbed into the material. Lighting uses the surface heightfield, so carved grooves cast micro-shadows that move when the light moves.

## Install

```bash
python3 -m pip install -e ".[dev]"
```

Runtime needs Python 3.11+, NumPy, Pillow, SciPy, and fontTools. Video export needs `ffmpeg`.

Bundled fonts are Noto faces under the SIL Open Font License 1.1. See `src/lapidary/data/fonts/OFL.txt`.

## Scripts

| Id | Script | Surface default |
| --- | --- | --- |
| `egyptian` | Egyptian hieroglyphs | weathered sandstone, V-cut |
| `cuneiform` | Sumero-Akkadian cuneiform | baked clay, reed-stylus impression |
| `runic` | Elder Futhark | dark granite, carved |
| `greek` | Polytonic and epigraphic Greek | marble or parchment |
| `latin` | Roman lapidary capitals | marble, V-cut |
| `phoenician` | Phoenician | limestone |
| `aramaic` | Imperial Aramaic | papyrus ink |
| `linear_a` | Linear A (undeciphered) | Minoan clay |
| `phaistos` | Phaistos Disc (undeciphered) | terracotta stamp |
| `cypriot` | Cypriot syllabary | limestone |
| `rongorongo` | Rongorongo vector signs (undeciphered) | wood |
| `indus` | Indus-style vector signs (undeciphered) | steatite |

Every Unicode preset is checked for missing glyphs. Undeciphered scripts are labelled as undeciphered; Linear A `KU-RO` is glossed only as the conventional accounting term “total”.

## CLI

```bash
lapidary list-scripts
lapidary list-presets --script egyptian
lapidary fonts-check

# Still inscription
lapidary render --script egyptian --preset ankh-wedja-seneb --out blessing.png
lapidary render --script cuneiform --preset shulgi-bagara --surface clay --out tablet.png
lapidary render --script linear_a --preset ht13 --out ht13.png
lapidary render --script phaistos --preset phaistos-side-a --out disc.png

# Fast preview
lapidary render --script runic --preset ek-erilaz --preview --out preview.png

# Composite onto a photo with a destination quad
lapidary render --script greek --preset gnothi-seauton \
  --background wall.jpg --quad 120,80,900,90,880,640,110,630 --out wall.png

# Animated reveal and raking-light sweep
lapidary video --script cuneiform --preset shulgi-bagara --fps 24 --seconds 3 --out reveal.mp4

# Print-ready 300 DPI PNG and vector SVG
lapidary export-print --script latin --preset spqr --png spqr-300dpi.png --svg spqr.svg --dpi 300

# 3D-printable watertight tablet
lapidary export-stl --script cuneiform --preset shulgi-bagara \
  --export-stl tablet.stl --obj tablet.obj \
  --width-mm 120 --height-mm 90 --thickness-mm 8 --depth-mm 1.6 --mode engrave
```

`--mode raised` lifts the signs instead of cutting them in. `--bevel-mm` chamfers the tablet rim. Meshes are closed solids intended for Bambu Studio, PrusaSlicer, or Cura.

FPS choices: 4, 8, 12, 24, 30, 60.

## Library

```python
from lapidary import RenderRequest, render_still

result = render_still(RenderRequest(script="egyptian", preset="nebmaatre"))
print(result.transliteration, result.gloss_en, result.gloss_ja)
```

## Tests

```bash
ruff check src tests
pytest
```

## License

Code is MIT. Bundled Noto fonts remain under the SIL Open Font License 1.1.
