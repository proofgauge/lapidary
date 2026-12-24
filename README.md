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
| `old_persian` | Old Persian cuneiform | limestone |
| `runic` | Elder Futhark | dark granite, carved |
| `greek` | Polytonic and epigraphic Greek | marble or parchment |
| `latin` | Roman lapidary capitals | marble, V-cut |
| `phoenician` | Phoenician | limestone |
| `aramaic` | Imperial Aramaic | papyrus ink |
| `brahmi` | Ashokan Brahmi | sandstone |
| `linear_a` | Linear A (undeciphered) | Minoan clay |
| `linear_b` | Linear B | clay |
| `phaistos` | Phaistos Disc (undeciphered) | terracotta stamp, spiral layout |
| `cypriot` | Cypriot syllabary | limestone |
| `ugaritic` | Ugaritic alphabetic cuneiform | clay |
| `ogham` | Ogham | granite standing stone |
| `old_italic` | Old Italic / Etruscan | limestone |
| `gothic` | Gothic | parchment |
| `coptic` | Coptic | papyrus |
| `old_turkic` | Old Turkic (Orkhon) | granite |
| `anatolian` | Anatolian Hieroglyphs | basalt |
| `kharoshthi` | Kharoshthi | sandstone, right to left |
| `lycian` | Lycian | limestone |
| `lydian` | Lydian | marble, right to left |
| `carian` | Carian | limestone |
| `old_south_arabian` | Old South Arabian | limestone |
| `old_north_arabian` | Old North Arabian | sandstone |
| `nabataean` | Nabataean | sandstone |
| `palmyrene` | Palmyrene | limestone |
| `hatran` | Hatran | limestone |
| `meroitic` | Meroitic cursive | sandstone |
| `glagolitic` | Glagolitic | parchment |
| `old_hungarian` | Old Hungarian rovás | wood, right to left |
| `avestan` | Avestan | parchment |
| `pahlavi` | Inscriptional Pahlavi | limestone |
| `parthian` | Inscriptional Parthian | limestone |
| `samaritan` | Samaritan | parchment |
| `elymaic` | Elymaic | limestone |
| `manichaean` | Manichaean | parchment |
| `old_sogdian` | Old Sogdian | parchment |
| `sogdian` | Sogdian | parchment |
| `old_permic` | Old Permic | parchment |
| `tifinagh` | Tifinagh | sandstone |
| `psalter_pahlavi` | Psalter Pahlavi | parchment |
| `qumran-hebrew` | Qumran Square Hebrew — Hasmonean (`1QIsa^a`) & Herodian (`1QM`) (`hebrew`, `dss`) | Blind-ruled Qumran scroll parchment |
| `paleo-hebrew` | Paleo-Hebrew vector letters (`old-hebrew`) | Qumran scroll parchment |
| `syriac` | Syriac Estrangela | parchment |
| `geez` | Ge'ez / Classical Ethiopic | parchment |
| `oracle-bone` | Shang oracle-bone vector graphs | wood, vertical columns from the right |
| `rongorongo` | Rongorongo vector signs (undeciphered) | wood |
| `indus` | Indus-style vector signs (undeciphered) | steatite |

Every Unicode preset is checked for missing glyphs. Brahmi, Kharoshthi, and Samaritan are drawn as shaped text, so vowel signs join their consonants. Undeciphered scripts are labelled as undeciphered; Linear A `KU-RO` is glossed only as the conventional accounting term “total”.

## CLI

```bash
lapidary list-scripts
lapidary list-presets --script egyptian
lapidary fonts-check

# Transliterate English, Romaji, or kana
lapidary transliterate --script runic --text "LAPIDARY"
lapidary transliterate --script egyptian --text "クレオパトラ" --json
lapidary render --script egyptian --text "CLEOPATRA" --transliterate --cartouche --out cleopatra.png

# Leiden+ lacunae, scale bar, and EpiDoc
lapidary render --script latin --text "SENATVS [POPVLVS]QVE [[ROMANVS]] <SPQR> {X} [---]" \
  --leiden --scale-bar --width-mm 120 --epidoc spqr.xml --out lacuna.png

# RTI: eight raking lights, normal map, 16-bit depth, and a self-contained HTML viewer
lapidary rti --script greek --preset gnothi-seauton --out-dir rti/
lapidary rti --script latin --preset spqr --html rti-viewer.html

# Photo analysis: enhancement, vector tracing, and JSON metadata
lapidary analyze --in inscription.jpg --out-enhanced enhanced.png --out-svg tracing.svg --out-json tracing.json

# Offline inscription reader: Unicode, reverse transliteration, confidence, overlay
lapidary read --in blessing.png --script egyptian --out-json reading.json --out-overlay reading.png
lapidary read --in spqr.png --script auto --direction auto --out-overlay spqr-read.png

# Optional vision model for a worn photograph. Keys come from the environment.
# OPENAI_API_KEY, ANTHROPIC_API_KEY, GEMINI_API_KEY, or LAPIDARY_VISION_API_KEY
lapidary read --in worn.jpg --vision-provider openai --target-lang ja --out-json worn.json
lapidary read --in worn.jpg --vision-provider openai-compatible \
  --vision-base-url http://127.0.0.1:8000/v1 --vision-model local-vision --target-lang en

# Reconstructed pronunciation. Offline WAV works without espeak; the formant fallback is built in.
lapidary speak --script egyptian --preset ankh-wedja-seneb --out blessing.wav --reverb temple
lapidary speak --script latin --text "SPQR" --out spqr.wav --json
lapidary speak --script greek --preset gnothi-seauton --rate 0.85 --out delphi.wav
lapidary speak --script linear_a --preset ht13 --json

# Plug in OpenAI TTS, Kokoro, or any local OpenAI-compatible /v1/audio/speech server
lapidary speak --script egyptian --text "ankh wedja seneb" --tts-provider openai --tts-voice alloy --out egyptian.wav
lapidary speak --script latin --preset spqr --tts-provider openai-compatible \
  --tts-base-url http://127.0.0.1:8880/v1 --tts-model kokoro --tts-voice af_heart --out spqr-kokoro.wav

# One command: read the stone, then hear the conventional pronunciation
lapidary read --in blessing.png --script egyptian --speak blessing.wav --reverb temple --out-overlay blessing-read.png

# Polychromy and physical weathering
lapidary render --script latin --preset spqr --pigment cinnabar --pigment-wear 0.35 \
  --cracks 0.3 --chips 0.25 --lichen 0.2 --water-streaks 0.4 --out painted.png

# Academic epigraphic drawing
lapidary drawing --script latin --text "SENATVS [---] POPVLVSQVE" --leiden --svg drawing.svg --out drawing.png
lapidary render --script latin --preset spqr --surface drawing --out drawing.png

# Museum rubbing, wet-paper squeeze, and reading direction
lapidary render --script latin --preset spqr --surface rubbing --out rubbing.png
lapidary render --script latin --preset spqr --surface squeeze --out squeeze.png
lapidary render --script phoenician --preset ahiram --direction rtl --out ahiram.png
lapidary render --script qumran-hebrew --preset isaiah-scroll --out isaiah.png
lapidary render --script hebrew --text "חֲזוֹן ישעיהו" --period hasmonean --out hasmonean.png
lapidary render --script qumran-hebrew --preset war-scroll --period herodian --out herodian.png
lapidary render --script greek --preset greek-uncial --period uncial-4c --out sinaiticus.png
lapidary render --script qumran-hebrew --text "חֲזוֹן" --period masoretic --vocalization pointed --out pointed.png
lapidary render --script paleo-hebrew --preset paleo-yhwh --surface dead-sea-parchment --out yhwh.png
lapidary render --script latin --text "SENATVS (POPVLVS) Ạ [---]" --leiden --scale-bar-mm 120 --out plate.png
lapidary epidoc --script latin --text "SENATVS [POPVLVS] [---]" --leiden --out edition.xml
lapidary sign-table qumran-hebrew --png signs.png --svg signs.svg --json signs.json
lapidary studio --host 127.0.0.1 --port 8775 --no-open
lapidary render --script egyptian --preset ankh-wedja-seneb --direction vertical --out columns.png
lapidary render --script greek --preset bous-greek --direction boustrophedon --out bous.png

# Still inscription
lapidary render --script egyptian --preset ankh-wedja-seneb --out blessing.png
lapidary render --script cuneiform --preset shulgi-bagara --surface clay --out tablet.png
lapidary render --script old_persian --preset darius-king --out darius.png
lapidary render --script linear_b --preset potnia-athana --out linear-b.png
lapidary render --script brahmi --preset devanampiya --out ashoka.png
lapidary render --script phaistos --preset phaistos-side-a --out disc.png

# Royal cartouche, horizontal or vertical
lapidary render --script egyptian --text "𓇳𓎟𓁦" --cartouche --orient horizontal --out cartouche.png
lapidary render --script egyptian --preset ankh-wedja-seneb --cartouche --orient vertical --out cartouche-v.png

# Rosetta-style trilingual stele
lapidary stele --out stele.png --surface granodiorite

# Fast preview
lapidary render --script runic --preset ek-erilaz --preview --out preview.png

# Composite onto a photo with a destination quad
lapidary render --script greek --preset greek-ink --technique ink --surface notebook \
  --background page.jpg --quad 120,80,900,90,880,640,110,630 --out page-inscribed.png

# Torchlight sweep and stroke-by-stroke reveal
lapidary animate --script egyptian --preset ankh-wedja-seneb --mode torch --fps 24 --seconds 3 --out torch.mp4
lapidary animate --script cuneiform --preset shulgi-bagara --mode reveal --fps 12 --out reveal.mp4
lapidary video --script cuneiform --preset shulgi-bagara --fps 24 --seconds 3 --out sweep.mp4

# Print-ready 300 DPI PNG and vector SVG
lapidary export-print --script latin --preset spqr --png spqr-300dpi.png --svg spqr.svg --dpi 300

# 3D-printable watertight meshes
lapidary export-stl --script cuneiform --preset shulgi-bagara --shape plaque --hanging-hole \
  --export-stl tablet.stl --width-mm 120 --height-mm 90 --thickness-mm 8 --depth-mm 1.6
lapidary export-stl --script phaistos --preset phaistos-side-a --shape disc \
  --export-stl disc.stl --diameter-mm 90 --thickness-mm 7
lapidary export-stl --script cuneiform --preset shulgi-bagara --shape cylinder-seal \
  --export-stl seal.stl --radius-mm 12 --length-mm 28
lapidary export-stl --script cuneiform --preset shulgi-bagara --shape cushion-tablet \
  --export-stl cushion.stl
lapidary export-stl --script egyptian --preset ankh-wedja-seneb --shape obelisk \
  --export-stl obelisk.stl --height-mm 140

# PBR binary glTF for Blender, Three.js, and Quick Look
lapidary export-3d --script cuneiform --preset shulgi-bagara --shape cushion-tablet \
  --pigment ochre --glb tablet.glb
lapidary export-3d --script egyptian --preset ankh-wedja-seneb --shape obelisk --glb obelisk.glb
```

`--mode raised` lifts the signs instead of cutting them in. `--bevel-mm` chamfers a plaque rim. `--hanging-hole` opens a through-hole near the top of a plaque. Meshes are closed solids intended for Bambu Studio, PrusaSlicer, or Cura.

Animate and video FPS choices: 4, 8, 12, 24, 30, 60. `--mode` for `animate` is `torch`, `reveal`, or `both`.

### Text origin and exported metadata

Without `--text`, a named `--preset` (or the script's default preset) supplies the
inscription text and catalog title, transliteration, gloss, source, and notes.
These are catalog attributions, not independently verified readings or facsimiles.
Lapidary generates an illustration and may normalize, reconstruct, or stylize its text.
If a phonetic conversion or decorative cipher is applied to preset text, its output
has separate generated provenance rather than the original catalog attribution.

With `--text` (even if identical to a preset's text), the inscription is user-supplied.
A simultaneous `--preset` still supplies rendering defaults (including layout,
direction, period, technique, and surface where not explicitly overridden), but the
export must not attach the preset's historical title, reference or translation to the
user's text. The user's actual historical source is unverified. An independently
generated transliteration can still be returned where supported.

The library records this distinction in `RenderResult.text_origin`
(`catalog`, `catalog-derived` for converted preset input, `user-supplied`, or
`procedural` for the built-in stele composite), `content_preset_id` (input preset,
if any), `style_preset_id`, `title`, `source`, `source_notes` and `text_conversion`.
The conversion label distinguishes phonetic conversion from non-historical ciphers.
Use `source_description` for a human-readable provenance label. EpiDoc and
SVG exports take provenance from the rendered result rather than a later request.
This does not authenticate real-source readings or validate restoration claims.

### Leiden input and display editions

For Greek uncial and Greek/Latin scriptio continua, Leiden markup is parsed before
display normalization so supplied, erased, corrected, abbreviation, lost and unclear
segments survive. In these protected paths, a simple nonempty parenthesized group
is also detected automatically as a Leiden abbreviation (use `--leiden` to request
Leiden explicitly). This syntax is ambiguous with literal parentheses: it is
interpreted editorially in these paths, not as literal punctuation. An underdot is
recognized on a base letter even when other combining accents intervene; this is
not general grapheme segmentation. Fully precomposed dot-below letters such as
`Ạ` or `Ṣ` can be normal text or scholarly phonetic transcription; they are not
automatically treated as uncertainty. On explicit `--leiden` input for Latin or
Greek, their canonical decomposition is recognized as an editorial underdot.
The original input is kept in `RenderResult.leiden`; the typed
`leiden_edition` contains the original input, the normalized/converted rendering
segments and a human-readable display label. EpiDoc exports those segment contents
and retains the original input in a separate editorial note. Drawing SVG uses the
same display edition. A generated transliteration is not a scholarly reading,
and the display label is not a lossless interchange format for editorial markup.

This protects the listed normalization paths and the segment-based transliteration
path; it is not a full Leiden parser, a reconstruction of missing characters, or a
claim that the marked rendering reproduces specialist uncial handwriting.
Other scripts' whole-string normalization (including Hebrew word-final forms and
scriptio continua) is not generalized here; nested markings and unbracketed inline
ellipsis parsing also remain outside this change.

## Library

```python
from lapidary import RenderRequest, render_still

result = render_still(RenderRequest(script="egyptian", text="𓇳𓎟𓁦", cartouche=True))
print(result.transliteration, result.gloss_en, result.gloss_ja)
```

## Tests

```bash
lapidary proof --out-dir proofs --v2
lapidary proof --out-dir proofs --v3
lapidary proof --out-dir proofs --v4
lapidary proof --out-dir proofs --v6
lapidary read --in proofs/spqr.png --script latin --out-overlay proofs/spqr-read.png
lapidary speak --script egyptian --text "ankh wedja seneb" --reverb temple --out proofs/ankh.wav

ruff check src tests
pytest
```

## License

Code is MIT. Bundled Noto fonts remain under the SIL Open Font License 1.1.
