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
# Official endpoints: OPENAI_API_KEY, ANTHROPIC_API_KEY, GEMINI_API_KEY, or LAPIDARY_VISION_API_KEY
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

### Reading reports: two sources, not one score

By default, `lapidary read` processes the image on your computer. If you explicitly set
`--vision-provider`, Lapidary also sends the enhanced inscription image to the configured
endpoint (including a local server if you configured one). Only use images you are allowed
to send there; a hosted provider may charge for the call.

**Vision endpoint and credential safety:** `OPENAI_API_KEY`, `ANTHROPIC_API_KEY` and
`GEMINI_API_KEY` are usable only for their corresponding official HTTPS origins
(`api.openai.com`, `api.anthropic.com`, `generativelanguage.googleapis.com`, port 443).
For an OpenAI-compatible provider or a URL outside the corresponding official HTTPS origin, set an explicit
`LAPIDARY_VISION_API_KEY` issued for that endpoint; vendor environment keys are not
reused there. The compatible provider requires an explicit base URL. A local service
may use loopback HTTP (`localhost`, `127.0.0.1` or `[::1]`); other endpoints require
HTTPS. Local requests bypass proxies. Use only a trusted local service and endpoint.

URL user information, query strings and fragments are not accepted. Redirects are refused,
and HTTP/network errors omit the request URL and provider response body. Gemini
uses the `x-goog-api-key` request header, not a URL parameter (see the
[Google API reference](https://ai.google.dev/api)); provide a model ID, not a URL
or path. Existing custom-endpoint users must provide a dedicated key and use the
final endpoint directly instead of a redirecting URL.

The JSON report keeps the offline reading at the top level (`mode: "offline"`).
`unicode`, `transliteration`, `script`, `direction`, `notes`, `confidence`, and `glyphs`
all describe that same template match. Its confidence score is not the probability that
a model's transcription is correct. If enabled, the separate `vision` object contains
the provider's proposed script, transcription, transliteration, translation, and notes.
Neither reading is a verified scholarly transcription. An empty string means that field
was not returned or was left blank.

**Migration from 0.8.0:** clients that previously read the model text from top-level
`unicode` must use `vision.transcription` when present, rather than treating the offline
score as evidence for that text. Check `vision` for presence instead of testing
`mode == "vision"`. The overlay marks offline glyphs; `read --speak` uses the offline
text and script. With `--json`, speech status goes to stderr so stdout stays valid JSON.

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
