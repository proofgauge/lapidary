"""Command-line interface for lapidary."""

from __future__ import annotations

import argparse
import sys

from lapidary.analyze import analyze_photo
from lapidary.catalog import get_preset, list_presets, list_scripts
from lapidary.drawing import drawing_svg, write_drawing_svg
from lapidary.epidoc import write_epidoc
from lapidary.fonts import FONT_FILES, font_path, looks_like_tofu, missing_glyphs
from lapidary.glb import write_glb
from lapidary.leiden import parse_leiden
from lapidary.mesh import is_watertight, write_obj, write_stl
from lapidary.perspective import save_rgb
from lapidary.pipeline import RenderRequest, render_still
from lapidary.printexport import save_print_png, write_svg
from lapidary.proof import write_proofs
from lapidary.reader import read_image, write_read_outputs
from lapidary.rti import write_rti
from lapidary.rti_html import write_rti_html
from lapidary.shapes import build_shape
from lapidary.speak import speak
from lapidary.transliterate import transliterate
from lapidary.video import ALLOWED_FPS, render_video
from lapidary.vision import transcribe_inscription

SHAPES = ["plaque", "disc", "phaistos-disc", "cylinder-seal", "cushion-tablet", "obelisk"]


def _add_render_flags(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--script", required=True, help="Script id, e.g. egyptian, cuneiform, linear_a")
    parser.add_argument("--preset", help="Scholarly preset id")
    parser.add_argument("--text", help="Override inscription text")
    parser.add_argument(
        "--surface",
        help="sandstone, clay, parchment, notebook, granodiorite, rubbing, squeeze, drawing, ...",
    )
    parser.add_argument("--technique", choices=["carve", "impress", "stamp", "ink"])
    parser.add_argument("--width", type=int, default=960)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--light", type=float, default=140.0, help="Light azimuth in degrees")
    parser.add_argument("--elevation", type=float, default=26.0)
    parser.add_argument("--background", help="Photo or frame to composite onto")
    parser.add_argument("--quad", help="Destination quad x1,y1,x2,y2,x3,y3,x4,y4")
    parser.add_argument("--preview", action="store_true", help="Fast low-resolution preview")
    parser.add_argument("--cartouche", action="store_true", help="Wrap the text in a royal cartouche")
    parser.add_argument("--orient", choices=["horizontal", "vertical"], default="horizontal")
    parser.add_argument("--layout", choices=["lines", "spiral", "cartouche", "stele"])
    parser.add_argument("--transliterate", action="store_true", help="Convert English, Romaji, or kana into the script")
    parser.add_argument(
        "--decorative-cipher",
        action="store_true",
        help="Non-historical cipher for undeciphered scripts",
    )
    parser.add_argument("--leiden", action="store_true", help="Render Leiden lacunae as weathered chips")
    parser.add_argument("--direction", choices=["ltr", "rtl", "vertical", "boustrophedon"])
    parser.add_argument("--scale-bar", action="store_true", help="Draw a physical cm/mm scale bar")
    parser.add_argument("--scale-bar-mm", type=float, help="Publication scale bar; value is the plate width in mm")
    parser.add_argument("--epidoc", help="Write an EpiDoc TEI XML file")
    parser.add_argument(
        "--period",
        help="Historical period, e.g. hasmonean, herodian, qumran, paleo, masoretic, uncial-4c, biblical-uncial",
    )
    parser.add_argument(
        "--vocalization",
        choices=["none", "pointed"],
        help="none strips medieval points; pointed keeps them",
    )
    parser.add_argument("--scriptio-continua", action="store_true", help="Drop word spaces and modern punctuation")
    parser.add_argument(
        "--pigment",
        choices=["none", "cinnabar", "egyptian-blue", "gold-leaf", "ochre"],
        default="none",
        help="Polychromy settled in the deepest carved grooves",
    )
    parser.add_argument("--pigment-wear", type=float, default=0.35, help="0 keeps pigment, 1 wears it off raised stone")
    parser.add_argument("--cracks", type=float, default=0.0, help="Physical crack amount, 0.0..1.0")
    parser.add_argument("--chips", type=float, default=0.0, help="Chipped edges and corners, 0.0..1.0")
    parser.add_argument("--lichen", type=float, default=0.0, help="Organic stone lichen patches, 0.0..1.0")
    parser.add_argument("--water-streaks", type=float, default=0.0, help="Vertical mineral rain runoff, 0.0..1.0")


def _request_from_args(args: argparse.Namespace) -> RenderRequest:
    return RenderRequest(
        script=args.script,
        preset=args.preset,
        text=args.text,
        surface=args.surface,
        technique=args.technique,
        width=args.width,
        height=args.height,
        seed=args.seed,
        light_azimuth=args.light,
        light_elevation=args.elevation,
        background=args.background,
        quad=args.quad,
        preview=args.preview,
        cartouche=args.cartouche,
        orient=args.orient,
        layout=args.layout,
        transliterate=args.transliterate,
        decorative_cipher=args.decorative_cipher,
        leiden=args.leiden,
        direction=args.direction,
        scale_bar=args.scale_bar,
        width_mm=getattr(args, "width_mm", 120.0),
        pigment=getattr(args, "pigment", "none"),
        pigment_wear=getattr(args, "pigment_wear", 0.35),
        cracks=getattr(args, "cracks", 0.0),
        chips=getattr(args, "chips", 0.0),
        lichen=getattr(args, "lichen", 0.0),
        water_streaks=getattr(args, "water_streaks", 0.0),
        period=getattr(args, "period", None),
        vocalization=None if getattr(args, "vocalization", None) in {None, "none"} else args.vocalization,
        scriptio_continua=getattr(args, "scriptio_continua", False),
        scale_bar_mm=getattr(args, "scale_bar_mm", None),
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="lapidary",
        description="Inscribe ancient and undeciphered scripts onto physical surfaces.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    render = sub.add_parser("render", help="Render a still PNG")
    _add_render_flags(render)
    render.add_argument("--out", required=True)
    render.add_argument("--dpi", type=int, default=0, help="If set, write a print-ready PNG at this DPI")
    render.add_argument("--width-mm", type=float, default=120.0, help="Physical width used by the scale bar")

    video = sub.add_parser("video", help="Render an MP4 reveal with raking light")
    _add_render_flags(video)
    video.add_argument("--out", required=True)
    video.add_argument("--fps", type=int, default=24, choices=sorted(ALLOWED_FPS))
    video.add_argument("--seconds", type=float, default=3.0)
    video.add_argument("--no-reveal", action="store_true")
    video.add_argument("--no-light-sweep", action="store_true")

    animate = sub.add_parser("animate", help="Torchlight sweep and/or stroke-by-stroke reveal")
    _add_render_flags(animate)
    animate.add_argument("--out", required=True)
    animate.add_argument("--fps", type=int, default=24, choices=sorted(ALLOWED_FPS))
    animate.add_argument("--seconds", type=float, default=3.0)
    animate.add_argument("--mode", choices=["torch", "reveal", "both"], default="both")

    stele = sub.add_parser("stele", help="Render a Rosetta-style trilingual stele")
    stele.add_argument("--out", required=True)
    stele.add_argument("--width", type=int, default=720)
    stele.add_argument("--height", type=int, default=1080)
    stele.add_argument("--surface", default="granodiorite")
    stele.add_argument("--seed", type=int, default=19)
    stele.add_argument("--light", type=float, default=138.0)

    export_print = sub.add_parser("export-print", help="Write a 300 DPI PNG and/or vector SVG")
    _add_render_flags(export_print)
    export_print.add_argument("--png", help="Print-ready PNG path")
    export_print.add_argument("--svg", help="Vector SVG path")
    export_print.add_argument("--dpi", type=int, default=300)
    export_print.add_argument("--print-width", type=int, default=2400)
    export_print.add_argument("--print-height", type=int, default=1800)

    export_stl = sub.add_parser("export-stl", help="Write a watertight STL or OBJ relief")
    _add_render_flags(export_stl)
    export_stl.add_argument("--export-stl", dest="stl_path", help="Output STL path")
    export_stl.add_argument("--obj", help="Optional OBJ path")
    export_stl.add_argument("--shape", choices=SHAPES, default="plaque")
    export_stl.add_argument("--width-mm", type=float, default=120.0)
    export_stl.add_argument("--height-mm", type=float, default=90.0)
    export_stl.add_argument("--thickness-mm", type=float, default=8.0)
    export_stl.add_argument("--depth-mm", type=float, default=1.6)
    export_stl.add_argument("--bevel-mm", type=float, default=1.2)
    export_stl.add_argument("--diameter-mm", type=float, default=90.0)
    export_stl.add_argument("--radius-mm", type=float, default=12.0)
    export_stl.add_argument("--length-mm", type=float, default=28.0)
    export_stl.add_argument("--hanging-hole", action="store_true")
    export_stl.add_argument("--mode", choices=["engrave", "raised"], default="engrave")
    export_stl.add_argument("--mesh-cols", type=int, default=160)
    export_stl.add_argument("--mesh-rows", type=int, default=120)

    sub.add_parser("list-scripts", help="List supported scripts")
    presets = sub.add_parser("list-presets", help="List scholarly presets")
    presets.add_argument("--script")

    fonts = sub.add_parser("fonts-check", help="Verify bundled fonts and preset glyphs")
    fonts.add_argument("--script")

    proof = sub.add_parser("proof", help="Write museum proof sheets")
    proof.add_argument("--out-dir", required=True)
    proof.add_argument("--v2", action="store_true", help="Write the v2 pinnacle proof sheets")
    proof.add_argument("--v3", action="store_true", help="Write the v3 archaeology proof sheet")
    proof.add_argument("--v4", action="store_true", help="Write the v4 museum and academic proof sheet")
    proof.add_argument("--v6", action="store_true", help="Write the v6 Dead Sea Scrolls and ancient-script sheet")

    epidoc = sub.add_parser("epidoc", help="Export an EpiDoc TEI XML edition")
    _add_render_flags(epidoc)
    epidoc.add_argument("--out", required=True)
    epidoc.add_argument("--width-mm", type=float, default=120.0)

    sign = sub.add_parser("sign-table", help="Write a paleographic sign table")
    sign.add_argument("script")
    sign.add_argument("--png")
    sign.add_argument("--svg")
    sign.add_argument("--json", dest="json_path")

    studio = sub.add_parser("studio", help="Open the local dark-mode studio")
    studio.add_argument("--host", default="127.0.0.1")
    studio.add_argument("--port", type=int, default=8775)
    studio.add_argument("--no-open", action="store_true")

    translit = sub.add_parser("transliterate", help="Transliterate English, Romaji, or kana into a script")
    translit.add_argument("--script", required=True)
    translit.add_argument("--text", required=True)
    translit.add_argument("--json", action="store_true")
    translit.add_argument("--decorative-cipher", action="store_true")

    rti = sub.add_parser("rti", help="Write an 8-azimuth RTI sheet, normal map, and 16-bit depth")
    _add_render_flags(rti)
    rti.add_argument("--out-dir", help="Directory for the RTI sheet, normals, and depth")
    rti.add_argument("--html", help="Self-contained interactive RTI viewer HTML")

    analyze = sub.add_parser("analyze", help="Enhance an inscription photo and trace epigraphic lines")
    analyze.add_argument("--in", dest="source", required=True, help="Input inscription photo")
    analyze.add_argument("--out-enhanced", help="Enhanced legibility image")
    analyze.add_argument("--out-svg", help="Vector epigraphic tracing SVG")
    analyze.add_argument("--out-json", help="Structured JSON metadata")
    analyze.add_argument("--width-mm", type=float, default=120.0)
    analyze.add_argument("--no-scale-bar", action="store_true")

    drawing = sub.add_parser("drawing", help="Write a publication-ready academic epigraphic drawing")
    _add_render_flags(drawing)
    drawing.add_argument("--out", help="PNG preview of the drawing")
    drawing.add_argument("--svg", required=True, help="Academic line-art SVG")
    drawing.add_argument("--width-mm", type=float, default=120.0)

    export_3d = sub.add_parser("export-3d", help="Write a PBR binary glTF museum mesh")
    _add_render_flags(export_3d)
    export_3d.add_argument("--glb", required=True, help="Output .glb path")
    export_3d.add_argument("--shape", choices=SHAPES, default="plaque")
    export_3d.add_argument("--width-mm", type=float, default=120.0)
    export_3d.add_argument("--height-mm", type=float, default=90.0)
    export_3d.add_argument("--thickness-mm", type=float, default=8.0)
    export_3d.add_argument("--depth-mm", type=float, default=1.6)
    export_3d.add_argument("--bevel-mm", type=float, default=1.2)
    export_3d.add_argument("--diameter-mm", type=float, default=90.0)
    export_3d.add_argument("--radius-mm", type=float, default=12.0)
    export_3d.add_argument("--length-mm", type=float, default=28.0)
    export_3d.add_argument("--hanging-hole", action="store_true")
    export_3d.add_argument("--mode", choices=["engrave", "raised"], default="engrave")
    export_3d.add_argument("--mesh-cols", type=int, default=96)
    export_3d.add_argument("--mesh-rows", type=int, default=72)

    reader = sub.add_parser("read", help="Read an inscription image offline, or with an optional vision model")
    reader.add_argument("--in", dest="source", required=True, help="Inscription image")
    reader.add_argument("--script", default="auto", help="Script id, or auto")
    reader.add_argument(
        "--direction",
        choices=["auto", "ltr", "rtl", "vertical", "boustrophedon"],
        default="auto",
    )
    reader.add_argument("--out-json", help="Write the reading as JSON")
    reader.add_argument("--out-overlay", help="Write an annotated overlay PNG")
    reader.add_argument("--speak", help="Also synthesize a WAV of the offline reading")
    reader.add_argument("--reverb", choices=["none", "temple", "cave"], default="none")
    reader.add_argument(
        "--tts-provider",
        choices=["offline", "espeak", "openai", "openai-compatible"],
        default="offline",
    )
    reader.add_argument("--tts-voice")
    reader.add_argument("--tts-model")
    reader.add_argument("--tts-base-url")
    reader.add_argument(
        "--vision-provider",
        choices=["openai", "anthropic", "gemini", "openai-compatible"],
        help="Send the enhanced image to the selected vision endpoint",
    )
    reader.add_argument("--vision-model")
    reader.add_argument(
        "--vision-base-url",
        help="Custom endpoint (HTTPS or loopback HTTP); needs LAPIDARY_VISION_API_KEY",
    )
    reader.add_argument("--target-lang", default="en", help="Modern translation language for the vision backend")
    reader.add_argument("--json", action="store_true", help="Print the reading as JSON")

    speaker = sub.add_parser("speak", help="Speak a reconstructed ancient pronunciation")
    speaker.add_argument("--script", required=True)
    speaker.add_argument("--text")
    speaker.add_argument("--preset")
    speaker.add_argument("--transliterate", action="store_true", help="Convert Latin, Romaji, or kana before speaking")
    speaker.add_argument("--out", help="Output 16-bit PCM WAV")
    speaker.add_argument(
        "--tts-provider",
        choices=["offline", "espeak", "openai", "openai-compatible"],
        default="offline",
    )
    speaker.add_argument("--tts-voice")
    speaker.add_argument("--tts-model")
    speaker.add_argument("--tts-base-url")
    speaker.add_argument("--reverb", choices=["none", "temple", "cave"], default="none")
    speaker.add_argument("--rate", type=float, default=1.0, help="Speech rate from 0.6 to 1.4")
    speaker.add_argument("--json", action="store_true")

    return parser


def cmd_list_scripts() -> int:
    for script in list_scripts():
        print(f"{script.id:20} {script.kind:12} {script.name}  [{script.unicode_block}]")
    return 0


def cmd_list_presets(script: str | None) -> int:
    for preset in list_presets(script):
        print(f"{preset.id:20} {preset.script:12} {preset.transliteration}")
        print(f"  EN: {preset.gloss_en}")
        print(f"  JA: {preset.gloss_ja}")
    return 0


def cmd_fonts_check(script: str | None) -> int:
    for key in FONT_FILES:
        path = font_path(key)
        print(f"font {key}: {path.name}")
    failures = 0
    for preset in list_presets(script):
        if preset.script in {"rongorongo", "indus", "paleo-hebrew", "oracle-bone"}:
            print(f"ok  {preset.id} (vector signs)")
            continue
        missing = missing_glyphs(preset.text)
        tofu = [ch for ch in preset.text if looks_like_tofu(ch)]
        if missing or tofu:
            failures += 1
            print(f"FAIL {preset.id}: missing={missing} tofu={tofu}")
        else:
            print(f"ok  {preset.id}")
    return 1 if failures else 0


def _write_mesh(args: argparse.Namespace, height) -> None:
    kwargs = {
        "width_mm": args.width_mm,
        "height_mm": args.height_mm,
        "thickness_mm": args.thickness_mm,
        "depth_mm": args.depth_mm,
        "mode": args.mode,
        "bevel_mm": args.bevel_mm,
        "mesh_cols": args.mesh_cols,
        "mesh_rows": args.mesh_rows,
        "hanging_hole": args.hanging_hole,
        "diameter_mm": args.diameter_mm,
        "radius_mm": args.radius_mm,
        "length_mm": args.length_mm,
    }
    mesh = build_shape(args.shape, height, **kwargs)
    if not is_watertight(mesh):
        raise RuntimeError("Generated mesh is not watertight")
    if args.stl_path:
        write_stl(args.stl_path, mesh)
        print(args.stl_path)
    if args.obj:
        write_obj(args.obj, mesh)
        print(args.obj)


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "list-scripts":
            return cmd_list_scripts()
        if args.command == "list-presets":
            return cmd_list_presets(args.script)
        if args.command == "fonts-check":
            return cmd_fonts_check(args.script)
        if args.command == "proof":
            paths = write_proofs(args.out_dir, v2=args.v2, v3=args.v3, v4=args.v4, v6=args.v6)
            for path in paths:
                print(path)
            return 0
        if args.command == "transliterate":
            result = transliterate(args.script, args.text, decorative_cipher=args.decorative_cipher)
            print(result.to_json() if args.json else result.table())
            return 0
        if args.command == "rti":
            if not args.out_dir and not args.html:
                parser.error("rti needs --out-dir and/or --html")
            req = _request_from_args(args)
            if args.out_dir:
                paths = write_rti(req, args.out_dir, elevation=args.elevation)
                for path in paths:
                    print(path)
            if args.html:
                print(write_rti_html(req, args.html))
            return 0
        if args.command == "read":
            result, rgb, enhanced = read_image(args.source, script=args.script, direction=args.direction)
            if args.vision_provider:
                # The offline score, boxes and direction describe the offline transcription only.
                result.vision = transcribe_inscription(
                    enhanced,
                    provider=args.vision_provider,
                    model=args.vision_model,
                    base_url=args.vision_base_url,
                    target_lang=args.target_lang,
                    script_hint=args.script,
                )
            write_read_outputs(result, rgb, out_json=args.out_json, out_overlay=args.out_overlay)
            if args.speak:
                spoken = speak(
                    result.script,
                    text=result.unicode,
                    out=args.speak,
                    tts_provider=args.tts_provider,
                    tts_voice=args.tts_voice,
                    tts_model=args.tts_model,
                    tts_base_url=args.tts_base_url,
                    reverb=args.reverb,
                )
                status_stream = sys.stderr if args.json else sys.stdout
                if spoken.pronunciation_status == "undeciphered":
                    print(spoken.notes, file=status_stream)
                elif spoken.wav:
                    print(spoken.wav, file=status_stream)
            if args.json:
                print(result.to_json())
            elif not args.out_json:
                if result.vision is not None:
                    print("Offline template reading:")
                print(result.unicode)
                print(result.transliteration)
                print(f"{result.script}  confidence={result.confidence:.3f}  direction={result.direction}")
                if result.vision is not None:
                    vision = result.vision
                    print(f"Vision interpretation ({vision['provider']}, {vision['model']}):")
                    print(vision["transcription"] or "(no transcription returned)")
                    for key in ("script", "transliteration", "translation", "notes"):
                        if vision[key]:
                            print(f"{key}: {vision[key]}")
            return 0
        if args.command == "speak":
            if not args.text and not args.preset:
                parser.error("speak needs --text or --preset")
            if not 0.6 <= args.rate <= 1.4:
                parser.error("speak --rate must be between 0.6 and 1.4")
            spoken = speak(
                args.script,
                text=args.text,
                preset=args.preset,
                do_transliterate=args.transliterate,
                out=args.out,
                tts_provider=args.tts_provider,
                tts_voice=args.tts_voice,
                tts_model=args.tts_model,
                tts_base_url=args.tts_base_url,
                reverb=args.reverb,
                rate=args.rate,
            )
            if args.json:
                print(spoken.to_json())
            else:
                print(spoken.pronunciation_status)
                print(spoken.notes)
                if spoken.ipa:
                    print(spoken.ipa)
                if spoken.wav:
                    print(spoken.wav)
            return 2 if spoken.pronunciation_status == "undeciphered" else 0
        if args.command == "analyze":
            if not args.out_enhanced and not args.out_svg and not args.out_json:
                parser.error("analyze needs --out-enhanced, --out-svg, and/or --out-json")
            meta = analyze_photo(
                args.source,
                out_enhanced=args.out_enhanced,
                out_svg=args.out_svg,
                out_json=args.out_json,
                width_mm=args.width_mm,
                scale_bar=not args.no_scale_bar,
            )
            print(f"lines={meta['line_count']} contrast={meta['contrast_score']:.4f}")
            for path in (args.out_enhanced, args.out_svg, args.out_json):
                if path:
                    print(path)
            return 0
        if args.command == "drawing":
            req = _request_from_args(args)
            req.surface = "drawing"
            req.width_mm = args.width_mm
            result = render_still(req)
            edition = parse_leiden(result.leiden) if result.leiden else None
            write_drawing_svg(
                args.svg,
                drawing_svg(result.mask, edition=edition, gaps=result.gaps, width_mm=args.width_mm),
            )
            print(args.svg)
            if args.out:
                save_rgb(args.out, result.rgb)
                print(args.out)
            if args.epidoc:
                write_epidoc(args.epidoc, result, req, width_mm=args.width_mm)
                print(args.epidoc)
            return 0
        if args.command == "export-3d":
            result = render_still(_request_from_args(args))
            kwargs = {
                "width_mm": args.width_mm,
                "height_mm": args.height_mm,
                "thickness_mm": args.thickness_mm,
                "depth_mm": args.depth_mm,
                "mode": args.mode,
                "bevel_mm": args.bevel_mm,
                "mesh_cols": args.mesh_cols,
                "mesh_rows": args.mesh_rows,
                "hanging_hole": args.hanging_hole,
                "diameter_mm": args.diameter_mm,
                "radius_mm": args.radius_mm,
                "length_mm": args.length_mm,
            }
            mesh = build_shape(args.shape, result.height, **kwargs)
            if not is_watertight(mesh):
                raise RuntimeError("Generated mesh is not watertight")
            print(write_glb(args.glb, mesh, result.rgb, result.height))
            return 0
        if args.command == "stele":
            result = render_still(
                RenderRequest(
                    script="egyptian",
                    layout="stele",
                    surface=args.surface,
                    width=args.width,
                    height=args.height,
                    seed=args.seed,
                    light_azimuth=args.light,
                )
            )
            save_rgb(args.out, result.rgb)
            print(args.out)
            return 0
        if args.command == "render":
            req = _request_from_args(args)
            result = render_still(req)
            if args.dpi:
                save_print_png(args.out, result.rgb, dpi=args.dpi)
            else:
                save_rgb(args.out, result.rgb)
            if args.epidoc:
                write_epidoc(args.epidoc, result, req, width_mm=args.width_mm)
                print(args.epidoc)
            print(args.out)
            return 0
        if args.command == "video":
            path = render_video(
                _request_from_args(args),
                args.out,
                fps=args.fps,
                seconds=args.seconds,
                reveal=not args.no_reveal,
                light_sweep=not args.no_light_sweep,
            )
            print(path)
            return 0
        if args.command == "animate":
            mode = args.mode
            path = render_video(
                _request_from_args(args),
                args.out,
                fps=args.fps,
                seconds=args.seconds,
                reveal=mode in {"reveal", "both"},
                light_sweep=mode in {"torch", "both"},
                torch=mode in {"torch", "both"},
                pan=False,
            )
            print(path)
            return 0
        if args.command == "export-print":
            if not args.png and not args.svg:
                parser.error("export-print needs --png and/or --svg")
            req = _request_from_args(args)
            req.width = args.print_width
            req.height = args.print_height
            result = render_still(req)
            if args.png:
                save_print_png(args.png, result.rgb, dpi=args.dpi)
                print(args.png)
            if args.svg:
                preset = get_preset(args.preset) if args.preset else None
                write_svg(
                    args.svg,
                    result.text,
                    result.script if result.script != "stele" else "latin",
                    title=preset.title if preset else result.script,
                    transliteration=result.transliteration,
                    gloss=result.gloss_en,
                )
                print(args.svg)
            return 0
        if args.command == "epidoc":
            req = _request_from_args(args)
            result = render_still(req)
            write_epidoc(args.out, result, req, width_mm=args.width_mm)
            print(args.out)
            return 0
        if args.command == "sign-table":
            from lapidary.sign_table import write_sign_table

            if not args.png and not args.svg and not args.json_path:
                import json as json_lib

                from lapidary.sign_table import sign_rows

                print(json_lib.dumps(sign_rows(args.script), ensure_ascii=False, indent=2))
                return 0
            written = write_sign_table(args.script, png=args.png, svg=args.svg, json_path=args.json_path)
            for path in written.values():
                print(path)
            return 0
        if args.command == "studio":
            from lapidary.studio import run_studio

            run_studio(host=args.host, port=args.port, open_browser=not args.no_open)
            return 0
        if args.command == "export-stl":
            if not args.stl_path and not args.obj:
                parser.error("export-stl needs --export-stl and/or --obj")
            result = render_still(_request_from_args(args))
            _write_mesh(args, result.height)
            return 0
    except Exception as exc:  # noqa: BLE001 - CLI boundary
        print(f"lapidary: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
