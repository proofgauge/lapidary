"""Command-line interface for lapidary."""

from __future__ import annotations

import argparse
import sys

from lapidary.catalog import get_preset, list_presets, list_scripts
from lapidary.fonts import FONT_FILES, font_path, looks_like_tofu, missing_glyphs
from lapidary.mesh import heightfield_mesh, is_watertight, write_obj, write_stl
from lapidary.perspective import save_rgb
from lapidary.pipeline import RenderRequest, render_still
from lapidary.printexport import save_print_png, write_svg
from lapidary.proof import write_proofs
from lapidary.video import ALLOWED_FPS, render_video


def _add_render_flags(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--script", required=True, help="Script id, e.g. egyptian, cuneiform, linear_a")
    parser.add_argument("--preset", help="Scholarly preset id")
    parser.add_argument("--text", help="Override inscription text")
    parser.add_argument("--surface", help="sandstone, clay, parchment, notebook, ...")
    parser.add_argument("--technique", choices=["carve", "impress", "stamp", "ink"])
    parser.add_argument("--width", type=int, default=960)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--light", type=float, default=140.0, help="Light azimuth in degrees")
    parser.add_argument("--elevation", type=float, default=26.0)
    parser.add_argument("--background", help="Photo or frame to composite onto")
    parser.add_argument("--quad", help="Destination quad x1,y1,x2,y2,x3,y3,x4,y4")
    parser.add_argument("--preview", action="store_true", help="Fast low-resolution preview")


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

    video = sub.add_parser("video", help="Render an MP4 reveal with raking light")
    _add_render_flags(video)
    video.add_argument("--out", required=True)
    video.add_argument("--fps", type=int, default=24, choices=sorted(ALLOWED_FPS))
    video.add_argument("--seconds", type=float, default=3.0)
    video.add_argument("--no-reveal", action="store_true")
    video.add_argument("--no-light-sweep", action="store_true")

    export_print = sub.add_parser("export-print", help="Write a 300 DPI PNG and/or vector SVG")
    _add_render_flags(export_print)
    export_print.add_argument("--png", help="Print-ready PNG path")
    export_print.add_argument("--svg", help="Vector SVG path")
    export_print.add_argument("--dpi", type=int, default=300)
    export_print.add_argument("--print-width", type=int, default=2400)
    export_print.add_argument("--print-height", type=int, default=1800)

    export_stl = sub.add_parser("export-stl", help="Write a watertight STL or OBJ relief tablet")
    _add_render_flags(export_stl)
    export_stl.add_argument("--export-stl", dest="stl_path", help="Output STL path")
    export_stl.add_argument("--obj", help="Optional OBJ path")
    export_stl.add_argument("--width-mm", type=float, default=120.0)
    export_stl.add_argument("--height-mm", type=float, default=90.0)
    export_stl.add_argument("--thickness-mm", type=float, default=8.0)
    export_stl.add_argument("--depth-mm", type=float, default=1.6)
    export_stl.add_argument("--bevel-mm", type=float, default=1.2)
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

    return parser


def cmd_list_scripts() -> int:
    for script in list_scripts():
        print(f"{script.id:12} {script.kind:12} {script.name}  [{script.unicode_block}]")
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
        info_key = None
        missing = missing_glyphs(preset.text, info_key)
        # Vector-only scripts use token ids, not Unicode glyphs.
        if preset.script in {"rongorongo", "indus"}:
            print(f"ok  {preset.id} (vector signs)")
            continue
        tofu = [ch for ch in preset.text if looks_like_tofu(ch)]
        if missing or tofu:
            failures += 1
            print(f"FAIL {preset.id}: missing={missing} tofu={tofu}")
        else:
            print(f"ok  {preset.id}")
    return 1 if failures else 0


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
            paths = write_proofs(args.out_dir)
            for path in paths:
                print(path)
            return 0
        if args.command == "render":
            result = render_still(_request_from_args(args))
            if args.dpi:
                save_print_png(args.out, result.rgb, dpi=args.dpi)
            else:
                save_rgb(args.out, result.rgb)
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
                    result.script,
                    title=preset.title if preset else result.script,
                    transliteration=result.transliteration,
                    gloss=result.gloss_en,
                )
                print(args.svg)
            return 0
        if args.command == "export-stl":
            stl_path = args.stl_path
            if not stl_path and not args.obj:
                parser.error("export-stl needs --export-stl and/or --obj")
            result = render_still(_request_from_args(args))
            mesh = heightfield_mesh(
                result.height,
                width_mm=args.width_mm,
                height_mm=args.height_mm,
                thickness_mm=args.thickness_mm,
                depth_mm=args.depth_mm,
                mode=args.mode,
                bevel_mm=args.bevel_mm,
                mesh_cols=args.mesh_cols,
                mesh_rows=args.mesh_rows,
            )
            if not is_watertight(mesh):
                raise RuntimeError("Generated mesh is not watertight")
            if stl_path:
                write_stl(stl_path, mesh)
                print(stl_path)
            if args.obj:
                write_obj(args.obj, mesh)
                print(args.obj)
            return 0
    except Exception as exc:  # noqa: BLE001 - CLI boundary
        print(f"lapidary: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
