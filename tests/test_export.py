from pathlib import Path

from PIL import Image

from lapidary.cli import main
from lapidary.mesh import heightfield_mesh, is_watertight, read_binary_stl, stl_is_watertight, write_stl
from lapidary.pipeline import RenderRequest, render_still
from lapidary.printexport import save_print_png, write_svg


def test_print_png_is_300_dpi(tmp_path: Path):
    result = render_still(RenderRequest(script="latin", preset="spqr", width=300, height=200))
    out = tmp_path / "print.png"
    save_print_png(out, result.rgb, dpi=300)
    with Image.open(out) as image:
        dpi = image.info.get("dpi")
    assert dpi is not None
    assert round(dpi[0]) == 300
    assert round(dpi[1]) == 300


def test_svg_contains_vector_paths(tmp_path: Path):
    out = tmp_path / "sheet.svg"
    write_svg(
        out,
        "𓋹𓍑𓋴",
        "egyptian",
        title="Ankh wedja seneb",
        transliteration="ꜥnḫ wḏꜣ snb",
        gloss="Life, prosperity, health.",
    )
    text = out.read_text(encoding="utf-8")
    assert "<svg" in text
    assert "<path " in text
    assert "Life, prosperity, health." in text


def test_stl_is_nonempty_binary_and_watertight(tmp_path: Path):
    result = render_still(
        RenderRequest(script="cuneiform", preset="lugal-dingir", width=240, height=180)
    )
    mesh = heightfield_mesh(
        result.height,
        width_mm=80,
        height_mm=60,
        thickness_mm=6,
        depth_mm=1.4,
        bevel_mm=1.0,
        mesh_cols=48,
        mesh_rows=36,
    )
    assert mesh.triangle_count > 100
    assert is_watertight(mesh)
    out = tmp_path / "tablet.stl"
    write_stl(out, mesh)
    assert out.stat().st_size > 84
    count, triangles = read_binary_stl(out)
    assert count == mesh.triangle_count
    assert triangles.shape[0] == count
    assert stl_is_watertight(out)


def test_cli_export_stl_and_print(tmp_path: Path):
    stl = tmp_path / "disc.stl"
    png = tmp_path / "disc.png"
    svg = tmp_path / "disc.svg"
    rc = main(
        [
            "export-stl",
            "--script",
            "phaistos",
            "--preset",
            "phaistos-side-a",
            "--width",
            "200",
            "--height",
            "200",
            "--export-stl",
            str(stl),
            "--width-mm",
            "90",
            "--height-mm",
            "90",
            "--thickness-mm",
            "7",
            "--depth-mm",
            "1.2",
            "--mesh-cols",
            "40",
            "--mesh-rows",
            "40",
        ]
    )
    assert rc == 0
    assert stl_is_watertight(stl)
    rc = main(
        [
            "export-print",
            "--script",
            "linear_a",
            "--preset",
            "ku-ro",
            "--png",
            str(png),
            "--svg",
            str(svg),
            "--print-width",
            "400",
            "--print-height",
            "300",
            "--dpi",
            "300",
        ]
    )
    assert rc == 0
    assert png.is_file() and svg.is_file()
    with Image.open(png) as image:
        assert round(image.info["dpi"][0]) == 300
