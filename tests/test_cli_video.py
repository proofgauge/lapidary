import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def run_cli(args: list[str]) -> subprocess.CompletedProcess[str]:
    env_python = sys.executable
    return subprocess.run(
        [env_python, "-m", "lapidary", *args],
        cwd=ROOT,
        check=False,
        capture_output=True,
        text=True,
        env={**dict(**{k: v for k, v in __import__("os").environ.items()}), "PYTHONPATH": str(ROOT / "src")},
    )


def test_cli_lists_scripts():
    proc = run_cli(["list-scripts"])
    assert proc.returncode == 0, proc.stderr
    assert "cuneiform" in proc.stdout
    assert "phaistos" in proc.stdout
    assert "linear_a" in proc.stdout


def test_cli_renders_png(tmp_path: Path):
    out = tmp_path / "rune.png"
    proc = run_cli(
        [
            "render",
            "--script",
            "runic",
            "--preset",
            "ek-erilaz",
            "--width",
            "240",
            "--height",
            "180",
            "--preview",
            "--out",
            str(out),
        ]
    )
    assert proc.returncode == 0, proc.stderr
    assert out.is_file() and out.stat().st_size > 500


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg required")
def test_cli_renders_mp4(tmp_path: Path):
    out = tmp_path / "reveal.mp4"
    proc = run_cli(
        [
            "video",
            "--script",
            "egyptian",
            "--preset",
            "ankh-wedja-seneb",
            "--width",
            "192",
            "--height",
            "144",
            "--fps",
            "4",
            "--seconds",
            "1",
            "--preview",
            "--out",
            str(out),
        ]
    )
    assert proc.returncode == 0, proc.stderr
    assert out.is_file() and out.stat().st_size > 500
    probe = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=codec_name",
            "-of",
            "csv=p=0",
            str(out),
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    if probe.returncode == 0:
        assert "h264" in probe.stdout
