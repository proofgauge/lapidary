"""Lapidary: physically grounded inscription of ancient scripts."""

from lapidary.catalog import get_preset, list_presets, list_scripts
from lapidary.pipeline import RenderRequest, render_still

__all__ = [
    "RenderRequest",
    "render_still",
    "get_preset",
    "list_presets",
    "list_scripts",
]

__version__ = "0.5.0"
