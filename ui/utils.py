"""
ui/utils.py
──────────
Shared helper utilities for the Meta Ad Intelligence dashboard.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional


# ──────────────────────────────────────────────
# Colour swatch HTML helper
# ──────────────────────────────────────────────

def colour_swatches_html(hex_list: list[str]) -> str:
    """Return an HTML string of coloured squares for a list of hex codes."""
    swatches = ""
    for h in (hex_list or [])[:6]:
        if not isinstance(h, str):
            continue
        h = h.strip()
        if not h:
            continue
        if not h.startswith("#"):
            h = "#" + h
        swatches += (
            f'<span style="display:inline-block;width:24px;height:24px;'
            f'background:{h};border-radius:4px;margin:2px;border:1px solid #ccc;" '
            f'title="{h}"></span>'
        )
    return swatches


# ──────────────────────────────────────────────
# Image resolution helper
# ──────────────────────────────────────────────

def resolve_image(root: Path, local_image_path) -> Optional[Path]:
    """
    Given the workspace root and a local_image_path value from the CSV,
    return the resolved Path if the file exists, otherwise None.
    Handles NaN, None, empty strings, and both slash styles.
    """
    if not local_image_path or not isinstance(local_image_path, str):
        return None
    p = local_image_path.strip()
    if not p:
        return None
    candidate = root / p
    if candidate.exists():
        return candidate
    # Try stripping a leading slash or backslash just in case
    candidate2 = root / p.lstrip("/\\")
    if candidate2.exists():
        return candidate2
    return None


# ──────────────────────────────────────────────
# Parse dominant_colors column
# ──────────────────────────────────────────────

def parse_color_column(value) -> list[str]:
    """
    The dominant_colors column is stored as pipe-separated hex strings,
    e.g. '#fefefe|#74c099|#41a97b'.
    Returns a list of hex strings, or [] on failure.
    """
    if not value or not isinstance(value, str):
        return []
    return [c.strip() for c in value.split("|") if c.strip()]


# ──────────────────────────────────────────────
# Truncate text
# ──────────────────────────────────────────────

def truncate(text, max_chars: int = 100) -> str:
    if not text or not isinstance(text, str):
        return ""
    return text[:max_chars] + ("…" if len(text) > max_chars else "")


# ──────────────────────────────────────────────
# Format a percentage safely
# ──────────────────────────────────────────────

def fmt_pct(value) -> str:
    try:
        return f"{float(value):.1f}%"
    except (TypeError, ValueError):
        return "—"
