"""
ui/utils.py
──────────
Shared helper utilities for the Meta Ad Intelligence dashboard.
Pure helper functions avoid top-level Streamlit calls so they can be unit-tested
independently of a live Streamlit session.
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any, Optional

import pandas as pd


REQUIRED_BRANDS = [
    "Kapiva",
    "OZiva",
    "Zandu",
    "Dabur",
    "Himalaya Wellness",
    "Patanjali",
    "Wow Skin Science",
    "MuscleBlaze",
    "HealthKart",
    "Mamaearth",
]


def colour_swatches_html(hex_list: list[str], max_swatches: int = 8) -> str:
    """Return an HTML string of coloured squares for a list of hex codes."""
    swatches = ""
    for h in (hex_list or [])[:max_swatches]:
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


def resolve_path(root: Path, rel_path: Any) -> Optional[Path]:
    """
    Resolve a relative path (image, video, frame, or card) against workspace root.
    Handles NaN, None, empty strings, and Windows/POSIX separators.
    """
    if rel_path is None:
        return None
    try:
        if pd.isna(rel_path):
            return None
    except Exception:
        pass
    p = str(rel_path).strip()
    if not p or p.lower() == "nan":
        return None
    norm = p.replace("\\", "/")
    candidate = root / norm
    if candidate.exists():
        return candidate
    candidate2 = root / norm.lstrip("/")
    if candidate2.exists():
        return candidate2
    return None


def resolve_image(root: Path, local_image_path: Any) -> Optional[Path]:
    """Backward-compatible image resolver."""
    p = resolve_path(root, local_image_path)
    if p is not None and p.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp", ".gif"):
        return p
    return None


def parse_pipe_paths(root: Path, pipe_str: Any) -> list[Path]:
    """Parse a pipe-separated column (local_frame_paths / local_card_paths) into existing Paths."""
    if pipe_str is None:
        return []
    try:
        if pd.isna(pipe_str):
            return []
    except Exception:
        pass
    out: list[Path] = []
    for part in str(pipe_str).split("|"):
        p = resolve_path(root, part)
        if p is not None:
            out.append(p)
    return out


def parse_color_column(value: Any) -> list[str]:
    """Parse pipe-separated hex strings (e.g. '#fefefe|#74c099') into a list."""
    if value is None:
        return []
    try:
        if pd.isna(value):
            return []
    except Exception:
        pass
    s = str(value).strip()
    if not s or s.lower() == "nan":
        return []
    return [c.strip() for c in s.split("|") if c.strip()]


def aggregate_top_colors(df: pd.DataFrame, col: str = "dominant_colors", top_n: int = 8) -> list[str]:
    """Return the most frequent hex colours across a DataFrame slice."""
    if df.empty or col not in df.columns:
        return []
    all_colors: list[str] = []
    for val in df[col].dropna():
        all_colors.extend(parse_color_column(val))
    return [c for c, _ in Counter(all_colors).most_common(top_n)]


def truncate(text: Any, max_chars: int = 100) -> str:
    if text is None:
        return ""
    try:
        if pd.isna(text):
            return ""
    except Exception:
        pass
    s = str(text)
    if s.lower() == "nan":
        return ""
    return s[:max_chars] + ("…" if len(s) > max_chars else "")


def fmt_pct(value: Any) -> str:
    try:
        return f"{float(value):.1f}%"
    except (TypeError, ValueError):
        return "—"


def safe_str_val(val: Any, default: str = "—") -> str:
    if val is None:
        return default
    try:
        if pd.isna(val):
            return default
    except Exception:
        pass
    s = str(val).strip()
    if not s or s.lower() == "nan":
        return default
    return s


def get_media_type(ad: Any) -> str:
    mt = safe_str_val(ad.get("media_type") if hasattr(ad, "get") else None, "")
    if mt:
        return mt.upper()
    af = safe_str_val(ad.get("ad_format") if hasattr(ad, "get") else None, "UNKNOWN")
    return af.upper()


def get_data_provenance_label(df: pd.DataFrame) -> tuple[str, str]:
    """
    Return (status_type, label) distinguishing real vs sample/mock data.
    Never mixes them silently.
    """
    if df.empty or "is_sample_data" not in df.columns:
        return ("unknown", "Dataset provenance unknown")
    sample_flags = df["is_sample_data"].fillna(False).astype(str).str.lower().isin(["true", "1"])
    n_sample = int(sample_flags.sum())
    n_real = int((~sample_flags).sum())
    if n_sample == 0:
        return ("real", f"Real data ({n_real:,} genuine Meta Ad Library ads)")
    if n_real == 0:
        return ("sample", f"Sample/mock data ({n_sample:,} synthetic ads)")
    return ("mixed", f"Mixed dataset ({n_real:,} real + {n_sample:,} sample/mock ads)")


def compute_brand_stats(bdf: pd.DataFrame) -> dict[str, Any]:
    """Compute core summary metrics for a single brand DataFrame."""
    total = len(bdf)
    if total == 0:
        return {
            "total": 0, "active": 0, "inactive": 0, "active_pct": 0.0,
            "avg_text_density": None, "usable_visuals": 0,
        }
    status = bdf["ad_status"].astype(str).str.lower() if "ad_status" in bdf.columns else pd.Series(dtype=str)
    active = int((status == "active").sum())
    inactive = int((status == "inactive").sum())
    td_vals = pd.to_numeric(bdf.get("text_density_raw", pd.Series(dtype=float)), errors="coerce").dropna()
    vis = bdf.get("visual_processing_status", pd.Series(dtype=str)).astype(str).str.lower()
    usable = int(vis.isin(["ok", "preview_only"]).sum()) if len(vis) == total else 0
    return {
        "total": total,
        "active": active,
        "inactive": inactive,
        "active_pct": round(active / total * 100, 1) if total else 0.0,
        "avg_text_density": round(float(td_vals.mean()), 4) if not td_vals.empty else None,
        "usable_visuals": usable,
    }


def render_ad_creative(
    ad: Any,
    root: Path,
    *,
    play_video: bool = False,
    show_frames: bool = False,
    show_cards: bool = False,
) -> None:
    """
    Media-aware Streamlit creative renderer.
    Handles VIDEO (.mp4 / preview fallback), CAROUSEL / DCO / DPA cards,
    direct IMAGE, and unavailable media states cleanly without ever treating
    videos or missing visuals as JPGs.
    """
    import streamlit as st

    media_type = get_media_type(ad)
    media_source = safe_str_val(ad.get("media_source"), "none").lower()
    vis_status = safe_str_val(ad.get("visual_processing_status"), "").lower()
    frame_count = int(pd.to_numeric(ad.get("frame_count"), errors="coerce") or 0)
    card_count = int(pd.to_numeric(ad.get("carousel_card_count"), errors="coerce") or 0)

    media_path = resolve_path(root, ad.get("local_media_path"))
    img_path = resolve_image(root, ad.get("local_image_path"))
    frame_paths = parse_pipe_paths(root, ad.get("local_frame_paths"))
    card_paths = parse_pipe_paths(root, ad.get("local_card_paths"))

    # Unavailable state
    if vis_status == "unavailable" or (media_path is None and img_path is None and not card_paths and not frame_paths):
        st.markdown(
            '<div style="background:#f1f3f5;height:150px;border:1px dashed #adb5bd;'
            'display:flex;flex-direction:column;align-items:center;justify-content:center;'
            'border-radius:8px;color:#495057;padding:8px;text-align:center;">'
            '<div style="font-weight:600;font-size:13px;">Visual unavailable</div>'
            f'<div style="font-size:11px;color:#868e96;margin-top:4px;">Format: {media_type} · No creative asset</div>'
            '</div>',
            unsafe_allow_html=True,
        )
        return

    # VIDEO ad
    if media_type == "VIDEO":
        if media_path is not None and media_path.suffix.lower() == ".mp4":
            if play_video:
                st.video(str(media_path))
            elif img_path is not None:
                st.image(str(img_path), use_container_width=True)
            else:
                st.video(str(media_path))
            st.caption(f"🎬 Video (.mp4) · {frame_count} frames extracted")
        else:
            if img_path is not None:
                st.image(str(img_path), use_container_width=True)
            st.caption("🎞️ Video (Preview image only — video file unavailable)")

        if show_frames and frame_paths:
            st.markdown(f"**Extracted Video Frames ({len(frame_paths)})**")
            fcols = st.columns(min(len(frame_paths), 4))
            for idx, fp in enumerate(frame_paths[:4]):
                fcols[idx].image(str(fp), caption=f"Frame {idx + 1}", use_container_width=True)
        return

    # CAROUSEL / DCO / DPA
    if media_type in ("CAROUSEL", "DCO", "DPA") or card_paths:
        if play_video and media_path is not None and media_path.suffix.lower() == ".mp4":
            st.video(str(media_path))
        elif img_path is not None:
            st.image(str(img_path), use_container_width=True)
        elif card_paths:
            st.image(str(card_paths[0]), use_container_width=True)

        info_parts = [f"🃏 {media_type}"]
        if card_count > 0:
            info_parts.append(f"{card_count} cards")
        if frame_count > 0:
            info_parts.append(f"{frame_count} video frames")
        if media_source in ("card_video_preview", "video_preview"):
            info_parts.append("preview only")
        st.caption(" · ".join(info_parts))

        if show_cards and card_paths:
            st.markdown(f"**Carousel / Dynamic Cards ({len(card_paths)} available)**")
            cols_per_row = min(4, len(card_paths))
            for start in range(0, len(card_paths), cols_per_row):
                row_cards = card_paths[start : start + cols_per_row]
                ccols = st.columns(cols_per_row)
                for idx, cp in enumerate(row_cards):
                    ccols[idx].image(str(cp), caption=f"Card {start + idx + 1}", use_container_width=True)

        if show_frames and frame_paths:
            st.markdown(f"**Card Video Frames ({len(frame_paths)})**")
            fcols = st.columns(min(len(frame_paths), 4))
            for idx, fp in enumerate(frame_paths[:4]):
                fcols[idx].image(str(fp), caption=f"Frame {idx + 1}", use_container_width=True)
        return

    # Direct IMAGE (or fallback)
    if img_path is not None:
        st.image(str(img_path), use_container_width=True)
    elif media_path is not None:
        st.image(str(media_path), use_container_width=True)
    st.caption(f"🖼️ {media_type} · {media_source}")
