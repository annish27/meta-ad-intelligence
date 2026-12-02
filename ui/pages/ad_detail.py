"""
ui/pages/ad_detail.py
──────────────────────
Individual Ad Detail page — full media-aware creative viewer (video player + frames,
carousel/DCO/DPA card gallery, image, or unavailable notice) and complete metadata.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from utils import (
    colour_swatches_html,
    get_media_type,
    parse_color_column,
    render_ad_creative,
    safe_str_val,
)


def show(df: pd.DataFrame, root: Path) -> None:
    if st.button("← Back"):
        prev_page = st.session_state.pop("previous_page", "🔎 Ad Search")
        st.session_state["nav_override"] = prev_page
        st.rerun()

    st.title("📄 Ad Detail")

    if df.empty or "ad_id" not in df.columns:
        st.warning("No ad records available.")
        return

    all_ids = df["ad_id"].astype(str).tolist()
    default_id = str(st.session_state.get("selected_ad_id", all_ids[0]))
    if default_id not in all_ids:
        default_id = all_ids[0]

    selected_id = st.selectbox(
        "Select Ad ID",
        all_ids,
        index=all_ids.index(default_id),
        format_func=lambda aid: f"{aid} — {safe_str_val(df.loc[df['ad_id'].astype(str) == aid, 'brand'].iloc[0])}",
        key="ad_detail_selector",
    )
    st.session_state["selected_ad_id"] = selected_id

    ad = df[df["ad_id"].astype(str) == str(selected_id)].iloc[0]

    brand = safe_str_val(ad.get("brand"))
    media_type = get_media_type(ad)
    media_source = safe_str_val(ad.get("media_source"))
    status = safe_str_val(ad.get("ad_status"))
    cta = safe_str_val(ad.get("cta_type"))
    cluster_id = int(ad.get("cluster_id", -1)) if pd.notna(ad.get("cluster_id")) else -1
    cluster_label = f"Cluster {cluster_id}" if cluster_id >= 0 else "Unclustered"

    st.markdown(f"### {brand} · `{media_type}` · **{status.upper()}**")
    st.markdown("---")

    col_media, col_meta = st.columns([1.2, 1.0])

    with col_media:
        st.subheader("Creative Preview")
        render_ad_creative(ad, root, play_video=True, show_frames=True, show_cards=True)

        colors = parse_color_column(ad.get("dominant_colors"))
        color_names = parse_color_column(ad.get("color_names"))
        if colors:
            st.markdown("**Dominant Colours**")
            st.markdown(colour_swatches_html(colors), unsafe_allow_html=True)
            if color_names:
                st.caption("Colour names: " + ", ".join(color_names))

    with col_meta:
        st.subheader("Metadata & Visual Features")

        m1, m2, m3 = st.columns(3)
        m1.metric("Media Type", media_type)
        m2.metric("Cluster", cluster_label)
        m3.metric("CTA", cta)

        if cluster_id >= 0:
            if st.button(f"Open {cluster_label} →", key=f"jump_cl_{selected_id}"):
                st.session_state["selected_cluster"] = cluster_id
                st.session_state["nav_override"] = "🔍 Cluster Explorer"
                st.rerun()

        st.markdown(f"**Ad ID:** `{selected_id}`")
        st.markdown(f"**Page Name:** {safe_str_val(ad.get('page_name'))} (`{safe_str_val(ad.get('page_id'))}`)")
        st.markdown(f"**Platforms:** {safe_str_val(ad.get('platforms'))}")
        st.markdown(f"**Active Dates:** {safe_str_val(ad.get('start_date'))} → {safe_str_val(ad.get('end_date'))}")
        st.markdown(f"**Media Source:** `{media_source}`")
        st.markdown(f"**Download Status:** `{safe_str_val(ad.get('media_download_status'))}`")
        st.markdown(f"**Visual Processing Status:** `{safe_str_val(ad.get('visual_processing_status'))}`")
        st.markdown(f"**Orientation & Size:** {safe_str_val(ad.get('orientation'))} ({safe_str_val(ad.get('width'))}×{safe_str_val(ad.get('height'))}, aspect={safe_str_val(ad.get('aspect_ratio'))})")
        st.markdown(f"**File Size:** {safe_str_val(ad.get('file_size_kb'))} KB")

        td_val = safe_str_val(ad.get("text_density"))
        td_raw = safe_str_val(ad.get("text_density_raw"))
        td_method = safe_str_val(ad.get("text_density_method"))
        st.markdown(f"**Text Density:** `{td_val}` (raw={td_raw}, method=`{td_method}`)")
        st.markdown(f"**Layout Type (heuristic):** `{safe_str_val(ad.get('layout_type'))}`")

        lib_url = safe_str_val(ad.get("ad_library_url"), "")
        landing_url = safe_str_val(ad.get("landing_page_url"), "")
        video_url = safe_str_val(ad.get("video_url"), "")
        if lib_url.startswith("http"):
            st.markdown(f"🔗 [View in Meta Ad Library]({lib_url})")
        if landing_url.startswith("http"):
            st.markdown(f"🌐 [Landing Page URL]({landing_url})")
        if video_url.startswith("http"):
            st.caption(f"Original Video CDN URL preserved (`{video_url[:70]}...`)")

        primary_text = safe_str_val(ad.get("primary_text"), "")
        if primary_text:
            st.markdown("**Primary Ad Copy**")
            st.text_area(
                "Primary ad text",
                value=primary_text,
                height=160,
                disabled=True,
                label_visibility="collapsed",
            )
