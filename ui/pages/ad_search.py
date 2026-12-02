"""
ui/pages/ad_search.py
──────────────────────
Ad Search — filter and browse ads with an inline detail expander.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from utils import resolve_image, truncate


def show(df: pd.DataFrame, root: Path) -> None:
    st.title("🔎 Ad Search")
    st.markdown("Filter ads by any combination of brand, status, format, CTA, cluster, orientation, or keyword.")

    if df.empty:
        st.warning("No data available.")
        return

    # ── Sidebar Filters ───────────────────────────────────────────────────────
    with st.sidebar:
        st.markdown("### Filters")

        # Brand
        all_brands: list[str] = []
        if "brand" in df.columns:
            all_brands = sorted(df["brand"].dropna().unique().tolist())
        selected_brands = st.multiselect("Brand", all_brands, default=[], key="filter_brand")

        # Ad Status
        status_options = ["All", "Active", "Inactive"]
        selected_status = st.radio("Ad Status", status_options, index=0, key="filter_status")

        # Ad Format
        all_formats: list[str] = []
        if "ad_format" in df.columns:
            all_formats = sorted(df["ad_format"].dropna().unique().tolist())
        selected_formats = st.multiselect("Ad Format", all_formats, default=[], key="filter_format")

        # CTA Type
        all_ctas: list[str] = []
        if "cta_type" in df.columns:
            all_ctas = sorted(df["cta_type"].dropna().unique().tolist())
        selected_ctas = st.multiselect("CTA Type", all_ctas, default=[], key="filter_cta")

        # Cluster ID
        cluster_options: list[str] = ["Unclustered"]
        if "cluster_id" in df.columns:
            real_clusters = sorted(df.loc[df["cluster_id"] >= 0, "cluster_id"].unique().tolist())
            cluster_options = [f"Cluster {c}" for c in real_clusters] + ["Unclustered"]
        selected_clusters = st.multiselect("Cluster", cluster_options, default=[], key="filter_cluster")

        # Orientation
        all_orientations: list[str] = []
        if "orientation" in df.columns:
            all_orientations = sorted(df["orientation"].dropna().unique().tolist())
        selected_orientations = st.multiselect("Orientation", all_orientations, default=[], key="filter_orient")

        # Text search
        text_query = st.text_input("Search text (primary_text)", "", key="filter_text")

    # ── Apply Filters ─────────────────────────────────────────────────────────
    filtered = df.copy()

    if selected_brands:
        filtered = filtered[filtered["brand"].isin(selected_brands)]

    if selected_status != "All" and "ad_status" in filtered.columns:
        filtered = filtered[filtered["ad_status"].astype(str).str.lower() == selected_status.lower()]

    if selected_formats and "ad_format" in filtered.columns:
        filtered = filtered[filtered["ad_format"].isin(selected_formats)]

    if selected_ctas and "cta_type" in filtered.columns:
        filtered = filtered[filtered["cta_type"].isin(selected_ctas)]

    if selected_clusters and "cluster_id" in filtered.columns:
        wanted_ids: list[int] = []
        include_unclustered = False
        for sc in selected_clusters:
            if sc == "Unclustered":
                include_unclustered = True
            else:
                try:
                    cid = int(sc.replace("Cluster ", ""))
                    wanted_ids.append(cid)
                except ValueError:
                    pass
        mask = filtered["cluster_id"].isin(wanted_ids)
        if include_unclustered:
            mask = mask | (filtered["cluster_id"] < 0)
        filtered = filtered[mask]

    if selected_orientations and "orientation" in filtered.columns:
        filtered = filtered[filtered["orientation"].isin(selected_orientations)]

    if text_query.strip() and "primary_text" in filtered.columns:
        q = text_query.strip().lower()
        filtered = filtered[
            filtered["primary_text"].fillna("").astype(str).str.lower().str.contains(q, na=False)
        ]

    # ── Result count ─────────────────────────────────────────────────────────
    st.markdown(f"**{len(filtered):,}** ads match your filters (of {len(df):,} total)")

    if filtered.empty:
        st.info("No ads match the selected filters. Adjust the filters in the sidebar.")
        return

    st.markdown("---")

    # ── Ad Grid ───────────────────────────────────────────────────────────────
    cols_per_row = 3
    rows = [filtered.iloc[i : i + cols_per_row] for i in range(0, len(filtered), cols_per_row)]

    for row in rows:
        cols = st.columns(cols_per_row)
        for col_idx, (_, ad) in enumerate(row.iterrows()):
            with cols[col_idx]:
                # Image or placeholder
                img_path = resolve_image(root, ad.get("local_image_path"))
                if img_path:
                    st.image(str(img_path), use_container_width=True)
                else:
                    st.markdown(
                        '<div style="background:#e8e8e8;height:120px;'
                        'display:flex;align-items:center;justify-content:center;'
                        'border-radius:6px;color:#aaa;font-size:12px;'
                        'border:1px solid #ccc;">No Image</div>',
                        unsafe_allow_html=True,
                    )
                    st.markdown("")  # spacing

                brand = ad.get("brand", "—")
                fmt = ad.get("ad_format", "—")
                cta = ad.get("cta_type", "—")
                text = truncate(str(ad.get("primary_text", "")), 120)

                st.markdown(
                    f'<span style="background:#e3f2fd;border-radius:4px;'
                    f'padding:2px 6px;font-size:12px;font-weight:600;">{brand}</span> '
                    f'<span style="background:#f3e5f5;border-radius:4px;'
                    f'padding:2px 6px;font-size:12px;">{fmt}</span>',
                    unsafe_allow_html=True,
                )
                st.markdown(f"*{cta}*")
                if text:
                    st.caption(text)

                # Detail expander
                with st.expander("Details"):
                    ad_id = ad.get("ad_id", "—")
                    status = ad.get("ad_status", "—")
                    start = ad.get("start_date", "—")
                    end = ad.get("end_date", "—")
                    cluster = ad.get("cluster_id", "—")
                    orientation = ad.get("orientation", "—")
                    lib_url = ad.get("ad_library_url", "")
                    page_name = ad.get("page_name", "—")
                    platforms = ad.get("platforms", "—")

                    st.markdown(f"**Ad ID:** `{ad_id}`")
                    st.markdown(f"**Status:** {status}")
                    st.markdown(f"**Brand:** {brand}")
                    st.markdown(f"**Format:** {fmt}")
                    st.markdown(f"**CTA:** {cta}")
                    st.markdown(f"**Orientation:** {orientation}")
                    cid_display = f"Cluster {cluster}" if str(cluster) not in ["-1", "nan", ""] else "Unclustered"
                    st.markdown(f"**Cluster:** {cid_display}")
                    st.markdown(f"**Start Date:** {start}")
                    st.markdown(f"**End Date:** {end}")
                    st.markdown(f"**Page Name:** {page_name}")
                    st.markdown(f"**Platforms:** {platforms}")
                    full_text = ad.get("primary_text", "")
                    if full_text and str(full_text) != "nan":
                        st.markdown("**Primary Text:**")
                        st.text(str(full_text))
                    if lib_url and isinstance(lib_url, str) and lib_url.startswith("http"):
                        st.markdown(f"[🔗 View in Meta Ad Library]({lib_url})")

                st.markdown("---")
