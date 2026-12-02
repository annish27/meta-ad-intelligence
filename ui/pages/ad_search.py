"""
ui/pages/ad_search.py
──────────────────────
Ad Search — filter and browse all ads by brand, ad ID, media type, ad format,
CTA, cluster, status, start date, or keyword, with media-aware previews and
click-through to Ad Detail.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from utils import get_media_type, render_ad_creative, safe_str_val, truncate


def show(df: pd.DataFrame, root: Path) -> None:
    st.title("🔎 Ad Search")
    st.markdown("Filter ads across all brands, media types, clusters, CTAs, dates, and copy.")

    if df.empty:
        st.warning("No data available.")
        return

    with st.sidebar:
        st.markdown("### Search Filters")

        all_brands = sorted(df["brand"].dropna().unique().tolist()) if "brand" in df.columns else []
        selected_brands = st.multiselect("Brand", all_brands, default=[], key="filter_brand")

        ad_id_query = st.text_input("Ad ID (exact or partial)", "", key="filter_ad_id")

        selected_status = st.radio("Ad Status", ["All", "Active", "Inactive"], index=0, key="filter_status")

        all_media_types = sorted(df["media_type"].dropna().unique().tolist()) if "media_type" in df.columns else []
        selected_media_types = st.multiselect("Media Type", all_media_types, default=[], key="filter_media_type")

        all_formats = sorted(df["ad_format"].dropna().unique().tolist()) if "ad_format" in df.columns else []
        selected_formats = st.multiselect("Ad Format", all_formats, default=[], key="filter_format")

        all_ctas = sorted(df["cta_type"].dropna().unique().tolist()) if "cta_type" in df.columns else []
        selected_ctas = st.multiselect("CTA Type", all_ctas, default=[], key="filter_cta")

        cluster_options: list[str] = ["Unclustered"]
        if "cluster_id" in df.columns:
            real_clusters = sorted(df.loc[df["cluster_id"] >= 0, "cluster_id"].unique().tolist())
            cluster_options = [f"Cluster {c}" for c in real_clusters] + ["Unclustered"]
        selected_clusters = st.multiselect("Cluster", cluster_options, default=[], key="filter_cluster")

        text_query = st.text_input("Keyword in Ad Copy", "", key="filter_text")

        date_range = None
        if "start_date" in df.columns:
            parsed_dates = pd.to_datetime(df["start_date"], errors="coerce").dropna()
            if not parsed_dates.empty:
                min_d = parsed_dates.min().date()
                max_d = parsed_dates.max().date()
                if min_d < max_d:
                    date_range = st.date_input("Start Date Range", value=(min_d, max_d), min_value=min_d, max_value=max_d, key="filter_dates")

    # ── Apply Filters ─────────────────────────────────────────────────────────
    filtered = df.copy()

    if selected_brands and "brand" in filtered.columns:
        filtered = filtered[filtered["brand"].isin(selected_brands)]

    if ad_id_query.strip() and "ad_id" in filtered.columns:
        aq = ad_id_query.strip().lower()
        filtered = filtered[filtered["ad_id"].astype(str).str.lower().str.contains(aq, na=False)]

    if selected_status != "All" and "ad_status" in filtered.columns:
        filtered = filtered[filtered["ad_status"].astype(str).str.lower() == selected_status.lower()]

    if selected_media_types and "media_type" in filtered.columns:
        filtered = filtered[filtered["media_type"].isin(selected_media_types)]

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
                    wanted_ids.append(int(sc.replace("Cluster ", "")))
                except ValueError:
                    pass
        mask = filtered["cluster_id"].isin(wanted_ids)
        if include_unclustered:
            mask = mask | (filtered["cluster_id"] < 0)
        filtered = filtered[mask]

    if text_query.strip() and "primary_text" in filtered.columns:
        q = text_query.strip().lower()
        filtered = filtered[filtered["primary_text"].fillna("").astype(str).str.lower().str.contains(q, na=False)]

    if date_range and isinstance(date_range, (tuple, list)) and len(date_range) == 2 and "start_date" in filtered.columns:
        sd = pd.to_datetime(filtered["start_date"], errors="coerce").dt.date
        d_start, d_end = date_range
        filtered = filtered[sd.isna() | ((sd >= d_start) & (sd <= d_end))]

    st.markdown(f"**{len(filtered):,}** ads match your filters (of {len(df):,} total)")
    if filtered.empty:
        st.info("No ads match the selected filters.")
        return

    st.markdown("---")

    # Paginate large result sets cleanly (24 per page)
    page_size = 24
    total_pages = max(1, (len(filtered) + page_size - 1) // page_size)
    page_num = st.number_input("Page", min_value=1, max_value=total_pages, value=1, step=1) if total_pages > 1 else 1
    start_idx = (page_num - 1) * page_size
    page_df = filtered.iloc[start_idx : start_idx + page_size]

    cols_per_row = 3
    for start in range(0, len(page_df), cols_per_row):
        chunk = page_df.iloc[start : start + cols_per_row]
        cols = st.columns(cols_per_row)
        for col_idx, (_, ad) in enumerate(chunk.iterrows()):
            with cols[col_idx]:
                render_ad_creative(ad, root)

                brand = safe_str_val(ad.get("brand"))
                mtype = get_media_type(ad)
                cta = safe_str_val(ad.get("cta_type"))
                status = safe_str_val(ad.get("ad_status"))
                cid = int(ad.get("cluster_id", -1)) if pd.notna(ad.get("cluster_id")) else -1
                cid_str = f"Cluster {cid}" if cid >= 0 else "Unclustered"
                text = truncate(ad.get("primary_text"), 110)
                lib_url = safe_str_val(ad.get("ad_library_url"), "")

                st.markdown(
                    f'<span style="background:#e3f2fd;border-radius:4px;padding:2px 6px;font-size:12px;font-weight:600;">{brand}</span> '
                    f'<span style="background:#f3e5f5;border-radius:4px;padding:2px 6px;font-size:12px;">{mtype}</span> '
                    f'<span style="background:#e8f5e9;border-radius:4px;padding:2px 6px;font-size:12px;">{status}</span>',
                    unsafe_allow_html=True,
                )
                st.markdown(f"*{cta}* · `{cid_str}`")
                if text:
                    st.caption(text)

                b1, b2 = st.columns(2)
                if b1.button("Inspect Ad →", key=f"search_ad_{ad.get('ad_id')}"):
                    st.session_state["selected_ad_id"] = str(ad.get("ad_id"))
                    st.session_state["previous_page"] = "🔎 Ad Search"
                    st.session_state["nav_override"] = "📄 Ad Detail"
                    st.rerun()
                if lib_url.startswith("http"):
                    b2.markdown(f"[Ad Library ↗]({lib_url})")

                st.markdown("---")
