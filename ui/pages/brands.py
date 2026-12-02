"""
ui/pages/brands.py
───────────────────
Brand Explorer — per-brand KPIs, media/cluster/layout/colour analytics,
representative creatives, and clickable ad gallery.
"""

from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from utils import (
    aggregate_top_colors,
    colour_swatches_html,
    compute_brand_stats,
    get_media_type,
    render_ad_creative,
    safe_str_val,
    truncate,
)


def show(df: pd.DataFrame, root: Path) -> None:
    st.title("🏷️ Brand Explorer")

    if df.empty or "brand" not in df.columns:
        st.warning("No brand data available.")
        return

    all_brands = sorted(df["brand"].dropna().unique().tolist())
    if not all_brands:
        st.warning("No brands found in the data.")
        return

    selected_brand = st.selectbox("Select a brand", all_brands, key="brand_explorer_select")
    bdf = df[df["brand"] == selected_brand].copy()
    if bdf.empty:
        st.info(f"No ads found for {selected_brand}.")
        return

    stats = compute_brand_stats(bdf)
    st.markdown(f"## {selected_brand}")

    c1, c2, c3, c4, c5, c6 = st.columns(6)
    c1.metric("Total Ads", stats["total"])
    c2.metric("Active Ads", stats["active"], delta=f"{stats['active_pct']:.1f}%")
    c3.metric("Inactive Ads", stats["inactive"])
    c4.metric("Usable Visuals", f"{stats['usable_visuals']}/{stats['total']}")
    c5.metric("Clusters Spanned", int(bdf.loc[bdf["cluster_id"] >= 0, "cluster_id"].nunique()) if "cluster_id" in bdf.columns else 0)
    c6.metric("Avg Text Density", f"{stats['avg_text_density']:.3f}" if stats["avg_text_density"] is not None else "N/A")

    st.markdown("---")

    col_a, col_b = st.columns(2)
    with col_a:
        media_col = "media_type" if "media_type" in bdf.columns else "ad_format"
        if media_col in bdf.columns:
            mc = bdf[media_col].fillna("UNKNOWN").value_counts().reset_index()
            mc.columns = ["Media Type", "Count"]
            fig = px.pie(mc, names="Media Type", values="Count", title="Media-Type Breakdown", hole=0.35)
            st.plotly_chart(fig, use_container_width=True)

    with col_b:
        if "cta_type" in bdf.columns:
            cc = bdf["cta_type"].dropna().value_counts().reset_index()
            cc.columns = ["CTA", "Count"]
            fig = px.bar(
                cc, x="Count", y="CTA", orientation="h", title="CTA Patterns",
                text="Count", color="Count", color_continuous_scale="Blues",
            )
            fig.update_layout(coloraxis_showscale=False, yaxis={"categoryorder": "total ascending"}, yaxis_title="")
            fig.update_traces(textposition="outside")
            st.plotly_chart(fig, use_container_width=True)

    col_c, col_d = st.columns(2)
    with col_c:
        if "orientation" in bdf.columns:
            oc = bdf["orientation"].dropna().value_counts().reset_index()
            oc.columns = ["Orientation", "Count"]
            fig = px.pie(oc, names="Orientation", values="Count", title="Orientation", hole=0.35)
            st.plotly_chart(fig, use_container_width=True)

    with col_d:
        if "cluster_id" in bdf.columns:
            clustered_b = bdf[bdf["cluster_id"] >= 0]
            if not clustered_b.empty:
                clust_counts = clustered_b["cluster_id"].value_counts().reset_index()
                clust_counts.columns = ["Cluster ID", "Count"]
                clust_counts["Cluster"] = "Cluster " + clust_counts["Cluster ID"].astype(str)
                fig = px.bar(clust_counts, x="Cluster", y="Count", title="Cluster Distribution", text="Count")
                fig.update_traces(textposition="outside")
                st.plotly_chart(fig, use_container_width=True)

    col_e, col_f = st.columns(2)
    with col_e:
        if "layout_type" in bdf.columns:
            lc = bdf["layout_type"].dropna().value_counts().reset_index()
            lc.columns = ["Layout (heuristic)", "Count"]
            fig = px.bar(
                lc, x="Count", y="Layout (heuristic)", orientation="h",
                title="Layout Patterns (Heuristic)", text="Count",
                color="Count", color_continuous_scale="Oranges",
            )
            fig.update_layout(coloraxis_showscale=False, yaxis={"categoryorder": "total ascending"}, yaxis_title="")
            fig.update_traces(textposition="outside")
            st.plotly_chart(fig, use_container_width=True)

    with col_f:
        if "text_density" in bdf.columns:
            tc = bdf["text_density"].dropna().value_counts().reset_index()
            tc.columns = ["Text Density", "Count"]
            fig = px.pie(tc, names="Text Density", values="Count", title="Text Density Distribution", hole=0.35)
            st.plotly_chart(fig, use_container_width=True)

    top_colors = aggregate_top_colors(bdf, top_n=8)
    if top_colors:
        st.subheader("Top Dominant Colours")
        st.markdown(colour_swatches_html(top_colors), unsafe_allow_html=True)
        if "color_names" in bdf.columns:
            cnames = bdf["color_names"].dropna().astype(str).str.split("|").explode()
            top_names = Counter(cnames[cnames.str.strip() != ""]).most_common(6)
            if top_names:
                st.caption("Top colour names: " + ", ".join(f"{n} ({c})" for n, c in top_names))

    st.markdown("---")

    # ── Representative Creatives (1 per media type / active first) ────────────
    st.subheader("Representative Creatives")
    rep_samples = (
        bdf.sort_values(by=["ad_status"], ascending=[True])
        .drop_duplicates(subset=["media_type"] if "media_type" in bdf.columns else ["ad_format"])
        .head(3)
    )
    if not rep_samples.empty:
        rcols = st.columns(len(rep_samples))
        for ri, (_, ad) in enumerate(rep_samples.iterrows()):
            with rcols[ri]:
                render_ad_creative(ad, root)
                st.markdown(f"`{get_media_type(ad)}` · *{safe_str_val(ad.get('cta_type'))}*")
                st.caption(truncate(ad.get("primary_text"), 90))

    st.markdown("---")

    # ── Full Brand Ad Gallery (Filterable + Click-to-Inspect) ─────────────────
    st.subheader(f"All {selected_brand} Ads ({len(bdf)})")
    fb1, fb2 = st.columns(2)
    m_opts = ["All"] + sorted(bdf["media_type"].dropna().unique().tolist()) if "media_type" in bdf.columns else ["All"]
    sel_m = fb1.selectbox("Filter by Media Type", m_opts, key="brand_filter_media")
    sel_s = fb2.selectbox("Filter by Status", ["All", "active", "inactive"], key="brand_filter_status")

    gallery_df = bdf.copy()
    if sel_m != "All" and "media_type" in gallery_df.columns:
        gallery_df = gallery_df[gallery_df["media_type"] == sel_m]
    if sel_s != "All" and "ad_status" in gallery_df.columns:
        gallery_df = gallery_df[gallery_df["ad_status"].astype(str).str.lower() == sel_s]

    cols_per_row = 3
    for start in range(0, len(gallery_df), cols_per_row):
        chunk = gallery_df.iloc[start : start + cols_per_row]
        cols = st.columns(cols_per_row)
        for col_idx, (_, ad) in enumerate(chunk.iterrows()):
            with cols[col_idx]:
                render_ad_creative(ad, root)
                mtype = get_media_type(ad)
                cta = safe_str_val(ad.get("cta_type"))
                text = truncate(ad.get("primary_text"), 100)
                cid = int(ad.get("cluster_id", -1)) if pd.notna(ad.get("cluster_id")) else -1
                cid_str = f"Cluster {cid}" if cid >= 0 else "Unclustered"
                lib_url = safe_str_val(ad.get("ad_library_url"), "")

                st.markdown(f"`{mtype}` · *{cta}* · `{cid_str}`")
                if text:
                    st.caption(text)
                b1, b2 = st.columns(2)
                if b1.button("Inspect Ad →", key=f"brand_ad_{ad.get('ad_id')}"):
                    st.session_state["selected_ad_id"] = str(ad.get("ad_id"))
                    st.session_state["previous_page"] = "🏷️ Brand Explorer"
                    st.session_state["nav_override"] = "📄 Ad Detail"
                    st.rerun()
                if lib_url.startswith("http"):
                    b2.markdown(f"[Ad Library ↗]({lib_url})")
                st.markdown("---")
