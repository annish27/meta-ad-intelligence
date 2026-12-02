"""
ui/pages/dashboard.py
──────────────────────
Overview dashboard page — all metrics computed dynamically from the loaded dataset.
"""

from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path
from typing import Optional

import pandas as pd
import plotly.express as px
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from utils import (
    REQUIRED_BRANDS,
    aggregate_top_colors,
    colour_swatches_html,
    get_data_provenance_label,
)


def show(
    df: pd.DataFrame,
    root: Path,
    cluster_summary: Optional[dict] = None,
    clustering_meta: Optional[dict] = None,
) -> None:
    st.title("📊 Meta Ad Intelligence Dashboard")

    if df.empty:
        st.warning("No data available.")
        return

    prov_type, prov_label = get_data_provenance_label(df)
    if prov_type == "real":
        st.success(f"🟢 **Data Provenance:** {prov_label}")
    elif prov_type == "sample":
        st.warning(f"🟡 **Data Provenance:** {prov_label}")
    else:
        st.info(f"ℹ️ **Data Provenance:** {prov_label}")

    # ── Top KPI Cards ─────────────────────────────────────────────────────────
    total_ads = len(df)
    present_brands = set(df["brand"].dropna().astype(str)) if "brand" in df.columns else set()
    req_covered = sum(1 for b in REQUIRED_BRANDS if b in present_brands)

    status_lower = df["ad_status"].astype(str).str.lower() if "ad_status" in df.columns else pd.Series(dtype=str)
    active_ads = int((status_lower == "active").sum())
    inactive_ads = int((status_lower == "inactive").sum())

    vis_col = df.get("visual_processing_status", pd.Series(dtype=str)).astype(str).str.lower()
    usable_visuals = int(vis_col.isin(["ok", "preview_only"]).sum()) if len(vis_col) == total_ads else 0

    n_clusters = int(df.loc[df["cluster_id"] >= 0, "cluster_id"].nunique()) if "cluster_id" in df.columns else 0
    unclustered_ads = int((df["cluster_id"] < 0).sum()) if "cluster_id" in df.columns else total_ads

    td_raw = pd.to_numeric(df.get("text_density_raw", pd.Series(dtype=float)), errors="coerce").dropna()
    avg_td = f"{td_raw.mean():.3f}" if not td_raw.empty else "N/A"

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Ads", f"{total_ads:,}")
    c2.metric("Required Brands Covered", f"{req_covered} / {len(REQUIRED_BRANDS)}", delta=f"{len(present_brands)} total")
    c3.metric("Active Ads", f"{active_ads:,}", delta=f"{active_ads / total_ads * 100:.1f}%")
    c4.metric("Inactive Ads", f"{inactive_ads:,}", delta=f"{inactive_ads / total_ads * 100:.1f}%")

    c5, c6, c7, c8 = st.columns(4)
    c5.metric("Visual Processing Coverage", f"{usable_visuals:,} / {total_ads:,}", delta=f"{usable_visuals / total_ads * 100:.1f}%")
    c6.metric("Clusters", f"{n_clusters}")
    c7.metric("Unclustered Ads", f"{unclustered_ads:,}")
    c8.metric("Avg Text Density", avg_td)

    if "text_density_method" in df.columns:
        methods = df["text_density_method"].dropna().unique().tolist()
        if methods:
            st.caption(f"Text density method: `{', '.join(map(str, methods))}` | Unavailable visual assets are excluded from clustering but retained in the dataset.")

    st.markdown("---")

    # ── Brand Distribution (Stacked Active/Inactive) ──────────────────────────
    if "brand" in df.columns:
        if "ad_status" in df.columns:
            brand_status = (
                df.assign(ad_status=df["ad_status"].fillna("unknown").astype(str))
                .groupby(["brand", "ad_status"])
                .size()
                .reset_index(name="Count")
            )
            fig_brand = px.bar(
                brand_status,
                x="brand",
                y="Count",
                color="ad_status",
                title="Ads by Brand & Status",
                barmode="stack",
                text="Count",
                color_discrete_map={"active": "#2ecc71", "inactive": "#95a5a6", "unknown": "#bdc3c7"},
            )
        else:
            brand_counts = df["brand"].value_counts().reset_index()
            brand_counts.columns = ["brand", "Count"]
            fig_brand = px.bar(brand_counts, x="brand", y="Count", title="Ads by Brand", text="Count")
        fig_brand.update_layout(xaxis_title="", yaxis_title="Ads")
        st.plotly_chart(fig_brand, use_container_width=True)

    st.markdown("---")

    # ── Media-Type & Visual Coverage ──────────────────────────────────────────
    col_m1, col_m2 = st.columns(2)

    with col_m1:
        media_col = "media_type" if "media_type" in df.columns else "ad_format"
        if media_col in df.columns:
            mt_counts = df[media_col].fillna("UNKNOWN").value_counts().reset_index()
            mt_counts.columns = ["Media Type", "Count"]
            fig_mt = px.pie(
                mt_counts,
                names="Media Type",
                values="Count",
                title="Media-Type Distribution (IMAGE / VIDEO / CAROUSEL / DCO / DPA)",
                hole=0.35,
            )
            st.plotly_chart(fig_mt, use_container_width=True)

    with col_m2:
        if "media_source" in df.columns:
            ms_counts = df["media_source"].fillna("none").value_counts().reset_index()
            ms_counts.columns = ["Media Source", "Count"]
            fig_ms = px.bar(
                ms_counts,
                x="Count",
                y="Media Source",
                orientation="h",
                title="Visual Asset Source Breakdown",
                text="Count",
                color="Count",
                color_continuous_scale="Teal",
            )
            fig_ms.update_layout(coloraxis_showscale=False, yaxis={"categoryorder": "total ascending"}, yaxis_title="")
            fig_ms.update_traces(textposition="outside")
            st.plotly_chart(fig_ms, use_container_width=True)

    # ── CTA & Dominant Colour Patterns ────────────────────────────────────────
    col_a, col_b = st.columns(2)

    with col_a:
        if "cta_type" in df.columns:
            cta_counts = df["cta_type"].dropna().value_counts().head(10).reset_index()
            cta_counts.columns = ["CTA", "Count"]
            fig_cta = px.bar(
                cta_counts,
                x="Count",
                y="CTA",
                orientation="h",
                title="CTA Distribution (Top 10)",
                text="Count",
                color="Count",
                color_continuous_scale="Blues",
            )
            fig_cta.update_layout(
                yaxis={"categoryorder": "total ascending"},
                coloraxis_showscale=False,
                yaxis_title="",
            )
            fig_cta.update_traces(textposition="outside")
            st.plotly_chart(fig_cta, use_container_width=True)

    with col_b:
        if "color_names" in df.columns:
            cname_series = df["color_names"].dropna().astype(str).str.split("|").explode()
            cname_counts = cname_series[cname_series.str.strip() != ""].value_counts().head(10).reset_index()
            cname_counts.columns = ["Colour", "Occurrences"]
            fig_col = px.bar(
                cname_counts,
                x="Occurrences",
                y="Colour",
                orientation="h",
                title="Dominant Colour Family Distribution",
                text="Occurrences",
                color="Occurrences",
                color_continuous_scale="Sunset",
            )
            fig_col.update_layout(yaxis={"categoryorder": "total ascending"}, coloraxis_showscale=False, yaxis_title="")
            fig_col.update_traces(textposition="outside")
            st.plotly_chart(fig_col, use_container_width=True)

    top_hexes = aggregate_top_colors(df, top_n=10)
    if top_hexes:
        st.markdown("**Top Extracted Colour Palette Across Dataset:**")
        st.markdown(colour_swatches_html(top_hexes, max_swatches=10), unsafe_allow_html=True)

    st.markdown("---")

    # ── Cluster Sizes & Interactive 2D Scatter ────────────────────────────────
    col_c1, col_c2 = st.columns(2)

    with col_c1:
        if "cluster_id" in df.columns:
            clustered = df[df["cluster_id"] >= 0].copy()
            if not clustered.empty:
                cluster_counts = (
                    clustered.groupby("cluster_id")
                    .size()
                    .reset_index(name="Count")
                    .sort_values("cluster_id")
                )
                cluster_counts["Cluster"] = "Cluster " + cluster_counts["cluster_id"].astype(str)
                fig_clusters = px.bar(
                    cluster_counts,
                    x="Cluster",
                    y="Count",
                    title="Cluster Sizes",
                    text="Count",
                    color="Count",
                    color_continuous_scale="Viridis",
                )
                fig_clusters.update_layout(coloraxis_showscale=False, xaxis_title="", yaxis_title="Ads")
                fig_clusters.update_traces(textposition="outside")
                st.plotly_chart(fig_clusters, use_container_width=True)

    with col_c2:
        if {"cluster_id", "pca_x", "pca_y"}.issubset(df.columns):
            plot_df = df[df["cluster_id"] >= 0].dropna(subset=["pca_x", "pca_y"]).copy()
            if not plot_df.empty:
                plot_df["Cluster"] = "Cluster " + plot_df["cluster_id"].astype(str)
                fig_scatter = px.scatter(
                    plot_df,
                    x="pca_x",
                    y="pca_y",
                    color="Cluster",
                    hover_data=[c for c in ["ad_id", "brand", "media_type", "layout_type", "cta_type"] if c in plot_df.columns],
                    title="Interactive Visual Cluster Map (2D Projection)",
                )
                st.plotly_chart(fig_scatter, use_container_width=True)

    # ── Start-Date Activity Trend ─────────────────────────────────────────────
    if "start_date" in df.columns:
        dates = pd.to_datetime(df["start_date"], errors="coerce").dropna()
        if not dates.empty:
            monthly = (
                dates.dt.to_period("M")
                .value_counts()
                .sort_index()
                .tail(18)
                .reset_index()
            )
            monthly.columns = ["Month", "Ads Started"]
            monthly["Month"] = monthly["Month"].astype(str)
            fig_trend = px.bar(
                monthly,
                x="Month",
                y="Ads Started",
                title="Ad Launch Timeline (by Start Month, Recent 18 Months)",
                text="Ads Started",
            )
            fig_trend.update_traces(textposition="outside")
            st.plotly_chart(fig_trend, use_container_width=True)

    # ── Cluster Selection Diagnostics ─────────────────────────────────────────
    elbow_path = root / "output" / "visualizations" / "elbow_plot.png"
    silhouette_path = root / "output" / "visualizations" / "silhouette_plot.png"
    scatter_path = root / "output" / "visualizations" / "cluster_scatter.png"
    if elbow_path.exists() or silhouette_path.exists() or clustering_meta:
        with st.expander("Cluster Selection Analysis & Diagnostics"):
            if clustering_meta:
                rationale = clustering_meta.get("k_selection_rationale", "")
                sil_sel = clustering_meta.get("selected_k_silhouette")
                tier = clustering_meta.get("embedding_tier", "unknown")
                st.markdown(f"**Embedding Tier:** `{tier}` | **Selected k:** `{clustering_meta.get('k_selected')}` | **Silhouette (selected k):** `{sil_sel}`")
                if rationale:
                    st.info(rationale)
            cols = st.columns(3)
            if elbow_path.exists():
                cols[0].image(str(elbow_path), caption="Elbow Method", use_container_width=True)
            if silhouette_path.exists():
                cols[1].image(str(silhouette_path), caption="Silhouette Scores", use_container_width=True)
            if scatter_path.exists():
                cols[2].image(str(scatter_path), caption="2D Cluster Scatter", use_container_width=True)
