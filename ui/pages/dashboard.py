"""
ui/pages/dashboard.py
──────────────────────
Overview dashboard page.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from utils import colour_swatches_html, parse_color_column


def show(df: pd.DataFrame, root: Path) -> None:
    st.title("📊 Dashboard")
    st.markdown("High-level overview of all scraped Meta ads.")

    if df.empty:
        st.warning("No data available.")
        return

    # ── Metric cards ──────────────────────────────────────────────────────────
    total_ads = len(df)
    brands = df["brand"].nunique() if "brand" in df.columns else 0

    active_ads = 0
    inactive_ads = 0
    if "ad_status" in df.columns:
        status_lower = df["ad_status"].astype(str).str.lower()
        active_ads = int((status_lower == "active").sum())
        inactive_ads = int((status_lower == "inactive").sum())

    n_clusters = 0
    if "cluster_id" in df.columns:
        n_clusters = int((df["cluster_id"] >= 0).sum() > 0) and df.loc[
            df["cluster_id"] >= 0, "cluster_id"
        ].nunique()
        n_clusters = df.loc[df["cluster_id"] >= 0, "cluster_id"].nunique()

    images_downloaded = 0
    if "local_image_path" in df.columns:
        images_downloaded = int(
            df["local_image_path"]
            .dropna()
            .astype(str)
            .str.strip()
            .ne("")
            .sum()
        )
        # Further verify files exist on disk
        def _exists(p):
            if not p or not isinstance(p, str) or not p.strip():
                return False
            candidate = root / p.strip()
            return candidate.exists()

        images_downloaded = int(
            df["local_image_path"]
            .fillna("")
            .apply(_exists)
            .sum()
        )

    col1, col2, col3, col4, col5, col6 = st.columns(6)
    col1.metric("Total Ads", f"{total_ads:,}")
    col2.metric("Brands", f"{brands}")
    col3.metric("Active Ads", f"{active_ads:,}")
    col4.metric("Inactive Ads", f"{inactive_ads:,}")
    col5.metric("Clusters", f"{n_clusters}")
    col6.metric("Images Downloaded", f"{images_downloaded:,}")

    st.markdown("---")

    # ── Ads by Brand ─────────────────────────────────────────────────────────
    if "brand" in df.columns:
        brand_counts = df["brand"].value_counts().reset_index()
        brand_counts.columns = ["Brand", "Count"]
        fig_brand = px.bar(
            brand_counts,
            x="Brand",
            y="Count",
            title="Ads by Brand",
            color="Brand",
            text="Count",
        )
        fig_brand.update_layout(showlegend=False, xaxis_title="", yaxis_title="Ads")
        fig_brand.update_traces(textposition="outside")
        st.plotly_chart(fig_brand, use_container_width=True)

    st.markdown("---")

    # ── Format and CTA ───────────────────────────────────────────────────────
    col_a, col_b = st.columns(2)

    with col_a:
        if "ad_format" in df.columns:
            fmt_counts = df["ad_format"].value_counts().reset_index()
            fmt_counts.columns = ["Format", "Count"]
            fig_fmt = px.pie(
                fmt_counts,
                names="Format",
                values="Count",
                title="Ad Format Distribution",
                hole=0.35,
            )
            st.plotly_chart(fig_fmt, use_container_width=True)

    with col_b:
        if "cta_type" in df.columns:
            cta_counts = (
                df["cta_type"].value_counts().head(10).reset_index()
            )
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

    st.markdown("---")

    # ── Cluster Sizes ────────────────────────────────────────────────────────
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
            fig_clusters.update_layout(
                coloraxis_showscale=False,
                xaxis_title="",
                yaxis_title="Ads",
            )
            fig_clusters.update_traces(textposition="outside")
            st.plotly_chart(fig_clusters, use_container_width=True)

    st.markdown("---")

    # ── Static visualisation images ───────────────────────────────────────────
    scatter_path = root / "output" / "visualizations" / "cluster_scatter.png"
    if scatter_path.exists():
        st.subheader("Cluster Scatter (PCA)")
        st.image(str(scatter_path), caption="2-D PCA cluster scatter", use_container_width=True)

    elbow_path = root / "output" / "visualizations" / "elbow_plot.png"
    silhouette_path = root / "output" / "visualizations" / "silhouette_plot.png"
    if elbow_path.exists() or silhouette_path.exists():
        with st.expander("Cluster Selection Analysis"):
            cols = st.columns(2)
            if elbow_path.exists():
                cols[0].image(str(elbow_path), caption="Elbow Plot", use_container_width=True)
            if silhouette_path.exists():
                cols[1].image(str(silhouette_path), caption="Silhouette Scores", use_container_width=True)
