"""
ui/pages/brand_comparison.py
─────────────────────────────
Side-by-side brand comparison.
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from utils import colour_swatches_html, parse_color_column


def _brand_charts(bdf: pd.DataFrame, root: Path, brand_name: str) -> None:
    """Render all charts for one brand inside the caller's column context."""
    if bdf.empty:
        st.info(f"No data for {brand_name}.")
        return

    total = len(bdf)
    active = int((bdf["ad_status"].astype(str).str.lower() == "active").sum()) if "ad_status" in bdf.columns else 0
    inactive = int((bdf["ad_status"].astype(str).str.lower() == "inactive").sum()) if "ad_status" in bdf.columns else 0

    m1, m2, m3 = st.columns(3)
    m1.metric("Total Ads", total)
    m2.metric("Active", active)
    m3.metric("Inactive", inactive)

    # Format pie
    if "ad_format" in bdf.columns:
        fc = bdf["ad_format"].value_counts().reset_index()
        fc.columns = ["Format", "Count"]
        fig = px.pie(fc, names="Format", values="Count", title="Ad Format", hole=0.35, height=300)
        st.plotly_chart(fig, use_container_width=True)

    # CTA bar
    if "cta_type" in bdf.columns:
        cc = bdf["cta_type"].value_counts().reset_index()
        cc.columns = ["CTA", "Count"]
        fig = px.bar(
            cc, x="Count", y="CTA", orientation="h", title="CTA Distribution",
            text="Count", color="Count", color_continuous_scale="Blues", height=300
        )
        fig.update_layout(
            coloraxis_showscale=False,
            yaxis={"categoryorder": "total ascending"},
            yaxis_title="",
            margin=dict(l=0, r=0, t=40, b=0),
        )
        fig.update_traces(textposition="outside")
        st.plotly_chart(fig, use_container_width=True)

    # Orientation pie
    if "orientation" in bdf.columns:
        oc = bdf["orientation"].value_counts().reset_index()
        oc.columns = ["Orientation", "Count"]
        fig = px.pie(oc, names="Orientation", values="Count", title="Orientation", hole=0.35, height=300)
        st.plotly_chart(fig, use_container_width=True)

    # Cluster distribution
    if "cluster_id" in bdf.columns:
        clustered_b = bdf[bdf["cluster_id"] >= 0]
        if not clustered_b.empty:
            clust_counts = clustered_b["cluster_id"].value_counts().reset_index()
            clust_counts.columns = ["Cluster ID", "Count"]
            clust_counts["Cluster"] = "Cluster " + clust_counts["Cluster ID"].astype(str)
            fig = px.bar(
                clust_counts, x="Cluster", y="Count",
                title="Cluster Distribution", text="Count", height=300
            )
            fig.update_traces(textposition="outside")
            st.plotly_chart(fig, use_container_width=True)

    # Dominant colours
    if "dominant_colors" in bdf.columns:
        all_colors: list[str] = []
        for val in bdf["dominant_colors"].dropna():
            all_colors.extend(parse_color_column(str(val)))
        if all_colors:
            top_colors = [c for c, _ in Counter(all_colors).most_common(8)]
            st.markdown("**Top Colours**")
            st.markdown(colour_swatches_html(top_colors), unsafe_allow_html=True)


def show(df: pd.DataFrame, root: Path) -> None:
    st.title("⚖️ Brand Comparison")
    st.markdown("Compare two brands side by side.")

    if df.empty or "brand" not in df.columns:
        st.warning("No brand data available.")
        return

    all_brands = sorted(df["brand"].dropna().unique().tolist())
    if len(all_brands) < 2:
        st.warning("Need at least 2 brands to compare.")
        return

    # Default to first two distinct brands
    default_b1 = all_brands[0]
    default_b2 = all_brands[1] if len(all_brands) > 1 else all_brands[0]

    sel_col1, sel_col2 = st.columns(2)
    with sel_col1:
        brand1 = st.selectbox("Brand A", all_brands, index=0, key="cmp_brand1")
    with sel_col2:
        # Default to a brand different from brand1
        idx2 = 1 if brand1 == all_brands[0] and len(all_brands) > 1 else 0
        brand2 = st.selectbox("Brand B", all_brands, index=idx2, key="cmp_brand2")

    st.markdown("---")

    bdf1 = df[df["brand"] == brand1].copy()
    bdf2 = df[df["brand"] == brand2].copy()

    col1, col2 = st.columns(2)

    with col1:
        st.subheader(f"🔵 {brand1}")
        _brand_charts(bdf1, root, brand1)

    with col2:
        st.subheader(f"🔴 {brand2}")
        _brand_charts(bdf2, root, brand2)
