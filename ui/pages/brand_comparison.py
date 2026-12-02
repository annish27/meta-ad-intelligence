"""
ui/pages/brand_comparison.py
─────────────────────────────
Side-by-side brand comparison (defaults to Kapiva vs OZiva when present).
"""

from __future__ import annotations

import sys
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


def _grouped_pct_chart(
    bdf1: pd.DataFrame,
    bdf2: pd.DataFrame,
    brand1: str,
    brand2: str,
    col: str,
    title: str,
) -> None:
    if col not in bdf1.columns or col not in bdf2.columns:
        return
    rows = []
    for bname, sub in [(brand1, bdf1), (brand2, bdf2)]:
        s = sub[col].dropna().astype(str)
        if s.empty:
            continue
        vc = s.value_counts(normalize=True) * 100
        for cat, pct in vc.head(8).items():
            rows.append({"Brand": bname, "Category": cat, "Share (%)": round(float(pct), 1)})
    if not rows:
        return
    cdf = pd.DataFrame(rows)
    fig = px.bar(
        cdf,
        x="Category",
        y="Share (%)",
        color="Brand",
        barmode="group",
        title=title,
        text="Share (%)",
    )
    fig.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
    st.plotly_chart(fig, use_container_width=True)


def _brand_column_detail(bdf: pd.DataFrame, root: Path, brand_name: str) -> None:
    stats = compute_brand_stats(bdf)
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Total Ads", stats["total"])
    m2.metric("Active %", f"{stats['active_pct']:.1f}%")
    m3.metric("Inactive", stats["inactive"])
    m4.metric("Avg Text Density", f"{stats['avg_text_density']:.3f}" if stats["avg_text_density"] is not None else "N/A")

    top_colors = aggregate_top_colors(bdf, top_n=8)
    if top_colors:
        st.markdown("**Dominant Colour Palette**")
        st.markdown(colour_swatches_html(top_colors), unsafe_allow_html=True)

    # Cluster distribution
    if "cluster_id" in bdf.columns:
        cl = bdf[bdf["cluster_id"] >= 0]
        if not cl.empty:
            cc = cl["cluster_id"].value_counts().reset_index()
            cc.columns = ["Cluster ID", "Count"]
            cc["Cluster"] = "Cluster " + cc["Cluster ID"].astype(str)
            fig = px.bar(cc, x="Cluster", y="Count", title=f"{brand_name} — Cluster Footprint", text="Count", height=280)
            fig.update_traces(textposition="outside")
            st.plotly_chart(fig, use_container_width=True)

    # Representative creatives
    st.markdown(f"**Representative Creatives — {brand_name}**")
    reps = bdf.head(3)
    if not reps.empty:
        rcols = st.columns(len(reps))
        for ri, (_, ad) in enumerate(reps.iterrows()):
            with rcols[ri]:
                render_ad_creative(ad, root)
                st.caption(f"`{get_media_type(ad)}` · {safe_str_val(ad.get('cta_type'))}")
                st.caption(truncate(ad.get("primary_text"), 75))


def show(df: pd.DataFrame, root: Path) -> None:
    st.title("⚖️ Brand Comparison")
    st.markdown("Compare creative strategies, media mix, layouts, and visual clusters between any two brands.")

    if df.empty or "brand" not in df.columns:
        st.warning("No brand data available.")
        return

    all_brands = sorted(df["brand"].dropna().unique().tolist())
    if len(all_brands) < 2:
        st.warning("Need at least 2 brands to compare.")
        return

    idx1 = all_brands.index("Kapiva") if "Kapiva" in all_brands else 0
    idx2 = all_brands.index("OZiva") if "OZiva" in all_brands else (1 if idx1 == 0 else 0)

    sel_col1, sel_col2 = st.columns(2)
    with sel_col1:
        brand1 = st.selectbox("Brand A", all_brands, index=idx1, key="cmp_brand1")
    with sel_col2:
        brand2 = st.selectbox("Brand B", all_brands, index=idx2, key="cmp_brand2")

    bdf1 = df[df["brand"] == brand1].copy()
    bdf2 = df[df["brand"] == brand2].copy()

    st.markdown("---")
    col1, col2 = st.columns(2)
    with col1:
        st.subheader(f"🔵 {brand1}")
        _brand_column_detail(bdf1, root, brand1)
    with col2:
        st.subheader(f"🔴 {brand2}")
        _brand_column_detail(bdf2, root, brand2)

    st.markdown("---")
    st.subheader("Head-to-Head Creative & Visual Mix Comparison")

    g1, g2 = st.columns(2)
    with g1:
        media_col = "media_type" if "media_type" in df.columns else "ad_format"
        _grouped_pct_chart(bdf1, bdf2, brand1, brand2, media_col, "Media Mix (%)")
    with g2:
        _grouped_pct_chart(bdf1, bdf2, brand1, brand2, "orientation", "Orientation Mix (%)")

    g3, g4 = st.columns(2)
    with g3:
        _grouped_pct_chart(bdf1, bdf2, brand1, brand2, "layout_type", "Layout Pattern Mix (% Heuristic)")
    with g4:
        _grouped_pct_chart(bdf1, bdf2, brand1, brand2, "cta_type", "CTA Strategy (%)")

    _grouped_pct_chart(bdf1, bdf2, brand1, brand2, "text_density", "Text Density Buckets (%)")
