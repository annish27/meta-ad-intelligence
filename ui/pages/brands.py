"""
ui/pages/brands.py
───────────────────
Brand Explorer — per-brand metrics and ad gallery.
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from utils import colour_swatches_html, parse_color_column, resolve_image, truncate


def show(df: pd.DataFrame, root: Path) -> None:
    st.title("🏷️ Brand Explorer")

    if df.empty or "brand" not in df.columns:
        st.warning("No brand data available.")
        return

    all_brands = sorted(df["brand"].dropna().unique().tolist())
    if not all_brands:
        st.warning("No brands found in the data.")
        return

    selected_brand = st.selectbox("Select a brand", all_brands)
    bdf = df[df["brand"] == selected_brand].copy()

    if bdf.empty:
        st.info(f"No ads found for {selected_brand}.")
        return

    st.markdown(f"## {selected_brand}")

    # ── Metric cards ──────────────────────────────────────────────────────────
    total = len(bdf)
    active = int((bdf["ad_status"].astype(str).str.lower() == "active").sum()) if "ad_status" in bdf.columns else 0
    inactive = int((bdf["ad_status"].astype(str).str.lower() == "inactive").sum()) if "ad_status" in bdf.columns else 0
    n_formats = bdf["ad_format"].nunique() if "ad_format" in bdf.columns else 0
    n_clusters = bdf.loc[bdf["cluster_id"] >= 0, "cluster_id"].nunique() if "cluster_id" in bdf.columns else 0

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Total Ads", total)
    c2.metric("Active", active)
    c3.metric("Inactive", inactive)
    c4.metric("Formats", n_formats)
    c5.metric("Clusters", n_clusters)

    st.markdown("---")

    # ── Charts ────────────────────────────────────────────────────────────────
    col_a, col_b = st.columns(2)

    with col_a:
        if "ad_format" in bdf.columns:
            fc = bdf["ad_format"].value_counts().reset_index()
            fc.columns = ["Format", "Count"]
            fig = px.pie(fc, names="Format", values="Count", title="Ad Format", hole=0.35)
            st.plotly_chart(fig, use_container_width=True)

    with col_b:
        if "cta_type" in bdf.columns:
            cc = bdf["cta_type"].value_counts().reset_index()
            cc.columns = ["CTA", "Count"]
            fig = px.bar(
                cc, x="Count", y="CTA", orientation="h", title="CTA Distribution",
                text="Count", color="Count", color_continuous_scale="Blues"
            )
            fig.update_layout(coloraxis_showscale=False, yaxis={"categoryorder": "total ascending"}, yaxis_title="")
            fig.update_traces(textposition="outside")
            st.plotly_chart(fig, use_container_width=True)

    col_c, col_d = st.columns(2)

    with col_c:
        if "orientation" in bdf.columns:
            oc = bdf["orientation"].value_counts().reset_index()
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
                fig = px.bar(
                    clust_counts, x="Cluster", y="Count",
                    title="Cluster Distribution", text="Count"
                )
                fig.update_traces(textposition="outside")
                st.plotly_chart(fig, use_container_width=True)

    # ── Dominant Colours ─────────────────────────────────────────────────────
    if "dominant_colors" in bdf.columns:
        all_colors: list[str] = []
        for val in bdf["dominant_colors"].dropna():
            all_colors.extend(parse_color_column(str(val)))
        if all_colors:
            top_colors = [c for c, _ in Counter(all_colors).most_common(8)]
            st.subheader("Top Dominant Colours")
            st.markdown(colour_swatches_html(top_colors), unsafe_allow_html=True)

    st.markdown("---")

    # ── Ad Gallery ────────────────────────────────────────────────────────────
    st.subheader(f"Ad Gallery ({len(bdf)} ads)")
    cols_per_row = 3
    rows = [bdf.iloc[i : i + cols_per_row] for i in range(0, len(bdf), cols_per_row)]
    for row in rows:
        cols = st.columns(cols_per_row)
        for col_idx, (_, ad) in enumerate(row.iterrows()):
            with cols[col_idx]:
                img_path = resolve_image(root, ad.get("local_image_path"))
                if img_path:
                    st.image(str(img_path), use_container_width=True)
                else:
                    st.markdown(
                        '<div style="background:#e0e0e0;height:120px;'
                        'display:flex;align-items:center;justify-content:center;'
                        'border-radius:6px;color:#888;font-size:12px;">No Image</div>',
                        unsafe_allow_html=True,
                    )

                fmt = ad.get("ad_format", "—")
                cta = ad.get("cta_type", "—")
                text = truncate(str(ad.get("primary_text", "")), 100)
                start = ad.get("start_date", "—")
                end = ad.get("end_date", "—")
                lib_url = ad.get("ad_library_url", "")

                st.markdown(f"`{fmt}` · *{cta}*")
                if text:
                    st.caption(text)
                date_str = ""
                if start and str(start) != "nan":
                    date_str += f"Start: {start}"
                if end and str(end) != "nan":
                    date_str += f" · End: {end}"
                if date_str:
                    st.caption(date_str)
                if lib_url and isinstance(lib_url, str) and lib_url.startswith("http"):
                    st.markdown(f"[Ad Library ↗]({lib_url})")
                st.markdown("---")
