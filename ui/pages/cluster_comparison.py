"""
ui/pages/cluster_comparison.py
────────────────────────────────
Side-by-side comparison of two clusters.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from utils import colour_swatches_html, resolve_image


def _cluster_charts(
    df: pd.DataFrame,
    root: Path,
    cluster_meta: dict,
    cluster_id: int,
    total_clustered: int,
) -> None:
    """Render all charts for one cluster inside the caller's column context."""
    cdf = df[df["cluster_id"] == cluster_id].copy() if "cluster_id" in df.columns else pd.DataFrame()

    size = cluster_meta.get("size", len(cdf))
    pct = cluster_meta.get("pct_of_clustered", 0)
    if not pct and total_clustered > 0:
        pct = size / total_clustered * 100
    n_brands_meta = len(cluster_meta.get("brand_distribution", {}).get("data", {}))
    n_brands = n_brands_meta or (cdf["brand"].nunique() if "brand" in cdf.columns else 0)

    m1, m2, m3 = st.columns(3)
    m1.metric("Ads", size)
    m2.metric("Brands", n_brands)
    m3.metric("% of Total", f"{pct:.1f}%")

    # Brand distribution bar
    brand_data = cluster_meta.get("brand_distribution", {}).get("data", {})
    if brand_data:
        bd_df = pd.DataFrame(list(brand_data.items()), columns=["Brand", "Pct"]).sort_values("Pct")
        fig = px.bar(
            bd_df, x="Pct", y="Brand", orientation="h",
            title="Brand Distribution (%)", text="Pct",
            color="Pct", color_continuous_scale="Teal", height=300
        )
        fig.update_layout(coloraxis_showscale=False, yaxis_title="", xaxis_title="%")
        fig.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
        st.plotly_chart(fig, use_container_width=True)
    elif "brand" in cdf.columns and not cdf.empty:
        bc = cdf["brand"].value_counts().reset_index()
        bc.columns = ["Brand", "Count"]
        fig = px.bar(bc, x="Count", y="Brand", orientation="h", title="Brand Distribution", height=300)
        st.plotly_chart(fig, use_container_width=True)

    # Format pie
    fmt_data = cluster_meta.get("format_distribution", {}).get("data", {})
    if fmt_data:
        fd_df = pd.DataFrame(list(fmt_data.items()), columns=["Format", "Pct"])
        fig = px.pie(fd_df, names="Format", values="Pct", title="Ad Format", hole=0.35, height=300)
        st.plotly_chart(fig, use_container_width=True)
    elif "ad_format" in cdf.columns and not cdf.empty:
        fc = cdf["ad_format"].value_counts().reset_index()
        fc.columns = ["Format", "Count"]
        fig = px.pie(fc, names="Format", values="Count", title="Ad Format", hole=0.35, height=300)
        st.plotly_chart(fig, use_container_width=True)

    # CTA bar
    cta_data = cluster_meta.get("cta_distribution", {}).get("data", {})
    if cta_data:
        cd_df = pd.DataFrame(list(cta_data.items()), columns=["CTA", "Pct"]).sort_values("Pct")
        fig = px.bar(
            cd_df, x="Pct", y="CTA", orientation="h",
            title="CTA Distribution (%)", text="Pct",
            color="Pct", color_continuous_scale="Blues", height=300
        )
        fig.update_layout(coloraxis_showscale=False, yaxis_title="", xaxis_title="%")
        fig.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
        st.plotly_chart(fig, use_container_width=True)
    elif "cta_type" in cdf.columns and not cdf.empty:
        cc = cdf["cta_type"].value_counts().reset_index()
        cc.columns = ["CTA", "Count"]
        fig = px.bar(cc, x="Count", y="CTA", orientation="h", title="CTA Distribution", height=300)
        st.plotly_chart(fig, use_container_width=True)

    # Orientation pie
    orient_data = cluster_meta.get("orientation_distribution", {}).get("data", {})
    if orient_data:
        od_df = pd.DataFrame(list(orient_data.items()), columns=["Orientation", "Pct"])
        fig = px.pie(od_df, names="Orientation", values="Pct", title="Orientation", hole=0.35, height=300)
        st.plotly_chart(fig, use_container_width=True)
    elif "orientation" in cdf.columns and not cdf.empty:
        oc = cdf["orientation"].value_counts().reset_index()
        oc.columns = ["Orientation", "Count"]
        fig = px.pie(oc, names="Orientation", values="Count", title="Orientation", hole=0.35, height=300)
        st.plotly_chart(fig, use_container_width=True)

    # Dominant colours
    color_entries = cluster_meta.get("dominant_colors", {}).get("data", [])
    hex_list: list[str] = []
    if isinstance(color_entries, list):
        hex_list = [e["hex"] for e in color_entries if isinstance(e, dict) and "hex" in e]
    if hex_list:
        st.markdown("**Dominant Colours**")
        st.markdown(colour_swatches_html(hex_list), unsafe_allow_html=True)

    # Representative thumbnails (up to 3)
    rep_ids = cluster_meta.get("representative_ad_ids", [])[:3]
    if rep_ids and "ad_id" in df.columns and "local_image_path" in df.columns:
        ad_id_to_path = dict(
            zip(df["ad_id"].astype(str), df["local_image_path"].fillna("").astype(str))
        )
        thumb_paths = []
        for rid in rep_ids:
            p = resolve_image(root, ad_id_to_path.get(str(rid)))
            if p:
                thumb_paths.append(p)
        if thumb_paths:
            st.markdown("**Representative Ads**")
            tcols = st.columns(len(thumb_paths))
            for ti, tp in enumerate(thumb_paths):
                tcols[ti].image(str(tp), use_container_width=True)


def show(df: pd.DataFrame, root: Path, cluster_summary: dict) -> None:
    st.title("🔄 Cluster Comparison")
    st.markdown("Compare two clusters side by side.")

    if "cluster_id" not in df.columns:
        st.warning("No cluster_id column found.")
        return

    all_cluster_ids = sorted(df.loc[df["cluster_id"] >= 0, "cluster_id"].unique().tolist())
    if len(all_cluster_ids) < 2:
        st.warning("Need at least 2 clusters to compare.")
        return

    # Build a lookup from cluster_id → meta dict
    meta_lookup: dict[int, dict] = {}
    for c in cluster_summary.get("clusters", []):
        meta_lookup[c["cluster_id"]] = c

    total_clustered = cluster_summary.get("total_clustered_ads", 0) or len(df[df["cluster_id"] >= 0])

    sel_col1, sel_col2 = st.columns(2)
    with sel_col1:
        cid1 = st.selectbox(
            "Cluster A",
            all_cluster_ids,
            index=0,
            format_func=lambda x: f"Cluster {x}",
            key="cmp_clust1",
        )
    with sel_col2:
        idx2 = 1 if len(all_cluster_ids) > 1 else 0
        cid2 = st.selectbox(
            "Cluster B",
            all_cluster_ids,
            index=idx2,
            format_func=lambda x: f"Cluster {x}",
            key="cmp_clust2",
        )

    st.markdown("---")

    col1, col2 = st.columns(2)

    with col1:
        st.subheader(f"🔵 Cluster {cid1}")
        _cluster_charts(df, root, meta_lookup.get(cid1, {}), cid1, total_clustered)

    with col2:
        st.subheader(f"🔴 Cluster {cid2}")
        _cluster_charts(df, root, meta_lookup.get(cid2, {}), cid2, total_clustered)
