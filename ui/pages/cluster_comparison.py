"""
ui/pages/cluster_comparison.py
────────────────────────────────
Side-by-side comparison of two visual clusters.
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
    get_media_type,
    render_ad_creative,
    safe_str_val,
    truncate,
)


def _grouped_cluster_chart(
    cdf1: pd.DataFrame,
    cdf2: pd.DataFrame,
    name1: str,
    name2: str,
    col: str,
    title: str,
) -> None:
    if col not in cdf1.columns or col not in cdf2.columns:
        return
    rows = []
    for cname, sub in [(name1, cdf1), (name2, cdf2)]:
        s = sub[col].dropna().astype(str)
        if s.empty:
            continue
        vc = s.value_counts(normalize=True) * 100
        for cat, pct in vc.head(8).items():
            rows.append({"Cluster": cname, "Category": cat, "Share (%)": round(float(pct), 1)})
    if not rows:
        return
    fig = px.bar(
        pd.DataFrame(rows),
        x="Category",
        y="Share (%)",
        color="Cluster",
        barmode="group",
        title=title,
        text="Share (%)",
    )
    fig.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
    st.plotly_chart(fig, use_container_width=True)


def _cluster_column_detail(
    df: pd.DataFrame,
    root: Path,
    cluster_meta: dict,
    cluster_id: int,
    total_clustered: int,
) -> None:
    cdf = df[df["cluster_id"] == cluster_id].copy() if "cluster_id" in df.columns else pd.DataFrame()
    size = int(cluster_meta.get("size") or len(cdf))
    pct = float(cluster_meta.get("pct_of_clustered") or (size / total_clustered * 100 if total_clustered else 0))
    n_brands = cdf["brand"].nunique() if "brand" in cdf.columns else 0
    avg_td = cluster_meta.get("avg_text_density")
    if avg_td is None and "text_density_raw" in cdf.columns:
        s_td = pd.to_numeric(cdf["text_density_raw"], errors="coerce").dropna()
        avg_td = round(float(s_td.mean()), 4) if not s_td.empty else None

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Ads", size)
    m2.metric("% Clustered", f"{pct:.1f}%")
    m3.metric("Brands", n_brands)
    m4.metric("Avg Text Density", f"{avg_td:.3f}" if avg_td is not None else "N/A")

    if cluster_meta.get("description"):
        st.info(cluster_meta["description"])

    top_colors = aggregate_top_colors(cdf, top_n=8)
    if top_colors:
        st.markdown("**Dominant Colours**")
        st.markdown(colour_swatches_html(top_colors), unsafe_allow_html=True)

    rep_ids = [str(x) for x in cluster_meta.get("representative_ad_ids", [])][:3]
    if not rep_ids and not cdf.empty:
        rep_ids = cdf["ad_id"].astype(str).head(3).tolist()
    rep_rows = cdf[cdf["ad_id"].astype(str).isin(rep_ids)]
    if not rep_rows.empty:
        st.markdown("**Representative Creatives**")
        rcols = st.columns(len(rep_rows))
        for ri, (_, ad) in enumerate(rep_rows.iterrows()):
            with rcols[ri]:
                render_ad_creative(ad, root)
                st.caption(f"**{safe_str_val(ad.get('brand'))}** · `{get_media_type(ad)}`")
                st.caption(truncate(ad.get("primary_text"), 70))


def show(df: pd.DataFrame, root: Path, cluster_summary: dict) -> None:
    st.title("🔄 Cluster Comparison")
    st.markdown("Compare any two visual clusters side by side across brands, media types, layouts, colours, and CTAs.")

    if "cluster_id" not in df.columns:
        st.warning("No cluster_id column found.")
        return

    all_cluster_ids = sorted(df.loc[df["cluster_id"] >= 0, "cluster_id"].unique().tolist())
    if len(all_cluster_ids) < 2:
        st.warning("Need at least 2 clusters to compare.")
        return

    meta_lookup: dict[int, dict] = {
        int(c["cluster_id"]): c for c in cluster_summary.get("clusters", []) if "cluster_id" in c
    }
    total_clustered = cluster_summary.get("total_clustered_ads") or int((df["cluster_id"] >= 0).sum())

    sel_col1, sel_col2 = st.columns(2)
    with sel_col1:
        cid1 = st.selectbox(
            "Cluster A", all_cluster_ids, index=0,
            format_func=lambda x: f"Cluster {x}", key="cmp_clust1",
        )
    with sel_col2:
        cid2 = st.selectbox(
            "Cluster B", all_cluster_ids, index=1 if len(all_cluster_ids) > 1 else 0,
            format_func=lambda x: f"Cluster {x}", key="cmp_clust2",
        )

    st.markdown("---")
    col1, col2 = st.columns(2)
    with col1:
        st.subheader(f"🔵 Cluster {cid1}")
        _cluster_column_detail(df, root, meta_lookup.get(cid1, {}), cid1, total_clustered)
    with col2:
        st.subheader(f"🔴 Cluster {cid2}")
        _cluster_column_detail(df, root, meta_lookup.get(cid2, {}), cid2, total_clustered)

    st.markdown("---")
    st.subheader("Head-to-Head Cluster Metric Comparison")
    cdf1 = df[df["cluster_id"] == cid1]
    cdf2 = df[df["cluster_id"] == cid2]
    n1, n2 = f"Cluster {cid1}", f"Cluster {cid2}"

    g1, g2 = st.columns(2)
    with g1:
        _grouped_cluster_chart(cdf1, cdf2, n1, n2, "brand", "Brand Distribution (%)")
    with g2:
        media_col = "media_type" if "media_type" in df.columns else "ad_format"
        _grouped_cluster_chart(cdf1, cdf2, n1, n2, media_col, "Media-Type Mix (%)")

    g3, g4 = st.columns(2)
    with g3:
        _grouped_cluster_chart(cdf1, cdf2, n1, n2, "layout_type", "Layout Distribution (% Heuristic)")
    with g4:
        _grouped_cluster_chart(cdf1, cdf2, n1, n2, "cta_type", "CTA Distribution (%)")

    _grouped_cluster_chart(cdf1, cdf2, n1, n2, "orientation", "Orientation (%)")
