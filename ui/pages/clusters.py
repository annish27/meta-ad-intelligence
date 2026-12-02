"""
ui/pages/clusters.py
─────────────────────
Cluster Explorer — grid of cluster cards + detail drill-down.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from utils import colour_swatches_html, resolve_image


def show(df: pd.DataFrame, root: Path, cluster_summary: dict) -> None:
    # If a cluster was selected, show its detail page instead
    if "selected_cluster" in st.session_state:
        from pages import cluster_detail
        cluster_detail.show(df, root, cluster_summary, st.session_state["selected_cluster"])
        return

    st.title("🔍 Cluster Explorer")
    st.markdown("Browse all ad clusters identified by the analysis pipeline.")

    clusters = cluster_summary.get("clusters", [])

    if not clusters:
        # Fall back to computing from the dataframe itself
        st.info(
            "No cluster summary found. Showing clusters derived from data."
        )
        if "cluster_id" not in df.columns:
            st.warning("No cluster_id column found in the data.")
            return
        clusters_in_df = sorted(df.loc[df["cluster_id"] >= 0, "cluster_id"].unique())
        clusters = [{"cluster_id": int(c)} for c in clusters_in_df]

    total_clustered = cluster_summary.get("total_clustered_ads", 0) or len(
        df[df["cluster_id"] >= 0] if "cluster_id" in df.columns else df
    )

    # Build lookup: representative_ad_ids → local_image_path
    # We'll resolve images by joining on ad_id
    ad_id_to_path: dict[str, str] = {}
    if "ad_id" in df.columns and "local_image_path" in df.columns:
        for _, row in df[["ad_id", "local_image_path"]].dropna().iterrows():
            ad_id_to_path[str(row["ad_id"])] = str(row["local_image_path"])

    # Render cards in rows of 3
    cols_per_row = 3
    for row_start in range(0, len(clusters), cols_per_row):
        row_clusters = clusters[row_start : row_start + cols_per_row]
        cols = st.columns(cols_per_row)

        for col_idx, cluster_meta in enumerate(row_clusters):
            cid = cluster_meta.get("cluster_id", row_start + col_idx)
            size = cluster_meta.get("size", 0)
            if not size and "cluster_id" in df.columns:
                size = int((df["cluster_id"] == cid).sum())
            pct = cluster_meta.get("pct_of_clustered", 0)
            if not pct and total_clustered > 0:
                pct = size / total_clustered * 100

            brand_dist = cluster_meta.get("brand_distribution", {}).get("data", {})
            top_brands = list(brand_dist.keys())[:3] if brand_dist else []
            n_brands = len(brand_dist) if brand_dist else (
                df.loc[df["cluster_id"] == cid, "brand"].nunique()
                if "cluster_id" in df.columns and "brand" in df.columns
                else 0
            )

            # Dominant colours
            color_entries = cluster_meta.get("dominant_colors", {}).get("data", [])
            hex_list: list[str] = []
            if isinstance(color_entries, list):
                hex_list = [
                    e["hex"] for e in color_entries if isinstance(e, dict) and "hex" in e
                ]

            # Representative ad thumbnails (up to 4)
            rep_ids = cluster_meta.get("representative_ad_ids", [])[:4]

            with cols[col_idx]:
                st.markdown(
                    f"""
                    <div style="border:1px solid #ddd;border-radius:8px;padding:12px;
                    margin-bottom:8px;background:#fafafa;">
                    <h4 style="margin:0 0 4px 0;">Cluster {cid}</h4>
                    <p style="margin:0;color:#555;font-size:13px;">
                        {size} ads &nbsp;·&nbsp; {n_brands} brands &nbsp;·&nbsp; {pct:.1f}%
                    </p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                if top_brands:
                    st.markdown("**Top brands:** " + " · ".join(top_brands))

                if hex_list:
                    st.markdown(colour_swatches_html(hex_list), unsafe_allow_html=True)

                # Thumbnails
                if rep_ids:
                    thumb_paths = []
                    for rid in rep_ids:
                        path_str = ad_id_to_path.get(str(rid))
                        p = resolve_image(root, path_str)
                        if p:
                            thumb_paths.append(p)

                    if thumb_paths:
                        thumb_cols = st.columns(min(len(thumb_paths), 4))
                        for ti, tp in enumerate(thumb_paths[:4]):
                            thumb_cols[ti].image(str(tp), use_container_width=True)

                if st.button(f"View Details →", key=f"cluster_btn_{cid}"):
                    st.session_state["selected_cluster"] = cid
                    st.rerun()

                st.markdown("<br>", unsafe_allow_html=True)
