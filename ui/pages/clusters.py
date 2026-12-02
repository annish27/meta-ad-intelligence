"""
ui/pages/clusters.py
─────────────────────
Cluster Explorer — grid of cluster cards + drill-down into Cluster Detail.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Optional

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from utils import colour_swatches_html, resolve_image, truncate


def show(
    df: pd.DataFrame,
    root: Path,
    cluster_summary: dict,
    clustering_meta: Optional[dict] = None,
) -> None:
    if "selected_cluster" in st.session_state:
        from pages import cluster_detail
        cluster_detail.show(df, root, cluster_summary, int(st.session_state["selected_cluster"]))
        return

    st.title("🔍 Cluster Explorer")
    st.markdown("Explore visual creative clusters discovered via ResNet-18 embeddings + PCA + KMeans.")

    meta = clustering_meta or {}
    unclustered_n = int((df["cluster_id"] < 0).sum()) if "cluster_id" in df.columns else 0
    k_sel = cluster_summary.get("k_selected") or meta.get("k_selected")
    sil_sel = cluster_summary.get("selected_k_silhouette") or meta.get("selected_k_silhouette")
    tier = cluster_summary.get("embedding_tier") or meta.get("embedding_tier", "unknown")

    if k_sel:
        st.info(
            f"**{k_sel} clusters** · Embedding tier: `{tier}` · "
            f"Silhouette at k={k_sel}: `{sil_sel}` · "
            f"Unclustered (unavailable media): **{unclustered_n}** ads"
        )

    clusters = cluster_summary.get("clusters", [])
    if not clusters:
        if "cluster_id" not in df.columns:
            st.warning("No cluster_id column found in the data.")
            return
        clusters_in_df = sorted(df.loc[df["cluster_id"] >= 0, "cluster_id"].unique())
        clusters = [{"cluster_id": int(c)} for c in clusters_in_df]

    if not clusters:
        st.warning("No clusters found. Run `python analysis/clustering.py` first.")
        return

    total_clustered = cluster_summary.get("total_clustered_ads", 0) or int(
        (df["cluster_id"] >= 0).sum() if "cluster_id" in df.columns else len(df)
    )

    ad_id_to_row: dict[str, dict] = {}
    if "ad_id" in df.columns:
        for _, row in df.iterrows():
            ad_id_to_row[str(row["ad_id"])] = row.to_dict()

    cols_per_row = 3
    for row_start in range(0, len(clusters), cols_per_row):
        row_clusters = clusters[row_start : row_start + cols_per_row]
        cols = st.columns(cols_per_row)

        for col_idx, cluster_meta in enumerate(row_clusters):
            cid = int(cluster_meta.get("cluster_id", row_start + col_idx))
            cdf = df[df["cluster_id"] == cid] if "cluster_id" in df.columns else pd.DataFrame()
            size = int(cluster_meta.get("size") or len(cdf))
            pct = float(cluster_meta.get("pct_of_clustered") or (size / total_clustered * 100 if total_clustered else 0))

            brand_dist = cluster_meta.get("brand_distribution", {}).get("data", {})
            top_brands = list(brand_dist.keys())[:3]
            n_brands = len(brand_dist) or (cdf["brand"].nunique() if "brand" in cdf.columns else 0)

            media_dist = cluster_meta.get("media_type_distribution", {}).get("data", {})
            top_media = ", ".join(f"{k} ({v:.0f}%)" for k, v in list(media_dist.items())[:2])

            color_entries = cluster_meta.get("dominant_colors", {}).get("data", [])
            hex_list = [e["hex"] for e in color_entries if isinstance(e, dict) and "hex" in e]
            desc = cluster_meta.get("description", "")
            rep_ids = [str(x) for x in cluster_meta.get("representative_ad_ids", [])][:4]

            with cols[col_idx]:
                st.markdown(
                    f"""
                    <div style="border:1px solid #ddd;border-radius:8px;padding:12px;
                    margin-bottom:8px;background:#fafafa;">
                    <h4 style="margin:0 0 4px 0;">Cluster {cid}</h4>
                    <p style="margin:0;color:#555;font-size:13px;">
                        <strong>{size} ads</strong> &nbsp;·&nbsp; {n_brands} brands &nbsp;·&nbsp; {pct:.1f}%
                    </p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                if top_brands:
                    st.markdown("**Top brands:** " + " · ".join(top_brands))
                if top_media:
                    st.caption(f"Media mix: {top_media}")
                if desc:
                    st.caption(truncate(desc, 150))
                if hex_list:
                    st.markdown(colour_swatches_html(hex_list), unsafe_allow_html=True)

                if rep_ids:
                    thumb_cols = st.columns(min(len(rep_ids), 4))
                    for ti, rid in enumerate(rep_ids[:4]):
                        rdict = ad_id_to_row.get(rid, {})
                        p = resolve_image(root, rdict.get("local_image_path"))
                        if p:
                            mtype = str(rdict.get("media_type") or "")
                            thumb_cols[ti].image(str(p), caption=mtype[:6], use_container_width=True)

                if st.button("View Cluster Details →", key=f"cluster_btn_{cid}"):
                    st.session_state["selected_cluster"] = cid
                    st.rerun()

                st.markdown("<br>", unsafe_allow_html=True)
