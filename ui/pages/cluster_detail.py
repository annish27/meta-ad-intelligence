"""
ui/pages/cluster_detail.py
───────────────────────────
Detailed view for a single cluster — charts, representative creatives,
and searchable/filterable gallery of all ads in the cluster.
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
    get_media_type,
    render_ad_creative,
    safe_str_val,
    truncate,
)


def show(
    df: pd.DataFrame,
    root: Path,
    cluster_summary: dict,
    cluster_id: int,
) -> None:
    if st.button("← Back to Cluster Explorer"):
        if "selected_cluster" in st.session_state:
            del st.session_state["selected_cluster"]
        st.rerun()

    cluster_df = df[df["cluster_id"] == cluster_id].copy() if "cluster_id" in df.columns else pd.DataFrame()

    cluster_meta: dict = {}
    for c in cluster_summary.get("clusters", []):
        if int(c.get("cluster_id", -99)) == int(cluster_id):
            cluster_meta = c
            break

    total_dataset = len(df)
    total_clustered = cluster_summary.get("total_clustered_ads") or int((df["cluster_id"] >= 0).sum())
    size = len(cluster_df)
    pct_clustered = (size / total_clustered * 100) if total_clustered > 0 else 0.0
    pct_total = (size / total_dataset * 100) if total_dataset > 0 else 0.0

    st.title(f"🔍 Cluster {cluster_id}")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Ads in Cluster", size)
    m2.metric("% of Clustered", f"{pct_clustered:.1f}%")
    m3.metric("% of Total Dataset", f"{pct_total:.1f}%")
    avg_td = cluster_meta.get("avg_text_density")
    if avg_td is None and "text_density_raw" in cluster_df.columns:
        s_td = pd.to_numeric(cluster_df["text_density_raw"], errors="coerce").dropna()
        avg_td = round(float(s_td.mean()), 4) if not s_td.empty else None
    m4.metric("Avg Text Density", f"{avg_td:.3f}" if avg_td is not None else "N/A")

    if cluster_meta.get("description"):
        st.info(cluster_meta["description"])

    st.markdown("---")

    tab_overview, tab_reps, tab_ads, tab_raw = st.tabs([
        "Overview & Distributions",
        "Representative Creatives",
        f"All Ads ({size})",
        "Cluster Summary JSON",
    ])

    # ── Overview Tab ──────────────────────────────────────────────────────────
    with tab_overview:
        col_a, col_b = st.columns(2)
        with col_a:
            if "brand" in cluster_df.columns and not cluster_df.empty:
                bc = cluster_df["brand"].value_counts().reset_index()
                bc.columns = ["Brand", "Count"]
                fig = px.bar(
                    bc, x="Count", y="Brand", orientation="h",
                    title="Brand Distribution", text="Count",
                    color="Count", color_continuous_scale="Teal",
                )
                fig.update_layout(coloraxis_showscale=False, yaxis={"categoryorder": "total ascending"}, yaxis_title="")
                fig.update_traces(textposition="outside")
                st.plotly_chart(fig, use_container_width=True)

        with col_b:
            media_col = "media_type" if "media_type" in cluster_df.columns else "ad_format"
            if media_col in cluster_df.columns and not cluster_df.empty:
                mc = cluster_df[media_col].fillna("UNKNOWN").value_counts().reset_index()
                mc.columns = ["Media Type", "Count"]
                fig = px.pie(mc, names="Media Type", values="Count", title="Media Type Distribution", hole=0.35)
                st.plotly_chart(fig, use_container_width=True)

        col_c, col_d = st.columns(2)
        with col_c:
            if "orientation" in cluster_df.columns and not cluster_df.empty:
                oc = cluster_df["orientation"].dropna().value_counts().reset_index()
                oc.columns = ["Orientation", "Count"]
                fig = px.pie(oc, names="Orientation", values="Count", title="Orientation", hole=0.35)
                st.plotly_chart(fig, use_container_width=True)

        with col_d:
            if "cta_type" in cluster_df.columns and not cluster_df.empty:
                cc = cluster_df["cta_type"].dropna().value_counts().head(10).reset_index()
                cc.columns = ["CTA", "Count"]
                fig = px.bar(
                    cc, x="Count", y="CTA", orientation="h",
                    title="CTA Distribution", text="Count",
                    color="Count", color_continuous_scale="Blues",
                )
                fig.update_layout(coloraxis_showscale=False, yaxis={"categoryorder": "total ascending"}, yaxis_title="")
                fig.update_traces(textposition="outside")
                st.plotly_chart(fig, use_container_width=True)

        col_e, col_f = st.columns(2)
        with col_e:
            if "layout_type" in cluster_df.columns and not cluster_df.empty:
                lc = cluster_df["layout_type"].dropna().value_counts().reset_index()
                lc.columns = ["Layout (heuristic)", "Count"]
                fig = px.bar(
                    lc, x="Count", y="Layout (heuristic)", orientation="h",
                    title="Layout Distribution (Heuristic)", text="Count",
                    color="Count", color_continuous_scale="Oranges",
                )
                fig.update_layout(coloraxis_showscale=False, yaxis={"categoryorder": "total ascending"}, yaxis_title="")
                fig.update_traces(textposition="outside")
                st.plotly_chart(fig, use_container_width=True)

        with col_f:
            if "text_density" in cluster_df.columns and not cluster_df.empty:
                tdc = cluster_df["text_density"].dropna().value_counts().reset_index()
                tdc.columns = ["Text Density", "Count"]
                fig = px.pie(tdc, names="Text Density", values="Count", title="Text Density Buckets", hole=0.35)
                st.plotly_chart(fig, use_container_width=True)

        if "ad_status" in cluster_df.columns and not cluster_df.empty:
            sc = cluster_df["ad_status"].fillna("unknown").value_counts().reset_index()
            sc.columns = ["Status", "Count"]
            st.markdown("**Active / Inactive Split:** " + " · ".join(f"{r['Status']}: {r['Count']}" for _, r in sc.iterrows()))

        st.subheader("Dominant Colours")
        top_hex = aggregate_top_colors(cluster_df, top_n=8)
        if top_hex:
            st.markdown(colour_swatches_html(top_hex), unsafe_allow_html=True)
            if "color_names" in cluster_df.columns:
                cnames = cluster_df["color_names"].dropna().astype(str).str.split("|").explode()
                top_names = Counter(cnames[cnames.str.strip() != ""]).most_common(6)
                if top_names:
                    st.caption("Top colour names: " + ", ".join(f"{n} ({c})" for n, c in top_names))

    # ── Representative Creatives Tab ──────────────────────────────────────────
    with tab_reps:
        st.subheader("Centroid-Nearest Representative Creatives")
        rep_ids = [str(x) for x in cluster_meta.get("representative_ad_ids", [])]
        if not rep_ids and not cluster_df.empty:
            rep_ids = cluster_df["ad_id"].astype(str).head(5).tolist()

        rep_rows = cluster_df[cluster_df["ad_id"].astype(str).isin(rep_ids)]
        if rep_rows.empty:
            st.info("No representative creatives found.")
        else:
            rcols = st.columns(min(len(rep_rows), 3))
            for idx, (_, ad) in enumerate(rep_rows.iterrows()):
                with rcols[idx % len(rcols)]:
                    render_ad_creative(ad, root)
                    st.markdown(f"**{safe_str_val(ad.get('brand'))}** · `{get_media_type(ad)}`")
                    st.caption(f"Layout (heuristic): {safe_str_val(ad.get('layout_type'))} · CTA: {safe_str_val(ad.get('cta_type'))}")
                    st.caption(truncate(ad.get("primary_text"), 100))
                    if st.button("Inspect Ad →", key=f"rep_inspect_{cluster_id}_{ad.get('ad_id')}"):
                        st.session_state["selected_ad_id"] = str(ad.get("ad_id"))
                        st.session_state["previous_page"] = "🔍 Cluster Explorer"
                        st.session_state["nav_override"] = "📄 Ad Detail"
                        st.rerun()

    # ── All Ads Tab (Filterable) ──────────────────────────────────────────────
    with tab_ads:
        if cluster_df.empty:
            st.info("No ads found for this cluster.")
        else:
            f1, f2, f3, f4 = st.columns(4)
            brand_opts = ["All"] + sorted(cluster_df["brand"].dropna().unique().tolist())
            media_opts = ["All"] + sorted(cluster_df["media_type"].dropna().unique().tolist()) if "media_type" in cluster_df.columns else ["All"]
            status_opts = ["All", "active", "inactive"]
            sel_brand = f1.selectbox("Filter Brand", brand_opts, key=f"cd_brand_{cluster_id}")
            sel_media = f2.selectbox("Filter Media Type", media_opts, key=f"cd_media_{cluster_id}")
            sel_status = f3.selectbox("Filter Status", status_opts, key=f"cd_status_{cluster_id}")
            q_text = f4.text_input("Search Copy / Ad ID", "", key=f"cd_query_{cluster_id}")

            sub = cluster_df.copy()
            if sel_brand != "All":
                sub = sub[sub["brand"] == sel_brand]
            if sel_media != "All" and "media_type" in sub.columns:
                sub = sub[sub["media_type"] == sel_media]
            if sel_status != "All" and "ad_status" in sub.columns:
                sub = sub[sub["ad_status"].astype(str).str.lower() == sel_status]
            if q_text.strip():
                ql = q_text.strip().lower()
                sub = sub[
                    sub["primary_text"].fillna("").astype(str).str.lower().str.contains(ql, na=False)
                    | sub["ad_id"].astype(str).str.lower().str.contains(ql, na=False)
                ]

            st.markdown(f"Showing **{len(sub)}** of **{len(cluster_df)}** ads in Cluster {cluster_id}")

            cols_per_row = 3
            for start in range(0, len(sub), cols_per_row):
                chunk = sub.iloc[start : start + cols_per_row]
                cols = st.columns(cols_per_row)
                for ci, (_, ad) in enumerate(chunk.iterrows()):
                    with cols[ci]:
                        render_ad_creative(ad, root)
                        brand = safe_str_val(ad.get("brand"))
                        mtype = get_media_type(ad)
                        cta = safe_str_val(ad.get("cta_type"))
                        text = truncate(ad.get("primary_text"), 100)
                        lib_url = safe_str_val(ad.get("ad_library_url"), "")

                        st.markdown(f"**{brand}** · `{mtype}` · *{cta}*")
                        if text:
                            st.caption(text)
                        bcol1, bcol2 = st.columns(2)
                        if bcol1.button("Inspect Ad →", key=f"cd_ad_{cluster_id}_{ad.get('ad_id')}"):
                            st.session_state["selected_ad_id"] = str(ad.get("ad_id"))
                            st.session_state["previous_page"] = "🔍 Cluster Explorer"
                            st.session_state["nav_override"] = "📄 Ad Detail"
                            st.rerun()
                        if lib_url.startswith("http"):
                            bcol2.markdown(f"[Ad Library ↗]({lib_url})")
                        st.markdown("---")

    # ── Raw JSON Tab ──────────────────────────────────────────────────────────
    with tab_raw:
        if cluster_meta:
            st.json(cluster_meta)
        else:
            st.info("No cluster summary metadata found for this cluster.")
