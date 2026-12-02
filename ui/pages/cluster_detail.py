"""
ui/pages/cluster_detail.py
───────────────────────────
Detailed view for a single cluster.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from utils import colour_swatches_html, parse_color_column, resolve_image, truncate


def show(
    df: pd.DataFrame,
    root: Path,
    cluster_summary: dict,
    cluster_id: int,
) -> None:
    # ── Back button ───────────────────────────────────────────────────────────
    if st.button("← Back to Cluster Explorer"):
        del st.session_state["selected_cluster"]
        st.rerun()

    # ── Find cluster data ─────────────────────────────────────────────────────
    cluster_df = df[df["cluster_id"] == cluster_id].copy() if "cluster_id" in df.columns else pd.DataFrame()

    # Find this cluster in the summary JSON
    cluster_meta: dict = {}
    for c in cluster_summary.get("clusters", []):
        if c.get("cluster_id") == cluster_id:
            cluster_meta = c
            break

    total_clustered = cluster_summary.get("total_clustered_ads", len(df))
    size = len(cluster_df)
    pct = (size / total_clustered * 100) if total_clustered > 0 else 0

    st.title(f"🔍 Cluster {cluster_id}")
    st.markdown(f"**{size} ads** · {pct:.1f}% of clustered ads")
    st.markdown("---")

    tab_overview, tab_ads, tab_analysis = st.tabs(["Overview", "All Ads", "Analysis"])

    # ── Overview tab ──────────────────────────────────────────────────────────
    with tab_overview:
        col_a, col_b = st.columns(2)

        # Brand distribution
        with col_a:
            brand_data = cluster_meta.get("brand_distribution", {}).get("data", {})
            if brand_data:
                bd_df = pd.DataFrame(
                    list(brand_data.items()), columns=["Brand", "Pct"]
                ).sort_values("Pct")
                fig = px.bar(
                    bd_df,
                    x="Pct",
                    y="Brand",
                    orientation="h",
                    title="Brand Distribution (%)",
                    text="Pct",
                    color="Pct",
                    color_continuous_scale="Teal",
                )
                fig.update_layout(
                    coloraxis_showscale=False,
                    yaxis_title="",
                    xaxis_title="%",
                )
                fig.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
                st.plotly_chart(fig, use_container_width=True)
            elif "brand" in cluster_df.columns and not cluster_df.empty:
                bc = cluster_df["brand"].value_counts().reset_index()
                bc.columns = ["Brand", "Count"]
                fig = px.bar(bc, x="Count", y="Brand", orientation="h", title="Brand Distribution")
                st.plotly_chart(fig, use_container_width=True)

        # Orientation pie
        with col_b:
            orient_data = cluster_meta.get("orientation_distribution", {}).get("data", {})
            if orient_data:
                od_df = pd.DataFrame(
                    list(orient_data.items()), columns=["Orientation", "Pct"]
                )
                fig = px.pie(od_df, names="Orientation", values="Pct", title="Orientation", hole=0.35)
                st.plotly_chart(fig, use_container_width=True)
            elif "orientation" in cluster_df.columns and not cluster_df.empty:
                oc = cluster_df["orientation"].value_counts().reset_index()
                oc.columns = ["Orientation", "Count"]
                fig = px.pie(oc, names="Orientation", values="Count", title="Orientation", hole=0.35)
                st.plotly_chart(fig, use_container_width=True)

        col_c, col_d = st.columns(2)

        # CTA bar
        with col_c:
            cta_data = cluster_meta.get("cta_distribution", {}).get("data", {})
            if cta_data:
                cd_df = pd.DataFrame(
                    list(cta_data.items()), columns=["CTA", "Pct"]
                ).sort_values("Pct")
                fig = px.bar(
                    cd_df,
                    x="Pct",
                    y="CTA",
                    orientation="h",
                    title="CTA Distribution (%)",
                    text="Pct",
                    color="Pct",
                    color_continuous_scale="Blues",
                )
                fig.update_layout(coloraxis_showscale=False, yaxis_title="", xaxis_title="%")
                fig.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
                st.plotly_chart(fig, use_container_width=True)
            elif "cta_type" in cluster_df.columns and not cluster_df.empty:
                cc = cluster_df["cta_type"].value_counts().reset_index()
                cc.columns = ["CTA", "Count"]
                fig = px.bar(cc, x="Count", y="CTA", orientation="h", title="CTA Distribution")
                st.plotly_chart(fig, use_container_width=True)

        # Format pie
        with col_d:
            fmt_data = cluster_meta.get("format_distribution", {}).get("data", {})
            if fmt_data:
                fd_df = pd.DataFrame(
                    list(fmt_data.items()), columns=["Format", "Pct"]
                )
                fig = px.pie(fd_df, names="Format", values="Pct", title="Ad Format", hole=0.35)
                st.plotly_chart(fig, use_container_width=True)
            elif "ad_format" in cluster_df.columns and not cluster_df.empty:
                fc = cluster_df["ad_format"].value_counts().reset_index()
                fc.columns = ["Format", "Count"]
                fig = px.pie(fc, names="Format", values="Count", title="Ad Format", hole=0.35)
                st.plotly_chart(fig, use_container_width=True)

        # Dominant colours
        st.subheader("Dominant Colours")
        color_entries = cluster_meta.get("dominant_colors", {}).get("data", [])
        hex_list: list[str] = []
        if isinstance(color_entries, list):
            hex_list = [e["hex"] for e in color_entries if isinstance(e, dict) and "hex" in e]
        if hex_list:
            st.markdown(colour_swatches_html(hex_list), unsafe_allow_html=True)
        elif "dominant_colors" in cluster_df.columns and not cluster_df.empty:
            all_colors: list[str] = []
            for val in cluster_df["dominant_colors"].dropna():
                all_colors.extend(parse_color_column(str(val)))
            if all_colors:
                from collections import Counter
                top_colors = [c for c, _ in Counter(all_colors).most_common(6)]
                st.markdown(colour_swatches_html(top_colors), unsafe_allow_html=True)
        else:
            st.caption("No colour data available.")

        # Layout distribution
        layout_data = cluster_meta.get("layout_distribution", {}).get("data", {})
        if layout_data and "note" not in layout_data:
            st.subheader("Layout Distribution")
            st.caption("⚠️ Layout type is a heuristic estimate, not ground truth.")
            ld_df = pd.DataFrame(
                list(layout_data.items()), columns=["Layout", "Pct"]
            ).sort_values("Pct")
            fig = px.bar(
                ld_df,
                x="Pct",
                y="Layout",
                orientation="h",
                title="Layout Distribution (%)",
                text="Pct",
                color="Pct",
                color_continuous_scale="Oranges",
            )
            fig.update_layout(coloraxis_showscale=False, yaxis_title="", xaxis_title="%")
            fig.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
            st.plotly_chart(fig, use_container_width=True)

    # ── All Ads tab ───────────────────────────────────────────────────────────
    with tab_ads:
        if cluster_df.empty:
            st.info("No ads found for this cluster.")
        else:
            st.markdown(f"Showing **{len(cluster_df)}** ads in Cluster {cluster_id}")
            cols_per_row = 3
            rows = [
                cluster_df.iloc[i : i + cols_per_row]
                for i in range(0, len(cluster_df), cols_per_row)
            ]
            for row in rows:
                cols = st.columns(cols_per_row)
                for col_idx, (_, ad) in enumerate(row.iterrows()):
                    with cols[col_idx]:
                        # Image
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

                        brand = ad.get("brand", "—")
                        fmt = ad.get("ad_format", "—")
                        cta = ad.get("cta_type", "—")
                        text = truncate(str(ad.get("primary_text", "")), 100)
                        start = ad.get("start_date", "—")
                        lib_url = ad.get("ad_library_url", "")

                        st.markdown(f"**{brand}** · `{fmt}`")
                        st.markdown(f"*{cta}*")
                        if text:
                            st.caption(text)
                        if start and start != "nan":
                            st.caption(f"Started: {start}")
                        if lib_url and isinstance(lib_url, str) and lib_url.startswith("http"):
                            st.markdown(f"[View in Ad Library ↗]({lib_url})")
                        st.markdown("---")

    # ── Analysis tab ─────────────────────────────────────────────────────────
    with tab_analysis:
        with st.expander("Raw Cluster Summary Entry", expanded=True):
            if cluster_meta:
                st.json(cluster_meta)
            else:
                st.info("No cluster summary data available for this cluster.")
