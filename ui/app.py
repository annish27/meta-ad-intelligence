"""
ui/app.py
──────────
Streamlit entry point for the Meta Ad Intelligence dashboard.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Meta Ad Intelligence",
    page_icon="📊",
    layout="wide",
)

ROOT = Path(__file__).resolve().parent.parent
UI_DIR = Path(__file__).resolve().parent
if str(UI_DIR) not in sys.path:
    sys.path.insert(0, str(UI_DIR))

from utils import get_data_provenance_label


@st.cache_data
def load_data() -> pd.DataFrame:
    candidates = [
        ROOT / "output" / "clustered_ads.csv",
        ROOT / "data" / "real_ads.csv",
        ROOT / "data" / "ads.csv",
    ]
    for p in candidates:
        if p.exists():
            df = pd.read_csv(p, low_memory=False)
            if "ad_id" in df.columns:
                df["ad_id"] = df["ad_id"].astype(str)
            if "cluster_id" in df.columns:
                df["cluster_id"] = (
                    pd.to_numeric(df["cluster_id"], errors="coerce")
                    .fillna(-1)
                    .astype(int)
                )
            else:
                df["cluster_id"] = -1
            if "is_sample_data" in df.columns:
                df["is_sample_data"] = (
                    df["is_sample_data"]
                    .fillna(False)
                    .astype(str)
                    .str.lower()
                    .isin(["true", "1"])
                )
            else:
                df["is_sample_data"] = False
            return df
    return pd.DataFrame()


@st.cache_data
def load_cluster_summary() -> dict:
    p = ROOT / "output" / "cluster_summary.json"
    if p.exists():
        try:
            with open(p, encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            pass
    return {}


@st.cache_data
def load_clustering_meta() -> dict:
    p = ROOT / "output" / "clustering_meta.json"
    if p.exists():
        try:
            with open(p, encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            pass
    return {}


df = load_data()
cluster_summary = load_cluster_summary()
clustering_meta = load_clustering_meta()

# ── Clear data provenance banner (never mix real & sample silently) ────────────
if not df.empty:
    prov_type, prov_label = get_data_provenance_label(df)
    if prov_type == "real":
        st.sidebar.success(f"🟢 {prov_label}")
    elif prov_type == "sample":
        st.sidebar.warning(f"🟡 {prov_label}")
        st.warning(
            "⚠️ **Sample/mock data active** — This dataset contains synthetic ads for testing. "
            "Metrics do not reflect live campaigns."
        )
    elif prov_type == "mixed":
        st.sidebar.error(f"⚠️ {prov_label}")
        st.error("⚠️ Dataset contains both real and sample/mock ads.")

# ── Sidebar navigation ────────────────────────────────────────────────────────
st.sidebar.title("📊 Meta Ad Intelligence")
st.sidebar.markdown("---")

NAV_PAGES = [
    "📊 Dashboard",
    "🔍 Cluster Explorer",
    "🏷️ Brand Explorer",
    "⚖️ Brand Comparison",
    "🔄 Cluster Comparison",
    "🔎 Ad Search",
    "📄 Ad Detail",
]

# Handle programmatic jump to Ad Detail or Cluster Detail
if "nav_override" in st.session_state:
    target_nav = st.session_state.pop("nav_override")
    if target_nav in NAV_PAGES:
        st.session_state["nav_radio"] = target_nav

page = st.sidebar.radio(
    "Navigate",
    NAV_PAGES,
    key="nav_radio",
    label_visibility="collapsed",
)

st.sidebar.markdown("---")
if not df.empty:
    st.sidebar.caption(f"**{len(df):,}** total ads")
    if "brand" in df.columns:
        st.sidebar.caption(f"**{df['brand'].nunique()}** brands")
    if "cluster_id" in df.columns:
        n_cl = df.loc[df["cluster_id"] >= 0, "cluster_id"].nunique()
        n_uncl = int((df["cluster_id"] < 0).sum())
        st.sidebar.caption(f"**{n_cl}** clusters · **{n_uncl}** unclustered")

# ── Route to page ─────────────────────────────────────────────────────────────
if df.empty:
    st.error(
        "No data found. Expected one of:\n"
        "- `output/clustered_ads.csv`\n"
        "- `data/real_ads.csv`\n"
        "- `data/ads.csv`\n\n"
        "Run the pipeline first."
    )
else:
    if page == "📊 Dashboard":
        from pages import dashboard
        dashboard.show(df, ROOT, cluster_summary, clustering_meta)

    elif page == "🔍 Cluster Explorer":
        from pages import clusters
        clusters.show(df, ROOT, cluster_summary, clustering_meta)

    elif page == "🏷️ Brand Explorer":
        from pages import brands
        brands.show(df, ROOT)

    elif page == "⚖️ Brand Comparison":
        from pages import brand_comparison
        brand_comparison.show(df, ROOT)

    elif page == "🔄 Cluster Comparison":
        from pages import cluster_comparison
        cluster_comparison.show(df, ROOT, cluster_summary)

    elif page == "🔎 Ad Search":
        from pages import ad_search
        ad_search.show(df, ROOT)

    elif page == "📄 Ad Detail":
        from pages import ad_detail
        ad_detail.show(df, ROOT)
