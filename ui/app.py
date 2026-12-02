"""
ui/app.py
──────────
Streamlit entry point for the Meta Ad Intelligence dashboard.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st

# ── Page configuration (must be first Streamlit call) ─────────────────────────
st.set_page_config(
    page_title="Meta Ad Intelligence",
    page_icon="📊",
    layout="wide",
)

# ── Resolve workspace root (two levels up from ui/app.py) ─────────────────────
ROOT = Path(__file__).resolve().parent.parent


# ── Data loading ──────────────────────────────────────────────────────────────

@st.cache_data
def load_data() -> pd.DataFrame:
    candidates = [
        ROOT / "data" / "real_ads.csv",
        ROOT / "output" / "clustered_ads.csv",
        ROOT / "data" / "ads.csv",
    ]
    for p in candidates:
        if p.exists():
            df = pd.read_csv(p, low_memory=False)
            # Normalise cluster_id
            if "cluster_id" in df.columns:
                df["cluster_id"] = (
                    pd.to_numeric(df["cluster_id"], errors="coerce")
                    .fillna(-1)
                    .astype(int)
                )
            else:
                df["cluster_id"] = -1
            # Normalise is_sample_data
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


# ── Load data ─────────────────────────────────────────────────────────────────
df = load_data()
cluster_summary = load_cluster_summary()

# ── Sample data warning ───────────────────────────────────────────────────────
if not df.empty and df.get("is_sample_data", pd.Series(dtype=bool)).any():
    st.warning(
        "⚠️ Some or all ads in this dataset are **sample / synthetic data**. "
        "Metrics may not reflect real campaign performance."
    )

# ── Sidebar navigation ────────────────────────────────────────────────────────
st.sidebar.title("📊 Meta Ad Intelligence")
st.sidebar.markdown("---")

page = st.sidebar.radio(
    "Navigate",
    [
        "📊 Dashboard",
        "🔍 Cluster Explorer",
        "🏷️ Brand Explorer",
        "⚖️ Brand Comparison",
        "🔄 Cluster Comparison",
        "🔎 Ad Search",
    ],
    label_visibility="collapsed",
)

st.sidebar.markdown("---")
if not df.empty:
    st.sidebar.caption(f"**{len(df):,}** ads loaded")
    if "brand" in df.columns:
        st.sidebar.caption(f"**{df['brand'].nunique()}** brands")

# ── Route to page ─────────────────────────────────────────────────────────────
if df.empty:
    st.error(
        "No data found. Expected one of:\n"
        "- `data/real_ads.csv`\n"
        "- `output/clustered_ads.csv`\n"
        "- `data/ads.csv`\n\n"
        "Run the full pipeline first."
    )
else:
    if page == "📊 Dashboard":
        from pages import dashboard
        dashboard.show(df, ROOT)

    elif page == "🔍 Cluster Explorer":
        from pages import clusters
        clusters.show(df, ROOT, cluster_summary)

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
