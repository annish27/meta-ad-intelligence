"""
ui/app.py
──────────
Streamlit entry point.

Stage 8 — not yet implemented.
This file is a placeholder created during the project scaffold (Stage 1).
"""

import streamlit as st

st.set_page_config(
    page_title="Meta Ad Intelligence",
    page_icon="📊",
    layout="wide",
)

st.title("📊 Meta Ad Intelligence Dashboard")
st.info(
    "Dashboard not yet built. "
    "Run the full pipeline first:\n\n"
    "1. `python scraper/scraper.py`\n"
    "2. `python analysis/image_downloader.py`\n"
    "3. `python analysis/image_features.py`\n"
    "4. `python analysis/clustering.py`\n"
    "5. `python analysis/cluster_analysis.py`\n"
    "6. `streamlit run ui/app.py`"
)
