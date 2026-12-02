"""
scraper/config.py
─────────────────
Central configuration for the Meta Ad Library scraper.

All brand names, search parameters, delays, and field mappings live here.
Edit this file to add brands, adjust rate limits, or change output paths.
Do not put secrets here — use the .env file instead.
"""

import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

# ── Project root ───────────────────────────────────────────────────────────────
ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
IMAGES_DIR = ROOT_DIR / "images"
OUTPUT_DIR = ROOT_DIR / "output"
VISUALIZATIONS_DIR = OUTPUT_DIR / "visualizations"

# ── Brands to scrape ───────────────────────────────────────────────────────────
# Format: (search_query, brand_slug, display_name)
# search_query  — text typed into the Ad Library search box
# brand_slug    — used for file names and image folder names (lowercase, no spaces)
# display_name  — shown in the UI and dataset
#
# Required brands (10) + additional similar Indian D2C health/wellness brands (3)

BRANDS = [
    # ── Required brands ────────────────────────────────────────────────────────
    ("Kapiva",            "kapiva",           "Kapiva"),
    ("OZiva",             "oziva",            "OZiva"),
    ("Zandu",             "zandu",            "Zandu"),
    ("Dabur",             "dabur",            "Dabur"),
    ("Himalaya Wellness", "himalaya",         "Himalaya Wellness"),
    ("Patanjali",         "patanjali",        "Patanjali"),
    ("Wow Skin Science",  "wow_skin_science", "Wow Skin Science"),
    ("MuscleBlaze",       "muscleblaze",      "MuscleBlaze"),
    ("HealthKart",        "healthkart",       "HealthKart"),
    ("Mamaearth",         "mamaearth",        "Mamaearth"),

    # ── Additional similar Indian D2C health/wellness brands ────────────────────
    # Beardo  — men's grooming/wellness D2C brand, strong Meta ad presence
    ("Beardo",            "beardo",           "Beardo"),
    # The Moms Co. — natural baby and mother care D2C brand
    ("The Moms Co",       "the_moms_co",      "The Moms Co."),
    # Plum Goodness — clean-beauty/wellness D2C brand
    ("Plum Goodness",     "plum_goodness",    "Plum Goodness"),
]

# ── Scraper parameters ─────────────────────────────────────────────────────────

# Country code for the Ad Library search (IN = India)
SEARCH_COUNTRY = "IN"

# Ad status filter: "active", "inactive", or "all"
ACTIVE_STATUS = "all"

# Ad type: "all" for commercial ads (not "political_and_issue_ads")
AD_TYPE = "all"

# Maximum number of ads to collect per brand
# Loaded from .env if set; default 100
MAX_ADS_PER_BRAND = int(os.getenv("MAX_ADS_PER_BRAND", 100))

# Delay between scroll actions (seconds) — be respectful of the server
SCROLL_DELAY = float(os.getenv("SCROLL_DELAY_SECONDS", 2.0))

# Delay between brands (seconds)
BRAND_DELAY = float(os.getenv("BRAND_DELAY_SECONDS", 5.0))

# Browser mode: "headless" or "headed"
BROWSER_MODE = os.getenv("BROWSER_MODE", "headless").lower()

# Optional proxy (leave empty for direct connection)
SCRAPER_PROXY = os.getenv("SCRAPER_PROXY", "").strip() or None

# ── Meta Ad Library URL template ──────────────────────────────────────────────
# This is the public URL structure used by the Ad Library's search page.
# No authentication or login required — this URL is accessible to any visitor.
AD_LIBRARY_BASE_URL = "https://www.facebook.com/ads/library/"

def build_search_url(query: str) -> str:
    """Return the Ad Library search URL for a given brand query and country."""
    from urllib.parse import urlencode
    params = {
        "active_status": ACTIVE_STATUS,
        "ad_type": AD_TYPE,
        "country": SEARCH_COUNTRY,
        "q": query,
        "search_type": "keyword_unordered",
        "media_type": "all",
    }
    return f"{AD_LIBRARY_BASE_URL}?{urlencode(params)}"

# ── Output schema ──────────────────────────────────────────────────────────────
# Canonical column order for data/ads.csv
# Columns are set to null/None when the field is unavailable — never fabricated.

ADS_CSV_COLUMNS = [
    "brand",
    "ad_id",
    "ad_status",
    "primary_text",
    "cta_type",
    "ad_format",
    "start_date",
    "end_date",
    "landing_page_url",
    "creative_url",
    "video_url",                # direct video CDN URL if available
    "preview_image_url",        # video preview thumbnail URL if available
    "local_media_path",         # primary downloaded media path (.mp4 or .jpg)
    "local_image_path",         # representative .jpg path (image, extracted frame, or preview)
    "local_frame_paths",        # pipe-separated extracted video frame paths
    "local_card_paths",         # pipe-separated downloaded card image/frame paths
    "media_assets_json",        # JSON list of per-card/asset media URLs from snapshot
    "page_name",
    "page_id",
    "platforms",
    "ad_library_url",
    # ── Media-type fields (added for media-aware pipeline) ────────────────────
    "media_type",               # IMAGE | VIDEO | CAROUSEL | DCO | DPA | UNKNOWN
    "media_source",             # direct_image | video_file | video_preview | card_image | card_video | card_video_preview | card_mixed | none
    "carousel_card_count",      # number of cards for CAROUSEL/DCO/DPA
    "media_download_status",    # pending | downloaded | preview_only | failed | no_asset
    "frame_count",              # frames extracted for video / video-card ads
    "visual_processing_status", # pending | ok | preview_only | unavailable
    # ── Visual feature fields (added by image_features.py) ───────────────────
    "orientation",
    "width",
    "height",
    "dominant_colors",
    "color_names",
    "aspect_ratio",
    "text_density",
    "text_density_raw",
    "text_density_method",      # ocr | heuristic_edge_proxy | unavailable
    "layout_type",
    "file_size_kb",
    # ── Cluster fields (added by clustering.py) ───────────────────────────────
    "cluster_id",
    "pca_x",
    "pca_y",
    # ── Metadata ─────────────────────────────────────────────────────────────
    "scraped_at",
    "is_sample_data",
]

# ── Embedding configuration ────────────────────────────────────────────────────
# Controls which embedding tier is used in analysis/embeddings.py

EMBEDDING_TIER = os.getenv("EMBEDDING_TIER", "auto").lower()
# "resnet"  — ResNet-18 via torchvision
# "hog"     — Colour histogram + HOG via scikit-image
# "auto"    — Try resnet, fall back to hog

# ── Clustering configuration ──────────────────────────────────────────────────
CLUSTER_K_MIN = 2
CLUSTER_K_MAX = 15          # hard upper bound; actual max is min(this, n_images//3)
CLUSTER_K_MIN_IMAGES = 15   # if fewer images than this, cap k at 3

# ── Sample data flag ───────────────────────────────────────────────────────────
IS_SAMPLE_DATA = os.getenv("IS_SAMPLE_DATA", "false").lower() == "true"
