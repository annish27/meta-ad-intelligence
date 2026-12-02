# Meta Ads Library Scraper & Visual Clustering

> **Ad Intelligence Dashboard for Indian Health & Wellness D2C Brands**

---

## Overview

This project collects advertisements from the Meta (Facebook/Instagram) Ad Library for leading Indian health and wellness D2C brands, processes the creative images, clusters them by visual similarity, and presents everything in an interactive Streamlit dashboard.

The dashboard lets you explore the full ad dataset — from a high-level summary down to an individual creative — and compare brands and visual clusters side by side.

---

## Problem Statement

Understanding how competing brands advertise — what creatives they run, what calls to action they use, what visual patterns dominate — is valuable competitive intelligence. The Meta Ad Library is a public transparency tool that makes this data accessible to anyone. This project automates that collection and analysis for the Indian health and wellness D2C category.

---

## Implementation Status

| Feature | Status |
|---|---|
| Meta Ad Library scraper (Playwright, country=IN, all ad types) | ✅ Implemented |
| GraphQL response interception + pagination via scroll | ✅ Implemented |
| Raw JSON saved per brand to `data/raw/` | ✅ Implemented |
| Field normalisation: ad_id, text, CTA, format, dates, platforms, URLs | ✅ Implemented |
| Master dataset: `data/ads.csv` + `data/ads.json` | ✅ Implemented |
| Mock/sample dataset for pipeline testing without scraping | ✅ Implemented |
| Creative image downloading to `images/<brand>/` | 🔲 Planned (Stage 4) |
| Visual feature extraction: orientation, dominant colours, text density | 🔲 Planned (Stage 5) |
| Image embeddings (ResNet-18 / HOG fallback) | 🔲 Planned (Stage 6) |
| Visual clustering (KMeans + elbow/silhouette evaluation) | 🔲 Planned (Stage 6) |
| Cluster analysis: brand distribution, CTA, colours, layout summaries | 🔲 Planned (Stage 7) |
| Streamlit dashboard | 🔲 Planned (Stage 8) |
| Cluster explorer + brand explorer | 🔲 Planned (Stage 9) |
| Brand comparison + cluster comparison | 🔲 Planned (Stage 10) |
| Ad filtering and full-text search | 🔲 Planned (Stage 11) |

---

## Scraping Notes

**Why no official API?** The Meta Ad Library API (`/ads_archive`) only returns political/issue ads globally, and commercial ads delivered in the EU/UK. Indian-only commercial ads — the target of this project — are not accessible through it.

**What this scraper does instead:** It opens the public Ad Library website (`facebook.com/ads/library/?country=IN`) in a headless browser and intercepts the GraphQL JSON responses that the page fetches as it loads and scrolls. This is the same data any logged-out visitor sees. No login, no credentials, no CAPTCHA solving.

**Verified working:** 20 real ads retrieved for Kapiva, 20 for OZiva, all with genuine ad IDs, ad copy, CTA types, start/end dates, landing URLs, and creative image URLs.

---

## Architecture

> Components marked 🔲 are planned and not yet implemented.

```
Meta Ad Library (public search, country=IN)
        ↓  Playwright headless browser intercepts GraphQL responses
   Scraper  (scraper/scraper.py)                      ✅ implemented
        ↓  data/raw/<brand>.json
   Parser + Cleaner  (scraper/parser.py)              ✅ implemented
        ↓  data/ads.csv + data/ads.json
   Image Downloader  (analysis/image_downloader.py)   🔲 planned
        ↓  images/<brand>/<ad_id>.jpg
   Feature Extractor  (analysis/image_features.py)    🔲 planned
        ↓  orientation, dominant colours, text density added to dataset
   Embedding Generator  (analysis/embeddings.py)      🔲 planned
        ↓  ResNet-18 or HOG/colour-histogram vectors
   Clustering  (analysis/clustering.py)               🔲 planned
        ↓  output/clustered_ads.csv  +  elbow/silhouette plots
   Cluster Analysis  (analysis/cluster_analysis.py)   🔲 planned
        ↓  output/cluster_summary.json
   Streamlit Dashboard  (ui/app.py)                   🔲 planned
```

---

## Tech Stack

| Component | Technology | Status |
|---|---|---|
| Scraping | Python + Playwright (headless Chromium) | ✅ |
| Data storage | pandas, CSV, JSON | ✅ |
| Image processing | Pillow, scikit-image | 🔲 planned |
| Visual embeddings (primary) | ResNet-18 via torchvision | 🔲 planned |
| Visual embeddings (fallback) | Colour histogram + HOG via scikit-image | 🔲 planned |
| Text density | EasyOCR (optional) | 🔲 planned |
| Clustering | scikit-learn KMeans | 🔲 planned |
| Cluster count selection | Elbow method + silhouette score (kneed) | 🔲 planned |
| Dimensionality reduction | PCA (clustering), UMAP (visualisation) | 🔲 planned |
| Dashboard | Streamlit | 🔲 planned |
| Charts | Plotly | 🔲 planned |

---

## Installation

```bash
git clone <repository-url>
cd meta-ad-intelligence

python -m venv venv

# Windows
venv\Scripts\activate

# macOS / Linux
source venv/bin/activate
```

### Full install (recommended — includes PyTorch for ResNet-18 embeddings)

```bash
pip install -r requirements.txt
playwright install chromium
```

### Minimal install (no PyTorch — uses HOG/colour-histogram fallback)

```bash
pip install -r requirements-minimal.txt
playwright install chromium
```

> **Note on PyTorch:** For the CPU-only build (smaller download), replace the torch/torchvision lines in `requirements.txt` with the CPU wheel:
> ```bash
> pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
> ```

---

## Environment Variables

Copy `.env.example` to `.env` and edit as needed:

```bash
cp .env.example .env
```

Key settings:

| Variable | Default | Description |
|---|---|---|
| `MAX_ADS_PER_BRAND` | `100` | Maximum ads to collect per brand |
| `SCROLL_DELAY_SECONDS` | `2` | Delay between scroll actions (seconds) |
| `BRAND_DELAY_SECONDS` | `5` | Delay between brands (seconds) |
| `BROWSER_MODE` | `headless` | `headless` or `headed` |
| `EMBEDDING_TIER` | `auto` | `resnet`, `hog`, or `auto` |
| `IS_SAMPLE_DATA` | `false` | Set `true` when using mock data |

No API keys or Meta credentials are required.

---

## Running the Pipeline

Run each step in order. Each step reads from the previous step's output.

### 1. Scrape ads

```bash
python scraper/scraper.py
```

Writes one JSON file per brand to `data/raw/`. Then generates `data/ads.csv` and `data/ads.json`.

### 2. Download creative images

```bash
python analysis/image_downloader.py
```

Downloads thumbnail images to `images/<brand>/`.

### 3. Extract visual features

```bash
python analysis/image_features.py
```

Adds orientation, dominant colours, and text density columns to the dataset.

### 4. Run clustering

```bash
python analysis/clustering.py
```

Generates `output/clustered_ads.csv` and elbow/silhouette plots.

### 5. Analyse clusters

```bash
python analysis/cluster_analysis.py
```

Generates `output/cluster_summary.json`.

### 6. Launch the dashboard

```bash
streamlit run ui/app.py
```

Opens the interactive dashboard at `http://localhost:8501`.

---

## Dataset Structure

`data/ads.csv` — one row per advertisement:

| Column | Description |
|---|---|
| `brand` | Brand display name |
| `ad_id` | Unique ad identifier from the Ad Library |
| `ad_status` | `active` or `inactive` |
| `primary_text` | Main ad copy text |
| `cta_type` | Call-to-action type (e.g. `SHOP_NOW`, `LEARN_MORE`) |
| `ad_format` | `IMAGE`, `VIDEO`, or `CAROUSEL` |
| `start_date` | Date the ad started running (if available) |
| `end_date` | Date the ad stopped running (if available) |
| `landing_page_url` | Destination URL (if available) |
| `creative_url` | CDN URL of the creative image/thumbnail |
| `local_image_path` | Relative path to downloaded image |
| `page_name` | Facebook page name of the advertiser |
| `page_id` | Numeric Facebook page ID |
| `platforms` | Platforms the ad ran on (Facebook, Instagram, etc.) |
| `ad_library_url` | Direct link to this ad in the Meta Ad Library |
| `orientation` | `horizontal`, `vertical`, or `square` |
| `width` | Image width in pixels |
| `height` | Image height in pixels |
| `dominant_colors` | Top 5 dominant hex colour codes |
| `text_density` | `minimal`, `medium`, or `heavy` (OCR estimate, may be null) |
| `text_density_raw` | Raw OCR text area ratio 0–1 (may be null) |
| `layout_type` | Heuristic layout classification (may be null) |
| `cluster_id` | Assigned visual cluster (added after clustering step) |
| `scraped_at` | ISO timestamp of when this ad was collected |
| `is_sample_data` | `true` if this row is mock/sample data |

---

## Clustering Methodology

*(Full write-up in `reports/methodology.md` — updated after clustering step)*

**Visual features:** Each ad image is passed through a pretrained ResNet-18 network (or HOG + colour histogram as fallback). The penultimate layer produces a 512-dimensional feature vector capturing spatial layout, texture, and colour relationships.

**Dimensionality reduction:** PCA reduces the embedding to 50 dimensions before clustering, preserving the dominant variance while making KMeans more efficient and stable.

**Clustering:** KMeans on the PCA-reduced embeddings.

**Cluster count selection:** Both the elbow method (inertia curve) and silhouette score are computed for k = 2 to 15. The final k is chosen where the elbow occurs and the silhouette score remains reasonable.

**Visualisation:** A 2D scatter plot is generated using UMAP (or PCA as fallback) to visually confirm cluster separation.

---

## Cluster Analysis

For each cluster, the following are computed directly from the data:

| Metric | Method |
|---|---|
| Orientation distribution | From image dimensions (directly measured) |
| Dominant colour palette | KMeans on pixel RGB values (CV-derived) |
| CTA distribution | From scraped CTA field |
| Text density distribution | From OCR estimate (labelled as estimate) |
| Layout classification | Heuristic image analysis (labelled as heuristic) |
| Brand distribution | From scraped brand field |
| Representative ads | 5 ads closest to cluster centroid in embedding space |

---

## UI Pages

| Page | Description |
|---|---|
| **Dashboard** | KPI cards, format/brand/cluster charts, overview metrics |
| **Clusters** | Grid of cluster cards; click to explore a cluster |
| **Cluster Detail** | Deep-dive into one cluster: stats, charts, ad gallery |
| **Brands** | Select a brand and explore its ad portfolio |
| **Brand Comparison** | Compare two brands side by side |
| **Cluster Comparison** | Compare two clusters side by side |
| **Ad Search** | Filter and search all ads; click any ad for full detail |

---

## Limitations

- The Meta Ad Library's public search interface is a transparency tool, not an official data API. Its internal GraphQL schema can change without notice, which may require updating `scraper/parser.py`.
- Indian commercial ads are not available through the official Meta Ad Library API (`/ads_archive`), which only covers political/issue ads globally and commercial ads delivered in the EU/UK.
- Ad creative images are served as signed CDN URLs that expire after a few days. Images must be downloaded promptly after scraping.
- Video creatives are collected as thumbnail images only — video content is not analysed.
- Text density is an OCR estimate, not ground truth. It is labelled as such throughout the UI.
- Layout type classification is a heuristic. It is labelled as such throughout the UI.
- The number of retrievable ads per brand depends on Meta's search result ranking. Very active brands may have more ads available than less active ones.

---

## Future Improvements

- Scheduled scraping to track creative changes over time
- Full video creative analysis (scene detection, audio transcription)
- Stronger image embeddings (CLIP or DINOv2) for better semantic clustering
- Automated creative trend detection across date ranges
- Export of cluster reports to PDF

---

## Brands Covered

| Brand | Category |
|---|---|
| Kapiva | Ayurvedic supplements & nutrition |
| OZiva | Plant-based nutrition & wellness |
| Zandu | Ayurvedic health & wellness |
| Dabur | FMCG health & wellness |
| Himalaya Wellness | Herbal health & personal care |
| Patanjali | Ayurvedic FMCG & wellness |
| Wow Skin Science | Natural personal care & wellness |
| MuscleBlaze | Sports nutrition & fitness supplements |
| HealthKart | Health supplements & nutrition |
| Mamaearth | Natural personal care & wellness |
| Beardo | Men's grooming & wellness |
| The Moms Co. | Natural baby & mother care |
| Plum Goodness | Clean beauty & wellness |

---

## Project Structure

```
meta-ad-intelligence/
├── data/
│   ├── raw/                    # Raw scraper output (one JSON per brand)
│   ├── processed/              # Intermediate cleaned files
│   ├── ads.csv                 # Master structured dataset
│   └── ads.json
├── images/
│   └── <brand_slug>/           # Downloaded creative images
├── scraper/
│   ├── config.py               # Brand list, URLs, delays, field mappings
│   ├── scraper.py              # Playwright scraper
│   └── parser.py               # Normalises raw JSON → structured dataset
├── analysis/
│   ├── image_downloader.py     # Downloads creative images
│   ├── image_features.py       # Extracts orientation, colours, text density
│   ├── embeddings.py           # ResNet-18 / HOG embedding generation
│   ├── clustering.py           # PCA + KMeans + evaluation plots
│   └── cluster_analysis.py     # Per-cluster statistics and summaries
├── ui/
│   ├── app.py                  # Streamlit entry point
│   └── pages/                  # One file per dashboard page
├── output/
│   ├── clustered_ads.csv
│   ├── cluster_summary.json
│   └── visualizations/
├── tests/
│   ├── mock_data/              # Small clearly-labelled sample dataset
│   └── test_pipeline.py
├── reports/
│   └── methodology.md
├── .env.example
├── requirements.txt
├── requirements-minimal.txt
└── README.md
```

---

*This project was built as a technical assessment for an Ad Intelligence / Competitive Creative Analysis tool.*
