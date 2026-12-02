# Meta Ads Library Scraper & Visual Clustering

> **Competitive Ad Intelligence Dashboard for Indian Health & Wellness D2C Brands**

---

## Project Overview

This project scrapes real advertisements from the public Meta (Facebook/Instagram) Ad Library for 10 leading Indian health & wellness D2C brands, processes all creative formats (**IMAGE**, **VIDEO**, **CAROUSEL**, **DCO**, and **DPA**), extracts visual characteristics and pooled ResNet-18 embeddings, clusters creatives by visual similarity, and serves an interactive multi-page Streamlit dashboard.

### Objective

Collect a reproducible snapshot of public ads for the required brands, compare their creative formats and visual patterns, and make the results explorable from brand and cluster summaries down to individual ads.

### Features

- Playwright/Chromium collection from the public India Ad Library, with GraphQL response interception, scrolling, and ad-ID deduplication.
- Normalised ad records retaining copy, CTA, status, dates, landing page, publisher platforms, Ad Library URL, and media metadata.
- Format-aware image, video, carousel, DCO, and DPA processing; ads without usable media remain in the dataset.
- CV-derived visual features and pooled ResNet-18 image/frame/card embeddings (HOG/HSV fallback where PyTorch is unavailable).
- PCA + KMeans clustering, silhouette evaluation, representative creatives, and data-derived cluster profiles.
- Streamlit pages for Dashboard, Cluster Explorer/Detail, Brand Explorer/Comparison, Cluster Comparison, Ad Search, and Ad Detail.

---

## Architecture

```text
Meta Ads Library (public search, country=IN)
        ↓  Playwright headless Chromium intercepts GraphQL responses
   Playwright Scraper  (scraper/scraper.py, scraper/scrape_all_brands.py)
        ↓  data/real/<brand>.json
   Parser & Normaliser  (scraper/parser.py)
        ↓  Canonical dataset: data/real_ads.csv + data/real_ads.json
   Media Processing  (analysis/image_downloader.py)
        │  • IMAGE → images/<brand>/<ad_id>.jpg
        │  • VIDEO → images/<brand>/<ad_id>.mp4 + 4 evenly spaced frames
        │            (fallback: <ad_id>_preview.jpg, tagged video_preview)
        │  • CAROUSEL / DCO / DPA → per-card images & card video frames
        ↓
   Visual Features  (analysis/image_features.py)
        │  • orientation, width, height, aspect ratio, file size
        │  • dominant colours (KMeans) + colour names
        │  • text density (EasyOCR if installed, else documented CV edge proxy)
        │  • heuristic layout classification
        ↓
   Embeddings  (analysis/embeddings.py)
        │  • ResNet-18 512-dim (or HOG+HSV fallback)
        │  • Mean pooling across video frames & carousel/DCO/DPA cards
        ↓  output/embeddings.npy + output/embedding_ids.json + output/embedding_meta.json
   Clustering  (analysis/clustering.py)
        │  • PCA (50D, 80.7% variance) + KMeans (seed=42)
        │  • Elbow (KneeLocator) + silhouette validation (k=2..15)
        ↓  output/clustered_ads.csv + output/clustering_meta.json + plots
   Cluster Analysis  (analysis/cluster_analysis.py)
        ↓  output/cluster_summary.json
   Streamlit UI  (ui/app.py + ui/pages/*)
```

---

## Implementation Status

| Stage | Component | Status |
|---|---|---|
| Scraper | Playwright GraphQL interception across 10 required brands (`country=IN`) | ✅ Complete |
| Parser | Canonical schema preserving `media_type`, `media_source`, `video_url`, `preview_image_url`, `carousel_card_count`, `frame_count`, `visual_processing_status` | ✅ Complete |
| Media Processing | Image download, `.mp4` video download + 4-frame extraction, preview fallback, multi-card CAROUSEL/DCO/DPA extraction | ✅ Complete |
| Visual Features | Dimensions, orientation, dominant colours + names, CV/OCR text density, heuristic layout classification | ✅ Complete |
| Embeddings | Pretrained ResNet-18 (512D) with frame/card mean pooling + HOG/HSV fallback | ✅ Complete |
| Clustering | PCA 50D + KMeans (`k=7` selected via KneeLocator elbow & silhouette validation) | ✅ Complete |
| Cluster Analysis | Brand, media-type, orientation, colour, text density, layout, CTA, status & representative creatives | ✅ Complete |
| Streamlit UI | Dashboard, Cluster Explorer & Detail, Brand Explorer, Brand Comparison, Cluster Comparison, Ad Search, Ad Detail | ✅ Complete |
| Tests & Docs | Unit + integration suite (`pytest`) and methodology report (`reports/methodology.md`) | ✅ Complete |

---

## Installation

```bash
git clone https://github.com/annish27/meta-ad-intelligence.git
cd meta-ad-intelligence

python -m venv venv
# Windows:
venv\Scripts\activate
# macOS / Linux:
# source venv/bin/activate

pip install -r requirements.txt
playwright install chromium
```

> **Minimal install (without PyTorch/EasyOCR):** `pip install -r requirements-minimal.txt` — the embedding pipeline automatically falls back to HOG + HSV histograms and text density falls back to the CV morphological edge proxy.

---

## Running the Pipeline

### 1. Scrape real ads (all 10 required brands)

```bash
python -m scraper.scrape_all_brands
```

Writes raw GraphQL JSON per brand to `data/real/<brand>.json` and builds `data/real_ads.csv` + `data/real_ads.json`.
To rebuild `data/real_ads.csv` from already-scraped JSON without re-scraping:

```bash
python -m scraper.scrape_all_brands --rebuild-only
```

### 2. Download media & extract video frames / carousel cards

```bash
python analysis/image_downloader.py
```

### 3. Extract visual features

```bash
python analysis/image_features.py
```

### 4. Generate pooled visual embeddings

```bash
python analysis/embeddings.py
```

### 5. Run clustering & generate plots

```bash
python analysis/clustering.py
```

### 6. Compute cluster analysis summaries

```bash
python analysis/cluster_analysis.py
```

### 7. Launch the Streamlit dashboard

```bash
streamlit run ui/app.py
```

### 8. Run tests

```bash
python tests/test_media_pipeline.py
python tests/test_pipeline.py
python -m pytest -v
```

---

## Configuration

Scraping does not require Meta credentials. Optionally copy `.env.example` to `.env` and adjust `MAX_ADS_PER_BRAND`, `SCROLL_DELAY_SECONDS`, `BRAND_DELAY_SECONDS`, `BROWSER_MODE`, or `SCRAPER_PROXY`. Leave delays respectful; do not use credentials or attempt to bypass access controls.

## Project Structure

```text
scraper/       Playwright collection, parsing, and brand configuration
analysis/      Media download, visual features, embeddings, clustering, summaries
data/          Scraper inputs and generated CSV/JSON datasets
images/        Downloaded creative media and extracted frames/cards
output/        Embeddings, cluster labels/summary, and visualisations
ui/            Streamlit entry point, utilities, and dashboard pages
tests/         Pipeline tests and isolated sample fixtures
reports/       Methodology and findings
```

Generated datasets, media, embeddings, and outputs are ignored by Git; run the documented pipeline to create them locally. The dashboard loads `output/clustered_ads.csv` first, then `data/real_ads.csv`, and finally `data/ads.csv`.

## Verified Dataset and Results

The current local generated snapshot in `data/real_ads.csv` contains 279 unique real ads across the 10 required brands, with no sample rows. **277 of 279 real ads had usable creative assets for visual processing; 2 had no usable creative URL.** The visual pipeline generated 277 ResNet-18 embeddings and assigned them to 7 clusters; the two unavailable ads remain in the dataset with `cluster_id=-1`.

The selected `k=7` silhouette score is **0.1234** (global maximum: **0.1640 at k=2**). Silhouette is a measure of cluster separation, not accuracy; the modest selected score reflects overlapping and heterogeneous creative patterns. See [reports/methodology.md](reports/methodology.md) for the selection rationale and cluster-level results.

## Troubleshooting

- **Chromium missing:** Run `playwright install chromium` after installing project requirements.
- **Scrape returns no ads:** Check network access and whether the public Ad Library page or its GraphQL response format has changed; inspect the scraper logs. The scraper does not bypass login walls or CAPTCHAs.
- **Media URLs fail:** Signed CDN URLs expire; scrape again and rerun `python analysis/image_downloader.py`. Ads with unavailable assets are retained and excluded only from visual analysis.
- **Dashboard reports no data:** Run the scraper/data-generation and analysis steps above, then launch Streamlit from the repository root.
- **ResNet-18 dependencies unavailable:** Install `requirements.txt`; the minimal dependency set uses the documented HOG/HSV embedding fallback.

## Verification

Run the two focused checks and the test suite from the repository root:

```bash
python tests/test_media_pipeline.py
python tests/test_pipeline.py
python -m pytest -v
```

The media tests include conditional integrity checks against generated real-data artifacts when they are present.

---

## Real vs. Sample Data

- **Real dataset (`data/real_ads.csv`):** 279 genuine unique ads across all 10 required brands (`Kapiva`, `OZiva`, `Zandu`, `Dabur`, `Himalaya Wellness`, `Patanjali`, `Wow Skin Science`, `MuscleBlaze`, `HealthKart`, `Mamaearth`). Every row has `is_sample_data=False`.
- **Mock/sample dataset (`tests/mock_data/sample_ads.csv`):** Retained as an isolated fixture for offline testing. The Streamlit UI prominently displays whether loaded data is **Real data** or **Sample/mock data** and never mixes them silently.

---

## Media Handling & Limitations

### Creative Format Coverage (279 Real Ads)

| Media Type | Count | Processing Strategy |
|---|---|---|
| `VIDEO` | 107 | Original `.mp4` downloaded where accessible (103 ads → 4 evenly spaced frames extracted each); 4 ads without accessible `.mp4` fell back to `video_preview` (`visual_processing_status="preview_only"`). Videos are never renamed to `.jpg`. |
| `DCO` | 69 | All card images and/or card videos extracted (`local_card_paths` + `local_frame_paths`) and mean-pooled into one ad-level embedding while preserving `media_type="DCO"`. |
| `DPA` | 58 | All dynamic product catalogue card images (1–7 cards per ad) extracted and mean-pooled while preserving `media_type="DPA"`. |
| `IMAGE` | 33 | Direct high-res creative image downloaded and embedded. |
| `CAROUSEL` | 10 | All 2–10 carousel card images downloaded and mean-pooled into one ad-level embedding. |
| `UNKNOWN` | 2 | Snapshot contained no creative image, video, or card URL (`visual_processing_status="unavailable"`). Retained in `real_ads.csv` & UI with a clear `"Visual unavailable"` state; excluded only from visual clustering (`cluster_id=-1`). |

### Key Limitations

- **Meta Ad Library API & Scraping:** Coverage for this Indian commercial-ad use case is limited through the API, so Playwright reads the public Ad Library page's GraphQL responses (`country=IN`). Results depend on Meta's public search ranking and page-scroll pagination.
- **Expiring Signed CDN URLs:** Facebook CDN URLs (`scontent.*.fbcdn.net`, `video.*.fbcdn.net`) carry short-lived signatures (`oe` timestamps) and expire within days. Media must be downloaded promptly after scraping.
- **DCO / DPA Dynamic Assembly:** Dynamic Creative Optimization (`DCO`) and Dynamic Product Ads (`DPA`) assemble combinations dynamically at impression time. Our scraper captures the snapshot cards exposed by Meta, which may omit some variants or contain redacted assets.
- **Missing Creatives:** 2 ads returned empty snapshots without usable media assets; they remain documented as `unavailable` rather than fabricated.
- **Text Density & Layout Heuristics:** Because `easyocr` is optional and not installed in the base CPU environment, text density uses a documented OpenCV morphological gradient + horizontal text-band proxy (`text_density_method="heuristic_edge_proxy"`), and `layout_type` uses rule-based CV region heuristics. Neither should be interpreted as ground-truth computer-vision labels.

---

## Clustering Summary

- **Embeddings:** Pretrained ResNet-18 (`512D`, L2-normalised, mean-pooled across 589 video frames and multi-card assets) for **277** ads with usable visuals.
- **Dimensionality Reduction:** PCA `512D → 50D` (`80.7%` variance explained, `random_seed=42`).
- **Cluster Selection:** Evaluated `k = 2..15`. Global silhouette peaked at trivial `k=2` (`0.1640`), while `KneeLocator` identified the inertia elbow at `k=7` (also a local silhouette peak at `0.1234`). Therefore `k=7` was selected as the data-driven cluster count.
- **Representative Creatives:** Top 5 ads closest to each cluster centroid in 50D PCA space.

Full methodology and cluster-by-cluster findings are documented in [reports/methodology.md](reports/methodology.md).
