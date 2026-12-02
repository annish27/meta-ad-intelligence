# Visual Ad Clustering Methodology & Findings Report

**Project:** Meta Ads Library Scraper & Visual Clustering (Indian Health & Wellness D2C)
**Dataset:** 279 genuine ads scraped from the public Meta Ad Library (`country=IN`, `is_sample_data=False`)

---

## 1. Data Collection & Media-Aware Processing

### 1.1 Scraping Scope
Public Meta Ad Library search pages were scraped via headless Chromium (Playwright) by intercepting Meta's background GraphQL responses (`https://www.facebook.com/api/graphql/`). API coverage for the Indian commercial-ad scope is limited, so the project reads the public page responses without authentication or CAPTCHA bypass.

Across all 10 required brands, **279 unique ads** (after deduplicating 1 cross-brand overlap) were collected:
- **30 ads each:** Dabur, HealthKart, Himalaya Wellness, Mamaearth, Patanjali, Wow Skin Science, Zandu
- **29 ads:** MuscleBlaze
- **20 ads each:** Kapiva, OZiva
- **Status split:** 244 active (87.5%) and 35 inactive (12.5%).

**277 of 279 real ads had usable creative assets for visual processing; 2 had no usable creative URL.** All 279 ads are retained in the real dataset; only the 2 unavailable ads are excluded from embeddings and clustering.

### 1.2 Media-Type-Aware Pipeline
Inspection of `snapshot.display_format` revealed six creative formats:
- **VIDEO (107 ads):** 103 ads had downloadable `.mp4` streams (`video_sd_url` / `video_hd_url`), from which **4 evenly spaced representative frames** (8%–92% of duration) were extracted via OpenCV. The remaining 4 videos lacked accessible video streams and fell back explicitly to their `video_preview_image_url` (`media_source="video_preview"`, `visual_processing_status="preview_only"`). Video files are stored as `.mp4` and never renamed as `.jpg`.
- **DCO (69 ads) & DPA (58 ads) & CAROUSEL (10 ads):** All exposed card images and card videos were downloaded individually (`2–10` cards for carousels, `1–7` cards for DPA, `2–4` cards for DCO), yielding **589 total extracted video frames** across video and DCO/DPA video cards.
- **IMAGE (33 ads):** Direct creative images downloaded and validated via Pillow.
- **UNKNOWN (2 ads):** Contained no creative image, video, or card URL in the GraphQL snapshot. These 2 ads are preserved in `data/real_ads.csv` with `visual_processing_status="unavailable"` and `cluster_id=-1`, excluded only from embedding and clustering.

---

## 2. Visual Feature Extraction & Embeddings

### 2.1 Interpretable Visual Features (277 Usable Ads)
For every ad with usable visuals (`273 ok + 4 preview_only = 277`), features were computed across single images or aggregated across all extracted frames/cards:
- **Dimensions & Orientation (directly measured):** 187 portrait (67.5%), 80 square (28.9%), and 10 landscape (3.6%).
- **Dominant Colours (CV-derived):** MiniBatchKMeans (`k=5`, `random_state=42`) on pooled pixel samples across frames/cards, mapped to approximate colour names (`gray`, `white`, `black`, `brown`, etc.).
- **Text Density (documented CV heuristic):** Because EasyOCR was not installed in the CPU environment, text coverage was estimated via an OpenCV morphological gradient + horizontal text-line dilation heuristic (`text_density_method="heuristic_edge_proxy"`), yielding mean raw coverage `0.064` (203 minimal, 72 medium, 2 heavy).
- **Layout Classification (heuristic):** Rule-based classification using image-thirds variance, edge/text density, colour saturation, and skin-tone ratio: 142 `lifestyle`, 82 `text-heavy`, 26 `product`, 14 `testimonial`, 8 `offer`, 5 `product + text`.

### 2.2 Visual Embeddings
Each visual asset (image, video frame, or carousel/DCO/DPA card) was embedded using a **pretrained ResNet-18** (`torchvision`, classification head removed, `512`-dimensional feature vector). For **103 multi-frame videos** and **136 multi-card CAROUSEL/DCO/DPA ads**, individual frame/card vectors were L2-normalised and **mean-pooled** into a single `512`-dimensional ad-level embedding, then L2-normalised again. The resulting matrix `output/embeddings.npy` has shape `(277, 512)` aligned 1:1 with `output/embedding_ids.json`.

---

## 3. Clustering Methodology & Selection Rationale

1. **Dimensionality Reduction:** PCA reduced the `512D` embeddings to **50 dimensions** (`80.7%` cumulative variance explained, `random_seed=42`) to stabilise Euclidean distances for KMeans.
2. **Cluster Count Evaluation (`k = 2..15`):** KMeans (`n_init=10..15`, `random_state=42`) was evaluated across `k = 2..15` using within-cluster inertia and full-sample silhouette score:
   - At `k = 2`, silhouette peaked (`0.1640`) simply by separating macro portrait-video styles from square product-card styles — too coarse for competitive creative analysis.
   - `KneeLocator` identified the **inertia elbow at `k = 7`** (`inertia = 37.41`), which simultaneously corresponds to a **local silhouette peak (`0.1234`)** compared to `k = 5` (`0.1045`), `k = 6` (`0.1154`), and `k = 8` (`0.1113`).
   - Selecting **`k = 7`** provides a data-driven balance between visual granularity across 10 brands and cluster cohesion without over-fragmenting a 277-ad corpus.
3. **Representative Selection:** For each cluster, the 5 ads with minimum Euclidean distance to the cluster centroid in 50D PCA space were selected as representative creatives.

---

## 4. Key Visual Patterns Discovered (`k = 7`)

| Cluster | Ads (% Clustered) | Dominant Media & Orientation | Leading Brands | Key Visual & Copy Pattern |
|---|---|---|---|---|
| **Cluster 0** | 67 (24.2%) | `VIDEO` (48%) + `DCO`, Portrait (84%) | MuscleBlaze (19%), Kapiva (13%) | Brighter-toned lifestyle & influencer/video creatives; minimal text (avg `0.06`); `SHOP_NOW` (73%). |
| **Cluster 1** | 24 (8.7%) | `DPA` (92%), Square (96%) | HealthKart (29%), Zandu (29%) | Clean white-studio catalogue cards (`#fefefd`); minimal text (avg `0.03`); 100% `SHOP_NOW`. |
| **Cluster 2** | 3 (1.1%) | `CAROUSEL` (100%), Portrait (67%) | Dabur (67%), Zandu (33%) | Text-heavy multi-card informational carousels (avg text density `0.19`); `SEE_DETAILS` (67%). |
| **Cluster 3** | 15 (5.4%) | `DCO` (93%), Portrait (100%) | Wow Skin Science (93%), OZiva (7%) | Dark burgundy/charcoal studio-lit lifestyle portrait creatives (`#180c12`, `#431a3f`); `SHOP_NOW` (93%). |
| **Cluster 4** | 74 (26.7%) | `VIDEO` (88%), Portrait (92%) | MuscleBlaze (18%), Himalaya Wellness (14%) | Moody/natural-light video reels (`#151816`); lifestyle framing (69% heuristic); minimal text (avg `0.03`); `SHOP_NOW` (59%). |
| **Cluster 5** | 52 (18.8%) | `DPA` (60%), Square (79%) | Mamaearth (42%), Zandu (17%) | Bright white-background product catalogue cards (`#fdfdfd`); minimal text (avg `0.07`); `SHOP_NOW` (86%). |
| **Cluster 6** | 42 (15.2%) | `IMAGE` (48%), Portrait (81%) | Himalaya Wellness (31%), Patanjali (31%) | Static graphic/text-heavy creatives (83% heuristic, avg text density `0.14`); `ORDER_NOW` (38%) heavily represented. |

### Cross-Brand Observations
- **Catalog DPAs (`Clusters 1 & 5`)** strongly separate clean square studio product grids (Mamaearth, HealthKart, Zandu) from **portrait video storytelling (`Clusters 0 & 4`)** (MuscleBlaze, Kapiva, Dabur).
- **Static graphic & text-heavy creatives (`Cluster 6`)** are concentrated among heritage Ayurvedic/FMCG brands (Himalaya Wellness, Patanjali), whereas D2C digital-first brands lean heavily on portrait video and DCO templates (`Cluster 3` is 93% Wow Skin Science).

---

## 5. Dashboard and Data Presentation

The Streamlit application reads the generated clustered dataset and summary outputs rather than hardcoding counts. It provides Dashboard, Cluster Explorer and Cluster Detail, Brand Explorer, Brand Comparison, Cluster Comparison, Ad Search, and Ad Detail views. Cluster and brand profiles show measured distributions and representative creatives; ad records with unavailable media remain searchable and display a clear unavailable state. Local image/video paths are resolved relative to the repository, and videos are rendered as video rather than mislabeled as still images.

The app's data-provenance banner distinguishes real and sample data. Generated CSVs, embeddings, media, and cluster outputs are local pipeline artifacts and are not committed by default; regenerate them using the commands in the README when setting up a fresh checkout.

## 6. Verified Snapshot Results

The inspected `data/real_ads.csv` and `output/clustered_ads.csv` each contain **279 rows**, **10 required brands**, unique ad IDs, and no sample records. The media distribution is 107 VIDEO, 69 DCO, 58 DPA, 33 IMAGE, 10 CAROUSEL, and 2 UNKNOWN. Visual-processing status is 273 `ok`, 4 `preview_only`, and 2 `unavailable`; 277 ResNet-18 embeddings (512 dimensions) were generated and 2 ads have `cluster_id=-1`.

The selected PCA + KMeans result has **7 clusters** and selected-k silhouette **0.1234**. The highest evaluated silhouette is **0.1640 at k=2**, a coarse split that was not selected; KneeLocator identifies the inertia elbow at k=7. A silhouette score is not accuracy. The modest selected-k score indicates overlapping and heterogeneous visual patterns, so cluster descriptions are exploratory summaries rather than definitive categories.

## 7. Limitations

1. **Generic ImageNet Features:** ResNet-18 captures texture, colour, and composition rather than ad-specific semantics (e.g., clinical claims vs. discount badges).
2. **Moderate Silhouette (`0.1234`):** Real-world D2C creatives lie on a continuous visual spectrum rather than tight spherical clusters; visual boundaries overlap around mixed DCO templates.
3. **DCO/DPA Snapshot Completeness:** Meta's GraphQL response only exposes static card snapshots, not live dynamic permutations or spend/impression performance.
4. **Heuristic Text Density & Layout Labels:** Text density uses an OpenCV edge proxy (not OCR) and layout classes use region heuristics; both are explicitly labelled as estimates in the dataset and UI.
5. **Signed CDN Expiration:** Facebook CDN media URLs expire after scraping; downstream reproducibility relies on local cached assets in `images/`.
