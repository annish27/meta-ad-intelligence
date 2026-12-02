"""
analysis/image_features.py
───────────────────────────
Extracts visual characteristics from downloaded ad creative images.

For each image, extracts:
  - Dimensions (width, height)                    — directly measured
  - Orientation (landscape/portrait/square)       — directly measured
  - Aspect ratio                                  — directly measured
  - Dominant colours (hex, top 5)                 — CV-derived (KMeans on pixels)
  - Colour names (nearest named colour)           — CV-derived
  - Text density (0-1 ratio)                      — OCR-derived (optional, EasyOCR)
  - Text density bucket (minimal/medium/heavy)    — derived from OCR
  - Layout type                                   — HEURISTIC (labelled as such)
  - File size                                     — directly measured

Layout classification is HEURISTIC — it uses simple brightness and
edge-density analysis of image thirds, not a trained model.
It is labelled as heuristic throughout and should not be treated as ground truth.

Usage:
    python analysis/image_features.py
"""

import sys
import json
import warnings
from pathlib import Path
from io import BytesIO

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.cluster import MiniBatchKMeans
from tqdm import tqdm
from loguru import logger

warnings.filterwarnings("ignore")
logger.remove()
logger.add(sys.stderr, level="INFO",
           format="<green>{time:HH:mm:ss}</green> | <level>{level:<8}</level> | {message}")

DATA_DIR   = ROOT / "data"
IMAGES_DIR = ROOT / "images"

# Named colour map (approximate)
NAMED_COLOURS = {
    "red":     (220, 50,  50),
    "orange":  (230, 130, 50),
    "yellow":  (230, 210, 60),
    "green":   (50,  160, 70),
    "teal":    (40,  150, 150),
    "blue":    (50,  80,  200),
    "purple":  (120, 50,  180),
    "pink":    (220, 100, 150),
    "brown":   (140, 90,  50),
    "white":   (240, 240, 240),
    "black":   (30,  30,  30),
    "gray":    (150, 150, 150),
}


def _nearest_colour_name(hex_color: str) -> str:
    """Return approximate colour name for a hex value."""
    try:
        h = hex_color.lstrip("#")
        r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
        best_name, best_dist = "unknown", float("inf")
        for name, (nr, ng, nb) in NAMED_COLOURS.items():
            dist = ((r-nr)**2 + (g-ng)**2 + (b-nb)**2) ** 0.5
            if dist < best_dist:
                best_dist = dist
                best_name = name
        return best_name
    except Exception:
        return "unknown"


def extract_dominant_colours(img: Image.Image, n_colors: int = 5) -> list:
    """
    Extract dominant colours using KMeans on resized pixel array.
    Returns list of hex strings, most dominant first.
    SOURCE: CV-derived (KMeans on pixel RGB values).
    """
    try:
        small = img.convert("RGB").resize((80, 80))
        pixels = np.array(small).reshape(-1, 3).astype(np.float32)
        k = min(n_colors, len(pixels))
        kmeans = MiniBatchKMeans(n_clusters=k, random_state=42, n_init=3)
        labels = kmeans.fit_predict(pixels)
        centers = kmeans.cluster_centers_.astype(int)
        counts = np.bincount(labels)
        order = np.argsort(-counts)
        colors = []
        for i in order:
            r, g, b = int(centers[i][0]), int(centers[i][1]), int(centers[i][2])
            colors.append(f"#{r:02x}{g:02x}{b:02x}")
        return colors
    except Exception as exc:
        logger.debug(f"Colour extraction failed: {exc}")
        return []


def get_orientation(width: int, height: int) -> str:
    """
    Classify orientation from pixel dimensions.
    SOURCE: Directly measured.
    """
    ratio = width / height if height else 1
    if ratio > 1.1:
        return "landscape"
    elif ratio < 0.9:
        return "portrait"
    return "square"


def heuristic_layout_type(img: Image.Image) -> str:
    """
    Heuristic layout classification based on image region analysis.
    IMPORTANT: This is a HEURISTIC estimate, not a model prediction.
    It analyses brightness contrast and edge distribution across image thirds.

    Categories:
      product      — high contrast in central third (product on background)
      lifestyle    — smooth gradients, faces likely present
      promotional  — high overall brightness variation (text/offer overlay)
      informational— high edge density (text-heavy)
      other        — catch-all
    """
    try:
        small = img.convert("L").resize((90, 90))
        arr = np.array(small, dtype=np.float32)
        h, w = arr.shape
        third = h // 3

        top_std    = arr[:third].std()
        mid_std    = arr[third:2*third].std()
        bot_std    = arr[2*third:].std()
        overall    = arr.std()

        # Edge count approximation using gradient magnitude
        from PIL import ImageFilter
        edge_img = img.convert("L").resize((90, 90)).filter(ImageFilter.FIND_EDGES)
        edge_arr = np.array(edge_img, dtype=np.float32)
        edge_density = edge_arr.mean() / 255.0

        if edge_density > 0.12:
            return "informational"
        if mid_std > top_std * 1.4 and mid_std > bot_std * 1.4:
            return "product"
        if overall > 55:
            return "promotional"
        if overall < 30:
            return "lifestyle"
        return "other"
    except Exception:
        return "other"


def estimate_text_density_ocr(img: Image.Image) -> float:
    """
    Estimate text density using EasyOCR (optional).
    Returns ratio of bounding-box area to image area (0.0–1.0).
    Returns None if EasyOCR is not installed or fails.
    SOURCE: OCR-derived estimate.
    """
    try:
        import easyocr
        small = img.convert("RGB").resize((640, int(img.height * 640 / img.width)))
        w, h = small.size
        reader = easyocr.Reader(["en"], gpu=False, verbose=False)
        results = reader.readtext(np.array(small))
        total_box_area = 0
        for (bbox, text, conf) in results:
            if conf < 0.3:
                continue
            xs = [pt[0] for pt in bbox]
            ys = [pt[1] for pt in bbox]
            box_area = (max(xs) - min(xs)) * (max(ys) - min(ys))
            total_box_area += box_area
        return min(total_box_area / (w * h), 1.0)
    except ImportError:
        return None
    except Exception as exc:
        logger.debug(f"OCR failed: {exc}")
        return None


def _density_bucket(raw: float) -> str:
    if raw is None:
        return None
    if raw < 0.08:
        return "minimal"
    if raw < 0.25:
        return "medium"
    return "heavy"


def extract_features(image_path: Path) -> dict:
    """Extract all features from one image file. Returns feature dict."""
    try:
        img = Image.open(image_path).convert("RGB")
        w, h = img.size
        file_size = image_path.stat().st_size

        orientation   = get_orientation(w, h)
        aspect_ratio  = round(w / h, 3) if h else None
        dom_colors    = extract_dominant_colours(img)
        color_names   = [_nearest_colour_name(c) for c in dom_colors]
        layout_type   = heuristic_layout_type(img)   # heuristic
        ocr_density   = estimate_text_density_ocr(img)  # may be None
        density_bucket = _density_bucket(ocr_density)

        return {
            "width":            w,
            "height":           h,
            "orientation":      orientation,
            "aspect_ratio":     aspect_ratio,
            "dominant_colors":  "|".join(dom_colors),
            "color_names":      "|".join(color_names),
            "text_density_raw": round(ocr_density, 4) if ocr_density is not None else None,
            "text_density":     density_bucket,
            "layout_type":      layout_type,     # heuristic
            "file_size_kb":     round(file_size / 1024, 1),
        }
    except Exception as exc:
        logger.warning(f"Feature extraction failed for {image_path}: {exc}")
        return {}


def run(csv_path: Path = None):
    if csv_path is None:
        for c in ["real_ads.csv", "ads.csv"]:
            p = DATA_DIR / c
            if p.exists():
                csv_path = p
                break

    if csv_path is None:
        logger.error("No CSV found.")
        sys.exit(1)

    df = pd.read_csv(csv_path, low_memory=False)
    # Only process rows with downloaded images
    has_img = df["local_image_path"].notna() & (df["local_image_path"].astype(str) != "nan")
    subset  = df[has_img].copy()
    logger.info(f"Extracting features for {len(subset)} / {len(df)} ads with images")

    feature_cols = [
        "width","height","orientation","aspect_ratio",
        "dominant_colors","color_names","text_density_raw",
        "text_density","layout_type","file_size_kb",
    ]
    for col in feature_cols:
        if col not in df.columns:
            df[col] = None

    processed = 0
    skipped   = 0
    for idx, row in tqdm(list(subset.iterrows()), desc="Extracting features", unit="img"):
        img_path = ROOT / str(row["local_image_path"])
        if not img_path.exists():
            skipped += 1
            continue

        features = extract_features(img_path)
        if not features:
            skipped += 1
            continue

        for col, val in features.items():
            df.at[idx, col] = val
        processed += 1

    df.to_csv(csv_path, index=False)
    logger.info(f"Features extracted for {processed} ads. Saved {csv_path.name}")
    logger.info(f"Skipped {skipped} ads (image not found or unreadable)")
    if processed > 0:
        ocr_available = df["text_density_raw"].notna().sum()
        logger.info(
            f"OCR text density: {ocr_available} ads "
            f"({'available' if ocr_available > 0 else 'EasyOCR not installed — text_density=null'})"
        )
    return df


if __name__ == "__main__":
    run()
