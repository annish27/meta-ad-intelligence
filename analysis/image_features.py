"""
analysis/image_features.py
───────────────────────────
Extracts visual characteristics from downloaded ad creatives across all media types
(IMAGE, VIDEO frames, CAROUSEL/DCO/DPA cards, and video preview fallbacks).

For each usable ad, extracts:
  - Dimensions (width, height)                    — directly measured
  - Orientation (landscape/portrait/square)       — directly measured
  - Aspect ratio                                  — directly measured
  - Dominant colours (hex, top 5)                 — CV-derived (KMeans on pixels)
  - Colour names (nearest named colour)           — CV-derived
  - Text density (0-1 ratio + bucket)             — OCR-derived if EasyOCR is installed,
                                                    else CV edge/stroke heuristic
  - Text density method                           — "ocr" or "heuristic_edge_proxy"
  - Layout type                                   — HEURISTIC (labelled as such)
  - File size (KB)                                — directly measured on local media

Multi-frame / multi-card aggregation:
  - VIDEO: aggregates dominant colours, text density, and layout across extracted frames.
  - CAROUSEL/DCO/DPA: aggregates across all available card images/frames.
  - Unavailable media: skipped for visual features; ad remains in CSV.

Usage:
    python analysis/image_features.py
"""

from __future__ import annotations

import re
import sys
import warnings
from collections import Counter
from pathlib import Path
from typing import Optional

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageFilter
from sklearn.cluster import MiniBatchKMeans
from tqdm import tqdm
from loguru import logger

warnings.filterwarnings("ignore")
logger.remove()
logger.add(
    sys.stderr,
    level="INFO",
    format="<green>{time:HH:mm:ss}</green> | <level>{level:<8}</level> | {message}",
)

DATA_DIR = ROOT / "data"
IMAGES_DIR = ROOT / "images"

# Named colour map (approximate Euclidean RGB matching)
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

_OCR_READER = None
_OCR_CHECKED = False


def _get_ocr_reader():
    global _OCR_READER, _OCR_CHECKED
    if _OCR_CHECKED:
        return _OCR_READER
    _OCR_CHECKED = True
    try:
        import easyocr
        _OCR_READER = easyocr.Reader(["en"], gpu=False, verbose=False)
    except Exception:
        _OCR_READER = None
    return _OCR_READER


def _nearest_colour_name(hex_color: str) -> str:
    """Return approximate colour name for a hex value."""
    try:
        h = hex_color.lstrip("#")
        r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
        best_name, best_dist = "unknown", float("inf")
        for name, (nr, ng, nb) in NAMED_COLOURS.items():
            dist = ((r - nr) ** 2 + (g - ng) ** 2 + (b - nb) ** 2) ** 0.5
            if dist < best_dist:
                best_dist = dist
                best_name = name
        return best_name
    except Exception:
        return "unknown"


def extract_dominant_colours_from_images(images: list[Image.Image], n_colors: int = 5) -> list[str]:
    """
    Extract dominant colours using KMeans on pixel samples pooled across one or more images.
    Returns list of hex strings, most dominant first.
    SOURCE: CV-derived (KMeans on pixel RGB values).
    """
    try:
        pixel_batches = []
        for img in images[:8]:
            small = img.convert("RGB").resize((80, 80))
            pixel_batches.append(np.array(small).reshape(-1, 3).astype(np.float32))
        if not pixel_batches:
            return []
        pixels = np.vstack(pixel_batches)
        k = min(n_colors, len(pixels))
        kmeans = MiniBatchKMeans(n_clusters=k, random_state=42, n_init=3)
        labels = kmeans.fit_predict(pixels)
        centers = kmeans.cluster_centers_.astype(int)
        counts = np.bincount(labels)
        order = np.argsort(-counts)
        return [
            f"#{int(centers[i][0]):02x}{int(centers[i][1]):02x}{int(centers[i][2]):02x}"
            for i in order
        ]
    except Exception as exc:
        logger.debug(f"Colour extraction failed: {exc}")
        return []


def extract_dominant_colours(img: Image.Image, n_colors: int = 5) -> list[str]:
    """Single-image wrapper for dominant colour extraction."""
    return extract_dominant_colours_from_images([img], n_colors=n_colors)


def get_orientation(width: int, height: int) -> str:
    """
    Classify orientation from pixel dimensions.
    SOURCE: Directly measured.
    """
    ratio = width / height if height else 1.0
    if ratio > 1.1:
        return "landscape"
    if ratio < 0.9:
        return "portrait"
    return "square"


def estimate_text_density_ocr(img: Image.Image) -> Optional[float]:
    """
    Estimate text density using EasyOCR if installed.
    Returns ratio of bounding-box area to image area (0.0-1.0), or None if unavailable.
    SOURCE: OCR-derived estimate.
    """
    reader = _get_ocr_reader()
    if reader is None:
        return None
    try:
        target_w = 640
        target_h = max(1, int(img.height * target_w / max(1, img.width)))
        small = img.convert("RGB").resize((target_w, target_h))
        w, h = small.size
        results = reader.readtext(np.array(small))
        total_box_area = 0.0
        for (bbox, _text, conf) in results:
            if conf < 0.3:
                continue
            xs = [pt[0] for pt in bbox]
            ys = [pt[1] for pt in bbox]
            total_box_area += (max(xs) - min(xs)) * (max(ys) - min(ys))
        return min(total_box_area / max(1, w * h), 1.0)
    except Exception as exc:
        logger.debug(f"OCR failed: {exc}")
        return None


def estimate_text_density_heuristic(img: Image.Image) -> float:
    """
    Deterministic CV heuristic text-region density proxy (used when OCR is unavailable).
    Uses morphological gradient stroke detection + horizontal text-line dilation
    to estimate the fraction of image area covered by dense text-like stroke clusters.
    SOURCE: Heuristic CV proxy (NOT ground-truth OCR).
    """
    try:
        target_w = 320
        target_h = max(32, int(img.height * target_w / max(1, img.width)))
        rgb = np.array(img.convert("RGB").resize((target_w, target_h)))
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)

        # Stroke contrast via morphological gradient
        grad_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        grad = cv2.morphologyEx(gray, cv2.MORPH_GRADIENT, grad_kernel)
        _, bw = cv2.threshold(grad, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)

        # Connect horizontally adjacent characters into text-line blobs
        horiz_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 2))
        connected = cv2.morphologyEx(bw, cv2.MORPH_CLOSE, horiz_kernel)

        # Filter contours to plausible text-band aspect ratios and heights
        contours, _ = cv2.findContours(connected, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        text_area = 0.0
        img_area = float(target_w * target_h)
        for cnt in contours:
            x, y, w, h = cv2.boundingRect(cnt)
            if w < 10 or h < 4:
                continue
            if h > target_h * 0.25:
                continue  # skip huge background/product contours
            if w / max(1, h) < 1.3:
                continue
            fill = cv2.contourArea(cnt) / max(1.0, float(w * h))
            if fill > 0.25:
                text_area += float(w * h) * 0.7

        return float(min(max(text_area / img_area, 0.0), 1.0))
    except Exception:
        return 0.0


def _density_bucket(raw: Optional[float]) -> Optional[str]:
    if raw is None or pd.isna(raw):
        return None
    if raw < 0.08:
        return "minimal"
    if raw < 0.25:
        return "medium"
    return "heavy"


def heuristic_layout_type(
    img: Image.Image,
    text_density_raw: Optional[float] = None,
    primary_text: str = "",
) -> str:
    """
    Heuristic layout classification based on image thirds, colour saturation,
    edge density, and text density proxy.

    IMPORTANT: This is a HEURISTIC estimate, not a trained CV classifier.
    Categories:
      - text-heavy
      - offer
      - product + text
      - product
      - testimonial
      - lifestyle
      - unknown
    """
    try:
        gray_arr = np.array(img.convert("L").resize((90, 90)), dtype=np.float32)
        h = gray_arr.shape[0]
        third = h // 3

        top_std = float(gray_arr[:third].std())
        mid_std = float(gray_arr[third:2 * third].std())
        bot_std = float(gray_arr[2 * third:].std())
        overall_std = float(gray_arr.std())

        edge_arr = np.array(
            img.convert("L").resize((90, 90)).filter(ImageFilter.FIND_EDGES),
            dtype=np.float32,
        )
        edge_density = float(edge_arr.mean() / 255.0)

        hsv = cv2.cvtColor(np.array(img.convert("RGB").resize((90, 90))), cv2.COLOR_RGB2HSV)
        mean_sat = float(hsv[:, :, 1].mean() / 255.0)

        # Skin-tone / warm-subject heuristic in central-upper region for testimonial/portrait
        ycrcb = cv2.cvtColor(np.array(img.convert("RGB").resize((90, 90))), cv2.COLOR_RGB2YCrCb)
        cr = ycrcb[:, :, 1]
        cb = ycrcb[:, :, 2]
        skin_ratio = float(np.mean((cr >= 133) & (cr <= 173) & (cb >= 77) & (cb <= 127)))

        td = float(text_density_raw) if text_density_raw is not None else estimate_text_density_heuristic(img)
        copy_lower = (primary_text or "").lower()
        has_offer_cue = bool(
            re.search(r"(\d+\s*%\s*off|flat\s*\d+|discount|coupon|code|free\b|offer|sale|buy\s+\d+|₹\s*\d+)", copy_lower)
        )

        if td >= 0.25 or edge_density > 0.16:
            return "text-heavy"
        if (has_offer_cue and td >= 0.08) or (td >= 0.14 and mean_sat > 0.34 and overall_std > 52):
            return "offer"
        if mid_std > top_std * 1.2 and mid_std > bot_std * 1.2:
            if td >= 0.08:
                return "product + text"
            return "product"
        if skin_ratio > 0.18 and td >= 0.06:
            return "testimonial"
        if td >= 0.10:
            return "product + text"
        if overall_std < 45 or skin_ratio > 0.12:
            return "lifestyle"
        return "lifestyle" if td < 0.08 else "product + text"
    except Exception:
        return "unknown"


def extract_features(image_path: Path, primary_text: str = "") -> dict:
    """Extract all visual features from a single image file."""
    try:
        with Image.open(image_path) as raw_img:
            img = raw_img.convert("RGB")
        w, h = img.size
        file_size = image_path.stat().st_size

        orientation = get_orientation(w, h)
        aspect_ratio = round(w / h, 3) if h else None
        dom_colors = extract_dominant_colours(img)
        color_names = [_nearest_colour_name(c) for c in dom_colors]

        ocr_density = estimate_text_density_ocr(img)
        if ocr_density is not None:
            td_raw = ocr_density
            td_method = "ocr"
        else:
            td_raw = estimate_text_density_heuristic(img)
            td_method = "heuristic_edge_proxy"

        density_bucket = _density_bucket(td_raw)
        layout_type = heuristic_layout_type(img, text_density_raw=td_raw, primary_text=primary_text)

        return {
            "width": w,
            "height": h,
            "orientation": orientation,
            "aspect_ratio": aspect_ratio,
            "dominant_colors": "|".join(dom_colors),
            "color_names": "|".join(color_names),
            "text_density_raw": round(td_raw, 4) if td_raw is not None else None,
            "text_density": density_bucket,
            "text_density_method": td_method,
            "layout_type": layout_type,
            "file_size_kb": round(file_size / 1024, 1),
        }
    except Exception as exc:
        logger.warning(f"Feature extraction failed for {image_path}: {exc}")
        return {}


def collect_ad_visual_paths(row: dict, root: Path = ROOT) -> list[Path]:
    """
    Collect all valid local .jpg visual paths (cards, extracted video frames, or image/preview)
    for a single ad row, deduplicated in deterministic order.
    """
    candidates: list[str] = []
    for col in ("local_card_paths", "local_frame_paths", "local_image_path"):
        val = row.get(col)
        if val is None or pd.isna(val):
            continue
        for part in str(val).split("|"):
            p = part.strip()
            if p and p.lower() != "nan":
                candidates.append(p)

    seen = set()
    paths: list[Path] = []
    for rel in candidates:
        if rel in seen:
            continue
        seen.add(rel)
        full = root / rel
        if full.exists() and full.stat().st_size > 200 and full.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp"):
            paths.append(full)
    return paths


def extract_ad_features(row: dict, root: Path = ROOT) -> dict:
    """
    Extract and aggregate visual features across all usable visual assets of an ad
    (single image, video frames, or carousel/DCO/DPA cards).
    """
    paths = collect_ad_visual_paths(row, root=root)
    if not paths:
        return {}

    primary_text = str(row.get("primary_text") or "")
    if primary_text == "nan":
        primary_text = ""

    if len(paths) == 1:
        feats = extract_features(paths[0], primary_text=primary_text)
        # If local_media_path is a .mp4 video, report actual video file size
        media_rel = row.get("local_media_path")
        if media_rel and not pd.isna(media_rel):
            mp = root / str(media_rel)
            if mp.exists():
                feats["file_size_kb"] = round(mp.stat().st_size / 1024, 1)
        return feats

    imgs: list[Image.Image] = []
    orientations: list[str] = []
    widths: list[int] = []
    heights: list[int] = []
    td_raws: list[float] = []
    td_methods: list[str] = []
    layouts: list[str] = []

    for p in paths:
        try:
            with Image.open(p) as raw_img:
                img = raw_img.convert("RGB")
            imgs.append(img)
            w, h = img.size
            widths.append(w)
            heights.append(h)
            orientations.append(get_orientation(w, h))

            ocr_val = estimate_text_density_ocr(img)
            if ocr_val is not None:
                td_val = ocr_val
                td_methods.append("ocr")
            else:
                td_val = estimate_text_density_heuristic(img)
                td_methods.append("heuristic_edge_proxy")
            td_raws.append(td_val)
            layouts.append(heuristic_layout_type(img, text_density_raw=td_val, primary_text=primary_text))
        except Exception as exc:
            logger.debug(f"Skipping unreadable asset {p}: {exc}")

    if not imgs:
        return {}

    dom_colors = extract_dominant_colours_from_images(imgs, n_colors=5)
    color_names = [_nearest_colour_name(c) for c in dom_colors]
    mean_td = float(np.mean(td_raws)) if td_raws else 0.0
    dominant_orient = Counter(orientations).most_common(1)[0][0]
    dominant_layout = Counter(layouts).most_common(1)[0][0]
    method = "ocr" if "ocr" in td_methods else "heuristic_edge_proxy"

    # Measure actual primary media file size (or sum of card assets)
    total_bytes = 0
    media_rel = row.get("local_media_path")
    if media_rel and not pd.isna(media_rel):
        mp = root / str(media_rel)
        if mp.exists():
            total_bytes = mp.stat().st_size
    if total_bytes == 0:
        total_bytes = sum(p.stat().st_size for p in paths if p.exists())

    rep_w = int(widths[0])
    rep_h = int(heights[0])
    return {
        "width": rep_w,
        "height": rep_h,
        "orientation": dominant_orient,
        "aspect_ratio": round(rep_w / rep_h, 3) if rep_h else None,
        "dominant_colors": "|".join(dom_colors),
        "color_names": "|".join(color_names),
        "text_density_raw": round(mean_td, 4),
        "text_density": _density_bucket(mean_td),
        "text_density_method": method,
        "layout_type": dominant_layout,
        "file_size_kb": round(total_bytes / 1024, 1),
    }


def run(csv_path: Optional[Path] = None) -> pd.DataFrame:
    if csv_path is None:
        for c in ["real_ads.csv", "ads.csv"]:
            p = DATA_DIR / c
            if p.exists():
                csv_path = p
                break

    if csv_path is None or not csv_path.exists():
        logger.error("No CSV found.")
        sys.exit(1)

    df = pd.read_csv(csv_path, low_memory=False)
    feature_cols = [
        "width", "height", "orientation", "aspect_ratio",
        "dominant_colors", "color_names", "text_density_raw",
        "text_density", "text_density_method", "layout_type", "file_size_kb",
    ]
    for col in feature_cols:
        if col not in df.columns:
            df[col] = None

    processed = 0
    skipped = 0
    for idx, row in tqdm(list(df.iterrows()), desc="Extracting visual features", unit="ad"):
        status = str(row.get("visual_processing_status") or "").lower()
        if status == "unavailable":
            skipped += 1
            continue

        features = extract_ad_features(row.to_dict(), root=ROOT)
        if not features:
            df.at[idx, "visual_processing_status"] = "unavailable"
            df.at[idx, "text_density_method"] = "unavailable"
            skipped += 1
            continue

        for col, val in features.items():
            df.at[idx, col] = val
        processed += 1

    df.to_csv(csv_path, index=False)
    logger.info(f"Features extracted for {processed} ads ({skipped} unavailable). Saved {csv_path.name}")
    if processed > 0:
        methods = df["text_density_method"].value_counts(dropna=False).to_dict()
        layouts = df["layout_type"].value_counts(dropna=False).to_dict()
        logger.info(f"Text density methods: {methods}")
        logger.info(f"Heuristic layout distribution: {layouts}")
    return df


if __name__ == "__main__":
    run()
