"""
analysis/embeddings.py
───────────────────────
Generates visual feature vectors (embeddings) for each ad creative.

Media-type-aware embedding aggregation:
  - IMAGE / video preview fallback: single image embedding -> L2-normalised.
  - VIDEO: embedding generated for each extracted representative frame
    (local_frame_paths), aggregated via mean pooling -> L2-normalised.
  - CAROUSEL / DCO / DPA: embedding generated for each available card asset
    (local_card_paths + local_frame_paths), aggregated via mean pooling -> L2-normalised.
  - Unavailable media: excluded from embeddings (remains in main dataset).

Embedding tiers (selected automatically based on installed packages):
  Tier 1 — ResNet-18 (torchvision): 512-dim spatial features
  Tier 2 — HOG + HSV histogram (scikit-image): ~628-dim lightweight features

Outputs:
  output/embeddings.npy      — shape (N, D), deterministic row order
  output/embedding_ids.json  — ordered list of ad_ids matching embedding rows
  output/embedding_meta.json — metadata (tier, pooling counts, exclusions)

Usage:
    python analysis/embeddings.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Optional

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm
from loguru import logger

from analysis.image_features import collect_ad_visual_paths

logger.remove()
logger.add(
    sys.stderr,
    level="INFO",
    format="<green>{time:HH:mm:ss}</green> | <level>{level:<8}</level> | {message}",
)

DATA_DIR = ROOT / "data"
OUTPUT_DIR = ROOT / "output"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_SEED = 42


# ── Tier 1: ResNet-18 ──────────────────────────────────────────────────────────

def _load_resnet():
    try:
        import torch
        import torchvision.models as models
        import torchvision.transforms as T

        torch.manual_seed(RANDOM_SEED)
        try:
            weights = models.ResNet18_Weights.DEFAULT
            model = models.resnet18(weights=weights)
        except Exception:
            model = models.resnet18(pretrained=True)

        model.fc = torch.nn.Identity()
        model.eval()
        transform = T.Compose([
            T.Resize((224, 224)),
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])
        return model, transform, "resnet18"
    except Exception:
        return None, None, None


def _embed_resnet(img_path: Path, model, transform) -> np.ndarray:
    import torch

    with Image.open(img_path) as raw_img:
        img = raw_img.convert("RGB")
    tensor = transform(img).unsqueeze(0)
    with torch.no_grad():
        vec = model(tensor).squeeze(0).cpu().numpy().astype(np.float32)
    return vec


# ── Tier 2: HOG + HSV histogram ───────────────────────────────────────────────

def _embed_hog_hsv(img_path: Path) -> np.ndarray:
    from skimage.color import rgb2hsv
    from skimage.feature import hog

    with Image.open(img_path) as raw_img:
        img = raw_img.convert("RGB").resize((128, 128))
    arr = np.array(img)

    hog_feat = hog(
        arr,
        orientations=8,
        pixels_per_cell=(16, 16),
        cells_per_block=(2, 2),
        channel_axis=-1,
        feature_vector=True,
    )

    hsv = rgb2hsv(arr)
    h_hist = np.histogram(hsv[:, :, 0], bins=32, range=(0, 1))[0].astype(float)
    s_hist = np.histogram(hsv[:, :, 1], bins=16, range=(0, 1))[0].astype(float)
    v_hist = np.histogram(hsv[:, :, 2], bins=16, range=(0, 1))[0].astype(float)

    return np.concatenate([hog_feat, h_hist, s_hist, v_hist]).astype(np.float32)


def _embed_ad_assets(
    paths: list[Path],
    tier: str,
    model=None,
    transform=None,
) -> np.ndarray:
    """
    Generate L2-normalised embedding for one or more visual assets (frames or cards)
    by embedding each asset individually and mean-pooling.
    """
    vecs = []
    for p in paths:
        if tier == "resnet":
            v = _embed_resnet(p, model, transform)
        else:
            v = _embed_hog_hsv(p)
        # Normalise each frame/card vector before pooling so all frames/cards contribute equally
        norm = float(np.linalg.norm(v))
        if norm > 0:
            v = v / norm
        vecs.append(v)

    if not vecs:
        raise ValueError("No valid asset vectors generated")

    pooled = np.mean(np.vstack(vecs), axis=0).astype(np.float32)
    pooled_norm = float(np.linalg.norm(pooled))
    if pooled_norm > 0:
        pooled = pooled / pooled_norm
    return pooled


# ── Main ───────────────────────────────────────────────────────────────────────

def run(csv_path: Optional[Path] = None, tier_override: str = "auto") -> tuple:
    """
    Generate deterministic ad-level embeddings for all ads with usable visuals.
    Returns (embedding_matrix, ad_ids, tier_used).
    """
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
    total_ads = len(df)

    # Determine embedding tier
    tier = tier_override.lower()
    model = transform = None
    tier_label = "hog_hsv"
    if tier in ("auto", "resnet"):
        model, transform, tier_name = _load_resnet()
        if model is not None:
            tier = "resnet"
            tier_label = tier_name or "resnet18"
            logger.info("Embedding tier: ResNet-18 (torchvision)")
        else:
            tier = "hog"
            tier_label = "hog_hsv"
            logger.info("Embedding tier: HOG + HSV (torchvision not available)")
    else:
        logger.info("Embedding tier: HOG + HSV histogram (scikit-image)")

    embeddings: list[np.ndarray] = []
    ad_ids: list[str] = []
    failed: list[str] = []
    excluded_unavailable = 0
    video_frame_pooled = 0
    carousel_card_pooled = 0
    preview_only_embedded = 0

    for _, row in tqdm(list(df.iterrows()), desc=f"Generating {tier_label} embeddings", unit="ad"):
        row_dict = row.to_dict()
        ad_id = str(row_dict.get("ad_id", ""))
        vis_status = str(row_dict.get("visual_processing_status") or "").lower()
        media_source = str(row_dict.get("media_source") or "").lower()
        media_type = str(row_dict.get("media_type") or row_dict.get("ad_format") or "").upper()

        if vis_status == "unavailable":
            excluded_unavailable += 1
            continue

        paths = collect_ad_visual_paths(row_dict, root=ROOT)
        if not paths:
            excluded_unavailable += 1
            continue

        try:
            vec = _embed_ad_assets(paths, tier=tier, model=model, transform=transform)
            embeddings.append(vec)
            ad_ids.append(ad_id)

            if media_source in ("video_preview", "card_video_preview") or vis_status == "preview_only":
                preview_only_embedded += 1
            elif media_type == "VIDEO" and len(paths) > 1:
                video_frame_pooled += 1
            elif media_type in ("CAROUSEL", "DCO", "DPA") and len(paths) > 1:
                carousel_card_pooled += 1
        except Exception as exc:
            logger.debug(f"Embedding failed for {ad_id}: {exc}")
            failed.append(ad_id)

    if not embeddings:
        logger.error("No embeddings generated.")
        sys.exit(1)

    matrix = np.vstack(embeddings).astype(np.float32)
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    matrix = matrix / norms

    assert len(ad_ids) == matrix.shape[0], "Mismatch between ad_ids and embedding matrix rows"
    assert len(set(ad_ids)) == len(ad_ids), "Duplicate ad_id in embedding_ids"

    np.save(OUTPUT_DIR / "embeddings.npy", matrix)
    with open(OUTPUT_DIR / "embedding_ids.json", "w", encoding="utf-8") as f:
        json.dump(ad_ids, f, indent=2)

    emb_meta = {
        "tier_used": tier_label,
        "embedding_dim": int(matrix.shape[1]),
        "total_ads": int(total_ads),
        "embedded_ads": int(len(ad_ids)),
        "excluded_unavailable": int(excluded_unavailable),
        "failed": int(len(failed)),
        "video_frame_pooled": int(video_frame_pooled),
        "carousel_card_pooled": int(carousel_card_pooled),
        "preview_only_embedded": int(preview_only_embedded),
        "pooling_method": "mean_pooling_l2_normalised",
        "random_seed": RANDOM_SEED,
    }
    with open(OUTPUT_DIR / "embedding_meta.json", "w", encoding="utf-8") as f:
        json.dump(emb_meta, f, indent=2)

    logger.info(f"Saved embeddings.npy shape={matrix.shape} | tier={tier_label}")
    logger.info(
        f"Pooled: {video_frame_pooled} multi-frame videos, "
        f"{carousel_card_pooled} multi-card carousels/DCO/DPA, "
        f"{preview_only_embedded} preview-only fallbacks, "
        f"{excluded_unavailable} excluded (unavailable)"
    )
    return matrix, ad_ids, tier_label


if __name__ == "__main__":
    run()
