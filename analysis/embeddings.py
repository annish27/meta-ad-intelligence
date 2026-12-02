"""
analysis/embeddings.py
───────────────────────
Generates visual feature vectors (embeddings) for each ad image.

Embedding tiers (selected automatically based on installed packages):
  Tier 1 — ResNet-18 (torchvision): 512-dim spatial features
  Tier 2 — HOG + HSV histogram (scikit-image): ~628-dim lightweight features

Both tiers are L2-normalised before saving.

Outputs:
  output/embeddings.npy   — shape (N, D), one row per image
  output/embedding_ids.json — ordered list of ad_ids matching embedding rows

Note on limitations:
  ResNet-18 was pretrained on ImageNet (natural photographs), not ad creatives.
  It captures visual texture and layout well but may group unrelated ads whose
  photographs look similar (e.g. "person holding product" across different brands).
  This is a known limitation of generic image embeddings for ad analysis.

Usage:
    python analysis/embeddings.py
"""

import sys
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
from tqdm import tqdm
from loguru import logger

logger.remove()
logger.add(sys.stderr, level="INFO",
           format="<green>{time:HH:mm:ss}</green> | <level>{level:<8}</level> | {message}")

DATA_DIR   = ROOT / "data"
OUTPUT_DIR = ROOT / "output"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ── Tier 1: ResNet-18 ──────────────────────────────────────────────────────────

def _load_resnet():
    try:
        import torch
        import torchvision.models as models
        import torchvision.transforms as T
        model = models.resnet18(pretrained=True)
        model.fc = torch.nn.Identity()          # remove classification head
        model.eval()
        transform = T.Compose([
            T.Resize((224, 224)),
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406],
                        std=[0.229, 0.224, 0.225]),
        ])
        return model, transform, "resnet18"
    except ImportError:
        return None, None, None


def _embed_resnet(img_path: Path, model, transform) -> np.ndarray:
    import torch
    from PIL import Image
    img = Image.open(img_path).convert("RGB")
    tensor = transform(img).unsqueeze(0)
    with torch.no_grad():
        vec = model(tensor).squeeze(0).numpy()
    return vec


# ── Tier 2: HOG + HSV histogram ───────────────────────────────────────────────

def _embed_hog_hsv(img_path: Path) -> np.ndarray:
    from PIL import Image
    import numpy as np
    from skimage.feature import hog
    from skimage.color import rgb2hsv

    img = Image.open(img_path).convert("RGB").resize((128, 128))
    arr = np.array(img)

    # HOG features
    hog_feat = hog(
        arr, orientations=8, pixels_per_cell=(16, 16),
        cells_per_block=(2, 2), channel_axis=-1, feature_vector=True,
    )

    # HSV colour histogram
    hsv = rgb2hsv(arr)
    h_hist = np.histogram(hsv[:, :, 0], bins=32, range=(0, 1))[0].astype(float)
    s_hist = np.histogram(hsv[:, :, 1], bins=16, range=(0, 1))[0].astype(float)
    v_hist = np.histogram(hsv[:, :, 2], bins=16, range=(0, 1))[0].astype(float)

    vec = np.concatenate([hog_feat, h_hist, s_hist, v_hist])
    return vec


# ── Main ───────────────────────────────────────────────────────────────────────

def run(csv_path: Path = None, tier_override: str = "auto") -> tuple:
    """
    Generate embeddings for all ads with downloaded images.
    Returns (embedding_matrix, ad_ids, tier_used).
    """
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
    # Only rows with actual local images
    has_img = df["local_image_path"].notna() & (df["local_image_path"].astype(str).str.strip() != "nan")
    img_df  = df[has_img].copy()
    logger.info(f"Found {len(img_df)} ads with downloaded images")

    # Filter to images that actually exist on disk
    valid_rows = []
    for _, row in img_df.iterrows():
        p = ROOT / str(row["local_image_path"])
        if p.exists() and p.stat().st_size > 500:
            valid_rows.append(row)
    logger.info(f"{len(valid_rows)} image files found on disk")

    if not valid_rows:
        logger.error("No valid images found. Run image_downloader.py first.")
        sys.exit(1)

    # Determine embedding tier
    tier = tier_override
    model = transform = None
    if tier in ("auto", "resnet"):
        model, transform, tier_name = _load_resnet()
        if model is not None:
            tier = "resnet"
            logger.info("Embedding tier: ResNet-18 (torchvision)")
        else:
            tier = "hog"
            logger.info("Embedding tier: HOG + HSV (torchvision not available)")
    if tier == "hog":
        logger.info("Embedding tier: HOG + HSV histogram (scikit-image)")

    embeddings = []
    ad_ids     = []
    failed     = []

    for row in tqdm(valid_rows, desc=f"Generating {tier} embeddings", unit="img"):
        img_path = ROOT / str(row["local_image_path"])
        ad_id    = str(row["ad_id"])
        try:
            if tier == "resnet":
                vec = _embed_resnet(img_path, model, transform)
            else:
                vec = _embed_hog_hsv(img_path)
            embeddings.append(vec)
            ad_ids.append(ad_id)
        except Exception as exc:
            logger.debug(f"Embedding failed for {ad_id}: {exc}")
            failed.append(ad_id)

    if not embeddings:
        logger.error("No embeddings generated.")
        sys.exit(1)

    matrix = np.array(embeddings, dtype=np.float32)
    # L2 normalise
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1
    matrix = matrix / norms

    np.save(OUTPUT_DIR / "embeddings.npy", matrix)
    with open(OUTPUT_DIR / "embedding_ids.json", "w") as f:
        json.dump(ad_ids, f)

    logger.info(f"Saved embeddings.npy  shape={matrix.shape}")
    logger.info(f"Embedding failures: {len(failed)}")
    logger.info(
        "LIMITATION: These embeddings use generic ImageNet features, not "
        "ad-specific training. Visual similarity reflects image style/composition, "
        "not ad intent or product category."
    )
    return matrix, ad_ids, tier


if __name__ == "__main__":
    run()
