"""
analysis/image_downloader.py
─────────────────────────────
Downloads creative images from CDN URLs to local storage.

Reads:  data/real_ads.csv (or data/ads.csv as fallback)
Writes: images/<brand_slug>/<ad_id>.jpg
        data/real_ads.csv updated with local_image_path column

Design rules:
- Skips ads with no creative_url (logs the gap, never fabricates).
- Skips already-downloaded images to allow resumable runs.
- Treats HTTP 403/404/410 as permanently unavailable (CDN URL expired).
- Validates downloaded bytes as a real image before saving.
- One failure never aborts the whole run.
- Reports a download summary at the end.

Usage:
    python analysis/image_downloader.py
"""

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import pandas as pd
import requests
from PIL import Image
from io import BytesIO
from loguru import logger
from tqdm import tqdm

logger.remove()
logger.add(sys.stderr, level="INFO",
           format="<green>{time:HH:mm:ss}</green> | <level>{level:<8}</level> | {message}")

IMAGES_DIR = ROOT / "images"
DATA_DIR   = ROOT / "data"

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/124.0.0.0 Safari/537.36"
    ),
    "Accept": "image/webp,image/apng,image/*,*/*;q=0.8",
    "Referer": "https://www.facebook.com/",
}

TIMEOUT = 15
MAX_IMAGE_BYTES = 10 * 1024 * 1024  # 10 MB guard


def _brand_slug(brand_name: str) -> str:
    return brand_name.lower().replace(" ", "_").replace(".", "").replace("(", "").replace(")", "")


def _image_path(brand: str, ad_id: str) -> Path:
    slug = _brand_slug(brand)
    return IMAGES_DIR / slug / f"{ad_id}.jpg"


def _download_image(url: str, dest: Path) -> bool:
    """Download one image URL to dest. Returns True on success."""
    try:
        resp = requests.get(url, headers=HEADERS, timeout=TIMEOUT, stream=True)
        if resp.status_code == 404:
            logger.debug(f"404 — URL not found: {url[:80]}")
            return False
        if resp.status_code == 403:
            logger.debug(f"403 — CDN URL likely expired: {url[:80]}")
            return False
        if resp.status_code != 200:
            logger.debug(f"HTTP {resp.status_code}: {url[:80]}")
            return False

        content = b""
        for chunk in resp.iter_content(chunk_size=8192):
            content += chunk
            if len(content) > MAX_IMAGE_BYTES:
                logger.warning(f"Image exceeds 10 MB limit, skipping: {url[:80]}")
                return False

        # Validate it's a real image
        try:
            img = Image.open(BytesIO(content))
            img.verify()
        except Exception:
            logger.debug(f"Not a valid image: {url[:80]}")
            return False

        # Re-open (verify closes the stream) and save as JPEG
        img = Image.open(BytesIO(content)).convert("RGB")
        dest.parent.mkdir(parents=True, exist_ok=True)
        img.save(dest, format="JPEG", quality=90)
        return True

    except requests.exceptions.Timeout:
        logger.debug(f"Timeout: {url[:80]}")
        return False
    except Exception as exc:
        logger.debug(f"Download error ({exc}): {url[:80]}")
        return False


def run(csv_path: Path = None) -> pd.DataFrame:
    if csv_path is None:
        for candidate in ["real_ads.csv", "ads.csv"]:
            p = DATA_DIR / candidate
            if p.exists():
                csv_path = p
                break

    if csv_path is None or not csv_path.exists():
        logger.error("No ads CSV found. Run the scraper first.")
        sys.exit(1)

    df = pd.read_csv(csv_path, low_memory=False)
    # Exclude mock/sample data
    if "is_sample_data" in df.columns:
        df = df[df["is_sample_data"].fillna(False).astype(str).str.lower() != "true"].copy()

    total = len(df)
    has_url = df["creative_url"].notna().sum()
    logger.info(f"Loaded {total} ads — {has_url} have creative URLs")

    if "local_image_path" not in df.columns:
        df["local_image_path"] = None

    # Stats
    already  = 0
    success  = 0
    failed   = 0
    no_url   = 0
    skipped  = 0

    rows_iter = list(df.iterrows())
    for idx, row in tqdm(rows_iter, desc="Downloading images", unit="ad"):
        url = row.get("creative_url")
        ad_id = str(row.get("ad_id", idx))
        brand = str(row.get("brand", "unknown"))

        if not url or pd.isna(url) or str(url).strip() == "":
            no_url += 1
            continue

        dest = _image_path(brand, ad_id)

        # Already downloaded
        if dest.exists() and dest.stat().st_size > 1000:
            df.at[idx, "local_image_path"] = str(dest.relative_to(ROOT))
            already += 1
            skipped += 1
            continue

        ok = _download_image(str(url), dest)
        if ok:
            df.at[idx, "local_image_path"] = str(dest.relative_to(ROOT))
            success += 1
        else:
            failed += 1

        time.sleep(0.1)  # polite delay

    # Save updated CSV
    df.to_csv(csv_path, index=False)
    logger.info(f"Updated {csv_path.name} with local_image_path column")

    print(f"\n{'='*50}")
    print(f"  IMAGE DOWNLOAD REPORT")
    print(f"{'='*50}")
    print(f"  Total ads:              {total}")
    print(f"  Have creative URL:      {has_url}")
    print(f"  Already downloaded:     {already}")
    print(f"  Newly downloaded:       {success}")
    print(f"  Failed/expired:         {failed}")
    print(f"  No URL (skipped):       {no_url}")
    pct = (already + success) / max(has_url, 1) * 100
    print(f"  Download success:       {already+success}/{has_url} ({pct:.0f}%)")
    print(f"{'='*50}\n")

    return df


if __name__ == "__main__":
    run()
