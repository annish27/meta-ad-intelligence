"""
scraper/parser.py
─────────────────
Normalises raw GraphQL JSON responses captured from the Meta Ad Library
into the standard structured dataset schema defined in scraper/config.py.

Each raw ad dict coming from the GraphQL intercept is mapped to a flat
row that matches ADS_CSV_COLUMNS. Missing fields are stored as None — never
fabricated or guessed. All transformations are logged clearly.

Public function:
    parse_ad(raw: dict, brand_display_name: str) -> dict
    parse_brand_file(filepath: Path) -> list[dict]
    build_dataframe(all_ads: list[dict]) -> pd.DataFrame
"""

import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import pandas as pd
from loguru import logger

from scraper.config import ADS_CSV_COLUMNS, AD_LIBRARY_BASE_URL


# ── Helpers ────────────────────────────────────────────────────────────────────

def _safe_str(value) -> Optional[str]:
    """Return stripped string or None."""
    if value is None:
        return None
    s = str(value).strip()
    return s if s else None


def _safe_date(epoch_seconds) -> Optional[str]:
    """Convert Unix timestamp (seconds) to ISO date string YYYY-MM-DD."""
    if epoch_seconds is None:
        return None
    try:
        return datetime.fromtimestamp(int(epoch_seconds), tz=timezone.utc).strftime("%Y-%m-%d")
    except (ValueError, OSError, OverflowError):
        return None


def _extract_image_url(snapshot: dict) -> Optional[str]:
    """
    Extract the best available image/thumbnail URL from the ad snapshot.

    Priority order (from real GraphQL data inspection):
      1. snapshot.images[].original_image_url / resized_image_url
      2. snapshot.videos[].video_preview_image_url
      3. snapshot.cards[].original_image_url / resized_image_url
         (covers DCO / dynamic catalogue ads whose images live in cards)
      4. snapshot.cards[].video_preview_image_url (video cards)

    CDN URLs are signed and expire after a few days — download promptly.
    Returns None if no image URL is found (e.g. some DCO ads redact media).
    """
    if not snapshot:
        return None

    # 1. Direct images on snapshot
    for img in (snapshot.get("images") or []):
        url = img.get("original_image_url") or img.get("resized_image_url")
        if url:
            return _safe_str(url)

    # 2. Video preview image
    for vid in (snapshot.get("videos") or []):
        url = vid.get("video_preview_image_url")
        if url:
            return _safe_str(url)

    # 3 & 4. Cards (CAROUSEL, DCO, dynamic ads)
    for card in (snapshot.get("cards") or []):
        url = (
            card.get("original_image_url")
            or card.get("resized_image_url")
            or card.get("watermarked_resized_image_url")
            or card.get("video_preview_image_url")
        )
        if url:
            return _safe_str(url)

    return None


def _extract_primary_text(snapshot: dict) -> Optional[str]:
    """Extract primary ad copy text from snapshot body or cards."""
    if not snapshot:
        return None
    body = snapshot.get("body") or {}
    text = body.get("markup", {}).get("__html") or body.get("text")
    if text:
        # Strip HTML tags if present
        clean = re.sub(r"<[^>]+>", "", str(text)).strip()
        return clean if clean else None

    # Fallback: first card body
    cards = snapshot.get("cards") or []
    for card in cards:
        card_body = card.get("body") or ""
        if card_body:
            return _safe_str(card_body)

    return None


def _extract_landing_url(snapshot: dict) -> Optional[str]:
    """Extract the destination landing page URL."""
    if not snapshot:
        return None
    # Direct link_url on snapshot
    url = snapshot.get("link_url")
    if url:
        return _safe_str(url)
    # Cards
    cards = snapshot.get("cards") or []
    for card in cards:
        url = card.get("link_url")
        if url:
            return _safe_str(url)
    return None


def _extract_cta(snapshot: dict) -> Optional[str]:
    """Extract CTA type string (e.g. SHOP_NOW, LEARN_MORE)."""
    if not snapshot:
        return None
    cta = snapshot.get("cta_type")
    if cta:
        return _safe_str(cta)
    # Cards
    cards = snapshot.get("cards") or []
    for card in cards:
        cta = card.get("cta_type")
        if cta:
            return _safe_str(cta)
    return None


def _infer_ad_format(snapshot: dict, collation_count: int) -> str:
    """
    Infer ad format from snapshot content.

    Real GraphQL data provides snapshot.display_format with values:
      IMAGE, VIDEO, CAROUSEL, DCO (dynamic catalogue), DCO_VIDEO
    We normalise DCO → IMAGE (or VIDEO if it has videos), since it is
    still a creative unit — just dynamically assembled.

    Returns: IMAGE | VIDEO | CAROUSEL
    """
    if not snapshot:
        return "IMAGE"

    display_format = (snapshot.get("display_format") or "").upper()
    if display_format in ("VIDEO", "DCO_VIDEO"):
        return "VIDEO"
    if display_format == "CAROUSEL":
        return "CAROUSEL"
    if display_format in ("IMAGE", "DCO"):
        # DCO ads may still contain videos in their cards
        cards = snapshot.get("cards") or []
        if any(c.get("video_hd_url") or c.get("video_sd_url") for c in cards):
            return "VIDEO"
        return "IMAGE"

    # Fallback: infer from content
    if snapshot.get("videos"):
        return "VIDEO"
    cards = snapshot.get("cards") or []
    if len(cards) > 1 or collation_count > 1:
        return "CAROUSEL"
    return "IMAGE"


def _extract_platforms(ad: dict) -> Optional[str]:
    """
    Extract platform list (FACEBOOK, INSTAGRAM, etc.) as a pipe-separated string.

    The real GraphQL response uses 'publisher_platform' (singular).
    We also check 'publisher_platforms' (plural) for backward compatibility
    with mock data and any future schema variants.
    """
    # Real data: singular key
    placements = ad.get("publisher_platform") or ad.get("publisher_platforms") or []
    if placements:
        return "|".join(str(p).upper() for p in placements)
    return None


# ── Main parse function ────────────────────────────────────────────────────────

def parse_ad(raw: dict, brand_display_name: str, is_sample: bool = False) -> Optional[dict]:
    """
    Parse one raw ad dict from the GraphQL intercept into a flat row
    matching ADS_CSV_COLUMNS.

    Returns None if the ad_id cannot be extracted (malformed record).
    Missing fields are stored as None — not fabricated.
    """
    try:
        ad_id = _safe_str(raw.get("adArchiveID") or raw.get("ad_archive_id"))
        if not ad_id:
            logger.warning(f"[{brand_display_name}] Skipping ad with no ID: {str(raw)[:120]}")
            return None

        snapshot = raw.get("snapshot") or {}
        collation = raw.get("collationCount") or raw.get("collation_count") or 1

        # Ad status
        is_active = raw.get("isActive") or raw.get("is_active")
        if is_active is None:
            ad_status = None
        else:
            ad_status = "active" if is_active else "inactive"

        # Dates — the library stores start/end as Unix timestamps
        start_ts = raw.get("startDate") or raw.get("start_date")
        end_ts = raw.get("endDate") or raw.get("end_date")

        # Page info
        page_name = _safe_str(
            raw.get("pageName")
            or raw.get("page_name")
            or snapshot.get("page_name")
        )
        page_id = _safe_str(raw.get("pageID") or raw.get("page_id"))

        # Creative fields
        primary_text = _extract_primary_text(snapshot)
        cta_type = _extract_cta(snapshot)
        ad_format = _infer_ad_format(snapshot, collation)
        creative_url = _extract_image_url(snapshot)
        landing_url = _extract_landing_url(snapshot)
        platforms = _extract_platforms(raw)

        # Ad Library permalink
        ad_library_url = f"{AD_LIBRARY_BASE_URL}?id={ad_id}" if ad_id else None

        row = {
            "brand":            brand_display_name,
            "ad_id":            ad_id,
            "ad_status":        ad_status,
            "primary_text":     primary_text,
            "cta_type":         cta_type,
            "ad_format":        ad_format,
            "start_date":       _safe_date(start_ts),
            "end_date":         _safe_date(end_ts),
            "landing_page_url": landing_url,
            "creative_url":     creative_url,
            "local_image_path": None,       # filled by image_downloader.py
            "page_name":        page_name,
            "page_id":          page_id,
            "platforms":        platforms,
            "ad_library_url":   ad_library_url,
            "orientation":      None,       # filled by image_features.py
            "width":            None,
            "height":           None,
            "dominant_colors":  None,
            "text_density":     None,
            "text_density_raw": None,
            "layout_type":      None,
            "cluster_id":       None,       # filled by clustering.py
            "scraped_at":       datetime.now(tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "is_sample_data":   is_sample,
        }
        return row

    except Exception as exc:
        logger.error(f"[{brand_display_name}] Failed to parse ad: {exc} | raw={str(raw)[:200]}")
        return None


# ── File-level parse ───────────────────────────────────────────────────────────

def parse_brand_file(filepath: Path, is_sample: bool = False) -> list:
    """
    Read a raw JSON file (data/raw/<brand>.json) and parse every ad in it.
    Returns a list of row dicts. Malformed records are skipped with a warning.
    """
    brand_slug = filepath.stem                       # e.g. "kapiva"
    brand_display = brand_slug.replace("_", " ").title()

    try:
        with open(filepath, "r", encoding="utf-8") as f:
            data = json.load(f)
    except (json.JSONDecodeError, OSError) as exc:
        logger.error(f"Cannot read {filepath}: {exc}")
        return []

    # Support both a list of ads directly, or a dict with a 'ads' key
    if isinstance(data, list):
        raw_ads = data
    elif isinstance(data, dict):
        raw_ads = data.get("ads") or data.get("data") or []
        # Also read display_name if stored
        brand_display = data.get("brand_display_name", brand_display)
    else:
        logger.error(f"Unexpected JSON structure in {filepath}")
        return []

    rows = []
    for raw in raw_ads:
        row = parse_ad(raw, brand_display, is_sample=is_sample)
        if row is not None:
            rows.append(row)

    logger.info(f"[{brand_display}] Parsed {len(rows)} / {len(raw_ads)} ads from {filepath.name}")
    return rows


# ── DataFrame builder ──────────────────────────────────────────────────────────

def build_dataframe(all_ads: list) -> pd.DataFrame:
    """
    Convert a list of parsed ad rows into a canonical DataFrame.
    - Deduplicates on ad_id (keeps first occurrence).
    - Enforces ADS_CSV_COLUMNS column order.
    - Fills missing columns with None.
    """
    if not all_ads:
        logger.warning("No ads to build DataFrame from.")
        return pd.DataFrame(columns=ADS_CSV_COLUMNS)

    df = pd.DataFrame(all_ads)

    # Deduplication
    before = len(df)
    df = df.drop_duplicates(subset=["ad_id"], keep="first")
    dupes = before - len(df)
    if dupes:
        logger.info(f"Removed {dupes} duplicate ads (same ad_id).")

    # Enforce column order; add missing columns as None
    for col in ADS_CSV_COLUMNS:
        if col not in df.columns:
            df[col] = None
    df = df[ADS_CSV_COLUMNS]

    # Ensure is_sample_data is always a proper boolean (not null)
    df["is_sample_data"] = df["is_sample_data"].fillna(False).astype(bool)

    logger.info(f"Final dataset: {len(df)} unique ads across {df['brand'].nunique()} brands.")
    return df


# ── CLI entry for manual testing ───────────────────────────────────────────────

if __name__ == "__main__":
    import sys
    from scraper.config import RAW_DIR, DATA_DIR

    files = list(RAW_DIR.glob("*.json"))
    if not files:
        logger.warning(f"No raw JSON files found in {RAW_DIR}. Run scraper.py first.")
        sys.exit(0)

    all_rows = []
    for f in files:
        all_rows.extend(parse_brand_file(f))

    df = build_dataframe(all_rows)
    out_csv = DATA_DIR / "ads.csv"
    out_json = DATA_DIR / "ads.json"
    df.to_csv(out_csv, index=False)
    df.to_json(out_json, orient="records", indent=2)
    logger.info(f"Saved {out_csv} and {out_json}")
