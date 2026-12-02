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


def _infer_media_type(snapshot: dict, collation_count: int) -> str:
    """
    Preserve the raw Meta Ad Library media type when present:
      IMAGE | VIDEO | CAROUSEL | DCO | DPA | UNKNOWN
    """
    if not snapshot:
        return "UNKNOWN"

    display_format = _safe_str(snapshot.get("display_format"))
    if display_format:
        fmt = display_format.upper()
        if fmt in ("IMAGE", "VIDEO", "CAROUSEL", "DCO", "DPA"):
            return fmt
        if fmt == "DCO_VIDEO":
            return "DCO"

    # Fallback inference when display_format is omitted (e.g. mock data)
    if snapshot.get("videos"):
        return "VIDEO"
    cards = snapshot.get("cards") or []
    if len(cards) > 1:
        return "CAROUSEL"
    if len(cards) == 1:
        c = cards[0]
        if c.get("video_hd_url") or c.get("video_sd_url") or c.get("video_preview_image_url"):
            return "VIDEO"
        if c.get("original_image_url") or c.get("resized_image_url") or c.get("watermarked_resized_image_url"):
            return "IMAGE"
    if snapshot.get("images"):
        return "IMAGE"
    return "UNKNOWN"


def _infer_ad_format(snapshot: dict, collation_count: int) -> str:
    """
    Normalised creative format bucket: IMAGE | VIDEO | CAROUSEL | UNKNOWN.
    Preserves raw format separately in media_type (IMAGE/VIDEO/CAROUSEL/DCO/DPA/UNKNOWN).
    """
    media_type = _infer_media_type(snapshot, collation_count)
    if media_type in ("IMAGE", "VIDEO", "CAROUSEL", "UNKNOWN"):
        return media_type

    # DCO / DPA normalisation based on card contents
    cards = (snapshot or {}).get("cards") or []
    has_vid = any(c.get("video_hd_url") or c.get("video_sd_url") or c.get("video_preview_image_url") for c in cards)
    has_img = any(c.get("original_image_url") or c.get("resized_image_url") or c.get("watermarked_resized_image_url") for c in cards)
    if has_vid and not has_img:
        return "VIDEO"
    if len(cards) > 1:
        return "CAROUSEL"
    if has_vid:
        return "VIDEO"
    if has_img:
        return "IMAGE"
    return "UNKNOWN"


def _extract_media_metadata(snapshot: dict, collation_count: int) -> dict:
    """
    Extract full media-type-aware metadata from snapshot without fabricating assets.
    """
    snapshot = snapshot or {}
    media_type = _infer_media_type(snapshot, collation_count)
    ad_format = _infer_ad_format(snapshot, collation_count)

    images = snapshot.get("images") or []
    videos = snapshot.get("videos") or []
    cards = snapshot.get("cards") or []
    carousel_card_count = len(cards)

    media_assets = []
    direct_image_url = None
    video_url = None
    preview_image_url = None
    first_card_image_url = None

    for img in images:
        url = _safe_str(
            img.get("original_image_url")
            or img.get("resized_image_url")
            or img.get("watermarked_resized_image_url")
        )
        if url:
            if direct_image_url is None:
                direct_image_url = url
            media_assets.append({"kind": "image", "image_url": url})

    for vid in videos:
        v_sd = _safe_str(vid.get("video_sd_url"))
        v_hd = _safe_str(vid.get("video_hd_url"))
        v_prev = _safe_str(vid.get("video_preview_image_url"))
        if v_sd or v_hd or v_prev:
            if video_url is None:
                video_url = v_hd or v_sd
            if preview_image_url is None:
                preview_image_url = v_prev
            media_assets.append({
                "kind": "video",
                "video_sd_url": v_sd,
                "video_hd_url": v_hd,
                "preview_url": v_prev,
            })

    has_card_video = False
    has_card_image = False
    for idx, card in enumerate(cards):
        c_img = _safe_str(
            card.get("original_image_url")
            or card.get("resized_image_url")
            or card.get("watermarked_resized_image_url")
        )
        c_vsd = _safe_str(card.get("video_sd_url"))
        c_vhd = _safe_str(card.get("video_hd_url"))
        c_prev = _safe_str(card.get("video_preview_image_url"))
        if c_img:
            has_card_image = True
            if first_card_image_url is None:
                first_card_image_url = c_img
        if c_vsd or c_vhd or c_prev:
            has_card_video = True
            if video_url is None:
                video_url = c_vhd or c_vsd
            if preview_image_url is None:
                preview_image_url = c_prev
        if c_img or c_vsd or c_vhd or c_prev:
            if (c_vsd or c_vhd or c_prev) and c_img:
                kind = "card_mixed"
            elif c_vsd or c_vhd or c_prev:
                kind = "card_video"
            else:
                kind = "card_image"
            media_assets.append({
                "kind": kind,
                "card_index": idx,
                "image_url": c_img,
                "video_sd_url": c_vsd,
                "video_hd_url": c_vhd,
                "preview_url": c_prev,
            })

    creative_url = direct_image_url or preview_image_url or first_card_image_url or video_url

    if direct_image_url:
        media_source = "direct_image"
    elif videos:
        if video_url:
            media_source = "video_file"
        elif preview_image_url:
            media_source = "video_preview"
        else:
            media_source = "none"
    elif cards and (has_card_video or has_card_image):
        if has_card_video and has_card_image:
            media_source = "card_mixed"
        elif has_card_video:
            media_source = "card_video"
        else:
            media_source = "card_image"
    else:
        media_source = "none"

    has_any_asset = len(media_assets) > 0
    return {
        "media_type": media_type,
        "ad_format": ad_format,
        "media_source": media_source,
        "creative_url": creative_url,
        "video_url": video_url,
        "preview_image_url": preview_image_url,
        "carousel_card_count": carousel_card_count,
        "media_assets_json": json.dumps(media_assets) if media_assets else None,
        "media_download_status": "pending" if has_any_asset else "no_asset",
        "visual_processing_status": "pending" if has_any_asset else "unavailable",
        "frame_count": 0,
    }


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
        is_active = raw.get("isActive")
        if is_active is None:
            is_active = raw.get("is_active")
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

        # Creative & media-aware fields
        primary_text = _extract_primary_text(snapshot)
        cta_type = _extract_cta(snapshot)
        media_meta = _extract_media_metadata(snapshot, collation)
        landing_url = _extract_landing_url(snapshot)
        platforms = _extract_platforms(raw)

        # Ad Library permalink
        ad_library_url = f"{AD_LIBRARY_BASE_URL}?id={ad_id}" if ad_id else None

        row = {
            "brand":                    brand_display_name,
            "ad_id":                    ad_id,
            "ad_status":                ad_status,
            "primary_text":             primary_text,
            "cta_type":                 cta_type,
            "ad_format":                media_meta["ad_format"],
            "start_date":               _safe_date(start_ts),
            "end_date":                 _safe_date(end_ts),
            "landing_page_url":         landing_url,
            "creative_url":             media_meta["creative_url"],
            "video_url":                media_meta["video_url"],
            "preview_image_url":        media_meta["preview_image_url"],
            "local_media_path":         None,       # filled by image_downloader.py
            "local_image_path":         None,       # filled by image_downloader.py
            "local_frame_paths":        None,       # filled by image_downloader.py
            "local_card_paths":         None,       # filled by image_downloader.py
            "media_assets_json":        media_meta["media_assets_json"],
            "page_name":                page_name,
            "page_id":                  page_id,
            "platforms":                platforms,
            "ad_library_url":           ad_library_url,
            "media_type":               media_meta["media_type"],
            "media_source":             media_meta["media_source"],
            "carousel_card_count":      media_meta["carousel_card_count"],
            "media_download_status":    media_meta["media_download_status"],
            "frame_count":              media_meta["frame_count"],
            "visual_processing_status": media_meta["visual_processing_status"],
            "orientation":              None,       # filled by image_features.py
            "width":                    None,
            "height":                   None,
            "dominant_colors":          None,
            "color_names":              None,
            "aspect_ratio":             None,
            "text_density":             None,
            "text_density_raw":         None,
            "text_density_method":      None,
            "layout_type":              None,
            "file_size_kb":             None,
            "cluster_id":               None,       # filled by clustering.py
            "pca_x":                    None,
            "pca_y":                    None,
            "scraped_at":               datetime.now(tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "is_sample_data":           is_sample,
        }
        return row

    except Exception as exc:
        logger.error(f"[{brand_display_name}] Failed to parse ad: {exc} | raw={str(raw)[:200]}")
        return None


# ── File-level parse ───────────────────────────────────────────────────────────

def parse_brand_file(filepath: Path, is_sample: Optional[bool] = None) -> list:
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
    file_is_sample = False if is_sample is None else bool(is_sample)
    if isinstance(data, list):
        raw_ads = data
    elif isinstance(data, dict):
        raw_ads = data.get("ads") or data.get("data") or []
        # Also read display_name if stored
        brand_display = data.get("brand_display_name", brand_display)
        if is_sample is None and "is_sample_data" in data:
            file_is_sample = bool(data.get("is_sample_data"))
    else:
        logger.error(f"Unexpected JSON structure in {filepath}")
        return []

    rows = []
    for raw in raw_ads:
        row = parse_ad(raw, brand_display, is_sample=file_is_sample)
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
    import argparse
    import sys
    from scraper.config import RAW_DIR, DATA_DIR

    ap = argparse.ArgumentParser(description="Parse raw Meta Ad Library JSON files into CSV/JSON.")
    ap.add_argument("--real", action="store_true", help="Parse data/real/*.json into data/real_ads.csv")
    args = ap.parse_args()

    src_dir = (DATA_DIR / "real") if args.real else RAW_DIR
    out_csv = DATA_DIR / ("real_ads.csv" if args.real else "ads.csv")
    out_json = DATA_DIR / ("real_ads.json" if args.real else "ads.json")

    files = sorted(src_dir.glob("*.json"))
    if not files:
        logger.warning(f"No raw JSON files found in {src_dir}. Run scraper first.")
        sys.exit(0)

    all_rows = []
    for f in files:
        all_rows.extend(parse_brand_file(f, is_sample=False if args.real else None))

    df = build_dataframe(all_rows)
    df.to_csv(out_csv, index=False)
    df.to_json(out_json, orient="records", indent=2)
    logger.info(f"Saved {out_csv} and {out_json}")
