"""
tests/verify_scraper.py
────────────────────────
Scraper verification script.

Scrapes Kapiva and OZiva from the real Meta Ad Library (country=IN),
up to 20 ads each. Prints a detailed verification report including:
  - Number of ads retrieved per brand
  - 3 sample records with key fields
  - Missing field analysis
  - Duplicate check
  - is_sample_data confirmation

This script produces NO mock data. If Meta returns nothing, it says so.

Usage:
    python tests/verify_scraper.py
"""

import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from playwright.sync_api import sync_playwright, TimeoutError as PlaywrightTimeout
from loguru import logger

logger.remove()
logger.add(sys.stderr, level="INFO",
           format="<green>{time:HH:mm:ss}</green> | <level>{level:<8}</level> | {message}")

# ── Config for this verification run ──────────────────────────────────────────
VERIFY_BRANDS = [
    ("Kapiva",  "kapiva",  "Kapiva"),
    ("OZiva",   "oziva",   "OZiva"),
]
MAX_ADS   = 20
COUNTRY   = "IN"
SCROLL_DELAY = 3.0   # slightly more generous than default

GRAPHQL_ENDPOINT = "https://www.facebook.com/api/graphql/"


def build_url(query):
    from urllib.parse import urlencode
    params = {
        "active_status": "all",
        "ad_type":       "all",
        "country":       COUNTRY,
        "q":             query,
        "search_type":   "keyword_unordered",
        "media_type":    "all",
    }
    return f"https://www.facebook.com/ads/library/?{urlencode(params)}"


def extract_ads_from_graphql(response_json):
    """Walk GraphQL response tree looking for ad nodes."""
    ads = []
    seen = set()

    def _walk(node):
        if isinstance(node, dict):
            # An ad node has adArchiveID
            if ("adArchiveID" in node or "ad_archive_id" in node):
                ad_id = str(node.get("adArchiveID") or node.get("ad_archive_id", ""))
                if ad_id and ad_id not in seen:
                    seen.add(ad_id)
                    ads.append(node)
                    return   # don't recurse into the ad itself
            for v in node.values():
                if isinstance(v, (dict, list)):
                    _walk(v)
        elif isinstance(node, list):
            for item in node:
                _walk(item)

    _walk(response_json)
    return ads


def scrape_one_brand(page, query, slug, display, max_ads):
    url = build_url(query)
    logger.info(f"[{display}] → {url}")

    intercepted  = []
    seen_ids     = set()
    raw_responses = []   # store raw JSON for diagnosis

    def handle_response(response):
        if GRAPHQL_ENDPOINT not in response.url:
            return
        try:
            body = response.json()
            raw_responses.append(body)
            new_ads = extract_ads_from_graphql(body)
            for ad in new_ads:
                ad_id = str(ad.get("adArchiveID") or ad.get("ad_archive_id", ""))
                if ad_id and ad_id not in seen_ids:
                    seen_ids.add(ad_id)
                    intercepted.append(ad)
        except Exception as exc:
            logger.debug(f"[{display}] Response parse error: {exc}")

    page.on("response", handle_response)

    # Navigate
    blocked = False
    try:
        page.goto(url, wait_until="domcontentloaded", timeout=35_000)
    except PlaywrightTimeout:
        logger.warning(f"[{display}] Page load timed out")

    title = page.title()
    logger.info(f"[{display}] Page title: '{title}'")

    if any(kw in title.lower() for kw in ["log in", "login", "sign in"]):
        logger.error(f"[{display}] ⚠ Login page detected — scraper is blocked.")
        blocked = True

    if not blocked:
        # Wait for ad cards
        try:
            page.wait_for_selector(
                '[data-testid="ad_library_preview_card"], '
                'div[class*="x1yztbdb"], '
                'div[aria-label*="Ad"]',
                timeout=20_000,
            )
            logger.info(f"[{display}] Ad cards appeared in DOM.")
        except PlaywrightTimeout:
            logger.warning(f"[{display}] No ad card selector matched within 20s.")

        time.sleep(3)
        logger.info(f"[{display}] After initial load: {len(intercepted)} ads")

        # Scroll up to 15 times
        no_new_streak = 0
        for scroll_n in range(1, 16):
            if len(intercepted) >= max_ads:
                break
            prev = len(intercepted)
            page.evaluate("window.scrollTo(0, document.body.scrollHeight)")
            time.sleep(SCROLL_DELAY)
            gained = len(intercepted) - prev
            logger.info(f"[{display}] Scroll {scroll_n}: +{gained} (total {len(intercepted)})")
            if gained == 0:
                no_new_streak += 1
                if no_new_streak >= 3:
                    logger.info(f"[{display}] 3 empty scrolls — end of results.")
                    break
            else:
                no_new_streak = 0

    page.remove_listener("response", handle_response)

    result = intercepted[:max_ads]
    logger.info(f"[{display}] Final: {len(result)} ads | "
                f"GraphQL responses intercepted: {len(raw_responses)}")
    return result, raw_responses, blocked


def normalise_ad(raw, brand_display):
    """Light normalisation — mirrors parser.py logic."""
    import re

    def safe(v):
        return str(v).strip() if v else None

    def safe_date(ts):
        if not ts:
            return None
        try:
            return datetime.fromtimestamp(int(ts), tz=timezone.utc).strftime("%Y-%m-%d")
        except Exception:
            return None

    ad_id    = safe(raw.get("adArchiveID") or raw.get("ad_archive_id"))
    snapshot = raw.get("snapshot") or {}
    is_active = raw.get("isActive") or raw.get("is_active")
    ad_status = "active" if is_active else ("inactive" if is_active is False else None)

    # Primary text
    body  = snapshot.get("body") or {}
    text  = body.get("markup", {}).get("__html") or body.get("text")
    if text:
        text = re.sub(r"<[^>]+>", "", str(text)).strip() or None
    if not text:
        cards = snapshot.get("cards") or []
        for c in cards:
            t = c.get("body") or ""
            if t:
                text = str(t).strip()
                break

    # CTA
    cta = snapshot.get("cta_type")
    if not cta:
        for c in (snapshot.get("cards") or []):
            cta = c.get("cta_type")
            if cta:
                break

    # Landing URL
    landing = snapshot.get("link_url")
    if not landing:
        for c in (snapshot.get("cards") or []):
            landing = c.get("link_url")
            if landing:
                break

    # Image URL
    img_url = None
    for img in (snapshot.get("images") or []):
        img_url = img.get("original_image_url") or img.get("resized_image_url")
        if img_url:
            break
    if not img_url:
        for vid in (snapshot.get("videos") or []):
            img_url = vid.get("video_preview_image_url")
            if img_url:
                break

    # Format
    if snapshot.get("videos"):
        fmt = "VIDEO"
    elif len(snapshot.get("cards") or []) > 1:
        fmt = "CAROUSEL"
    else:
        fmt = "IMAGE"

    # Platforms
    plats = raw.get("publisher_platforms") or []
    platforms = "|".join(str(p).upper() for p in plats) if plats else None

    return {
        "brand":            brand_display,
        "ad_id":            ad_id,
        "ad_status":        ad_status,
        "primary_text":     text,
        "cta_type":         safe(cta),
        "ad_format":        fmt,
        "start_date":       safe_date(raw.get("startDate") or raw.get("start_date")),
        "end_date":         safe_date(raw.get("endDate") or raw.get("end_date")),
        "landing_page_url": safe(landing),
        "creative_url":     safe(img_url),
        "page_name":        safe(raw.get("pageName") or raw.get("page_name")),
        "page_id":          safe(raw.get("pageID") or raw.get("page_id")),
        "platforms":        platforms,
        "ad_library_url":   f"https://www.facebook.com/ads/library/?id={ad_id}" if ad_id else None,
        "is_sample_data":   False,
        "scraped_at":       datetime.now(tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }


def print_report(brand, ads_raw, blocked):
    """Print a structured verification report for one brand."""
    print(f"\n{'═'*60}")
    print(f"  BRAND: {brand}")
    print(f"{'═'*60}")

    if blocked:
        print("  STATUS: BLOCKED — Meta returned a login page.")
        print("  Ads retrieved: 0")
        return

    if not ads_raw:
        print("  STATUS: NO ADS — Meta returned 0 results for this brand/country.")
        print("  Possible causes:")
        print("    • No ads currently active/archived for this brand in India")
        print("    • Search query did not match a known advertiser")
        print("    • Running from a network that Meta limits (datacenter IP)")
        return

    normalised = [normalise_ad(r, brand) for r in ads_raw]

    print(f"  STATUS: OK")
    print(f"  Ads retrieved: {len(normalised)}")

    # Duplicate check
    ids = [r["ad_id"] for r in normalised if r["ad_id"]]
    dupes = len(ids) - len(set(ids))
    print(f"  Duplicate ad_ids: {dupes}")

    # is_sample_data check
    sample_flagged = sum(1 for r in normalised if r.get("is_sample_data"))
    print(f"  is_sample_data=True: {sample_flagged}  (should be 0)")

    # Missing field analysis
    all_fields = list(normalised[0].keys())
    print(f"\n  Missing field analysis (across {len(normalised)} ads):")
    for field in all_fields:
        null_count = sum(1 for r in normalised if not r.get(field))
        pct = null_count / len(normalised) * 100
        flag = " ⚠" if pct == 100 and field not in ("end_date", "cluster_id", "local_image_path") else ""
        print(f"    {field:<22} null: {null_count:>3}/{len(normalised)}  ({pct:>5.1f}%){flag}")

    # 3 sample records
    print(f"\n  SAMPLE RECORDS (first 3):")
    for i, ad in enumerate(normalised[:3], 1):
        print(f"\n  ── Record {i} ──────────────────────────────────")
        print(f"    ad_id:        {ad['ad_id']}")
        print(f"    ad_status:    {ad['ad_status']}")
        print(f"    cta_type:     {ad['cta_type']}")
        print(f"    ad_format:    {ad['ad_format']}")
        print(f"    start_date:   {ad['start_date']}")
        print(f"    end_date:     {ad['end_date']}")
        txt = (ad["primary_text"] or "")[:120]
        print(f"    primary_text: {txt!r}")
        print(f"    creative_url: {(ad['creative_url'] or '')[:80]}")
        print(f"    ad_lib_url:   {ad['ad_library_url']}")
        print(f"    is_sample:    {ad['is_sample_data']}")

    return normalised


def run():
    RAW_DIR  = ROOT / "data" / "raw"
    DATA_DIR = ROOT / "data"
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    all_normalised = []
    brand_results  = {}

    with sync_playwright() as pw:
        browser = pw.chromium.launch(headless=True)
        context = browser.new_context(
            viewport={"width": 1280, "height": 900},
            user_agent=(
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 (KHTML, like Gecko) "
                "Chrome/124.0.0.0 Safari/537.36"
            ),
            locale="en-US",
        )
        # Don't block images here — we want to see creative_url fields
        page = context.new_page()

        for query, slug, display in VERIFY_BRANDS:
            ads_raw, raw_responses, blocked = scrape_one_brand(
                page, query, slug, display, MAX_ADS
            )

            # Save raw response for audit
            raw_out = RAW_DIR / f"{slug}_verify.json"
            with open(raw_out, "w", encoding="utf-8") as f:
                json.dump({
                    "brand": display,
                    "query": query,
                    "country": COUNTRY,
                    "scraped_at": datetime.now(tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                    "blocked": blocked,
                    "ad_count": len(ads_raw),
                    "ads": ads_raw,
                }, f, indent=2, ensure_ascii=False, default=str)
            logger.info(f"[{display}] Raw saved → {raw_out}")

            brand_results[display] = (ads_raw, blocked)

            # Polite delay between brands
            if query != VERIFY_BRANDS[-1][0]:
                logger.info("Waiting 5s before next brand...")
                time.sleep(5)

        browser.close()

    # Print reports
    print("\n\n" + "═"*60)
    print("  META AD LIBRARY — SCRAPER VERIFICATION REPORT")
    print("  Brands: Kapiva, OZiva  |  Country: IN  |  Max: 20 ads each")
    print("═"*60)

    for display, (ads_raw, blocked) in brand_results.items():
        rows = print_report(display, ads_raw, blocked)
        if rows:
            all_normalised.extend(rows)

    # Save combined CSV/JSON
    if all_normalised:
        import pandas as pd
        df = pd.DataFrame(all_normalised)
        csv_path  = DATA_DIR / "verify_ads.csv"
        json_path = DATA_DIR / "verify_ads.json"
        df.to_csv(csv_path,   index=False)
        df.to_json(json_path, orient="records", indent=2)
        print(f"\n\n  Verification dataset saved:")
        print(f"    {csv_path}")
        print(f"    {json_path}")
        print(f"  Total real ads: {len(df)}")
    else:
        print("\n  No real ads collected — check the issues reported above.")

    print("\n" + "═"*60)


if __name__ == "__main__":
    run()
