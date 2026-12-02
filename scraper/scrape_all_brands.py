"""
scraper/scrape_all_brands.py
─────────────────────────────
Scrapes all 10 required brands from the real Meta Ad Library (country=IN).
Reuses kapiva_verify.json and oziva_verify.json if they exist and have data,
to avoid unnecessary re-scraping.

Writes:
  data/real/<brand>.json   — raw per-brand data
  data/real_ads.csv        — master real-data dataset
  data/real_ads.json       — same in JSON

Usage:
    python scraper/scrape_all_brands.py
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
from scraper.parser import parse_brand_file, build_dataframe
from scraper.config import SCROLL_DELAY, BRAND_DELAY, build_search_url

logger.remove()
logger.add(sys.stderr, level="INFO",
           format="<green>{time:HH:mm:ss}</green> | <level>{level:<8}</level> | {message}")

REAL_DIR = ROOT / "data" / "real"
REAL_DIR.mkdir(parents=True, exist_ok=True)

RAW_DIR_VERIFY = ROOT / "data" / "raw"

# 10 required brands
REQUIRED_BRANDS = [
    ("Kapiva",            "kapiva",           "Kapiva"),
    ("OZiva",             "oziva",            "OZiva"),
    ("Zandu",             "zandu",            "Zandu"),
    ("Dabur",             "dabur",            "Dabur"),
    ("Himalaya Wellness", "himalaya",         "Himalaya Wellness"),
    ("Patanjali",         "patanjali",        "Patanjali"),
    ("Wow Skin Science",  "wow_skin_science", "Wow Skin Science"),
    ("MuscleBlaze",       "muscleblaze",      "MuscleBlaze"),
    ("HealthKart",        "healthkart",       "HealthKart"),
    ("Mamaearth",         "mamaearth",        "Mamaearth"),
]

MAX_ADS = 30
GRAPHQL_ENDPOINT = "https://www.facebook.com/api/graphql/"


def _extract_ads(response_json):
    ads = []
    seen = set()
    def _walk(node):
        if isinstance(node, dict):
            if "ad_archive_id" in node or "adArchiveID" in node:
                ad_id = str(node.get("ad_archive_id") or node.get("adArchiveID", ""))
                if ad_id and ad_id not in seen:
                    seen.add(ad_id)
                    ads.append(node)
                    return
            for v in node.values():
                if isinstance(v, (dict, list)):
                    _walk(v)
        elif isinstance(node, list):
            for item in node:
                _walk(item)
    _walk(response_json)
    return ads


def _scrape_brand(page, query, slug, display, max_ads):
    url = build_search_url(query)
    logger.info(f"[{display}] Scraping → {url}")

    intercepted = []
    seen_ids = set()

    def handle_response(response):
        if GRAPHQL_ENDPOINT not in response.url:
            return
        try:
            body = response.json()
            for ad in _extract_ads(body):
                ad_id = str(ad.get("ad_archive_id") or ad.get("adArchiveID", ""))
                if ad_id and ad_id not in seen_ids:
                    seen_ids.add(ad_id)
                    intercepted.append(ad)
        except Exception:
            pass

    page.on("response", handle_response)

    blocked = False
    try:
        page.goto(url, wait_until="domcontentloaded", timeout=35_000)
    except PlaywrightTimeout:
        logger.warning(f"[{display}] Page load timed out")

    title = page.title()
    if any(kw in title.lower() for kw in ["log in", "login", "sign in"]):
        logger.error(f"[{display}] Login wall detected — blocked")
        blocked = True

    if not blocked:
        try:
            page.wait_for_selector(
                '[data-testid="ad_library_preview_card"], div[class*="x1yztbdb"]',
                timeout=20_000,
            )
        except PlaywrightTimeout:
            logger.warning(f"[{display}] No ad cards matched selector")

        time.sleep(3)
        no_new = 0
        for scroll_n in range(1, 20):
            if len(intercepted) >= max_ads:
                break
            prev = len(intercepted)
            page.evaluate("window.scrollTo(0, document.body.scrollHeight)")
            time.sleep(SCROLL_DELAY)
            gained = len(intercepted) - prev
            logger.info(f"[{display}] Scroll {scroll_n}: +{gained} (total {len(intercepted)})")
            if gained == 0:
                no_new += 1
                if no_new >= 3:
                    logger.info(f"[{display}] 3 empty scrolls — end of results")
                    break
            else:
                no_new = 0

    page.remove_listener("response", handle_response)
    result = intercepted[:max_ads]
    logger.info(f"[{display}] Collected {len(result)} ads")
    return result, blocked


def _save_raw(ads, slug, display, query):
    outfile = REAL_DIR / f"{slug}.json"
    payload = {
        "brand_display_name": display,
        "brand_query": query,
        "scraped_at": datetime.now(tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "ad_count": len(ads),
        "is_sample_data": False,
        "ads": ads,
    }
    with open(outfile, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False, default=str)
    return outfile


def run(rebuild_only: bool = False):
    if not rebuild_only:
        # Check which brands already have real verify data
        already_have = {}
        for query, slug, display in REQUIRED_BRANDS:
            verify_path = RAW_DIR_VERIFY / f"{slug}_verify.json"
            if verify_path.exists():
                with open(verify_path, encoding="utf-8") as f:
                    d = json.load(f)
                if d.get("ad_count", 0) >= 15 and not d.get("blocked"):
                    already_have[slug] = (verify_path, display, d["ad_count"])
                    logger.info(f"[{display}] Reusing existing verify data ({d['ad_count']} ads)")

        # Copy reused verify files into real/ dir
        for slug, (src_path, display, count) in already_have.items():
            import shutil
            dst = REAL_DIR / f"{slug}.json"
            shutil.copy(src_path, dst)
            # Update the brand_display_name in the copy
            with open(dst, encoding="utf-8") as f:
                d = json.load(f)
            d["brand_display_name"] = display
            d["is_sample_data"] = False
            with open(dst, "w", encoding="utf-8") as f:
                json.dump(d, f, indent=2, ensure_ascii=False, default=str)
            logger.info(f"[{display}] Copied verify → real/{slug}.json")

        # Brands that still need scraping
        to_scrape = [b for b in REQUIRED_BRANDS if b[1] not in already_have]
        logger.info(f"Need to scrape {len(to_scrape)} brands: {[b[2] for b in to_scrape]}")

        if to_scrape:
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
                context.route(
                    "**/*.{png,jpg,jpeg,gif,webp,svg,ico,woff,woff2,ttf,eot}",
                    lambda route: route.abort(),
                )
                page = context.new_page()

                for i, (query, slug, display) in enumerate(to_scrape):
                    try:
                        ads, blocked = _scrape_brand(page, query, slug, display, MAX_ADS)
                        if not blocked:
                            outfile = _save_raw(ads, slug, display, query)
                            logger.info(f"[{display}] Saved → {outfile.name}")
                        else:
                            # Save empty record so parser knows it was attempted
                            _save_raw([], slug, display, query)
                    except Exception as exc:
                        logger.error(f"[{display}] Error: {exc}")
                        _save_raw([], slug, display, query)

                    if i < len(to_scrape) - 1:
                        time.sleep(BRAND_DELAY)

                browser.close()

    # Build master real dataset
    logger.info("Building master real dataset...")
    all_rows = []
    summary = {}
    for f in sorted(REAL_DIR.glob("*.json")):
        rows = parse_brand_file(f, is_sample=False)
        all_rows.extend(rows)
        with open(f, encoding="utf-8") as fh:
            meta = json.load(fh)
        brand_name = meta.get("brand_display_name", f.stem)
        summary[brand_name] = {
            "file": f.name,
            "raw_count": meta.get("ad_count", 0),
            "parsed": len(rows),
        }

    df = build_dataframe(all_rows)

    DATA_DIR = ROOT / "data"
    df.to_csv(DATA_DIR / "real_ads.csv", index=False)
    df.to_json(DATA_DIR / "real_ads.json", orient="records", indent=2)

    # Print summary
    print("\n" + "="*55)
    print("  REAL SCRAPE SUMMARY")
    print("="*55)
    total = 0
    for brand, info in summary.items():
        print(f"  {brand:<25} {info['parsed']:>4} ads")
        total += info['parsed']
    print(f"  {'TOTAL':<25} {total:>4} ads")
    has_img = df["creative_url"].notna().sum()
    print(f"  Creative URLs available: {has_img}/{total} ({has_img/total*100:.0f}%)" if total else "")
    print("="*55)
    logger.info(f"Saved data/real_ads.csv ({len(df)} rows)")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--rebuild-only", action="store_true", help="Rebuild data/real_ads.csv from existing data/real/*.json")
    args = ap.parse_args()
    run(rebuild_only=args.rebuild_only)
