"""
scraper/scraper.py
──────────────────
Meta Ad Library scraper using Playwright (headless Chromium).

HOW IT WORKS
────────────
The Meta Ad Library (facebook.com/ads/library) is a public transparency tool —
no login or API key is required to browse it. The page renders via React and
delivers ad data through background GraphQL requests, not in the initial HTML.

This scraper:
  1. Opens the Ad Library search URL for a brand in headless Chromium.
  2. Intercepts the GraphQL responses (AdLibrarySearchPaginationQuery) that
     the page sends as it loads and scrolls.
  3. Extracts the structured JSON ad data from each response.
  4. Scrolls the page to trigger more results (each scroll ~10 more ads).
  5. Stops when MAX_ADS_PER_BRAND is reached or no new ads arrive.
  6. Writes one JSON file per brand to data/raw/<brand>.json.

After scraping all brands, it calls parser.py to produce data/ads.csv.

WHAT WE DO NOT DO
─────────────────
- No login, cookies, or session tokens
- No CAPTCHA solving or bypassing
- No forging of signed request tokens
- No circumventing rate limits (configurable polite delays between actions)

The scraper reports blocked/failed brands without crashing the whole run.

USAGE
─────
    python scraper/scraper.py
    python scraper/scraper.py --brands kapiva oziva   # specific brands only
    python scraper/scraper.py --max-ads 50            # override per-brand limit
    python scraper/scraper.py --headed                # show browser window
"""

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from loguru import logger
from playwright.sync_api import sync_playwright, TimeoutError as PlaywrightTimeout

# Allow running from project root or scraper/
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scraper.config import (
    BRANDS,
    RAW_DIR,
    DATA_DIR,
    SCROLL_DELAY,
    BRAND_DELAY,
    MAX_ADS_PER_BRAND,
    BROWSER_MODE,
    SCRAPER_PROXY,
    build_search_url,
)
from scraper.parser import parse_brand_file, build_dataframe

# ── Logging setup ──────────────────────────────────────────────────────────────
logger.remove()
logger.add(sys.stderr, level="INFO", format="<green>{time:HH:mm:ss}</green> | <level>{level:<8}</level> | {message}")
logger.add(RAW_DIR.parent.parent / "logs" / "scraper.log", level="DEBUG", rotation="10 MB", retention="7 days", compression="zip")

# ── GraphQL query names to intercept ──────────────────────────────────────────
# These are the internal GraphQL operation names the Ad Library page uses
# to fetch and paginate ad results.
GRAPHQL_QUERIES = {
    "AdLibrarySearchPaginationQuery",
    "AdLibraryPagedAdCollectionQuery",
    "AdLibrarySearchResultsQuery",
}

# The GraphQL endpoint the Ad Library posts to
GRAPHQL_ENDPOINT = "https://www.facebook.com/api/graphql/"


def _is_ad_library_graphql(url: str) -> bool:
    return GRAPHQL_ENDPOINT in url


def _extract_ads_from_graphql(response_json: dict) -> list:
    """
    Navigate the GraphQL response tree to find ad nodes.
    The structure can vary — we try several known paths and fall back gracefully.
    Returns a list of raw ad dicts.
    """
    ads = []

    def _walk(node):
        if isinstance(node, dict):
            # Known keys that contain ad arrays
            for key in ("ads", "ad_cards", "results", "edges", "nodes"):
                if key in node and isinstance(node[key], list):
                    for item in node[key]:
                        # An item is an ad if it has adArchiveID
                        if isinstance(item, dict) and (
                            "adArchiveID" in item or "ad_archive_id" in item
                        ):
                            ads.append(item)
                        elif isinstance(item, dict):
                            _walk(item)
            # Also walk all dict values
            for v in node.values():
                if isinstance(v, (dict, list)):
                    _walk(v)
        elif isinstance(node, list):
            for item in node:
                _walk(item)

    _walk(response_json)
    return ads


def _extract_ads_from_page_data(page_text: str) -> list:
    """
    The Ad Library embeds the first batch of results (up to ~30 ads) as
    JSON inside the initial page HTML before any scrolling. This function
    extracts that embedded batch as a fallback / first-load supplement.
    Returns a list of raw ad dicts.
    """
    import re
    ads = []
    # Look for the __bbox patterns that Facebook uses to embed data
    patterns = [
        r'"adArchiveID"\s*:\s*"(\d+)"',
    ]
    for pat in patterns:
        ids_found = re.findall(pat, page_text)
        if ids_found:
            logger.debug(f"Found {len(ids_found)} ad IDs in page HTML (embedded batch).")
            # We only get IDs from HTML; full data comes from GraphQL intercepts
            break
    return ads  # Return empty — full data comes from GraphQL intercepts


def scrape_brand(
    page,
    brand_query: str,
    brand_slug: str,
    brand_display: str,
    max_ads: int,
) -> list:
    """
    Scrape one brand from the Meta Ad Library.

    Args:
        page: Playwright Page object (already open)
        brand_query: Search string (e.g. "Kapiva")
        brand_slug: File-safe name (e.g. "kapiva")
        brand_display: Display name (e.g. "Kapiva")
        max_ads: Maximum ads to collect

    Returns:
        List of raw ad dicts intercepted from GraphQL responses.
    """
    url = build_search_url(brand_query)
    logger.info(f"[{brand_display}] Scraping: {url}")

    intercepted_ads = []
    seen_ids = set()

    def handle_response(response):
        """Intercept GraphQL responses and extract ad data."""
        if not _is_ad_library_graphql(response.url):
            return
        try:
            body = response.json()
            new_ads = _extract_ads_from_graphql(body)
            for ad in new_ads:
                ad_id = str(ad.get("adArchiveID") or ad.get("ad_archive_id") or "")
                if ad_id and ad_id not in seen_ids:
                    seen_ids.add(ad_id)
                    intercepted_ads.append(ad)
        except Exception as exc:
            logger.debug(f"[{brand_display}] Could not parse GraphQL response: {exc}")

    page.on("response", handle_response)

    # Navigate to the search page
    try:
        page.goto(url, wait_until="domcontentloaded", timeout=30_000)
    except PlaywrightTimeout:
        logger.warning(f"[{brand_display}] Page load timed out — continuing with partial data.")
    except Exception as exc:
        logger.error(f"[{brand_display}] Navigation failed: {exc}")
        page.remove_listener("response", handle_response)
        return []

    # Detect if we hit a login wall (means we're blocked)
    page_title = page.title()
    if "log in" in page_title.lower() or "login" in page_title.lower():
        logger.warning(f"[{brand_display}] Login page detected — scraper may be blocked.")
        page.remove_listener("response", handle_response)
        return []

    # Wait for initial results to paint
    logger.debug(f"[{brand_display}] Waiting for initial results...")
    try:
        # Wait for at least one ad card to appear in the DOM
        page.wait_for_selector(
            '[data-testid="ad_library_preview_card"], div[class*="x1yztbdb"]',
            timeout=15_000,
        )
    except PlaywrightTimeout:
        logger.warning(f"[{brand_display}] No ad cards found within 15s — may be 0 results.")

    # Give the page a moment to fire its initial GraphQL requests
    time.sleep(2)
    logger.info(f"[{brand_display}] Got {len(intercepted_ads)} ads after page load.")

    # ── Scroll to load more ads ────────────────────────────────────────────────
    scroll_attempts = 0
    max_scroll_attempts = max(10, max_ads // 10 + 5)  # generous upper bound
    no_new_ads_streak = 0

    while len(intercepted_ads) < max_ads and scroll_attempts < max_scroll_attempts:
        prev_count = len(intercepted_ads)

        # Scroll to the bottom of the page
        page.evaluate("window.scrollTo(0, document.body.scrollHeight)")
        time.sleep(SCROLL_DELAY)

        new_count = len(intercepted_ads)
        gained = new_count - prev_count
        scroll_attempts += 1

        logger.debug(
            f"[{brand_display}] Scroll {scroll_attempts}: "
            f"+{gained} ads (total {new_count}/{max_ads})"
        )

        if gained == 0:
            no_new_ads_streak += 1
            if no_new_ads_streak >= 3:
                logger.info(
                    f"[{brand_display}] No new ads after 3 consecutive scrolls — "
                    f"end of results or stalled."
                )
                break
        else:
            no_new_ads_streak = 0

    page.remove_listener("response", handle_response)

    # Cap to max_ads
    result = intercepted_ads[:max_ads]
    logger.info(f"[{brand_display}] Collected {len(result)} ads.")
    return result


def save_brand_raw(ads: list, brand_slug: str, brand_display: str, brand_query: str) -> Path:
    """Save raw ads to data/raw/<brand>.json and return the path."""
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    outfile = RAW_DIR / f"{brand_slug}.json"
    payload = {
        "brand_display_name": brand_display,
        "brand_query": brand_query,
        "scraped_at": datetime.now(tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "ad_count": len(ads),
        "ads": ads,
    }
    with open(outfile, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    logger.info(f"[{brand_display}] Saved raw data → {outfile}")
    return outfile


def run_scraper(brand_filter: list = None, max_ads: int = None):
    """
    Main scraper entry point.

    Args:
        brand_filter: Optional list of brand slugs to scrape (e.g. ["kapiva", "oziva"]).
                      If None, all brands in config are scraped.
        max_ads: Override MAX_ADS_PER_BRAND for this run.
    """
    target_brands = BRANDS
    if brand_filter:
        slugs = set(s.lower() for s in brand_filter)
        target_brands = [b for b in BRANDS if b[1].lower() in slugs]
        if not target_brands:
            logger.error(f"No matching brands found for filter: {brand_filter}")
            sys.exit(1)

    limit = max_ads or MAX_ADS_PER_BRAND
    logger.info(f"Starting scrape: {len(target_brands)} brands, up to {limit} ads each.")

    # Create log directory
    log_dir = Path(__file__).resolve().parent.parent / "logs"
    log_dir.mkdir(exist_ok=True)

    scraped_summary = {}  # brand_slug → ad_count

    launch_kwargs = {"headless": BROWSER_MODE == "headless"}
    if SCRAPER_PROXY:
        launch_kwargs["proxy"] = {"server": SCRAPER_PROXY}
        logger.info(f"Using proxy: {SCRAPER_PROXY[:30]}...")

    with sync_playwright() as pw:
        browser = pw.chromium.launch(**launch_kwargs)
        context = browser.new_context(
            viewport={"width": 1280, "height": 900},
            user_agent=(
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 (KHTML, like Gecko) "
                "Chrome/124.0.0.0 Safari/537.36"
            ),
            locale="en-US",
        )
        # Block images and fonts to save bandwidth — ad data comes from JSON, not media
        context.route(
            "**/*.{png,jpg,jpeg,gif,webp,svg,ico,woff,woff2,ttf,eot}",
            lambda route: route.abort(),
        )

        page = context.new_page()

        for i, (query, slug, display) in enumerate(target_brands):
            logger.info(f"─── Brand {i+1}/{len(target_brands)}: {display} ───")
            try:
                ads = scrape_brand(page, query, slug, display, limit)
                save_brand_raw(ads, slug, display, query)
                scraped_summary[slug] = len(ads)
            except Exception as exc:
                logger.error(f"[{display}] Unexpected error: {exc}")
                scraped_summary[slug] = 0

            # Polite delay between brands (except after the last one)
            if i < len(target_brands) - 1:
                logger.debug(f"Waiting {BRAND_DELAY}s before next brand...")
                time.sleep(BRAND_DELAY)

        browser.close()

    # ── Summary ────────────────────────────────────────────────────────────────
    logger.info("═" * 50)
    logger.info("SCRAPE COMPLETE")
    total_ads = sum(scraped_summary.values())
    for slug, count in scraped_summary.items():
        status = "✓" if count > 0 else "✗ (0 ads)"
        logger.info(f"  {status}  {slug:<25} {count} ads")
    logger.info(f"  Total: {total_ads} ads from {len(scraped_summary)} brands")
    logger.info("═" * 50)

    if total_ads == 0:
        logger.warning(
            "No ads were collected. Possible reasons:\n"
            "  • Running from a datacentre IP (Meta may limit results)\n"
            "  • GraphQL schema changed — update parser.py\n"
            "  • Network connectivity issue\n"
            "The pipeline will use existing data/raw/ files if any exist."
        )

    # ── Build dataset ─────────────────────────────────────────────────────────
    logger.info("Building dataset from raw files...")
    raw_files = list(RAW_DIR.glob("*.json"))
    if not raw_files:
        logger.error(f"No raw files in {RAW_DIR}. Cannot build dataset.")
        return

    all_rows = []
    for f in raw_files:
        all_rows.extend(parse_brand_file(f))

    df = build_dataframe(all_rows)
    if df.empty:
        logger.warning("Dataset is empty after parsing. Check raw JSON files.")
        return

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = DATA_DIR / "ads.csv"
    json_path = DATA_DIR / "ads.json"
    df.to_csv(csv_path, index=False)
    df.to_json(json_path, orient="records", indent=2)
    logger.info(f"Dataset saved: {csv_path} ({len(df)} rows)")
    logger.info(f"Dataset saved: {json_path}")


# ── CLI ────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Meta Ad Library Scraper — collects ads for Indian health/wellness brands."
    )
    parser.add_argument(
        "--brands",
        nargs="+",
        metavar="SLUG",
        help="Brand slugs to scrape (e.g. kapiva oziva). Default: all brands.",
    )
    parser.add_argument(
        "--max-ads",
        type=int,
        default=None,
        metavar="N",
        help=f"Max ads per brand (default: {MAX_ADS_PER_BRAND} from config/.env).",
    )
    parser.add_argument(
        "--headed",
        action="store_true",
        help="Show browser window (useful for debugging).",
    )
    args = parser.parse_args()

    if args.headed:
        import os
        os.environ["BROWSER_MODE"] = "headed"
        # Re-import config to pick up the override
        from scraper import config as _cfg
        _cfg.BROWSER_MODE = "headed"

    run_scraper(brand_filter=args.brands, max_ads=args.max_ads)
