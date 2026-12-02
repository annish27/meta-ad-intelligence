"""
tests/generate_mock_raw.py
──────────────────────────
Generates data/raw/<brand>.json files from the mock CSV dataset.

Run this to populate the pipeline with clearly-labelled sample data
so every downstream stage (image_features, clustering, UI) can be
tested without needing a real scrape.

Usage:
    python tests/generate_mock_raw.py

This NEVER presents mock data as real scraped ads — every row has
is_sample_data=True and a MOCK_ prefix on the ad_id.
"""

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scraper.config import RAW_DIR, DATA_DIR, ADS_CSV_COLUMNS

MOCK_CSV = ROOT / "tests" / "mock_data" / "sample_ads.csv"


def run():
    if not MOCK_CSV.exists():
        print(f"ERROR: {MOCK_CSV} not found.")
        sys.exit(1)

    df = pd.read_csv(MOCK_CSV)
    print(f"Loaded {len(df)} mock ads from {MOCK_CSV.name}")

    # Ensure required directories exist
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    # Write one raw JSON per brand (mirrors the scraper output format)
    for brand, group in df.groupby("brand"):
        slug = brand.lower().replace(" ", "_").replace(".", "")
        ads_list = group.to_dict(orient="records")

        # Convert to the raw format the parser expects
        raw_ads = []
        for row in ads_list:
            raw_ads.append({
                "adArchiveID": str(row.get("ad_id", "")),
                "isActive": str(row.get("ad_status", "")).lower() == "active",
                "startDate": None,
                "endDate": None,
                "pageName": row.get("page_name"),
                "pageID": row.get("page_id"),
                "publisher_platforms": str(row.get("platforms", "")).split("|") if row.get("platforms") else [],
                "snapshot": {
                    "body": {"text": row.get("primary_text", "")},
                    "cta_type": row.get("cta_type"),
                    "link_url": row.get("landing_page_url"),
                    "images": [{"original_image_url": row.get("creative_url")}]
                    if row.get("creative_url") else [],
                    "videos": [],
                    "cards": [],
                },
                "_mock": True,
            })

        payload = {
            "brand_display_name": brand,
            "brand_query": brand,
            "scraped_at": datetime.now(tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "ad_count": len(raw_ads),
            "is_sample_data": True,
            "ads": raw_ads,
        }

        outfile = RAW_DIR / f"{slug}.json"
        with open(outfile, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, ensure_ascii=False)
        print(f"  Wrote {outfile.name}  ({len(raw_ads)} ads)")

    # Also copy mock CSV directly to data/ads.csv for immediate use
    for col in ADS_CSV_COLUMNS:
        if col not in df.columns:
            df[col] = None
    df = df[ADS_CSV_COLUMNS]
    df.to_csv(DATA_DIR / "ads.csv", index=False)
    df.to_json(DATA_DIR / "ads.json", orient="records", indent=2)
    print(f"\nWrote data/ads.csv and data/ads.json ({len(df)} rows)")
    print("\n⚠️  This is SAMPLE DATA for pipeline testing only.")
    print("   Run python scraper/scraper.py to collect real ads.")


if __name__ == "__main__":
    run()
