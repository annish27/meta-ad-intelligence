"""
tests/test_pipeline.py
───────────────────────
Smoke tests for each pipeline stage.
Tests are added as each stage is implemented.

Run:  python tests/test_pipeline.py
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


# ── Stage 1: Scaffold ──────────────────────────────────────────────────────────

def test_required_directories_exist():
    required = [
        "data/raw",
        "data/processed",
        "images",
        "scraper",
        "analysis",
        "ui",
        "output/visualizations",
        "tests/mock_data",
        "reports",
    ]
    for d in required:
        assert (ROOT / d).is_dir(), f"Missing directory: {d}"
    print("  [OK] All required directories exist")


def test_required_files_exist():
    required = [
        ".env.example",
        ".gitignore",
        "requirements.txt",
        "requirements-minimal.txt",
        "README.md",
        "scraper/config.py",
        "scraper/__init__.py",
        "analysis/__init__.py",
    ]
    for f in required:
        assert (ROOT / f).is_file(), f"Missing file: {f}"
    print("  [OK] All required scaffold files exist")


# ── Stage 2: Scraper / Parser ──────────────────────────────────────────────────

def test_config_brands():
    """Config must define all 13 brands with 3-tuple structure."""
    from scraper.config import BRANDS
    assert len(BRANDS) >= 13, f"Expected at least 13 brands, got {len(BRANDS)}"
    for entry in BRANDS:
        assert len(entry) == 3, f"Brand entry must be (query, slug, display): {entry}"
    slugs = [b[1] for b in BRANDS]
    required_slugs = [
        "kapiva", "oziva", "zandu", "dabur", "himalaya",
        "patanjali", "wow_skin_science", "muscleblaze", "healthkart", "mamaearth",
    ]
    for s in required_slugs:
        assert s in slugs, f"Required brand slug missing from config: {s}"
    print(f"  [OK] Config defines {len(BRANDS)} brands including all required ones")


def test_mock_raw_files_exist():
    """Mock raw JSON files must exist in data/raw/ after generate_mock_raw.py."""
    raw_dir = ROOT / "data" / "raw"
    json_files = list(raw_dir.glob("*.json"))
    assert len(json_files) > 0, (
        "No raw JSON files found. Run: python tests/generate_mock_raw.py"
    )
    print(f"  [OK] Found {len(json_files)} raw JSON files in data/raw/")


def test_parser_on_mock_data():
    """Parser must produce at least one valid row per brand file."""
    import json
    from scraper.parser import parse_brand_file, build_dataframe
    from scraper.config import RAW_DIR

    files = list(RAW_DIR.glob("*.json"))
    assert files, "No raw files to parse."

    all_rows = []
    for f in files:
        rows = parse_brand_file(f, is_sample=True)
        assert isinstance(rows, list), f"parse_brand_file must return a list: {f}"
        all_rows.extend(rows)

    assert len(all_rows) > 0, "Parser returned 0 rows from all raw files."

    df = build_dataframe(all_rows)
    assert not df.empty, "build_dataframe returned empty DataFrame."
    assert "ad_id" in df.columns
    assert "brand" in df.columns
    assert df["ad_id"].nunique() == len(df), "Duplicate ad_ids in dataset."
    print(f"  [OK] Parser produced {len(df)} unique ads across {df['brand'].nunique()} brands")


def test_ads_csv_exists():
    """data/ads.csv must exist and have required columns."""
    import pandas as pd
    from scraper.config import ADS_CSV_COLUMNS

    csv_path = ROOT / "data" / "ads.csv"
    assert csv_path.exists(), (
        "data/ads.csv not found. Run: python tests/generate_mock_raw.py"
    )
    df = pd.read_csv(csv_path)
    assert len(df) > 0, "data/ads.csv is empty."
    for col in ["brand", "ad_id", "ad_status", "ad_format", "is_sample_data"]:
        assert col in df.columns, f"Missing required column: {col}"
    print(f"  [OK] data/ads.csv exists with {len(df)} rows and all required columns")


# ── Runner ─────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    stages = [
        ("Stage 1: Scaffold", [
            test_required_directories_exist,
            test_required_files_exist,
        ]),
        ("Stage 2: Scraper & Parser", [
            test_config_brands,
            test_mock_raw_files_exist,
            test_parser_on_mock_data,
            test_ads_csv_exists,
        ]),
    ]

    all_passed = True
    for stage_name, tests in stages:
        print(f"\n{stage_name}")
        print("-" * 40)
        for test_fn in tests:
            try:
                test_fn()
            except AssertionError as e:
                print(f"  [FAIL] {test_fn.__name__}: {e}")
                all_passed = False
            except Exception as e:
                print(f"  [FAIL] {test_fn.__name__} (error): {e}")
                all_passed = False

    print()
    if all_passed:
        print("All tests passed.")
    else:
        print("Some tests FAILED — see above.")
        sys.exit(1)
