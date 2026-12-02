"""
tests/test_pipeline.py
───────────────────────
Smoke tests for each pipeline stage.
Tests are added as each stage is implemented.
"""

# Stage 1 — scaffold test: verify project structure exists

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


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


if __name__ == "__main__":
    test_required_directories_exist()
    test_required_files_exist()
    print("All Stage 1 scaffold tests passed.")
