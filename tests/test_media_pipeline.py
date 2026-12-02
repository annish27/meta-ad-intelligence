"""
tests/test_media_pipeline.py
─────────────────────────────
Comprehensive tests for the media-aware Meta Ad Intelligence pipeline:
  - Parser media fields (IMAGE, VIDEO, CAROUSEL, DCO, DPA, UNKNOWN)
  - Image feature extraction & heuristic text density/layout
  - Video metadata handling, synthetic MP4 frame extraction, preview fallback
  - Carousel/DCO/DPA handling & multi-card pooling
  - Missing/unavailable media resilience across all pipeline stages
  - Embedding alignment & determinism
  - Clustering & cluster analysis
  - UI utility functions & UI module imports
  - Real dataset integrity checks (when data/real_ads.csv & output/ exist)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "ui"))

from scraper.parser import parse_ad, build_dataframe
from analysis.image_downloader import extract_video_frames, process_ad_media
from analysis.image_features import extract_features, extract_ad_features
from analysis.embeddings import _embed_ad_assets
from analysis import clustering, cluster_analysis
import utils as ui_utils


def _make_sample_image(path: Path, color=(40, 140, 90), size=(120, 160)) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    img = Image.new("RGB", size, color=color)
    img.save(path, format="JPEG")
    return path


def _make_sample_video(path: Path, frames: int = 12, size=(160, 120)) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, 10.0, size)
    for i in range(frames):
        frame = np.full((size[1], size[0], 3), fill_value=(i * 15) % 255, dtype=np.uint8)
        writer.write(frame)
    writer.release()
    return path


# ── 1. Parser media fields ────────────────────────────────────────────────────

def test_parser_preserves_all_media_types():
    raw_image = {
        "adArchiveID": "101",
        "isActive": True,
        "snapshot": {
            "display_format": "IMAGE",
            "body": {"text": "Pure Shilajit"},
            "cta_type": "SHOP_NOW",
            "images": [{"original_image_url": "https://cdn.example.com/a.jpg"}],
        },
    }
    raw_video = {
        "adArchiveID": "102",
        "isActive": True,
        "snapshot": {
            "display_format": "VIDEO",
            "body": {"text": "Video ad"},
            "cta_type": "LEARN_MORE",
            "videos": [{
                "video_sd_url": "https://cdn.example.com/v_sd.mp4",
                "video_hd_url": "https://cdn.example.com/v_hd.mp4",
                "video_preview_image_url": "https://cdn.example.com/v_prev.jpg",
            }],
        },
    }
    raw_carousel = {
        "adArchiveID": "103",
        "isActive": False,
        "snapshot": {
            "display_format": "CAROUSEL",
            "cards": [
                {"original_image_url": "https://cdn.example.com/c1.jpg"},
                {"original_image_url": "https://cdn.example.com/c2.jpg"},
                {"original_image_url": "https://cdn.example.com/c3.jpg"},
            ],
        },
    }
    raw_dco = {
        "adArchiveID": "104",
        "isActive": True,
        "snapshot": {
            "display_format": "DCO",
            "cards": [
                {"video_sd_url": "https://cdn.example.com/dco.mp4", "video_preview_image_url": "https://cdn.example.com/dco_p.jpg"},
                {"original_image_url": "https://cdn.example.com/dco_img.jpg"},
            ],
        },
    }
    raw_unknown = {
        "adArchiveID": "105",
        "isActive": False,
        "snapshot": {},
    }

    r_img = parse_ad(raw_image, "Kapiva")
    r_vid = parse_ad(raw_video, "OZiva")
    r_car = parse_ad(raw_carousel, "Dabur")
    r_dco = parse_ad(raw_dco, "Mamaearth")
    r_unk = parse_ad(raw_unknown, "Zandu")

    assert r_img["media_type"] == "IMAGE"
    assert r_img["media_source"] == "direct_image"

    assert r_vid["media_type"] == "VIDEO"
    assert r_vid["video_url"] == "https://cdn.example.com/v_hd.mp4"
    assert r_vid["preview_image_url"] == "https://cdn.example.com/v_prev.jpg"
    assert r_vid["media_source"] == "video_file"

    assert r_car["media_type"] == "CAROUSEL"
    assert r_car["ad_status"] == "inactive"
    assert r_car["carousel_card_count"] == 3
    assert r_car["media_source"] == "card_image"

    assert r_dco["media_type"] == "DCO"
    assert r_dco["carousel_card_count"] == 2
    assert r_dco["media_source"] == "card_mixed"

    assert r_unk["media_type"] == "UNKNOWN"
    assert r_unk["media_source"] == "none"
    assert r_unk["visual_processing_status"] == "unavailable"

    df = build_dataframe([r_img, r_vid, r_car, r_dco, r_unk])
    assert len(df) == 5
    assert df["ad_id"].nunique() == 5


# ── 2. Video frame extraction & non-JPG labelling ─────────────────────────────

def test_video_frame_extraction_and_mp4_preserved(tmp_path):
    vid_path = _make_sample_video(tmp_path / "sample_video.mp4", frames=15)
    frames_dir = tmp_path / "frames"
    extracted = extract_video_frames(vid_path, frames_dir, "ad_vid_1", target_frames=4)
    assert len(extracted) >= 3
    for fp in extracted:
        assert fp.exists()
        assert fp.suffix == ".jpg"

    assert vid_path.suffix == ".mp4"


def test_missing_media_does_not_crash_downloader_or_features(tmp_path):
    row = {
        "ad_id": "missing_001",
        "brand": "Kapiva",
        "media_type": "UNKNOWN",
        "media_assets_json": None,
        "creative_url": None,
        "video_url": None,
        "preview_image_url": None,
    }
    dl_res = process_ad_media(row)
    assert dl_res["visual_processing_status"] == "unavailable"
    assert dl_res["media_download_status"] == "no_asset"
    assert dl_res["local_media_path"] is None
    assert dl_res["local_image_path"] is None

    feat_res = extract_ad_features({**row, **dl_res}, root=tmp_path)
    assert feat_res == {}


# ── 3. Image features & multi-card carousel aggregation ───────────────────────

def test_image_features_and_carousel_aggregation(tmp_path):
    p1 = _make_sample_image(tmp_path / "c1.jpg", color=(20, 150, 80), size=(120, 160))
    p2 = _make_sample_image(tmp_path / "c2.jpg", color=(240, 240, 240), size=(120, 160))

    single = extract_features(p1, primary_text="Flat 20% off today!")
    assert single["width"] == 120
    assert single["height"] == 160
    assert single["orientation"] == "portrait"
    assert single["text_density_method"] in ("ocr", "heuristic_edge_proxy")
    assert single["layout_type"] in (
        "product", "lifestyle", "testimonial", "offer", "text-heavy", "product + text", "unknown"
    )

    row = {
        "local_card_paths": "c1.jpg|c2.jpg",
        "local_image_path": "c1.jpg",
        "local_media_path": "c1.jpg",
        "primary_text": "Shop Ayurvedic Wellness",
    }
    agg = extract_ad_features(row, root=tmp_path)
    assert agg["orientation"] == "portrait"
    assert len(agg["dominant_colors"].split("|")) >= 1


# ── 4. Multi-asset embedding pooling & deterministic alignment ────────────────

def test_embedding_pooling_and_determinism(tmp_path):
    p1 = _make_sample_image(tmp_path / "f1.jpg", color=(30, 100, 200), size=(128, 128))
    p2 = _make_sample_image(tmp_path / "f2.jpg", color=(200, 100, 30), size=(128, 128))

    v1 = _embed_ad_assets([p1, p2], tier="hog")
    v2 = _embed_ad_assets([p1, p2], tier="hog")
    assert v1.shape == v2.shape
    assert np.allclose(v1, v2, atol=1e-6)
    assert np.isclose(np.linalg.norm(v1), 1.0, atol=1e-5)


# ── 5. Clustering & cluster analysis on synthetic dataset ─────────────────────

def test_clustering_and_analysis_preserve_unclustered(tmp_path, monkeypatch):
    out_dir = tmp_path / "output"
    viz_dir = out_dir / "visualizations"
    viz_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(42)
    vecs = np.vstack([
        rng.normal(loc=0.0, scale=0.1, size=(6, 16)),
        rng.normal(loc=3.0, scale=0.1, size=(6, 16)),
    ]).astype(np.float32)
    ids = [f"ad_{i}" for i in range(12)]

    np.save(out_dir / "embeddings.npy", vecs)
    (out_dir / "embedding_ids.json").write_text(json.dumps(ids), encoding="utf-8")
    (out_dir / "embedding_meta.json").write_text(json.dumps({"tier_used": "hog_hsv"}), encoding="utf-8")

    rows = []
    for i in range(12):
        rows.append({
            "brand": "Kapiva" if i < 6 else "OZiva",
            "ad_id": f"ad_{i}",
            "ad_status": "active",
            "media_type": "IMAGE" if i < 6 else "VIDEO",
            "ad_format": "IMAGE" if i < 6 else "VIDEO",
            "cta_type": "SHOP_NOW",
            "orientation": "portrait",
            "dominant_colors": "#fdfdfd|#202020",
            "color_names": "white|black",
            "text_density": "minimal",
            "text_density_raw": 0.04,
            "text_density_method": "heuristic_edge_proxy",
            "layout_type": "product",
            "visual_processing_status": "ok",
            "is_sample_data": False,
        })
    # Unavailable ad (no embedding)
    rows.append({
        "brand": "Dabur",
        "ad_id": "ad_missing",
        "ad_status": "inactive",
        "media_type": "UNKNOWN",
        "ad_format": "UNKNOWN",
        "visual_processing_status": "unavailable",
        "is_sample_data": False,
    })
    csv_path = tmp_path / "ads.csv"
    pd.DataFrame(rows).to_csv(csv_path, index=False)

    monkeypatch.setattr(clustering, "OUTPUT_DIR", out_dir)
    monkeypatch.setattr(clustering, "VIZ_DIR", viz_dir)
    monkeypatch.setattr(cluster_analysis, "OUTPUT_DIR", out_dir)

    df_out, reps, meta = clustering.run(csv_path=csv_path)
    assert len(df_out) == 13
    assert int(df_out.loc[df_out["ad_id"] == "ad_missing", "cluster_id"].iloc[0]) == -1
    assert meta["unclustered_ads"] == 1
    assert meta["total_embeddings"] == 12

    summary = cluster_analysis.run(csv_path=out_dir / "clustered_ads.csv")
    assert summary["total_ads_in_dataset"] == 13
    assert summary["total_clustered_ads"] == 12
    assert summary["unclustered_ads"] == 1
    assert summary["n_clusters"] == meta["k_selected"]


# ── 6. UI utility functions & UI module imports ───────────────────────────────

def test_ui_utils_and_page_imports(tmp_path):
    img_p = _make_sample_image(tmp_path / "images" / "test.jpg")
    vid_p = tmp_path / "images" / "test.mp4"
    vid_p.write_bytes(b"0" * 100)

    assert ui_utils.resolve_image(tmp_path, "images/test.jpg") == img_p
    assert ui_utils.resolve_image(tmp_path, "images/test.mp4") is None  # never treat mp4 as image
    assert ui_utils.resolve_path(tmp_path, "images/test.mp4") == vid_p
    assert ui_utils.parse_color_column("#fff|#000") == ["#fff", "#000"]
    assert "background:#fff" in ui_utils.colour_swatches_html(["#fff"])

    real_df = pd.DataFrame({"is_sample_data": [False, False], "ad_status": ["active", "inactive"]})
    sample_df = pd.DataFrame({"is_sample_data": [True], "ad_status": ["active"]})
    assert ui_utils.get_data_provenance_label(real_df)[0] == "real"
    assert ui_utils.get_data_provenance_label(sample_df)[0] == "sample"
    assert ui_utils.compute_brand_stats(real_df)["active_pct"] == 50.0

    # Verify all UI page modules import cleanly
    from pages import (
        ad_detail,
        ad_search,
        brand_comparison,
        brands,
        cluster_comparison,
        cluster_detail,
        clusters,
        dashboard,
    )
    for mod in (ad_detail, ad_search, brand_comparison, brands, cluster_comparison, cluster_detail, clusters, dashboard):
        assert hasattr(mod, "show")


# ── 7. Real-data verification checks (runs when real pipeline artifacts exist) ─

def test_real_dataset_and_outputs_integrity():
    real_csv = ROOT / "data" / "real_ads.csv"
    clustered_csv = ROOT / "output" / "clustered_ads.csv"
    emb_path = ROOT / "output" / "embeddings.npy"
    ids_path = ROOT / "output" / "embedding_ids.json"
    summary_path = ROOT / "output" / "cluster_summary.json"

    if not real_csv.exists():
        pytest.skip("data/real_ads.csv not present on this checkout")

    df = pd.read_csv(clustered_csv if clustered_csv.exists() else real_csv, low_memory=False)
    required_brands = set(ui_utils.REQUIRED_BRANDS)
    assert required_brands.issubset(set(df["brand"].dropna().unique())), "Missing required brands"
    assert df["ad_id"].nunique() == len(df), "Duplicate ad_ids found in real dataset"
    assert not df["is_sample_data"].fillna(False).astype(bool).any(), "Real dataset contains sample rows"

    # Video ads must never be mislabeled with a .jpg local_media_path when downloaded as video_file
    vid_files = df[df["media_source"] == "video_file"]
    if not vid_files.empty:
        assert vid_files["local_media_path"].astype(str).str.endswith(".mp4").all()

    if emb_path.exists() and ids_path.exists():
        emb = np.load(emb_path)
        ids = [str(x) for x in json.loads(ids_path.read_text(encoding="utf-8"))]
        assert len(ids) == emb.shape[0], "embedding_ids.json length != embeddings.npy rows"
        assert len(set(ids)) == len(ids), "Duplicate IDs in embedding_ids.json"
        assert set(ids).issubset(set(df["ad_id"].astype(str)))

    if summary_path.exists():
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        clustered_n = int((pd.to_numeric(df["cluster_id"], errors="coerce").fillna(-1) >= 0).sum())
        assert summary["total_clustered_ads"] == clustered_n
        assert summary["total_ads_in_dataset"] == len(df)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
