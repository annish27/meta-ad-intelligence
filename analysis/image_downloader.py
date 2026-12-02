"""
analysis/image_downloader.py
─────────────────────────────
Media-aware creative downloader and frame/card extractor.

Reads:  data/real_ads.csv (or data/ads.csv as fallback)
Writes:
  - IMAGE:    images/<brand_slug>/<ad_id>.jpg
  - VIDEO:    images/<brand_slug>/<ad_id>.mp4  +  images/<brand_slug>/frames/<ad_id>_frame_0..3.jpg
              (fallback if video unavailable: images/<brand_slug>/<ad_id>_preview.jpg)
  - CAROUSEL / DCO / DPA:
              images/<brand_slug>/cards/<ad_id>_card_<i>.jpg (or .mp4 + frames)
  - Updates CSV with:
      local_media_path, local_image_path, local_frame_paths, local_card_paths,
      media_source, media_download_status, frame_count, visual_processing_status

Design rules:
- Never renames a video file as .jpg.
- Never fabricates missing media; marks unavailable ads clearly.
- Resumable: skips already-downloaded files on disk.
- Thread-safe per-ad filenames (no duplicate downloads).

Usage:
    python analysis/image_downloader.py
"""

from __future__ import annotations

import json
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from io import BytesIO
from pathlib import Path
from typing import Optional

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import cv2
import numpy as np
import pandas as pd
import requests
from PIL import Image
from loguru import logger
from tqdm import tqdm

logger.remove()
logger.add(
    sys.stderr,
    level="INFO",
    format="<green>{time:HH:mm:ss}</green> | <level>{level:<8}</level> | {message}",
)

IMAGES_DIR = ROOT / "images"
DATA_DIR = ROOT / "data"

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/124.0.0.0 Safari/537.36"
    ),
    "Accept": "*/*",
    "Referer": "https://www.facebook.com/",
}

IMAGE_TIMEOUT = 15
VIDEO_TIMEOUT = 30
MAX_IMAGE_BYTES = 15 * 1024 * 1024   # 15 MB guard
MAX_VIDEO_BYTES = 25 * 1024 * 1024   # 25 MB guard
DEFAULT_VIDEO_FRAMES = 4
CARD_VIDEO_FRAMES = 3


def _brand_slug(brand_name: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", str(brand_name).lower()).strip("_")
    return slug or "unknown"


def _safe_id(ad_id: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9_-]+", "_", str(ad_id)).strip("_")
    return cleaned or "unknown"


def _image_path(brand: str, ad_id: str) -> Path:
    return IMAGES_DIR / _brand_slug(brand) / f"{_safe_id(ad_id)}.jpg"


def _rel_path(path: Path) -> str:
    return path.relative_to(ROOT).as_posix()


def _is_valid_image_file(path: Path) -> bool:
    if not path.exists() or path.stat().st_size < 500:
        return False
    try:
        with Image.open(path) as img:
            img.verify()
        return True
    except Exception:
        return False


def _is_valid_video_file(path: Path) -> bool:
    if not path.exists() or path.stat().st_size < 5000:
        return False
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            return False
        ok, frame = cap.read()
        return bool(ok and frame is not None and frame.size > 0)
    finally:
        cap.release()


def _download_image(url: str, dest: Path) -> bool:
    """Download one image URL to dest as RGB JPEG. Returns True on success."""
    if _is_valid_image_file(dest):
        return True
    try:
        resp = requests.get(url, headers=HEADERS, timeout=IMAGE_TIMEOUT, stream=True)
        if resp.status_code in (403, 404, 410):
            logger.debug(f"HTTP {resp.status_code} for image: {url[:80]}")
            return False
        if resp.status_code != 200:
            logger.debug(f"HTTP {resp.status_code}: {url[:80]}")
            return False

        chunks = []
        total = 0
        for chunk in resp.iter_content(chunk_size=16384):
            if not chunk:
                continue
            chunks.append(chunk)
            total += len(chunk)
            if total > MAX_IMAGE_BYTES:
                logger.warning(f"Image exceeds {MAX_IMAGE_BYTES // (1024*1024)} MB limit: {url[:80]}")
                return False

        content = b"".join(chunks)
        try:
            with Image.open(BytesIO(content)) as img:
                img.verify()
        except Exception:
            logger.debug(f"Downloaded bytes not a valid image: {url[:80]}")
            return False

        with Image.open(BytesIO(content)) as img:
            rgb = img.convert("RGB")
            dest.parent.mkdir(parents=True, exist_ok=True)
            rgb.save(dest, format="JPEG", quality=90)
        return True
    except requests.exceptions.Timeout:
        logger.debug(f"Timeout downloading image: {url[:80]}")
        return False
    except Exception as exc:
        logger.debug(f"Image download error ({exc}): {url[:80]}")
        return False


def _download_video(url_candidates: list[str], dest: Path) -> bool:
    """
    Download video from the first working candidate URL (prefers SD URL first
    for bandwidth efficiency, falls back to HD). Never saves HTML/invalid payloads.
    """
    if _is_valid_video_file(dest):
        return True

    seen = set()
    urls = []
    for u in url_candidates:
        if u and isinstance(u, str):
            u = u.strip()
            if u and u not in seen:
                seen.add(u)
                urls.append(u)

    for url in urls:
        tmp_dest = dest.with_suffix(".mp4.tmp")
        try:
            resp = requests.get(url, headers=HEADERS, timeout=VIDEO_TIMEOUT, stream=True)
            if resp.status_code != 200:
                logger.debug(f"Video HTTP {resp.status_code}: {url[:80]}")
                continue

            ctype = (resp.headers.get("content-type") or "").lower()
            if ctype and ("text/html" in ctype or "application/json" in ctype):
                logger.debug(f"Video URL returned non-media content-type ({ctype}): {url[:80]}")
                continue

            clen = resp.headers.get("content-length")
            if clen and clen.isdigit() and int(clen) > MAX_VIDEO_BYTES:
                logger.debug(f"Video exceeds size limit ({int(clen)/1e6:.1f} MB): {url[:80]}")
                continue

            dest.parent.mkdir(parents=True, exist_ok=True)
            total = 0
            aborted = False
            with open(tmp_dest, "wb") as fh:
                for chunk in resp.iter_content(chunk_size=65536):
                    if not chunk:
                        continue
                    total += len(chunk)
                    if total > MAX_VIDEO_BYTES:
                        aborted = True
                        break
                    fh.write(chunk)

            if aborted or total < 5000:
                tmp_dest.unlink(missing_ok=True)
                continue

            if _is_valid_video_file(tmp_dest):
                if dest.exists():
                    dest.unlink(missing_ok=True)
                tmp_dest.replace(dest)
                return True

            tmp_dest.unlink(missing_ok=True)
        except Exception as exc:
            logger.debug(f"Video download error ({exc}): {url[:80]}")
            tmp_dest.unlink(missing_ok=True)

    return False


def extract_video_frames(
    video_path: Path,
    frames_dir: Path,
    prefix: str,
    target_frames: int = DEFAULT_VIDEO_FRAMES,
) -> list[Path]:
    """
    Extract evenly spaced representative frames (e.g. 10%..90%) from a local video file.
    Reuses existing valid frame files if already extracted.
    """
    existing = sorted(frames_dir.glob(f"{prefix}_frame_*.jpg"))
    valid_existing = [p for p in existing if _is_valid_image_file(p)]
    if len(valid_existing) >= min(target_frames, 3):
        return valid_existing[:target_frames]

    if not video_path.exists():
        return []

    frames_dir.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(video_path))
    saved_paths: list[Path] = []
    try:
        if not cap.isOpened():
            return []

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if total_frames >= target_frames:
            indices = np.linspace(
                max(0, int(total_frames * 0.08)),
                max(0, int(total_frames * 0.92)),
                num=target_frames,
                dtype=int,
            ).tolist()
            # Deduplicate preserving order
            indices = list(dict.fromkeys(indices))
        elif total_frames > 0:
            indices = list(range(total_frames))
        else:
            # Unknown frame count: read sequentially and sample
            raw_frames = []
            while len(raw_frames) < 120:
                ok, frm = cap.read()
                if not ok or frm is None:
                    break
                raw_frames.append(frm)
            if not raw_frames:
                return []
            picks = np.linspace(0, len(raw_frames) - 1, num=min(target_frames, len(raw_frames)), dtype=int)
            for out_idx, src_idx in enumerate(dict.fromkeys(picks.tolist())):
                rgb = cv2.cvtColor(raw_frames[src_idx], cv2.COLOR_BGR2RGB)
                out_path = frames_dir / f"{prefix}_frame_{out_idx}.jpg"
                Image.fromarray(rgb).save(out_path, format="JPEG", quality=90)
                saved_paths.append(out_path)
            return saved_paths

        for out_idx, frame_idx in enumerate(indices):
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_idx))
            ok, frm = cap.read()
            if not ok or frm is None or frm.size == 0:
                continue
            rgb = cv2.cvtColor(frm, cv2.COLOR_BGR2RGB)
            out_path = frames_dir / f"{prefix}_frame_{out_idx}.jpg"
            Image.fromarray(rgb).save(out_path, format="JPEG", quality=90)
            saved_paths.append(out_path)
    finally:
        cap.release()

    return saved_paths


def _parse_media_assets(row: dict) -> list[dict]:
    raw_json = row.get("media_assets_json")
    if raw_json and not pd.isna(raw_json) and str(raw_json).strip():
        try:
            parsed = json.loads(str(raw_json))
            if isinstance(parsed, list):
                return parsed
        except Exception:
            pass

    # Fallback synthesis from flat columns (e.g. legacy CSV or mock data)
    assets = []
    media_type = str(row.get("media_type") or row.get("ad_format") or "").upper()
    v_url = row.get("video_url")
    p_url = row.get("preview_image_url")
    c_url = row.get("creative_url")

    def _clean(v):
        if v is None or pd.isna(v):
            return None
        s = str(v).strip()
        return s if s and s.lower() != "nan" else None

    v_url = _clean(v_url)
    p_url = _clean(p_url)
    c_url = _clean(c_url)

    if media_type == "VIDEO" or v_url or p_url:
        assets.append({
            "kind": "video",
            "video_sd_url": v_url,
            "video_hd_url": v_url,
            "preview_url": p_url or c_url,
        })
    elif c_url:
        assets.append({"kind": "image", "image_url": c_url})
    return assets


def process_ad_media(row: dict) -> dict:
    """
    Download and extract usable visual media for a single ad row.
    Returns dict of updated media columns.
    """
    ad_id = _safe_id(str(row.get("ad_id", "unknown")))
    brand_slug = _brand_slug(str(row.get("brand", "unknown")))
    brand_dir = IMAGES_DIR / brand_slug
    cards_dir = brand_dir / "cards"
    frames_dir = brand_dir / "frames"

    media_type = str(row.get("media_type") or row.get("ad_format") or "UNKNOWN").upper()
    assets = _parse_media_assets(row)

    result = {
        "local_media_path": None,
        "local_image_path": None,
        "local_frame_paths": None,
        "local_card_paths": None,
        "media_source": "none",
        "media_download_status": "no_asset",
        "frame_count": 0,
        "visual_processing_status": "unavailable",
    }

    if not assets:
        return result

    # ── 1. Direct IMAGE ads ───────────────────────────────────────────────────
    if media_type == "IMAGE" or (len(assets) == 1 and assets[0].get("kind") == "image"):
        img_url = assets[0].get("image_url")
        if not img_url:
            return result
        dest = brand_dir / f"{ad_id}.jpg"
        if _download_image(img_url, dest):
            rel = _rel_path(dest)
            result.update({
                "local_media_path": rel,
                "local_image_path": rel,
                "media_source": "direct_image",
                "media_download_status": "downloaded",
                "visual_processing_status": "ok",
            })
        else:
            result.update({
                "media_download_status": "failed",
                "visual_processing_status": "unavailable",
            })
        return result

    # ── 2. VIDEO ads ──────────────────────────────────────────────────────────
    if media_type == "VIDEO" or (len(assets) == 1 and assets[0].get("kind") == "video"):
        asset = assets[0]
        video_dest = brand_dir / f"{ad_id}.mp4"
        preview_dest = brand_dir / f"{ad_id}_preview.jpg"

        vid_candidates = [asset.get("video_sd_url"), asset.get("video_hd_url")]
        if _download_video(vid_candidates, video_dest):
            frames = extract_video_frames(video_dest, frames_dir, ad_id, target_frames=DEFAULT_VIDEO_FRAMES)
            if frames:
                frame_rels = [_rel_path(p) for p in frames]
                rep_frame = frame_rels[len(frame_rels) // 2]
                result.update({
                    "local_media_path": _rel_path(video_dest),
                    "local_image_path": rep_frame,
                    "local_frame_paths": "|".join(frame_rels),
                    "media_source": "video_file",
                    "media_download_status": "downloaded",
                    "frame_count": len(frames),
                    "visual_processing_status": "ok",
                })
                return result

        # Fallback to video preview image (explicitly flagged as preview_only)
        prev_url = asset.get("preview_url")
        if prev_url and _download_image(prev_url, preview_dest):
            rel = _rel_path(preview_dest)
            result.update({
                "local_media_path": rel,
                "local_image_path": rel,
                "media_source": "video_preview",
                "media_download_status": "preview_only",
                "frame_count": 0,
                "visual_processing_status": "preview_only",
            })
            return result

        result.update({
            "media_download_status": "failed",
            "visual_processing_status": "unavailable",
        })
        return result

    # ── 3. CAROUSEL / DCO / DPA multi-card creatives ──────────────────────────
    card_visual_rels: list[str] = []
    card_media_rels: list[str] = []
    all_frame_rels: list[str] = []
    used_card_image = False
    used_card_video = False
    used_card_preview = False

    for idx, asset in enumerate(assets):
        ci = asset.get("card_index", idx)
        c_img_url = asset.get("image_url")
        c_vsd = asset.get("video_sd_url")
        c_vhd = asset.get("video_hd_url")
        c_prev = asset.get("preview_url")

        card_has_visual = False

        # Download card image if present
        if c_img_url:
            img_dest = cards_dir / f"{ad_id}_card_{ci}.jpg"
            if _download_image(c_img_url, img_dest):
                rel = _rel_path(img_dest)
                card_visual_rels.append(rel)
                card_media_rels.append(rel)
                used_card_image = True
                card_has_visual = True

        # Download card video and extract frames if present
        if c_vsd or c_vhd:
            vid_dest = cards_dir / f"{ad_id}_card_{ci}.mp4"
            if _download_video([c_vsd, c_vhd], vid_dest):
                frames = extract_video_frames(
                    vid_dest, frames_dir, f"{ad_id}_card_{ci}", target_frames=CARD_VIDEO_FRAMES
                )
                if frames:
                    f_rels = [_rel_path(p) for p in frames]
                    all_frame_rels.extend(f_rels)
                    card_media_rels.append(_rel_path(vid_dest))
                    if not card_has_visual:
                        card_visual_rels.append(f_rels[len(f_rels) // 2])
                        card_has_visual = True
                    used_card_video = True

        # Fallback to card preview image if neither image nor video succeeded
        if not card_has_visual and c_prev:
            prev_dest = cards_dir / f"{ad_id}_card_{ci}_preview.jpg"
            if _download_image(c_prev, prev_dest):
                rel = _rel_path(prev_dest)
                card_visual_rels.append(rel)
                card_media_rels.append(rel)
                used_card_preview = True
                card_has_visual = True

    if card_visual_rels or all_frame_rels:
        if used_card_image and used_card_video:
            media_source = "card_mixed"
            dl_status = "downloaded"
            vis_status = "ok"
        elif used_card_video:
            media_source = "card_video"
            dl_status = "downloaded"
            vis_status = "ok"
        elif used_card_image:
            media_source = "card_image"
            dl_status = "downloaded"
            vis_status = "ok"
        else:
            media_source = "card_video_preview"
            dl_status = "preview_only"
            vis_status = "preview_only"

        result.update({
            "local_media_path": card_media_rels[0] if card_media_rels else card_visual_rels[0],
            "local_image_path": card_visual_rels[0] if card_visual_rels else all_frame_rels[0],
            "local_card_paths": "|".join(card_visual_rels) if card_visual_rels else None,
            "local_frame_paths": "|".join(all_frame_rels) if all_frame_rels else None,
            "media_source": media_source,
            "media_download_status": dl_status,
            "frame_count": len(all_frame_rels),
            "visual_processing_status": vis_status,
        })
        return result

    result.update({
        "media_download_status": "failed",
        "visual_processing_status": "unavailable",
    })
    return result


def run(csv_path: Optional[Path] = None, max_workers: int = 6) -> pd.DataFrame:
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
    if "is_sample_data" in df.columns:
        df = df[df["is_sample_data"].fillna(False).astype(str).str.lower() != "true"].copy()

    ensure_cols = [
        "local_media_path", "local_image_path", "local_frame_paths", "local_card_paths",
        "media_source", "media_download_status", "frame_count", "visual_processing_status",
    ]
    for col in ensure_cols:
        if col not in df.columns:
            df[col] = None

    total = len(df)
    logger.info(f"Processing media for {total} ads from {csv_path.name} (workers={max_workers})")

    rows_dict = df.to_dict(orient="records")
    indices = list(df.index)
    results_by_idx: dict[int, dict] = {}

    if max_workers <= 1:
        for idx, row in tqdm(zip(indices, rows_dict), total=total, desc="Processing media", unit="ad"):
            results_by_idx[idx] = process_ad_media(row)
    else:
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            future_map = {
                pool.submit(process_ad_media, row): idx
                for idx, row in zip(indices, rows_dict)
            }
            for fut in tqdm(as_completed(future_map), total=total, desc="Processing media", unit="ad"):
                idx = future_map[fut]
                try:
                    results_by_idx[idx] = fut.result()
                except Exception as exc:
                    logger.warning(f"Media processing error for row {idx}: {exc}")
                    results_by_idx[idx] = {
                        "media_source": "none",
                        "media_download_status": "failed",
                        "visual_processing_status": "unavailable",
                        "frame_count": 0,
                    }

    for idx, res in results_by_idx.items():
        for col, val in res.items():
            df.at[idx, col] = val

    df.to_csv(csv_path, index=False)
    logger.info(f"Updated {csv_path.name} with media-aware paths and statuses")

    # Summary report
    status_counts = df["visual_processing_status"].value_counts(dropna=False).to_dict()
    source_counts = df["media_source"].value_counts(dropna=False).to_dict()
    type_counts = df["media_type"].value_counts(dropna=False).to_dict() if "media_type" in df.columns else {}
    total_frames = int(pd.to_numeric(df["frame_count"], errors="coerce").fillna(0).sum())

    print(f"\n{'='*58}")
    print("  MEDIA-AWARE DOWNLOAD & EXTRACTION REPORT")
    print(f"{'='*58}")
    print(f"  Total ads:                {total}")
    print(f"  Media types:              {type_counts}")
    print(f"  Media sources:            {source_counts}")
    print(f"  Visual processing status: {status_counts}")
    print(f"  Total video frames extr.: {total_frames}")
    print(f"{'='*58}\n")

    return df


if __name__ == "__main__":
    run()
