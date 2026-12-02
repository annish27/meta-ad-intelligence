"""
analysis/cluster_analysis.py
─────────────────────────────
Computes per-cluster statistics from real dataset values and writes
output/cluster_summary.json.

For each cluster calculates:
  - Ad count, % of clustered, % of total dataset
  - Brand distribution (% and counts)        [scraped]
  - Media-type distribution (IMAGE/VIDEO/CAROUSEL/DCO/DPA) [scraped]
  - Format distribution (ad_format)          [scraped]
  - Orientation distribution                 [CV-derived]
  - Dominant colour palette + colour names   [CV-derived]
  - Average text density + bucket dist       [OCR or heuristic CV proxy]
  - Layout pattern distribution              [heuristic]
  - CTA distribution                         [scraped]
  - Active/inactive status distribution      [scraped]
  - Representative ad IDs                    [nearest to centroid]
  - Data-grounded natural-language description

Usage:
    python analysis/cluster_analysis.py
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path
from typing import Optional

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
from loguru import logger

logger.remove()
logger.add(
    sys.stderr,
    level="INFO",
    format="<green>{time:HH:mm:ss}</green> | <level>{level:<8}</level> | {message}",
)

DATA_DIR = ROOT / "data"
OUTPUT_DIR = ROOT / "output"


def _pct_dist(series: pd.Series) -> dict[str, float]:
    """Return {value: pct} dict sorted by frequency."""
    clean = series.dropna().astype(str).str.strip()
    clean = clean[clean.ne("") & clean.str.lower().ne("nan")]
    total = len(clean)
    if total == 0:
        return {}
    counts = clean.value_counts()
    return {str(k): round(float(v) / total * 100, 1) for k, v in counts.items()}


def _count_dist(series: pd.Series) -> dict[str, int]:
    clean = series.dropna().astype(str).str.strip()
    clean = clean[clean.ne("") & clean.str.lower().ne("nan")]
    if clean.empty:
        return {}
    counts = clean.value_counts()
    return {str(k): int(v) for k, v in counts.items()}


def _top_colours(color_col: pd.Series, name_col: Optional[pd.Series] = None, top_n: int = 6) -> list[dict]:
    """
    Merge dominant_colors from all ads in cluster, return top colours with optional names.
    SOURCE: CV-derived (KMeans on pixel RGB).
    """
    all_colors: list[str] = []
    hex_to_name: dict[str, str] = {}
    names_list = list(name_col) if name_col is not None else [None] * len(color_col)

    for entry, name_entry in zip(color_col, names_list):
        if pd.isna(entry) or not str(entry).strip():
            continue
        hexes = [c.strip() for c in str(entry).split("|") if c.strip()]
        names = [n.strip() for n in str(name_entry).split("|")] if name_entry and not pd.isna(name_entry) else []
        for idx, hx in enumerate(hexes):
            all_colors.append(hx)
            if idx < len(names) and names[idx] and hx not in hex_to_name:
                hex_to_name[hx] = names[idx]

    if not all_colors:
        return []
    counter = Counter(all_colors)
    return [
        {"hex": c, "count": int(n), "name": hex_to_name.get(c, "")}
        for c, n in counter.most_common(top_n)
    ]


def _build_cluster_description(
    cid: int,
    size: int,
    brand_dist: dict[str, float],
    media_type_dist: dict[str, float],
    orient_dist: dict[str, float],
    layout_dist: dict[str, float],
    td_dist: dict[str, float],
    avg_td: Optional[float],
    cta_dist: dict[str, float],
    top_color_names: dict[str, float],
) -> str:
    """
    Generate a concise, strictly data-grounded description for one cluster.
    Only states facts directly present in the computed distributions.
    """
    parts = []

    top_layout = next(iter(layout_dist.keys()), None)
    top_media = next(iter(media_type_dist.keys()), None)
    top_orient = next(iter(orient_dist.keys()), None)
    top_td = next((k for k in td_dist.keys() if k != "note"), None)

    lead = f"Cluster {cid} ({size} ads)"
    descriptors = []
    if top_media:
        descriptors.append(f"{top_media} creatives ({media_type_dist[top_media]:.0f}%)")
    if top_layout and top_layout != "unknown":
        descriptors.append(f"primarily {top_layout} layouts ({layout_dist[top_layout]:.0f}% heuristic)")
    if top_orient:
        descriptors.append(f"{top_orient} framing ({orient_dist[top_orient]:.0f}%)")
    if descriptors:
        parts.append(f"{lead} consists mainly of " + ", ".join(descriptors) + ".")
    else:
        parts.append(f"{lead}.")

    if top_td and avg_td is not None:
        parts.append(f"Text density averages {avg_td:.2f} ({top_td}, {td_dist[top_td]:.0f}%).")

    top_brands = list(brand_dist.items())[:2]
    if top_brands:
        if len(top_brands) == 1:
            b1, p1 = top_brands[0]
            parts.append(f"{b1} accounts for {p1:.0f}% of ads in this cluster.")
        else:
            b1, p1 = top_brands[0]
            b2, p2 = top_brands[1]
            parts.append(f"{b1} ({p1:.0f}%) and {b2} ({p2:.0f}%) are the most frequent brands.")

    top_cta = next(iter(cta_dist.keys()), None)
    top_col = next(iter(top_color_names.keys()), None)
    extras = []
    if top_cta:
        extras.append(f"top CTA is {top_cta} ({cta_dist[top_cta]:.0f}%)")
    if top_col:
        extras.append(f"frequent palette tone is {top_col}")
    if extras:
        parts.append("Visual/copy profile: " + "; ".join(extras) + ".")

    return " ".join(parts)


def run(csv_path: Optional[Path] = None) -> dict:
    if csv_path is None:
        p = OUTPUT_DIR / "clustered_ads.csv"
        if p.exists():
            csv_path = p
        else:
            for c in ["real_ads.csv", "ads.csv"]:
                cand = DATA_DIR / c
                if cand.exists():
                    csv_path = cand
                    break

    if csv_path is None or not csv_path.exists():
        logger.error("No clustered CSV found. Run clustering.py first.")
        sys.exit(1)

    df = pd.read_csv(csv_path, low_memory=False)
    total_ads = len(df)

    meta_path = OUTPUT_DIR / "clustering_meta.json"
    representatives: dict[int, list[str]] = {}
    clustering_meta: dict = {}
    if meta_path.exists():
        with open(meta_path, encoding="utf-8") as f:
            clustering_meta = json.load(f)
        representatives = {
            int(k): [str(x) for x in v]
            for k, v in clustering_meta.get("representative_ads", {}).items()
        }

    df["cluster_id"] = pd.to_numeric(df.get("cluster_id"), errors="coerce").fillna(-1).astype(int)
    clustered = df[df["cluster_id"] >= 0].copy()
    unclustered_df = df[df["cluster_id"] < 0].copy()
    unclustered_count = len(unclustered_df)

    cluster_ids = sorted(clustered["cluster_id"].unique().tolist())
    total_clustered = len(clustered)

    logger.info(f"Building analysis for {len(cluster_ids)} clusters ({total_clustered} clustered, {unclustered_count} unclustered)")

    summaries = []
    for cid in cluster_ids:
        cid = int(cid)
        sub = clustered[clustered["cluster_id"] == cid]
        n = len(sub)

        brand_dist = _pct_dist(sub["brand"]) if "brand" in sub.columns else {}
        brand_counts = _count_dist(sub["brand"]) if "brand" in sub.columns else {}
        media_type_dist = _pct_dist(sub["media_type"]) if "media_type" in sub.columns else {}
        format_dist = _pct_dist(sub["ad_format"]) if "ad_format" in sub.columns else {}
        orient_dist = _pct_dist(sub["orientation"]) if "orientation" in sub.columns else {}
        cta_dist = _pct_dist(sub["cta_type"]) if "cta_type" in sub.columns else {}
        status_dist = _pct_dist(sub["ad_status"]) if "ad_status" in sub.columns else {}
        layout_dist = _pct_dist(sub["layout_type"]) if "layout_type" in sub.columns else {}

        top_colors = _top_colours(
            sub["dominant_colors"] if "dominant_colors" in sub.columns else pd.Series(dtype=str),
            sub["color_names"] if "color_names" in sub.columns else None,
        )
        color_name_series = (
            sub["color_names"].dropna().astype(str).str.split("|").explode()
            if "color_names" in sub.columns
            else pd.Series(dtype=str)
        )
        color_name_dist = _pct_dist(color_name_series)

        td_series = sub["text_density"] if "text_density" in sub.columns else pd.Series(dtype=str)
        td_raw_series = pd.to_numeric(sub.get("text_density_raw", pd.Series(dtype=float)), errors="coerce").dropna()
        avg_td = round(float(td_raw_series.mean()), 4) if not td_raw_series.empty else None
        td_dist = _pct_dist(td_series) if td_series.notna().sum() > 0 else {"note": "Text density unavailable"}
        td_methods = _count_dist(sub["text_density_method"]) if "text_density_method" in sub.columns else {}

        rep_ids = representatives.get(cid, sub["ad_id"].astype(str).head(5).tolist())
        description = _build_cluster_description(
            cid=cid,
            size=n,
            brand_dist=brand_dist,
            media_type_dist=media_type_dist,
            orient_dist=orient_dist,
            layout_dist=layout_dist,
            td_dist=td_dist,
            avg_td=avg_td,
            cta_dist=cta_dist,
            top_color_names=color_name_dist,
        )

        summaries.append({
            "cluster_id": cid,
            "size": n,
            "pct_of_clustered": round(n / total_clustered * 100, 1) if total_clustered else 0.0,
            "pct_of_total": round(n / total_ads * 100, 1) if total_ads else 0.0,
            "description": description,
            "brand_distribution": {"data": brand_dist, "counts": brand_counts, "source": "scraped"},
            "media_type_distribution": {"data": media_type_dist, "source": "scraped"},
            "format_distribution": {"data": format_dist, "source": "scraped"},
            "orientation_distribution": {"data": orient_dist, "source": "cv_derived"},
            "cta_distribution": {"data": cta_dist, "source": "scraped"},
            "dominant_colors": {"data": top_colors, "color_names": color_name_dist, "source": "cv_derived"},
            "avg_text_density": avg_td,
            "text_density_distribution": {"data": td_dist, "methods": td_methods, "source": "cv_or_ocr"},
            "layout_distribution": {"data": layout_dist, "source": "heuristic"},
            "status_distribution": {"data": status_dist, "source": "scraped"},
            "representative_ad_ids": rep_ids,
        })

    output = {
        "generated_at": pd.Timestamp.now().isoformat(),
        "total_ads_in_dataset": int(total_ads),
        "total_clustered_ads": int(total_clustered),
        "unclustered_ads": int(unclustered_count),
        "unclustered_ad_ids": unclustered_df["ad_id"].astype(str).tolist() if "ad_id" in unclustered_df.columns else [],
        "n_clusters": len(cluster_ids),
        "clustering_method": "KMeans on PCA-reduced visual embeddings",
        "k_selected": clustering_meta.get("k_selected", len(cluster_ids)),
        "elbow_k": clustering_meta.get("elbow_k"),
        "silhouette_peak_k": clustering_meta.get("silhouette_peak_k"),
        "k_selection_rationale": clustering_meta.get("k_selection_rationale"),
        "best_silhouette": clustering_meta.get("best_silhouette"),
        "selected_k_silhouette": clustering_meta.get("selected_k_silhouette"),
        "embedding_tier": clustering_meta.get("embedding_tier", "unknown"),
        "media_type_breakdown": _count_dist(df["media_type"]) if "media_type" in df.columns else {},
        "clusters": summaries,
    }

    out_path = OUTPUT_DIR / "cluster_summary.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)

    logger.info(f"Saved {out_path}")

    print(f"\n{'='*72}")
    print("  CLUSTER ANALYSIS SUMMARY")
    print(f"{'='*72}")
    for s in summaries:
        top_brands = list(s["brand_distribution"]["data"].keys())[:2]
        top_media = next(iter(s["media_type_distribution"]["data"].keys()), "N/A")
        top_col = s["dominant_colors"]["data"][0]["hex"] if s["dominant_colors"]["data"] else "N/A"
        print(
            f"  Cluster {s['cluster_id']:>2}: {s['size']:>3} ads ({s['pct_of_clustered']:>4.1f}%) | "
            f"media={top_media:<8} | top={', '.join(top_brands):<28} | col={top_col}"
        )
    print(f"{'='*72}")

    return output


if __name__ == "__main__":
    run()
