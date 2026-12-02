"""
analysis/cluster_analysis.py
─────────────────────────────
Computes per-cluster statistics and writes output/cluster_summary.json.

For each cluster calculates:
  - Size and % of clustered ads
  - Brand distribution           [scraped]
  - Orientation distribution     [CV-derived]
  - Format distribution          [scraped]
  - CTA distribution             [scraped]
  - Dominant colour palette      [CV-derived]
  - Text density distribution    [OCR-derived / may be null]
  - Layout type distribution     [heuristic]
  - Representative ad IDs        [nearest to centroid — from clustering_meta.json]

Every field is tagged with its data source.

Usage:
    python analysis/cluster_analysis.py
"""

import sys
import json
from pathlib import Path
from collections import Counter

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import pandas as pd
import numpy as np
from loguru import logger

logger.remove()
logger.add(sys.stderr, level="INFO",
           format="<green>{time:HH:mm:ss}</green> | <level>{level:<8}</level> | {message}")

DATA_DIR   = ROOT / "data"
OUTPUT_DIR = ROOT / "output"


def _pct_dist(series: pd.Series) -> dict:
    """Return {value: pct} dict sorted by frequency."""
    total = len(series.dropna())
    if total == 0:
        return {}
    counts = series.dropna().value_counts()
    return {str(k): round(v / total * 100, 1) for k, v in counts.items()}


def _top_colours(color_col: pd.Series, top_n: int = 6) -> list:
    """
    Merge dominant_colors from all ads in cluster, return top colours.
    SOURCE: CV-derived (KMeans on pixel RGB).
    """
    all_colors = []
    for entry in color_col.dropna():
        all_colors.extend(str(entry).split("|"))
    if not all_colors:
        return []
    counter = Counter(all_colors)
    return [{"hex": c, "count": n} for c, n in counter.most_common(top_n)]


def run(csv_path: Path = None):
    if csv_path is None:
        for c in ["clustered_ads.csv"]:
            p = OUTPUT_DIR / c
            if p.exists():
                csv_path = p
                break
        if csv_path is None:
            for c in ["real_ads.csv", "ads.csv"]:
                p = DATA_DIR / c
                if p.exists():
                    csv_path = p
                    break

    if csv_path is None or not csv_path.exists():
        logger.error("No clustered CSV found. Run clustering.py first.")
        sys.exit(1)

    df = pd.read_csv(csv_path, low_memory=False)

    # Load representative ads from clustering_meta.json
    meta_path = OUTPUT_DIR / "clustering_meta.json"
    representatives = {}
    clustering_meta = {}
    if meta_path.exists():
        with open(meta_path, encoding="utf-8") as f:
            clustering_meta = json.load(f)
        representatives = {
            int(k): v for k, v in
            clustering_meta.get("representative_ads", {}).items()
        }

    # Only process clustered ads (cluster_id >= 0)
    clustered = df[df["cluster_id"].notna() & (df["cluster_id"] != -1)].copy()
    unclustered_count = (df["cluster_id"] == -1).sum() + df["cluster_id"].isna().sum()

    cluster_ids = sorted(clustered["cluster_id"].unique())
    total_clustered = len(clustered)

    logger.info(f"Building analysis for {len(cluster_ids)} clusters ({total_clustered} ads)")
    logger.info(f"Unclustered ads (no image): {unclustered_count}")

    summaries = []
    for cid in cluster_ids:
        cid = int(cid)
        sub = clustered[clustered["cluster_id"] == cid]
        n   = len(sub)

        # Brand distribution [scraped]
        brand_dist = _pct_dist(sub["brand"])

        # Orientation distribution [CV-derived]
        orient_dist = _pct_dist(sub.get("orientation", pd.Series()))

        # Format distribution [scraped]
        format_dist = _pct_dist(sub.get("ad_format", pd.Series()))

        # CTA distribution [scraped]
        cta_dist = _pct_dist(sub.get("cta_type", pd.Series()))

        # Dominant colours [CV-derived]
        top_colors = _top_colours(sub.get("dominant_colors", pd.Series()))

        # Text density [OCR-derived, may be null]
        td = sub.get("text_density", pd.Series())
        td_dist = _pct_dist(td) if td.notna().sum() > 0 else {"note": "OCR not available"}

        # Layout type [heuristic]
        layout_dist = _pct_dist(sub.get("layout_type", pd.Series()))

        # Ad status [scraped]
        status_dist = _pct_dist(sub.get("ad_status", pd.Series()))

        # Representative ads (from clustering_meta)
        rep_ids = representatives.get(cid, sub["ad_id"].head(5).tolist())

        # Build summary
        summary = {
            "cluster_id":     cid,
            "size":           n,
            "pct_of_clustered": round(n / total_clustered * 100, 1),
            "brand_distribution":    {"data": brand_dist,   "source": "scraped"},
            "orientation_distribution": {"data": orient_dist, "source": "cv_derived"},
            "format_distribution":   {"data": format_dist,  "source": "scraped"},
            "cta_distribution":      {"data": cta_dist,     "source": "scraped"},
            "dominant_colors":       {"data": top_colors,   "source": "cv_derived"},
            "text_density_distribution": {"data": td_dist,  "source": "ocr_derived"},
            "layout_distribution":   {"data": layout_dist,  "source": "heuristic"},
            "status_distribution":   {"data": status_dist,  "source": "scraped"},
            "representative_ad_ids": rep_ids,
        }
        summaries.append(summary)

    output = {
        "generated_at": pd.Timestamp.now().isoformat(),
        "total_ads_in_dataset": len(df),
        "total_clustered_ads": total_clustered,
        "unclustered_ads": int(unclustered_count),
        "n_clusters": len(cluster_ids),
        "clustering_method": "KMeans on PCA-reduced embeddings",
        "k_selected": clustering_meta.get("k_selected"),
        "best_silhouette": clustering_meta.get("best_silhouette"),
        "embedding_tier": clustering_meta.get("embedding_tier", "see embeddings.py"),
        "clusters": summaries,
    }

    out_path = OUTPUT_DIR / "cluster_summary.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)

    logger.info(f"Saved {out_path}")

    # Print quick summary
    print(f"\n{'='*55}")
    print(f"  CLUSTER ANALYSIS SUMMARY")
    print(f"{'='*55}")
    for s in summaries:
        top_brands = list(s["brand_distribution"]["data"].keys())[:3]
        top_col    = s["dominant_colors"]["data"][0]["hex"] if s["dominant_colors"]["data"] else "N/A"
        print(f"  Cluster {s['cluster_id']:>2}: {s['size']:>3} ads | "
              f"brands: {', '.join(top_brands):<35} | top colour: {top_col}")
    print(f"{'='*55}")

    return output


if __name__ == "__main__":
    run()
