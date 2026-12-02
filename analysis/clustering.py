"""
analysis/clustering.py
───────────────────────
Clusters ad creatives by visual similarity using saved embeddings.

Pipeline:
  1. Load output/embeddings.npy + output/embedding_ids.json (+ embedding_meta.json)
  2. Verify strict 1:1 alignment between embedding rows and ad IDs
  3. PCA to min(50, n_samples - 1, dim) dims for clustering stability
  4. Evaluate KMeans (random_seed=42) across k = 2..min(15, n // 3) using
     within-cluster inertia and full-sample silhouette score
  5. Data-driven K selection: elbow (KneeLocator) cross-validated with silhouette
  6. Run final KMeans with selected k
  7. Compute representative ads closest to each cluster centroid
  8. Write output/clustered_ads.csv, update source CSV, save output/clustering_meta.json,
     and generate elbow_plot.png, silhouette_plot.png, cluster_scatter.png

Ads without usable visual embeddings are retained in clustered_ads.csv with
cluster_id = -1 (unclustered) so they remain visible in the dataset and UI.

Usage:
    python analysis/clustering.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Optional

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from tqdm import tqdm
from loguru import logger

logger.remove()
logger.add(
    sys.stderr,
    level="INFO",
    format="<green>{time:HH:mm:ss}</green> | <level>{level:<8}</level> | {message}",
)

DATA_DIR = ROOT / "data"
OUTPUT_DIR = ROOT / "output"
VIZ_DIR = OUTPUT_DIR / "visualizations"
VIZ_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_SEED = 42


def _select_k(inertias: list[float], silhouettes: list[float], k_range: list[int]) -> tuple[int, Optional[int], int, str]:
    """
    Data-driven cluster count selection using elbow detection (KneeLocator)
    cross-validated against silhouette scores.

    Returns (chosen_k, elbow_k, sil_peak_k, rationale).
    """
    try:
        from kneed import KneeLocator
        kl = KneeLocator(k_range, inertias, curve="convex", direction="decreasing")
        elbow_k = int(kl.knee) if kl.knee is not None else None
    except Exception:
        elbow_k = None

    best_sil_idx = int(np.argmax(silhouettes))
    sil_k = int(k_range[best_sil_idx])

    if elbow_k is not None:
        elbow_idx = k_range.index(elbow_k)
        # Exclude trivial k=2 binary split when comparing against an established elbow >= 4
        non_trivial_candidates = [i for i, k in enumerate(k_range) if k >= 3]
        if sil_k == k_range[0] and elbow_k >= 4 and non_trivial_candidates:
            # Evaluate silhouette around the elbow (elbow_k ± 1) to pick the sharpest local cluster count
            local_indices = [i for i, k in enumerate(k_range) if abs(k - elbow_k) <= 1]
            best_local_idx = max(local_indices, key=lambda i: silhouettes[i])
            chosen = int(k_range[best_local_idx])
            rationale = (
                f"Global silhouette peaked at trivial k={sil_k} ({silhouettes[best_sil_idx]:.4f}), "
                f"while KneeLocator identified the inertia elbow at k={elbow_k}. "
                f"Selecting local silhouette maximum around the elbow yields k={chosen} "
                f"(silhouette={silhouettes[best_local_idx]:.4f}), balancing visual granularity and separation."
            )
        elif abs(elbow_k - sil_k) <= 2:
            chosen = sil_k
            rationale = (
                f"KneeLocator elbow at k={elbow_k} aligns closely with silhouette peak at k={sil_k}; "
                f"selected k={chosen} (silhouette={silhouettes[best_sil_idx]:.4f})."
            )
        else:
            chosen = int(round((elbow_k + sil_k) / 2))
            chosen = max(k_range[0], min(k_range[-1], chosen))
            rationale = (
                f"KneeLocator identified inertia elbow at k={elbow_k} while silhouette peaked at k={sil_k}; "
                f"selected balanced midpoint k={chosen} (silhouette={silhouettes[k_range.index(chosen)]:.4f}) "
                f"to avoid over-fragmentation while preserving cluster separation."
            )
    else:
        chosen = sil_k
        rationale = (
            f"No sharp inertia knee detected; selected silhouette-maximising k={chosen} "
            f"(silhouette={silhouettes[best_sil_idx]:.4f})."
        )

    logger.info(f"Elbow k={elbow_k} | Silhouette peak k={sil_k} | Chosen k={chosen}")
    return chosen, elbow_k, sil_k, rationale


def _plot_elbow(k_range, inertias, chosen_k):
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(k_range, inertias, "bo-", linewidth=2, markersize=6)
    ax.axvline(x=chosen_k, color="red", linestyle="--", label=f"Selected k={chosen_k}")
    ax.set_xlabel("Number of clusters (k)")
    ax.set_ylabel("Inertia (within-cluster sum of squares)")
    ax.set_title("Elbow Method — Visual Ad Clustering")
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(VIZ_DIR / "elbow_plot.png", dpi=120)
    plt.close()


def _plot_silhouette(k_range, silhouettes, chosen_k):
    fig, ax = plt.subplots(figsize=(7, 4))
    colors = ["crimson" if k == chosen_k else "steelblue" for k in k_range]
    ax.bar(k_range, silhouettes, color=colors, alpha=0.85)
    ax.axvline(x=chosen_k, color="red", linestyle="--", label=f"Selected k={chosen_k}")
    ax.set_xlabel("Number of clusters (k)")
    ax.set_ylabel("Average silhouette score")
    ax.set_title("Silhouette Scores — Visual Ad Clustering")
    ax.legend()
    ax.grid(True, alpha=0.3, axis="y")
    plt.tight_layout()
    plt.savefig(VIZ_DIR / "silhouette_plot.png", dpi=120)
    plt.close()


def _plot_scatter(coords_2d, labels, title="Cluster Scatter"):
    fig, ax = plt.subplots(figsize=(9, 7))
    unique_labels = sorted(set(labels))
    try:
        cmap = plt.colormaps.get_cmap("tab20")
    except Exception:
        cmap = plt.cm.get_cmap("tab20", max(len(unique_labels), 1))
    for i, lbl in enumerate(unique_labels):
        mask = np.array(labels) == lbl
        color_val = cmap(i % 20)
        ax.scatter(
            coords_2d[mask, 0],
            coords_2d[mask, 1],
            c=[color_val],
            label=f"Cluster {lbl} (n={int(mask.sum())})",
            alpha=0.75,
            s=42,
            edgecolors="none",
        )
    ax.legend(loc="best", fontsize=8, ncol=2)
    ax.set_title(title)
    ax.set_xlabel("Component 1")
    ax.set_ylabel("Component 2")
    ax.grid(True, alpha=0.2)
    plt.tight_layout()
    plt.savefig(VIZ_DIR / "cluster_scatter.png", dpi=120)
    plt.close()


def run(csv_path: Optional[Path] = None):
    if csv_path is None:
        for c in ["real_ads.csv", "ads.csv"]:
            p = DATA_DIR / c
            if p.exists():
                csv_path = p
                break

    if csv_path is None or not csv_path.exists():
        logger.error("No CSV found.")
        sys.exit(1)

    df = pd.read_csv(csv_path, low_memory=False)

    emb_path = OUTPUT_DIR / "embeddings.npy"
    ids_path = OUTPUT_DIR / "embedding_ids.json"
    emb_meta_path = OUTPUT_DIR / "embedding_meta.json"

    if not emb_path.exists() or not ids_path.exists():
        logger.error("embeddings.npy or embedding_ids.json not found. Run analysis/embeddings.py first.")
        sys.exit(1)

    matrix = np.load(emb_path)
    with open(ids_path, encoding="utf-8") as f:
        ad_ids = [str(x) for x in json.load(f)]

    emb_meta = {}
    if emb_meta_path.exists():
        with open(emb_meta_path, encoding="utf-8") as f:
            emb_meta = json.load(f)

    if len(ad_ids) != matrix.shape[0]:
        raise ValueError(f"Alignment error: {len(ad_ids)} embedding IDs vs {matrix.shape[0]} rows")

    n = len(ad_ids)
    logger.info(f"Loaded embeddings: {matrix.shape[0]} ads x {matrix.shape[1]} dims")

    if n < 4:
        logger.warning(f"Only {n} embeddings — assigning all to cluster 0.")
        id_set = set(ad_ids)
        df["cluster_id"] = df["ad_id"].apply(lambda x: 0 if str(x) in id_set else -1)
        df["pca_x"] = 0.0
        df["pca_y"] = 0.0
        df.to_csv(OUTPUT_DIR / "clustered_ads.csv", index=False)
        df.to_csv(csv_path, index=False)
        meta = {
            "k_selected": 1,
            "k_range_evaluated": [1],
            "silhouette_scores": {},
            "best_silhouette": None,
            "selected_k_silhouette": None,
            "inertias": {},
            "pca_dims": int(matrix.shape[1]),
            "pca_variance_explained": 1.0,
            "total_embeddings": int(n),
            "embedding_dim": int(matrix.shape[1]),
            "embedding_tier": emb_meta.get("tier_used", "unknown"),
            "random_seed": RANDOM_SEED,
            "k_selection_rationale": "Fewer than 4 embeddings available; assigned single cluster.",
            "representative_ads": {"0": ad_ids[:5]},
        }
        with open(OUTPUT_DIR / "clustering_meta.json", "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)
        return df, {"0": ad_ids[:5]}, meta

    # PCA for clustering stability
    n_pca = min(50, n - 1, matrix.shape[1])
    pca_full = PCA(n_components=n_pca, random_state=RANDOM_SEED)
    reduced = pca_full.fit_transform(matrix)
    var_explained = float(pca_full.explained_variance_ratio_.sum())
    logger.info(f"PCA: {matrix.shape[1]}D -> {n_pca}D (variance explained: {var_explained:.1%})")

    # Data-driven k evaluation
    k_min = 2
    k_max = min(15, max(k_min, n // 3))
    k_range = list(range(k_min, k_max + 1))
    logger.info(f"Evaluating k = {k_min}..{k_max}")

    inertias: list[float] = []
    silhouettes: list[float] = []
    for k in tqdm(k_range, desc="Evaluating clusters", unit="k"):
        km = KMeans(n_clusters=k, random_state=RANDOM_SEED, n_init=10, max_iter=300)
        labels = km.fit_predict(reduced)
        inertias.append(float(km.inertia_))
        if k > 1 and len(set(labels)) > 1:
            sil = float(silhouette_score(reduced, labels))
            silhouettes.append(sil)
        else:
            silhouettes.append(0.0)

    chosen_k, elbow_k, sil_peak_k, rationale = _select_k(inertias, silhouettes, k_range)
    best_sil = float(max(silhouettes))
    chosen_sil = float(silhouettes[k_range.index(chosen_k)])
    logger.info(f"Selected k={chosen_k} | Selected silhouette={chosen_sil:.4f} | Peak silhouette={best_sil:.4f}")

    # Final KMeans clustering
    km_final = KMeans(n_clusters=chosen_k, random_state=RANDOM_SEED, n_init=15, max_iter=500)
    final_labels = km_final.fit_predict(reduced)
    centroids = km_final.cluster_centers_

    _plot_elbow(k_range, inertias, chosen_k)
    _plot_silhouette(k_range, silhouettes, chosen_k)

    # 2D scatter (UMAP if installed, else PCA 2D)
    pca_2d = PCA(n_components=2, random_state=RANDOM_SEED)
    coords_2d = pca_2d.fit_transform(reduced)
    scatter_method = "PCA 2D"
    try:
        from umap import UMAP
        umap_2d = UMAP(n_components=2, random_state=RANDOM_SEED, n_neighbors=min(15, n - 1))
        coords_2d = umap_2d.fit_transform(reduced)
        scatter_method = "UMAP 2D"
    except ImportError:
        pass
    _plot_scatter(coords_2d, final_labels.tolist(), f"Ad Visual Clusters ({scatter_method}, k={chosen_k})")

    # Build strict ad_id -> cluster & 2D coord mappings
    id_to_cluster = {ad_id: int(label) for ad_id, label in zip(ad_ids, final_labels)}
    id_to_pca = {ad_id: (float(x), float(y)) for ad_id, (x, y) in zip(ad_ids, coords_2d)}

    # Representative ads closest to cluster centroid in PCA space
    representatives: dict[int, list[str]] = {}
    for cluster_id in range(chosen_k):
        mask = final_labels == cluster_id
        if mask.sum() == 0:
            continue
        cluster_vecs = reduced[mask]
        centroid = centroids[cluster_id]
        dists = np.linalg.norm(cluster_vecs - centroid, axis=1)
        cluster_ids = [ad_ids[i] for i, m in enumerate(mask) if m]
        sorted_ids = [cluster_ids[i] for i in np.argsort(dists)]
        representatives[cluster_id] = sorted_ids[:5]

    # Map back onto dataset; ads without embeddings get cluster_id = -1
    df["ad_id"] = df["ad_id"].astype(str)
    df["cluster_id"] = df["ad_id"].map(lambda x: id_to_cluster.get(str(x), -1)).astype(int)
    df["pca_x"] = df["ad_id"].map(lambda x: id_to_pca.get(str(x), (None, None))[0])
    df["pca_y"] = df["ad_id"].map(lambda x: id_to_pca.get(str(x), (None, None))[1])

    out_csv = OUTPUT_DIR / "clustered_ads.csv"
    df.to_csv(out_csv, index=False)
    df.to_csv(csv_path, index=False)

    unclustered_ids = df.loc[df["cluster_id"] == -1, "ad_id"].astype(str).tolist()
    meta = {
        "k_selected": int(chosen_k),
        "elbow_k": elbow_k,
        "silhouette_peak_k": int(sil_peak_k),
        "k_selection_rationale": rationale,
        "k_range_evaluated": [int(k) for k in k_range],
        "silhouette_scores": {str(k): round(float(s), 4) for k, s in zip(k_range, silhouettes)},
        "best_silhouette": round(best_sil, 4),
        "selected_k_silhouette": round(chosen_sil, 4),
        "inertias": {str(k): round(float(v), 2) for k, v in zip(k_range, inertias)},
        "pca_dims": int(n_pca),
        "pca_variance_explained": round(var_explained, 4),
        "scatter_method": scatter_method,
        "total_dataset_ads": int(len(df)),
        "total_embeddings": int(n),
        "unclustered_ads": int(len(unclustered_ids)),
        "unclustered_ad_ids": unclustered_ids,
        "embedding_dim": int(matrix.shape[1]),
        "embedding_tier": emb_meta.get("tier_used", "unknown"),
        "random_seed": RANDOM_SEED,
        "representative_ads": {str(k): [str(x) for x in v] for k, v in representatives.items()},
    }
    with open(OUTPUT_DIR / "clustering_meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    logger.info(f"Clustering complete: {chosen_k} clusters from {n} ads ({len(unclustered_ids)} unclustered)")
    for k_id in range(chosen_k):
        logger.info(f"  Cluster {k_id}: {int((df['cluster_id'] == k_id).sum())} ads")

    return df, representatives, meta


if __name__ == "__main__":
    run()
