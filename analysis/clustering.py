"""
analysis/clustering.py
───────────────────────
Clusters ad images by visual similarity using saved embeddings.

Pipeline:
  1. Load embeddings.npy + embedding_ids.json
  2. PCA to min(50, n_samples-1) dims for clustering stability
  3. Evaluate KMeans for k = 2..min(15, n//3) using silhouette + inertia
  4. Select k at elbow (kneed) cross-checked with silhouette peak
  5. Run KMeans with selected k (random_seed=42)
  6. Write output/clustered_ads.csv
  7. Save output/visualizations/elbow_plot.png
  8. Save output/visualizations/silhouette_plot.png
  9. Save output/visualizations/cluster_scatter.png (PCA or UMAP 2D)

Ads without images are retained in clustered_ads.csv with cluster_id = -1
(unclustered) so they still appear in the dashboard.

Usage:
    python analysis/clustering.py
"""

import sys
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm
from loguru import logger

logger.remove()
logger.add(sys.stderr, level="INFO",
           format="<green>{time:HH:mm:ss}</green> | <level>{level:<8}</level> | {message}")

DATA_DIR   = ROOT / "data"
OUTPUT_DIR = ROOT / "output"
VIZ_DIR    = OUTPUT_DIR / "visualizations"
VIZ_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_SEED = 42


def _select_k(inertias: list, silhouettes: list, k_range: list) -> int:
    """Select cluster count using elbow + silhouette."""
    # Try kneed for elbow
    try:
        from kneed import KneeLocator
        kl = KneeLocator(k_range, inertias, curve="convex", direction="decreasing")
        elbow_k = kl.knee
    except Exception:
        elbow_k = None

    # Silhouette peak
    best_sil_idx = int(np.argmax(silhouettes))
    sil_k = k_range[best_sil_idx]

    logger.info(f"Elbow k={elbow_k}  |  Silhouette peak k={sil_k}")

    if elbow_k is not None:
        # Average the two suggestions, biased toward elbow
        chosen = int(round((elbow_k + sil_k) / 2))
    else:
        chosen = sil_k

    # Clamp to valid range
    chosen = max(k_range[0], min(k_range[-1], chosen))
    return chosen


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
    ax.bar(k_range, silhouettes, color="steelblue", alpha=0.8)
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
    cmap = plt.cm.get_cmap("tab10", len(unique_labels))
    for i, lbl in enumerate(unique_labels):
        mask = np.array(labels) == lbl
        ax.scatter(coords_2d[mask, 0], coords_2d[mask, 1],
                   c=[cmap(i)], label=f"Cluster {lbl}",
                   alpha=0.7, s=40, edgecolors="none")
    ax.legend(loc="upper right", fontsize=8)
    ax.set_title(title)
    ax.set_xlabel("Component 1")
    ax.set_ylabel("Component 2")
    ax.grid(True, alpha=0.2)
    plt.tight_layout()
    plt.savefig(VIZ_DIR / "cluster_scatter.png", dpi=120)
    plt.close()


def run(csv_path: Path = None):
    if csv_path is None:
        for c in ["real_ads.csv", "ads.csv"]:
            p = DATA_DIR / c
            if p.exists():
                csv_path = p
                break

    df = pd.read_csv(csv_path, low_memory=False)

    emb_path = OUTPUT_DIR / "embeddings.npy"
    ids_path = OUTPUT_DIR / "embedding_ids.json"

    if not emb_path.exists():
        logger.error("embeddings.npy not found. Run analysis/embeddings.py first.")
        sys.exit(1)

    matrix = np.load(emb_path)
    with open(ids_path) as f:
        ad_ids = json.load(f)

    n = len(ad_ids)
    logger.info(f"Loaded embeddings: {matrix.shape[0]} ads × {matrix.shape[1]} dims")

    if n < 4:
        logger.warning(f"Only {n} embeddings — too few to cluster meaningfully. Assigning all to cluster 0.")
        df["cluster_id"] = df["ad_id"].apply(
            lambda x: 0 if str(x) in set(ad_ids) else -1
        )
        df["pca_x"] = 0.0
        df["pca_y"] = 0.0
        df.to_csv(csv_path, index=False)
        return df

    # PCA for clustering (stability, not just visualisation)
    n_pca = min(50, n - 1, matrix.shape[1])
    pca_full = PCA(n_components=n_pca, random_state=RANDOM_SEED)
    reduced  = pca_full.fit_transform(matrix)
    logger.info(f"PCA: {matrix.shape[1]}D → {n_pca}D  "
                f"(variance explained: {pca_full.explained_variance_ratio_.sum():.1%})")

    # Determine k range
    k_min = 2
    k_max = min(15, n // 3)
    if k_max < k_min:
        k_max = k_min
    k_range = list(range(k_min, k_max + 1))
    logger.info(f"Evaluating k = {k_min}..{k_max}")

    inertias    = []
    silhouettes = []
    for k in tqdm(k_range, desc="Evaluating clusters", unit="k"):
        km = KMeans(n_clusters=k, random_state=RANDOM_SEED, n_init=10, max_iter=300)
        labels = km.fit_predict(reduced)
        inertias.append(km.inertia_)
        if k > 1 and len(set(labels)) > 1:
            sil = silhouette_score(reduced, labels, sample_size=min(500, n))
            silhouettes.append(sil)
        else:
            silhouettes.append(0.0)

    chosen_k = _select_k(inertias, silhouettes, k_range)
    best_sil  = max(silhouettes)
    logger.info(f"Selected k={chosen_k}  |  Best silhouette={best_sil:.3f}")

    # Final clustering
    km_final = KMeans(n_clusters=chosen_k, random_state=RANDOM_SEED, n_init=15, max_iter=500)
    final_labels = km_final.fit_predict(reduced)
    centroids = km_final.cluster_centers_

    # Save plots
    _plot_elbow(k_range, inertias, chosen_k)
    _plot_silhouette(k_range, silhouettes, chosen_k)

    # 2D scatter (try UMAP, fallback PCA)
    pca_2d = PCA(n_components=2, random_state=RANDOM_SEED)
    coords_2d = pca_2d.fit_transform(reduced)
    scatter_title = f"Ad Visual Clusters (PCA 2D, k={chosen_k})"
    try:
        from umap import UMAP
        umap_2d = UMAP(n_components=2, random_state=RANDOM_SEED, n_neighbors=min(15, n-1))
        coords_2d = umap_2d.fit_transform(reduced)
        scatter_title = f"Ad Visual Clusters (UMAP 2D, k={chosen_k})"
        logger.info("UMAP 2D visualisation generated")
    except ImportError:
        logger.info("umap-learn not installed — using PCA 2D for scatter")

    _plot_scatter(coords_2d, final_labels.tolist(), scatter_title)

    # Build id → cluster map
    id_to_cluster = {ad_id: int(label) for ad_id, label in zip(ad_ids, final_labels)}
    id_to_pca     = {ad_id: (float(x), float(y)) for ad_id, (x, y) in zip(ad_ids, coords_2d)}

    # Assign representative ads (closest to centroid in PCA space)
    representatives = {}
    for cluster_id in range(chosen_k):
        mask = final_labels == cluster_id
        if mask.sum() == 0:
            continue
        cluster_vecs = reduced[mask]
        centroid     = centroids[cluster_id]
        dists        = np.linalg.norm(cluster_vecs - centroid, axis=1)
        cluster_ids  = [ad_ids[i] for i, m in enumerate(mask) if m]
        sorted_ids   = [cluster_ids[i] for i in np.argsort(dists)]
        representatives[cluster_id] = sorted_ids[:5]

    # Update DataFrame
    df["cluster_id"] = df["ad_id"].apply(
        lambda x: id_to_cluster.get(str(x), -1)
    )
    df["pca_x"] = df["ad_id"].apply(
        lambda x: id_to_pca.get(str(x), (None, None))[0]
    )
    df["pca_y"] = df["ad_id"].apply(
        lambda x: id_to_pca.get(str(x), (None, None))[1]
    )

    # Save output
    out_csv = OUTPUT_DIR / "clustered_ads.csv"
    df.to_csv(out_csv, index=False)
    df.to_csv(csv_path, index=False)

    # Save clustering metadata
    meta = {
        "k_selected": chosen_k,
        "k_range_evaluated": k_range,
        "silhouette_scores": {str(k): float(round(s, 4)) for k, s in zip(k_range, silhouettes)},
        "best_silhouette": float(round(best_sil, 4)),
        "inertias": {str(k): float(round(v, 2)) for k, v in zip(k_range, inertias)},
        "pca_dims": int(n_pca),
        "pca_variance_explained": float(round(float(pca_full.explained_variance_ratio_.sum()), 4)),
        "total_embeddings": int(n),
        "embedding_dim": int(matrix.shape[1]),
        "random_seed": RANDOM_SEED,
        "representative_ads": {str(k): [str(x) for x in v] for k, v in representatives.items()},
    }
    with open(OUTPUT_DIR / "clustering_meta.json", "w") as f:
        json.dump(meta, f, indent=2)

    logger.info(f"Clustering complete: {chosen_k} clusters from {n} ads")
    logger.info(f"Unclustered (no image): {(df['cluster_id']==-1).sum()} ads")
    for k in range(chosen_k):
        size = (df["cluster_id"] == k).sum()
        logger.info(f"  Cluster {k}: {size} ads")

    return df, representatives, meta


if __name__ == "__main__":
    run()
