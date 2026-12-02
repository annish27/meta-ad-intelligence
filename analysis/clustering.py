"""
analysis/clustering.py
───────────────────────
Clusters ad images by visual similarity.

Pipeline:
  1. Load embeddings from embeddings.npy
  2. PCA to 50 dims
  3. Elbow + silhouette evaluation for k = 2..15
  4. KMeans with selected k
  5. Write output/clustered_ads.csv
  6. Save elbow, silhouette, and 2D scatter plots

Stage 6 — not yet implemented.
This file is a placeholder created during the project scaffold (Stage 1).
"""

# Implementation added in Stage 6.
