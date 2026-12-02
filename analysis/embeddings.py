"""
analysis/embeddings.py
───────────────────────
Generates visual feature vectors for each ad image.

Embedding tiers:
  Tier 1 (resnet)  — ResNet-18 pretrained on ImageNet via torchvision
  Tier 2 (hog)     — Colour histogram + HOG via scikit-image
  auto             — Try Tier 1, fall back to Tier 2 if torch unavailable

Stage 6 — not yet implemented.
This file is a placeholder created during the project scaffold (Stage 1).
"""

# Implementation added in Stage 6.
