#!/usr/bin/env python3
"""Mix test + MMD val together, UMAP+HDBSCAN jointly (optimistic overlay)."""
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from pathlib import Path
from dino_utils import (
    extract_dino_features, ImagePathDataset, make_transform, list_images,
    hdbscan_cluster, cluster_stats, save_fig,
)
import umap

ROOT = Path(__file__).resolve().parent.parent.parent
test_dir = ROOT / "preprocess/bbox_crop/test"
mmd_csv = ROOT / "analysis/testlike_mmd/test_like_val_mmd.csv"

mmd_df = pd.read_csv(mmd_csv)
mmd_paths = [str(ROOT / p) for p in mmd_df["path"].astype(str).tolist()]
test_paths = sorted(str(f) for f in test_dir.iterdir() if f.is_file() and f.suffix.lower() in {".jpg", ".jpeg", ".png"})

transform = make_transform("vit_base_patch14_dinov2", "cuda")

print(f"Extracting test ({len(test_paths)})...")
test_ds = ImagePathDataset(test_paths, transform)
test_feat = extract_dino_features(test_ds, "vit_base_patch14_dinov2", 32, 4, "cuda")

print(f"Extracting MMD val ({len(mmd_paths)})...")
mmd_ds = ImagePathDataset(mmd_paths, transform)
mmd_feat = extract_dino_features(mmd_ds, "vit_base_patch14_dinov2", 32, 4, "cuda")

all_feat = np.concatenate([test_feat, mmd_feat], axis=0)
labels = np.array(["test"] * len(test_feat) + ["MMD val"] * len(mmd_feat))
print(f"Combined: {all_feat.shape}, test={len(test_feat)}, mmd={len(mmd_feat)}")

# UMAP 15D + HDBSCAN
r15 = umap.UMAP(n_neighbors=min(30, len(all_feat)-1), min_dist=0.0, n_components=15, random_state=42, verbose=True)
u15 = r15.fit_transform(all_feat)
clusters = hdbscan_cluster(u15, min_cluster_size=30, min_samples=5)
nc, nn = cluster_stats(clusters)
print(f"Clusters: {nc}, noise: {nn}")

# UMAP 2D
r2 = umap.UMAP(n_neighbors=min(30, len(all_feat)-1), min_dist=0.0, n_components=2, random_state=42, verbose=True)
u2 = r2.fit_transform(all_feat)

# Plot
fig, ax = plt.subplots(figsize=(14, 10))
mask_test = labels == "test"
mask_mmd = labels == "MMD val"

ax.scatter(u2[mask_test, 0], u2[mask_test, 1],
           c="#DC2626", s=30, alpha=0.8, marker="o", edgecolors="black", linewidth=0.5,
           label=f"test ({len(test_feat)})", zorder=5)
ax.scatter(u2[mask_mmd, 0], u2[mask_mmd, 1],
           c="#2563EB", s=30, alpha=0.8, marker="o", edgecolors="black", linewidth=0.5,
           label=f"MMD val ({len(mmd_feat)})", zorder=4)

ax.set(xlabel="UMAP 1", ylabel="UMAP 2",
       title=f"UMAP on test + MMD val (joint)\n"
             f"HDBSCAN: {nc} clusters, {nn} noise (mcs=30)")
ax.legend(markerscale=1.5, fontsize=10, loc="upper left", bbox_to_anchor=(1.01, 1))
fig.tight_layout()
out = Path(__file__).resolve().parent / "outputs" / "dinov2_overlay_joint.png"
save_fig(fig, out)
