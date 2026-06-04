#!/usr/bin/env python3
r"""Distribution overlay: UMAP fitted on one dataset, another projected.

The *fit* dataset defines the UMAP manifold (fit_transform); the *proj*
dataset is only transformed, so its positions are meaningful relative to
the fit-defined space.

Pipeline:
  fit features  -> UMAP 15D -> HDBSCAN (clustering on fit only)
  fit features  -> UMAP 2D  (fit)
  proj features -> UMAP 2D  (transform via fitted model)
  Plot: fit=blue circles, proj=black crosses
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import umap

from dino_utils import (
    add_common_args,
    cluster_stats,
    extract_dino_features,
    hdbscan_cluster,
    ImagePathDataset,
    list_images,
    make_transform,
    save_fig,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fit-dir", type=Path, default=Path("data/train_images/train_images"),
                        help="Dataset to fit UMAP on (defines the manifold)")
    parser.add_argument("--proj-dir", type=Path, default=Path("data/test_images/test_images"),
                        help="Dataset to project via fitted UMAP")
    parser.add_argument("--fit-label", type=str, default="train")
    parser.add_argument("--proj-label", type=str, default="test")
    add_common_args(parser, mcs_default=80)
    parser.add_argument("--out-dir", type=Path, default=Path("analysis/data-analysis/outputs"))
    parser.add_argument("--out-png", type=str, default="dinov2_overlay_fit_train.png")
    parser.add_argument("--reuse-features", action="store_true")
    args = parser.parse_args()

    out_dir: Path = args.out_dir

    # --- Load / extract features ---
    configs = [
        ("fit", args.fit_dir, args.fit_label),
        ("proj", args.proj_dir, args.proj_label),
    ]
    feats: dict[str, np.ndarray] = {}
    labels: dict[str, str] = {}
    for key, d, lbl in configs:
        feat_path = out_dir / f"features_{key}.npy"
        labels[key] = lbl
        if args.reuse_features and feat_path.exists():
            print(f"[{lbl}] Loading cached features from {feat_path}")
            feats[key] = np.load(feat_path)
        else:
            image_paths = list_images(d)
            print(f"[{lbl}] Found {len(image_paths)} images, extracting features ...")
            transform = make_transform(args.dino_model, args.device)
            ds = ImagePathDataset([str(p) for p in image_paths], transform)
            feats[key] = extract_dino_features(ds, args.dino_model, args.batch_size, args.num_workers, args.device, desc=f"DINOv2 {lbl}")
            out_dir.mkdir(parents=True, exist_ok=True)
            np.save(feat_path, feats[key])
        print(f"[{lbl}] Features: {feats[key].shape}")

    fit = feats["fit"]
    proj = feats["proj"]
    n_fit = len(fit)
    n_proj = len(proj)
    fit_label = labels["fit"]
    proj_label = labels["proj"]
    print(f"\n{fit_label}: {n_fit}, {proj_label}: {n_proj}")

    # --- UMAP 15D + HDBSCAN on fit dataset only ---
    print(f"\nUMAP 15D on {fit_label} ({fit.shape[1]}D -> {args.umap15d_components}D) ...")
    reducer_15d = umap.UMAP(
        n_neighbors=min(args.umap_n_neighbors, n_fit - 1),
        min_dist=args.umap_min_dist,
        n_components=args.umap15d_components,
        random_state=args.random_state,
        verbose=True,
    )
    fit_umap_15d = reducer_15d.fit_transform(fit)

    print(f"HDBSCAN on {fit_label} 15D (mcs={args.min_cluster_size})...")
    cluster_labels = hdbscan_cluster(fit_umap_15d, args.min_cluster_size, args.min_samples)
    n_clusters, n_noise = cluster_stats(cluster_labels)
    print(f"{fit_label} clusters: {n_clusters}, noise: {n_noise}")

    # --- UMAP 2D: fit on fit dataset, transform proj ---
    print(f"\nUMAP 2D: fit on {fit_label} (768D -> 2D), transform {proj_label} ...")
    reducer_2d = umap.UMAP(
        n_neighbors=min(args.umap_n_neighbors, n_fit - 1),
        min_dist=args.umap_min_dist,
        n_components=2,
        random_state=args.random_state,
        verbose=True,
    )
    fit_2d = reducer_2d.fit_transform(fit)
    proj_2d = reducer_2d.transform(proj)

    # --- Plot ---
    fig, ax = plt.subplots(figsize=(14, 10))

    ax.scatter(
        fit_2d[:, 0], fit_2d[:, 1],
        c="#2563EB", s=4, alpha=0.25, marker="o",
        label=f"{fit_label} ({n_fit})", zorder=1,
    )

    ax.scatter(
        proj_2d[:, 0], proj_2d[:, 1],
        c="black", s=30, alpha=0.85, marker="+", linewidth=1.0,
        label=f"{proj_label} ({n_proj})", zorder=5,
    )

    ax.set(xlabel="UMAP 1", ylabel="UMAP 2",
           title=f"UMAP fitted on {fit_label}, {proj_label} projected\n"
                 f"Clustering ({fit_label} only): {n_clusters} clusters, {n_noise} noise (mcs={args.min_cluster_size})\n"
                 f"{fit_label}: {n_fit}  {proj_label}: {n_proj}")
    ax.legend(markerscale=2, fontsize=9, loc="upper left", bbox_to_anchor=(1.01, 1))
    fig.tight_layout()
    out_path = out_dir / args.out_png
    save_fig(fig, out_path)


if __name__ == "__main__":
    main()
