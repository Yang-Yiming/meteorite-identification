#!/usr/bin/env python3
"""DINOv2 embedding of MASKED images -> UMAP 15D -> HDBSCAN -> UMAP 2D (raw DINO).

Applies SAM masks to images before feature extraction.
Multi-masks are combined with OR.
Images without masks use the original image (still marked red on plot).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageOps
from torch.utils.data import Dataset

from dino_utils import (
    add_common_args,
    cluster_stats,
    extract_dino_features,
    get_cluster_colors,
    hdbscan_cluster,
    list_images,
    make_transform,
    save_fig,
    scatter_by_label,
    scatter_source,
    umap_reduce,
)


def load_mask_union(stem: str, mask_dir: Path) -> np.ndarray | None:
    """Load and combine all masks for a given image stem (logical OR). Returns None if no mask."""
    mask_paths = sorted(mask_dir.glob(f"{stem}_mask_*.png"))
    if not mask_paths:
        return None
    first = Image.open(mask_paths[0])
    w, h = first.size
    union = np.zeros((h, w), dtype=bool)
    for mp in mask_paths:
        m = np.array(Image.open(mp).convert("L")) > 0
        if m.shape != (h, w):
            m_img = Image.fromarray(m.astype(np.uint8) * 255)
            m_img = m_img.resize((w, h), Image.NEAREST)
            m = np.array(m_img) > 0
        union |= m
    return union.astype(np.uint8) * 255


class MaskedImageDataset(Dataset):
    def __init__(self, paths: list[str], masks: list[np.ndarray | None], transform) -> None:
        self.paths = paths
        self.masks = masks
        self.transform = transform

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, index: int):
        image = Image.open(self.paths[index]).convert("RGB")
        image = ImageOps.exif_transpose(image)
        mask = self.masks[index]
        if mask is not None:
            img_arr = np.array(image)
            m_resized = np.array(Image.fromarray(mask).resize(image.size, Image.NEAREST))
            img_arr[m_resized == 0] = 0
            image = Image.fromarray(img_arr)
        return self.transform(image), index


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--image-dir", type=Path, default=Path("data/train_images/train_images"))
    parser.add_argument("--sam-output-dir", type=Path, default=Path("preprocess/sam/output/train"))
    add_common_args(parser, mcs_default=80)
    parser.add_argument("--out-png", type=Path, default=Path("analysis/data-analysis/outputs/dinov2_cluster_masked.png"))
    parser.add_argument("--out-features", type=Path, default=Path("analysis/data-analysis/outputs/features_masked.npy"))
    parser.add_argument("--out-umap15d", type=Path, default=Path("analysis/data-analysis/outputs/umap_15d_masked.npy"))
    parser.add_argument("--out-umap2d", type=Path, default=Path("analysis/data-analysis/outputs/umap_dino_2d_masked.npy"))
    parser.add_argument("--out-labels", type=Path, default=Path("analysis/data-analysis/outputs/labels_15d_masked.npy"))
    parser.add_argument("--reuse-features", action="store_true")
    parser.add_argument("--reuse-15d", action="store_true")
    parser.add_argument("--reuse-labels", action="store_true")
    parser.add_argument("--reuse-umap2d", action="store_true")
    args = parser.parse_args()

    image_paths = list_images(args.image_dir)
    print(f"Found {len(image_paths)} images")

    stems = [p.stem for p in image_paths]
    has_mask: list[bool] = []
    masks: list[np.ndarray | None] = []
    for stem in stems:
        mask = load_mask_union(stem, args.sam_output_dir)
        masks.append(mask)
        has_mask.append(mask is not None)

    no_mask_count = sum(1 for m in has_mask if not m)
    multi_mask_count = sum(
        1 for stem in stems
        if len(list(args.sam_output_dir.glob(f"{stem}_mask_*.png"))) > 1
    )
    print(f"With mask: {len(image_paths) - no_mask_count} ({multi_mask_count} multi-mask), without mask: {no_mask_count}")

    # --- DINO features ---
    if args.reuse_features and args.out_features.exists():
        print(f"Loading existing features from {args.out_features}...")
        features = np.load(args.out_features)
    else:
        print(f"Extracting DINOv2 features from masked images ({args.dino_model} on {args.device})...")
        transform = make_transform(args.dino_model, args.device)
        ds = MaskedImageDataset([str(p) for p in image_paths], masks, transform)
        features = extract_dino_features(ds, args.dino_model, args.batch_size, args.num_workers, args.device)
        args.out_features.parent.mkdir(parents=True, exist_ok=True)
        np.save(args.out_features, features)
    print(f"Features shape: {features.shape}")

    # --- UMAP 15D + HDBSCAN ---
    if args.reuse_15d and args.out_umap15d.exists():
        print(f"Loading existing UMAP 15D from {args.out_umap15d}...")
        umap_15d = np.load(args.out_umap15d)
    else:
        print(f"UMAP: {features.shape[1]}D -> {args.umap15d_components}D ...")
        umap_15d = umap_reduce(features, n_components=args.umap15d_components,
                               n_neighbors=args.umap_n_neighbors, min_dist=args.umap_min_dist,
                               random_state=args.random_state)
        args.out_umap15d.parent.mkdir(parents=True, exist_ok=True)
        np.save(args.out_umap15d, umap_15d)

    if args.reuse_labels and args.out_labels.exists():
        print(f"Loading existing cluster labels from {args.out_labels}...")
        cluster_labels = np.load(args.out_labels)
    else:
        print(f"HDBSCAN on {args.umap15d_components}D (mcs={args.min_cluster_size})...")
        cluster_labels = hdbscan_cluster(umap_15d, args.min_cluster_size, args.min_samples)
        np.save(args.out_labels, cluster_labels)

    n_clusters, n_noise = cluster_stats(cluster_labels)
    print(f"Clusters: {n_clusters}, noise: {n_noise}")

    # --- UMAP raw DINO -> 2D ---
    if args.reuse_umap2d and args.out_umap2d.exists():
        print(f"Loading existing UMAP 2D from {args.out_umap2d}...")
        umap_2d = np.load(args.out_umap2d)
    else:
        print(f"UMAP: raw DINO {features.shape[1]}D -> 2D ...")
        umap_2d = umap_reduce(features, n_components=2,
                              n_neighbors=args.umap_n_neighbors, min_dist=args.umap_min_dist,
                              random_state=args.random_state)
        np.save(args.out_umap2d, umap_2d)

    # --- Plot ---
    print(f"Plotting to {args.out_png}...")
    colors = get_cluster_colors(cluster_labels)
    mask_indices = np.where(has_mask)[0]
    nomask_indices = np.where(np.array(has_mask) == False)[0]

    fig, ax = plt.subplots(figsize=(14, 10))
    scatter_by_label(ax, umap_2d, cluster_labels, colors, s=6, alpha=0.5, mask=mask_indices)
    scatter_source(ax, umap_2d, nomask_indices, "red",
                   f"No mask ({len(nomask_indices)} images)",
                   s=20, alpha=0.85, edgecolors="darkred", linewidth=0.3)
    ax.set(xlabel="UMAP 1", ylabel="UMAP 2",
           title=f"Masked images: DINOv2 -> UMAP 15D -> HDBSCAN  |  Viz: raw DINO -> UMAP 2D\n"
                 f"({n_clusters} clusters, {n_noise} noise)\n"
                 f"min_cluster_size={args.min_cluster_size}, min_samples={args.min_samples}")
    ax.legend(markerscale=3, fontsize=7, loc="upper left", bbox_to_anchor=(1.01, 1))
    fig.tight_layout()
    save_fig(fig, args.out_png)


if __name__ == "__main__":
    main()
