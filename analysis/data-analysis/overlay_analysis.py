#!/usr/bin/env python3
"""Joint overlay: DINOv2 UMAP of train + test + mytest images.

Also runs standalone HDBSCAN+UMAP for mytest images.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import hdbscan
import matplotlib.pyplot as plt
import numpy as np
import timm
import torch
from PIL import Image, ImageOps
from timm.data import create_transform, resolve_model_data_config
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


class ImagePathDataset(Dataset):
    def __init__(self, paths: list[str], transform) -> None:
        self.paths = paths
        self.transform = transform

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, index: int):
        image = Image.open(self.paths[index]).convert("RGB")
        image = ImageOps.exif_transpose(image)
        return self.transform(image), index


def extract_dino_features(
    paths: list[str],
    model_name: str,
    batch_size: int,
    num_workers: int,
    device: str,
    desc: str = "DINOv2 features",
) -> np.ndarray:
    if len(paths) == 0:
        return np.empty((0, 768), dtype=np.float32)
    torch_device = torch.device(device)
    model = timm.create_model(model_name, pretrained=True, num_classes=0)
    model.eval().to(torch_device)
    data_config = resolve_model_data_config(model)
    transform = create_transform(**data_config, is_training=False)
    dataset = ImagePathDataset(paths, transform)
    loader = DataLoader(
        dataset, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=torch_device.type == "cuda",
    )
    features: list[np.ndarray] = [None] * len(paths)
    autocast_enabled = torch_device.type == "cuda"
    with torch.no_grad():
        for images, indices in tqdm(loader, desc=desc):
            images = images.to(torch_device)
            with torch.amp.autocast(device_type=torch_device.type, enabled=autocast_enabled):
                batch_features = model(images)
            batch_features = batch_features.detach().float().cpu().numpy()
            for row, index in zip(batch_features, indices.tolist()):
                features[index] = row
    return np.stack(features).astype(np.float32)


def run_mytest_clustering(features, args, out_dir: Path):
    import umap
    print("UMAP 15D...")
    reducer1 = umap.UMAP(
        n_neighbors=min(args.umap_n_neighbors, len(features) - 1),
        min_dist=args.umap_min_dist,
        n_components=15,
        random_state=42,
    )
    umap_15d = reducer1.fit_transform(features)

    print("HDBSCAN...")
    clusterer = hdbscan.HDBSCAN(
        min_cluster_size=args.min_cluster_size,
        min_samples=args.min_samples,
    )
    labels = clusterer.fit_predict(umap_15d)
    n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
    n_noise = int(np.sum(labels == -1))
    print(f"  Clusters: {n_clusters}, noise: {n_noise}")

    print("UMAP 2D...")
    reducer2 = umap.UMAP(
        n_neighbors=min(args.umap_n_neighbors, len(features) - 1),
        min_dist=args.umap_min_dist,
        n_components=2,
        random_state=42,
    )
    coords = reducer2.fit_transform(umap_15d)

    fig, ax = plt.subplots(figsize=(12, 10))
    ul = sorted(set(labels))
    cmap = plt.colormaps.get_cmap("tab20")
    n_cl = len(ul)
    colors = {}
    for i, label in enumerate(ul):
        if label == -1:
            colors[label] = (0.5, 0.5, 0.5, 0.3)
        elif n_cl == 1:
            colors[label] = cmap(0.5)
        else:
            colors[label] = cmap(i / (n_cl - 1))
    for label in ul:
        idx = np.where(labels == label)[0]
        if len(idx) == 0:
            continue
        ln = f"Cluster {label}" if label != -1 else "Noise"
        ax.scatter(coords[idx, 0], coords[idx, 1], c=[colors[label]], s=10, alpha=0.6, label=ln)
    ax.set_xlabel("UMAP 1"); ax.set_ylabel("UMAP 2")
    ax.set_title(f"Mytest: DINOv2 -> UMAP 15D -> HDBSCAN -> UMAP 2D\n({n_clusters} clusters, {n_noise} noise, mcs={args.min_cluster_size})")
    ax.legend(markerscale=3, fontsize=7, loc="upper left", bbox_to_anchor=(1.01, 1))
    fig.tight_layout()
    out_path = out_dir / "dinov2_cluster_mytest_15d.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved {out_path}")


def plot_overlay(feats_train, feats_test, feats_mytest, args, out_dir: Path):
    import umap
    all_feats = np.concatenate([feats_train, feats_test, feats_mytest], axis=0)
    n_train = len(feats_train)
    n_test = len(feats_test)
    n_mytest = len(feats_mytest)
    sources = (
        ["train"] * n_train + ["test"] * n_test + ["mytest"] * n_mytest
    )

    print(f"Joint UMAP: {n_train} train + {n_test} test + {n_mytest} mytest = {len(all_feats)} total")
    reducer = umap.UMAP(
        n_neighbors=min(args.umap_n_neighbors, len(all_feats) - 1),
        min_dist=args.umap_min_dist,
        n_components=2,
        random_state=42,
        verbose=True,
    )
    coords = reducer.fit_transform(all_feats)

    coords_train = coords[:n_train]
    coords_test = coords[n_train:n_train + n_test]
    coords_mytest = coords[n_train + n_test:]

    fig, ax = plt.subplots(figsize=(14, 10))

    ax.scatter(coords_mytest[:, 0], coords_mytest[:, 1], c="orange", s=4, alpha=0.4, label=f"mytest ({n_mytest})", zorder=1)
    ax.scatter(coords_train[:, 0], coords_train[:, 1], c="steelblue", s=4, alpha=0.4, label=f"train ({n_train})", zorder=2)
    ax.scatter(coords_test[:, 0], coords_test[:, 1], c="green", s=25, alpha=0.85, edgecolors="darkgreen", linewidth=0.5, label=f"test ({n_test})", zorder=3)

    ax.set_xlabel("UMAP 1")
    ax.set_ylabel("UMAP 2")
    ax.set_title(f"DINOv2 UMAP overlay: train + test + mytest\n({n_train} + {n_test} + {n_mytest} images)")
    ax.legend(markerscale=3, fontsize=9, loc="upper left", bbox_to_anchor=(1.01, 1))
    fig.tight_layout()
    out_path = out_dir / "dinov2_overlay_train_test_mytest.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-dir", type=Path, default=Path("data/train_images/train_images"))
    parser.add_argument("--test-dir", type=Path, default=Path("data/test_images/test_images"))
    parser.add_argument("--mytest-dir", type=Path, default=Path("mytest"))
    parser.add_argument("--dino-model", type=str, default="vit_base_patch14_dinov2")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--min-cluster-size", type=int, default=10)
    parser.add_argument("--min-samples", type=int, default=5)
    parser.add_argument("--umap-n-neighbors", type=int, default=30)
    parser.add_argument("--umap-min-dist", type=float, default=0.0)
    parser.add_argument("--out-dir", type=Path, default=Path("analysis/data-analysis/outputs"))
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)

    train_feat_path = args.out_dir / "features_train.npy"
    test_feat_path = args.out_dir / "features_test.npy"
    mytest_feat_path = args.out_dir / "features_mytest.npy"

    if train_feat_path.exists():
        print(f"Loading cached train features from {train_feat_path}")
        features_train = np.load(train_feat_path)
    else:
        train_paths = sorted(
            str(p) for p in args.train_dir.iterdir()
            if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES
        )
        print(f"Extracting train features ({len(train_paths)} images)...")
        features_train = extract_dino_features(
            train_paths, args.dino_model, args.batch_size, args.num_workers, args.device, "DINOv2 train"
        )
        np.save(train_feat_path, features_train)
        print(f"Train features: {features_train.shape}")

    if test_feat_path.exists():
        print(f"Loading cached test features from {test_feat_path}")
        features_test = np.load(test_feat_path)
    else:
        test_paths = sorted(
            str(p) for p in args.test_dir.iterdir()
            if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES
        )
        print(f"Extracting test features ({len(test_paths)} images)...")
        features_test = extract_dino_features(
            test_paths, args.dino_model, args.batch_size, args.num_workers, args.device, "DINOv2 test"
        )
        np.save(test_feat_path, features_test)
        print(f"Test features: {features_test.shape}")

    if mytest_feat_path.exists():
        print(f"Loading cached mytest features from {mytest_feat_path}")
        features_mytest = np.load(mytest_feat_path)
    else:
        mytest_paths: list[str] = []
        for label_name in ("meteorite", "rock"):
            label_dir = args.mytest_dir / label_name
            if not label_dir.is_dir():
                continue
            for p in sorted(label_dir.iterdir()):
                if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES:
                    mytest_paths.append(str(p))
        print(f"Extracting mytest features ({len(mytest_paths)} images)...")
        features_mytest = extract_dino_features(
            mytest_paths, args.dino_model, args.batch_size, args.num_workers, args.device, "DINOv2 mytest"
        )
        np.save(mytest_feat_path, features_mytest)
        print(f"Mytest features: {features_mytest.shape}")

    print("\n=== Mytest standalone clustering ===")
    run_mytest_clustering(features_mytest, args, args.out_dir)

    print("\n=== Overlay: train + test + mytest ===")
    plot_overlay(features_train, features_test, features_mytest, args, args.out_dir)


if __name__ == "__main__":
    main()
