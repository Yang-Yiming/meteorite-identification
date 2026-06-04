"""Shared utilities for DINOv2 clustering + UMAP visualization."""

from __future__ import annotations

import argparse
from pathlib import Path

import hdbscan
import matplotlib.pyplot as plt
import numpy as np
import timm
import torch
import umap
from matplotlib.lines import Line2D
from PIL import Image, ImageOps
from timm.data import create_transform, resolve_model_data_config
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


# ---------------------------------------------------------------------------
# Image helpers
# ---------------------------------------------------------------------------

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


def list_images(image_dir: Path) -> list[Path]:
    """Return sorted list of image paths in *image_dir*."""
    return sorted(
        p for p in image_dir.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES
    )


def detect_masks(image_paths: list[Path], sam_output_dir: Path) -> list[bool]:
    """Return has_mask bool for each image (True if _nomask.done does NOT exist)."""
    return [
        not (sam_output_dir / f"{p.stem}_nomask.done").exists()
        for p in image_paths
    ]


# ---------------------------------------------------------------------------
# Feature extraction
# ---------------------------------------------------------------------------

def extract_dino_features(
    dataset: Dataset,
    model_name: str,
    batch_size: int,
    num_workers: int,
    device: str,
    desc: str = "DINOv2 features",
) -> np.ndarray:
    """Extract DINOv2 features from a fully-constructed Dataset. Returns (N, D) float32."""
    n = len(dataset)
    torch_device = torch.device(device)
    model = timm.create_model(model_name, pretrained=True, num_classes=0)
    model.eval().to(torch_device)

    loader = DataLoader(
        dataset, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=torch_device.type == "cuda",
    )
    features: list[np.ndarray] = [None] * n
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


def make_transform(model_name: str, device: str):
    """Return the DINOv2 eval transform for *model_name*."""
    torch_device = torch.device(device)
    model = timm.create_model(model_name, pretrained=True, num_classes=0)
    model.eval().to(torch_device)
    data_config = resolve_model_data_config(model)
    return create_transform(**data_config, is_training=False)


# ---------------------------------------------------------------------------
# UMAP / HDBSCAN
# ---------------------------------------------------------------------------

def umap_reduce(
    features: np.ndarray,
    n_components: int = 2,
    n_neighbors: int = 30,
    min_dist: float = 0.0,
    random_state: int = 42,
    verbose: bool = True,
) -> np.ndarray:
    reducer = umap.UMAP(
        n_neighbors=min(n_neighbors, len(features) - 1),
        min_dist=min_dist,
        n_components=n_components,
        random_state=random_state,
        verbose=verbose,
    )
    return reducer.fit_transform(features)


def hdbscan_cluster(
    features: np.ndarray,
    min_cluster_size: int = 80,
    min_samples: int = 5,
) -> np.ndarray:
    clusterer = hdbscan.HDBSCAN(
        min_cluster_size=min_cluster_size,
        min_samples=min_samples,
    )
    return clusterer.fit_predict(features)


def cluster_stats(labels: np.ndarray) -> tuple[int, int]:
    n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
    n_noise = int(np.sum(labels == -1))
    return n_clusters, n_noise


def get_cluster_colors(
    labels: np.ndarray, cmap_name: str = "tab20"
) -> dict[int, tuple]:
    """Return {label: (r,g,b,a)} colour dict for each unique label."""
    unique_labels = sorted(set(labels))
    cmap = plt.colormaps.get_cmap(cmap_name)
    n = len(unique_labels)
    colors = {}
    for i, label in enumerate(unique_labels):
        if label == -1:
            colors[label] = (0.5, 0.5, 0.5, 0.3)
        elif n == 1:
            colors[label] = cmap(0.5)
        else:
            colors[label] = cmap(i / (n - 1))
    return colors


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def scatter_by_label(
    ax: plt.Axes,
    coords: np.ndarray,
    labels: np.ndarray,
    colors: dict[int, tuple],
    marker: str = "o",
    s: float = 6,
    alpha: float = 0.5,
    mask: np.ndarray | None = None,
    suffix: str = "",
) -> None:
    """Scatter points grouped by cluster label.

    *mask* can be a boolean array (same length as *labels*) or an index array
    of valid positions.  If None all points are drawn.  *suffix* is appended to
    legend labels.
    """
    if mask is not None and mask.dtype != bool:
        valid = np.zeros(len(labels), dtype=bool)
        valid[mask] = True
        mask = valid
    elif mask is None:
        mask = np.ones(len(labels), dtype=bool)

    for label in sorted(set(labels)):
        idx = np.where(mask & (labels == label))[0]
        if len(idx) == 0:
            continue
        name = f"Cluster {label}" if label != -1 else "Noise"
        ax.scatter(
            coords[idx, 0], coords[idx, 1],
            c=[colors[label]], s=s, alpha=alpha, marker=marker,
            label=f"{name}{suffix}",
        )


def scatter_source(
    ax: plt.Axes,
    coords: np.ndarray,
    indices: np.ndarray,
    color: str,
    label: str,
    marker: str = "o",
    s: float = 20,
    alpha: float = 0.85,
    zorder: int = 5,
    **kwargs,
) -> None:
    """Scatter a single group of points with distinct style."""
    if len(indices) == 0:
        return
    ax.scatter(
        coords[indices, 0], coords[indices, 1],
        c=color, s=s, alpha=alpha, marker=marker, label=label,
        zorder=zorder, **kwargs,
    )


def cluster_legend_handles(
    colors: dict[int, tuple],
    source_labels: list[tuple[str, str]] | None = None,
) -> list:
    """Build legend handles: cluster colours + optional source markers.

    *source_labels* is a list of (label, marker_style_description) tuples.
    """
    handles = []
    for label in sorted(colors):
        if label == -1:
            continue
        handles.append(
            Line2D([0], [0], marker="s", color=colors[label], linestyle="",
                    markersize=8, label=f"Cluster {label}")
        )
    if source_labels:
        for lbl, marker in source_labels:
            handles.append(
                Line2D([0], [0], marker=marker, color="gray", linestyle="",
                        markersize=6, label=lbl)
            )
    return handles


def save_fig(fig: plt.Figure, path: Path, dpi: int = 150) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi)
    plt.close(fig)
    print(f"Saved {path}")


# ---------------------------------------------------------------------------
# Common argparse helpers
# ---------------------------------------------------------------------------

def add_common_args(parser: argparse.ArgumentParser, mcs_default: int = 80) -> None:
    parser.add_argument("--dino-model", type=str, default="vit_base_patch14_dinov2")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--min-cluster-size", type=int, default=mcs_default)
    parser.add_argument("--min-samples", type=int, default=5)
    parser.add_argument("--umap-n-neighbors", type=int, default=30)
    parser.add_argument("--umap-min-dist", type=float, default=0.0)
    parser.add_argument("--umap15d-components", type=int, default=15)
    parser.add_argument("--random-state", type=int, default=42)
