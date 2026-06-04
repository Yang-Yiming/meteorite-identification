#!/usr/bin/env python3
"""Compute Frechet Inception Distance (FID) between two image sets using DINOv2 features.

Supports:
  - CSV files with a 'path' column (e.g. output from build_testlike_val.py)
  - Directories of images
  - .npy files of pre-extracted embeddings

Usage:
  # Compare val candidates (from CSV) against test set (directory)
  python fid_score.py --set1 analysis/testlike/test_like_val_top.csv \
                       --set2 preprocess/bbox_crop/test

  # Compare two pre-extracted embedding files
  python fid_score.py --set1 embeddings_a.npy --set2 embeddings_b.npy
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import timm
import torch
from PIL import Image, ImageOps
from scipy.linalg import sqrtm
from timm.data import create_transform, resolve_model_data_config
from torch.utils.data import DataLoader, Dataset

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


class ImagePathDataset(Dataset):
    def __init__(self, paths: list[str], transform):
        self.paths = paths
        self.transform = transform

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, index: int):
        image = Image.open(self.paths[index]).convert("RGB")
        image = ImageOps.exif_transpose(image)
        return self.transform(image), index


def resolve_paths(source: str) -> list[str]:
    p = Path(source)
    if p.suffix == ".csv":
        df = pd.read_csv(p)
        return df["path"].astype(str).tolist()
    if p.suffix == ".npy":
        return None
    if p.is_dir():
        return sorted(
            str(f) for f in p.iterdir() if f.is_file() and f.suffix.lower() in IMAGE_SUFFIXES
        )
    return [source]


def extract_features(
    paths: list[str],
    model_name: str,
    batch_size: int,
    num_workers: int,
    device: str,
) -> np.ndarray:
    torch_device = torch.device(device)
    model = timm.create_model(model_name, pretrained=True, num_classes=0)
    model.eval().to(torch_device)
    data_config = resolve_model_data_config(model)
    transform = create_transform(**data_config, is_training=False)
    dataset = ImagePathDataset(paths, transform)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch_device.type == "cuda",
    )
    features = [None] * len(paths)
    autocast_enabled = torch_device.type == "cuda"
    with torch.no_grad():
        for images, indices in loader:
            images = images.to(torch_device)
            with torch.amp.autocast(device_type=torch_device.type, enabled=autocast_enabled):
                batch_features = model(images)
            batch_features = batch_features.detach().float().cpu().numpy()
            for row, index in zip(batch_features, indices.tolist()):
                features[index] = row
    return np.stack(features).astype(np.float64)


def load_embeddings(source: str, args: argparse.Namespace) -> np.ndarray:
    p = Path(source)
    if p.suffix == ".npy":
        return np.load(p).astype(np.float64)
    paths = resolve_paths(source)
    if not paths:
        raise ValueError(f"No images found in {source}")
    print(f"    {len(paths)} images")
    return extract_features(paths, args.model, args.batch_size, args.num_workers, args.device)


def frechet_distance(mu1: np.ndarray, sigma1: np.ndarray, mu2: np.ndarray, sigma2: np.ndarray) -> float:
    diff = float(np.sum((mu1 - mu2) ** 2))
    covmean = sqrtm(sigma1 @ sigma2)
    if np.iscomplexobj(covmean):
        covmean = covmean.real
    trace_term = float(np.trace(sigma1 + sigma2 - 2 * covmean))
    return diff + trace_term


def compute_fid(emb1: np.ndarray, emb2: np.ndarray, eps: float = 1e-6) -> dict:
    mu1 = emb1.mean(axis=0)
    sigma1 = np.cov(emb1, rowvar=False)
    mu2 = emb2.mean(axis=0)
    sigma2 = np.cov(emb2, rowvar=False)

    sigma1 += np.eye(sigma1.shape[0]) * eps
    sigma2 += np.eye(sigma2.shape[0]) * eps

    fid = frechet_distance(mu1, sigma1, mu2, sigma2)
    return {
        "fid": float(fid),
        "set1_size": emb1.shape[0],
        "set2_size": emb2.shape[0],
        "feature_dim": emb1.shape[1],
    }


def main():
    parser = argparse.ArgumentParser(description="Compute FID between two image sets via DINOv2 features")
    parser.add_argument("--set1", type=str, required=True, help="First set: CSV file, directory, .npy, or single image path")
    parser.add_argument("--set2", type=str, required=True, help="Second set: CSV file, directory, .npy, or single image path")
    parser.add_argument("--model", type=str, default="vit_base_patch14_dinov2", help="DINOv2 timm model name")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--save-embeddings", type=Path, default=None, help="Optional directory to save extracted embeddings")
    args = parser.parse_args()

    device_str = args.device
    print(f"Device: {device_str}")
    print(f"Model:  {args.model}")

    print(f"\nSet 1: {args.set1}")
    emb1 = load_embeddings(args.set1, args)
    print(f"    shape: {emb1.shape}")

    print(f"\nSet 2: {args.set2}")
    emb2 = load_embeddings(args.set2, args)
    print(f"    shape: {emb2.shape}")

    result = compute_fid(emb1, emb2)
    print(f"\n{'='*50}")
    print(f"FID = {result['fid']:.4f}")
    print(f"Set 1: {result['set1_size']} samples")
    print(f"Set 2: {result['set2_size']} samples")
    print(f"Feature dim: {result['feature_dim']}")
    print(f"{'='*50}")

    if args.save_embeddings is not None:
        args.save_embeddings.mkdir(parents=True, exist_ok=True)
        np.save(args.save_embeddings / "emb1.npy", emb1)
        np.save(args.save_embeddings / "emb2.npy", emb2)
        print(f"\nEmbeddings saved to {args.save_embeddings}")


if __name__ == "__main__":
    main()
