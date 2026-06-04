#!/usr/bin/env python3
"""Build bbox-crop images from SAM masks.

For each mask image, find the bounding box of non-zero (stone) pixels,
add a margin, crop the original image to that bbox, resize to target size.

Output structure:
  preprocess/bbox_crop/
    train/       -> {stem}_mask_000.png  (for training pipeline compatibility)
    myval/       -> {stem}_mask_000.png
    test/        -> {stem}.jpg           (for --no-use-mask inference)
"""

import argparse
import os
import sys
from pathlib import Path

import numpy as np
from PIL import Image

MARGIN = 0.10
TARGET_SIZE = 288


def find_bbox(mask_path: Path) -> tuple | None:
    """Find bounding box of non-zero (stone) pixels. Returns (y1, y2, x1, x2) or None."""
    mask = Image.open(mask_path).convert("L")
    arr = np.array(mask)
    ys, xs = np.where(arr > 0)
    if len(ys) == 0:
        return None
    y1, y2 = ys.min(), ys.max()
    x1, x2 = xs.min(), xs.max()
    return y1, y2, x1, x2


def apply_margin(y1, y2, x1, x2, h, w, margin):
    """Apply margin to bbox, clamped to image bounds."""
    bh = y2 - y1 + 1
    bw = x2 - x1 + 1
    pad_h = int(bh * margin)
    pad_w = int(bw * margin)
    y1 = max(0, y1 - pad_h)
    y2 = min(h - 1, y2 + pad_h)
    x1 = max(0, x1 - pad_w)
    x2 = min(w - 1, x2 + pad_w)
    return y1, y2, x1, x2


def process_split(
    mask_dir: Path,
    original_dir: Path,
    output_dir: Path,
    target_size: int,
    margin: float,
    naming: str,  # "mask" or "original"
):
    """Process a single split (train/myval/test)."""
    output_dir.mkdir(parents=True, exist_ok=True)

    if not mask_dir.is_dir():
        print(f"  Mask dir not found: {mask_dir}, skipping")
        return

    mask_files = sorted(mask_dir.glob("*.png"))
    # Group by stem for multi-mask images (take first mask only)
    seen_stems = set()
    processed = 0
    skipped_no_bbox = 0
    skipped_no_original = 0

    for mask_path in mask_files:
        # Extract stem: "000062_mask_000.png" -> "000062"
        name = mask_path.stem  # e.g. "000062_mask_000"
        parts = name.split("_mask_")
        if len(parts) < 2:
            continue
        stem = parts[0]
        if stem in seen_stems:
            continue
        seen_stems.add(stem)

        # Find original image
        original_path = None
        for ext in (".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG"):
            candidate = original_dir / f"{stem}{ext}"
            if candidate.is_file():
                original_path = candidate
                break
        if original_path is None:
            skipped_no_original += 1
            continue

        # Find bbox from mask
        bbox = find_bbox(mask_path)
        if bbox is None:
            skipped_no_bbox += 1
            continue

        y1, y2, x1, x2 = bbox
        original = Image.open(original_path)
        w, h = original.size

        # Apply margin
        y1, y2, x1, x2 = apply_margin(y1, y2, x1, x2, h, w, margin)

        # Crop
        cropped = original.crop((x1, y1, x2 + 1, y2 + 1))

        # Resize
        cropped = cropped.resize((target_size, target_size), Image.LANCZOS)

        # Save
        if naming == "mask":
            out_name = f"{stem}_mask_000.png"
        else:
            out_name = f"{stem}.jpg"
        cropped.save(output_dir / out_name)
        processed += 1

    print(f"  Processed: {processed} | no_bbox: {skipped_no_bbox} | no_original: {skipped_no_original}")


def main():
    parser = argparse.ArgumentParser(description="Build bbox-crop images from SAM masks")
    parser.add_argument("--mask-root", type=Path, default=Path("preprocess/sam/output"))
    parser.add_argument("--train-original", type=Path, default=Path("data/train_images/train_images"))
    parser.add_argument("--myval-original", type=Path, default=Path("data/myval/images"))
    parser.add_argument("--test-original", type=Path, default=Path("data/test_images/test_images"))
    parser.add_argument("--output-root", type=Path, default=Path("preprocess/bbox_crop"))
    parser.add_argument("--target-size", type=int, default=TARGET_SIZE)
    parser.add_argument("--margin", type=float, default=MARGIN)
    args = parser.parse_args()

    # Train: mask naming for training pipeline
    print("=== Train ===")
    process_split(
        args.mask_root / "train",
        args.train_original,
        args.output_root / "train",
        args.target_size,
        args.margin,
        naming="mask",
    )

    # Myval: mask naming for validation pipeline
    print("=== Myval ===")
    process_split(
        args.mask_root / "myval",
        args.myval_original,
        args.output_root / "myval",
        args.target_size,
        args.margin,
        naming="mask",
    )

    # Test: original naming for --no-use-mask inference
    print("=== Test ===")
    process_split(
        args.mask_root / "test",
        args.test_original,
        args.output_root / "test",
        args.target_size,
        args.margin,
        naming="original",
    )


if __name__ == "__main__":
    main()
