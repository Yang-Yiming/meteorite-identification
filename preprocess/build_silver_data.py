#!/usr/bin/env python3
"""Build full silver_data/ from SAM masks + original images.
Pipeline: bbox-crop original → resize → apply mask (avoids resize artifacts at boundaries).
"""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image

MARGIN = 0.10
TARGET_SIZE = 288

SPLITS = {
    "train": {
        "mask_dir": "preprocess/sam/output/train",
        "orig_dir": "data/train_images/train_images",
        "naming": "mask",
    },
    "myval": {
        "mask_dir": "preprocess/sam/output/myval",
        "orig_dir": "data/myval/images",
        "naming": "mask",
    },
    "test": {
        "mask_dir": "preprocess/sam/output/test",
        "orig_dir": "data/test_images/test_images",
        "naming": "original",
    },
}


def process_image(mask_path: Path, orig_path: Path) -> np.ndarray | None:
    """Crop original using mask bbox, resize, THEN apply mask to black out background."""
    mask = np.array(Image.open(mask_path).convert("L")) > 0
    orig = np.array(Image.open(orig_path).convert("RGB"))
    h, w = orig.shape[:2]

    ys, xs = np.where(mask)
    if len(ys) == 0:
        return None

    # Bbox crop on ORIGINAL (no mask applied yet)
    y1, y2 = ys.min(), ys.max()
    x1, x2 = xs.min(), xs.max()
    bh, bw = y2 - y1 + 1, x2 - x1 + 1
    pad_h, pad_w = int(bh * MARGIN), int(bw * MARGIN)
    y1 = max(0, y1 - pad_h)
    y2 = min(h - 1, y2 + pad_h)
    x1 = max(0, x1 - pad_w)
    x2 = min(w - 1, x2 + pad_w)

    cropped_orig = orig[y1 : y2 + 1, x1 : x2 + 1]
    cropped_mask = mask[y1 : y2 + 1, x1 : x2 + 1]

    # Resize both
    resized_orig = np.array(
        Image.fromarray(cropped_orig).resize((TARGET_SIZE, TARGET_SIZE), Image.LANCZOS)
    )
    resized_mask = (
        Image.fromarray(cropped_mask.astype(np.uint8) * 255)
        .resize((TARGET_SIZE, TARGET_SIZE), Image.NEAREST)
    )
    resized_mask = np.array(resized_mask) > 128

    # Apply mask AFTER resize → clean black background
    resized_orig[~resized_mask] = 0
    return resized_orig


def process_split(name: str, cfg: dict, output_root: Path):
    mask_dir = Path(cfg["mask_dir"])
    orig_dir = Path(cfg["orig_dir"])
    out_dir = output_root / name
    out_dir.mkdir(parents=True, exist_ok=True)

    with_mask = 0
    no_mask = 0

    for orig_path in sorted(orig_dir.glob("*")):
        if orig_path.suffix.lower() not in (".jpg", ".jpeg", ".png"):
            continue
        stem = orig_path.stem
        mask_path = mask_dir / f"{stem}_mask_000.png"

        if cfg["naming"] == "mask":
            out_path = out_dir / f"{stem}_mask_000.png"
        else:
            out_path = out_dir / f"{stem}.jpg"

        if mask_path.exists():
            result = process_image(mask_path, orig_path)
            if result is not None:
                Image.fromarray(result).save(out_path)
                with_mask += 1
                continue

        # No valid mask → resize original
        Image.open(orig_path).resize(
            (TARGET_SIZE, TARGET_SIZE), Image.LANCZOS
        ).save(out_path)
        no_mask += 1

    print(f"  {name}: {with_mask} masked+crop, {no_mask} resized only")


def main():
    parser = argparse.ArgumentParser(description="Build full silver_data/")
    parser.add_argument("--output-root", type=Path, default=Path("silver_data"))
    args = parser.parse_args()

    for name, cfg in SPLITS.items():
        process_split(name, cfg, args.output_root)

    print("Done.")


if __name__ == "__main__":
    main()
