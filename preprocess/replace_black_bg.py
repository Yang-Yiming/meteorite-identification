#!/usr/bin/env python3
"""Replace black (near-zero) background pixels with white in bbox_crop_masked images."""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image

THRESHOLD = 10  # pixels with all channels < THRESHOLD are considered "black background"


def process_image(src: Path, dst: Path) -> None:
    img = Image.open(src).convert("RGB")
    arr = np.array(img)
    is_black = (arr < THRESHOLD).all(axis=2)
    arr[is_black] = [255, 255, 255]
    Image.fromarray(arr).save(dst)


def main():
    parser = argparse.ArgumentParser(description="Replace black background with white")
    parser.add_argument("--src", type=Path, required=True, help="Source directory (e.g. preprocess/bbox_crop_masked)")
    parser.add_argument("--dst", type=Path, required=True, help="Destination directory")
    args = parser.parse_args()

    for split in ("train", "myval", "test"):
        src_dir = args.src / split
        if not src_dir.is_dir():
            print(f"Skip {split}: not found")
            continue
        dst_dir = args.dst / split
        dst_dir.mkdir(parents=True, exist_ok=True)
        count = 0
        for path in sorted(src_dir.glob("*.png")):
            process_image(path, dst_dir / path.name)
            count += 1
        print(f"{split}: {count} images processed")


if __name__ == "__main__":
    main()
