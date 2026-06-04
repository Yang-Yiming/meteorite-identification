#!/usr/bin/env python3
"""Build silver_data/test/ from SAM masks + original test images.

For each original test image:
  - If a SAM mask exists: apply mask (non-stone → black), bbox-crop with margin, resize to 288.
  - If no mask: resize original directly to 288.
Output: silver_data/test/{id}.jpg
"""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image

MARGIN = 0.10
TARGET_SIZE = 288


def apply_mask_and_crop(mask_path: Path, orig_path: Path, output_path: Path) -> bool:
    mask = np.array(Image.open(mask_path).convert("L")) > 0
    orig = np.array(Image.open(orig_path).convert("RGB"))

    masked = orig.copy()
    masked[~mask] = 0  # non-stone → black

    ys, xs = np.where(mask)
    if len(ys) == 0:
        return False

    y1, y2 = ys.min(), ys.max()
    x1, x2 = xs.min(), xs.max()
    h, w = orig.shape[:2]

    bh, bw = y2 - y1 + 1, x2 - x1 + 1
    pad_h, pad_w = int(bh * MARGIN), int(bw * MARGIN)
    y1 = max(0, y1 - pad_h)
    y2 = min(h - 1, y2 + pad_h)
    x1 = max(0, x1 - pad_w)
    x2 = min(w - 1, x2 + pad_w)

    cropped = masked[y1 : y2 + 1, x1 : x2 + 1]
    Image.fromarray(cropped).resize((TARGET_SIZE, TARGET_SIZE), Image.LANCZOS).save(output_path)
    return True


def main():
    parser = argparse.ArgumentParser(description="Build silver_data/test/")
    parser.add_argument("--mask-dir", type=Path, default=Path("preprocess/sam/output/test"))
    parser.add_argument("--orig-dir", type=Path, default=Path("data/test_images/test_images"))
    parser.add_argument("--output-dir", type=Path, default=Path("silver_data/test"))
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)

    orig_files = sorted(args.orig_dir.glob("*"))
    orig_files = [f for f in orig_files if f.suffix.lower() in (".jpg", ".jpeg", ".png")]

    with_mask = 0
    no_mask = 0

    for orig_path in orig_files:
        stem = orig_path.stem
        mask_path = args.mask_dir / f"{stem}_mask_000.png"
        out_path = args.output_dir / f"{stem}.jpg"

        if mask_path.exists():
            ok = apply_mask_and_crop(mask_path, orig_path, out_path)
            if ok:
                with_mask += 1
                continue

        # No valid mask → resize original
        Image.open(orig_path).resize((TARGET_SIZE, TARGET_SIZE), Image.LANCZOS).save(out_path)
        no_mask += 1

    print(f"silver_data/test/ built: {with_mask} masked + crop, {no_mask} resized only")


if __name__ == "__main__":
    main()
