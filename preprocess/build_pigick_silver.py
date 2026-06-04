#!/usr/bin/env python3
"""
Build silver_data/pigick from data/pigick raw images.

Pipeline:
1. Use SAM3 to extract masks (prompt: "The main stone or rock in picture")
2. If mask found: apply mask (background -> black), bbox crop with margin, resize to 288×288
3. If no mask: resize original directly to 288×288
"""

import os
import sys

# Fix NVRTC library path for CUDA driver 13.0 + torch cu128 compatibility
try:
    import nvidia.cuda_nvrtc

    _nvrtc_lib = os.path.join(nvidia.cuda_nvrtc.__path__[0], "lib")
    os.environ["LD_LIBRARY_PATH"] = (
        _nvrtc_lib + ":" + os.environ.get("LD_LIBRARY_PATH", "")
    )
except ImportError:
    pass

import numpy as np
import sam3
import torch
from pathlib import Path
from PIL import Image

from sam3 import build_sam3_image_model
from sam3.model.sam3_image_processor import Sam3Processor

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.autocast("cuda", dtype=torch.bfloat16).__enter__()
torch.inference_mode().__enter__()

SCRIPT_DIR = Path(__file__).resolve().parent
SAM3_DIR = Path(sam3.__file__).parent
BPE_PATH = str(SAM3_DIR / "assets" / "bpe_simple_vocab_16e6.txt.gz")
CHECKPOINT_PATH = str(SCRIPT_DIR / "sam" / "model_cache" / "facebook" / "sam3" / "sam3.pt")

PROMPT = "The main stone or rock in picture"
CONFIDENCE_THRESHOLD = 0.5
MARGIN = 0.10
TARGET_SIZE = 288
IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".bmp", ".tiff", ".webp", ".JPG", ".JPEG")

INPUT_DIR = Path(__file__).resolve().parents[1] / "data" / "pigick"
OUTPUT_DIR = Path(__file__).resolve().parents[1] / "silver_data" / "pigick"


def build_model():
    model = build_sam3_image_model(
        bpe_path=BPE_PATH,
        device="cuda",
        checkpoint_path=CHECKPOINT_PATH,
        load_from_HF=False,
    )
    processor = Sam3Processor(model, confidence_threshold=CONFIDENCE_THRESHOLD)
    return model, processor


def apply_mask_and_crop(image: Image.Image, mask: np.ndarray) -> Image.Image:
    img_np = np.array(image)
    binary_mask = (mask > 0.5).astype(np.uint8)
    masked = img_np.copy()
    masked[binary_mask == 0] = 0

    ys, xs = np.where(binary_mask > 0)
    if len(ys) == 0:
        return None

    y1, y2 = ys.min(), ys.max()
    x1, x2 = xs.min(), xs.max()
    h, w = img_np.shape[0], img_np.shape[1]

    bh = y2 - y1 + 1
    bw = x2 - x1 + 1
    pad_h = int(bh * MARGIN)
    pad_w = int(bw * MARGIN)
    y1 = max(0, y1 - pad_h)
    y2 = min(h - 1, y2 + pad_h)
    x1 = max(0, x1 - pad_w)
    x2 = min(w - 1, x2 + pad_w)

    cropped = masked[y1 : y2 + 1, x1 : x2 + 1]
    result = Image.fromarray(cropped).resize((TARGET_SIZE, TARGET_SIZE), Image.LANCZOS)
    return result


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Build silver_data/pigick")
    parser.add_argument(
        "--no-gpu", action="store_true", help="Skip SAM3 (only process nomask fallback)"
    )
    args = parser.parse_args()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    image_files = sorted(
        f for f in os.listdir(INPUT_DIR) if f.lower().endswith(IMAGE_EXTENSIONS)
    )
    print(f"Found {len(image_files)} images in {INPUT_DIR}")

    if args.no_gpu:
        processor = None
    else:
        print(f"Loading SAM3 model from {CHECKPOINT_PATH} ...")
        model, processor = build_model()

    with_mask = 0
    no_mask = 0

    for i, img_name in enumerate(image_files):
        img_path = INPUT_DIR / img_name
        stem = Path(img_name).stem

        print(f"[{i + 1}/{len(image_files)}] {img_name}", end=" ", flush=True)

        try:
            image = Image.open(img_path).convert("RGB")
        except Exception as e:
            print(f"ERROR: {e}")
            continue

        if processor is not None:
            state = processor.set_image(image)
            state = processor.set_text_prompt(prompt=PROMPT, state=state)
            masks = state.get("masks")
            scores = state.get("scores")

            if masks is not None and masks.numel() > 0:
                mask = masks[0].cpu().float().numpy().squeeze()
                score = float(scores[0])
                result = apply_mask_and_crop(image, mask)
                if result is not None:
                    out_path = OUTPUT_DIR / f"{stem}_masked.png"
                    result.save(out_path)
                    with_mask += 1
                    print(f"-> mask (score={score:.3f})")
                    continue
                else:
                    print("-> mask but empty bbox, fallback")

        out_path = OUTPUT_DIR / f"{stem}_nomask.png"
        resized = image.resize((TARGET_SIZE, TARGET_SIZE), Image.LANCZOS)
        resized.save(out_path)
        no_mask += 1
        print("-> no mask, resized original")

    print(f"\nDone. with_mask={with_mask}, no_mask={no_mask}")


if __name__ == "__main__":
    main()
