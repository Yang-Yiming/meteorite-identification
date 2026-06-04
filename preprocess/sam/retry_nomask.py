#!/usr/bin/env python3
"""
Re-run SAM3 on nomask training images with a more generic prompt.
Targets only images that have _nomask.done markers.
"""

import os
import sys
from pathlib import Path

# Fix NVRTC library path
_this_dir = os.path.dirname(os.path.abspath(__file__))
try:
    import nvidia.cuda_nvrtc
    _nvrtc_lib = os.path.join(nvidia.cuda_nvrtc.__path__[0], "lib")
    os.environ["LD_LIBRARY_PATH"] = _nvrtc_lib + ":" + os.environ.get("LD_LIBRARY_PATH", "")
except ImportError:
    pass

import numpy as np
import sam3
import torch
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
CHECKPOINT_PATH = str(SCRIPT_DIR / "model_cache" / "facebook" / "sam3" / "sam3.pt")

PROMPT = "the main object"
CONFIDENCE_THRESHOLD = 0.3  # Lower threshold since we're being more generic
TRAIN_IMAGES = SCRIPT_DIR / "data" / "train_images" / "train_images"
MASK_OUTPUT = SCRIPT_DIR / "output" / "train"


def main():
    print(f"Loading SAM3...")
    model = build_sam3_image_model(
        bpe_path=BPE_PATH, device="cuda", checkpoint_path=CHECKPOINT_PATH, load_from_HF=False
    )
    processor = Sam3Processor(model, confidence_threshold=CONFIDENCE_THRESHOLD)

    # Find nomask images
    nomask_markers = sorted(MASK_OUTPUT.glob("*_nomask.done"))
    print(f"Found {len(nomask_markers)} nomask markers")

    recovered = 0
    still_nomask = 0
    for i, marker in enumerate(nomask_markers):
        stem = marker.stem.replace("_nomask", "")
        # Find original image
        img_path = None
        for ext in (".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG"):
            candidate = TRAIN_IMAGES / f"{stem}{ext}"
            if candidate.is_file():
                img_path = candidate
                break
        if img_path is None:
            print(f"[{i+1}/{len(nomask_markers)}] {stem}: original image not found")
            continue

        print(f"[{i+1}/{len(nomask_markers)}] {stem}", end=" ", flush=True)
        try:
            image = Image.open(img_path).convert("RGB")
        except Exception as e:
            print(f"ERROR: {e}")
            continue

        state = processor.set_image(image)
        state = processor.set_text_prompt(prompt=PROMPT, state=state)
        masks = state.get("masks")
        scores = state.get("scores")

        if masks is None or masks.numel() == 0:
            print("no masks")
            still_nomask += 1
            continue

        masks_np = masks.cpu().float().numpy()
        scores_np = scores.cpu().float().numpy()
        print(f"{masks_np.shape[0]} mask(s), top={scores_np[0]:.3f}")

        # Save masks and remove nomask marker
        marker.unlink()
        for j in range(masks_np.shape[0]):
            mask = masks_np[j].squeeze()
            mask_img = (mask * 255).astype(np.uint8)
            out_path = MASK_OUTPUT / f"{stem}_mask_{j:03d}.png"
            Image.fromarray(mask_img).save(out_path)
        recovered += 1

    print(f"\nDone: recovered={recovered}, still_nomask={still_nomask}")


if __name__ == "__main__":
    main()
