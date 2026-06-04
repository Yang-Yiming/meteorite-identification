#!/usr/bin/env python3
"""
Experimental training entrypoint for MultiPatchTransform.

Runs train_finetune.main() but replaces RandomValidTexturePatch with
MultiPatchTransform (planned non-overlapping patches) when --train-repeat-factor >= 3.

Usage:
  python train/train_multi_patch.py \\
    --output-dir train/outputs/tex_multi \\
    --train-repeat-factor 3 \\
    --texture-mode valid_patch \\
    --texture-crop-scale-min 0.10 --texture-crop-scale-max 0.45 \\
    ... (other train_finetune args)
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torchvision.transforms as T

import train.modeling as modeling
from train.multi_patch_sampler import MultiPatchTransform
from train.modeling import RandomValidTexturePatch

_original_build = modeling.build_transforms


def _patched_build_transforms(*args, **kwargs):
    """Replace RandomValidTexturePatch with MultiPatchTransform."""
    train_tf, eval_tf = _original_build(*args, **kwargs)

    # Find and replace RandomValidTexturePatch in the train transform pipeline
    new_ops = []
    for op in train_tf.transforms:
        if isinstance(op, RandomValidTexturePatch):
            mp = MultiPatchTransform(
                size=op.size,
                scale=op.scale,
                max_blank_fraction=op.max_blank_fraction,
                min_patch_size=op.min_patch_size,
            )
            new_ops.append(mp)
        else:
            new_ops.append(op)
    train_tf = T.Compose(new_ops)
    return train_tf, eval_tf


modeling.build_transforms = _patched_build_transforms

from train.train_finetune import main

if __name__ == "__main__":
    main()
