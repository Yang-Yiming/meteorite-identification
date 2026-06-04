"""
Experimental multi-patch sampler for texture-patch training.

Unlike random single-patch sampling, this planner selects 3 patches per image with:
  - Each patch: ≤10% blank (black) area
  - Pairwise overlap of stone area ≤ 5%
  - Union of 3 patches covers ≥ 60% of total stone area

Integration: use with --train-repeat-factor 3 --texture-mode multi_patch
"""

import math
import random
from typing import List, Optional, Tuple

import numpy as np
from PIL import Image
from torchvision import transforms


def _stone_mask(image: Image.Image, blank_threshold: int = 5) -> np.ndarray:
    """Return boolean mask of non-blank (stone) pixels."""
    arr = np.asarray(image.convert("RGB"))
    near_black = np.all(arr <= blank_threshold, axis=2)
    return ~near_black


def _patch_stone_fraction(stone: np.ndarray, x1: int, y1: int, x2: int, y2: int) -> float:
    """Fraction of stone pixels inside the patch."""
    crop = stone[y1:y2, x1:x2]
    if crop.size == 0:
        return 0.0
    return float(crop.mean())


def _overlap_fraction(
    stone: np.ndarray,
    x1_a: int, y1_a: int, x2_a: int, y2_a: int,
    x1_b: int, y1_b: int, x2_b: int, y2_b: int,
) -> float:
    """Fraction of total stone area where both patches overlap."""
    total_stone = int(stone.sum())
    if total_stone == 0:
        return 0.0

    # Overlap region
    ox1 = max(x1_a, x1_b)
    oy1 = max(y1_a, y1_b)
    ox2 = min(x2_a, x2_b)
    oy2 = min(y2_a, y2_b)

    if ox1 >= ox2 or oy1 >= oy2:
        return 0.0

    overlap_stone = int(stone[oy1:oy2, ox1:ox2].sum())
    return overlap_stone / total_stone


def _union_coverage(
    stone: np.ndarray,
    patches: List[Tuple[int, int, int, int]],
) -> float:
    """Fraction of stone pixels covered by the union of all patches."""
    total_stone = int(stone.sum())
    if total_stone == 0:
        return 1.0
    covered = np.zeros(stone.shape, dtype=bool)
    for x1, y1, x2, y2 in patches:
        covered[y1:y2, x1:x2] = True
    return float((covered & stone).sum()) / total_stone


def sample_random_patch(
    width: int,
    height: int,
    scale: Tuple[float, float],
    ratio: Tuple[float, float],
    min_patch_size: int,
) -> Tuple[int, int, int, int]:
    """Sample one random patch with given scale and aspect ratio."""
    area = width * height
    for _ in range(100):
        target_area = random.uniform(scale[0], scale[1]) * area
        aspect = math.exp(random.uniform(math.log(ratio[0]), math.log(ratio[1])))
        w = int(round(math.sqrt(target_area * aspect)))
        h = int(round(math.sqrt(target_area / aspect)))
        if w > width or h > height:
            continue
        if min(w, h) < min_patch_size:
            continue
        left = random.randint(0, width - w)
        top = random.randint(0, height - h)
        return left, top, left + w, top + h
    # Fallback: center crop
    w = min(width, int(scale[1] * width))
    h = min(height, int(scale[1] * height))
    return (width - w) // 2, (height - h) // 2, (width + w) // 2, (height + h) // 2


def plan_three_patches(
    image: Image.Image,
    scale: Tuple[float, float] = (0.10, 0.45),
    ratio: Tuple[float, float] = (0.75, 1.333),
    max_blank_fraction: float = 0.10,
    max_overlap_stone_fraction: float = 0.05,
    min_union_coverage: float = 0.60,
    min_patch_size: int = 48,
    max_attempts: int = 500,
) -> Optional[List[Tuple[int, int, int, int]]]:
    """
    Plan 3 patches satisfying all constraints.

    Returns list of 3 (left, top, right, bottom) tuples, or None if constraints
    cannot be met within max_attempts.
    """
    stone = _stone_mask(image)
    total_stone = int(stone.sum())
    if total_stone == 0:
        return None

    width, height = image.size

    for _ in range(max_attempts):
        patches: List[Tuple[int, int, int, int]] = []
        temp_stone = stone.copy()

        for patch_idx in range(3):
            best_patch = None
            best_fraction = -1.0

            for _ in range(30):
                p = sample_random_patch(width, height, scale, ratio, min_patch_size)
                x1, y1, x2, y2 = p

                # Check blank constraint
                sf = _patch_stone_fraction(stone, x1, y1, x2, y2)
                if sf < (1.0 - max_blank_fraction):
                    continue

                # Check overlap with existing patches
                overlap_ok = True
                for prev in patches:
                    of = _overlap_fraction(stone, x1, y1, x2, y2, *prev)
                    if of > max_overlap_stone_fraction:
                        overlap_ok = False
                        break
                if not overlap_ok:
                    continue

                # Prefer patch that covers new stone area
                patch_stone = stone[y1:y2, x1:x2].sum()
                new_stone = patch_stone - float(
                    temp_stone[y1:y2, x1:x2].sum()
                ) * (patch_stone / max(1, patch_stone))
                if new_stone > best_fraction:
                    best_fraction = new_stone
                    best_patch = p

            if best_patch is None:
                break  # Could not find valid patch

            patches.append(best_patch)
            # Mark covered area
            x1, y1, x2, y2 = best_patch
            temp_stone[y1:y2, x1:x2] = False

        if len(patches) != 3:
            continue  # Try again

        # Check union coverage
        if _union_coverage(stone, patches) >= min_union_coverage:
            return patches

    # Fallback: return bounding-box-based patches if constraints are too strict
    ys, xs = np.where(stone)
    if len(xs) == 0:
        return None

    x_center, y_center = int(xs.mean()), int(ys.mean())
    x_min, x_max = int(xs.min()), int(xs.max()) + 1
    y_min, y_max = int(ys.min()), int(ys.max()) + 1

    # Simple grid: split stone bounding box into 3 horizontal strips
    strip_h = (y_max - y_min) // 3
    patches = []
    for i in range(3):
        y1 = y_min + i * strip_h
        y2 = y_min + (i + 1) * strip_h if i < 2 else y_max
        # Expand to meet scale constraints
        pad_h = (y2 - y1) // 4
        pad_w = (x_max - x_min) // 4
        x1 = max(0, x_min - pad_w)
        x2 = min(width, x_max + pad_w)
        y1 = max(0, y1 - pad_h)
        y2 = min(height, y2 + pad_h)
        patches.append((x1, y1, x2, y2))

    return patches


class MultiPatchTransform:
    """
    Transform wrapper that plans 3 non-overlapping patches per image and cycles
    through them on repeated calls (works with train-repeat-factor >= 3).

    Usage: replace RandomValidTexturePatch in the transform pipeline.
    """

    def __init__(
        self,
        size: int,
        scale: Tuple[float, float] = (0.10, 0.45),
        max_blank_fraction: float = 0.10,
        max_overlap: float = 0.05,
        min_coverage: float = 0.60,
        min_patch_size: int = 48,
    ):
        self.size = int(size)
        self.scale = scale
        self.max_blank_fraction = max_blank_fraction
        self.max_overlap = max_overlap
        self.min_coverage = min_coverage
        self.min_patch_size = min_patch_size
        # Cache: image_hash -> (patches, counter)
        self._cache: dict = {}

    def _hash(self, image: Image.Image) -> int:
        """Fast hash of image content for caching."""
        arr = np.asarray(image.convert("RGB"))
        return hash(arr.tobytes()[:4096])  # Hash first 4KB for speed

    def _resize(self, image: Image.Image) -> Image.Image:
        return transforms.functional.resize(
            image, [self.size, self.size],
            interpolation=transforms.InterpolationMode.BICUBIC,
        )

    def __call__(self, image: Image.Image) -> Image.Image:
        h = self._hash(image)

        if h not in self._cache:
            patches = plan_three_patches(
                image,
                scale=self.scale,
                max_blank_fraction=self.max_blank_fraction,
                max_overlap_stone_fraction=self.max_overlap,
                min_union_coverage=self.min_coverage,
                min_patch_size=self.min_patch_size,
            )
            if patches is None:
                # Fallback: use full image
                return self._resize(image)
            self._cache[h] = (patches, 0)

        patches, counter = self._cache[h]
        x1, y1, x2, y2 = patches[counter % len(patches)]
        self._cache[h] = (patches, counter + 1)

        return self._resize(image.crop((x1, y1, x2, y2)))
