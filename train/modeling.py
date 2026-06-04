import math
import random
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import timm
from timm.data import resolve_model_data_config
from torchvision import transforms


def find_backbone_blocks(backbone: nn.Module):
    candidates = []
    for module_name, module in backbone.named_modules():
        for attr in ("stages", "features", "blocks", "layer", "layers"):
            if not hasattr(module, attr):
                continue
            blocks = getattr(module, attr)
            if not isinstance(blocks, (nn.ModuleList, nn.Sequential, list, tuple)):
                continue
            if len(blocks) == 0 or not all(isinstance(block, nn.Module) for block in blocks):
                continue
            full_name = f"{module_name}.{attr}" if module_name else attr
            candidates.append((full_name, blocks))

    if not candidates:
        return None, None

    candidates.sort(key=lambda item: len(item[1]), reverse=True)
    return candidates[0]


def extract_backbone_state_dict(raw_state_dict: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    candidate_roots = ("backbone.", "model.backbone.", "module.backbone.", "encoder.", "model.encoder.")
    for prefix in candidate_roots:
        filtered = {
            key[len(prefix):]: value
            for key, value in raw_state_dict.items()
            if key.startswith(prefix)
        }
        if filtered:
            return filtered
    return raw_state_dict


def load_backbone(
    backbone_name: str,
    backbone_checkpoint: Optional[Path] = None,
    pretrained: bool = True,
    drop_path_rate: float = 0.0,
    img_size: int = 224,
) -> nn.Module:
    kwargs = dict(num_classes=0, drop_path_rate=drop_path_rate)
    if "vit_" in backbone_name:
        kwargs["img_size"] = img_size
    backbone = timm.create_model(backbone_name, pretrained=pretrained and backbone_checkpoint is None, **kwargs)

    if backbone_checkpoint is None:
        return backbone

    checkpoint = torch.load(backbone_checkpoint, map_location="cpu")
    if isinstance(checkpoint, dict):
        if "state_dict" in checkpoint and isinstance(checkpoint["state_dict"], dict):
            checkpoint = checkpoint["state_dict"]
        elif "model" in checkpoint and isinstance(checkpoint["model"], dict):
            checkpoint = checkpoint["model"]
    if not isinstance(checkpoint, dict):
        raise RuntimeError(f"Unsupported checkpoint format: {backbone_checkpoint}")

    checkpoint = extract_backbone_state_dict(checkpoint)
    missing, unexpected = backbone.load_state_dict(checkpoint, strict=False)
    print(
        "Loaded backbone checkpoint file",
        f"| missing_keys={len(missing)}",
        f"| unexpected_keys={len(unexpected)}",
    )
    return backbone


def freeze_backbone_for_head_only(backbone: nn.Module) -> None:
    for param in backbone.parameters():
        param.requires_grad = False


def unfreeze_backbone_all(backbone: nn.Module) -> None:
    for param in backbone.parameters():
        param.requires_grad = True


def build_backbone_llrd_param_groups(
    backbone: nn.Module,
    backbone_lr: float,
    llrd_decay: float,
) -> List[Dict[str, object]]:
    block_container_name, blocks = find_backbone_blocks(backbone)
    if blocks is None:
        return [{"params": [p for p in backbone.parameters() if p.requires_grad], "lr": backbone_lr}]

    layer_id_by_param_name: Dict[str, int] = {}
    for layer_id, block in enumerate(blocks, start=1):
        for name, _ in block.named_parameters(prefix="", recurse=True):
            full_name = f"{block_container_name}.{layer_id - 1}.{name}" if name else f"{block_container_name}.{layer_id - 1}"
            layer_id_by_param_name[full_name] = layer_id

    max_layer_id = len(blocks)
    grouped_params: Dict[int, List[nn.Parameter]] = {}
    for name, parameter in backbone.named_parameters():
        if not parameter.requires_grad:
            continue
        layer_id = layer_id_by_param_name.get(name, 0)
        grouped_params.setdefault(layer_id, []).append(parameter)

    param_groups: List[Dict[str, object]] = []
    for layer_id in sorted(grouped_params.keys()):
        lr_scale_power = max_layer_id - layer_id
        scaled_lr = backbone_lr * (llrd_decay ** lr_scale_power)
        param_groups.append(
            {
                "params": grouped_params[layer_id],
                "lr": scaled_lr,
                "group_type": "backbone",
                "layer_id": layer_id,
            }
        )
    return param_groups


def resolve_backbone_data_settings(backbone: nn.Module) -> Tuple[int, List[float], List[float]]:
    data_config = resolve_model_data_config(backbone)
    input_size = data_config.get("input_size", (3, 224, 224))
    image_size = int(input_size[-1])
    image_mean = [float(v) for v in data_config.get("mean", (0.485, 0.456, 0.406))]
    image_std = [float(v) for v in data_config.get("std", (0.229, 0.224, 0.225))]
    return image_size, image_mean, image_std


class ConvNeXtClassifier(nn.Module):
    def __init__(
        self,
        backbone_name: str,
        backbone_checkpoint: Optional[Path],
        num_classes: int,
        dropout: float,
        pretrained_backbone: bool = True,
        drop_path_rate: float = 0.0,
        img_size: int = 224,
    ) -> None:
        super().__init__()
        self.backbone_name = backbone_name
        self.backbone = load_backbone(
            backbone_name=backbone_name,
            backbone_checkpoint=backbone_checkpoint,
            pretrained=pretrained_backbone,
            drop_path_rate=drop_path_rate,
            img_size=img_size,
        )
        hidden_size = int(getattr(self.backbone, "num_features"))
        output_dim = 1 if int(num_classes) == 1 else int(num_classes)
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_size, output_dim),
        )

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        features = self.backbone(pixel_values)
        return self.classifier(features)



class RandomValidTexturePatch:
    def __init__(
        self,
        size: int,
        scale: Tuple[float, float],
        ratio: Tuple[float, float] = (0.75, 1.3333333333333333),
        max_blank_fraction: float = 0.10,
        blank_threshold: int = 5,
        blank_high_threshold: int = 250,
        attempts: int = 50,
        min_patch_size: int = 64,
    ) -> None:
        self.size = int(size)
        self.scale = (float(scale[0]), float(scale[1]))
        self.ratio = (float(ratio[0]), float(ratio[1]))
        self.max_blank_fraction = float(max_blank_fraction)
        self.blank_threshold = int(blank_threshold)
        self.blank_high_threshold = int(blank_high_threshold)
        self.attempts = int(attempts)
        self.min_patch_size = int(min_patch_size)

    def _nonblank_mask(self, image) -> np.ndarray:
        array = np.asarray(image.convert("RGB"))
        near_black = np.all(array <= self.blank_threshold, axis=2)
        near_white = np.all(array >= self.blank_high_threshold, axis=2)
        return ~(near_black | near_white)

    def _resize(self, image):
        return transforms.functional.resize(
            image,
            [self.size, self.size],
            interpolation=transforms.InterpolationMode.BICUBIC,
        )

    def __call__(self, image):
        width, height = image.size
        area = width * height
        nonblank = self._nonblank_mask(image)
        min_log_ratio = math.log(self.ratio[0])
        max_log_ratio = math.log(self.ratio[1])

        for _ in range(max(1, self.attempts)):
            target_area = random.uniform(self.scale[0], self.scale[1]) * area
            aspect_ratio = math.exp(random.uniform(min_log_ratio, max_log_ratio))
            crop_w = int(round(math.sqrt(target_area * aspect_ratio)))
            crop_h = int(round(math.sqrt(target_area / aspect_ratio)))
            if crop_w > width or crop_h > height:
                continue
            if min(crop_w, crop_h) < self.min_patch_size:
                continue

            left = random.randint(0, width - crop_w)
            top = random.randint(0, height - crop_h)
            crop_nonblank = nonblank[top : top + crop_h, left : left + crop_w]
            blank_fraction = 1.0 - float(crop_nonblank.mean())
            if blank_fraction <= self.max_blank_fraction:
                return self._resize(image.crop((left, top, left + crop_w, top + crop_h)))

        ys, xs = np.where(nonblank)
        if len(xs) > 0 and len(ys) > 0:
            left = int(xs.min())
            right = int(xs.max()) + 1
            top = int(ys.min())
            bottom = int(ys.max()) + 1
            return self._resize(image.crop((left, top, right, bottom)))
        return self._resize(image)

def build_transforms(
    image_size: int,
    image_mean: List[float],
    image_std: List[float],
    hflip_prob: float,
    rotate_degrees: float,
    randaugment_n: int = 0,
    randaugment_m: int = 9,
    color_jitter_prob: float = 0.0,
    color_jitter_brightness: float = 0.4,
    color_jitter_contrast: float = 0.4,
    color_jitter_saturation: float = 0.4,
    color_jitter_hue: float = 0.1,
    texture_mode: str = "none",
    texture_crop_scale_min: float = 0.08,
    texture_crop_scale_max: float = 0.35,
    texture_vflip_prob: float = 0.0,
    texture_grayscale_prob: float = 0.0,
    texture_blur_prob: float = 0.0,
    texture_erasing_prob: float = 0.0,
    texture_max_blank_fraction: float = 0.10,
    texture_blank_threshold: int = 5,
    texture_blank_high_threshold: int = 250,
    texture_patch_attempts: int = 50,
    texture_min_patch_size: int = 64,
):
    train_ops = []
    if rotate_degrees > 0.0:
        train_ops.append(transforms.RandomRotation(degrees=(-rotate_degrees, rotate_degrees)))
    if texture_mode == "random_resized_crop":
        train_ops.extend([
            transforms.RandomResizedCrop(
                image_size,
                scale=(texture_crop_scale_min, texture_crop_scale_max),
                ratio=(0.75, 1.3333333333333333),
            ),
            transforms.RandomHorizontalFlip(p=hflip_prob),
        ])
        if texture_vflip_prob > 0.0:
            train_ops.append(transforms.RandomVerticalFlip(p=texture_vflip_prob))
    elif texture_mode == "valid_patch":
        train_ops.extend([
            RandomValidTexturePatch(
                image_size,
                scale=(texture_crop_scale_min, texture_crop_scale_max),
                max_blank_fraction=texture_max_blank_fraction,
                blank_threshold=texture_blank_threshold,
                blank_high_threshold=texture_blank_high_threshold,
                attempts=texture_patch_attempts,
                min_patch_size=texture_min_patch_size,
            ),
            transforms.RandomHorizontalFlip(p=hflip_prob),
        ])
        if texture_vflip_prob > 0.0:
            train_ops.append(transforms.RandomVerticalFlip(p=texture_vflip_prob))
    else:
        train_ops.extend([
            transforms.Resize((image_size, image_size)),
            transforms.RandomHorizontalFlip(p=hflip_prob),
        ])
    if randaugment_n > 0:
        train_ops.append(transforms.RandAugment(num_ops=randaugment_n, magnitude=randaugment_m))
    if texture_grayscale_prob > 0.0:
        train_ops.append(transforms.RandomGrayscale(p=texture_grayscale_prob))
    if texture_blur_prob > 0.0:
        kernel_size = max(3, int(round(image_size * 0.035)) | 1)
        train_ops.append(
            transforms.RandomApply(
                [transforms.GaussianBlur(kernel_size=kernel_size, sigma=(0.1, 2.0))],
                p=texture_blur_prob,
            )
        )
    if color_jitter_prob > 0.0:
        train_ops.append(
            transforms.RandomApply(
                [transforms.ColorJitter(
                    brightness=color_jitter_brightness,
                    contrast=color_jitter_contrast,
                    saturation=color_jitter_saturation,
                    hue=color_jitter_hue,
                )],
                p=color_jitter_prob,
            )
        )
    train_ops.extend(
        [
            transforms.ToTensor(),
            transforms.Normalize(mean=image_mean, std=image_std),
        ]
    )
    if texture_erasing_prob > 0.0:
        train_ops.append(
            transforms.RandomErasing(
                p=texture_erasing_prob,
                scale=(0.02, 0.18),
                ratio=(0.3, 3.3),
                value="random",
            )
        )
    train_transform = transforms.Compose(train_ops)
    eval_transform = transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=image_mean, std=image_std),
        ]
    )
    return train_transform, eval_transform

def create_optimizer(
    model: ConvNeXtClassifier,
    head_lr: float,
    backbone_lr: float,
    weight_decay: float,
    llrd_decay: float,
    optimizer_type: str = "adamw",
    momentum: float = 0.9,
):
    param_groups = build_backbone_llrd_param_groups(
        model.backbone,
        backbone_lr=backbone_lr,
        llrd_decay=llrd_decay,
    )
    head_params = [param for param in model.classifier.parameters() if param.requires_grad]
    param_groups.append({"params": head_params, "lr": head_lr, "group_type": "head"})
    if optimizer_type == "sgd":
        return torch.optim.SGD(
            param_groups,
            lr=head_lr,
            momentum=momentum,
            weight_decay=weight_decay,
            nesterov=True,
        )
    return torch.optim.AdamW(param_groups, weight_decay=weight_decay)
