import math
from typing import Dict, List, Optional

import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from augmentations import apply_cutmix, apply_mixup
from calibration import (
    POSITIVE_LABEL,
    compute_binary_f1,
    compute_class_priors,
    summarize_priors,
)
from data import (
    MeteoriteDataset,
    build_image_index,
    build_mytest_dataframe,
    build_mask_image_index,
    build_pseudo_labeled_dataframe,
    filter_dataframe_by_skip_ids,
    stratified_group_split,
    stratified_split,
)
from modeling import (
    ConvNeXtClassifier,
    build_transforms,
    create_optimizer,
    freeze_backbone_for_head_only,
    resolve_backbone_data_settings,
    unfreeze_backbone_all,
)
from utils import (
    DEFAULT_MEAN,
    DEFAULT_STD,
    normalize_image_size,
    normalize_stats,
    parse_args,
    save_json,
    set_seed,
)
from wandb_utils import finish_wandb_run, init_wandb_run, update_wandb_summary
from ema import ModelEMA


def compute_grad_norm(parameters) -> float:
    total = 0.0
    for parameter in parameters:
        if parameter.grad is None:
            continue
        grad_norm = float(parameter.grad.detach().norm(2).item())
        total += grad_norm * grad_norm
    return math.sqrt(total)


def build_binary_targets(labels: torch.Tensor, smoothing: float = 0.0) -> torch.Tensor:
    targets = labels.to(dtype=torch.float32)
    if smoothing > 0.0:
        targets = targets * (1.0 - smoothing) + 0.5 * smoothing
    return targets.unsqueeze(1)


def binary_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    sample_weights: torch.Tensor | None = None,
) -> torch.Tensor:
    loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, targets, reduction="none").squeeze(1)
    if sample_weights is not None:
        loss = loss * sample_weights
    return loss.mean()


def binary_prob_pos(logits: torch.Tensor) -> torch.Tensor:
    if logits.shape[1] == 1:
        return torch.sigmoid(logits[:, 0])
    return torch.softmax(logits, dim=1)[:, POSITIVE_LABEL]


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    num_classes: int,
    optimizer: Optional[torch.optim.Optimizer] = None,
    cutmix_alpha: float = 0.0,
    cutmix_prob: float = 0.0,
    mixup_alpha: float = 0.0,
    mixup_prob: float = 0.0,
    label_smoothing: float = 0.0,
    wandb_run=None,
    stage: Optional[str] = None,
    epoch: Optional[int] = None,
    global_step: int = 0,
    log_interval: int = 0,
    max_grad_norm: float = 0.0,
    ema=None,
) -> Dict[str, object]:
    is_train = optimizer is not None
    model.train(mode=is_train)

    total_loss = 0.0
    total_correct = 0
    total_samples = 0
    cutmix_batches = 0
    mixup_batches = 0
    grad_norm_sum = 0.0
    grad_norm_steps = 0
    collected_labels: List[torch.Tensor] = []
    collected_probabilities: List[torch.Tensor] = []

    autocast_enabled = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=autocast_enabled) if is_train else None

    for pixel_values, labels, sample_weights in loader:
        pixel_values = pixel_values.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        sample_weights = sample_weights.to(device, non_blocking=True)

        targets = build_binary_targets(labels, smoothing=label_smoothing)
        if is_train:
            mixed_batch = apply_cutmix(
                pixel_values,
                labels,
                sample_weights,
                num_classes=2,
                alpha=cutmix_alpha,
                probability=cutmix_prob,
                smoothing=label_smoothing,
            )
            pixel_values = mixed_batch.pixel_values
            targets = mixed_batch.mixed_labels[:, POSITIVE_LABEL].unsqueeze(1)
            sample_weights = mixed_batch.sample_weights
            if mixed_batch.applied:
                cutmix_batches += 1

            mixed_batch2 = apply_mixup(
                pixel_values,
                labels,
                sample_weights,
                num_classes=2,
                alpha=mixup_alpha,
                probability=mixup_prob,
                smoothing=label_smoothing,
            )
            pixel_values = mixed_batch2.pixel_values
            targets = mixed_batch2.mixed_labels[:, POSITIVE_LABEL].unsqueeze(1)
            sample_weights = mixed_batch2.sample_weights
            if mixed_batch2.applied:
                mixup_batches += 1

            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(is_train):
            with torch.amp.autocast(device_type=device.type, enabled=autocast_enabled):
                logits = model(pixel_values)
                loss = binary_loss(logits, targets, sample_weights=sample_weights)

            if is_train:
                assert scaler is not None
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                if max_grad_norm > 0.0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
                batch_grad_norm = compute_grad_norm(model.parameters())
                grad_norm_sum += batch_grad_norm
                grad_norm_steps += 1
                scaler.step(optimizer)
                scaler.update()
                global_step += 1
                if ema is not None:
                    ema.update(model)
                if wandb_run is not None and log_interval > 0 and global_step % log_interval == 0:
                    wandb_run.log(
                        {
                            "epoch": int(epoch) if epoch is not None else 0,
                            "stage": stage,
                            "step": int(global_step),
                            "step/train/loss": float(loss.item()),
                            "step/train/grad_norm": float(batch_grad_norm),
                        },
                        step=global_step,
                    )

        prob_pos = binary_prob_pos(logits.detach())
        predictions = (prob_pos >= 0.5).to(torch.long)
        total_loss += loss.item() * labels.size(0)
        total_correct += (predictions == labels).sum().item()
        total_samples += labels.size(0)

        if not is_train:
            collected_labels.append(labels.detach().cpu())
            collected_probabilities.append(prob_pos.cpu())

    metrics: Dict[str, object] = {
        "loss": total_loss / max(1, total_samples),
        "accuracy": total_correct / max(1, total_samples),
    }
    if is_train:
        metrics["cutmix_batches"] = float(cutmix_batches)
        metrics["mixup_batches"] = float(mixup_batches)
        metrics["grad_norm"] = grad_norm_sum / max(1, grad_norm_steps)
        metrics["global_step"] = global_step
    else:
        metrics["labels"] = torch.cat(collected_labels) if collected_labels else torch.empty(0, dtype=torch.long)
        metrics["prob_pos"] = (
            torch.cat(collected_probabilities) if collected_probabilities else torch.empty(0, dtype=torch.float32)
        )
    return metrics


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    if args.head_only_epochs < 0:
        raise ValueError("--head-only-epochs must be >= 0.")
    if args.epochs < 0:
        raise ValueError("--epochs must be >= 0.")
    if not (0.0 < args.llrd_decay <= 1.0):
        raise ValueError("--llrd-decay must be in (0, 1].")
    if not (0.0 < args.train_sample_ratio <= 1.0):
        raise ValueError("--train-sample-ratio must be in (0, 1].")
    if args.train_repeat_factor < 1:
        raise ValueError("--train-repeat-factor must be >= 1.")
    if not (0.0 <= args.texture_max_blank_fraction < 1.0):
        raise ValueError("--texture-max-blank-fraction must be in [0, 1).")
    if not (0 <= args.texture_blank_threshold < args.texture_blank_high_threshold <= 255):
        raise ValueError("--texture-blank-threshold and --texture-blank-high-threshold must satisfy 0 <= low < high <= 255.")
    if args.texture_patch_attempts < 1:
        raise ValueError("--texture-patch-attempts must be >= 1.")
    if args.texture_min_patch_size < 1:
        raise ValueError("--texture-min-patch-size must be >= 1.")
    if args.log_interval <= 0:
        raise ValueError("--log-interval must be > 0.")
    if args.early_stop is not None and args.early_stop <= 0:
        raise ValueError("--early-stop must be > 0 when provided.")
    if args.pseudo_weight <= 0.0:
        raise ValueError("--pseudo-weight must be > 0.")
    if args.mytest_val_ratio < 0.0 or args.mytest_val_ratio >= 1.0:
        if args.mytest_val_ratio != 0.0:
            raise ValueError("--mytest-val-ratio must be in [0, 1).")
    if args.mytest_val_ratio > 0.0 and args.mytest_root is None:
        raise ValueError("--mytest-val-ratio requires --mytest-root.")
    if args.mytest_val_ratio > 0.0 and args.val_split_ratio > 0.0:
        raise ValueError("--mytest-val-ratio cannot be combined with --val-split-ratio.")
    labels_csv = args.labels_csv.resolve()
    val_root = args.val_root.expanduser().resolve()
    mytest_root = args.mytest_root.expanduser().resolve() if args.mytest_root is not None else None
    if mytest_root is not None and not mytest_root.is_dir():
        print(f"Warning: can't find mytest at {mytest_root}; continuing without mytest.")
        mytest_root = None

    val_labels_csv = args.val_labels_csv
    if val_labels_csv is None:
        val_labels_csv = val_root / "labels.csv"
    else:
        val_labels_csv = val_labels_csv.expanduser()
    val_labels_csv = val_labels_csv.resolve()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    mask_dir = args.mask_dir.resolve()
    mask_train_dir = mask_dir / "train"
    val_mask_dir = mask_dir / args.val_mask_split

    df = pd.read_csv(labels_csv)
    required_columns = {"id", "label"}
    if not required_columns.issubset(df.columns):
        raise ValueError(f"{labels_csv} must contain columns: {sorted(required_columns)}")
    raw_sample_count = len(df)

    cleaning_metadata: Dict[str, object] = {
        "enabled": False,
        "original_total_count": raw_sample_count,
        "skip_ids_txt": None,
        "requested_skip_count": 0,
        "matched_skip_count": 0,
        "unmatched_skip_count": 0,
        "remaining_total_count": raw_sample_count,
        "unmatched_examples": [],
    }
    if args.skip_image_ids_txt is not None:
        skip_ids_txt = args.skip_image_ids_txt.resolve()
        df, skip_stats = filter_dataframe_by_skip_ids(df, skip_ids_txt, id_column="id")
        cleaning_metadata = {
            "enabled": True,
            "original_total_count": raw_sample_count,
            **skip_stats,
        }
        print(
            "Data cleaning | "
            f"original_total={raw_sample_count} | "
            f"skipped={cleaning_metadata['matched_skip_count']} | "
            f"remaining_total={cleaning_metadata['remaining_total_count']}"
        )
        if cleaning_metadata["unmatched_skip_count"] > 0:
            print(
                "Data cleaning warning | "
                f"unmatched_skip_ids={cleaning_metadata['unmatched_skip_count']} | "
                f"examples={cleaning_metadata['unmatched_examples']}"
            )

    unique_labels = sorted(df["label"].unique().tolist())
    if len(unique_labels) != 2:
        raise ValueError("This training setup currently expects binary classification.")

    label_to_idx = {label: idx for idx, label in enumerate(unique_labels)}
    idx_to_label = {idx: label for label, idx in label_to_idx.items()}
    df["label_idx"] = df["label"].map(label_to_idx)
    if POSITIVE_LABEL not in idx_to_label:
        raise ValueError("This training setup assumes label index 1 is the meteorite class.")

    if args.train_sample_ratio < 1.0:
        train_df = df.sample(frac=args.train_sample_ratio, random_state=args.seed).reset_index(drop=True)
    else:
        train_df = df.copy().reset_index(drop=True)
    if "sample_weight" in train_df.columns:
        train_df["sample_weight"] = train_df["sample_weight"].astype(float)
    else:
        train_df["sample_weight"] = 1.0
    if not mask_train_dir.is_dir():
        raise FileNotFoundError(f"Mask train directory not found: {mask_train_dir}")
    mask_index, masked_ids, skipped_ids = build_mask_image_index(
        mask_train_dir, train_df["id"].astype(str).tolist()
    )
    if not masked_ids:
        raise RuntimeError("No mask images found for training set. Check mask/train/ directory.")
    train_df = train_df[train_df["id"].astype(str).isin(set(masked_ids))].reset_index(drop=True)
    train_image_index = mask_index
    print(
        f"Mask training | mask_dir={mask_train_dir} | "
        f"kept={len(masked_ids)} | skipped={len(skipped_ids)}"
    )

    mytest_metadata: Dict[str, object] = {
        "enabled": False,
        "root": None,
        "val_ratio": args.mytest_val_ratio,
        "split_strategy": args.mytest_val_strategy,
        "total_count": 0,
        "train_count": 0,
        "val_count": 0,
        "label_counts": {},
        "group_counts": {},
    }
    if mytest_root is not None:
        mytest_df, mytest_stats = build_mytest_dataframe(mytest_root)
        mytest_df["label_idx"] = mytest_df["label"].map(label_to_idx)
        if mytest_df["label_idx"].isna().any():
            missing_labels = sorted(mytest_df.loc[mytest_df["label_idx"].isna(), "label"].unique().tolist())
            raise ValueError(f"mytest labels contain unknown classes: {missing_labels}")
        mytest_df["label_idx"] = mytest_df["label_idx"].astype(int)
        mytest_image_index = build_image_index(mytest_root)
        missing_mytest_ids = [image_id for image_id in mytest_df["id"].astype(str).tolist() if image_id not in mytest_image_index]
        if missing_mytest_ids:
            raise RuntimeError(
                f"Missing mytest images under {mytest_root}; examples: {missing_mytest_ids[:5]}"
            )
        mytest_metadata.update(
            {
                "enabled": True,
                "root": str(mytest_root),
                "total_count": int(mytest_stats["total_count"]),
                "label_counts": mytest_stats["label_counts"],
                "group_counts": mytest_stats["group_counts"],
            }
        )
        if args.mytest_val_ratio > 0.0:
            if args.mytest_val_strategy == "group":
                mytest_train_df, mytest_val_df = stratified_group_split(
                    mytest_df,
                    label_column="label_idx",
                    group_column="mytest_group",
                    val_ratio=args.mytest_val_ratio,
                    seed=args.seed + 11,
                )
            else:
                mytest_train_df, mytest_val_df = stratified_split(
                    mytest_df,
                    label_column="label_idx",
                    val_ratio=args.mytest_val_ratio,
                    seed=args.seed + 11,
                )
            mytest_train_df = mytest_train_df.reset_index(drop=True)
            mytest_val_df = mytest_val_df.reset_index(drop=True)
            mytest_train_df["sample_weight"] = float(args.mytest_sample_weight)
            train_df = pd.concat([train_df, mytest_train_df[["id", "label", "label_idx", "sample_weight"]]], axis=0, ignore_index=True)
            train_image_index.update(mytest_image_index)
            val_df = mytest_val_df[["id", "label", "label_idx"]].copy()
            val_image_index = mytest_image_index
            mytest_metadata.update(
                {
                    "train_count": int(len(mytest_train_df)),
                    "val_count": int(len(mytest_val_df)),
                    "train_split_path": str(output_dir / "mytest_train_split.csv"),
                    "val_split_path": str(output_dir / "mytest_val_split.csv"),
                }
            )
            mytest_train_df.to_csv(output_dir / "mytest_train_split.csv", index=False)
            mytest_val_df.to_csv(output_dir / "mytest_val_split.csv", index=False)
            print(
                "mytest split | "
                f"root={mytest_root} | val_ratio={args.mytest_val_ratio:.4f} | "
                f"train_count={len(mytest_train_df)} | val_count={len(mytest_val_df)} | "
                f"strategy={args.mytest_val_strategy}"
            )
        else:
            mytest_train_df = mytest_df.copy().reset_index(drop=True)
            mytest_train_df["sample_weight"] = float(args.mytest_sample_weight)
            train_df = pd.concat([train_df, mytest_train_df[["id", "label", "label_idx", "sample_weight"]]], axis=0, ignore_index=True)
            train_image_index.update(mytest_image_index)
            mytest_metadata.update(
                {
                    "train_count": int(len(mytest_train_df)),
                    "val_count": 0,
                }
            )
            print(
                "mytest merged | "
                f"root={mytest_root} | train_count={len(mytest_train_df)} | "
                f"sample_weight={args.mytest_sample_weight:.4f}"
            )

    if args.val_split_ratio > 0.0:
        if not (0.0 < args.val_split_ratio < 1.0):
            raise ValueError("--val-split-ratio must be in (0, 1).")
        train_df, val_df = stratified_split(
            train_df,
            label_column="label_idx",
            val_ratio=args.val_split_ratio,
            seed=args.seed + 3,
        )
        train_df = train_df.reset_index(drop=True)
        val_df = val_df.reset_index(drop=True)
        val_image_index = train_image_index
        print(
            f"Val from train split | val_ratio={args.val_split_ratio:.4f} | "
            f"train_count={len(train_df)} | val_count={len(val_df)}"
        )
    if args.mytest_val_ratio <= 0.0 and args.pseudo_prob_csv is not None:
        pseudo_prob_csv = args.pseudo_prob_csv.resolve()
        pseudo_df = build_pseudo_labeled_dataframe(
            pseudo_prob_csv,
            confidence_threshold=args.pseudo_prop,
            positive_label=POSITIVE_LABEL,
        )
        if not pseudo_df.empty:
            pseudo_images_dir = args.pseudo_images_dir.resolve()
            pseudo_image_index = build_image_index(pseudo_images_dir)
            missing_pseudo_ids = [image_id for image_id in pseudo_df["id"].astype(str).tolist() if image_id not in pseudo_image_index]
            if missing_pseudo_ids:
                raise RuntimeError(
                    f"Missing pseudo-label images under {pseudo_images_dir}; examples: {missing_pseudo_ids[:5]}"
                )
            train_image_index.update(pseudo_image_index)
            pseudo_train_df = pseudo_df[["id", "label", "label_idx"]].copy()
            pseudo_train_df["sample_weight"] = float(args.pseudo_weight)
            train_df = pd.concat([train_df, pseudo_train_df], axis=0, ignore_index=True)
            print(
                "Pseudo-labeling | "
                f"file={pseudo_prob_csv} | threshold={args.pseudo_prop:.4f} | kept={len(pseudo_df)} | "
                f"pseudo_weight={args.pseudo_weight:.4f}"
            )

    if train_df["label_idx"].nunique() < 2:
        raise RuntimeError("Training set must contain both classes. Increase --train-sample-ratio or add pseudo labels.")

    if args.val_split_ratio <= 0.0 and args.mytest_val_ratio <= 0.0:
        if not val_mask_dir.is_dir():
            raise FileNotFoundError(f"Validation mask directory not found: {val_mask_dir}")
        val_df = pd.read_csv(val_labels_csv)
        if not required_columns.issubset(val_df.columns):
            raise ValueError(f"{val_labels_csv} must contain columns: {sorted(required_columns)}")
        val_df["label_idx"] = val_df["label"].map(label_to_idx)
        if val_df["label_idx"].isna().any():
            missing_labels = sorted(val_df.loc[val_df["label_idx"].isna(), "label"].unique().tolist())
            raise ValueError(f"Validation labels contain unknown classes: {missing_labels}")
        val_df["label_idx"] = val_df["label_idx"].astype(int)
        val_mask_index, val_masked_ids, val_skipped_ids = build_mask_image_index(
            val_mask_dir, val_df["id"].astype(str).tolist()
        )
        if not val_masked_ids:
            raise RuntimeError(f"No mask images found for validation set. Check {val_mask_dir}.")
        val_df = val_df[val_df["id"].astype(str).isin(set(val_masked_ids))].reset_index(drop=True)
        val_image_index = val_mask_index
        print(
            f"Mask validation | mask_dir={val_mask_dir} | "
            f"kept={len(val_masked_ids)} | skipped={len(val_skipped_ids)}"
        )

    missing_train_ids = [image_id for image_id in train_df["id"].astype(str).tolist() if image_id not in train_image_index]
    if missing_train_ids:
        raise RuntimeError(f"Missing train images after mask/pseudo indexing; examples: {missing_train_ids[:5]}")

    missing_val_ids = [image_id for image_id in val_df["id"].astype(str).tolist() if image_id not in val_image_index]
    if missing_val_ids:
        val_source = str(mask_train_dir) if args.val_split_ratio > 0.0 else str(val_mask_dir)
        raise RuntimeError(f"Missing val images under {val_source}; examples: {missing_val_ids[:5]}")

    csv_priors = compute_class_priors(df, label_column="label_idx", positive_label=POSITIVE_LABEL)
    train_priors = compute_class_priors(train_df, label_column="label_idx", positive_label=POSITIVE_LABEL)
    val_priors = compute_class_priors(val_df, label_column="label_idx", positive_label=POSITIVE_LABEL)
    print(
        "Split summary | "
        f"train_count={len(train_df)} train_neg_pos_ratio={train_priors['negative_to_positive_ratio']:.4f} | "
        f"val_count={len(val_df)} val_neg_pos_ratio={val_priors['negative_to_positive_ratio']:.4f} | "
        f"train_sample_ratio={args.train_sample_ratio:.4f} | val_metric=f1@0.5"
    )

    head_only_epochs = args.head_only_epochs
    finetune_epochs = args.epochs
    total_epochs = head_only_epochs + finetune_epochs
    if total_epochs <= 0:
        raise ValueError("Total epochs must be > 0. Adjust --head-only-epochs and/or --epochs.")

    image_size = args.image_size or 224
    model = ConvNeXtClassifier(
        backbone_name=args.backbone,
        backbone_checkpoint=args.backbone_checkpoint,
        num_classes=1,
        dropout=args.dropout,
        pretrained_backbone=not args.no_pretrained,
        drop_path_rate=args.drop_path_rate,
        img_size=image_size,
    )

    freeze_backbone_for_head_only(model.backbone)
    print(f"Stage head_only | trainable classifier only | epochs={head_only_epochs}")
    if finetune_epochs > 0:
        freeze_backbone_for_head_only(model.backbone)
        print(f"Stage finetune prepared | will unfreeze full backbone after epoch {head_only_epochs}")

    backbone_image_size, backbone_image_mean, backbone_image_std = resolve_backbone_data_settings(model.backbone)
    image_size = args.image_size or normalize_image_size(backbone_image_size)
    image_mean = normalize_stats(args.image_mean, normalize_stats(backbone_image_mean, DEFAULT_MEAN))
    image_std = normalize_stats(args.image_std, normalize_stats(backbone_image_std, DEFAULT_STD))
    train_transform, eval_transform = build_transforms(
        image_size,
        image_mean,
        image_std,
        hflip_prob=args.hflip_prob,
        rotate_degrees=args.rotate_degrees,
        randaugment_n=args.randaugment_n,
        randaugment_m=args.randaugment_m,
        color_jitter_prob=args.color_jitter_prob,
        color_jitter_brightness=args.color_jitter_brightness,
        color_jitter_contrast=args.color_jitter_contrast,
        color_jitter_saturation=args.color_jitter_saturation,
        color_jitter_hue=args.color_jitter_hue,
        texture_mode=args.texture_mode,
        texture_crop_scale_min=args.texture_crop_scale_min,
        texture_crop_scale_max=args.texture_crop_scale_max,
        texture_vflip_prob=args.texture_vflip_prob,
        texture_grayscale_prob=args.texture_grayscale_prob,
        texture_blur_prob=args.texture_blur_prob,
        texture_erasing_prob=args.texture_erasing_prob,
        texture_max_blank_fraction=args.texture_max_blank_fraction,
        texture_blank_threshold=args.texture_blank_threshold,
        texture_blank_high_threshold=args.texture_blank_high_threshold,
        texture_patch_attempts=args.texture_patch_attempts,
        texture_min_patch_size=args.texture_min_patch_size,
    )

    train_dataset = MeteoriteDataset(
        train_df, train_image_index, train_transform, repeat_factor=args.train_repeat_factor,
    )
    val_dataset = MeteoriteDataset(
        val_df, val_image_index, eval_transform,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
    )

    device = torch.device(args.device)
    model = model.to(device)
    optimizer = create_optimizer(
        model,
        args.head_lr,
        args.backbone_lr,
        args.weight_decay,
        llrd_decay=args.llrd_decay,
        optimizer_type=args.optimizer,
        momentum=args.momentum,
    )
    current_stage = "head_only"

    ema = None
    if args.ema_decay > 0.0:
        ema = ModelEMA(model, decay=args.ema_decay)
        print(f"EMA enabled | decay={args.ema_decay:.4f}")

    scheduler = None
    if args.lr_scheduler == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=total_epochs, eta_min=args.lr_min
        )
        print(f"LR scheduler | type=cosine | T_max={total_epochs} | lr_min={args.lr_min}")
    elif args.lr_scheduler == "cosine_restart":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
            optimizer, T_0=args.restart_t0, T_mult=args.restart_tmult, eta_min=args.lr_min
        )
        print(f"LR scheduler | type=cosine_restart | T_0={args.restart_t0} | T_mult={args.restart_tmult} | lr_min={args.lr_min}")
    elif args.lr_scheduler == "onecycle":
        steps_per_epoch = len(train_loader)
        max_lr_list = [group['lr'] * (args.onecycle_max_lr / args.head_lr) for group in optimizer.param_groups]
        scheduler = torch.optim.lr_scheduler.OneCycleLR(
            optimizer, max_lr=max_lr_list,
            total_steps=total_epochs * steps_per_epoch,
            pct_start=args.onecycle_pct_start,
        )
        print(f"LR scheduler | type=onecycle | max_lr_head={max_lr_list[-1]:.2e} | total_steps={total_epochs * steps_per_epoch} | pct_start={args.onecycle_pct_start}")

    wandb_run, wandb_identity = init_wandb_run(
        args,
        default_job_type="finetune",
        config=vars(args),
        output_dir=output_dir,
    )

    save_json(vars(args), output_dir / "train_args.json")
    save_json(
        {
            "label_to_idx": label_to_idx,
            "idx_to_label": idx_to_label,
            "positive_label": POSITIVE_LABEL,
            "image_size": image_size,
            "image_mean": image_mean,
            "image_std": image_std,
            "full_dataset_priors": summarize_priors(csv_priors),
            "train_priors": summarize_priors(train_priors),
            "val_priors": summarize_priors(val_priors),
            "threshold": 0.5,
            "threshold_search_enabled": False,
            "bayes_correction_enabled": False,
            "model_head": "binary_logit",
            "train_sample_ratio": args.train_sample_ratio,
            "train_repeat_factor": args.train_repeat_factor,
            "train_virtual_sample_count": len(train_dataset),
            "validation_source": {
                "mode": (
                    "mytest_split"
                    if args.mytest_val_ratio > 0.0
                    else ("train_split" if args.val_split_ratio > 0.0 else "external_masked")
                ),
                "val_split_enabled": args.val_split_ratio > 0.0,
                "mytest_split_enabled": args.mytest_val_ratio > 0.0,
                "val_split_ratio": args.val_split_ratio,
                "val_root": str(val_root) if (args.val_split_ratio <= 0.0 and args.mytest_val_ratio <= 0.0) else None,
                "mask_dir": str(mask_dir),
                "train_mask_dir": str(mask_train_dir),
                "val_mask_split": (
                    args.val_mask_split
                    if (args.val_split_ratio <= 0.0 and args.mytest_val_ratio <= 0.0)
                    else "train"
                ),
                "val_images_dir": (
                    str(mask_train_dir)
                    if args.val_split_ratio > 0.0
                    else (str(mytest_root) if args.mytest_val_ratio > 0.0 else str(val_mask_dir))
                ),
                "val_labels_csv": (
                    str(val_labels_csv)
                    if (args.val_split_ratio <= 0.0 and args.mytest_val_ratio <= 0.0)
                    else (str(output_dir / "mytest_val_split.csv") if args.mytest_val_ratio > 0.0 else str(labels_csv))
                ),
            },
            "mytest_source": mytest_metadata,
            "data_cleaning": cleaning_metadata,
            "augmentations": {
                "hflip_prob": args.hflip_prob,
                "rotate_degrees": args.rotate_degrees,
                "cutmix_alpha": args.cutmix_alpha,
                "cutmix_prob": args.cutmix_prob,
                "mixup_alpha": args.mixup_alpha,
                "mixup_prob": args.mixup_prob,
                "randaugment_n": args.randaugment_n,
                "randaugment_m": args.randaugment_m,
                "color_jitter_prob": args.color_jitter_prob,
                "color_jitter_brightness": args.color_jitter_brightness,
                "color_jitter_contrast": args.color_jitter_contrast,
                "color_jitter_saturation": args.color_jitter_saturation,
                "color_jitter_hue": args.color_jitter_hue,
                "texture_mode": args.texture_mode,
                "texture_crop_scale_min": args.texture_crop_scale_min,
                "texture_crop_scale_max": args.texture_crop_scale_max,
                "texture_vflip_prob": args.texture_vflip_prob,
                "texture_grayscale_prob": args.texture_grayscale_prob,
                "texture_blur_prob": args.texture_blur_prob,
                "texture_erasing_prob": args.texture_erasing_prob,
                "texture_max_blank_fraction": args.texture_max_blank_fraction,
                "texture_blank_threshold": args.texture_blank_threshold,
                "texture_blank_high_threshold": args.texture_blank_high_threshold,
                "texture_patch_attempts": args.texture_patch_attempts,
                "texture_min_patch_size": args.texture_min_patch_size,
            },
            "pseudo_labeling": {
                "enabled": args.pseudo_prob_csv is not None,
                "confidence_threshold": args.pseudo_prop,
                "pseudo_weight": args.pseudo_weight,
            },
            "ema": {
                "enabled": args.ema_decay > 0.0,
                "decay": args.ema_decay,
            },
            "optimizer": {
                "type": args.optimizer,
                "momentum": args.momentum if args.optimizer == "sgd" else None,
            },
            "lr_scheduler": {
                "type": args.lr_scheduler,
                "lr_min": args.lr_min,
                "onecycle_max_lr": args.onecycle_max_lr if args.lr_scheduler == "onecycle" else None,
                "onecycle_pct_start": args.onecycle_pct_start if args.lr_scheduler == "onecycle" else None,
                "restart_t0": args.restart_t0 if args.lr_scheduler == "cosine_restart" else None,
                "restart_tmult": args.restart_tmult if args.lr_scheduler == "cosine_restart" else None,
            },
            "training_stages": {
                "head_only_epochs": head_only_epochs,
                "finetune_epochs": finetune_epochs,
                "total_epochs": total_epochs,
                "finetune_scope": "full_backbone",
                "llrd_decay": args.llrd_decay,
                "early_stop_patience": args.early_stop,
            },
            "wandb": {
                **wandb_identity,
                "mode": args.wandb_mode,
                "entity": args.wandb_entity,
                "tags": args.wandb_tags,
                "log_interval": args.log_interval,
            },
        },
        output_dir / "metadata.json",
    )

    history: List[Dict[str, object]] = []
    best_val_score = float("-inf")
    epochs_without_improvement = 0
    global_step = 0

    for epoch in range(1, total_epochs + 1):
        if current_stage == "head_only" and epoch > head_only_epochs:
            unfreeze_backbone_all(model.backbone)
            optimizer = create_optimizer(
                model,
                args.head_lr,
                args.backbone_lr,
                args.weight_decay,
                llrd_decay=args.llrd_decay,
                optimizer_type=args.optimizer,
                momentum=args.momentum,
            )
            if args.lr_scheduler == "cosine":
                remaining_epochs = total_epochs - head_only_epochs
                scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                    optimizer, T_max=remaining_epochs, eta_min=args.lr_min
                )
            elif args.lr_scheduler == "cosine_restart":
                scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
                    optimizer, T_0=args.restart_t0, T_mult=args.restart_tmult, eta_min=args.lr_min
                )
            elif args.lr_scheduler == "onecycle":
                remaining_epochs = total_epochs - head_only_epochs
                steps_per_epoch = len(train_loader)
                max_lr_list = [group['lr'] * (args.onecycle_max_lr / args.head_lr) for group in optimizer.param_groups]
                scheduler = torch.optim.lr_scheduler.OneCycleLR(
                    optimizer, max_lr=max_lr_list,
                    total_steps=remaining_epochs * steps_per_epoch,
                    pct_start=args.onecycle_pct_start,
                )
            current_stage = "finetune"
            print(f"Stage finetune | epoch={epoch:02d} | unfreezing full backbone")

        train_metrics = run_epoch(
            model,
            train_loader,
            device,
            num_classes=len(unique_labels),
            optimizer=optimizer,
            cutmix_alpha=args.cutmix_alpha,
            cutmix_prob=args.cutmix_prob,
            mixup_alpha=args.mixup_alpha,
            mixup_prob=args.mixup_prob,
            label_smoothing=args.label_smoothing,
            wandb_run=wandb_run,
            stage=current_stage,
            epoch=epoch,
            global_step=global_step,
            log_interval=args.log_interval,
            max_grad_norm=args.max_grad_norm,
            ema=ema,
        )
        global_step = int(train_metrics.get("global_step", global_step))
        if scheduler is not None:
            scheduler.step()

        if ema is not None:
            ema.apply_shadow(model)
        val_metrics = run_epoch(
            model,
            val_loader,
            device,
            num_classes=1,
        )
        if ema is not None:
            ema.restore(model)

        val_f1 = float(compute_binary_f1(val_metrics["prob_pos"], val_metrics["labels"], threshold=0.5))
        epoch_metrics = {
            "epoch": epoch,
            "stage": current_stage,
            "train_loss": float(train_metrics["loss"]),
            "train_accuracy": float(train_metrics["accuracy"]),
            "train_grad_norm": float(train_metrics.get("grad_norm", 0.0)),
            "train_cutmix_batches": float(train_metrics.get("cutmix_batches", 0.0)),
            "train_mixup_batches": float(train_metrics.get("mixup_batches", 0.0)),
            "val_loss": float(val_metrics["loss"]),
            "val_accuracy": float(val_metrics["accuracy"]),
            "val_f1_at_0.5": val_f1,
            "val_f1": val_f1,
            "best_threshold": 0.5,
        }
        history.append(epoch_metrics)
        print(
            f"Epoch {epoch:02d} | stage={current_stage} | "
            f"train_loss={train_metrics['loss']:.4f} train_acc={train_metrics['accuracy']:.4f} "
            f"cutmix_batches={int(train_metrics.get('cutmix_batches', 0.0))} | "
            f"val_loss={val_metrics['loss']:.4f} val_acc={val_metrics['accuracy']:.4f} "
            f"val_f1@0.5={val_f1:.4f}"
        )

        checkpoint_state_dict = model.state_dict()
        if ema is not None:
            ema.apply_shadow(model)
            ema_checkpoint_state_dict = model.state_dict()
            ema.restore(model)
        else:
            ema_checkpoint_state_dict = checkpoint_state_dict
        checkpoint = {
            "model": checkpoint_state_dict,
            "optimizer": optimizer.state_dict(),
            "epoch": epoch,
            "stage": current_stage,
            "metrics": epoch_metrics,
            "threshold": 0.5,
            "threshold_metric": "f1",
            "threshold_search_enabled": False,
            "train_priors": summarize_priors(train_priors),
            "val_priors": summarize_priors(val_priors),
            "bayes_correction_enabled": False,
            "model_head": "binary_logit",
            "augmentations": {
                "hflip_prob": args.hflip_prob,
                "rotate_degrees": args.rotate_degrees,
                "cutmix_alpha": args.cutmix_alpha,
                "cutmix_prob": args.cutmix_prob,
                "mixup_alpha": args.mixup_alpha,
                "mixup_prob": args.mixup_prob,
                "randaugment_n": args.randaugment_n,
                "randaugment_m": args.randaugment_m,
                "color_jitter_prob": args.color_jitter_prob,
                "color_jitter_brightness": args.color_jitter_brightness,
                "color_jitter_contrast": args.color_jitter_contrast,
                "color_jitter_saturation": args.color_jitter_saturation,
                "color_jitter_hue": args.color_jitter_hue,
                "texture_mode": args.texture_mode,
                "texture_crop_scale_min": args.texture_crop_scale_min,
                "texture_crop_scale_max": args.texture_crop_scale_max,
                "texture_vflip_prob": args.texture_vflip_prob,
                "texture_grayscale_prob": args.texture_grayscale_prob,
                "texture_blur_prob": args.texture_blur_prob,
                "texture_erasing_prob": args.texture_erasing_prob,
                "texture_max_blank_fraction": args.texture_max_blank_fraction,
                "texture_blank_threshold": args.texture_blank_threshold,
                "texture_blank_high_threshold": args.texture_blank_high_threshold,
                "texture_patch_attempts": args.texture_patch_attempts,
                "texture_min_patch_size": args.texture_min_patch_size,
            },
            "training_stages": {
                "head_only_epochs": head_only_epochs,
                "finetune_epochs": finetune_epochs,
                "total_epochs": total_epochs,
                "finetune_scope": "full_backbone",
                "llrd_decay": args.llrd_decay,
                "early_stop_patience": args.early_stop,
            },
        }
        if args.save_every_epoch:
            torch.save(checkpoint, output_dir / f"epoch_{epoch:02d}.pt")
        torch.save(checkpoint, output_dir / "last.pt")
        is_best_checkpoint = val_f1 > best_val_score
        if is_best_checkpoint:
            best_val_score = val_f1
            epochs_without_improvement = 0
            best_checkpoint = dict(checkpoint)
            best_checkpoint["model"] = ema_checkpoint_state_dict
            torch.save(best_checkpoint, output_dir / "best.pt")
        else:
            epochs_without_improvement += 1

        if wandb_run is not None:
            wandb_run.log(
                {
                    "epoch": int(epoch),
                    "step": int(global_step),
                    "stage": current_stage,
                    "step/val/loss": float(val_metrics["loss"]),
                    "step/val/accuracy": float(val_metrics["accuracy"]),
                    "step/val/f1": val_f1,
                    "step/best_threshold": 0.5,
                    "epoch/train/loss": float(train_metrics["loss"]),
                    "epoch/train/accuracy": float(train_metrics["accuracy"]),
                    "epoch/train/grad_norm": float(train_metrics.get("grad_norm", 0.0)),
                    "epoch/val/loss": float(val_metrics["loss"]),
                    "epoch/val/accuracy": float(val_metrics["accuracy"]),
                    "epoch/val/f1": val_f1,
                    "epoch/val/best_f1": float(best_val_score),
                    "epoch/best_threshold": 0.5,
                }
            )

        if args.early_stop is not None and epochs_without_improvement >= args.early_stop:
            print(
                "Early stop | "
                f"patience={args.early_stop} | last_epoch={epoch:02d} | best_val_f1={best_val_score:.4f}"
            )
            break

    save_json({"history": history}, output_dir / "history.json")
    best_epoch_record = max(history, key=lambda record: record["val_f1"])
    update_wandb_summary(
        wandb_run,
        {
            "best_epoch": int(best_epoch_record["epoch"]),
            "best_stage": best_epoch_record["stage"],
            "best_val_f1": float(best_epoch_record["val_f1"]),
            "best_threshold": 0.5,
            "last_epoch": int(history[-1]["epoch"]),
            "final_train_loss": float(history[-1]["train_loss"]),
            "early_stop_patience": args.early_stop,
            "epochs_without_improvement": epochs_without_improvement,
            "output_dir": str(output_dir),
            "best_checkpoint_path": str(output_dir / "best.pt"),
            "last_checkpoint_path": str(output_dir / "last.pt"),
        },
    )
    finish_wandb_run(wandb_run)


if __name__ == "__main__":
    main()
