#!/usr/bin/env python3
"""Guarded test-time adaptation experiments for the meteorite classifier.

This script is intentionally transductive but label-free: it adapts only on
unlabeled target-like images (default: mytest) and writes auditable submissions
relative to the current refined baseline. It avoids manual ID selection; any
candidate flips come from a repeatable entropy-adaptation rule.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset, Subset

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "train"))
from modeling import ConvNeXtClassifier, build_transforms  # noqa: E402
from utils import DEFAULT_BACKBONE, DEFAULT_MEAN, DEFAULT_STD, normalize_image_size, normalize_stats  # noqa: E402

POSITIVE_LABEL = 1


@dataclass(frozen=True)
class RuntimeSettings:
    image_size: int
    image_mean: List[float]
    image_std: List[float]
    dropout: float
    backbone_name: str
    threshold: float


class ManifestImageDataset(Dataset):
    def __init__(self, rows: pd.DataFrame, transform) -> None:
        self.rows = rows.reset_index(drop=True)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, str]:
        row = self.rows.iloc[index]
        image = Image.open(row["path"]).convert("RGB")
        return self.transform(image), str(row["image_id"])


def collate_batch(batch: Iterable[Tuple[torch.Tensor, str]]) -> Tuple[torch.Tensor, List[str]]:
    images, image_ids = zip(*batch)
    return torch.stack(list(images), dim=0), list(image_ids)


def load_json_if_exists(path: Path) -> Dict[str, object]:
    if not path.is_file():
        return {}
    with path.open("r", encoding="utf-8") as f:
        payload = json.load(f)
    if not isinstance(payload, dict):
        raise RuntimeError(f"Expected JSON object in {path}")
    return payload


def resolve_runtime_settings(
    checkpoint_path: Path,
    checkpoint_payload: Dict[str, object],
    image_size: Optional[int],
    backbone: Optional[str],
    dropout: Optional[float],
    threshold: Optional[float],
) -> RuntimeSettings:
    checkpoint_dir = checkpoint_path.parent
    metadata = load_json_if_exists(checkpoint_dir / "metadata.json")
    train_args = load_json_if_exists(checkpoint_dir / "train_args.json")

    resolved_image_size = image_size or metadata.get("image_size")
    resolved_mean = metadata.get("image_mean")
    resolved_std = metadata.get("image_std")
    resolved_dropout = dropout if dropout is not None else train_args.get("dropout", 0.0)
    resolved_backbone = backbone or train_args.get("backbone") or metadata.get("backbone_name") or DEFAULT_BACKBONE
    resolved_threshold = threshold if threshold is not None else checkpoint_payload.get("threshold", 0.5)

    return RuntimeSettings(
        image_size=normalize_image_size(resolved_image_size),
        image_mean=normalize_stats(resolved_mean, DEFAULT_MEAN),
        image_std=normalize_stats(resolved_std, DEFAULT_STD),
        dropout=float(resolved_dropout),
        backbone_name=str(resolved_backbone),
        threshold=float(resolved_threshold),
    )


def load_model(args: argparse.Namespace) -> Tuple[nn.Module, RuntimeSettings]:
    checkpoint_path = args.checkpoint.resolve()
    payload = torch.load(checkpoint_path, map_location="cpu")
    if not isinstance(payload, dict) or not isinstance(payload.get("model"), dict):
        raise RuntimeError(f"Unsupported checkpoint format: {checkpoint_path}")

    settings = resolve_runtime_settings(
        checkpoint_path=checkpoint_path,
        checkpoint_payload=payload,
        image_size=args.image_size,
        backbone=args.backbone,
        dropout=args.dropout,
        threshold=args.threshold,
    )
    model = ConvNeXtClassifier(
        backbone_name=settings.backbone_name,
        backbone_checkpoint=None,
        num_classes=2,
        dropout=settings.dropout,
        pretrained_backbone=False,
    )
    missing, unexpected = model.load_state_dict(payload["model"], strict=False)
    if missing or unexpected:
        print(f"Loaded checkpoint with missing={len(missing)} unexpected={len(unexpected)}")
    return model, settings


def load_manifest_rows(manifest_path: Path, sources: Sequence[str], max_rows: Optional[int]) -> pd.DataFrame:
    manifest = pd.read_csv(manifest_path)
    required = {"source", "image_id", "path", "has_image"}
    missing = required.difference(manifest.columns)
    if missing:
        raise ValueError(f"Manifest missing columns: {sorted(missing)}")
    rows = manifest.loc[manifest["source"].isin(sources) & manifest["has_image"].astype(bool)].copy()
    rows = rows.loc[rows["path"].astype(str).map(lambda p: Path(p).is_file())].copy()
    rows = rows.sort_values(["source", "image_id"]).reset_index(drop=True)
    if max_rows is not None:
        rows = rows.iloc[:max_rows].copy()
    if rows.empty:
        raise RuntimeError(f"No manifest rows found for sources={sources}")
    return rows


def predict_probs(model: nn.Module, loader: DataLoader, device: torch.device) -> Tuple[List[str], np.ndarray]:
    model.eval()
    ids: List[str] = []
    probs: List[np.ndarray] = []
    autocast_enabled = device.type == "cuda"
    with torch.no_grad():
        for images, image_ids in loader:
            images = images.to(device, non_blocking=True)
            with torch.amp.autocast(device_type=device.type, enabled=autocast_enabled):
                logits = model(images)
                prob = torch.softmax(logits, dim=1)[:, POSITIVE_LABEL]
            ids.extend(image_ids)
            probs.append(prob.detach().cpu().numpy())
    return ids, np.concatenate(probs) if probs else np.empty(0, dtype=np.float32)


def entropy_from_logits(logits: torch.Tensor) -> torch.Tensor:
    probs = torch.softmax(logits, dim=1).clamp_min(1e-8)
    return -(probs * probs.log()).sum(dim=1)


def collect_norm_affine_params(model: nn.Module) -> Tuple[List[nn.Parameter], Dict[str, torch.Tensor]]:
    params: List[nn.Parameter] = []
    originals: Dict[str, torch.Tensor] = {}
    for module_name, module in model.named_modules():
        type_name = type(module).__name__.lower()
        if "norm" not in type_name:
            continue
        for param_name in ("weight", "bias"):
            param = getattr(module, param_name, None)
            if isinstance(param, nn.Parameter):
                full_name = f"{module_name}.{param_name}" if module_name else param_name
                params.append(param)
                originals[full_name] = param.detach().clone()
    return params, originals


def configure_tent_model(model: nn.Module) -> Tuple[List[nn.Parameter], Dict[str, torch.Tensor]]:
    model.eval()  # Avoid dropout; LayerNorm still produces gradients in eval mode.
    for param in model.parameters():
        param.requires_grad = False
    params, originals = collect_norm_affine_params(model)
    for param in params:
        param.requires_grad = True
    if not params:
        raise RuntimeError("No norm affine parameters found for TENT-style adaptation")
    return params, originals


def compute_entropy_cutoff(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    quantile: float,
) -> float:
    entropies: List[np.ndarray] = []
    autocast_enabled = device.type == "cuda"
    model.eval()
    with torch.no_grad():
        for images, _ in loader:
            images = images.to(device, non_blocking=True)
            with torch.amp.autocast(device_type=device.type, enabled=autocast_enabled):
                logits = model(images)
            entropies.append(entropy_from_logits(logits).detach().cpu().numpy())
    all_entropies = np.concatenate(entropies) if entropies else np.array([0.0])
    return float(np.quantile(all_entropies, quantile))


def adapt_tent(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    lr: float,
    epochs: int,
    entropy_cutoff: Optional[float],
    l2_lambda: float,
) -> Dict[str, object]:
    params, originals = configure_tent_model(model)
    original_by_param = {id(param): originals[name].to(device) for name, param in zip(originals.keys(), params)}
    optimizer = torch.optim.Adam(params, lr=lr)
    autocast_enabled = device.type == "cuda"

    stats = {
        "adapted_batches": 0,
        "selected_samples": 0,
        "seen_samples": 0,
        "loss_sum": 0.0,
    }
    for epoch in range(epochs):
        for images, _ in loader:
            images = images.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, enabled=autocast_enabled):
                logits = model(images)
                entropies = entropy_from_logits(logits)
                if entropy_cutoff is None:
                    selected = torch.ones_like(entropies, dtype=torch.bool)
                else:
                    selected = entropies <= entropy_cutoff
                if not bool(selected.any()):
                    continue
                loss = entropies[selected].mean()
                if l2_lambda > 0.0:
                    l2 = torch.zeros((), device=device)
                    for param in params:
                        original = original_by_param[id(param)]
                        l2 = l2 + torch.mean((param - original) ** 2)
                    loss = loss + l2_lambda * l2
            loss.backward()
            optimizer.step()

            stats["adapted_batches"] += 1
            stats["selected_samples"] += int(selected.sum().item())
            stats["seen_samples"] += int(images.shape[0])
            stats["loss_sum"] += float(loss.detach().cpu().item())
    if stats["adapted_batches"]:
        stats["mean_loss"] = stats["loss_sum"] / stats["adapted_batches"]
    else:
        stats["mean_loss"] = None
    stats["num_adapted_params"] = sum(int(param.numel()) for param in params)
    return stats


def write_prob_csv(path: Path, image_ids: Sequence[str], probs: np.ndarray, threshold: float) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["id", "prob_pos", "label"])
        for image_id, prob in zip(image_ids, probs.tolist()):
            writer.writerow([image_id, float(prob), int(prob >= threshold)])


def write_submission_and_summary(
    out_dir: Path,
    name: str,
    image_ids: Sequence[str],
    probs: np.ndarray,
    threshold: float,
    baseline_df: pd.DataFrame,
    flip_min_confidence: float,
    extra: Dict[str, object],
) -> Dict[str, object]:
    pred = dict(zip(image_ids, (probs >= threshold).astype(int).tolist()))
    prob_map = dict(zip(image_ids, probs.tolist()))
    rows = []
    diffs = []
    for row in baseline_df.itertuples(index=False):
        image_id = str(row.id)
        baseline_label = int(row.label)
        label = int(pred.get(image_id, baseline_label))
        rows.append({"id": image_id, "label": label})
        if label != baseline_label:
            prob = float(prob_map.get(image_id, np.nan))
            confidence = prob if label == 1 else 1.0 - prob
            diffs.append(
                {
                    "id": image_id,
                    "baseline_label": baseline_label,
                    "label": label,
                    "prob_pos": prob,
                    "confidence": confidence,
                    "high_confidence": bool(confidence >= flip_min_confidence),
                }
            )

    submission = pd.DataFrame(rows)
    submission_path = out_dir / f"submission_{name}.csv"
    submission.to_csv(submission_path, index=False)

    diff_df = pd.DataFrame(diffs)
    diff_path = out_dir / f"diffs_{name}.csv"
    diff_df.to_csv(diff_path, index=False)

    summary = {
        "name": name,
        "threshold": threshold,
        "positive_count": int(submission["label"].sum()),
        "diff_count_vs_baseline": int(len(diff_df)),
        "high_confidence_diff_count": int(diff_df["high_confidence"].sum()) if not diff_df.empty else 0,
        "submission_path": str(submission_path),
        "diff_path": str(diff_path),
        **extra,
    }
    return summary



def threshold_for_total_positives(
    image_ids: Sequence[str],
    probs: np.ndarray,
    baseline_df: pd.DataFrame,
    target_positive_count: int,
) -> float:
    """Choose a threshold that gets as close as possible to a full-submission positive count."""
    predicted_id_set = set(map(str, image_ids))
    fixed_positive_count = int(
        baseline_df.loc[~baseline_df["id"].astype(str).isin(predicted_id_set), "label"].sum()
    )
    needed_from_predicted = int(target_positive_count) - fixed_positive_count
    needed_from_predicted = max(0, min(needed_from_predicted, len(probs)))
    if needed_from_predicted <= 0:
        return float(np.nextafter(float(np.max(probs)) if len(probs) else 1.0, np.inf))
    if needed_from_predicted >= len(probs):
        return float(np.nextafter(float(np.min(probs)) if len(probs) else 0.0, -np.inf))
    sorted_probs = np.sort(probs)[::-1]
    high = float(sorted_probs[needed_from_predicted - 1])
    low = float(sorted_probs[needed_from_predicted])
    return (high + low) / 2.0

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Guarded TTA/TENT experiments for ConvNeXt meteorite classifier")
    parser.add_argument("--manifest", type=Path, default=Path("analysis/testlike_dino_train_v4/manifest.csv"))
    parser.add_argument("--checkpoint", type=Path, default=Path("train/outputs/myval_v13_hi288_seed42_soup/soup.pt"))
    parser.add_argument("--baseline-submission", type=Path, default=Path("submission_refined_bnadapt_testf1_0.72985.csv"))
    parser.add_argument("--out-dir", type=Path, default=Path("analysis/guarded_tta_refined"))
    parser.add_argument("--adapt-sources", nargs="+", default=["mytest"], help="Unlabeled manifest sources for adaptation")
    parser.add_argument("--test-source", default="test")
    parser.add_argument("--method", choices=("source", "tent", "eata"), default="eata")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--eata-entropy-quantile", type=float, default=0.4)
    parser.add_argument("--l2-lambda", type=float, default=1e-3)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument(
        "--target-positive-counts",
        type=int,
        nargs="*",
        default=[125, 130, 135],
        help="Also write behavior-constrained submissions calibrated to these full-submission positive counts.",
    )
    parser.add_argument("--flip-min-confidence", type=float, default=0.8)
    parser.add_argument("--max-adapt", type=int, default=None)
    parser.add_argument("--max-test", type=int, default=None)
    parser.add_argument("--backbone", type=str, default=None)
    parser.add_argument("--dropout", type=float, default=None)
    parser.add_argument("--image-size", type=int, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    model, settings = load_model(args)
    device = torch.device(args.device)
    model = model.to(device)
    _, eval_transform = build_transforms(
        settings.image_size,
        settings.image_mean,
        settings.image_std,
        hflip_prob=0.0,
        rotate_degrees=0.0,
    )

    adapt_rows = load_manifest_rows(args.manifest, args.adapt_sources, args.max_adapt)
    test_rows = load_manifest_rows(args.manifest, [args.test_source], args.max_test)
    baseline_df = pd.read_csv(args.baseline_submission)
    baseline_df["id"] = baseline_df["id"].astype(str)
    baseline_df["label"] = baseline_df["label"].astype(int)

    adapt_loader = DataLoader(
        ManifestImageDataset(adapt_rows, eval_transform),
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
        collate_fn=collate_batch,
    )
    test_loader = DataLoader(
        ManifestImageDataset(test_rows, eval_transform),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
        collate_fn=collate_batch,
    )

    entropy_cutoff = None
    adapt_stats: Dict[str, object] = {}
    if args.method in {"tent", "eata"}:
        if args.method == "eata":
            entropy_cutoff = compute_entropy_cutoff(model, adapt_loader, device, args.eata_entropy_quantile)
            print(f"EATA entropy cutoff q={args.eata_entropy_quantile:.2f}: {entropy_cutoff:.6f}")
        adapt_stats = adapt_tent(
            model=model,
            loader=adapt_loader,
            device=device,
            lr=args.lr,
            epochs=args.epochs,
            entropy_cutoff=entropy_cutoff,
            l2_lambda=args.l2_lambda,
        )
        print(f"Adapt stats: {adapt_stats}")

    image_ids, probs = predict_probs(model, test_loader, device)
    prob_path = out_dir / f"probs_{args.method}.csv"
    write_prob_csv(prob_path, image_ids, probs, args.threshold)

    common_extra = {
        "method": args.method,
        "checkpoint": str(args.checkpoint),
        "baseline_submission": str(args.baseline_submission),
        "manifest": str(args.manifest),
        "adapt_sources": args.adapt_sources,
        "adapt_count": int(len(adapt_rows)),
        "test_count": int(len(test_rows)),
        "prob_path": str(prob_path),
        "entropy_cutoff": entropy_cutoff,
        "adapt_stats": adapt_stats,
        "settings": settings.__dict__,
    }
    summaries = []
    summaries.append(
        write_submission_and_summary(
            out_dir=out_dir,
            name=args.method,
            image_ids=image_ids,
            probs=probs,
            threshold=args.threshold,
            baseline_df=baseline_df,
            flip_min_confidence=args.flip_min_confidence,
            extra={**common_extra, "calibration": "fixed_threshold"},
        )
    )
    for target_count in args.target_positive_counts:
        target_threshold = threshold_for_total_positives(image_ids, probs, baseline_df, target_count)
        summaries.append(
            write_submission_and_summary(
                out_dir=out_dir,
                name=f"{args.method}_pos{target_count}",
                image_ids=image_ids,
                probs=probs,
                threshold=target_threshold,
                baseline_df=baseline_df,
                flip_min_confidence=args.flip_min_confidence,
                extra={
                    **common_extra,
                    "calibration": "target_positive_count",
                    "target_positive_count": int(target_count),
                },
            )
        )

    summary_path = out_dir / f"summary_{args.method}.json"
    summary_path.write_text(json.dumps(summaries, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps(summaries, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
