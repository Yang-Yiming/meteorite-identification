import argparse
import csv
import json
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from modeling import ConvNeXtClassifier, build_transforms
from utils import DEFAULT_BACKBONE, DEFAULT_MEAN, DEFAULT_STD, normalize_image_size, normalize_stats


_PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_DIR = _PROJECT_ROOT / "data"
DEFAULT_TEST_IMAGES_DIR = DEFAULT_DATA_DIR / "test_images"
DEFAULT_SAMPLE_SUBMISSION = DEFAULT_DATA_DIR / "sample_submission.csv"
DEFAULT_OUTPUT_CSV = Path("./output.csv")
POSITIVE_LABEL = 1


def build_image_index(images_root: Path) -> Dict[str, Path]:
    image_index: Dict[str, Path] = {}
    for path in images_root.rglob("*"):
        if path.is_file():
            image_index[path.name] = path
    return image_index


class TestImageDataset(Dataset):
    def __init__(self, image_ids: Sequence[str], image_index: Dict[str, Path], transform) -> None:
        self.image_ids = list(image_ids)
        self.image_index = image_index
        self.transform = transform

    def __len__(self) -> int:
        return len(self.image_ids)

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, str]:
        image_id = self.image_ids[index]
        image_path = self.image_index.get(image_id)
        if image_path is None:
            raise FileNotFoundError(f"Image not found under test images: {image_id}")
        image = Image.open(image_path).convert("RGB")
        return self.transform(image), image_id


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run ConvNeXt checkpoint inference and write a submission CSV")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        required=True,
        help="Path to a training checkpoint such as train/outputs/.../epoch_10.pt",
    )
    parser.add_argument("--test-images-dir", type=Path, default=DEFAULT_TEST_IMAGES_DIR)
    parser.add_argument("--sample-submission", type=Path, default=DEFAULT_SAMPLE_SUBMISSION)
    parser.add_argument("--output-csv", type=Path, default=DEFAULT_OUTPUT_CSV)
    parser.add_argument(
        "--output-prob-csv",
        type=Path,
        default=None,
        help="Optional CSV with id, prob_pos, prob_pos_corrected, label",
    )
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--backbone", type=str, default=None, help="Override timm backbone name used to rebuild model")
    parser.add_argument("--dropout", type=float, default=None)
    parser.add_argument("--image-size", type=int, default=None)
    parser.add_argument("--image-mean", type=float, nargs=3, default=None)
    parser.add_argument("--image-std", type=float, nargs=3, default=None)
    parser.add_argument(
        "--threshold",
        type=float,
        default=None,
        help="Override classification threshold. Defaults to checkpoint threshold or 0.5",
    )
    return parser.parse_args()


def load_json_if_exists(path: Path) -> Optional[Dict[str, object]]:
    if not path.is_file():
        return None
    with path.open("r", encoding="utf-8") as f:
        payload = json.load(f)
    if not isinstance(payload, dict):
        raise RuntimeError(f"Expected JSON object in {path}")
    return payload


def read_submission_ids(sample_submission_path: Path) -> List[str]:
    with sample_submission_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None or "id" not in reader.fieldnames:
            raise ValueError(f"{sample_submission_path} must contain an 'id' column")
        return [str(row["id"]) for row in reader]


def collate_test_batch(batch: Iterable[Tuple[torch.Tensor, str]]) -> Tuple[torch.Tensor, List[str]]:
    pixel_values, image_ids = zip(*batch)
    return torch.stack(list(pixel_values), dim=0), list(image_ids)


def resolve_runtime_settings(
    args: argparse.Namespace,
    metadata: Dict[str, object],
    train_args: Dict[str, object],
    checkpoint_payload: Dict[str, object],
) -> Dict[str, object]:
    threshold = args.threshold
    if threshold is None:
        threshold = checkpoint_payload.get("threshold", 0.5)
    dropout = args.dropout
    if dropout is None:
        dropout = train_args.get("dropout", 0.0)
    backbone_name = args.backbone
    if backbone_name is None:
        backbone_name = train_args.get("backbone") or metadata.get("backbone_name") or DEFAULT_BACKBONE

    return {
        "image_size": normalize_image_size(args.image_size or metadata.get("image_size")),
        "image_mean": normalize_stats(args.image_mean or metadata.get("image_mean"), DEFAULT_MEAN),
        "image_std": normalize_stats(args.image_std or metadata.get("image_std"), DEFAULT_STD),
        "threshold": float(threshold),
        "dropout": float(dropout),
        "backbone_name": str(backbone_name),
    }


def build_model(
    state_dict: Dict[str, torch.Tensor],
    settings: Dict[str, object],
    metadata: Dict[str, object],
) -> ConvNeXtClassifier:
    idx_to_label = metadata.get("idx_to_label")
    model_head = metadata.get("model_head")
    num_classes = 1 if model_head == "binary_logit" else (len(idx_to_label) if isinstance(idx_to_label, dict) and idx_to_label else 2)
    classifier_weight = state_dict.get("classifier.1.weight")
    if hasattr(classifier_weight, "shape") and int(classifier_weight.shape[0]) == 1:
        num_classes = 1

    model = ConvNeXtClassifier(
        backbone_name=str(settings["backbone_name"]),
        backbone_checkpoint=None,
        num_classes=num_classes,
        dropout=float(settings["dropout"]),
        pretrained_backbone=False,
        img_size=int(settings["image_size"]),
    )
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    if missing or unexpected:
        print(f"Loaded classifier checkpoint | missing_keys={len(missing)} | unexpected_keys={len(unexpected)}")
    return model


def main() -> None:
    args = parse_args()

    checkpoint_path = args.checkpoint.resolve()
    checkpoint_dir = checkpoint_path.parent
    metadata = load_json_if_exists(checkpoint_dir / "metadata.json") or {}
    train_args = load_json_if_exists(checkpoint_dir / "train_args.json") or {}

    checkpoint_payload = torch.load(checkpoint_path, map_location="cpu")
    if not isinstance(checkpoint_payload, dict):
        raise RuntimeError(f"Unsupported checkpoint format: {checkpoint_path}")
    state_dict = checkpoint_payload.get("model")
    if not isinstance(state_dict, dict):
        raise RuntimeError(f"Checkpoint does not contain a model state_dict: {checkpoint_path}")

    settings = resolve_runtime_settings(args, metadata, train_args, checkpoint_payload)
    _, eval_transform = build_transforms(
        int(settings["image_size"]),
        settings["image_mean"],
        settings["image_std"],
        hflip_prob=0.0,
        rotate_degrees=0.0,
    )
    model = build_model(state_dict, settings, metadata)

    test_images_dir = args.test_images_dir.resolve()
    image_index = build_image_index(test_images_dir)
    if not image_index:
        raise RuntimeError(f"No images found under {test_images_dir}")

    sample_submission_path = args.sample_submission.resolve()
    if sample_submission_path.is_file():
        image_ids = read_submission_ids(sample_submission_path)
    else:
        image_ids = sorted(image_index.keys())

    missing_image_ids = [image_id for image_id in image_ids if image_id not in image_index]
    if missing_image_ids:
        raise RuntimeError(f"Missing test images for sample submission ids; examples: {missing_image_ids[:5]}")

    dataset = TestImageDataset(image_ids=image_ids, image_index=image_index, transform=eval_transform)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=args.device.startswith("cuda"),
        collate_fn=collate_test_batch,
    )

    device = torch.device(args.device)
    model = model.to(device)
    model.eval()
    autocast_enabled = device.type == "cuda"

    print(f"Inference config | test_images_dir={test_images_dir} | image_size={settings['image_size']}")

    ordered_ids: List[str] = []
    raw_probabilities: List[torch.Tensor] = []
    with torch.no_grad():
        for pixel_values, batch_ids in loader:
            pixel_values = pixel_values.to(device, non_blocking=True)
            with torch.amp.autocast(device_type=device.type, enabled=autocast_enabled):
                logits = model(pixel_values)
            if logits.shape[1] == 1:
                prob_pos = torch.sigmoid(logits[:, 0])
            else:
                prob_pos = torch.softmax(logits, dim=1)[:, POSITIVE_LABEL]
            ordered_ids.extend(batch_ids)
            raw_probabilities.append(prob_pos.detach().cpu())

    if ordered_ids != image_ids:
        raise RuntimeError("Inference order mismatch; aborting to avoid writing a corrupted submission")
    raw_prob_pos = torch.cat(raw_probabilities) if raw_probabilities else torch.empty(0, dtype=torch.float32)
    labels = (raw_prob_pos >= float(settings["threshold"])).to(torch.int64)

    output_csv = args.output_csv.resolve()
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with output_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["id", "label"])
        for image_id, label in zip(ordered_ids, labels.tolist()):
            writer.writerow([image_id, int(label)])

    df = pd.read_csv(output_csv)
    print(df["label"].value_counts())

    if args.output_prob_csv is not None:
        output_prob_csv = args.output_prob_csv.resolve()
        output_prob_csv.parent.mkdir(parents=True, exist_ok=True)
        with output_prob_csv.open("w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["id", "prob_pos", "prob_pos_corrected", "label"])
            for image_id, raw_prob, label in zip(ordered_ids, raw_prob_pos.tolist(), labels.tolist()):
                writer.writerow([image_id, raw_prob, raw_prob, int(label)])

    positive_predictions = int(labels.sum().item())
    print(
        f"Wrote {len(ordered_ids)} predictions to {output_csv} | "
        f"threshold={float(settings['threshold']):.6f} | positive_predictions={positive_predictions}"
    )


if __name__ == "__main__":
    main()
