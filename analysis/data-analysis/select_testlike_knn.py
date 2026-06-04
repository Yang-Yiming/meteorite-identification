#!/usr/bin/env python3
r"""KNN-based testlike selection: for each test image, pick k nearest train/myval
neighbours in DINO feature space.  De-duplicate and export the candidate list.

No UMAP involved — distances are raw DINO cosine / L2 distances.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.neighbors import NearestNeighbors

from dino_utils import (
    extract_dino_features,
    ImagePathDataset,
    list_images,
    make_transform,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--test-dir", type=Path, default=Path("silver_data/test"))
    parser.add_argument("--candidate-dirs", type=Path, nargs="+",
                        default=[Path("silver_data/train"), Path("silver_data/myval")])
    parser.add_argument("--dino-model", type=str, default="vit_base_patch14_dinov2")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--device", type=str, default="cuda" if __import__("torch").cuda.is_available() else "cpu")
    parser.add_argument("--k", type=int, default=5, help="k nearest neighbours per test image")
    parser.add_argument("--metric", type=str, default="cosine", choices=["cosine", "euclidean"])
    parser.add_argument("--out-dir", type=Path, default=Path("analysis/data-analysis/outputs/testlike_knn"))
    parser.add_argument("--out-json", type=str, default="testlike_knn.json")
    args = parser.parse_args()

    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    # --- Test features ---
    test_paths = list_images(args.test_dir)
    print(f"Test: {len(test_paths)} images")
    transform = make_transform(args.dino_model, args.device)
    ds_test = ImagePathDataset([str(p) for p in test_paths], transform)
    test_feats = extract_dino_features(ds_test, args.dino_model, args.batch_size, args.num_workers, args.device, desc="DINOv2 test")
    np.save(out_dir / "features_test.npy", test_feats)

    # --- Candidate features ---
    candidate_paths: list[tuple[Path, str]] = []  # (path, source_label)
    candidate_feats: list[np.ndarray] = []
    for d in args.candidate_dirs:
        paths = list_images(d)
        label = d.name if d.name else str(d)
        print(f"Candidate [{label}]: {len(paths)} images")
        ds = ImagePathDataset([str(p) for p in paths], transform)
        feats = extract_dino_features(ds, args.dino_model, args.batch_size, args.num_workers, args.device, desc=f"DINOv2 {label}")
        candidate_feats.append(feats)
        for p in paths:
            candidate_paths.append((p, label))

    all_candidates = np.concatenate(candidate_feats, axis=0)
    print(f"Total candidates: {len(all_candidates)}")

    # --- k-NN ---
    print(f"\nk-NN: k={args.k}, metric={args.metric}")
    nn = NearestNeighbors(n_neighbors=args.k, metric=args.metric, n_jobs=-1)
    nn.fit(all_candidates)
    _, indices = nn.kneighbors(test_feats)

    selected_set: set[int] = set()
    per_test: list[list[int]] = []
    for i, row in enumerate(indices):
        per_test.append(row.tolist())
        selected_set.update(row.tolist())

    selected = sorted(selected_set)
    print(f"Unique candidates selected: {len(selected)} / {len(all_candidates)}")

    # --- Export ---
    result = {
        "test_count": len(test_paths),
        "candidate_count": len(all_candidates),
        "k": args.k,
        "metric": args.metric,
        "selected_count": len(selected),
        "selected": [
            {"path": str(candidate_paths[i][0]), "source": candidate_paths[i][1]}
            for i in selected
        ],
        "per_test": [
            {
                "test_path": str(test_paths[i]),
                "neighbor_indices": per_test[i],
                "neighbor_paths": [str(candidate_paths[j][0]) for j in per_test[i]],
            }
            for i in range(len(test_paths))
        ],
    }

    out_path = out_dir / args.out_json
    with open(out_path, "w") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    print(f"Saved {out_path}")

    # Quick summary of source distribution
    from collections import Counter
    sources = Counter(candidate_paths[i][1] for i in selected)
    print(f"\nSource distribution in selected:")
    for s, c in sources.most_common():
        print(f"  {s}: {c}")


if __name__ == "__main__":
    main()
