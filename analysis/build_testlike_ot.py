#!/usr/bin/env python3
"""Build test-like validation candidates via optimal transport / kernel herding.

Methods:
  - sinkhorn: Sinkhorn OT coupling; select candidates with highest
    transport mass to the test set.
  - herding: Kernel herding (Frank-Wolfe for MMD minimization).
    Equivalent to greedy MMD but formulated as matching in RKHS.

References:
  - Genevay et al., "Stochastic Optimization for Large-scale Optimal Transport" (2016)
  - Chen et al., "Herding as a Learning System with Edge-of-Chaos Dynamics" (2010)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import ot
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from build_testlike_val import (
    build_manifest,
    extract_dino_timm_features,
    extract_stats_features,
    IMAGE_SUFFIXES,
)


def rbf_kernel_xy(
    X: np.ndarray, Y: np.ndarray, sigma: float
) -> np.ndarray:
    X2 = (X**2).sum(axis=1)[:, None]
    Y2 = (Y**2).sum(axis=1)[None, :]
    dist = X2 + Y2 - 2 * np.dot(X, Y.T.astype(X.dtype))
    dist = np.maximum(dist, 0)
    return np.exp(-dist / (2 * sigma**2))


def ot_sinkhorn_selection(
    X_cand: np.ndarray,
    X_test: np.ndarray,
    n_select: int,
    reg: float = 0.1,
    seed: int = 42,
) -> np.ndarray:
    """Select candidates using Sinkhorn OT transport mass.

    1. Compute cost matrix (Euclidean distance) between candidates and test.
    2. Solve entropy-regularized OT (Sinkhorn) with uniform weights.
    3. Score each candidate by its total outgoing transport mass.
    4. Return indices of top-n candidates.
    """
    m = X_cand.shape[0]
    t = X_test.shape[0]

    if n_select >= m:
        return np.arange(m)

    a = np.ones(m) / m
    b = np.ones(t) / t

    C = ot.dist(X_cand.astype(np.float64), X_test.astype(np.float64), metric="sqeuclidean")

    P = ot.sinkhorn(a, b, C, reg, numItermax=2000, stopThr=1e-8, verbose=False)

    scores = P.sum(axis=1)
    idx = np.argsort(-scores)
    return idx[:n_select]


def ot_sinkhorn_stratified(
    X_cand: np.ndarray,
    X_test: np.ndarray,
    labels: np.ndarray,
    n_select: int,
    reg: float = 0.1,
    seed: int = 42,
) -> np.ndarray:
    """Stratified Sinkhorn OT selection (per-class)."""
    unique_labels = sorted(set(labels.astype(int).tolist()))
    n_per_label = max(1, n_select // len(unique_labels))
    remainder = n_select - n_per_label * len(unique_labels)

    all_indices: list[int] = []
    rng = np.random.default_rng(seed)

    for lidx, label in enumerate(unique_labels):
        extra = 1 if lidx < remainder else 0
        n_this = n_per_label + extra
        mask = labels.astype(int) == int(label)
        local_idx = np.where(mask)[0]
        if len(local_idx) <= n_this:
            all_indices.extend(local_idx.tolist())
        else:
            local_X = X_cand[local_idx]
            selected_local = ot_sinkhorn_selection(
                local_X, X_test, n_this, reg=reg, seed=seed + int(label)
            )
            all_indices.extend(int(local_idx[s]) for s in selected_local)

    rng.shuffle(all_indices)
    return np.array(all_indices)


def kernel_herding_selection(
    X_cand: np.ndarray,
    X_test: np.ndarray,
    n_select: int,
    sigma: float | None = None,
    seed: int = 42,
) -> np.ndarray:
    """Kernel Herding / Frank-Wolfe for MMD greedy selection.

    This is equivalent to the MMD greedy algorithm but uses a different
    formulation: at each step, selects the candidate that maximizes the
    reduction in RKHS distance between the empirical mean embedding of
    the selected set and the test set.

    MMD^2(S, T) = ||1/|S| Σ φ(x) - 1/|T| Σ φ(y)||^2

    Frank-Wolfe step: select x ∈ candidate set that minimizes
    ⟨∇ MMD^2(μ_S, μ_T), φ(x)⟩ = 2/(|S|+1) * [1/|S| Σ k(x, x_i) - 1/|T| Σ k(x, y_j)]

    For greedy addition, at each step we want to minimize the final MMD^2,
    which is equivalent to the MMD greedy from build_testlike_mmd.py.
    This is provided here as an alternative formulation for reference.
    """
    m = X_cand.shape[0]
    t = X_test.shape[0]

    if n_select >= m:
        return np.arange(m)

    if sigma is None:
        dists = ((X_test[:, None, :] - X_test[None, :, :]) ** 2).sum(axis=-1)
        sigma = float(np.median(np.sqrt(dists[dists > 0]))) if (dists > 0).any() else 1.0

    rng = np.random.default_rng(seed)
    selected: list[int] = []
    remaining = list(range(m))

    first = int(rng.integers(0, m))
    selected.append(first)
    remaining.remove(first)

    cross_score = rbf_kernel_xy(X_cand, X_test, sigma).sum(axis=1).astype(np.float64)

    K_tt = rbf_kernel_xy(X_test, X_test, sigma)
    mu_T2 = float(K_tt.sum() / (t * t))

    self_sq = 1.0
    cross_sq = cross_score[first]

    acc_self = rbf_kernel_xy(
        X_cand[first : first + 1], X_cand, sigma
    ).ravel().astype(np.float64)
    acc_self[first] -= 1.0

    for step in range(1, n_select):
        s_val = step + 1
        best_idx = -1
        best_mmd2 = np.inf

        for i in remaining:
            self_inc = 2.0 * acc_self[i] + 1.0
            cross_inc = cross_score[i]
            mu_S2 = (self_sq + self_inc) / (s_val * s_val)
            mu_ST = (cross_sq + cross_inc) / (s_val * t)
            mmd2 = mu_S2 + mu_T2 - 2.0 * mu_ST
            if mmd2 < best_mmd2:
                best_mmd2 = mmd2
                best_idx = i

        selected.append(best_idx)
        remaining.remove(best_idx)

        self_sq += 2.0 * acc_self[best_idx]
        cross_sq += cross_score[best_idx]

        k_new = rbf_kernel_xy(
            X_cand[best_idx : best_idx + 1], X_cand, sigma
        ).ravel().astype(np.float64)
        k_new[best_idx] = 0.0
        acc_self += k_new

    return np.array(selected)


def kernel_herding_stratified(
    X_cand: np.ndarray,
    X_test: np.ndarray,
    labels: np.ndarray,
    n_select: int,
    sigma: float | None = None,
    seed: int = 42,
) -> np.ndarray:
    """Stratified kernel herding selection."""
    unique_labels = sorted(set(labels.astype(int).tolist()))
    n_per_label = max(1, n_select // len(unique_labels))
    remainder = n_select - n_per_label * len(unique_labels)

    all_indices: list[int] = []
    rng = np.random.default_rng(seed)

    for lidx, label in enumerate(unique_labels):
        extra = 1 if lidx < remainder else 0
        n_this = n_per_label + extra
        mask = labels.astype(int) == int(label)
        local_idx = np.where(mask)[0]
        if len(local_idx) <= n_this:
            all_indices.extend(local_idx.tolist())
        else:
            local_X = X_cand[local_idx]
            selected_local = kernel_herding_selection(
                local_X, X_test, n_this, sigma=sigma, seed=seed + int(label)
            )
            all_indices.extend(int(local_idx[s]) for s in selected_local)

    rng.shuffle(all_indices)
    return np.array(all_indices)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="OT / Kernel Herding test-like validation selection"
    )
    parser.add_argument(
        "--train-labels-csv", type=Path, default=Path("data/train_labels.csv")
    )
    parser.add_argument(
        "--myval-labels-csv", type=Path, default=Path("data/myval/labels.csv")
    )
    parser.add_argument(
        "--train-crop-dir", type=Path, default=Path("preprocess/bbox_crop/train")
    )
    parser.add_argument(
        "--myval-crop-dir", type=Path, default=Path("preprocess/bbox_crop/myval")
    )
    parser.add_argument(
        "--test-crop-dir", type=Path, default=Path("preprocess/bbox_crop/test")
    )
    parser.add_argument("--mytest-root", type=Path, default=Path("mytest"))
    parser.add_argument(
        "--not-stone-txt",
        type=Path,
        default=Path("post_process/not-stone_best_071962.txt"),
    )
    parser.add_argument("--out-dir", type=Path, default=Path("analysis/testlike_ot"))
    parser.add_argument(
        "--method",
        choices=("sinkhorn", "herding"),
        default="sinkhorn",
        help="Selection method: sinkhorn (OT) or herding (kernel herding).",
    )
    parser.add_argument("--top-n", type=int, default=400)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--fit-sources",
        type=str,
        default="train,myval,test,mytest",
    )
    parser.add_argument(
        "--candidate-sources",
        type=str,
        default="train,myval",
    )
    parser.add_argument(
        "--feature-sources",
        type=str,
        default="train,myval,test,mytest",
    )
    parser.add_argument(
        "--feature-backend", choices=("stats", "dino_timm"), default="stats"
    )
    parser.add_argument("--dino-model", type=str, default="vit_base_patch14_dinov2")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if __import__("torch").cuda.is_available() else "cpu",
    )
    parser.add_argument("--pca-components", type=int, default=64)
    parser.add_argument("--reg", type=float, default=0.1, help="Sinkhorn regularization strength.")
    parser.add_argument("--sigma", type=float, default=None, help="RBF kernel bandwidth for herding.")
    parser.add_argument("--stratified", action="store_true", help="Stratified per-class selection.")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)

    manifest = build_manifest(args)
    manifest.to_csv(args.out_dir / "manifest.csv", index=False)

    fit_sources = {item.strip() for item in args.fit_sources.split(",") if item.strip()}
    candidate_sources = {
        item.strip() for item in args.candidate_sources.split(",") if item.strip()
    }
    feature_sources = {
        item.strip() for item in args.feature_sources.split(",") if item.strip()
    }

    required_sources = fit_sources | candidate_sources | {"test"}
    missing_required = required_sources - feature_sources
    if missing_required:
        raise RuntimeError(
            f"--feature-sources must include required sources: {sorted(missing_required)}"
        )

    feature_df = (
        manifest[
            (manifest["has_image"]) & (manifest["source"].isin(feature_sources))
        ]
        .copy()
        .reset_index(drop=True)
    )
    paths = feature_df["path"].astype(str).tolist()

    if args.feature_backend == "stats":
        features = extract_stats_features(paths)
    else:
        features = extract_dino_timm_features(
            paths=paths,
            model_name=args.dino_model,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            device=args.device,
        )

    fit_mask = feature_df["source"].isin(fit_sources).to_numpy()
    if not fit_mask.any():
        raise RuntimeError(f"No rows matched --fit-sources={args.fit_sources}")

    scaler = StandardScaler().fit(features[fit_mask])
    features_scaled = scaler.transform(features)

    pca_components = min(args.pca_components, int(fit_mask.sum()), features_scaled.shape[1])
    pca = PCA(n_components=pca_components, random_state=args.seed).fit(
        features_scaled[fit_mask]
    )
    features_pca = pca.transform(features_scaled)
    features_norm = features_pca / np.maximum(
        np.linalg.norm(features_pca, axis=1, keepdims=True), 1e-8
    )

    test_mask = (feature_df["source"] == "test") & (~feature_df["is_not_stone"])
    test_features = features_norm[test_mask.to_numpy()]
    if len(test_features) == 0:
        raise RuntimeError("No test anchor images found after not-stone filtering.")

    cand_mask = (
        feature_df["source"].isin(candidate_sources) & feature_df["label"].notna()
    )
    cand_indices = np.where(cand_mask.to_numpy())[0]
    cand_features = features_norm[cand_indices]
    cand_labels = feature_df["label"].iloc[cand_indices].to_numpy()

    print(f"Method: {args.method}")
    print(f"Test anchor samples: {test_features.shape[0]}")
    print(f"Candidate samples:   {cand_features.shape[0]}")

    if args.method == "sinkhorn":
        if args.stratified:
            selected_local_idx = ot_sinkhorn_stratified(
                cand_features, test_features, cand_labels,
                args.top_n, reg=args.reg, seed=args.seed,
            )
        else:
            selected_local_idx = ot_sinkhorn_selection(
                cand_features, test_features,
                args.top_n, reg=args.reg, seed=args.seed,
            )
    else:
        if args.stratified:
            selected_local_idx = kernel_herding_stratified(
                cand_features, test_features, cand_labels,
                args.top_n, sigma=args.sigma, seed=args.seed,
            )
        else:
            selected_local_idx = kernel_herding_selection(
                cand_features, test_features,
                args.top_n, sigma=args.sigma, seed=args.seed,
            )

    selected_global_idx = cand_indices[selected_local_idx]
    selected_df = feature_df.iloc[selected_global_idx].copy()

    out_cols = [
        "sample_id", "source", "image_id", "label", "path",
        "mask_status", "is_not_stone",
    ]
    output = selected_df[out_cols].reset_index(drop=True)
    output.to_csv(args.out_dir / "test_like_val_ot.csv", index=False)

    summary = {
        "method": args.method,
        "stratified": args.stratified,
        "top_n": int(args.top_n),
        "test_anchor_count": int(test_features.shape[0]),
        "candidate_count": int(cand_features.shape[0]),
        "feature_backend": args.feature_backend,
        "by_source": output["source"].value_counts().to_dict(),
        "by_label": output["label"].astype(int).value_counts().to_dict(),
        "output": str(args.out_dir / "test_like_val_ot.csv"),
    }
    if args.method == "sinkhorn":
        summary["reg"] = args.reg
    else:
        summary["sigma"] = args.sigma if args.sigma else "auto"

    (args.out_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
