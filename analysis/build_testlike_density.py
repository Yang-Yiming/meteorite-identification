#!/usr/bin/env python3
"""Build test-like validation candidates via density ratio sampling (uLSIF).

This method estimates the density ratio w(x) = p_test(x) / p_candidate(x)
using unconstrained Least-Squares Importance Fitting (uLSIF), then samples
candidates proportionally to the estimated ratio to match the test distribution.

Reference: Kanamori et al., "A Least-squares Approach to Direct Importance Estimation" (2009)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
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
    """RBF kernel between X (m×d) and Y (n×d) -> m×n."""
    X2 = (X**2).sum(axis=1)[:, None]
    Y2 = (Y**2).sum(axis=1)[None, :]
    dist = X2 + Y2 - 2 * np.dot(X, Y.T.astype(X.dtype))
    dist = np.maximum(dist, 0)
    return np.exp(-dist / (2 * sigma**2))


def ulsif_density_ratios(
    X_cand: np.ndarray,
    X_test: np.ndarray,
    sigma: float | None = None,
    lam: float = 0.1,
    n_centers: int | None = None,
) -> np.ndarray:
    """Estimate w(x) = p_test(x) / p_candidate(x) for each candidate via uLSIF.

    Returns array of density ratios for each candidate sample.
    """
    m = X_cand.shape[0]
    t = X_test.shape[0]

    if sigma is None:
        dists = ((X_cand[:, None, :] - X_cand[None, :, :]) ** 2).sum(axis=-1)
        sigma = float(np.median(np.sqrt(dists[dists > 0]))) if (dists > 0).any() else 1.0

    if n_centers is None:
        n_centers = min(t, 100)

    if t <= n_centers:
        centers = X_test
    else:
        rng = np.random.default_rng(42)
        idx = rng.choice(t, size=n_centers, replace=False)
        centers = X_test[idx]

    b = centers.shape[0]
    K_c_centers = rbf_kernel_xy(X_cand, centers, sigma)
    K_t_centers = rbf_kernel_xy(X_test, centers, sigma)

    H_hat = (K_c_centers.T @ K_c_centers) / m
    h_hat = K_t_centers.mean(axis=0)

    alpha = np.linalg.solve(H_hat + lam * np.eye(b), h_hat)

    w = K_c_centers @ alpha
    return w


def density_ratio_sample(
    X_cand: np.ndarray,
    X_test: np.ndarray,
    n_select: int,
    sigma: float | None = None,
    lam: float = 0.1,
    n_centers: int | None = None,
    seed: int = 42,
) -> np.ndarray:
    """Sample candidates proportionally to estimated density ratio.

    Returns indices into X_cand of selected samples.
    """
    m = X_cand.shape[0]
    if n_select >= m:
        return np.arange(m)

    w = ulsif_density_ratios(X_cand, X_test, sigma=sigma, lam=lam, n_centers=n_centers)
    w = np.maximum(w, 0.0)
    if w.sum() < 1e-12:
        rng = np.random.default_rng(seed)
        return rng.choice(m, size=n_select, replace=False)

    probs = w / w.sum()
    rng = np.random.default_rng(seed)
    selected = rng.choice(m, size=n_select, replace=False, p=probs)
    return selected


def density_ratio_topk(
    X_cand: np.ndarray,
    X_test: np.ndarray,
    n_select: int,
    sigma: float | None = None,
    lam: float = 0.1,
    n_centers: int | None = None,
) -> np.ndarray:
    """Select top-n candidates with highest density ratio (noiseless selection)."""
    m = X_cand.shape[0]
    if n_select >= m:
        return np.arange(m)

    w = ulsif_density_ratios(X_cand, X_test, sigma=sigma, lam=lam, n_centers=n_centers)
    idx = np.argsort(-w)
    return idx[:n_select]


def density_ratio_stratified(
    X_cand: np.ndarray,
    X_test: np.ndarray,
    labels: np.ndarray,
    n_select: int,
    sigma: float | None = None,
    lam: float = 0.1,
    n_centers: int | None = None,
    seed: int = 42,
) -> np.ndarray:
    """Stratified (per-class) density ratio sampling."""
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
            local_X_cand = X_cand[local_idx]
            selected_local = density_ratio_sample(
                local_X_cand, X_test, n_this,
                sigma=sigma, lam=lam, n_centers=n_centers, seed=seed + int(label),
            )
            all_indices.extend(int(local_idx[s]) for s in selected_local)

    rng.shuffle(all_indices)
    return np.array(all_indices)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Density ratio (uLSIF) test-like validation selection"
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
    parser.add_argument(
        "--out-dir", type=Path, default=Path("analysis/testlike_density")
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
    parser.add_argument("--sigma", type=float, default=None, help="RBF kernel bandwidth. Auto if not set.")
    parser.add_argument("--lam", type=float, default=0.1, help="L2 regularization for uLSIF.")
    parser.add_argument("--n-centers", type=int, default=None, help="Number of basis centers for uLSIF.")
    parser.add_argument(
        "--mode", choices=("sample", "topk"), default="sample",
        help="sample=proportional sampling, topk=deterministic top-k by ratio.",
    )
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

    print(f"Test anchor samples: {test_features.shape[0]}")
    print(f"Candidate samples:   {cand_features.shape[0]}")
    print(f"Sigma: {args.sigma if args.sigma else 'auto'}")
    print(f"Lambda: {args.lam}")
    print(f"Mode: {args.mode}")

    if args.stratified:
        selected_local_idx = density_ratio_stratified(
            cand_features,
            test_features,
            cand_labels,
            args.top_n,
            sigma=args.sigma,
            lam=args.lam,
            n_centers=args.n_centers,
            seed=args.seed,
        )
    elif args.mode == "topk":
        selected_local_idx = density_ratio_topk(
            cand_features,
            test_features,
            args.top_n,
            sigma=args.sigma,
            lam=args.lam,
            n_centers=args.n_centers,
        )
    else:
        selected_local_idx = density_ratio_sample(
            cand_features,
            test_features,
            args.top_n,
            sigma=args.sigma,
            lam=args.lam,
            n_centers=args.n_centers,
            seed=args.seed,
        )

    selected_global_idx = cand_indices[selected_local_idx]
    selected_df = feature_df.iloc[selected_global_idx].copy()

    out_cols = [
        "sample_id", "source", "image_id", "label", "path",
        "mask_status", "is_not_stone",
    ]
    output = selected_df[out_cols].reset_index(drop=True)
    output.to_csv(args.out_dir / "test_like_val_density.csv", index=False)

    summary = {
        "method": "density_ratio_ulsif",
        "mode": args.mode,
        "stratified": args.stratified,
        "top_n": int(args.top_n),
        "test_anchor_count": int(test_features.shape[0]),
        "candidate_count": int(cand_features.shape[0]),
        "sigma": args.sigma if args.sigma else "auto",
        "lambda": args.lam,
        "n_centers": args.n_centers if args.n_centers else min(test_features.shape[0], 100),
        "feature_backend": args.feature_backend,
        "by_source": output["source"].value_counts().to_dict(),
        "by_label": output["label"].astype(int).value_counts().to_dict(),
        "output": str(args.out_dir / "test_like_val_density.csv"),
    }
    (args.out_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
