#!/usr/bin/env python3
"""Weighted ensemble of multiple probability CSVs."""

import argparse
import pandas as pd
import numpy as np


def main():
    parser = argparse.ArgumentParser(
        description="Weighted ensemble: average probabilities from multiple model prob CSVs."
    )
    parser.add_argument(
        "--inputs", "-i", nargs="+", required=True,
        help="Paths to input prob CSVs (must have 'id' and 'prob_pos' columns)."
    )
    parser.add_argument(
        "--weights", "-w", nargs="+", type=float, default=None,
        help="Weights for each input CSV. If omitted, equal weights are used."
    )
    parser.add_argument(
        "--output", "-o", type=str, default="submission_ensemble.csv",
        help="Path to output ensemble CSV."
    )
    parser.add_argument(
        "--threshold", "-t", type=float, default=0.5,
        help="Classification threshold. Default: 0.5."
    )
    args = parser.parse_args()

    if args.weights is not None and len(args.weights) != len(args.inputs):
        raise ValueError(f"Number of weights ({len(args.weights)}) must match number of inputs ({len(args.inputs)}).")

    weights = args.weights if args.weights else [1.0 / len(args.inputs)] * len(args.inputs)
    total_w = sum(weights)
    weights = [w / total_w for w in weights]

    dfs = []
    for path in args.inputs:
        df = pd.read_csv(path, dtype={"id": str})
        if "prob_pos" not in df.columns:
            raise ValueError(f"{path} must have a 'prob_pos' column.")
        dfs.append(df[["id", "prob_pos"]])

    # Merge on id
    m = dfs[0].rename(columns={"prob_pos": "p0"})
    for i, df in enumerate(dfs[1:], 1):
        m = m.merge(df.rename(columns={"prob_pos": f"p{i}"}), on="id")

    # Weighted average
    prob_cols = ["p0"] + [f"p{i}" for i in range(1, len(dfs))]
    probs = np.average(m[prob_cols].values, axis=1, weights=weights)

    m["label"] = (probs >= args.threshold).astype(int)
    m[["id", "label"]].to_csv(args.output, index=False)

    weight_str = ", ".join(f"{w:.3f}" for w in weights)
    n_pos = int(m["label"].sum())
    print(f"Ensemble weights: [{weight_str}]")
    print(f"Saved {args.output}: {len(m)} rows, {n_pos} positive (threshold={args.threshold})")


if __name__ == "__main__":
    main()
