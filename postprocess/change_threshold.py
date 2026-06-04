#!/usr/bin/env python3
"""Change classification threshold for a probability CSV."""

import argparse
import pandas as pd


def main():
    parser = argparse.ArgumentParser(
        description="Convert a probability CSV to a submission CSV at a given threshold."
    )
    parser.add_argument(
        "--input", "-i", type=str, required=True,
        help="Path to input prob CSV (must have 'id' and 'prob_pos' columns)."
    )
    parser.add_argument(
        "--output", "-o", type=str, default="submission.csv",
        help="Path to output submission CSV."
    )
    parser.add_argument(
        "--threshold", "-t", type=float, default=0.5,
        help="Classification threshold. Default: 0.5."
    )
    args = parser.parse_args()

    df = pd.read_csv(args.input, dtype={"id": str})
    if "prob_pos" not in df.columns:
        raise ValueError("Input CSV must have a 'prob_pos' column.")

    df["label"] = (df["prob_pos"] >= args.threshold).astype(int)
    df[["id", "label"]].to_csv(args.output, index=False)

    n_pos = int(df["label"].sum())
    print(f"Saved {args.output}: {len(df)} rows, {n_pos} positive (threshold={args.threshold})")


if __name__ == "__main__":
    main()
