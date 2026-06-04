#!/usr/bin/env python3
"""Simple model soup: average weights of top-N checkpoints."""
import argparse
import torch
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoints", nargs="+", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--weights", nargs="+", type=float, default=None)
    args = parser.parse_args()

    if args.weights is None:
        args.weights = [1.0] * len(args.checkpoints)
    total_w = sum(args.weights)
    weights = [w / total_w for w in args.weights]

    avg_sd = None
    for ckpt_path, w in zip(args.checkpoints, weights):
        ckpt = torch.load(ckpt_path, map_location="cpu")
        sd = ckpt["model"]
        if avg_sd is None:
            avg_sd = {k: v.float() * w for k, v in sd.items()}
        else:
            for k in sd:
                avg_sd[k] += sd[k].float() * w

    first = torch.load(args.checkpoints[0], map_location="cpu")
    first["model"] = {k: v.to(first["model"][list(first["model"].keys())[0]].dtype) for k, v in avg_sd.items()}
    torch.save(first, args.output)
    print(f"Saved soup to {args.output}")


if __name__ == "__main__":
    main()
