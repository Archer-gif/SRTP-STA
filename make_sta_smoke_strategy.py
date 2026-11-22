"""Create an explicit all-full STA mask table for integration smoke tests only."""

import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=4)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--one-sparse-head", action="store_true",
                        help="exercise the sparse kernel on step 0/layer 0/head 0")
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("steps must be positive")
    data = {"model": "Wan2.1-T2V-1.3B", "total_steps": args.steps,
            "tile_size": [3, 5, 4], "calibrated": False,
            "purpose": "integration_smoke_only",
            "masks": [[["full"] * 12 for _ in range(30)]
                      for _ in range(args.steps)]}
    if args.one_sparse_head:
        data["masks"][0][0][0] = [1, 2, 2]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(data) + "\n", encoding="utf-8")
    print(args.out)


if __name__ == "__main__":
    main()
