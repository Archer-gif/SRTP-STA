"""Build STA strategies that use a cross-prompt robust error criterion.

The shipped strategies threshold the *mean* relative error over the 16
calibration prompts. A head whose mean error is low but whose error on one
prompt is large still gets windowed, and that is the kind of head that breaks
the video. This script aggregates the per-prompt errors with max / p90 / mean
plus a spread penalty so that the selection reflects worst-case behaviour.
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
from collections import defaultdict
from math import prod
from pathlib import Path

CANDIDATES = ((1, 2, 2), (2, 2, 2), (3, 3, 3), (5, 3, 5))
LAYERS = 30
HEADS = 12


def load_errors(paths: list[Path]) -> dict:
    """(step, layer, head, window) -> list of per-prompt relative errors."""
    errors = defaultdict(list)
    for path in paths:
        with path.open(newline="", encoding="utf-8") as file:
            for row in csv.DictReader(file):
                energy = float(row["teacher_energy"])
                if energy <= 0:
                    continue
                key = (int(row["step"]), int(row["layer"]), int(row["head"]),
                       tuple(int(n) for n in row["window"].split(",")))
                errors[key].append(float(row["sse"]) / energy)
    return errors


def aggregate(values: list[float], mode: str) -> float:
    if not values:
        return float("inf")
    if mode == "mean":
        return statistics.mean(values)
    if mode == "max":
        return max(values)
    if mode == "p90":
        ordered = sorted(values)
        index = min(len(ordered) - 1, int(round(0.9 * (len(ordered) - 1))))
        return ordered[index]
    if mode.startswith("mean+"):  # mean + k * std
        k = float(mode[5:])
        return statistics.mean(values) + k * (statistics.pstdev(values)
                                              if len(values) > 1 else 0.0)
    raise ValueError(f"unknown aggregation {mode}")


def build(errors: dict, *, total_steps: int, keep_full_steps: int,
          threshold: float, mode: str) -> dict:
    masks = []
    for step in range(total_steps):
        step_masks = []
        for layer in range(LAYERS):
            layer_masks = []
            for head in range(HEADS):
                if step < keep_full_steps:
                    layer_masks.append("full")
                    continue
                passing = []
                complete = True
                for window in CANDIDATES:
                    values = errors.get((step, layer, head, window))
                    if not values:
                        complete = False
                        break
                    if aggregate(values, mode) <= threshold:
                        passing.append((prod(window), window))
                if not complete or not passing:
                    layer_masks.append("full")
                else:
                    layer_masks.append(list(sorted(passing)[0][1]))
            step_masks.append(layer_masks)
        masks.append(step_masks)
    return {"model": "Wan2.1-T2V-1.3B", "total_steps": total_steps,
            "tile_size": [3, 5, 4], "calibrated": True,
            "keep_full_steps": keep_full_steps,
            "criterion": f"{mode}<={threshold}", "masks": masks}


def describe(strategy: dict) -> str:
    counts = [sum(1 for head in layer if head != "full")
              for step in strategy["masks"] for layer in step]
    per_step = [sum(1 for layer in step for head in layer if head != "full") / LAYERS
                for step in strategy["masks"]]
    return (f"mean {sum(counts) / len(counts):.2f} local heads/layer, "
            f"total {sum(counts)}, max {max(counts)}, "
            f"step12 {per_step[12]:.1f}, step49 {per_step[49]:.1f}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--calibration-dir", type=Path, required=True)
    parser.add_argument("--aggregate", default="max",
                        help="mean | max | p90 | mean+K")
    parser.add_argument("--threshold", type=float, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--keep-full-steps", type=int, default=12)
    args = parser.parse_args()

    paths = sorted(args.calibration_dir.glob("prompt_*.csv"))
    errors = load_errors(paths)
    strategy = build(errors, total_steps=args.steps,
                     keep_full_steps=args.keep_full_steps,
                     threshold=args.threshold, mode=args.aggregate)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(strategy) + "\n", encoding="utf-8")
    print(f"{args.out.name}: {describe(strategy)}")


if __name__ == "__main__":
    main()
