"""Build STA strategies whose sparsity threshold follows a per-step schedule.

The shipped strategies use one global relative-MSE threshold, which produces a
monotonically increasing number of local heads towards the last denoising steps
(step 12: ~6.4 heads, step 49: ~9.6 heads). Detail and structure are decided in
the late steps, so this script lets the late steps keep a stricter budget while
earlier steps stay sparse.
"""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from math import prod
from pathlib import Path

CANDIDATES = ((1, 2, 2), (2, 2, 2), (3, 3, 3), (5, 3, 5))
LAYERS = 30
HEADS = 12


def load_totals(paths: list[Path]) -> dict:
    totals = defaultdict(lambda: [0.0, 0.0])
    for path in paths:
        with path.open(newline="", encoding="utf-8") as file:
            for row in csv.DictReader(file):
                key = (int(row["step"]), int(row["layer"]), int(row["head"]),
                       tuple(int(n) for n in row["window"].split(",")))
                totals[key][0] += float(row["sse"])
                totals[key][1] += float(row["teacher_energy"])
    return totals


def parse_schedule(text: str) -> list[tuple[int, int, float]]:
    """'12-34:0.1,35-49:0.02' -> [(12, 34, 0.1), (35, 49, 0.02)]"""
    bands = []
    for item in text.split(","):
        span, threshold = item.split(":")
        start, end = span.split("-")
        bands.append((int(start), int(end), float(threshold)))
    return bands


def build(totals: dict, *, total_steps: int, keep_full_steps: int,
          bands: list[tuple[int, int, float]]) -> dict:
    def threshold_for(step: int) -> float:
        for start, end, threshold in bands:
            if start <= step <= end:
                return threshold
        raise ValueError(f"step {step} is not covered by the schedule")

    masks = []
    for step in range(total_steps):
        step_masks = []
        for layer in range(LAYERS):
            layer_masks = []
            for head in range(HEADS):
                if step < keep_full_steps:
                    layer_masks.append("full")
                    continue
                threshold = threshold_for(step)
                passing = []
                for window in CANDIDATES:
                    observed = totals.get((step, layer, head, window))
                    if not observed or observed[1] <= 0:
                        passing = None
                        break
                    error = observed[0] / observed[1]
                    if error <= threshold:
                        passing.append((prod(window), window))
                if passing is None:
                    layer_masks.append("full")
                elif passing:
                    layer_masks.append(list(sorted(passing)[0][1]))
                else:
                    layer_masks.append("full")
            step_masks.append(layer_masks)
        masks.append(step_masks)
    return {"model": "Wan2.1-T2V-1.3B", "total_steps": total_steps,
            "tile_size": [3, 5, 4], "calibrated": True,
            "keep_full_steps": keep_full_steps,
            "schedule": [list(band) for band in bands],
            "masks": masks}


def describe(strategy: dict) -> str:
    counts = [sum(1 for head in layer if head != "full")
              for step in strategy["masks"] for layer in step]
    by_step = [sum(1 for layer in step for head in layer if head != "full") /
               LAYERS for step in strategy["masks"]]
    return (f"mean {sum(counts) / len(counts):.2f} local heads/layer, "
            f"total {sum(counts)}, step12 {by_step[12]:.1f}, "
            f"step25 {by_step[25]:.1f}, step49 {by_step[49]:.1f}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--calibration-dir", type=Path, required=True)
    parser.add_argument("--schedule", required=True,
                        help="e.g. '12-34:0.1,35-49:0.02'")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--keep-full-steps", type=int, default=12)
    args = parser.parse_args()

    paths = sorted(args.calibration_dir.glob("prompt_*.csv"))
    if not paths:
        parser.error(f"no calibration csv under {args.calibration_dir}")
    totals = load_totals(paths)
    strategy = build(totals, total_steps=args.steps,
                     keep_full_steps=args.keep_full_steps,
                     bands=parse_schedule(args.schedule))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    import json
    args.out.write_text(json.dumps(strategy) + "\n", encoding="utf-8")
    print(f"{args.out}: {describe(strategy)}")


if __name__ == "__main__":
    main()
