"""Choose FlexAttention head buckets from a calibrated STA strategy.

The optimizer minimizes the number of padded head slots actually exercised by
the strategy, subject to a limit on strategy-specific bucket sizes. A final
fallback bucket (12 by default) keeps the result valid for other Wan layers.
This module intentionally uses only the Python standard library.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Mapping, Sequence


def head_count_histogram(strategy: Mapping[str, Any]) -> dict[int, int]:
    """Count (step, layer) entries by number of non-full attention heads."""
    masks = strategy.get("masks")
    if not isinstance(masks, list):
        raise ValueError("strategy must contain a list-valued 'masks'")

    histogram: dict[int, int] = {}
    for step_masks in masks:
        if not isinstance(step_masks, list):
            raise ValueError("each strategy step must contain a list of layers")
        for layer_masks in step_masks:
            if not isinstance(layer_masks, list):
                raise ValueError("each strategy layer must contain a list of heads")
            count = sum(mask != "full" for mask in layer_masks)
            histogram[count] = histogram.get(count, 0) + 1
    return dict(sorted(histogram.items()))


def optimize_head_buckets(
    histogram: Mapping[int, int],
    *,
    max_buckets: int = 4,
    fallback_bucket: int = 12,
) -> tuple[int, ...]:
    """Minimize weighted padding using at most ``max_buckets`` observed sizes.

    The fallback is appended when the largest observed local-head count is
    smaller than ``fallback_bucket``. Thus a strategy with counts through 9
    can select (for example) (3, 6, 9, 12): three optimized shapes plus a
    compatibility shape for unseen counts 10 through 12.
    """
    if max_buckets < 1:
        raise ValueError("max_buckets must be at least 1")
    if fallback_bucket < 1:
        raise ValueError("fallback_bucket must be positive")
    normalized: dict[int, int] = {}
    for count, frequency in histogram.items():
        if not isinstance(count, int) or count < 0 or count > fallback_bucket:
            raise ValueError("head counts must be integers within fallback range")
        if not isinstance(frequency, int) or frequency < 0:
            raise ValueError("histogram frequencies must be non-negative integers")
        normalized[count] = normalized.get(count, 0) + frequency

    observed_max = max((count for count, frequency in normalized.items()
                        if count > 0 and frequency > 0), default=0)
    if observed_max == 0:
        return (fallback_bucket,)

    counts = [normalized.get(count, 0) for count in range(observed_max + 1)]

    # dp[k][end] stores the least padding cost and bucket boundaries after
    # partitioning head counts 1..end into exactly k contiguous intervals.
    dp: list[dict[int, tuple[int, tuple[int, ...]]]] = [dict()
                                                            for _ in range(max_buckets + 1)]
    for end in range(1, observed_max + 1):
        cost = sum((end - count) * counts[count]
                   for count in range(1, end + 1))
        dp[1][end] = (cost, (end,))

    for bucket_count in range(2, max_buckets + 1):
        for end in range(bucket_count, observed_max + 1):
            best: tuple[int, tuple[int, ...]] | None = None
            for previous_end in range(bucket_count - 1, end):
                prior = dp[bucket_count - 1].get(previous_end)
                if prior is None:
                    continue
                cost = sum((end - count) * counts[count]
                           for count in range(previous_end + 1, end + 1))
                candidate = (prior[0] + cost, prior[1] + (end,))
                if best is None or candidate < best:
                    best = candidate
            if best is not None:
                dp[bucket_count][end] = best

    candidates = [dp[k][observed_max] for k in range(1, min(max_buckets, observed_max) + 1)
                  if observed_max in dp[k]]
    _, boundaries = min(candidates, key=lambda item: (item[0], len(item[1]), item[1]))
    if boundaries[-1] < fallback_bucket:
        boundaries += (fallback_bucket,)
    return boundaries


def padding_slots(histogram: Mapping[int, int], buckets: Sequence[int]) -> int:
    """Return the strategy-weighted number of padded head slots."""
    total = 0
    for count, frequency in histogram.items():
        if count <= 0:
            continue
        slots = next((bucket for bucket in buckets if bucket >= count), None)
        if slots is None:
            raise ValueError(f"no bucket can hold {count} local heads")
        total += (slots - count) * frequency
    return total


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--strategy", type=Path, required=True)
    parser.add_argument("--max-buckets", type=int, default=4)
    parser.add_argument("--fallback-bucket", type=int, default=12)
    parser.add_argument("--baseline", type=int, nargs="+", default=(4, 8, 12))
    args = parser.parse_args()

    strategy = json.loads(args.strategy.read_text(encoding="utf-8"))
    histogram = head_count_histogram(strategy)
    optimized = optimize_head_buckets(
        histogram, max_buckets=args.max_buckets,
        fallback_bucket=args.fallback_bucket)
    useful_slots = sum(count * frequency for count, frequency in histogram.items())
    baseline_padding = padding_slots(histogram, args.baseline)
    optimized_padding = padding_slots(histogram, optimized)
    print(json.dumps({
        "strategy": str(args.strategy),
        "head_count_histogram": histogram,
        "baseline_buckets": args.baseline,
        "optimized_buckets": optimized,
        "useful_local_head_slots": useful_slots,
        "baseline_padding_slots": baseline_padding,
        "optimized_padding_slots": optimized_padding,
        "padding_reduction_percent": (
            100.0 * (baseline_padding - optimized_padding) / baseline_padding
            if baseline_padding else 0.0),
    }, indent=2))


if __name__ == "__main__":
    main()
