"""Paired benchmark of exact reference and fast TC-STA attention paths."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch

from benchmark_head_buckets import (
    capture_mask,
    paired_timing,
    same_visible_set,
    select_cases,
    visible_mask,
)
from correspondence_hybrid_flex import correspondence_hybrid_flex_attention
from correspondence_hybrid_flex_fast import (
    DEFAULT_HEAD_BUCKETS,
    fast_correspondence_hybrid_flex_attention,
)
from head_bucket_optimizer import head_count_histogram


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--strategy", type=Path, required=True)
    parser.add_argument("--warmup", type=int, default=4)
    parser.add_argument("--repeats", type=int, default=20)
    parser.add_argument("--head-buckets", type=int, nargs="+",
                        default=DEFAULT_HEAD_BUCKETS)
    args = parser.parse_args()
    if args.warmup < 0 or args.repeats < 1:
        parser.error("--warmup must be non-negative and --repeats must be positive")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable in this Python environment")

    torch.manual_seed(20261110)
    grid = (21, 30, 52)
    shape = (1, 32760, 12, 128)
    q, k, v = (torch.randn(shape, device="cuda", dtype=torch.bfloat16)
               for _ in range(3))
    features = torch.randn((1, *grid, 1536), device="cuda",
                           dtype=torch.bfloat16)
    strategy = json.loads(args.strategy.read_text(encoding="utf-8"))
    histogram = head_count_histogram(strategy)
    if (not args.head_buckets or any(bucket < 1 for bucket in args.head_buckets)
            or tuple(args.head_buckets) != tuple(sorted(set(args.head_buckets)))
            or args.head_buckets[-1] < max(histogram)):
        parser.error("--head-buckets must be positive, strictly increasing, and cover all head counts")
    counts = sorted(count for count, frequency in histogram.items()
                    if frequency > 0)
    cases = select_cases(strategy, counts)
    common: dict[str, Any] = {
        "strategy": strategy, "token_grid": grid,
        "fixed_anchor_count": 8, "fixed_temporal_lags": 3,
        "fixed_radius": 2, "fixed_gate_sigma": 0.5,
        "route_policy": "adaptive", "route_margin_high": 0.35,
        "route_margin_low": 0.15, "collect_diagnostics": False,
    }

    def reference(step: int, layer: int):
        return correspondence_hybrid_flex_attention(
            q, k, v, features, step=step, layer=layer,
            production_optimized=True, **common)

    def fast(step: int, layer: int):
        return fast_correspondence_hybrid_flex_attention(
            q, k, v, features, step=step, layer=layer,
            head_buckets=tuple(args.head_buckets),
            fused_pack_unpack=True, **common)

    results = []
    for local_count, (step, layer) in cases.items():
        local_heads = sum(
            setting != "full" for setting in strategy["masks"][step][layer])
        reference_out, _, reference_records = capture_mask(
            lambda: reference(step, layer))
        fast_out, fast_diag, fast_records = capture_mask(
            lambda: fast(step, layer))
        if local_heads:
            reference_mask = visible_mask(reference_records, local_heads)
            fast_mask = visible_mask(fast_records, local_heads)
            masks_equal = same_visible_set(reference_mask, fast_mask)
        else:
            # All heads use dense attention, so no local block mask is built.
            masks_equal = True
        difference = (reference_out.float() - fast_out.float()).abs()
        row = {
            "step": step, "layer": layer,
            "local_heads": local_count,
            "frequency": histogram[local_count],
            "mask_applicable": bool(local_heads),
            "reference_slots": 12 if local_heads else 0,
            "fast_slots": fast_diag["head_slots"],
            "masks_equal": masks_equal,
            "max_abs_error": float(difference.max().item()),
            "mean_abs_error": float(difference.mean().item()),
            "different_values": int(torch.count_nonzero(difference).item()),
        }
        del reference_out, fast_out, difference
        if local_heads:
            del reference_mask, fast_mask

        timing = paired_timing(
            lambda: reference(step, layer),
            lambda: fast(step, layer),
            warmup=args.warmup, samples=args.repeats)
        row.update({
            "reference_median_ms": timing["a_median_ms"],
            "fast_median_ms": timing["b_median_ms"],
            "reference_p95_ms": timing["a_p95_ms"],
            "fast_p95_ms": timing["b_p95_ms"],
            "speedup_percent": 100 * (
                1 - timing["b_median_ms"] / timing["a_median_ms"]),
        })
        print(json.dumps(row), flush=True)
        results.append(row)

    total_frequency = sum(row["frequency"] for row in results)
    reference_ms = sum(row["reference_median_ms"] * row["frequency"]
                       for row in results) / total_frequency
    fast_ms = sum(row["fast_median_ms"] * row["frequency"]
                  for row in results) / total_frequency
    print(json.dumps({
        "gpu": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "shape": shape,
        "strategy": str(args.strategy),
        "reference": "production_optimized reference with 12 local head slots",
        "fast_head_buckets": args.head_buckets,
        "frequency_weighted_reference_ms": reference_ms,
        "frequency_weighted_fast_ms": fast_ms,
        "frequency_weighted_speedup_percent": 100 * (1 - fast_ms / reference_ms),
        "all_masks_equal": all(row["masks_equal"] for row in results),
        "max_output_abs_error": max(row["max_abs_error"] for row in results),
        "results": results,
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
