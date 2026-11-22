"""A/B benchmark fused Triton QKV packing and output scattering."""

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
    args = parser.parse_args()
    if args.warmup < 0 or args.repeats < 1:
        parser.error("--warmup must be non-negative and --repeats must be positive")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable in this Python environment")

    torch.manual_seed(20261110)
    device = torch.device("cuda")
    grid = (21, 30, 52)
    shape = (1, 32760, 12, 128)
    q, k, v = (torch.randn(shape, device=device, dtype=torch.bfloat16)
               for _ in range(3))
    features = torch.randn((1, *grid, 1536), device=device, dtype=torch.bfloat16)
    strategy = json.loads(args.strategy.read_text(encoding="utf-8"))
    histogram = head_count_histogram(strategy)
    counts = sorted(count for count, frequency in histogram.items()
                    if count > 0 and frequency > 0)
    cases = select_cases(strategy, counts)
    common: dict[str, Any] = {
        "strategy": strategy, "token_grid": grid,
        "fixed_anchor_count": 8, "fixed_temporal_lags": 3,
        "fixed_radius": 2, "fixed_gate_sigma": 0.5,
        "route_margin_high": 0.35, "route_margin_low": 0.15,
        "route_policy": "adaptive", "collect_diagnostics": False,
        "head_buckets": DEFAULT_HEAD_BUCKETS,
    }

    def call(step: int, layer: int, fused: bool):
        return fast_correspondence_hybrid_flex_attention(
            q, k, v, features, step=step, layer=layer,
            fused_pack_unpack=fused, **common)

    results = []
    for local_count, (step, layer) in cases.items():
        local_heads = sum(
            setting != "full" for setting in strategy["masks"][step][layer])
        legacy_out, legacy_diag, legacy_records = capture_mask(
            lambda: call(step, layer, False))
        fused_out, fused_diag, fused_records = capture_mask(
            lambda: call(step, layer, True))
        legacy_mask = visible_mask(legacy_records, local_heads)
        fused_mask = visible_mask(fused_records, local_heads)
        difference = (legacy_out.float() - fused_out.float()).abs()
        row = {
            "step": step, "layer": layer,
            "local_heads": local_count,
            "frequency": histogram[local_count],
            "legacy_slots": legacy_diag["head_slots"],
            "fused_slots": fused_diag["head_slots"],
            "masks_equal": same_visible_set(legacy_mask, fused_mask),
            "max_abs_error": float(difference.max().item()),
            "mean_abs_error": float(difference.mean().item()),
            "different_values": int(torch.count_nonzero(difference).item()),
        }
        del legacy_out, fused_out, difference, legacy_mask, fused_mask

        timing = paired_timing(
            lambda: call(step, layer, False),
            lambda: call(step, layer, True),
            warmup=args.warmup, samples=args.repeats)
        row.update({
            "legacy_first_call_ms": timing["a_first_call_ms"],
            "fused_first_call_ms": timing["b_first_call_ms"],
            "legacy_median_ms": timing["a_median_ms"],
            "fused_median_ms": timing["b_median_ms"],
            "legacy_p95_ms": timing["a_p95_ms"],
            "fused_p95_ms": timing["b_p95_ms"],
            "speedup_percent": 100 * (
                1 - timing["b_median_ms"] / timing["a_median_ms"]),
        })
        print(json.dumps(row), flush=True)
        results.append(row)

    total_frequency = sum(row["frequency"] for row in results)
    legacy_ms = sum(row["legacy_median_ms"] * row["frequency"]
                    for row in results) / total_frequency
    fused_ms = sum(row["fused_median_ms"] * row["frequency"]
                   for row in results) / total_frequency
    print(json.dumps({
        "gpu": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "shape": shape,
        "head_buckets": DEFAULT_HEAD_BUCKETS,
        "strategy": str(args.strategy),
        "frequency_weighted_legacy_ms": legacy_ms,
        "frequency_weighted_fused_ms": fused_ms,
        "frequency_weighted_speedup_percent": 100 * (1 - fused_ms / legacy_ms),
        "all_masks_equal": all(row["masks_equal"] for row in results),
        "max_output_abs_error": max(row["max_abs_error"] for row in results),
        "results": results,
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
