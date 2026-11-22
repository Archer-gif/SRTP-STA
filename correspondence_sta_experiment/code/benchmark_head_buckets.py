"""Benchmark strategy-specific head buckets on full Wan token geometry.

Run from the repository root with its root directory on PYTHONPATH. The QKV
and feature tensors are synthetic; this measures the attention kernel path and
does not substitute for end-to-end video quality evaluation.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import time
from pathlib import Path
from typing import Any

import torch

import correspondence_hybrid_flex as reference_module
from correspondence_hybrid_flex_fast import (
    fast_correspondence_hybrid_flex_attention,
)
from head_bucket_optimizer import (
    head_count_histogram,
    optimize_head_buckets,
)


def visible_mask(records: list[tuple[torch.Tensor, torch.Tensor]],
                 local_heads: int) -> tuple[torch.Tensor, torch.Tensor]:
    if len(records) != 1:
        raise RuntimeError(f"expected one captured mask, got {len(records)}")
    indices, counts = records[0]
    return indices[:, :local_heads], counts[:, :local_heads]


def capture_mask(call):
    original = reference_module._packed_block_mask
    records: list[tuple[torch.Tensor, torch.Tensor]] = []

    def wrapper(indices, counts, batch, heads, tiles):
        records.append((indices[:, :].clone(), counts[:, :].clone()))
        return original(indices, counts, batch, heads, tiles)

    reference_module._packed_block_mask = wrapper
    try:
        output, diagnostics = call()
    finally:
        reference_module._packed_block_mask = original
    return output, diagnostics, records


def first_call_ms(call) -> float:
    torch.cuda.synchronize()
    started = time.perf_counter()
    output, _ = call()
    torch.cuda.synchronize()
    elapsed_ms = (time.perf_counter() - started) * 1000
    del output
    return elapsed_ms


def paired_timing(call_a, call_b, *, warmup: int, samples: int):
    first_a = first_call_ms(call_a)
    first_b = first_call_ms(call_b)
    for index in range(warmup):
        for call in ((call_a, call_b) if index % 2 == 0 else (call_b, call_a)):
            output, _ = call()
            del output
    torch.cuda.synchronize()

    times_a: list[float] = []
    times_b: list[float] = []
    for index in range(samples):
        start = torch.cuda.Event(enable_timing=True)
        middle = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        if index % 2 == 0:
            output, _ = call_a()
            del output
            middle.record()
            output, _ = call_b()
            del output
            end.record()
        else:
            output, _ = call_b()
            del output
            middle.record()
            output, _ = call_a()
            del output
            end.record()
        end.synchronize()
        first_ms = start.elapsed_time(middle)
        second_ms = middle.elapsed_time(end)
        if index % 2 == 0:
            times_a.append(first_ms)
            times_b.append(second_ms)
        else:
            times_b.append(first_ms)
            times_a.append(second_ms)

    def p95(values: list[float]) -> float:
        return sorted(values)[math.ceil(0.95 * len(values)) - 1]

    return {
        "a_first_call_ms": first_a,
        "b_first_call_ms": first_b,
        "a_median_ms": statistics.median(times_a),
        "b_median_ms": statistics.median(times_b),
        "a_p95_ms": p95(times_a),
        "b_p95_ms": p95(times_b),
    }


def select_cases(strategy: dict[str, Any], counts: list[int]) -> dict[int, tuple[int, int]]:
    cases: dict[int, tuple[int, int]] = {}
    for step, step_masks in enumerate(strategy["masks"]):
        for layer, settings in enumerate(step_masks):
            local_count = sum(setting != "full" for setting in settings)
            if local_count in counts and local_count not in cases:
                cases[local_count] = (step, layer)
    missing = sorted(set(counts) - cases.keys())
    if missing:
        raise ValueError(f"strategy has no representative layers for counts {missing}")
    return cases


def same_visible_set(left, right) -> bool:
    left_ids, left_counts = left
    right_ids, right_counts = right
    if not torch.equal(left_counts, right_counts):
        return False
    width = left_ids.shape[-1]
    valid = (torch.arange(width, device=left_ids.device)[None, None, None] <
             left_counts[..., None])
    return bool(torch.equal(left_ids[valid], right_ids[valid]))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--strategy", type=Path, required=True)
    parser.add_argument("--max-buckets", type=int, default=4)
    parser.add_argument("--baseline-buckets", type=int, nargs="+",
                        default=(4, 8, 12))
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=10)
    args = parser.parse_args()
    if args.warmup < 0 or args.repeats < 1:
        parser.error("--warmup must be non-negative and --repeats must be positive")

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable in this Python environment")
    torch.manual_seed(20261109)
    device = torch.device("cuda")
    grid = (21, 30, 52)
    shape = (1, 32760, 12, 128)
    q, k, v = (torch.randn(shape, device=device, dtype=torch.bfloat16)
               for _ in range(3))
    features = torch.randn((1, *grid, 1536), device=device, dtype=torch.bfloat16)
    strategy = json.loads(args.strategy.read_text(encoding="utf-8"))
    histogram = head_count_histogram(strategy)
    tuned_buckets = optimize_head_buckets(
        histogram, max_buckets=args.max_buckets,
        fallback_bucket=12)
    tested_counts = sorted(count for count, frequency in histogram.items()
                           if count > 0 and frequency > 0)
    cases = select_cases(strategy, tested_counts)
    common = dict(
        strategy=strategy, token_grid=grid,
        fixed_anchor_count=8, fixed_temporal_lags=3, fixed_radius=2,
        fixed_gate_sigma=0.5,
        route_margin_high=0.35, route_margin_low=0.15,
        route_policy="adaptive", collect_diagnostics=False)

    def call(step: int, layer: int, buckets: tuple[int, ...]):
        return fast_correspondence_hybrid_flex_attention(
            q, k, v, features, step=step, layer=layer,
            head_buckets=buckets, **common)

    results = []
    for local_count, (step, layer) in cases.items():
        settings = strategy["masks"][step][layer]
        local_heads = sum(setting != "full" for setting in settings)
        entry: dict[str, Any] = {
            "step": step, "layer": layer,
            "local_heads": local_count,
            "frequency": histogram[local_count],
        }
        order = [("baseline", tuple(args.baseline_buckets)),
                 ("optimized", tuple(tuned_buckets))]
        if local_count % 2:
            order.reverse()
        outputs = {}
        masks = {}
        for name, buckets in order:
            output, diagnostics, records = capture_mask(
                lambda: call(step, layer, buckets))
            outputs[name] = output
            masks[name] = visible_mask(records, local_heads)
            entry[f"{name}_slots"] = diagnostics["head_slots"]
        entry["masks_equal"] = same_visible_set(masks["baseline"], masks["optimized"])
        difference = (outputs["baseline"].float() - outputs["optimized"].float()).abs()
        entry["max_abs_error"] = float(difference.max().item())
        entry["mean_abs_error"] = float(difference.mean().item())
        del difference, outputs, masks

        timing = paired_timing(
            lambda: call(step, layer, tuple(args.baseline_buckets)),
            lambda: call(step, layer, tuple(tuned_buckets)),
            warmup=args.warmup, samples=args.repeats)
        for name, suffix in (("baseline", "a"), ("optimized", "b")):
            entry[f"{name}_first_call_ms"] = timing[f"{suffix}_first_call_ms"]
            entry[f"{name}_steady_ms"] = timing[f"{suffix}_median_ms"]
            entry[f"{name}_p95_ms"] = timing[f"{suffix}_p95_ms"]
        timings = {
            "baseline": timing["a_median_ms"],
            "optimized": timing["b_median_ms"],
        }
        entry["speedup_percent"] = 100 * (
            1 - timings["optimized"] / timings["baseline"])
        print(json.dumps(entry), flush=True)
        results.append(entry)

    frequency_weighted = {
        name: sum(row[f"{name}_steady_ms"] * row["frequency"] for row in results) /
        sum(row["frequency"] for row in results)
        for name in ("baseline", "optimized")
    }
    summary = {
        "gpu": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "strategy": str(args.strategy),
        "baseline_buckets": args.baseline_buckets,
        "optimized_buckets": tuned_buckets,
        "frequency_weighted_baseline_ms": frequency_weighted["baseline"],
        "frequency_weighted_optimized_ms": frequency_weighted["optimized"],
        "frequency_weighted_speedup_percent": 100 * (
            1 - frequency_weighted["optimized"] / frequency_weighted["baseline"]),
        "all_masks_equal": all(row["masks_equal"] for row in results),
        "max_output_abs_error": max(row["max_abs_error"] for row in results),
        "results": results,
    }
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
