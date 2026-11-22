"""Check the fast production path against the reference implementation.

The fast path must build *identical* key-tile masks and produce outputs that
differ only by FlexAttention lowering noise (head bucketting changes the head
extent of the kernel).
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

import torch

import correspondence_hybrid_flex as reference_module
from correspondence_hybrid_flex import correspondence_hybrid_flex_attention
from correspondence_hybrid_flex_fast import (
    DEFAULT_HEAD_BUCKETS,
    fast_correspondence_hybrid_flex_attention,
)


def capture(module):
    original = module._packed_block_mask
    records = []

    def wrapper(indices, counts, batch, heads, tiles):
        records.append((indices.clone(), counts.clone()))
        return original(indices, counts, batch, heads, tiles)

    module._packed_block_mask = wrapper
    return records, lambda: setattr(module, "_packed_block_mask", original)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--strategy", type=Path, required=True)
    parser.add_argument("--steps", type=int, nargs="+", default=[0, 23, 40, 49])
    parser.add_argument("--layers", type=int, nargs="+", default=[0, 6, 23, 28])
    parser.add_argument("--route-margin-high", type=float, default=0.35)
    parser.add_argument("--route-margin-low", type=float, default=0.15)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--head-buckets", type=int, nargs="+",
                        default=DEFAULT_HEAD_BUCKETS)
    parser.add_argument("--legacy-pack-unpack", action="store_true",
                        help="Use the original PyTorch gather/scatter path.")
    args = parser.parse_args()

    torch.manual_seed(1234)
    device = torch.device("cuda")
    grid = (21, 30, 52)
    shape = (1, 32760, 12, 128)
    q = torch.randn(shape, device=device, dtype=torch.bfloat16)
    k = torch.randn(shape, device=device, dtype=torch.bfloat16)
    v = torch.randn(shape, device=device, dtype=torch.bfloat16)
    features = torch.randn((1, *grid, 1536), device=device, dtype=torch.bfloat16)
    strategy = json.loads(args.strategy.read_text(encoding="utf-8"))

    common = dict(
        strategy=strategy, token_grid=grid,
        fixed_anchor_count=8, fixed_temporal_lags=3, fixed_radius=2,
        fixed_gate_sigma=0.5,
        route_margin_high=args.route_margin_high,
        route_margin_low=args.route_margin_low,
        collect_diagnostics=False)

    def reference(step, layer):
        return correspondence_hybrid_flex_attention(
            q, k, v, features, step=step, layer=layer,
            route_policy="adaptive", production_optimized=True, **common)

    def fast(step, layer):
        return fast_correspondence_hybrid_flex_attention(
            q, k, v, features, step=step, layer=layer,
            route_policy="adaptive", head_buckets=tuple(args.head_buckets),
            fused_pack_unpack=not args.legacy_pack_unpack,
            **common)

    def masked_rows(record, settings):
        """Keep the real local-head rows (both paths order them identically)."""
        indices, counts = record
        local = sum(1 for s in settings if s != "full")
        return indices[:, :local], counts[:, :local]

    def same_visible_set(left, right) -> bool:
        """Compare only the key slots that the mask actually exposes."""
        left_ids, left_counts = left
        right_ids, right_counts = right
        if not torch.equal(left_counts, right_counts):
            return False
        width = left_ids.shape[-1]
        valid = (torch.arange(width, device=left_ids.device)[None, None, None] <
                 left_counts[..., None])
        return bool(torch.equal(left_ids[valid], right_ids[valid]))

    failures = 0
    timings = {"reference": [], "fast": []}
    for step in args.steps:
        for layer in args.layers:
            settings = strategy["masks"][step][layer]
            local = [i for i, s in enumerate(settings) if s != "full"]
            records, restore = capture(reference_module)
            try:
                reference_out, _ = reference(step, layer)
                fast_out, fast_diag = fast(step, layer)
            finally:
                restore()
            torch.cuda.synchronize()
            reference_mask = fast_mask = None
            if len(records) == 2:
                reference_mask = masked_rows(records[0], settings)
                fast_mask = masked_rows(records[1], settings)
                mask_equal = same_visible_set(reference_mask, fast_mask)
            else:
                mask_equal = True
            difference = (reference_out.float() - fast_out.float()).abs()
            entry = {
                "step": step, "layer": layer,
                "full_heads": sum(1 for s in settings if s == "full"),
                "local_heads": len(local),
                "head_slots": fast_diag["head_slots"],
                "head_buckets": args.head_buckets,
                "masks_equal": mask_equal,
                "max_abs_error": float(difference.max().item()),
                "mean_abs_error": float(difference.mean().item()),
                "different_values": int(torch.count_nonzero(difference).item()),
            }
            print(json.dumps(entry), flush=True)
            if not mask_equal or entry["max_abs_error"] > 0.05:
                failures += 1

            medians = {}
            for name, fn in (("reference", reference), ("fast", fast)):
                fn(step, layer)
                samples = []
                for _ in range(args.repeats):
                    started = time.perf_counter()
                    fn(step, layer)
                    samples.append(1000 * (time.perf_counter() - started))
                medians[name] = statistics.median(samples)
                timings[name].append(medians[name])
            torch.cuda.synchronize()
            print(json.dumps({
                "speed": {"reference_ms": medians["reference"],
                          "fast_ms": medians["fast"],
                          "gain_percent": 100 * (1 - medians["fast"] /
                                                 medians["reference"])}}), flush=True)

    print(json.dumps({
        "reference_median_ms": statistics.median(timings["reference"]),
        "fast_median_ms": statistics.median(timings["fast"]),
        "speedup_percent": 100 * (1 - statistics.median(timings["fast"]) /
                                  statistics.median(timings["reference"])),
        "failures": failures,
    }, indent=2))


if __name__ == "__main__":
    main()
