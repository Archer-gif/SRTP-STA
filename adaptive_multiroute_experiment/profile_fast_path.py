"""Phase-level profile of the fast production path on synthetic Wan-sized inputs."""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

import torch
from torch.profiler import ProfilerActivity, profile

from correspondence_hybrid_flex_fast import fast_correspondence_hybrid_flex_attention


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--strategy", type=Path, required=True)
    parser.add_argument("--steps", type=int, nargs="+", default=[40])
    parser.add_argument("--layers", type=int, nargs="+", default=[6, 23])
    parser.add_argument("--repeats", type=int, default=20)
    parser.add_argument("--out", type=Path, default=Path("/tmp/fast_profile.json"))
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

    records = []
    for step in args.steps:
        for layer in args.layers:
            modes = strategy["masks"][step][layer]
            local = sum(1 for head in modes if head != "full")

            def call():
                return fast_correspondence_hybrid_flex_attention(
                    q, k, v, features, step=step, layer=layer,
                    strategy=strategy, token_grid=grid,
                    fixed_anchor_count=8, fixed_temporal_lags=3, fixed_radius=2,
                    fixed_gate_sigma=0.5, route_policy="adaptive",
                    route_margin_high=0.35, route_margin_low=0.15,
                    profile_ranges=True)

            full_strategy = json.loads(json.dumps(strategy))
            for head_index in range(len(full_strategy["masks"][step][layer])):
                full_strategy["masks"][step][layer][head_index] = "full"

            def call_dense():
                return fast_correspondence_hybrid_flex_attention(
                    q, k, v, features, step=step, layer=layer,
                    strategy=full_strategy, token_grid=grid,
                    fixed_anchor_count=0, route_policy="top1",
                    profile_ranges=False)

            for _ in range(5):
                call()
                call_dense()
            torch.cuda.synchronize()
            samples = []
            for _ in range(args.repeats):
                torch.cuda.synchronize()
                started_dense = time.perf_counter()
                call_dense()
                torch.cuda.synchronize()
                samples.append(1000 * (time.perf_counter() - started_dense))
            dense_ms = statistics.median(samples)
            samples = []
            for _ in range(args.repeats):
                torch.cuda.synchronize()
                started_sparse = time.perf_counter()
                call()
                torch.cuda.synchronize()
                samples.append(1000 * (time.perf_counter() - started_sparse))
            sparse_ms = statistics.median(samples)
            print(json.dumps({"step": step, "layer": layer, "local_heads": local,
                              "dense_ms": round(dense_ms, 2),
                              "sparse_ms": round(sparse_ms, 2),
                              "saved_ms": round(dense_ms - sparse_ms, 2)}), flush=True)
            continue
            started = time.perf_counter()
            with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
                for _ in range(args.repeats):
                    call()
                torch.cuda.synchronize()
            wall = 1000 * (time.perf_counter() - started) / args.repeats

            phases = {}
            for event in prof.key_averages():
                if not event.key.startswith("tcsta/"):
                    continue
                device_us = getattr(event, "device_time_total",
                                    getattr(event, "cuda_time_total", 0.0))
                phases[event.key] = phases.get(event.key, 0.0) + float(device_us)
            total = sum(phases.values()) or 1.0
            records.append({"step": step, "layer": layer, "local_heads": local,
                            "wall_ms": wall,
                            "phases_ms": {name: value / 1000 / args.repeats
                                          for name, value in phases.items()}})
            print(json.dumps({
                "step": step, "layer": layer, "local_heads": local,
                "wall_ms": round(wall, 2),
                "phase_ms": {name.replace("tcsta/", ""): round(value / 1000 / args.repeats, 2)
                             for name, value in sorted(phases.items(),
                                                       key=lambda item: -item[1])},
            }), flush=True)

    args.out.write_text(json.dumps(records, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
