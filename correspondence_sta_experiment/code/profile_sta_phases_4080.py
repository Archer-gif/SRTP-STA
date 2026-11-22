"""Profile TC-STA fast-path phases on synthetic Wan-sized tensors."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch.profiler import ProfilerActivity, profile

from correspondence_hybrid_flex_fast import fast_correspondence_hybrid_flex_attention


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--strategy", type=Path, required=True)
    parser.add_argument("--step", type=int, default=12)
    parser.add_argument("--layer", type=int, default=0)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    if args.warmup < 0 or args.repeats < 1:
        parser.error("--warmup must be non-negative and --repeats must be positive")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable in this Python environment")

    torch.manual_seed(20261109)
    device = torch.device("cuda")
    grid = (21, 30, 52)
    qkv = [torch.randn((1, 32760, 12, 128), device=device,
                       dtype=torch.bfloat16) for _ in range(3)]
    features = torch.randn((1, *grid, 1536), device=device,
                           dtype=torch.bfloat16)
    strategy = json.loads(args.strategy.read_text(encoding="utf-8"))

    def call():
        return fast_correspondence_hybrid_flex_attention(
            *qkv, features, step=args.step, layer=args.layer,
            strategy=strategy, token_grid=grid,
            fixed_anchor_count=8, fixed_temporal_lags=3, fixed_radius=2,
            fixed_gate_sigma=0.5, route_policy="adaptive",
            route_margin_high=0.35, route_margin_low=0.15,
            profile_ranges=True)

    for _ in range(args.warmup):
        output, _ = call()
        del output
    torch.cuda.synchronize()

    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        for _ in range(args.repeats):
            output, _ = call()
            del output
        torch.cuda.synchronize()

    phases = []
    for event in prof.key_averages():
        if not event.key.startswith("tcsta/"):
            continue
        device_us = getattr(event, "device_time_total",
                            getattr(event, "cuda_time_total", 0.0))
        phases.append({
            "phase": event.key.removeprefix("tcsta/"),
            "cpu_ms_per_call": event.cpu_time_total / 1000 / args.repeats,
            "gpu_ms_per_call": float(device_us) / 1000 / args.repeats,
            "calls": event.count,
        })
    phases.sort(key=lambda item: item["gpu_ms_per_call"], reverse=True)
    print(json.dumps({
        "gpu": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "step": args.step,
        "layer": args.layer,
        "local_heads": sum(
            setting != "full" for setting in strategy["masks"][args.step][args.layer]),
        "phases": phases,
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
