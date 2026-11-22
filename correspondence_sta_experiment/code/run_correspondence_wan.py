"""Run official Wan generation with correspondence-augmented STA attention."""

from __future__ import annotations

import argparse
import json
import runpy
import sys
from math import prod
from pathlib import Path
from time import perf_counter


def cap_local_heads(strategy: dict, cap: int) -> dict:
    """Turn the smallest local windows back into full heads until <= cap remain.

    Small windows deviate most from dense attention per unit of saved work, so
    converting them first buys quality at the lowest cost.
    """
    if cap < 1:
        raise ValueError("cap must be positive")
    for step in strategy["masks"]:
        for layer in step:
            local = [(index, tuple(head)) for index, head in enumerate(layer)
                     if head != "full"]
            if len(local) <= cap:
                continue
            local.sort(key=lambda item: prod(item[1]))
            for index, _ in local[:len(local) - cap]:
                layer[index] = "full"
    return strategy


def main() -> None:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--wan-repo", type=Path, required=True)
    parser.add_argument("--sta-strategy", type=Path, required=True)
    parser.add_argument("--sample_steps", type=int, default=50)
    parser.add_argument("--attention-metrics-out", type=Path, required=True)
    parser.add_argument("--dynamic-anchor-count", type=int, default=4)
    parser.add_argument("--dynamic-temporal-lags", type=int, default=2)
    parser.add_argument("--dynamic-radius", type=int, default=1)
    parser.add_argument("--fixed-anchor-count", type=int, default=8)
    parser.add_argument("--fixed-temporal-lags", type=int, default=3)
    parser.add_argument("--fixed-radius", type=int, default=2)
    parser.add_argument("--fixed-gate-sigma", type=float, default=0.5)
    parser.add_argument("--disable-fixed-gate", action="store_true",
                        help="accept all fixed-anchor top-k candidates")
    parser.add_argument("--late-guard-step", type=int, default=35)
    parser.add_argument("--late-guard-layer", type=int, default=25)
    parser.add_argument("--route-policy", choices=("top1", "adaptive"),
                        default="top1")
    parser.add_argument("--route-margin-high", type=float, default=0.20)
    parser.add_argument("--route-margin-low", type=float, default=0.08)
    parser.add_argument("--late-route-step", type=int, default=-1)
    parser.add_argument("--late-route-margin-high", type=float, default=None)
    parser.add_argument("--late-route-margin-low", type=float, default=None)
    parser.add_argument("--production-optimized", action="store_true")
    parser.add_argument("--fast-path", action="store_true")
    parser.add_argument("--reuse-cfg-routes", action="store_true",
                        help="reuse each step/layer route mask for both CFG calls")
    parser.add_argument("--route-refresh-interval", type=int, default=1,
                        help="Adaptive route refresh period in denoising steps")
    parser.add_argument("--cfg-batched", action="store_true",
                        help="run conditional and unconditional CFG branches in one batch")
    parser.add_argument("--local-head-cap", type=int, default=0,
                        help="max local heads per (step, layer); 0 disables")
    parser.add_argument("--all-full", action="store_true",
                        help="force every head to full attention (bridge control)")
    parser.add_argument("--min-temporal-window", type=int, default=0,
                        help="raise every local window's temporal extent to at least N")
    parser.add_argument("--dynamic-windows", default="",
                        help="semicolon list of routed windows, e.g. '1,2,2;2,2,2'; empty keeps the default")
    parser.add_argument("--sta-only", action="store_true")
    args, other = parser.parse_known_args()
    generate = args.wan_repo.resolve() / "generate.py"
    if not generate.is_file():
        parser.error(f"official Wan generate.py not found at {generate}")
    for name in ("dynamic_anchor_count", "dynamic_temporal_lags", "dynamic_radius",
                 "fixed_anchor_count", "fixed_temporal_lags", "fixed_radius"):
        if getattr(args, name) < 0:
            parser.error(f"--{name.replace('_', '-')} must be non-negative")
    if args.route_refresh_interval < 1:
        parser.error("--route-refresh-interval must be positive")
    if args.late_route_step >= 0 and (
            args.late_route_margin_high is None or
            args.late_route_margin_low is None):
        parser.error("late route margins are required with --late-route-step")

    sys.path.insert(0, str(args.wan_repo.resolve()))
    import wan.modules.model as wan_model
    from correspondence_bridge import install_correspondence_attention
    from wan_sta_reference import load_sta_strategy

    strategy = load_sta_strategy(args.sta_strategy, steps=args.sample_steps,
                                 allow_uncalibrated=False)
    if args.all_full:
        for step in strategy["masks"]:
            for layer in step:
                for index in range(len(layer)):
                    layer[index] = "full"
        print("all heads forced to full attention", flush=True)
    if args.min_temporal_window:
        for step in strategy["masks"]:
            for layer in step:
                for index, head in enumerate(layer):
                    if head != "full" and head[0] < args.min_temporal_window:
                        layer[index] = [max(head[0], args.min_temporal_window),
                                        head[1], head[2]]
        print(f"temporal extent raised to {args.min_temporal_window}", flush=True)
    if args.local_head_cap:
        strategy = cap_local_heads(strategy, args.local_head_cap)
        counts = [sum(1 for head in layer if head != "full")
                  for step in strategy["masks"] for layer in step]
        print(f"local-head cap {args.local_head_cap}: "
              f"mean {sum(counts) / len(counts):.2f}, max {max(counts)}", flush=True)
    dynamic_windows = tuple(
        tuple(int(value) for value in item.split(","))
        for item in args.dynamic_windows.split(";") if item.strip())
    parameters = {
        "dynamic_anchor_count": args.dynamic_anchor_count,
        "dynamic_temporal_lags": args.dynamic_temporal_lags,
        "dynamic_radius": args.dynamic_radius,
        "fixed_anchor_count": args.fixed_anchor_count,
        "fixed_temporal_lags": args.fixed_temporal_lags,
        "fixed_radius": args.fixed_radius,
        "fixed_gate_sigma": None if args.disable_fixed_gate else args.fixed_gate_sigma,
        "late_guard_step": args.late_guard_step,
        "late_guard_layer": args.late_guard_layer,
        "route_policy": args.route_policy,
        "route_margin_high": args.route_margin_high,
        "route_margin_low": args.route_margin_low,
        "late_route_step": args.late_route_step,
        "late_route_margin_high": args.late_route_margin_high,
        "late_route_margin_low": args.late_route_margin_low,
        "production_optimized": args.production_optimized,
        "sta_only": args.sta_only,
        "fast_path": args.fast_path,
        "reuse_cfg_routes": args.reuse_cfg_routes,
        "route_refresh_interval": args.route_refresh_interval,
        "cfg_batched": args.cfg_batched,
        "use_flash_dense": args.route_policy == "adaptive",
        "pool_in_float": args.route_policy != "adaptive",
        "dynamic_windows": dynamic_windows or None,
    }
    state = install_correspondence_attention(
        wan_model, total_steps=args.sample_steps, strategy=strategy, **parameters)
    sys.argv = [str(generate), "--sample_steps", str(args.sample_steps), *other]
    started = perf_counter()
    try:
        runpy.run_path(str(generate), run_name="__main__")
    finally:
        wall_seconds = perf_counter() - started
        args.attention_metrics_out.parent.mkdir(parents=True, exist_ok=True)
        args.attention_metrics_out.write_text(json.dumps({
            "method": ("stable-shape STA Flex baseline" if args.sta_only else
                       "fast-path adaptive correspondence anchors"
                       if args.fast_path else
                       "production-optimized adaptive correspondence anchors"
                       if args.production_optimized else
                       "STA-protected correspondence anchors"),
            "parameters": parameters,
            "total_steps": args.sample_steps,
            "model_calls": state.model_calls,
            "attention_calls": state.attention_calls,
            "route_cache_hits": state.route_cache_hits,
            "denoise_seconds": state.denoise_seconds,
            "runner_wall_seconds": wall_seconds,
            "steps": state.step_metrics,
        }, indent=2) + "\n", encoding="utf-8")
        print(f"Correspondence bridge calls: model={state.model_calls}, "
              f"attention={state.attention_calls}, denoise={state.denoise_seconds}",
              flush=True)


if __name__ == "__main__":
    main()
