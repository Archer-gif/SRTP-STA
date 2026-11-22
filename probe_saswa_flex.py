"""A800 correctness and warm-kernel latency probe for whole-layer SASWA."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
from torch.nn.functional import scaled_dot_product_attention

from saswa import SASWAConfig, StageConfig, fixed_tile_attention, saswa_attention
from saswa_flex import (KERNEL_OPTIONS, _block_mask, _compiled_flex, _layout, _pack,
                        fixed_flex_attention, saswa_flex_attention)
from wan13b import make_wan13b_config
from wan13b_progressive import make_progressive_wan13b_config
from wan_sta_flex import sta_wan13b_flex_attention
from wan_sta_reference import load_sta_strategy


def cuda_ms(function, repeats: int = 3) -> tuple[float, float]:
    function()  # Includes JIT compilation; omit from steady-state timing.
    torch.cuda.synchronize()
    samples = []
    wall_samples = []
    for _ in range(repeats):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        wall_start = time.monotonic()
        start.record()
        function()
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end))
        wall_samples.append((time.monotonic() - wall_start) * 1000)
    return (sorted(samples)[len(samples) // 2],
            sorted(wall_samples)[len(wall_samples) // 2])


def run_sta_layers(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, *,
                   step: int, strategy: dict,
                   grid: tuple[int, int, int]) -> torch.Tensor:
    output = None
    for layer in range(30):
        output = sta_wan13b_flex_attention(
            q, k, v, step=step, layer=layer, strategy=strategy,
            token_grid=grid)[0]
    assert output is not None
    return output


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--full-shape", action="store_true")
    parser.add_argument("--verify-full", action="store_true",
                        help="compare full Wan geometry to the slow reference")
    parser.add_argument("--sta-strategy", type=Path,
                        default=Path("artifacts/sta_calibration_50/sta_wan13b_strategy.json"))
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required")
    torch.manual_seed(83)
    device = "cuda"
    grid = (6, 10, 8)
    q = torch.randn(1, 2, *grid, 64, device=device, dtype=torch.bfloat16)
    k, v = torch.randn_like(q), torch.randn_like(q)
    features = torch.randn(1, *grid, 32, device=device, dtype=torch.bfloat16)
    config = SASWAConfig((3, 5, 4), (
        StageConfig((1, 1, 1), (2, 1, 1), (1, 2, 1), (1, 1, 2)),
    ), routing_mode="pooled")
    fixed_reference, fixed_pairs = fixed_tile_attention(q, k, v, (3, 5, 4), (2, 2, 2))
    fixed_result, flex_pairs = fixed_flex_attention(q, k, v, (3, 5, 4), (2, 2, 2))
    adaptive_reference, reference_info = saswa_attention(q, k, v, features, config, 0, 1)
    adaptive_result, flex_info = saswa_flex_attention(q, k, v, features, config, 0, 1)
    report = {
        "device": torch.cuda.get_device_name(),
        "fixed_pairs_match": fixed_pairs == flex_pairs,
        "fixed_max_abs": float((fixed_reference - fixed_result).abs().max()),
        "adaptive_directions_match": bool(torch.equal(reference_info["chosen"], flex_info["chosen"])),
        "adaptive_pairs_match": bool(reference_info["final_qk_pairs"] == flex_info["final_qk_pairs"]),
        "adaptive_max_abs": float((adaptive_reference - adaptive_result).abs().max()),
    }
    print(json.dumps(report, indent=2), flush=True)
    if (not report["fixed_pairs_match"] or not report["adaptive_directions_match"]
            or not report["adaptive_pairs_match"] or report["fixed_max_abs"] > 0.03
            or report["adaptive_max_abs"] > 0.03):
        raise RuntimeError("Flex backend differs from the reference")
    if not args.full_shape:
        return

    grid = (21, 30, 52)
    q = torch.randn(1, 12, *grid, 128, device=device, dtype=torch.bfloat16)
    k, v = torch.randn_like(q), torch.randn_like(q)
    features = torch.randn(1, *grid, 1536, device=device, dtype=torch.bfloat16)
    late_stage = make_progressive_wan13b_config().stages[-1].adaptive
    late_config = SASWAConfig((3, 5, 4), (late_stage,), routing_mode="pooled")
    if args.verify_full:
        expected_fixed, expected_pairs = fixed_tile_attention(
            q, k, v, (3, 5, 4), (5, 3, 5))
        actual_fixed, actual_pairs = fixed_flex_attention(
            q, k, v, (3, 5, 4), (5, 3, 5))
        expected_adaptive, expected_info = saswa_attention(
            q, k, v, features, late_config, 0, 1)
        actual_adaptive, actual_info = saswa_flex_attention(
            q, k, v, features, late_config, 0, 1)
        verification = {
            "fixed_pairs_match": expected_pairs == actual_pairs,
            "fixed_max_abs": float((expected_fixed - actual_fixed).abs().max()),
            "fixed_rmse": float((expected_fixed.float() - actual_fixed.float()).square().mean().sqrt()),
            "adaptive_directions_match": bool(torch.equal(expected_info["chosen"], actual_info["chosen"])),
            "adaptive_pairs_match": bool(expected_info["final_qk_pairs"] == actual_info["final_qk_pairs"]),
            "adaptive_max_abs": float((expected_adaptive - actual_adaptive).abs().max()),
            "adaptive_rmse": float((expected_adaptive.float() - actual_adaptive.float()).square().mean().sqrt()),
        }
        print(json.dumps({"full_shape_reference": verification}), flush=True)
        if not verification["fixed_pairs_match"] or not verification["adaptive_directions_match"] or not verification["adaptive_pairs_match"]:
            raise RuntimeError("full shape mask semantics differ")
    flat = lambda x: x.reshape(1, 12, 32760, 128)
    packed_ids, _, _, _, tile_grid, _ = _layout(grid, (3, 5, 4), ((1, 1, 1),), device)
    tiles = tile_grid[0] * tile_grid[1] * tile_grid[2]
    all_keys = torch.arange(tiles, device=device, dtype=torch.int32)[None, :].expand(tiles, -1)
    all_counts = torch.full((tiles,), tiles, device=device, dtype=torch.int32)
    all_adjacency = torch.ones(tiles, tiles, device=device, dtype=torch.bool)
    full_block_mask = _block_mask(all_keys, all_counts, all_adjacency, 1, 12, tiles)
    jobs = {
        "full_sdpa": lambda: scaled_dot_product_attention(flat(q), flat(k), flat(v)),
        "full_same_flex": lambda: _compiled_flex(q.device.type)(
            _pack(q, packed_ids), _pack(k, packed_ids), _pack(v, packed_ids),
            block_mask=full_block_mask, kernel_options=KERNEL_OPTIONS),
        "fixed_large_flex": lambda: fixed_flex_attention(q, k, v, (3, 5, 4), (5, 3, 5))[0],
        "fixed_medium_flex": lambda: fixed_flex_attention(q, k, v, (3, 5, 4), (3, 3, 3))[0],
        "adaptive_late_flex": lambda: saswa_flex_attention(
            q, k, v, features, late_config, 0, 1)[0],
        "adaptive_base_early_flex": lambda: saswa_flex_attention(
            q, k, v, features, make_wan13b_config(), 0, 50)[0],
    }
    if args.sta_strategy.is_file():
        strategy = load_sta_strategy(args.sta_strategy, steps=50)
        q_flat, k_flat, v_flat = [x.reshape(1, 12, 32760, 128).permute(0, 2, 1, 3)
                                  for x in (q, k, v)]
        # Step 12 is the first searched sparse step; step 49 exposes the most
        # local late mask. Layer 0 is representative, while an end-to-end run
        # still has to measure all 30 searched layer configurations.
        jobs["sta_flex_step12_layer0"] = lambda: sta_wan13b_flex_attention(
            q_flat, k_flat, v_flat, step=12, layer=0, strategy=strategy,
            token_grid=grid)[0]
        jobs["sta_flex_step49_layer0"] = lambda: sta_wan13b_flex_attention(
            q_flat, k_flat, v_flat, step=49, layer=0, strategy=strategy,
            token_grid=grid)[0]
        jobs["sta_flex_step12_all30_layers"] = lambda: run_sta_layers(
            q_flat, k_flat, v_flat, step=12, strategy=strategy, grid=grid)
        jobs["sta_flex_step49_all30_layers"] = lambda: run_sta_layers(
            q_flat, k_flat, v_flat, step=49, strategy=strategy, grid=grid)
    for name, function in jobs.items():
        started = time.monotonic()
        try:
            milliseconds, wall_ms = cuda_ms(function)
            print(json.dumps({"name": name, "median_gpu_ms": milliseconds,
                              "median_wall_ms": wall_ms,
                              "compile_plus_warm_seconds": time.monotonic() - started,
                              "peak_memory_mib": torch.cuda.max_memory_allocated() / 2**20}),
                  flush=True)
        except Exception as error:
            print(json.dumps({"name": name, "error": repr(error)}), flush=True)
            raise


if __name__ == "__main__":
    main()
