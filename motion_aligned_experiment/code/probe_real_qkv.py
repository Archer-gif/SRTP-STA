"""Compare sparse masks on a few real Wan activations without changing sampling."""

from __future__ import annotations

import argparse
import json
import runpy
import sys
import time
from contextvars import ContextVar
from dataclasses import dataclass, field
from math import prod
from pathlib import Path

import torch

from motion_aligned_flex import (
    OFFSETS, motion_expansion_flex_attention, motion_tube_flex_attention,
)
from saswa_flex import fixed_flex_attention
from wan13b_progressive import progressive_wan13b_flat_attention


_step: ContextVar[int | None] = ContextVar("motion_probe_step", default=None)


class ProbeFinished(Exception):
    pass


@dataclass
class ProbeState:
    steps: set[int]
    layers: set[int]
    max_step: int
    model_calls: int = 0
    rows: list[dict] = field(default_factory=list)


def _video(x: torch.Tensor, grid: tuple[int, int, int]) -> torch.Tensor:
    batch, length, heads, dim = x.shape
    return x.permute(0, 2, 1, 3).reshape(batch, heads, *grid, dim)


def _tile_error(candidate: torch.Tensor, teacher: torch.Tensor,
                grid: tuple[int, int, int], tile=(3, 5, 4)) -> tuple[torch.Tensor, torch.Tensor]:
    error = (_video(candidate, grid).float() - _video(teacher, grid).float()).square()
    energy = _video(teacher, grid).float().square()
    batch, heads, _, _, _, dim = error.shape
    gt, gh, gw = (n // width for n, width in zip(grid, tile))

    def reduce(x: torch.Tensor) -> torch.Tensor:
        return (x.reshape(batch, heads, gt, tile[0], gh, tile[1], gw, tile[2], dim)
                .permute(0, 1, 2, 4, 6, 3, 5, 7, 8)
                .reshape(batch, heads, gt * gh * gw, -1).sum(-1))

    return reduce(error), reduce(energy)


def _timed(callable_):
    torch.cuda.synchronize()
    started = time.perf_counter()
    value = callable_()
    torch.cuda.synchronize()
    return value, (time.perf_counter() - started) * 1000


def _metrics(error: torch.Tensor, energy: torch.Tensor) -> dict:
    relative = error / energy.clamp_min(1e-12)
    return {
        "relative_mse": float(error.sum().item() / energy.sum().item()),
        "tile_relative_mse_mean": float(relative.mean().item()),
        "tile_relative_mse_p95": float(torch.quantile(relative.flatten(), 0.95).item()),
    }


def install_probe(model_module, state: ProbeState, confidence_margins: tuple[float, ...]):
    model_class = model_module.WanModel
    attention_class = model_module.WanSelfAttention
    original_model_forward = model_class.forward

    def model_forward(self, *args, **kwargs):
        step = state.model_calls // 2
        token = _step.set(step)
        for index, block in enumerate(self.blocks):
            block.self_attn._motion_probe_layer = index
        try:
            return original_model_forward(self, *args, **kwargs)
        finally:
            _step.reset(token)
            state.model_calls += 1

    def attention_forward(self, x, seq_lens, grid_sizes, freqs):
        step = _step.get()
        layer = getattr(self, "_motion_probe_layer", None)
        if step is None or layer is None:
            raise RuntimeError("motion probe lost step/layer state")
        grid = tuple(int(value) for value in grid_sizes[0].tolist())
        if x.shape != (1, prod(grid), 1536) or self.num_heads != 12:
            raise ValueError("probe requires unpadded Wan2.1-T2V-1.3B geometry")
        batch, length = x.shape[:2]
        q = self.norm_q(self.q(x)).view(batch, length, 12, 128)
        k = self.norm_k(self.k(x)).view(batch, length, 12, 128)
        v = self.v(x).view(batch, length, 12, 128)
        q_raw = model_module.rope_apply(q, grid_sizes, freqs)
        k_raw = model_module.rope_apply(k, grid_sizes, freqs)
        teacher = model_module.flash_attention(
            q=q_raw, k=k_raw, v=v, k_lens=seq_lens, window_size=self.window_size)

        # model_calls is even for the conditional CFG branch.  The normal full
        # attention output always drives sampling; alternatives are side probes.
        if step in state.steps and layer in state.layers and state.model_calls % 2 == 0:
            q_half, k_half = q_raw.to(v.dtype), k_raw.to(v.dtype)
            qv, kv, vv = [_video(value, grid) for value in (q_half, k_half, v)]
            features = x.reshape(batch, *grid, 1536)
            row = {"step": step, "layer": layer, "grid": grid, "methods": {}}
            energy = None

            (static_out, static_info), elapsed = _timed(
                lambda: fixed_flex_attention(qv, kv, vv, (3, 5, 4), (2, 2, 2)))
            static_flat = static_out.reshape(batch, 12, length, 128).permute(0, 2, 1, 3)
            static_error, energy = _tile_error(static_flat, teacher, grid)
            row["methods"]["static_2x2x2"] = {
                **_metrics(static_error, energy), "milliseconds": elapsed,
                "final_qk_pairs": int(static_info)}

            (progressive_out, progressive_info), elapsed = _timed(
                lambda: progressive_wan13b_flat_attention(
                    q_half, k_half, v, x, step=max(step, 25), total_steps=50,
                    token_grid=grid, backend="flex"))
            progressive_error, _ = _tile_error(progressive_out, teacher, grid)
            row["methods"]["progressive_late"] = {
                **_metrics(progressive_error, energy), "milliseconds": elapsed,
                "final_qk_pairs": int(progressive_info["final_qk_pairs"].item())}

            (expansion_result, expansion_info), elapsed = _timed(
                lambda: motion_expansion_flex_attention(qv, kv, vv, features))
            expansion_out = expansion_result.reshape(batch, 12, length, 128).permute(0, 2, 1, 3)
            expansion_error, _ = _tile_error(expansion_out, teacher, grid)
            row["methods"]["motion_plus_spatial"] = {
                **_metrics(expansion_error, energy), "milliseconds": elapsed,
                "final_qk_pairs": expansion_info["final_qk_pairs"],
                "candidate_qk_pairs": expansion_info["candidate_qk_pairs"],
                "candidate_histogram": expansion_info["candidate_histogram"]}

            for margin in confidence_margins:
                (motion_result, motion_info), elapsed = _timed(
                    lambda margin=margin: motion_tube_flex_attention(
                        qv, kv, vv, features, confidence_margin=margin))
                motion_out = motion_result.reshape(batch, 12, length, 128).permute(0, 2, 1, 3)
                motion_error, _ = _tile_error(motion_out, teacher, grid)
                row["methods"][f"motion_margin_{margin:g}"] = {
                    **_metrics(motion_error, energy), "milliseconds": elapsed,
                    "final_qk_pairs": motion_info["final_qk_pairs"],
                    "offset_histogram": motion_info["offset_histogram"]}

            fixed_errors = []
            fixed_times = []
            for offset in OFFSETS:
                (fixed_result, _), elapsed = _timed(
                    lambda offset=offset: motion_tube_flex_attention(
                        qv, kv, vv, features, fixed_offset=offset))
                fixed_out = fixed_result.reshape(batch, 12, length, 128).permute(0, 2, 1, 3)
                error, _ = _tile_error(fixed_out, teacher, grid)
                fixed_errors.append(error)
                fixed_times.append(elapsed)
            stacked = torch.stack(fixed_errors)
            oracle_error, oracle_choice = stacked.min(0)
            oracle_histogram = torch.bincount(oracle_choice.flatten(), minlength=len(OFFSETS))
            row["methods"]["oracle_9_offsets"] = {
                **_metrics(oracle_error, energy),
                "milliseconds_sum": sum(fixed_times),
                "offset_histogram": [int(value) for value in oracle_histogram.tolist()]}
            union_error, union_choice = torch.cat(
                (progressive_error.unsqueeze(0), stacked), dim=0).min(0)
            row["methods"]["oracle_progressive_plus_offsets"] = {
                **_metrics(union_error, energy),
                "progressive_tile_fraction": float((union_choice == 0).float().mean().item())}
            state.rows.append(row)
            print(json.dumps(row), flush=True)
            if step == state.max_step and layer == max(state.layers):
                raise ProbeFinished
        return self.o(teacher.flatten(2))

    attention_class.forward = attention_forward
    model_class.forward = model_forward


def main() -> None:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--wan-repo", type=Path, default=Path("/root/wan_srtp/Wan2.1"))
    parser.add_argument("--probe-out", type=Path, required=True)
    parser.add_argument("--probe-steps", default="25")
    parser.add_argument("--probe-layers", default="5,15,25")
    parser.add_argument("--confidence-margins", default="0,0.005,0.01,0.02")
    args, other = parser.parse_known_args()
    steps = {int(value) for value in args.probe_steps.split(",")}
    layers = {int(value) for value in args.probe_layers.split(",")}
    margins = tuple(float(value) for value in args.confidence_margins.split(","))
    if not steps or not layers or min(steps) < 0 or max(steps) >= 50:
        parser.error("probe steps must lie in [0, 50)")
    sys.path.insert(0, str(args.wan_repo.resolve()))
    import wan.modules.model as model_module

    state = ProbeState(steps=steps, layers=layers, max_step=max(steps))
    install_probe(model_module, state, margins)
    sys.argv = [str(args.wan_repo / "generate.py"), *other]
    try:
        runpy.run_path(str(args.wan_repo / "generate.py"), run_name="__main__")
    except ProbeFinished:
        pass
    finally:
        args.probe_out.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "probe_steps": sorted(steps), "probe_layers": sorted(layers),
            "confidence_margins": margins, "model_calls": state.model_calls,
            "rows": state.rows,
        }
        args.probe_out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(f"wrote {args.probe_out} with {len(state.rows)} rows", flush=True)


if __name__ == "__main__":
    main()
