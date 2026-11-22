"""Experimental full-to-local schedule for Wan2.1-T2V-1.3B geometry."""

from __future__ import annotations

from math import prod
from typing import Literal

from torch import Tensor

from saswa import SASWAConfig, StageConfig, _window_tile_ids
from saswa_progressive import ProgressiveConfig, ProgressiveStage, progressive_attention
from wan13b import (
    WAN13B_HEAD_DIM, WAN13B_HEADS, make_wan13b_config,
    wan13b_geometry_report, wan13b_token_grid,
)


def make_progressive_wan13b_config(
    ends: tuple[float, float, float, float] = (0.20, 0.36, 0.50, 1.0),
    *,
    late_adaptive: bool = True,
    routing_mode: Literal["pooled", "exact"] = "pooled",
) -> ProgressiveConfig:
    """Full, large fixed, medium fixed, small adaptive/fixed attention.

    At 50 steps the default allocation is 10/8/7/25 steps. These are research
    starting values, not quality or speed optima. Windows are in tile units.
    """
    if len(ends) != 4:
        raise ValueError("ends must contain four stage boundaries")
    late = StageConfig(
        base=(1, 2, 2), time=(2, 2, 2), height=(1, 4, 2),
        width=(1, 2, 4), expand_fraction=1.0, detail_lambda=1.0,
    )
    return ProgressiveConfig(
        tile_size=(3, 5, 4),
        stages=(
            ProgressiveStage(ends[0], "full"),
            ProgressiveStage(ends[1], "fixed", window=(5, 3, 5)),
            ProgressiveStage(ends[2], "fixed", window=(3, 3, 3)),
            ProgressiveStage(ends[3], "adaptive", adaptive=late) if late_adaptive
            else ProgressiveStage(ends[3], "fixed", window=late.base),
        ),
        routing_mode=routing_mode,
    )


def progressive_wan13b_flat_attention(
    q: Tensor, k: Tensor, v: Tensor, features: Tensor, *,
    step: int, total_steps: int,
    config: ProgressiveConfig | None = None,
    token_grid: tuple[int, int, int] | None = None,
    backend: Literal["reference", "grouped", "flex"] = "reference",
) -> tuple[Tensor, dict]:
    """Wan self-attention adapter; Q/K already need QK norm and 3D RoPE.

    Accepts unpadded [batch, seq, heads, head_dim] Q/K/V and
    [batch, seq, 1536] hidden features. It is not installed into Wan's model.
    """
    config = config or make_progressive_wan13b_config()
    token_grid = token_grid or wan13b_token_grid()
    if q.ndim != 4 or q.shape != k.shape or q.shape != v.shape:
        raise ValueError("Wan q/k/v must share [batch, seq, heads, head_dim]")
    batch, sequence, heads, head_dim = q.shape
    if sequence != prod(token_grid) or heads != WAN13B_HEADS or head_dim != WAN13B_HEAD_DIM:
        raise ValueError("Q/K/V do not match the supplied Wan 1.3B geometry")
    if features.shape != (batch, sequence, heads * head_dim):
        raise ValueError("features must be [batch, seq, 1536]")
    q_video, k_video, v_video = (
        x.permute(0, 2, 1, 3).reshape(batch, heads, *token_grid, head_dim)
        for x in (q, k, v)
    )
    if backend not in ("reference", "grouped", "flex"):
        raise ValueError("unknown SASWA backend")
    adaptive_attention = None
    fixed_attention = None
    if backend == "flex":
        from saswa_flex import fixed_flex_attention, saswa_flex_attention
        adaptive_attention = saswa_flex_attention
        fixed_attention = fixed_flex_attention
    elif backend == "grouped":
        from saswa_grouped import saswa_grouped_attention
        adaptive_attention = saswa_grouped_attention
    output, diagnostics = progressive_attention(
        q_video, k_video, v_video,
        features.reshape(batch, *token_grid, heads * head_dim),
        config, step, total_steps, adaptive_attention=adaptive_attention,
        fixed_attention=fixed_attention,
    )
    return output.reshape(batch, heads, sequence, head_dim).permute(0, 2, 1, 3), diagnostics


def compare_wan13b_schedule_costs(
    total_steps: int = 50, config: ProgressiveConfig | None = None,
) -> dict:
    """QK counts per query/head for two schedules, no model run.

    Candidate-union and fixed-window counts include boundary clipping.
    Adaptive final counts are upper bounds assuming the whole expansion budget
    is used on tiles with the largest available directional additions.
    The report omits AV, softmax, memory traffic, kernel dispatch and Wan's
    other layers. Consequently it cannot predict latency or video quality.
    """
    if total_steps <= 0:
        raise ValueError("total_steps must be positive")
    config = config or make_progressive_wan13b_config()
    old = make_wan13b_config()
    geometry = wan13b_geometry_report(old)
    tokens = geometry["video_token_count"]
    tile_count = geometry["tile_count"]
    if config.tile_size != old.tile_size:
        raise ValueError("this comparison expects the same Wan tile geometry")
    tile_grid = geometry["tile_grid"]
    for stage in config.stages:
        windows = (stage.window,) if stage.mode == "fixed" else (
            stage.adaptive.windows if stage.mode == "adaptive" else ()
        )
        if any(any(w > g for w, g in zip(window, tile_grid)) for window in windows):
            raise ValueError("a progressive window exceeds the Wan tile grid")

    def adaptive_cost(stage: StageConfig, routing_mode: str) -> tuple[float, float]:
        stage_geometry = wan13b_geometry_report(SASWAConfig(
            config.tile_size, (stage,), routing_mode=routing_mode,
        ))["stages"][0]
        return (stage_geometry["routing_qk_pairs_per_query_token_upper"],
                stage_geometry["mean_final_keys_at_full_budget"])

    def fixed_cost(window: tuple[int, int, int]) -> float:
        return sum(
            len(_window_tile_ids((t, h, w), window, tile_grid))
            for t in range(tile_grid[0])
            for h in range(tile_grid[1])
            for w in range(tile_grid[2])
        ) / tile_count * prod(config.tile_size)

    old_rows = []
    progressive_rows = []
    for index, stage in enumerate(old.stages):
        steps = sum(min(s * 3 // total_steps, 2) == index for s in range(total_steps))
        candidate, final = adaptive_cost(stage, old.routing_mode)
        old_rows.append({"stage": index, "mode": "adaptive", "steps": steps,
                         "routing_mode": old.routing_mode,
                         "candidate_qk_per_query_upper": candidate,
                         "final_qk_per_query_upper": final,
                         "weighted_keys_upper": steps * (candidate + final)})
    for index, stage in enumerate(config.stages):
        steps = sum(config.stage_for_step(s, total_steps)[0] == index for s in range(total_steps))
        if stage.mode == "full":
            candidate, final = 0, tokens
        elif stage.mode == "fixed":
            candidate, final = 0, fixed_cost(stage.window)
        else:
            candidate, final = adaptive_cost(stage.adaptive, config.routing_mode)
        progressive_rows.append({"stage": index, "mode": stage.mode, "steps": steps,
                                 "routing_mode": config.routing_mode if stage.mode == "adaptive" else None,
                                 "candidate_qk_per_query_upper": candidate,
                                 "final_qk_per_query_upper": final,
                                 "weighted_keys_upper": steps * (candidate + final)})

    old_sum = sum(row["weighted_keys_upper"] for row in old_rows)
    progressive_sum = sum(row["weighted_keys_upper"] for row in progressive_rows)
    return {
        "total_steps": total_steps,
        "video_token_count": tokens,
        "tile_grid": tile_grid,
        "original": old_rows,
        "progressive": progressive_rows,
        "original_weighted_keys_upper": old_sum,
        "progressive_weighted_keys_upper": progressive_sum,
        "progressive_to_original_qk_upper_ratio": progressive_sum / old_sum,
    }


if __name__ == "__main__":
    from pprint import pprint
    pprint(compare_wan13b_schedule_costs())
