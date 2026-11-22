"""Reference attention with nonuniform full/local denoising stages.

This module preserves saswa.py's original equal-duration schedule. It is a
correctness prototype, not a fast Wan attention kernel.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Literal

import torch
from torch import Tensor
from torch.nn.functional import scaled_dot_product_attention

from saswa import SASWAConfig, Size3, StageConfig, fixed_tile_attention, saswa_attention


Mode = Literal["full", "fixed", "adaptive"]


@dataclass(frozen=True)
class ProgressiveStage:
    end_fraction: float
    mode: Mode
    window: Size3 | None = None
    adaptive: StageConfig | None = None

    def __post_init__(self) -> None:
        if not 0 < self.end_fraction <= 1:
            raise ValueError("end_fraction must be in (0, 1]")
        if self.mode == "fixed":
            if self.window is None or len(self.window) != 3 or any(x <= 0 for x in self.window):
                raise ValueError("fixed stage needs a positive three-axis window")
            if self.adaptive is not None:
                raise ValueError("fixed stage cannot have adaptive settings")
        elif self.mode == "adaptive":
            if self.adaptive is None or self.window is not None:
                raise ValueError("adaptive stage needs StageConfig only")
        elif self.mode == "full":
            if self.window is not None or self.adaptive is not None:
                raise ValueError("full stage has no local window")
        else:
            raise ValueError(f"unknown attention mode: {self.mode}")


@dataclass(frozen=True)
class ProgressiveConfig:
    tile_size: Size3
    stages: tuple[ProgressiveStage, ...]
    spatial_scale: float = 1.0
    temporal_scale: float = 1.0
    spatial_weight: float = 0.5
    routing_mode: Literal["pooled", "exact"] = "pooled"

    def __post_init__(self) -> None:
        if len(self.tile_size) != 3 or any(x <= 0 for x in self.tile_size):
            raise ValueError("tile_size must have three positive entries")
        if not self.stages or self.stages[-1].end_fraction != 1.0:
            raise ValueError("the last stage must end at fraction 1.0")
        if any(a.end_fraction >= b.end_fraction for a, b in zip(self.stages, self.stages[1:])):
            raise ValueError("stage end fractions must increase")
        if self.spatial_scale <= 0 or self.temporal_scale <= 0:
            raise ValueError("feature scales must be positive")
        if not 0 <= self.spatial_weight <= 1:
            raise ValueError("spatial_weight must be in [0, 1]")
        if self.routing_mode not in ("pooled", "exact"):
            raise ValueError("routing_mode must be 'pooled' or 'exact'")

    def stage_for_step(self, step: int, total_steps: int) -> tuple[int, ProgressiveStage]:
        if total_steps <= 0 or not 0 <= step < total_steps:
            raise ValueError("step must be in [0, total_steps)")
        progress = step / total_steps
        for index, stage in enumerate(self.stages):
            if progress < stage.end_fraction:
                return index, stage
        raise AssertionError("final stage must cover every step")


@torch.no_grad()
def progressive_attention(
    q: Tensor, k: Tensor, v: Tensor, features: Tensor,
    config: ProgressiveConfig, step: int, total_steps: int,
    adaptive_attention: Callable | None = None,
    fixed_attention: Callable | None = None,
) -> tuple[Tensor, dict]:
    """Apply the stage selected by zero-based denoising order.

    Q/K/V: [batch, heads, time, height, width, dim]. Features: [batch,
    time, height, width, channels]. Q/K must already include position encoding.
    QK counts are arithmetic counts, not timings or memory estimates.
    """
    if q.ndim != 6 or q.shape != k.shape or q.shape != v.shape:
        raise ValueError("q, k, v must share [batch, heads, time, height, width, dim]")
    if features.ndim != 5 or features.shape[:4] != (q.shape[0], *q.shape[2:5]):
        raise ValueError("features must be [batch, time, height, width, channels]")
    if any(x.device != q.device for x in (k, v, features)):
        raise ValueError("all inputs must share a device")
    if any(n % t for n, t in zip(q.shape[2:5], config.tile_size)):
        raise ValueError("video-token dimensions must be divisible by tile_size")
    stage_id, stage = config.stage_for_step(step, total_steps)
    batch, heads, time, height, width, dim = q.shape
    tokens = time * height * width

    if stage.mode == "full":
        flat = [x.reshape(batch, heads, tokens, dim) for x in (q, k, v)]
        output = scaled_dot_product_attention(*flat).reshape_as(q)
        return output, {
            "stage": stage_id, "mode": "full", "candidate_qk_pairs": 0,
            "final_qk_pairs": batch * heads * tokens * tokens,
        }
    if stage.mode == "fixed":
        output, pairs = (fixed_attention or fixed_tile_attention)(
            q, k, v, config.tile_size, stage.window)
        return output, {
            "stage": stage_id, "mode": "fixed", "candidate_qk_pairs": 0,
            "final_qk_pairs": pairs,
        }

    local_config = SASWAConfig(
        config.tile_size, (stage.adaptive,), config.spatial_scale,
        config.temporal_scale, config.spatial_weight, config.routing_mode,
    )
    output, info = (adaptive_attention or saswa_attention)(
        q, k, v, features, local_config, 0, 1)
    info["stage"] = stage_id
    info["mode"] = "adaptive"
    return output, info
