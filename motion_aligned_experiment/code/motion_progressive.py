"""Frozen progressive schedule with a motion-aware final stage."""

from __future__ import annotations

from math import prod

import torch
from torch import Tensor
from torch.nn.functional import scaled_dot_product_attention

from motion_aligned_flex import motion_expansion_flex_attention
from saswa_flex import fixed_flex_attention


@torch.no_grad()
def motion_progressive_wan13b_flat_attention(
    q: Tensor, k: Tensor, v: Tensor, features: Tensor, *,
    step: int, total_steps: int,
    token_grid: tuple[int, int, int] | None = None,
    backend: str = "flex", **_: object,
) -> tuple[Tensor, dict]:
    if total_steps != 50 or not 0 <= step < total_steps:
        raise ValueError("motion experiment uses the frozen 50-step schedule")
    if backend != "flex":
        raise ValueError("motion experiment requires FlexAttention")
    grid = token_grid or (21, 30, 52)
    batch, length, heads, dim = q.shape
    if (q.shape != k.shape or q.shape != v.shape or length != prod(grid)
            or heads != 12 or dim != 128):
        raise ValueError("QKV do not match Wan2.1-T2V-1.3B")
    qv, kv, vv = [value.permute(0, 2, 1, 3).reshape(batch, heads, *grid, dim)
                  for value in (q, k, v)]
    if step < 10:
        result = scaled_dot_product_attention(
            q.permute(0, 2, 1, 3), k.permute(0, 2, 1, 3), v.permute(0, 2, 1, 3))
        output = result.permute(0, 2, 1, 3)
        diagnostics = {
            "stage": 0, "mode": "full", "candidate_qk_pairs": 0,
            "final_qk_pairs": batch * heads * length * length,
            "attention_kernel_calls": 1, "backend": "motion_progressive_full"}
    elif step < 18:
        output_video, pairs = fixed_flex_attention(qv, kv, vv, (3, 5, 4), (5, 3, 5))
        output = output_video.reshape(batch, heads, length, dim).permute(0, 2, 1, 3)
        diagnostics = {
            "stage": 1, "mode": "fixed", "candidate_qk_pairs": 0,
            "final_qk_pairs": pairs, "attention_kernel_calls": 1,
            "backend": "motion_progressive_fixed_5x3x5"}
    elif step < 25:
        output_video, pairs = fixed_flex_attention(qv, kv, vv, (3, 5, 4), (3, 3, 3))
        output = output_video.reshape(batch, heads, length, dim).permute(0, 2, 1, 3)
        diagnostics = {
            "stage": 2, "mode": "fixed", "candidate_qk_pairs": 0,
            "final_qk_pairs": pairs, "attention_kernel_calls": 1,
            "backend": "motion_progressive_fixed_3x3x3"}
    else:
        feature_video = features.reshape(batch, *grid, heads * dim)
        output_video, diagnostics = motion_expansion_flex_attention(
            qv, kv, vv, feature_video)
        output = output_video.reshape(batch, heads, length, dim).permute(0, 2, 1, 3)
        diagnostics.update({"stage": 3, "mode": "motion_expansion",
                            "attention_kernel_calls": 1})
    return output, diagnostics
