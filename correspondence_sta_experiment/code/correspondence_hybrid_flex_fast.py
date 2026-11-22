"""Production fast path for TC-STA / Adaptive routing.

Identical attention masks to ``correspondence_hybrid_flex_attention`` with three
implementation changes that do not alter any routing decision:

1. Head bucketting. The reference path always pads the local (sparse) head set
   to the full 12 heads, so a layer with 4 local heads still pays 12 heads of
   FlexAttention work. Here the local head set is padded only to the next bucket
   in ``head_buckets`` (default 2/4/6/9/12), which keeps the compiled graph count
   small while removing most of the placeholder work.
2. Route union without the packed route tensor. The reference path materialises
   ``route_ids`` of shape [B, H, 3, tiles, keys], concatenates the enabled
   routes and sorts that ~3x wider tensor. Since every route is a subset of the
   cached union geometry, the same set is obtained by OR-ing route memberships
   and compacting the (already sorted) union ids, which sorts a ~3x narrower
   tensor and removes the large intermediate.
3. Fused QKV pack and output scatter. Triton kernels combine the gathers and
   contiguous-layout conversions used around attention, avoiding several
   temporary tensors while preserving the same head order and output values.

All changes preserve routing masks; ``test_fast_path_equivalence.py`` checks
the output against the reference implementation for every head composition.
"""

from __future__ import annotations

from functools import lru_cache
from math import prod, sqrt

import torch
from torch import Tensor
from torch.nn.functional import scaled_dot_product_attention

try:
    # Wan's official dense path uses this same wrapper.  It dispatches to the
    # installed FlashAttention 2/3 implementation and falls back internally
    # when the extension is unavailable.  Keep the import optional because
    # the standalone routing tests also run without the Wan repository.
    from wan.modules.attention import (
        FLASH_ATTN_2_AVAILABLE,
        FLASH_ATTN_3_AVAILABLE,
        flash_attention as _wan_flash_attention,
    )
    if not (FLASH_ATTN_2_AVAILABLE or FLASH_ATTN_3_AVAILABLE):
        _wan_flash_attention = None
except Exception:  # pragma: no cover - exercised only by standalone tests
    _wan_flash_attention = None

from correspondence_hybrid_flex import (
    _anchor_geometry,
    _compact_indices,
    _profile_phase,
    _temporal_candidates,
)
from saswa import _pool_tokens_by_tile
from saswa_flex import BLOCK, KERNEL_OPTIONS, _compiled_flex, _layout, _pack
from wan13b import WAN13B_HEAD_DIM, WAN13B_HEADS
from wan_hybrid_flex import DEFAULT_DYNAMIC_SETTINGS, PRODUCTION_WINDOWS
from correspondence_hybrid_fused_io import (
    HAS_TRITON,
    fused_pack_qkv,
    fused_scatter_output,
)


Window = tuple[int, int, int]
BASE_WINDOW = (1, 2, 2)
HEIGHT_WINDOW = (1, 4, 2)
WIDTH_WINDOW = (1, 2, 4)
# Frequency-optimized for the calibrated MSE 0.02 strategy. Bucket 12 remains
# a fallback for unseen Wan layers and callers can still override this tuple.
DEFAULT_HEAD_BUCKETS = (2, 4, 6, 9, 12)


def _dense_attention(q: Tensor, k: Tensor, v: Tensor, *, use_flash: bool = False) -> Tensor:
    """Dense attention for tensors laid out as [B, H, L, D]."""
    if use_flash and _wan_flash_attention is not None and q.is_cuda:
        return _wan_flash_attention(
            q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        ).transpose(1, 2)
    return scaled_dot_product_attention(q, k, v)


def _head_slots(count: int, buckets: tuple[int, ...]) -> int:
    """Smallest bucket that can hold ``count`` heads."""
    for bucket in buckets:
        if count <= bucket:
            return bucket
    return buckets[-1]


@lru_cache(maxsize=64)
def _head_positions(positions: tuple[int, ...], device_name: str) -> Tensor:
    return torch.tensor(positions, dtype=torch.long,
                        device=torch.device(device_name))


def _membership_ids(membership: Tensor, union_ids: Tensor, max_keys: int,
                    tiles: int) -> tuple[Tensor, Tensor]:
    """Compact a [.., tiles, union] boolean membership into sorted key ids."""
    counts = membership.sum(-1, dtype=torch.int32)
    marked = torch.where(membership, union_ids, torch.full_like(
        union_ids, tiles, dtype=torch.int32))
    ids = marked.sort(-1).values[..., :max_keys].clamp_max(tiles - 1)
    if ids.shape[-1] < max_keys:
        # keep the unused tail identical to the reference compactor
        ids = torch.nn.functional.pad(
            ids, (0, max_keys - ids.shape[-1]), value=tiles - 1)
    return ids.to(torch.int32), counts


@torch.no_grad()
def fast_correspondence_hybrid_flex_attention(
    q: Tensor, k: Tensor, v: Tensor, features: Tensor, *,
    step: int, layer: int, strategy: dict,
    token_grid: tuple[int, int, int],
    dynamic_settings: tuple[Window, ...] = DEFAULT_DYNAMIC_SETTINGS,
    temporal_lags: int = 2, radius: int = 1, anchor_count: int = 4,
    rank_mode: str = "qk", feature_weight: float = 0.5,
    fixed_anchor_count: int = 0, fixed_temporal_lags: int = 3,
    fixed_radius: int = 2, fixed_gate_sigma: float | None = None,
    route_policy: str = "top1", route_margin_high: float = 0.20,
    route_margin_low: float = 0.08,
    late_route_step: int = -1,
    late_route_margin_high: float | None = None,
    late_route_margin_low: float | None = None,
    collect_diagnostics: bool = False, production_optimized: bool = True,
    head_buckets: tuple[int, ...] = DEFAULT_HEAD_BUCKETS,
    fused_pack_unpack: bool = True,
    profile_ranges: bool = False, route_cache: dict | None = None,
    use_flash_dense: bool = False,
    pool_in_float: bool = True,
    route_refresh_interval: int = 1,
) -> tuple[Tensor, dict]:
    """Mask-preserving fast path; diagnostics are intentionally unsupported."""
    if q.ndim != 4 or q.shape != k.shape or q.shape != v.shape:
        raise ValueError("QKV must share [B,L,H,D]")
    batch, length, heads, dim = q.shape
    if (length != prod(token_grid) or heads != WAN13B_HEADS
            or dim != WAN13B_HEAD_DIM):
        raise ValueError("QKV does not match Wan 1.3B geometry")
    if rank_mode not in ("qk", "feature", "combined"):
        raise ValueError("rank_mode must be qk, feature, or combined")
    if route_policy not in ("top1", "adaptive"):
        raise ValueError("route_policy must be top1 or adaptive")
    if not 0 <= route_margin_low <= route_margin_high:
        raise ValueError("route confidence margins are inconsistent")
    if route_refresh_interval < 1:
        raise ValueError("route_refresh_interval must be positive")
    if late_route_step >= 0 and (
            late_route_margin_high is None or late_route_margin_low is None):
        raise ValueError("late route margins must be provided with late_route_step")
    if late_route_margin_high is not None and late_route_margin_low is not None:
        if not 0 <= late_route_margin_low <= late_route_margin_high:
            raise ValueError("late route confidence margins are inconsistent")
    if collect_diagnostics:
        raise ValueError("fast path does not collect diagnostics")
    tile = tuple(strategy["tile_size"])
    settings = strategy["masks"][step][layer]
    effective_margin_high = route_margin_high
    effective_margin_low = route_margin_low
    if late_route_step >= 0 and step >= late_route_step:
        effective_margin_high = float(late_route_margin_high)
        effective_margin_low = float(late_route_margin_low)
    full_heads = [i for i, setting in enumerate(settings) if setting == "full"]
    local_heads = [i for i, setting in enumerate(settings) if setting != "full"]
    dynamic_set = {tuple(window) for window in dynamic_settings}
    dynamic_heads = [i for i in local_heads if tuple(settings[i]) in dynamic_set]
    fixed_heads = [i for i in local_heads if i not in dynamic_heads]
    use_fused_pack_unpack = (
        fused_pack_unpack and HAS_TRITON and q.device.type == "cuda" and
        q.is_contiguous() and k.is_contiguous() and v.is_contiguous())
    if not local_heads:
        result = _dense_attention(
            q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2),
            use_flash=use_flash_dense)
        return result.transpose(1, 2), {
            "step": step, "layer": layer, "full_heads": len(full_heads),
            "fixed_heads": 0, "dynamic_heads": 0, "head_slots": 0,
            "backend": f"fast_correspondence_sta_{rank_mode}",
            "route_cache_hit": False,
        }

    qv, kv, vv = [x.reshape(batch, *token_grid, heads, dim)
                  .permute(0, 4, 1, 2, 3, 5) for x in (q, k, v)]
    output = torch.empty_like(q)
    output_heads = output.permute(0, 2, 1, 3)

    if full_heads:
        with _profile_phase("tcsta/dense_attention", profile_ranges):
            dense = [x[:, full_heads].reshape(batch, len(full_heads), length, dim)
                     for x in (qv, kv, vv)]
            result = _dense_attention(*dense, use_flash=use_flash_dense)
            output_heads[:, full_heads] = result.reshape(
                batch, len(full_heads), length, dim)

    if local_heads:
        stable_windows = tuple(window for window in (*PRODUCTION_WINDOWS, BASE_WINDOW)
                               if all(width <= size // tile_width
                                      for width, size, tile_width in
                                      zip(window, token_grid, tile)))
        (packed_ids, window_indices, window_counts, window_adjacency,
         tile_grid, _) = _layout(
            token_grid, tile, stable_windows, str(q.device))
        tiles = prod(tile_grid)
        base_max_keys = window_indices.shape[-1]
        max_keys = base_max_keys + fixed_anchor_count
        if route_policy == "adaptive" and dynamic_heads:
            max_keys = max(max_keys, 3 * (base_max_keys + anchor_count))
        slots = _head_slots(len(local_heads), head_buckets)
        local_position = {head: index for index, head in enumerate(local_heads)}
        window_position = {window: index for index, window in enumerate(stable_windows)}
        # Within an Adaptive refresh window, reuse the first CFG branch's
        # route geometry for subsequent branches/steps.  The settings remain
        # in the key, so a strategy shape change always forces a rebuild.
        cache_step = (step // route_refresh_interval) * route_refresh_interval
        cache_key = (cache_step, layer, tuple(local_heads), tuple(tuple(x) if x != "full" else x for x in settings),
                     tuple(dynamic_settings), temporal_lags, radius, anchor_count,
                     rank_mode, float(feature_weight), fixed_anchor_count,
                     fixed_temporal_lags, fixed_radius, fixed_gate_sigma,
                     route_policy, float(effective_margin_high),
                     float(effective_margin_low))
        cached_routes = route_cache.get(cache_key) if route_cache is not None else None
        route_cache_hit = cached_routes is not None
        cached_block_mask = None
        if cached_routes is None:
            selected_ids = torch.zeros(batch, len(local_heads), tiles, max_keys,
                                       dtype=torch.int32, device=q.device)
            selected_counts = torch.zeros(batch, len(local_heads), tiles,
                                          dtype=torch.int32, device=q.device)
            pooled_local_q = pooled_local_k = None
            if fixed_heads and dynamic_heads:
                # Both route builders need the same tile means. Pool all local
                # heads once and slice the two subsets below; this is
                # mathematically identical to two independent pool calls.
                with _profile_phase("tcsta/local_pool_qk", profile_ranges):
                    pooled_local_q = _pool_tokens_by_tile(
                        qv[:, local_heads], tile_grid, tile,
                        accumulate_float=pool_in_float)
                    pooled_local_k = _pool_tokens_by_tile(
                        kv[:, local_heads], tile_grid, tile,
                        accumulate_float=pool_in_float)
            if fixed_heads:
                positions = _head_positions(
                    tuple(local_position[head] for head in fixed_heads), str(q.device))
                variants = _head_positions(
                    tuple(window_position[tuple(settings[head])] for head in fixed_heads),
                    str(q.device))
                selected_ids[:, positions, :, :base_max_keys] = window_indices[variants]
                selected_counts[:, positions] = window_counts[variants]

            if fixed_heads and fixed_anchor_count:
                fixed_base_ids = window_indices[variants]
                fixed_base_counts = window_counts[variants]
                fixed_base_adjacency = window_adjacency[variants]
                # Reuse the same broadcastable validity mask for gate
                # statistics and route union construction.
                fixed_base_valid = (
                    torch.arange(base_max_keys, device=q.device)[None, None, None] <
                    fixed_base_counts[None, :, :, None])
                temporal_ids, temporal_valid, fixed_tile_grid = _temporal_candidates(
                    token_grid, tile, str(q.device), fixed_temporal_lags, fixed_radius)
                if fixed_tile_grid != tile_grid:
                    raise AssertionError("fixed anchor geometry mismatch")
                temporal_expanded = temporal_ids[None].expand(len(fixed_heads), -1, -1)
                eligible = (temporal_valid[None] &
                            ~fixed_base_adjacency.gather(-1, temporal_expanded))
                with _profile_phase("tcsta/fixed_pool_qk", profile_ranges):
                    if pooled_local_q is None:
                        fixed_q = _pool_tokens_by_tile(
                            qv[:, fixed_heads], tile_grid, tile,
                            accumulate_float=pool_in_float)
                        fixed_k = _pool_tokens_by_tile(
                            kv[:, fixed_heads], tile_grid, tile,
                            accumulate_float=pool_in_float)
                    else:
                        fixed_q = pooled_local_q[:, positions]
                        fixed_k = pooled_local_k[:, positions]
                with _profile_phase("tcsta/fixed_candidate_qk", profile_ranges):
                    ranking = ((fixed_q.unsqueeze(-2) * fixed_k[:, :, temporal_ids]).sum(-1)
                               / sqrt(dim)).masked_fill(~eligible[None], -torch.inf)
                with _profile_phase("tcsta/fixed_anchor_topk", profile_ranges):
                    top_count = min(fixed_anchor_count, temporal_ids.shape[-1])
                    top_positions = ranking.topk(top_count, dim=-1).indices
                    top_valid = eligible[None].expand(batch, -1, -1, -1).gather(
                        -1, top_positions)
                with _profile_phase("tcsta/fixed_gate", profile_ranges):
                    if fixed_gate_sigma is not None:
                        head_ids = torch.arange(
                            len(fixed_heads), device=q.device)[:, None, None]
                        base_k = fixed_k[:, head_ids, fixed_base_ids]
                        base_scores = ((fixed_q.unsqueeze(-2) * base_k).sum(-1) /
                                       sqrt(dim))
                        denominator = fixed_base_valid.sum(-1).clamp_min(1)
                        base_mean = (base_scores * fixed_base_valid).sum(-1) / denominator
                        centered = (base_scores - base_mean[..., None]).masked_fill(
                            ~fixed_base_valid, 0)
                        base_std = (centered.square().sum(-1) / denominator).sqrt()
                        threshold = base_mean + fixed_gate_sigma * base_std
                        top_scores = ranking.gather(-1, top_positions)
                        top_valid &= top_scores >= threshold[..., None]
                    top_ids = temporal_ids[None, None].expand(
                        batch, len(fixed_heads), -1, -1).gather(-1, top_positions)
                with _profile_phase("tcsta/fixed_route_union", profile_ranges):
                    expanded_base = fixed_base_ids[None].expand(batch, -1, -1, -1)
                    augmented_ids, augmented_counts = _compact_indices(
                        torch.cat((expanded_base, top_ids), -1),
                        torch.cat((fixed_base_valid.expand_as(expanded_base), top_valid), -1),
                        tiles)
                selected_ids[:, positions, :, :augmented_ids.shape[-1]] = augmented_ids
                selected_counts[:, positions] = augmented_counts

            if dynamic_heads:
                (small_indices, small_counts, temporal_ids, temporal_valid, union_ids,
                 union_valid, temporal_positions, static_membership,
                 anchor_tile_grid) = _anchor_geometry(
                    token_grid, tile, str(q.device), temporal_lags, radius)
                if anchor_tile_grid != tile_grid:
                    raise AssertionError("anchor geometry mismatch")
                with _profile_phase("tcsta/dynamic_pool_qk", profile_ranges):
                    dynamic_positions = _head_positions(
                        tuple(local_position[head] for head in dynamic_heads),
                        str(q.device))
                    if pooled_local_q is None:
                        pooled_q = _pool_tokens_by_tile(
                            qv[:, dynamic_heads], tile_grid, tile,
                            accumulate_float=pool_in_float)
                        pooled_k = _pool_tokens_by_tile(
                            kv[:, dynamic_heads], tile_grid, tile,
                            accumulate_float=pool_in_float)
                    else:
                        pooled_q = pooled_local_q[:, dynamic_positions]
                        pooled_k = pooled_local_k[:, dynamic_positions]
                with _profile_phase("tcsta/dynamic_candidate_qk", profile_ranges):
                    logits = ((pooled_q.unsqueeze(-2) * pooled_k[:, :, union_ids]).sum(-1)
                              / sqrt(dim))
                    probabilities = logits.masked_fill(
                        ~union_valid[None, None], -torch.inf).softmax(-1)
                    temporal_logits = logits.gather(
                        -1, temporal_positions[None, None].expand(
                            batch, len(dynamic_heads), -1, -1))

                if rank_mode in ("feature", "combined"):
                    pooled_features = torch.nn.functional.normalize(
                        _pool_features(features, tile_grid, tile), dim=-1)
                    feature_scores = (pooled_features.unsqueeze(-2) *
                                      pooled_features[:, temporal_ids]).sum(-1)
                    if rank_mode == "feature":
                        ranking = feature_scores[:, None].expand(
                            -1, len(dynamic_heads), -1, -1)
                    else:
                        centered = temporal_logits - temporal_logits.masked_fill(
                            ~temporal_valid[None, None], 0).sum(-1, keepdim=True) / (
                                temporal_valid.sum(-1).clamp_min(1)[None, None, :, None])
                        ranking = centered + feature_weight * feature_scores[:, None]
                else:
                    ranking = temporal_logits
                with _profile_phase("tcsta/dynamic_anchor_topk", profile_ranges):
                    ranking = ranking.masked_fill(
                        ~temporal_valid[None, None], -torch.inf)
                    top_count = min(anchor_count, temporal_ids.shape[-1])
                    top_positions = ranking.topk(top_count, dim=-1).indices
                    top_valid = temporal_valid[None, None].expand(
                        batch, len(dynamic_heads), -1, -1).gather(-1, top_positions)
                    top_union_positions = temporal_positions[None, None].expand(
                        batch, len(dynamic_heads), -1, -1).gather(-1, top_positions)

                union_width = union_ids.shape[-1]
                anchor_membership = torch.zeros(
                    batch, len(dynamic_heads), tiles, union_width,
                    dtype=torch.bool, device=q.device)
                # Temporal candidates are unique by construction, so the
                # boolean scatter has the same result as scatter_add(...).bool
                # without an int8 temporary or reduction.
                anchor_membership.scatter_(-1, top_union_positions, top_valid)
                static = static_membership[None]
                temporal_route = static[:, 0] | anchor_membership
                height_route = static[:, 1].expand(
                    batch, len(dynamic_heads), -1, -1)
                width_route = static[:, 2].expand(
                    batch, len(dynamic_heads), -1, -1)
                with _profile_phase("tcsta/dynamic_route_scores", profile_ranges):
                    route_scores = torch.stack((
                        (probabilities * temporal_route).sum(-1),
                        (probabilities * height_route).sum(-1),
                        (probabilities * width_route).sum(-1)), dim=2)

                if route_policy == "top1":
                    route = route_scores.argmax(2)
                    membership = torch.where(
                        (route == 0)[..., None], temporal_route,
                        torch.where((route == 1)[..., None], height_route, width_route))
                else:
                    sorted_scores, route_order = route_scores.sort(2, descending=True)
                    confidence = ((sorted_scores[:, :, 0] - sorted_scores[:, :, 1]) /
                                  sorted_scores[:, :, 0].abs().clamp_min(1e-6))
                    cardinality = (1 + (confidence < effective_margin_high).long() +
                                   (confidence < effective_margin_low).long())
                    ranks = torch.arange(3, device=q.device)[None, None, :, None]
                    ordered_enabled = ranks < cardinality[:, :, None]
                    enabled = torch.zeros_like(ordered_enabled)
                    enabled.scatter_(2, route_order, ordered_enabled)
                    membership = (
                        (temporal_route & enabled[:, :, 0][..., None]) |
                        (height_route & enabled[:, :, 1][..., None]) |
                        (width_route & enabled[:, :, 2][..., None]))
                with _profile_phase("tcsta/dynamic_route_union", profile_ranges):
                    chosen_ids, chosen_counts = _membership_ids(
                        membership, union_ids, max_keys, tiles)

                positions = dynamic_positions
                selected_ids[:, positions, :, :chosen_ids.shape[-1]] = chosen_ids
                selected_counts[:, positions] = chosen_counts

            if route_cache is not None:
                # Route tensors are read-only by the attention call. Detach them
                # so the second CFG branch reuses storage without autograd state.
                route_cache[cache_key] = (selected_ids.detach(), selected_counts.detach())
        else:
            # New cache entries also carry the already materialized BlockMask;
            # older callers may still provide the two-tensor tuple.
            if len(cached_routes) == 3:
                selected_ids, selected_counts, cached_block_mask = cached_routes
            else:
                selected_ids, selected_counts = cached_routes

        padded_heads = local_heads + [local_heads[0]] * (slots - len(local_heads))
        if len(local_heads) < slots:
            pad = slots - len(local_heads)
            selected_ids = torch.cat(
                (selected_ids, selected_ids[:, :1].expand(-1, pad, -1, -1)), 1)
            selected_counts = torch.cat(
                (selected_counts, selected_counts[:, :1].expand(-1, pad, -1)), 1)
        from correspondence_hybrid_flex import _packed_block_mask
        if cached_block_mask is None:
            with _profile_phase("tcsta/block_mask_build", profile_ranges):
                block_mask = _packed_block_mask(
                    selected_ids, selected_counts, batch, slots, tiles)
            if route_cache is not None and not route_cache_hit:
                route_cache[cache_key] = (
                    selected_ids.detach(), selected_counts.detach(), block_mask)
        else:
            block_mask = cached_block_mask
        with _profile_phase("tcsta/pack_qkv", profile_ranges):
            if use_fused_pack_unpack:
                padded_head_ids = _head_positions(tuple(padded_heads), str(q.device))
                packed_qkv = fused_pack_qkv(
                    q, k, v, packed_ids, padded_head_ids)
            else:
                local = [x[:, padded_heads] for x in (qv, kv, vv)]
                packed_qkv = [_pack(value, packed_ids) for value in local]
        with _profile_phase("tcsta/flex_attention", profile_ranges):
            result = _compiled_flex(q.device.type)(
                *packed_qkv, block_mask=block_mask,
                kernel_options=KERNEL_OPTIONS)
        with _profile_phase("tcsta/unpack_output", profile_ranges):
            if use_fused_pack_unpack:
                local_head_ids = _head_positions(tuple(local_heads), str(q.device))
                fused_scatter_output(
                    output, result, packed_ids, local_head_ids, BLOCK, 60)
            else:
                unpacked = torch.empty(batch, len(local_heads), length, dim,
                                       device=q.device, dtype=q.dtype)
                unpacked.index_copy_(
                    2, packed_ids.reshape(tiles, BLOCK)[:, :60].reshape(-1),
                    result[:, :len(local_heads)].reshape(
                        batch, len(local_heads), tiles, BLOCK, dim)[:, :, :, :60]
                    .reshape(batch, len(local_heads), length, dim))
                output_heads[:, local_heads] = unpacked

    return output, {
        "step": step, "layer": layer, "full_heads": len(full_heads),
        "fixed_heads": len(fixed_heads), "dynamic_heads": len(dynamic_heads),
        "head_slots": slots if local_heads else 0,
        "backend": f"fast_correspondence_sta_{rank_mode}",
        "route_cache_hit": route_cache_hit,
    }
