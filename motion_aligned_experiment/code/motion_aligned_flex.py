"""Training-free block-aligned motion tubes for Wan video self-attention."""

from __future__ import annotations

from functools import lru_cache
from math import prod

import torch
from torch import Tensor

from saswa import _pool_tokens_by_tile
from saswa_flex import BLOCK, KERNEL_OPTIONS, _block_mask, _compiled_flex, _layout, _pack


TILE_SIZE = (3, 5, 4)
TUBE_WINDOW = (2, 2, 2)
SPATIAL_WINDOWS = ((1, 4, 2), (1, 2, 4))
OFFSETS = tuple((dh, dw) for dh in (-1, 0, 1) for dw in (-1, 0, 1))
ZERO_OFFSET = OFFSETS.index((0, 0))


def _spatial_axis(center: int, width: int, size: int) -> list[int]:
    start = max(0, center - width // 2)
    stop = min(size, center - width // 2 + width)
    return list(range(start, stop))


@lru_cache(maxsize=8)
def _motion_geometry(grid: tuple[int, int, int], tile: tuple[int, int, int],
                     device_name: str):
    """Build nine equal-budget temporal tubes for every query tile.

    The current temporal slice stays centered on the query.  Earlier slices
    are translated by one of nine spatial offsets.  At image boundaries an
    offset is valid only when it preserves the zero-offset tile count.
    """
    tile_grid = tuple(n // width for n, width in zip(grid, tile))
    gt, gh, gw = tile_grid
    tiles = prod(tile_grid)
    candidate_keys: list[list[list[int]]] = [[[] for _ in range(tiles)] for _ in OFFSETS]
    valid = torch.ones(len(OFFSETS), tiles, dtype=torch.bool)
    correlation_ids = torch.zeros(len(OFFSETS), tiles, dtype=torch.long)

    for query in range(tiles):
        qt = query // (gh * gw)
        qh = query // gw % gh
        qw = query % gw
        times = _spatial_axis(qt, TUBE_WINDOW[0], gt)
        base_h = _spatial_axis(qh, TUBE_WINDOW[1], gh)
        base_w = _spatial_axis(qw, TUBE_WINDOW[2], gw)
        zero_count = len(times) * len(base_h) * len(base_w)
        for variant, (dh, dw) in enumerate(OFFSETS):
            keys: list[int] = []
            for kt in times:
                use_h = base_h
                use_w = base_w
                if kt < qt:
                    use_h = _spatial_axis(qh + dh, TUBE_WINDOW[1], gh)
                    use_w = _spatial_axis(qw + dw, TUBE_WINDOW[2], gw)
                keys.extend((kt * gh + kh) * gw + kw for kh in use_h for kw in use_w)
            if len(keys) != zero_count:
                valid[variant, query] = False
                keys = list(candidate_keys[ZERO_OFFSET][query]) if variant > ZERO_OFFSET else []
            candidate_keys[variant][query] = keys
            reference_t = max(qt - 1, 0)
            reference_h = min(max(qh + dh, 0), gh - 1)
            reference_w = min(max(qw + dw, 0), gw - 1)
            correlation_ids[variant, query] = (reference_t * gh + reference_h) * gw + reference_w

        # OFFSETS is ordered so the zero variant has already been populated;
        # repair invalid negative variants that were visited before it.
        zero_keys = candidate_keys[ZERO_OFFSET][query]
        for variant in range(ZERO_OFFSET):
            if not valid[variant, query]:
                candidate_keys[variant][query] = list(zero_keys)
        if qt == 0:
            valid[:, query] = False
            valid[ZERO_OFFSET, query] = True

    max_keys = max(len(keys) for variant in candidate_keys for keys in variant)
    indices = torch.zeros(len(OFFSETS), tiles, max_keys, dtype=torch.int32)
    counts = torch.zeros(len(OFFSETS), tiles, dtype=torch.int32)
    adjacency = torch.zeros(len(OFFSETS), tiles, tiles, dtype=torch.bool)
    for variant in range(len(OFFSETS)):
        for query, keys in enumerate(candidate_keys[variant]):
            indices[variant, query, :len(keys)] = torch.tensor(keys, dtype=torch.int32)
            counts[variant, query] = len(keys)
            adjacency[variant, query, keys] = True
    device = torch.device(device_name)
    return (indices.to(device), counts.to(device), adjacency.to(device),
            valid.to(device), correlation_ids.to(device), tile_grid)


def _pool_features(features: Tensor, tile_grid: tuple[int, int, int],
                   tile: tuple[int, int, int]) -> Tensor:
    batch, _, _, _, channels = features.shape
    gt, gh, gw = tile_grid
    dt, dh, dw = tile
    return (features.reshape(batch, gt, dt, gh, dh, gw, dw, channels)
            .permute(0, 1, 3, 5, 2, 4, 6, 7)
            .reshape(batch, gt * gh * gw, dt * dh * dw, channels)
            .float().mean(-2))


@lru_cache(maxsize=8)
def _expansion_geometry(grid: tuple[int, int, int], tile: tuple[int, int, int],
                        device_name: str):
    """Combine nine motion tubes with the two progressive spatial windows."""
    motion_indices, motion_counts, motion_adjacency, _, _, tile_grid = _motion_geometry(
        grid, tile, device_name)
    _, spatial_indices, spatial_counts, spatial_adjacency, _, _ = _layout(
        grid, tile, SPATIAL_WINDOWS, device_name)
    candidates = len(OFFSETS) + len(SPATIAL_WINDOWS)
    tiles = prod(tile_grid)
    max_keys = max(motion_indices.shape[-1], spatial_indices.shape[-1])
    indices = torch.zeros(candidates, tiles, max_keys, dtype=torch.int32,
                          device=motion_indices.device)
    indices[:len(OFFSETS), :, :motion_indices.shape[-1]] = motion_indices
    indices[len(OFFSETS):, :, :spatial_indices.shape[-1]] = spatial_indices
    counts = torch.cat((motion_counts, spatial_counts), dim=0)
    adjacency = torch.cat((motion_adjacency, spatial_adjacency), dim=0)

    union_lists = []
    for query in range(tiles):
        union_lists.append(torch.where(adjacency[:, query].any(0))[0])
    max_union = max(len(ids) for ids in union_lists)
    union_ids = torch.zeros(tiles, max_union, dtype=torch.long, device=indices.device)
    union_valid = torch.zeros(tiles, max_union, dtype=torch.bool, device=indices.device)
    membership = torch.zeros(candidates, tiles, max_union, dtype=torch.bool,
                             device=indices.device)
    for query, ids in enumerate(union_lists):
        width = len(ids)
        union_ids[query, :width] = ids
        union_valid[query, :width] = True
        membership[:, query, :width] = adjacency[:, query, ids]
    return indices, counts, adjacency, union_ids, union_valid, membership, tile_grid


@torch.no_grad()
def choose_feature_motion(features: Tensor, tile_grid: tuple[int, int, int],
                          tile: tuple[int, int, int], valid: Tensor,
                          correlation_ids: Tensor, confidence_margin: float) -> tuple[Tensor, Tensor]:
    pooled = torch.nn.functional.normalize(_pool_features(features, tile_grid, tile), dim=-1)
    candidate = pooled[:, correlation_ids]
    scores = (pooled.unsqueeze(1) * candidate).sum(-1)
    scores = scores.masked_fill(~valid[None], -torch.inf)
    best_score, best = scores.max(1)
    zero_score = scores[:, ZERO_OFFSET]
    choice = torch.where(best_score - zero_score >= confidence_margin,
                         best, torch.full_like(best, ZERO_OFFSET))
    return choice, scores


@torch.no_grad()
def motion_tube_flex_attention(
    q: Tensor, k: Tensor, v: Tensor, features: Tensor, *,
    tile_size: tuple[int, int, int] = TILE_SIZE,
    confidence_margin: float = 0.0,
    fixed_offset: tuple[int, int] | None = None,
) -> tuple[Tensor, dict]:
    """Attend through an eight-tile tube with shared online motion offsets."""
    if q.ndim != 6 or q.shape != k.shape or q.shape != v.shape:
        raise ValueError("QKV must share [B,H,T,H,W,D]")
    batch, heads, frames, height, width, dim = q.shape
    grid = (frames, height, width)
    if features.shape[:4] != (batch, *grid) or features.device != q.device:
        raise ValueError("feature shape/device does not match QKV")
    if any(n % t for n, t in zip(grid, tile_size)) or prod(tile_size) != 60:
        raise ValueError("motion Flex requires divisible 60-token tiles")
    packed_ids, _, _, _, _, _ = _layout(grid, tile_size, (TUBE_WINDOW,), str(q.device))
    indices, counts, adjacency, valid, correlation_ids, tile_grid = _motion_geometry(
        grid, tile_size, str(q.device))
    tiles = prod(tile_grid)

    if fixed_offset is None:
        choice, scores = choose_feature_motion(
            features, tile_grid, tile_size, valid, correlation_ids, confidence_margin)
    else:
        if fixed_offset not in OFFSETS:
            raise ValueError("fixed_offset must lie in the 3x3 search neighborhood")
        requested = OFFSETS.index(fixed_offset)
        fixed = torch.full((batch, tiles), requested, device=q.device, dtype=torch.long)
        choice = torch.where(valid[requested][None], fixed,
                             torch.full_like(fixed, ZERO_OFFSET))
        scores = None

    positions = torch.arange(tiles, device=q.device)[None, :]
    selected_indices = indices[choice, positions]
    selected_counts = counts[choice, positions]
    selected_adjacency = adjacency[choice, positions]
    selected_indices = selected_indices[:, None].expand(-1, heads, -1, -1)
    selected_counts = selected_counts[:, None].expand(-1, heads, -1)
    selected_adjacency = selected_adjacency[:, None].expand(-1, heads, -1, -1)
    block_mask = _block_mask(selected_indices, selected_counts, selected_adjacency,
                             batch, heads, tiles)
    result = _compiled_flex(q.device.type)(
        _pack(q, packed_ids), _pack(k, packed_ids), _pack(v, packed_ids),
        block_mask=block_mask, kernel_options=KERNEL_OPTIONS)
    output = torch.empty(batch, heads, prod(grid), dim, device=q.device, dtype=q.dtype)
    output.index_copy_(
        2, packed_ids.reshape(tiles, BLOCK)[:, :60].reshape(-1),
        result.reshape(batch, heads, tiles, BLOCK, dim)[:, :, :, :60]
        .reshape(batch, heads, prod(grid), dim))
    histogram = torch.bincount(choice.reshape(-1), minlength=len(OFFSETS))
    return output.reshape_as(q), {
        "backend": "motion_tube_flex",
        "choice": choice,
        "scores": scores,
        "offset_histogram": [int(value) for value in histogram.tolist()],
        "candidate_similarity_pairs": int(batch * tiles * len(OFFSETS)),
        "final_qk_pairs": int(selected_counts.sum().item()) * 60 * 60,
        "confidence_margin": confidence_margin,
        "fixed_offset": fixed_offset,
    }


@torch.no_grad()
def motion_expansion_flex_attention(
    q: Tensor, k: Tensor, v: Tensor, features: Tensor, *,
    tile_size: tuple[int, int, int] = TILE_SIZE,
) -> tuple[Tensor, dict]:
    """Choose per head/query among nine motion tubes and two spatial windows."""
    if q.ndim != 6 or q.shape != k.shape or q.shape != v.shape:
        raise ValueError("QKV must share [B,H,T,H,W,D]")
    batch, heads, frames, height, width, dim = q.shape
    grid = (frames, height, width)
    if features.shape[:4] != (batch, *grid) or features.device != q.device:
        raise ValueError("feature shape/device does not match QKV")
    packed_ids, _, _, _, _, _ = _layout(grid, tile_size, (TUBE_WINDOW,), str(q.device))
    (indices, counts, adjacency, union_ids, union_valid,
     membership, tile_grid) = _expansion_geometry(grid, tile_size, str(q.device))
    tiles = prod(tile_grid)
    pooled_q = _pool_tokens_by_tile(q, tile_grid, tile_size)
    pooled_k = _pool_tokens_by_tile(k, tile_grid, tile_size)
    logits = (pooled_q.unsqueeze(-2) * pooled_k[:, :, union_ids]).sum(-1) / dim ** 0.5
    probabilities = logits.masked_fill(~union_valid[None, None], -torch.inf).softmax(-1)
    scores = (probabilities.unsqueeze(2) * membership[None, None]).sum(-1)
    choice = scores.argmax(2)
    positions = torch.arange(tiles, device=q.device)[None, None, :]
    selected_indices = indices[choice, positions]
    selected_counts = counts[choice, positions]
    selected_adjacency = adjacency[choice, positions]
    block_mask = _block_mask(selected_indices, selected_counts, selected_adjacency,
                             batch, heads, tiles)
    result = _compiled_flex(q.device.type)(
        _pack(q, packed_ids), _pack(k, packed_ids), _pack(v, packed_ids),
        block_mask=block_mask, kernel_options=KERNEL_OPTIONS)
    output = torch.empty(batch, heads, prod(grid), dim, device=q.device, dtype=q.dtype)
    output.index_copy_(
        2, packed_ids.reshape(tiles, BLOCK)[:, :60].reshape(-1),
        result.reshape(batch, heads, tiles, BLOCK, dim)[:, :, :, :60]
        .reshape(batch, heads, prod(grid), dim))
    histogram = torch.bincount(choice.reshape(-1), minlength=len(OFFSETS) + 2)
    return output.reshape_as(q), {
        "backend": "motion_expansion_flex",
        "choice": choice,
        "scores": scores,
        "candidate_histogram": [int(value) for value in histogram.tolist()],
        "candidate_qk_pairs": int(batch * heads * tiles * union_ids.shape[-1]),
        "final_qk_pairs": int(selected_counts.sum().item()) * 60 * 60,
    }
