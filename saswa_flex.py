"""Whole-layer block-sparse FlexAttention for Wan SASWA tile geometry.

Each 60-token video tile occupies one 64-token attention block. Four padded
key positions are masked, and all query tiles run in one FlexAttention call.
This is an optional experimental backend; benchmark after compilation.
"""

from __future__ import annotations

from functools import lru_cache
from math import prod, sqrt
import inspect

def _bootstrap_blackwell_triton() -> None:
    """Make Triton launcher APIs visible before PyTorch imports Inductor."""
    try:
        import triton
        import triton.compiler.compiler as compiler
        if not hasattr(compiler, "triton_key"):
            from triton.runtime.cache import triton_key
            compiler.triton_key = triton_key
        compiled_kernel = compiler.CompiledKernel
        for name in ("launch_enter_hook", "launch_exit_hook", "launch_metadata"):
            if not hasattr(compiled_kernel, name):
                setattr(compiled_kernel, name, None)
    except (ImportError, AttributeError):
        pass


_bootstrap_blackwell_triton()

import torch
from torch import Tensor
from torch.nn.attention.flex_attention import BlockMask, flex_attention

from saswa import SASWAConfig, StageConfig, _pool_tokens_by_tile, _window_tile_ids
from saswa_grouped import _geometry


BLOCK = 64
KERNEL_OPTIONS = {"BLOCK_M": BLOCK, "BLOCK_N": BLOCK}
# ``compute_q_blocks`` was accepted by the PyTorch 2.13 API used for the
# original A800 experiments, but was removed from newer FlexAttention builds
# (including PyTorch 2.7).  Detect it once at import time so mask construction
# remains compatible without paying an exception cost on every attention call.
_HAS_COMPUTE_Q_BLOCKS = (
    "compute_q_blocks" in inspect.signature(BlockMask.from_kv_blocks).parameters
)
# Newer Inductor versions validate sparse block sizes against an internal
# autotune configuration and reject the explicit 64x64 override used by the
# PyTorch 2.13 path.  Leaving options empty selects the supported native
# configurations while retaining the explicit override on the old API.
if not _HAS_COMPUTE_Q_BLOCKS:
    # PyTorch 2.7's default config is 128x64, which is incompatible with our
    # 64-token sparse blocks.  The compiler only considers a compatible 64x64
    # candidate when max-autotune is enabled (the explicit options alone do
    # not affect its divisibility guard).
    KERNEL_OPTIONS = {"BLOCK_M": BLOCK, "BLOCK_N": BLOCK}


def _from_kv_blocks(counts: Tensor, indices: Tensor, *, block: int,
                    tiles: int, mask_mod, seq_lengths) -> BlockMask:
    """Create a block mask across the PyTorch 2.13/2.7 API split.

    The old API accepted compact ``[query_block, max_keys]`` rows while
    skipping construction of the inverse query map when
    ``compute_q_blocks=False``.  Newer PyTorch releases always build that
    inverse map and interpret the last dimension as the complete key-block
    axis.  Padding the compact rows with ignored entries preserves the exact
    mask semantics and lets the new API build its required inverse map.
    """
    kwargs = dict(BLOCK_SIZE=(block, block), mask_mod=mask_mod,
                  seq_lengths=seq_lengths)
    if _HAS_COMPUTE_Q_BLOCKS:
        kwargs["compute_q_blocks"] = False
    elif indices.shape[-1] < tiles:
        indices = torch.nn.functional.pad(
            indices, (0, tiles - indices.shape[-1]), value=0)
    return BlockMask.from_kv_blocks(counts, indices, **kwargs)


@lru_cache(maxsize=24)
def _layout(grid: tuple[int, int, int], tile: tuple[int, int, int],
            windows: tuple[tuple[int, int, int], ...], device_name: str):
    if prod(tile) != 60:
        raise ValueError("Flex backend currently requires 60-token tiles")
    tile_grid = tuple(n // size for n, size in zip(grid, tile))
    device = torch.device(device_name)
    token_grid = torch.arange(prod(grid)).reshape(grid)
    centers = [(t, h, w) for t in range(tile_grid[0])
               for h in range(tile_grid[1]) for w in range(tile_grid[2])]
    tile_tokens = []
    for t, h, w in centers:
        tile_tokens.append(token_grid[
            t * tile[0]:(t + 1) * tile[0],
            h * tile[1]:(h + 1) * tile[1],
            w * tile[2]:(w + 1) * tile[2]].reshape(-1))
    packed = torch.stack([torch.cat((ids, ids.new_zeros(BLOCK - 60)))
                          for ids in tile_tokens]).reshape(-1).to(device)
    choices = [[_window_tile_ids(center, window, tile_grid)
                for center in centers] for window in windows]
    max_keys = max(len(keys) for variant in choices for keys in variant)
    indices = torch.zeros(len(windows), len(centers), max_keys,
                          dtype=torch.int32)
    counts = torch.zeros(len(windows), len(centers), dtype=torch.int32)
    adjacency = torch.zeros(len(windows), len(centers), len(centers),
                            dtype=torch.bool)
    for direction, variant in enumerate(choices):
        for query_tile, keys in enumerate(variant):
            indices[direction, query_tile, :len(keys)] = torch.tensor(keys,
                                                                       dtype=torch.int32)
            counts[direction, query_tile] = len(keys)
            adjacency[direction, query_tile, keys] = True
    return (packed, indices.to(device), counts.to(device), adjacency.to(device),
            tile_grid, tuple(int(counts[direction].sum())
                             for direction in range(len(windows))))


def _pack(x: Tensor, packed_ids: Tensor) -> Tensor:
    batch, heads, frames, height, width, dim = x.shape
    return x.reshape(batch, heads, frames * height * width, dim).index_select(
        2, packed_ids).contiguous()


def _block_mask(indices: Tensor, counts: Tensor, adjacency: Tensor,
                batch: int, heads: int, tiles: int) -> BlockMask:
    indices = indices.expand(batch, heads, -1, -1).contiguous()
    counts = counts.expand(batch, heads, -1).contiguous()
    adjacency = adjacency.expand(batch, heads, -1, -1)

    def mask_mod(b: Tensor, h: Tensor, query: Tensor, key: Tensor) -> Tensor:
        return adjacency[b, h, query // BLOCK, key // BLOCK] & (key % BLOCK < 60)

    return _from_kv_blocks(
        counts, indices, block=BLOCK, tiles=tiles, mask_mod=mask_mod,
        seq_lengths=(tiles * BLOCK, tiles * BLOCK))


def _prepare_blackwell_triton_compat() -> None:
    """Bridge the small Triton 3.5/PyTorch 2.7 API gap on SM 12.x.

    RTX PRO 6000 (compute capability 12.0) needs Triton >= 3.5 for
    ``TritonGPUAccelerateMatmul``.  PyTorch 2.7 asks Triton for
    ``compiler.triton_key`` and three launcher hook attributes that were moved
    in Triton 3.5.  The compatibility aliases are harmless on Triton 3.3 and
    let the same project code run in the dedicated Blackwell environment.
    """
    try:
        import triton
        import triton.compiler.compiler as compiler
        if not hasattr(compiler, "triton_key"):
            from triton.runtime.cache import triton_key
            compiler.triton_key = triton_key
        compiled_kernel = compiler.CompiledKernel
        for name in ("launch_enter_hook", "launch_exit_hook", "launch_metadata"):
            if not hasattr(compiled_kernel, name):
                setattr(compiled_kernel, name, None)

        # Triton 3.3 is the native UniVTAC combination and needs none of the
        # Blackwell compatibility changes below.  Returning here keeps that
        # environment's original AttrsDescriptor path untouched.
        version = tuple(int(part) for part in triton.__version__.split(".")[:2])
        if version < (3, 5):
            return

        # PyTorch 2.7 caches the generated Triton import preamble.  In the
        # usual STA import order this cache can be populated while importing
        # ``torch`` (before the compatibility bootstrap above installs the
        # Triton 3.5 key alias).  Invalidate both import-generation caches so
        # every future launcher uses the raw dict representation.
        try:
            import torch._inductor.codegen.triton as triton_codegen
            for name in ("gen_attr_descriptor_import",
                         "gen_common_triton_imports"):
                function = getattr(triton_codegen, name, None)
                cache_clear = getattr(function, "cache_clear", None)
                if cache_clear is not None:
                    cache_clear()
        except (ImportError, AttributeError):
            pass

        # ``import torch`` probes Triton before the alias above exists and
        # caches a false result in ``torch.utils._triton``.  The production
        # correspondence path imports torch first, so clear those probes as
        # well; otherwise Inductor raises ``TritonMissing`` even though
        # Triton 3.5.1 is installed and can compile on SM 12.0.
        try:
            from torch.utils import _triton as torch_triton
            for name in ("has_triton_package", "has_triton", "triton_backend",
                         "triton_hash_with_backend"):
                function = getattr(torch_triton, name, None)
                cache_clear = getattr(function, "cache_clear", None)
                if cache_clear is not None:
                    cache_clear()
            # torch._dynamo imports Triton conditionally during ``import
            # torch``.  Since that probe ran before our alias was installed,
            # its metrics hook has no module-global ``triton`` name.  Restore
            # it when re-enabling the now-valid Triton probe.
            import torch._dynamo.utils as dynamo_utils
            import triton
            dynamo_utils.triton = triton

            # If this module was imported after ``torch`` without the
            # project ``sitecustomize`` (for example from an interactive
            # notebook), Inductor's hints module may already contain its
            # no-Triton namedtuple fallback.  Replace that fallback with the
            # Triton-3.5 raw mapping representation used by PyTorch 2.7.
            def attrs_descriptor_wrapper(divisible_by_16=(), equal_to_1=()):
                return {
                    (index,): [["tt.divisibility", 16]]
                    for index in divisible_by_16
                }

            import torch._inductor.runtime.hints as hints
            hints.AttrsDescriptorWrapper = attrs_descriptor_wrapper
            try:
                import torch._inductor.codegen.triton_utils as triton_utils
                triton_utils.AttrsDescriptorWrapper = attrs_descriptor_wrapper
            except (ImportError, AttributeError):
                pass
            try:
                import torch._inductor.utils as inductor_utils
                version_probe = getattr(
                    inductor_utils, "get_triton_attrs_descriptor_version", None)
                cache_clear = getattr(version_probe, "cache_clear", None)
                if cache_clear is not None:
                    cache_clear()
            except (ImportError, AttributeError):
                pass
        except (ImportError, AttributeError):
            pass
    except (ImportError, AttributeError) as error:
        # Keep the original compiler error on unsupported environments, but
        # make the required fix immediately actionable for Blackwell users.
        if torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 12:
            raise RuntimeError(
                "Blackwell requires Triton >= 3.5.1; install the STA-Blackwell "
                "environment described in REPRODUCE.md") from error


@lru_cache(maxsize=2)
def _compiled_flex(device_type: str):
    # PyTorch 2.13's FlexAttention BlockMask lowering is stable with the
    # default compile mode used by the validated A800 path. Its max-autotune
    # mode currently rejects some valid small BlockMasks during compilation.
    if device_type != "cuda":
        return flex_attention
    _prepare_blackwell_triton_compat()
    if not _HAS_COMPUTE_Q_BLOCKS:
        import torch._inductor.config as inductor_config
        inductor_config.max_autotune = True
    return torch.compile(flex_attention)


@lru_cache(maxsize=12)
def _fixed_mask(grid: tuple[int, int, int], tile: tuple[int, int, int],
                window: tuple[int, int, int], device_name: str,
                batch: int, heads: int) -> BlockMask:
    _, indices, counts, adjacency, tile_grid, _ = _layout(
        grid, tile, (window,), device_name)
    return _block_mask(indices[0], counts[0], adjacency[0],
                       batch, heads, prod(tile_grid))


@torch.no_grad()
def fixed_flex_attention(q: Tensor, k: Tensor, v: Tensor,
                         tile_size: tuple[int, int, int],
                         window: tuple[int, int, int]) -> tuple[Tensor, int]:
    if q.ndim != 6 or q.shape != k.shape or q.shape != v.shape:
        raise ValueError("QKV must share [B,H,T,H,W,D]")
    batch, heads, frames, height, width, dim = q.shape
    grid = frames, height, width
    if any(n % t for n, t in zip(grid, tile_size)):
        raise ValueError("token grid must divide into tiles")
    packed_ids, key_ids, key_counts, _, tile_grid, pair_counts = _layout(
        grid, tile_size, (window,), str(q.device))
    if any(w > g for w, g in zip(window, tile_grid)):
        raise ValueError("window exceeds tile grid")
    tiles = prod(tile_grid)
    block_mask = _fixed_mask(grid, tile_size, window, str(q.device), batch, heads)
    result = _compiled_flex(q.device.type)(_pack(q, packed_ids), _pack(k, packed_ids),
                              _pack(v, packed_ids), block_mask=block_mask,
                              kernel_options=KERNEL_OPTIONS)
    output = torch.empty(batch, heads, prod(grid), dim, device=q.device, dtype=q.dtype)
    output.index_copy_(2, packed_ids.reshape(tiles, BLOCK)[:, :60].reshape(-1),
                       result.reshape(batch, heads, tiles, BLOCK, dim)[:, :, :, :60]
                       .reshape(batch, heads, prod(grid), dim))
    pairs = pair_counts[0] * batch * heads * 60 * 60
    return output.reshape_as(q), pairs


@torch.no_grad()
def saswa_flex_attention(q: Tensor, k: Tensor, v: Tensor, features: Tensor,
                         config: SASWAConfig, step: int, total_steps: int
                         ) -> tuple[Tensor, dict]:
    if q.ndim != 6 or q.shape != k.shape or q.shape != v.shape:
        raise ValueError("QKV must share [B,H,T,H,W,D]")
    batch, heads, frames, height, width, dim = q.shape
    grid = frames, height, width
    if features.shape[:4] != (batch, *grid) or features.device != q.device:
        raise ValueError("feature shape/device does not match QKV")
    if any(n % t for n, t in zip(grid, config.tile_size)):
        raise ValueError("token grid must divide into tiles")
    if not 0 <= step < total_steps:
        raise ValueError("invalid step")
    stage_id = min(step * len(config.stages) // total_steps, len(config.stages) - 1)
    stage: StageConfig = config.stages[stage_id]
    if (config.routing_mode != "pooled" or stage.expand_fraction != 1.0
            or stage.threshold != 0.0):
        raise ValueError("Flex backend supports pooled routing, rho=1, threshold=0")
    packed_ids, key_ids, key_counts, adjacency, tile_grid, _ = _layout(
        grid, config.tile_size, stage.windows, str(q.device))
    if any(any(w > g for w, g in zip(window, tile_grid))
           for window in stage.windows):
        raise ValueError("window exceeds tile grid")
    tiles = prod(tile_grid)
    pooled_q = _pool_tokens_by_tile(q, tile_grid, config.tile_size)
    pooled_k = _pool_tokens_by_tile(k, tile_grid, config.tile_size)
    # Cached geometry is built once; routing and selected block indices remain
    # on the GPU during each attention call.
    _, _, union_ids, valid, gains, union_count = _geometry(
        grid, config.tile_size, stage, str(q.device))
    logits = (pooled_q.unsqueeze(-2) * pooled_k[:, :, union_ids]).sum(-1) / sqrt(dim)
    probabilities = logits.masked_fill(~valid[None, None], -torch.inf).softmax(-1)
    scores = (probabilities.unsqueeze(-2) * gains[None, None]).sum(-1)
    best_gain, direction = scores.max(-1)
    chosen = torch.where(best_gain > 0, direction + 1, 0)
    tile_positions = torch.arange(tiles, device=q.device)[None, None, :]
    selected_ids = key_ids[chosen.long(), tile_positions]
    selected_counts = key_counts[chosen.long(), tile_positions]
    selected_adjacency = adjacency[chosen.long(), tile_positions]
    block_mask = _block_mask(selected_ids, selected_counts, selected_adjacency,
                             batch, heads, tiles)
    result = _compiled_flex(q.device.type)(_pack(q, packed_ids), _pack(k, packed_ids),
                              _pack(v, packed_ids), block_mask=block_mask,
                              kernel_options=KERNEL_OPTIONS)
    output = torch.empty(batch, heads, prod(grid), dim, device=q.device, dtype=q.dtype)
    output.index_copy_(2, packed_ids.reshape(tiles, BLOCK)[:, :60].reshape(-1),
                       result.reshape(batch, heads, tiles, BLOCK, dim)[:, :, :, :60]
                       .reshape(batch, heads, prod(grid), dim))
    final_pairs = selected_counts.sum() * (60 * 60)
    return output.reshape_as(q), {
        "stage": stage_id, "routing_mode": "pooled", "chosen": chosen,
        "scores": scores, "candidate_qk_pairs": union_count * batch * heads,
        "final_qk_pairs": final_pairs, "backend": "flex_blocks"}
