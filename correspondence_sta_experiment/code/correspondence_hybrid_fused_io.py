"""Optional Triton kernels for fused head selection and tile packing."""

from __future__ import annotations

import torch

try:
    import triton
    import triton.language as tl
except ImportError:  # Preserve the portable PyTorch implementation on CPU hosts.
    triton = None
    tl = None


HAS_TRITON = triton is not None

if HAS_TRITON:
    @triton.jit
    def _pack_qkv_kernel(
        q_ptr, k_ptr, v_ptr, packed_ids, source_heads,
        packed_q, packed_k, packed_v,
        length: tl.constexpr, heads: tl.constexpr, dim: tl.constexpr,
        packed_length: tl.constexpr, slots: tl.constexpr,
        total: tl.constexpr, BLOCK: tl.constexpr,
    ):
        offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        mask = offsets < total
        d = offsets % dim
        packed_pos = (offsets // dim) % packed_length
        head_slot = (offsets // (dim * packed_length)) % slots
        batch = offsets // (dim * packed_length * slots)
        token = tl.load(packed_ids + packed_pos, mask=mask, other=0).to(tl.int32)
        source_head = tl.load(source_heads + head_slot, mask=mask,
                              other=0).to(tl.int32)
        source = ((batch * length + token) * heads + source_head) * dim + d
        tl.store(packed_q + offsets, tl.load(q_ptr + source, mask=mask, other=0), mask=mask)
        tl.store(packed_k + offsets, tl.load(k_ptr + source, mask=mask, other=0), mask=mask)
        tl.store(packed_v + offsets, tl.load(v_ptr + source, mask=mask, other=0), mask=mask)

    @triton.jit
    def _scatter_output_kernel(
        packed_output, packed_ids, target_heads, output,
        batch_size: tl.constexpr, length: tl.constexpr, heads: tl.constexpr,
        dim: tl.constexpr, packed_length: tl.constexpr, slots: tl.constexpr,
        local_heads: tl.constexpr, total: tl.constexpr,
        TILE_BLOCK: tl.constexpr, VALID_TOKENS: tl.constexpr, BLOCK: tl.constexpr,
    ):
        offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        packed_pos = (offsets // dim) % packed_length
        local_slot = (offsets // (dim * packed_length)) % local_heads
        batch = offsets // (dim * packed_length * local_heads)
        d = offsets % dim
        mask = (offsets < total) & (packed_pos % TILE_BLOCK < VALID_TOKENS)
        token = tl.load(packed_ids + packed_pos, mask=mask, other=0).to(tl.int32)
        head = tl.load(target_heads + local_slot, mask=mask, other=0).to(tl.int32)
        source = ((batch * slots + local_slot) * packed_length + packed_pos) * dim + d
        target = ((batch * length + token) * heads + head) * dim + d
        value = tl.load(packed_output + source, mask=mask, other=0)
        tl.store(output + target, value, mask=mask)


def fused_pack_qkv(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
                   packed_ids: torch.Tensor, source_heads: torch.Tensor
                   ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Gather selected heads and tile tokens directly into FlexAttention layout."""
    if not HAS_TRITON:
        raise RuntimeError("Triton is unavailable")
    batch, length, heads, dim = q.shape
    slots = source_heads.numel()
    packed_length = packed_ids.numel()
    outputs = tuple(torch.empty((batch, slots, packed_length, dim),
                                device=q.device, dtype=tensor.dtype)
                    for tensor in (q, k, v))
    total = batch * slots * packed_length * dim
    block = 1024
    _pack_qkv_kernel[(triton.cdiv(total, block),)](
        q, k, v, packed_ids, source_heads, *outputs,
        length, heads, dim, packed_length, slots, total, block,
        num_warps=4)
    return outputs


def fused_scatter_output(output: torch.Tensor, packed_output: torch.Tensor,
                         packed_ids: torch.Tensor, target_heads: torch.Tensor,
                         tile_block: int = 64, valid_tokens: int = 60) -> None:
    """Scatter valid packed tokens directly into the public [B,L,H,D] output."""
    if not HAS_TRITON:
        raise RuntimeError("Triton is unavailable")
    batch, length, heads, dim = output.shape
    slots = packed_output.shape[1]
    local_heads = target_heads.numel()
    packed_length = packed_ids.numel()
    total = batch * local_heads * packed_length * dim
    block = 1024
    _scatter_output_kernel[(triton.cdiv(total, block),)](
        packed_output, packed_ids, target_heads, output,
        batch, length, heads, dim, packed_length, slots, local_heads,
        total, tile_block, valid_tokens, block, num_warps=4)
