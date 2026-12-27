"""Pruned MLA cache rows: choose the coordinates to keep, store them, and unpack them.

A row is BF16 words: a 512-bit bitmap of the kept coordinates (bit ``i % 16`` of word
``i // 16``), the 64 RoPE values, then the kept latent values in coordinate order.
Values keep their bits, so an unpacked row equals the row that was stored.

Author: Winston Cai.
"""

from typing import Optional

import torch
import triton
import triton.language as tl

LATENT_DIM = 512
ROPE_DIM = 64
BITMAP_WORDS = LATENT_DIM // 16
_BLOCK_N = 8


def row_width(keep_count: int) -> int:
    """BF16 words of one pruned row."""
    return BITMAP_WORDS + ROPE_DIM + keep_count


@triton.jit
def _keep_largest(
    values,
    magnitudes,
    out,
    rows,
    value_stride,
    KEEP: tl.constexpr,
    DIM: tl.constexpr,
    BITS: tl.constexpr,
    OWN_MAGNITUDES: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64) * BLOCK_N + tl.arange(0, BLOCK_N)
    dims = tl.arange(0, DIM)
    mask = (row < rows)[:, None]
    bits = tl.load(
        values + row[:, None] * value_stride + dims[None, :], mask=mask, other=0
    )
    # Non-negative floats order like their bit patterns.
    if OWN_MAGNITUDES:
        keys = bits.to(tl.int32) & 0x7FFF
    else:
        keys = tl.load(
            magnitudes + row[:, None] * DIM + dims[None, :], mask=mask, other=0
        )
    # The KEEP-th largest key, one bit at a time from the top.
    threshold = tl.zeros([BLOCK_N], tl.int32)
    for step in tl.static_range(BITS):
        candidate = threshold | (1 << (BITS - 1 - step))
        count = tl.sum((keys >= candidate[:, None]).to(tl.int32), axis=1)
        threshold = tl.where(count >= KEEP, candidate, threshold)
    above = keys > threshold[:, None]
    tied = (keys == threshold[:, None]).to(tl.int32)
    room = KEEP - tl.sum(above.to(tl.int32), axis=1)
    # The lowest coordinate wins a tie.
    kept = above | ((tied != 0) & (tl.cumsum(tied, axis=1) <= room[:, None]))
    tl.store(
        out + row[:, None] * DIM + dims[None, :],
        tl.where(kept, bits, 0).to(tl.int16),
        mask=mask,
    )


def keep_largest(
    values: torch.Tensor, keep_count: int, magnitudes: Optional[torch.Tensor] = None
) -> torch.Tensor:
    """BF16 `values` [rows, 512] with all but `keep_count` of each row set to zero.

    Keeps the largest `magnitudes` (non-negative FP32 [rows, 512]), or without them the
    largest absolute values.
    """
    rows, dim = values.shape
    assert values.dtype == torch.bfloat16 and dim == LATENT_DIM
    if values.stride(1) != 1:
        values = values.contiguous()
    out = torch.empty((rows, dim), dtype=values.dtype, device=values.device)
    if rows == 0:
        return out
    bits = values.view(torch.int16)
    if magnitudes is not None:
        assert magnitudes.dtype == torch.float32 and magnitudes.shape == values.shape
        magnitudes = magnitudes.contiguous().view(torch.int32)
    _keep_largest[(triton.cdiv(rows, _BLOCK_N),)](
        bits,
        bits if magnitudes is None else magnitudes,
        out.view(torch.int16),
        rows,
        values.stride(0),
        KEEP=keep_count,
        DIM=dim,
        BITS=15 if magnitudes is None else 31,
        OWN_MAGNITUDES=magnitudes is None,
        BLOCK_N=_BLOCK_N,
        num_warps=8,
    )
    return out


@triton.jit
def _store_pruned_rows(
    latent,
    rope,
    loc,
    cache,
    rows,
    latent_stride,
    rope_stride,
    WIDTH: tl.constexpr,
    DIM: tl.constexpr,
    ROPE_DIM: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64) * BLOCK_N + tl.arange(0, BLOCK_N)
    in_range = row < rows
    slot = tl.load(loc + row, mask=in_range, other=0).to(tl.int64)
    # Padding tokens carry the reserved slot 0.
    mask = (in_range & (slot != 0))[:, None]
    base = cache + slot[:, None] * WIDTH

    dims = tl.arange(0, DIM)
    bits = tl.load(
        latent + row[:, None] * latent_stride + dims[None, :], mask=mask, other=0
    )
    kept = ((bits.to(tl.int32) & 0x7FFF) != 0).to(tl.int32)
    rank = tl.cumsum(kept, axis=1) - 1
    # A row with NaNs has more than KEEP nonzeros and must not reach the next row.
    kept = kept * (rank < WIDTH - DIM // 16 - ROPE_DIM).to(tl.int32)
    tl.store(base + DIM // 16 + ROPE_DIM + rank, bits, mask=mask & (kept != 0))
    grouped = tl.reshape(kept << (dims % 16)[None, :], [BLOCK_N, DIM // 16, 16])
    tl.store(
        base + tl.arange(0, DIM // 16)[None, :],
        tl.sum(grouped, axis=2).to(tl.int16),
        mask=mask,
    )

    dims = tl.arange(0, ROPE_DIM)
    rope_bits = tl.load(
        rope + row[:, None] * rope_stride + dims[None, :], mask=mask, other=0
    )
    tl.store(base + DIM // 16 + dims[None, :], rope_bits, mask=mask)


def store_pruned_rows(
    cache: torch.Tensor, loc: torch.Tensor, latent: torch.Tensor, rope: torch.Tensor
) -> None:
    """Write the nonzeros of BF16 `latent` [rows, 1, 512], and `rope`, to slots `loc`.

    `cache` is BF16 [slots, 1, `row_width`]. Its width sets how many nonzeros a row can hold.
    """
    rows = loc.shape[0]
    assert cache.dtype == latent.dtype == rope.dtype == torch.bfloat16
    assert cache.is_contiguous() and loc.is_contiguous()
    assert latent.shape == (rows, 1, LATENT_DIM) and rope.shape == (rows, 1, ROPE_DIM)
    if rows == 0:
        return
    if latent.stride(-1) != 1:
        latent = latent.contiguous()
    if rope.stride(-1) != 1:
        rope = rope.contiguous()
    _store_pruned_rows[(triton.cdiv(rows, _BLOCK_N),)](
        latent.view(torch.int16),
        rope.view(torch.int16),
        loc,
        cache.view(torch.int16),
        rows,
        latent.stride(0),
        rope.stride(0),
        WIDTH=cache.shape[-1],
        DIM=LATENT_DIM,
        ROPE_DIM=ROPE_DIM,
        BLOCK_N=_BLOCK_N,
        num_warps=8,
    )


@triton.jit
def _unpack_pruned_rows(
    cache,
    slots,
    out_rows,
    out,
    rows,
    WIDTH: tl.constexpr,
    DIM: tl.constexpr,
    ROPE_DIM: tl.constexpr,
    SCATTER: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64) * BLOCK_N + tl.arange(0, BLOCK_N)
    in_range = row < rows
    slot = tl.load(slots + row, mask=in_range, other=-1).to(tl.int64)
    mask = (slot >= 0)[:, None]
    base = cache + slot[:, None] * WIDTH
    if SCATTER:
        row = tl.load(out_rows + row, mask=in_range, other=0)
    dst = out + row[:, None] * (DIM + ROPE_DIM)

    dims = tl.arange(0, DIM)
    bitmap = tl.load(base + (dims // 16)[None, :], mask=mask, other=0)
    kept = (bitmap.to(tl.int32) >> (dims % 16)[None, :]) & 1
    rank = tl.cumsum(kept, axis=1) - 1
    bits = tl.load(base + DIM // 16 + ROPE_DIM + rank, mask=mask & (kept != 0), other=0)
    tl.store(dst + dims[None, :], bits, mask=mask)

    dims = tl.arange(0, ROPE_DIM)
    rope_bits = tl.load(base + DIM // 16 + dims[None, :], mask=mask, other=0)
    tl.store(dst + DIM + dims[None, :], rope_bits, mask=mask)


def unpack_pruned_rows(
    cache: torch.Tensor,
    slots: torch.Tensor,
    *,
    num_rows: Optional[int] = None,
    out_rows: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """BF16 [num_rows, 1, 576] with the row of `slots[i]` at `out_rows[i]`, or at `i`.

    Rows that no slot maps to, and those of negative slots, are left uninitialized.
    """
    count = slots.shape[0]
    assert cache.dtype == torch.bfloat16 and cache.is_contiguous()
    assert slots.ndim == 1 and slots.is_contiguous()
    assert (num_rows is None) == (out_rows is None)
    out = torch.empty(
        (count if num_rows is None else num_rows, 1, LATENT_DIM + ROPE_DIM),
        dtype=cache.dtype,
        device=cache.device,
    )
    if count == 0:
        return out
    if out_rows is not None:
        assert out_rows.dtype == torch.int64 and out_rows.shape == slots.shape
        assert out_rows.is_contiguous()
    _unpack_pruned_rows[(triton.cdiv(count, _BLOCK_N),)](
        cache.view(torch.int16),
        slots,
        slots if out_rows is None else out_rows,
        out.view(torch.int16),
        count,
        WIDTH=cache.shape[-1],
        DIM=LATENT_DIM,
        ROPE_DIM=ROPE_DIM,
        SCATTER=out_rows is not None,
        BLOCK_N=_BLOCK_N,
        num_warps=4,
    )
    return out
