"""Pruned full-attention cache rows of Inkling 2: store them, and unpack pages for prefill.

A token's key and value are stored per KV head. Each of these 128-value vectors becomes a
16-byte bitmap and its kept E4M3 codes, in the layout of ``qsa_pruned_rows``. Decode reads the
vectors in place (``inkling2_decode_attention_sm90``).

Author: Winston Cai.
"""

import torch
import triton
import triton.language as tl

from sglang.kernels.ops.kvcache.qsa_pruned_rows import (
    keep_largest,
    store_vectors,
    unpack_vectors,
)

HEAD_DIM = 128
BITMAP_BYTES = HEAD_DIM // 8


def vector_bytes(keep_count: int) -> int:
    """Bytes of one pruned key or value vector."""
    return BITMAP_BYTES + keep_count


@triton.jit
def _e4m3_codes(x):
    """E4M3 bytes of finite FP32 `x`, rounded to nearest even and saturated."""
    bits = x.to(tl.int32, bitcast=True)
    magnitude = bits & 0x7FFFFFFF
    # Three mantissa bits stay; the exponent bias goes from 127 to 7.
    normal = (magnitude + 0x7FFFF + ((magnitude >> 20) & 1)) >> 20
    normal = tl.minimum(normal - (120 << 3), 0x7E)
    # Below 2 ** -6 codes count steps of 2 ** -9; adding 2 ** 23 rounds to an integer.
    steps = magnitude.to(tl.float32, bitcast=True) * 512.0 + 8388608.0
    subnormal = steps.to(tl.int32, bitcast=True) & 0xF
    code = tl.where(magnitude < 0x3C800000, subnormal, normal)
    return (code | ((bits >> 24) & 0x80)).to(tl.uint8)


@triton.jit
def _store_pruned_vectors(
    values,
    selection,
    loc,
    cache,
    rows,
    stride_n,
    stride_h,
    HEADS: tl.constexpr,
    KEEP: tl.constexpr,
    DIM: tl.constexpr,
    ROTATED: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)
    head = tl.program_id(1)
    dims = tl.arange(0, DIM)
    row_mask = row < rows
    row = row.to(tl.int64)
    x = tl.load(
        values + row[:, None] * stride_n + head * stride_h + dims[None, :],
        mask=row_mask[:, None],
        other=0,
    ).to(tl.float32)
    score = tl.abs(x)
    # A key is the score's leading bits, then the coordinate (7 bits): 15 bits hold a BF16
    # magnitude exactly, 24 keep 16 bits of an FP32 mantissa.
    score_bits: tl.constexpr = 24 if ROTATED else 15
    if ROTATED:
        score = score * tl.load(selection + head * DIM + dims)[None, :]
    keys = score.to(tl.int32, bitcast=True) >> (31 - score_bits)
    # Unique keys, so exactly KEEP survive; the lowest coordinate wins a tie.
    keys = keys * DIM + (DIM - 1 - dims[None, :])
    kept = keep_largest(keys, KEEP, score_bits + 7, BLOCK_N)
    if ROTATED:
        # What is kept takes on the whole vector's energy, as in training.
        energy = tl.sum(x * x, axis=1)
        kept_energy = tl.sum(tl.where(kept != 0, x * x, 0.0), axis=1)
        x = x * tl.sqrt((energy + 1e-12) / (kept_energy + 1e-12))[:, None]

    slot = tl.load(loc + row, mask=row_mask, other=0).to(tl.int64)
    # Slot 0 pads several rows of a batch at once, so no row may write it.
    row_mask = row_mask & (slot != 0)
    base = (slot * HEADS + head) * (DIM // 8 + KEEP)
    store_vectors(cache, base, _e4m3_codes(x), kept, row_mask, DIM, BLOCK_N)


def store_pruned_vectors(
    values: torch.Tensor,
    loc: torch.Tensor,
    cache: torch.Tensor,
    *,
    encoder: torch.Tensor | None = None,
    selection: torch.Tensor | None = None,
) -> None:
    """Keep the largest magnitudes of BF16 `values` [rows, heads, 128] and write them at `loc`.

    `cache` is [slots, heads, `vector_bytes`]. With a trained rotation, each head's vectors are
    multiplied by its FP32 `encoder` [heads, 128, 128] first, the largest
    ``|feature| * selection`` [heads, 128] are kept, and they are scaled up to the whole
    vector's energy.
    """
    rows, heads, dim = values.shape
    assert values.dtype == torch.bfloat16 and dim == HEAD_DIM
    assert cache.is_contiguous() and cache.shape[1] == heads
    assert (encoder is None) == (selection is None)
    if rows == 0:
        return
    if encoder is not None:
        assert selection.is_contiguous() and selection.shape == (heads, dim)
        values = (values.float().transpose(0, 1) @ encoder).transpose(0, 1)
    elif values.stride(-1) != 1:
        values = values.contiguous()
    block_n = 16
    _store_pruned_vectors[(triton.cdiv(rows, block_n), heads)](
        values,
        values if selection is None else selection,
        loc,
        cache.view(torch.uint8),
        rows,
        values.stride(0),
        values.stride(1),
        HEADS=heads,
        KEEP=cache.shape[2] - BITMAP_BYTES,
        DIM=dim,
        ROTATED=encoder is not None,
        BLOCK_N=block_n,
        num_warps=4,
    )


@triton.jit
def _unpack_pruned_pages(
    k,
    v,
    out_k,
    out_v,
    page_table,
    lengths,
    table_stride,
    HEADS: tl.constexpr,
    KEEP: tl.constexpr,
    DIM: tl.constexpr,
    PAGE: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    request = tl.program_id(0) // HEADS
    head = tl.program_id(0) % HEADS
    pages = tl.cdiv(tl.load(lengths + request), PAGE)
    dims = tl.arange(0, DIM)
    every_row = tl.arange(0, BLOCK_N) >= 0
    for index in range(tl.program_id(1), pages, tl.num_programs(1)):
        page = tl.load(page_table + request.to(tl.int64) * table_stride + index)
        for block in tl.static_range(PAGE // BLOCK_N):
            slot = page.to(tl.int64) * PAGE + block * BLOCK_N + tl.arange(0, BLOCK_N)
            vector = slot * HEADS + head
            base = vector * (DIM // 8 + KEEP)
            out = vector[:, None] * DIM + dims[None, :]
            x = unpack_vectors(k, base, every_row, KEEP, DIM)
            tl.store(out_k + out, x.to(tl.float32).to(tl.bfloat16))
            x = unpack_vectors(v, base, every_row, KEEP, DIM)
            tl.store(out_v + out, x.to(tl.float32).to(tl.bfloat16))


def unpack_pruned_pages(
    k: torch.Tensor,
    v: torch.Tensor,
    out_k: torch.Tensor,
    out_v: torch.Tensor,
    page_table: torch.Tensor,
    lengths: torch.Tensor,
    *,
    page_size: int,
) -> None:
    """Unpack every page that paged attention reads into the same slots of `out_k` and `out_v`.

    `k` and `v` are [slots, heads, `vector_bytes`], the BF16 outputs [slots, heads, 128].
    Request `i` reads the first `lengths[i]` tokens of the pages in `page_table[i]`; its last
    page is unpacked whole. The grid depends only on shapes, so CUDA graphs can capture it.
    """
    slots, heads, _ = k.shape
    assert k.shape == v.shape and k.is_contiguous() and v.is_contiguous()
    for out in (out_k, out_v):
        assert out.dtype == torch.bfloat16 and out.is_contiguous()
        assert out.shape == (slots, heads, HEAD_DIM)
    requests = lengths.shape[0]
    if requests == 0:
        return
    sms = 1
    if k.is_cuda:
        sms = torch.cuda.get_device_properties(k.device).multi_processor_count
    # As in native's MXFP8 dequantizer: up to four programs per SM share the pages.
    programs = triton.cdiv(4 * sms, requests * heads)
    programs = max(1, min(page_table.shape[1], programs))
    _unpack_pruned_pages[(requests * heads, programs)](
        k.view(torch.uint8),
        v.view(torch.uint8),
        out_k,
        out_v,
        page_table,
        lengths,
        page_table.stride(0),
        HEADS=heads,
        KEEP=k.shape[2] - BITMAP_BYTES,
        DIM=HEAD_DIM,
        PAGE=page_size,
        BLOCK_N=32,
        num_warps=4,
    )
