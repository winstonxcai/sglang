"""Pruned GQA cache rows for Qwen Sparse Attention: store them, and unpack them for attention.

A token's key and value are stored per KV head. Each of these 256-value vectors becomes a
32-byte bitmap of the kept coordinates (bit ``i % 8`` of byte ``i // 8``), then their raw
E4M3 codes in coordinate order. Attention itself is native's, on the unpacked vectors.

Author: Winston Cai.
"""

import torch
import triton
import triton.language as tl

HEAD_DIM = 256
BITMAP_BYTES = HEAD_DIM // 8
# A selection key is a BF16 magnitude (15 bits), then the coordinate (8 bits).
_KEY_BITS = 23


def row_bytes(keep_count: int) -> int:
    """Bytes of one pruned key or value vector."""
    return BITMAP_BYTES + keep_count


@triton.jit
def _store_pruned_rows(
    values,
    codes,
    loc,
    cache,
    rows,
    stride_n,
    stride_h,
    code_stride_n,
    code_stride_h,
    HEADS: tl.constexpr,
    KEEP: tl.constexpr,
    DIM: tl.constexpr,
    KEY_BITS: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)
    head = tl.program_id(1)
    dims = tl.arange(0, DIM)
    row_mask = row < rows
    row = row.to(tl.int64)
    bits = tl.load(
        values + row[:, None] * stride_n + head * stride_h + dims[None, :],
        mask=row_mask[:, None],
        other=0,
    )
    # Unique keys, so exactly KEEP survive; the lowest coordinate wins a tie.
    keys = (bits.to(tl.int32) & 0x7FFF) * DIM + (DIM - 1 - dims[None, :])
    # The KEEP-th largest key, one bit at a time from the top.
    threshold = tl.zeros([BLOCK_N], tl.int32)
    for step in tl.static_range(KEY_BITS):
        candidate = threshold | (1 << (KEY_BITS - 1 - step))
        count = tl.sum((keys >= candidate[:, None]).to(tl.int32), axis=1)
        threshold = tl.where(count >= KEEP, candidate, threshold)
    kept = (keys >= threshold[:, None]).to(tl.int32)
    rank = tl.cumsum(kept, axis=1) - 1

    slot = tl.load(loc + row, mask=row_mask, other=0).to(tl.int64)
    # CUDA-graph padding rows all carry the reserved slot 0. Written at once they would mix two
    # rows' bitmaps, and one with more than KEEP bits makes the reader run into the next vector.
    row_mask = row_mask & (slot != 0)
    base = (slot * HEADS + head) * (DIM // 8 + KEEP)
    code = tl.load(
        codes + row[:, None] * code_stride_n + head * code_stride_h + dims[None, :],
        mask=row_mask[:, None],
        other=0,
    )
    tl.store(
        cache + base[:, None] + DIM // 8 + rank,
        code,
        mask=row_mask[:, None] & (kept != 0),
    )
    grouped = tl.reshape(kept << (dims % 8)[None, :], [BLOCK_N, DIM // 8, 8])
    bitmap = tl.sum(grouped, axis=2).to(tl.uint8)
    tl.store(
        cache + base[:, None] + tl.arange(0, DIM // 8)[None, :],
        bitmap,
        mask=row_mask[:, None],
    )


def store_pruned_rows(
    values: torch.Tensor, loc: torch.Tensor, cache: torch.Tensor
) -> None:
    """Keep the largest magnitudes of BF16 `values` [rows, heads, 256] and write them at `loc`.

    `cache` is [slots, heads, `row_bytes`]. Rows for slot 0, the reserved padding slot, are
    dropped. Codes are native's: a plain cast to E4M3.
    """
    rows, heads, dim = values.shape
    assert values.dtype == torch.bfloat16 and dim == HEAD_DIM
    assert cache.is_contiguous() and cache.shape[1] == heads
    if rows == 0:
        return
    if values.stride(-1) != 1:
        values = values.contiguous()
    codes = values.to(torch.float8_e4m3fn).view(torch.uint8)
    block_n = 16
    _store_pruned_rows[(triton.cdiv(rows, block_n), heads)](
        values.view(torch.int16),
        codes,
        loc,
        cache.view(torch.uint8),
        rows,
        values.stride(0),
        values.stride(1),
        codes.stride(0),
        codes.stride(1),
        HEADS=heads,
        KEEP=cache.shape[2] - BITMAP_BYTES,
        DIM=dim,
        KEY_BITS=_KEY_BITS,
        BLOCK_N=block_n,
        num_warps=8,
    )


@triton.jit
def _unpack_vectors(
    cache,
    base,
    mask,
    KEEP: tl.constexpr,
    WIDTH: tl.constexpr,
    DIM: tl.constexpr,
    ROWS: tl.constexpr,
    dtype: tl.constexpr,
):
    """`dtype` vectors [rows, DIM] of the E4M3 codes that start at byte `base`; zero where pruned.

    Both parts of a vector are loaded whole and the codes are converted before they are spread
    out: one load per kept coordinate made the kernel slower. `WIDTH` is KEEP or the next power of 2.
    """
    BYTES: tl.constexpr = DIM // 8
    dims = tl.arange(0, DIM)
    bitmap = tl.load(
        cache + base[:, None] + tl.arange(0, BYTES)[None, :],
        mask=mask[:, None],
        other=0,
    ).to(tl.int32)
    place = tl.arange(0, WIDTH)
    codes = tl.load(
        cache + base[:, None] + BYTES + place[None, :],
        mask=mask[:, None] & (place < KEEP)[None, :],
        other=0,
    )
    bytes_of_dims = tl.reshape(
        tl.broadcast_to(bitmap[:, :, None], [ROWS, BYTES, 8]), [ROWS, DIM]
    )
    kept = (bytes_of_dims >> (dims % 8)[None, :]) & 1
    # A row that isn't there has no bits, so its ranks are -1.
    rank = tl.maximum(tl.cumsum(kept, axis=1) - 1, 0)
    values = codes.to(tl.float8e4nv, bitcast=True).to(dtype)
    return tl.where(kept != 0, tl.gather(values, rank, 1), tl.zeros([1, 1], dtype))


@triton.jit(do_not_specialize=["cols", "table_stride"])
def _unpack_pruned_rows(
    k,
    v,
    slot_table,
    table_rows,
    indices,
    lengths,
    starts,
    out_k,
    out_v,
    cols,
    table_stride,
    index_stride,
    HEADS: tl.constexpr,
    KEEP: tl.constexpr,
    WIDTH: tl.constexpr,
    DIM: tl.constexpr,
    BLOCK_N: tl.constexpr,
    SELECTED: tl.constexpr,
):
    request = tl.program_id(2)
    head = tl.program_id(1)
    col = tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)
    dims = tl.arange(0, DIM)
    start = tl.load(starts + request).to(tl.int64)
    count = tl.load(starts + request + 1).to(tl.int64) - start
    if tl.program_id(0) * BLOCK_N >= count:
        return
    if SELECTED:
        position = tl.load(
            indices + request.to(tl.int64) * index_stride + col,
            mask=col < cols,
            other=-1,
        )
    else:
        position = col
    in_row = col < count
    valid = in_row & (position >= 0) & (position < tl.load(lengths + request))
    table_row = tl.load(table_rows + request).to(tl.int64)
    slot = tl.load(
        slot_table + table_row * table_stride + position, mask=valid, other=0
    ).to(tl.int64)
    base = (slot * HEADS + head) * (DIM // 8 + KEEP)
    out = ((start + col) * HEADS + head) * DIM
    tl.store(
        out_k + out[:, None] + dims[None, :],
        _unpack_vectors(
            k, base, valid, KEEP, WIDTH, DIM, BLOCK_N, out_k.dtype.element_ty
        ),
        mask=in_row[:, None],
    )
    tl.store(
        out_v + out[:, None] + dims[None, :],
        _unpack_vectors(
            v, base, valid, KEEP, WIDTH, DIM, BLOCK_N, out_v.dtype.element_ty
        ),
        mask=in_row[:, None],
    )


def unpack_pruned_rows(
    k: torch.Tensor,
    v: torch.Tensor,
    slot_table: torch.Tensor,
    table_rows: torch.Tensor,
    lengths: torch.Tensor,
    starts: torch.Tensor,
    out_k: torch.Tensor,
    out_v: torch.Tensor,
    *,
    max_count: int,
    indices: torch.Tensor | None = None,
) -> None:
    """Write request `i`'s tokens to rows `starts[i]:starts[i + 1]` of `out_k` and `out_v`.

    Its tokens are the positions in `indices[i]`, or 0, 1, 2, ... without `indices`. They are
    looked up in row `table_rows[i]` of `slot_table`; those past `lengths[i]` read as zero.
    `max_count` bounds every request's row count. The output is E4M3 or BF16. Nothing is read
    back to the host, so the call can be captured in a CUDA graph.
    """
    heads = k.shape[1]
    assert k.shape == v.shape and k.is_contiguous() and v.is_contiguous()
    assert out_k.is_contiguous() and out_v.is_contiguous()
    assert out_k.shape[1:] == (heads, HEAD_DIM) and out_v.dtype == out_k.dtype
    assert slot_table.stride(-1) == 1
    selected = indices is not None
    if selected:
        assert indices.stride(-1) == 1 and indices.shape[1] == max_count
    requests = table_rows.numel()
    if requests == 0 or max_count == 0:
        return
    block_n, keep = 16, k.shape[2] - BITMAP_BYTES
    # Columns go first: CUDA allows 65,535 blocks in the other two grid dimensions, and a
    # 1,048,576-token context needs 65,536.
    _unpack_pruned_rows[(triton.cdiv(max_count, block_n), heads, requests)](
        k.view(torch.uint8),
        v.view(torch.uint8),
        slot_table,
        table_rows,
        indices if selected else slot_table,
        lengths,
        starts,
        out_k,
        out_v,
        max_count,
        slot_table.stride(0),
        indices.stride(0) if selected else 0,
        HEADS=heads,
        KEEP=keep,
        WIDTH=triton.next_power_of_2(keep),
        DIM=HEAD_DIM,
        BLOCK_N=block_n,
        SELECTED=selected,
        num_warps=4,
    )
