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


def row_bytes(keep_count: int) -> int:
    """Bytes of one pruned key or value vector."""
    return BITMAP_BYTES + keep_count


@triton.jit
def keep_largest(
    keys, KEEP: tl.constexpr, KEY_BITS: tl.constexpr, BLOCK_N: tl.constexpr
):
    """1 for the KEEP largest of each row's unique non-negative int32 keys, else 0."""
    # The KEEP-th largest key, one bit at a time from the top.
    threshold = tl.zeros([BLOCK_N], tl.int32)
    for step in tl.static_range(KEY_BITS):
        candidate = threshold | (1 << (KEY_BITS - 1 - step))
        count = tl.sum((keys >= candidate[:, None]).to(tl.int32), axis=1)
        threshold = tl.where(count >= KEEP, candidate, threshold)
    return (keys >= threshold[:, None]).to(tl.int32)


@triton.jit
def store_vectors(
    cache, base, codes, kept, mask, DIM: tl.constexpr, BLOCK_N: tl.constexpr
):
    """Write each row's bitmap and its kept codes from byte `base` on."""
    dims = tl.arange(0, DIM)
    rank = tl.cumsum(kept, axis=1) - 1
    tl.store(
        cache + base[:, None] + DIM // 8 + rank,
        codes,
        mask=mask[:, None] & (kept != 0),
    )
    grouped = tl.reshape(kept << (dims % 8)[None, :], [BLOCK_N, DIM // 8, 8])
    bitmap = tl.sum(grouped, axis=2).to(tl.uint8)
    tl.store(
        cache + base[:, None] + tl.arange(0, DIM // 8)[None, :],
        bitmap,
        mask=mask[:, None],
    )


@triton.jit
def e4m3_codes(x):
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
def _store_pruned_rows(
    values,
    codes,
    selection,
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
    )
    # A key is a magnitude, then the coordinate (8 bits): all 15 bits of a BF16 value, or the
    # leading 23 of an FP32 score.
    magnitude_bits: tl.constexpr = 23 if ROTATED else 15
    if ROTATED:
        score = tl.abs(x) * tl.load(selection + head * DIM + dims)[None, :]
        magnitudes = score.to(tl.int32, bitcast=True) >> 8
    else:
        magnitudes = x.to(tl.int32) & 0x7FFF
    # Unique keys, so exactly KEEP survive; the lowest coordinate wins a tie.
    keys = magnitudes * DIM + (DIM - 1 - dims[None, :])
    kept = keep_largest(keys, KEEP, magnitude_bits + 8, BLOCK_N)

    slot = tl.load(loc + row, mask=row_mask, other=0).to(tl.int64)
    # CUDA-graph padding rows all carry the reserved slot 0. Written at once they would mix two
    # rows' bitmaps, and one with more than KEEP bits makes the reader run into the next vector.
    row_mask = row_mask & (slot != 0)
    base = (slot * HEADS + head) * (DIM // 8 + KEEP)
    if ROTATED:
        # What is kept takes on the whole vector's energy, as in training.
        energy = tl.sum(x * x, axis=1)
        kept_energy = tl.sum(tl.where(kept != 0, x * x, 0.0), axis=1)
        code = e4m3_codes(
            x * tl.sqrt((energy + 1e-12) / (kept_energy + 1e-12))[:, None]
        )
    else:
        code = tl.load(
            codes + row[:, None] * code_stride_n + head * code_stride_h + dims[None, :],
            mask=row_mask[:, None],
            other=0,
        )
    store_vectors(cache, base, code, kept, row_mask, DIM, BLOCK_N)


def store_pruned_rows(
    values: torch.Tensor,
    loc: torch.Tensor,
    cache: torch.Tensor,
    *,
    encoder: torch.Tensor | None = None,
    selection: torch.Tensor | None = None,
) -> None:
    """Keep the largest magnitudes of BF16 `values` [rows, heads, 256] and write them at `loc`.

    `cache` is [slots, heads, `row_bytes`]. Rows for slot 0, the reserved padding slot, are
    dropped. Codes are native's: a plain cast to E4M3. With a trained rotation, each head's
    vectors are multiplied by its FP32 `encoder` [heads, 256, 256] first, the largest
    ``|feature| * selection`` [heads, 256] are kept, and they are scaled up to the whole
    vector's energy.
    """
    rows, heads, dim = values.shape
    assert values.dtype == torch.bfloat16 and dim == HEAD_DIM
    assert cache.is_contiguous() and cache.shape[1] == heads
    assert (encoder is None) == (selection is None)
    if rows == 0:
        return
    rotated = encoder is not None
    if rotated:
        assert selection.is_contiguous() and selection.shape == (heads, dim)
        values = (values.float().transpose(0, 1) @ encoder).transpose(0, 1)
        codes = selection  # the kernel rounds the features itself
    else:
        if values.stride(-1) != 1:
            values = values.contiguous()
        codes = values.to(torch.float8_e4m3fn).view(torch.uint8)
    block_n = 16
    _store_pruned_rows[(triton.cdiv(rows, block_n), heads)](
        values if rotated else values.view(torch.int16),
        codes,
        selection if rotated else codes,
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
        ROTATED=rotated,
        BLOCK_N=block_n,
        num_warps=8,
    )


@triton.jit
def unpack_vectors(
    cache, base, mask, KEEP: tl.constexpr, DIM: tl.constexpr, ROWS: tl.constexpr
):
    """E4M3 vectors [ROWS, DIM] that start at byte `base`; zero where pruned."""
    dims = tl.arange(0, DIM)
    # The bitmap is loaded once and spread out, not once per coordinate.
    bitmap = tl.load(
        cache + base[:, None] + tl.arange(0, DIM // 8)[None, :],
        mask=mask[:, None],
        other=0,
    )
    bitmap = tl.reshape(
        tl.broadcast_to(bitmap[:, :, None], [ROWS, DIM // 8, 8]), [ROWS, DIM]
    )
    kept = (bitmap.to(tl.int32) >> (dims % 8)[None, :]) & 1
    rank = tl.cumsum(kept, axis=1) - 1
    codes = tl.load(
        cache + base[:, None] + DIM // 8 + rank,
        mask=mask[:, None] & (kept != 0),
        other=0,
    )
    return codes.to(tl.float8e4nv, bitcast=True)


@triton.jit
def _mark_selected_blocks(
    indices, marks, query_starts, starts, cols, index_stride, WIDTH: tl.constexpr
):
    request = tl.program_id(1)
    row = tl.load(query_starts + request) + tl.program_id(0)
    if row >= tl.load(query_starts + request + 1):
        return
    col = tl.arange(0, WIDTH)
    position = tl.load(
        indices + row.to(tl.int64) * index_stride + col, mask=col < cols, other=-1
    )
    first = tl.load(starts + request) // 4 + request
    tl.store(
        marks + first + position // 4,
        tl.full([WIDTH], 1, tl.uint8),
        mask=position >= 0,
    )


def mark_selected_blocks(
    indices: torch.Tensor,
    query_starts: torch.Tensor,
    starts: torch.Tensor,
    *,
    total: int,
    max_queries: int,
) -> torch.Tensor:
    """Which 4-token blocks of each request's context its queries select, for `unpack_pruned_rows`.

    Rows `query_starts[i]:query_starts[i + 1]` of `indices` are request `i`'s, and hold positions
    or -1. Its blocks start at `starts[i] // 4 + i`. `total` is `starts[-1]`.
    """
    assert indices.stride(-1) == 1
    requests = starts.numel() - 1
    marks = torch.zeros(total // 4 + requests, dtype=torch.uint8, device=indices.device)
    _mark_selected_blocks[(max_queries, requests)](
        indices,
        marks,
        query_starts,
        starts,
        indices.shape[1],
        indices.stride(0),
        WIDTH=triton.next_power_of_2(indices.shape[1]),
        num_warps=4,
    )
    return marks


@triton.jit(do_not_specialize=["cols", "table_stride"])
def _unpack_pruned_rows(
    k,
    v,
    slot_table,
    table_rows,
    indices,
    marks,
    lengths,
    starts,
    out_k,
    out_v,
    cols,
    table_stride,
    index_stride,
    HEADS: tl.constexpr,
    KEEP: tl.constexpr,
    DIM: tl.constexpr,
    BLOCK_N: tl.constexpr,
    SELECTED: tl.constexpr,
    MARKED: tl.constexpr,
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
    if MARKED:
        mark = marks + start // 4 + request + col // 4
        in_row = in_row & (tl.load(mark, mask=in_row, other=0) != 0)
        if tl.max(in_row.to(tl.int32)) == 0:
            return
        valid = valid & in_row
    table_row = tl.load(table_rows + request).to(tl.int64)
    slot = tl.load(
        slot_table + table_row * table_stride + position, mask=valid, other=0
    ).to(tl.int64)
    base = (slot * HEADS + head) * (DIM // 8 + KEEP)
    out = ((start + col) * HEADS + head) * DIM
    tl.store(
        out_k + out[:, None] + dims[None, :],
        unpack_vectors(k, base, valid, KEEP, DIM, BLOCK_N).to(out_k.dtype.element_ty),
        mask=in_row[:, None],
    )
    tl.store(
        out_v + out[:, None] + dims[None, :],
        unpack_vectors(v, base, valid, KEEP, DIM, BLOCK_N).to(out_v.dtype.element_ty),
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
    marks: torch.Tensor | None = None,
) -> None:
    """Write request `i`'s tokens to rows `starts[i]:starts[i + 1]` of `out_k` and `out_v`.

    Its tokens are the positions in `indices[i]`, or 0, 1, 2, ... without `indices`. They are
    looked up in row `table_rows[i]` of `slot_table`; those past `lengths[i]` read as zero.
    With `marks` from `mark_selected_blocks`, rows of the other blocks are left as they are.
    `max_count` bounds every request's row count. The output is E4M3 or BF16. Nothing is read
    back to the host, so the call can be captured in a CUDA graph.
    """
    heads = k.shape[1]
    assert k.shape == v.shape and k.is_contiguous() and v.is_contiguous()
    assert out_k.is_contiguous() and out_v.is_contiguous()
    assert out_k.shape[1:] == (heads, HEAD_DIM) and out_v.dtype == out_k.dtype
    assert slot_table.stride(-1) == 1
    selected, marked = indices is not None, marks is not None
    assert not (selected and marked)
    if selected:
        assert indices.stride(-1) == 1 and indices.shape[1] == max_count
    requests = table_rows.numel()
    if requests == 0 or max_count == 0:
        return
    block_n = 8
    # Columns go first: CUDA allows 65,535 blocks in the other two grid dimensions, and a
    # 1,048,576-token context needs 131,072.
    _unpack_pruned_rows[(triton.cdiv(max_count, block_n), heads, requests)](
        k.view(torch.uint8),
        v.view(torch.uint8),
        slot_table,
        table_rows,
        indices if selected else slot_table,
        marks if marked else slot_table,
        lengths,
        starts,
        out_k,
        out_v,
        max_count,
        slot_table.stride(0),
        indices.stride(0) if selected else 0,
        HEADS=heads,
        KEEP=k.shape[2] - BITMAP_BYTES,
        DIM=HEAD_DIM,
        BLOCK_N=block_n,
        SELECTED=selected,
        MARKED=marked,
        num_warps=2,
    )
