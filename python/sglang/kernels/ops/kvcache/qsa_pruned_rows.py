"""Pruned GQA cache rows for Qwen Sparse Attention.

A token's key and value are stored per KV head. The coordinates of each of these 256-value
vectors are dealt into 16 groups of 16: group ``g`` has coordinates ``g, g + 16, g + 32, ...``.
Every group keeps the same number of its values, those of largest magnitude, so a reader knows
where each group's codes start. A row is the groups' 16-bit bitmaps (bit ``j`` is coordinate
``g + 16 * j``), then the kept E4M3 codes, group by group. Attention reads rows in place
(``qsa_pruned_sm90``).

Author: Winston Cai.
"""

import torch
import triton
import triton.language as tl

HEAD_DIM = 256
BITMAP_BYTES = HEAD_DIM // 8
GROUP = tl.constexpr(16)  # coordinates that share one 16-bit bitmap
# A selection key is a BF16 magnitude (15 bits), then the place in the group (4 bits).
_KEY_BITS = 19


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
def deal_into_groups(x, DIM: tl.constexpr, ROWS: tl.constexpr):
    """Vectors [ROWS, DIM] as their groups [ROWS * DIM // GROUP, GROUP]."""
    x = tl.reshape(x, [ROWS, GROUP, DIM // GROUP])
    return tl.reshape(tl.permute(x, (0, 2, 1)), [ROWS * (DIM // GROUP), GROUP])


@triton.jit
def store_vectors(
    cache, base, codes, kept, mask, DIM: tl.constexpr, BLOCK_N: tl.constexpr
):
    """Write each row's bitmap and its kept codes, both in the order given, from byte `base` on."""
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
    # Unique keys, so every group keeps exactly its share; the lowest coordinate wins a tie.
    groups: tl.constexpr = DIM // GROUP
    keys = deal_into_groups(bits.to(tl.int32) & 0x7FFF, DIM, BLOCK_N)
    keys = keys * GROUP + (GROUP - 1 - tl.arange(0, GROUP)[None, :])
    kept = keep_largest(keys, KEEP // groups, KEY_BITS, BLOCK_N * groups)
    kept = tl.reshape(kept, [BLOCK_N, DIM])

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
    code = tl.reshape(deal_into_groups(code, DIM, BLOCK_N), [BLOCK_N, DIM])
    store_vectors(cache, base, code, kept, row_mask, DIM, BLOCK_N)


def store_pruned_rows(
    values: torch.Tensor, loc: torch.Tensor, cache: torch.Tensor
) -> None:
    """Keep each group's largest magnitudes of BF16 `values` [rows, heads, 256] and write them
    at `loc`.

    `cache` is [slots, heads, `row_bytes`]. Rows for slot 0, the reserved padding slot, are
    dropped. Codes are native's: a plain cast to E4M3.
    """
    rows, heads, dim = values.shape
    assert (cache.shape[2] - BITMAP_BYTES) % (dim // GROUP.value) == 0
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
