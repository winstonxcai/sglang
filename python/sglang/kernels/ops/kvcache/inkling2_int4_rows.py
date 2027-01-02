"""4-bit full-attention cache rows of Inkling 2: store them, and unpack pages for prefill.

A token's key and value are stored per KV head. Each of these 128-value vectors is rotated by
a fixed orthogonal matrix (random signs, then Walsh-Hadamard), so that no coordinate stands
out, and becomes 128 integers ``c`` of 4 bits with one BF16 scale: ``(c - 7.5) * scale``.

Byte b of int32 j of a vector holds the codes of coordinates 8 j + b and, in its upper half,
8 j + 4 + b. A page holds the vectors of its first head and then their scales, then those of the
next head, so whole pages can be copied like native's and single slots can't. Decode reads
the vectors in place (``inkling2_int4_decode_sm90``).

Author: Winston Cai.
"""

import functools

import torch
import triton
import triton.language as tl

HEAD_DIM = 128
PAGE_SIZE = 128
CODE_BYTES = HEAD_DIM // 2
VECTOR_BYTES = CODE_BYTES + 2  # with the scale
# Bit i % 32 of word i // 32 is set where the rotation flips coordinate i: a random draw.
SIGNS = (0xA197D809, 0xA6850592, 0xB205A73E, 0x20AFA769)
# The step between codes, in root mean squares of the vector, that rounds normally distributed
# values with the least error.
STEP = 0.335


@functools.lru_cache(maxsize=1)
def rotation() -> torch.Tensor:
    """R [128, 128] in FP32: ``stored = vector @ R`` and ``vector = stored @ R.T``."""
    hadamard = torch.ones(1, 1)
    while len(hadamard) < HEAD_DIM:
        top = torch.cat([hadamard, hadamard], 1)
        hadamard = torch.cat([top, torch.cat([hadamard, -hadamard], 1)])
    flips = [SIGNS[i // 32] >> (i % 32) & 1 for i in range(HEAD_DIM)]
    signs = 1.0 - 2.0 * torch.tensor(flips, dtype=torch.float32)
    return signs[:, None] * hadamard / HEAD_DIM**0.5


@triton.jit
def _rotate(
    x,
    S0: tl.constexpr,
    S1: tl.constexpr,
    S2: tl.constexpr,
    S3: tl.constexpr,
    DIM: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """FP32 `x` [BLOCK_N, DIM] @ R."""
    dims = tl.arange(0, DIM)
    word = tl.where(
        dims < 64, tl.where(dims < 32, S0, S1), tl.where(dims < 96, S2, S3)
    ).to(tl.int32)
    flipped = (word >> (dims % 32)) & 1
    x = tl.where(flipped[None, :] != 0, -x, x)
    # Each round adds and subtracts neighbours and makes their bit the highest one, so that
    # after all seven every bit had its turn and is back in its place.
    for _ in tl.static_range(7):
        low, high = tl.split(tl.reshape(x, [BLOCK_N, DIM // 2, 2]))
        mixed = tl.permute(tl.join(low + high, low - high), (0, 2, 1))
        x = tl.reshape(mixed, [BLOCK_N, DIM])
    return x * 0.08838834764831845  # 1 / sqrt(128)


@triton.jit
def _store_int4_vectors(
    values,
    loc,
    cache,
    scales,
    rows,
    stride_n,
    stride_h,
    HEADS: tl.constexpr,
    S0: tl.constexpr,
    S1: tl.constexpr,
    S2: tl.constexpr,
    S3: tl.constexpr,
    STEP: tl.constexpr,
    DIM: tl.constexpr,
    PAGE: tl.constexpr,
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
    slot = tl.load(loc + row, mask=row_mask, other=0).to(tl.int64)
    # Slot 0 pads several rows of a batch at once, so no row may write it.
    row_mask = row_mask & (slot != 0)

    x = _rotate(x, S0, S1, S2, S3, DIM, BLOCK_N)
    scale = tl.sqrt(tl.sum(x * x, axis=1) / DIM) * STEP
    scale = tl.maximum(scale, 1e-30).to(tl.bfloat16)
    steps = x / scale.to(tl.float32)[:, None] + 8.0
    # Clamped first, so that truncation is the floor.
    codes = tl.minimum(tl.maximum(steps, 0.0), 15.0).to(tl.int32)
    byte = tl.arange(0, 8)
    shift = byte % 4 * 8 + byte // 4 * 4
    words = tl.sum(tl.reshape(codes, [BLOCK_N, DIM // 8, 8]) << shift[None, None, :], 2)

    block = slot // PAGE * HEADS + head
    at = block * (PAGE * (DIM // 2 + 2) // 4) + slot % PAGE * (DIM // 8)
    group = tl.arange(0, DIM // 8)
    tl.store(cache + at[:, None] + group[None, :], words, mask=row_mask[:, None])
    at = block * (PAGE * (DIM // 4 + 1)) + PAGE * (DIM // 4) + slot % PAGE
    tl.store(scales + at, scale, mask=row_mask)


def _check_cache(cache: torch.Tensor, heads: int) -> None:
    assert cache.is_contiguous() and cache.shape[1:] == (heads, VECTOR_BYTES)
    assert cache.shape[0] % PAGE_SIZE == 0


def store_int4_vectors(
    values: torch.Tensor, loc: torch.Tensor, cache: torch.Tensor
) -> None:
    """Write BF16 `values` [rows, heads, 128] at slots `loc` of `cache`.

    `cache` is [slots, heads, `VECTOR_BYTES`] in size, a whole number of pages.
    """
    rows, heads, dim = values.shape
    assert values.dtype == torch.bfloat16 and dim == HEAD_DIM
    _check_cache(cache, heads)
    if rows == 0:
        return
    if values.stride(-1) != 1:
        values = values.contiguous()
    block_n = 16
    _store_int4_vectors[(triton.cdiv(rows, block_n), heads)](
        values,
        loc,
        cache.view(torch.uint8).flatten().view(torch.int32),
        cache.view(torch.uint8).flatten().view(torch.bfloat16),
        rows,
        values.stride(0),
        values.stride(1),
        HEADS=heads,
        # Triton takes signed constants.
        **{f"S{i}": word - (word >> 31 << 32) for i, word in enumerate(SIGNS)},
        STEP=STEP,
        DIM=dim,
        PAGE=PAGE_SIZE,
        BLOCK_N=block_n,
        num_warps=4,
    )


@triton.jit
def _read_rotated(words, scales, block, slots, DIM: tl.constexpr, PAGE: tl.constexpr):
    """BF16 vectors [slots, DIM] of one head of a page, still rotated."""
    group = tl.arange(0, DIM // 8)
    at = block * (PAGE * (DIM // 2 + 2) // 4) + slots * (DIM // 8)
    packed = tl.load(words + at[:, None] + group[None, :])
    at = block * (PAGE * (DIM // 4 + 1)) + PAGE * (DIM // 4) + slots
    scale = tl.load(scales + at).to(tl.float32)
    byte = tl.arange(0, 8)
    shift = byte % 4 * 8 + byte // 4 * 4
    codes = (packed[:, :, None] >> shift[None, None, :]) & 0xF
    x = (codes.to(tl.float32) - 7.5) * scale[:, None, None]
    return tl.reshape(x, [slots.shape[0], DIM]).to(tl.bfloat16)


@triton.jit
def _unpack_int4_pages(
    k_words,
    k_scales,
    v_words,
    v_scales,
    out_k,
    out_v,
    page_table,
    lengths,
    table_stride,
    HEADS: tl.constexpr,
    DIM: tl.constexpr,
    PAGE: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    request = tl.program_id(0) // HEADS
    head = tl.program_id(0) % HEADS
    pages = tl.cdiv(tl.load(lengths + request), PAGE)
    dims = tl.arange(0, DIM)
    for index in range(tl.program_id(1), pages, tl.num_programs(1)):
        page = tl.load(page_table + request.to(tl.int64) * table_stride + index)
        page = page.to(tl.int64)
        for part in tl.static_range(PAGE // BLOCK_N):
            slots = part * BLOCK_N + tl.arange(0, BLOCK_N)
            block = page * HEADS + head
            out = ((page * PAGE + slots) * HEADS + head)[:, None] * DIM + dims[None, :]
            k = _read_rotated(k_words, k_scales, block, slots, DIM, PAGE)
            tl.store(out_k + out, k)
            v = _read_rotated(v_words, v_scales, block, slots, DIM, PAGE)
            tl.store(out_v + out, v)


def unpack_int4_pages(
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

    The vectors stay rotated. `k` and `v` are caches as `store_int4_vectors` fills them, the
    BF16 outputs are [slots, heads, 128]. Request `i` reads the first `lengths[i]` tokens of the
    pages in `page_table[i]`; its last page is unpacked whole. The grid depends only on shapes,
    so CUDA graphs can capture it.
    """
    slots, heads, _ = k.shape
    assert page_size == PAGE_SIZE
    for cache, out in ((k, out_k), (v, out_v)):
        _check_cache(cache, heads)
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
    k, v = (x.view(torch.uint8).flatten() for x in (k, v))
    _unpack_int4_pages[(requests * heads, programs)](
        k.view(torch.int32),
        k.view(torch.bfloat16),
        v.view(torch.int32),
        v.view(torch.bfloat16),
        out_k,
        out_v,
        page_table,
        lengths,
        page_table.stride(0),
        HEADS=heads,
        DIM=HEAD_DIM,
        PAGE=page_size,
        BLOCK_N=32,
        num_warps=4,
    )
