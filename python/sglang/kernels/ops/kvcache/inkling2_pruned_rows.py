"""Pruned full-attention cache rows of Inkling 2: store them, and unpack pages for prefill.

A token's key and value are stored per KV head. Each of these 128-value vectors becomes a
16-byte bitmap and its kept E4M3 codes. Without a trained rotation, 8 groups of 16
coordinates, ``g, g + 8, g + 16, ...``, each keep the same number of values, and bitmap and
codes are group by group. Rotated vectors keep their largest values wherever they are, and bitmap and
codes are in coordinate order. Decode reads the
vectors in place (``inkling2_pruned_decode_sm90``), one KV head at a time, so a page holds the
vectors of its first head, then those of the next: ``[page, head, slot in page]``. Whole pages can
be copied like native's, single slots can't.

Author: Winston Cai.
"""

import torch
import triton
import triton.language as tl

from sglang.kernels.ops.kvcache.qsa_pruned_rows import keep_largest, store_vectors

HEAD_DIM = 128
BITMAP_BYTES = HEAD_DIM // 8
PAGE_SIZE = 128
GROUP = tl.constexpr(16)  # coordinates that share one 16-bit bitmap


def vector_bytes(keep_count: int) -> int:
    """Bytes of one pruned key or value vector."""
    return BITMAP_BYTES + keep_count


def stored_order(x: torch.Tensor) -> torch.Tensor:
    """Vectors [..., 128] with their coordinates group by group, as pruned rows hold them."""
    return x.unflatten(-1, (GROUP.value, -1)).transpose(-1, -2).flatten(-2)


def natural_order(x: torch.Tensor) -> torch.Tensor:
    """The inverse of `stored_order`."""
    return x.unflatten(-1, (-1, GROUP.value)).transpose(-1, -2).flatten(-2)


@triton.jit
def _vector_index(slot, head, HEADS: tl.constexpr, PAGE: tl.constexpr):
    """Where in a cache the vector of `slot` and `head` lies, in vectors."""
    return (slot // PAGE * HEADS + head) * PAGE + slot % PAGE


@triton.jit
def deal_into_groups(x, DIM: tl.constexpr, ROWS: tl.constexpr):
    """Vectors [ROWS, DIM] as their groups [ROWS * DIM // GROUP, GROUP]."""
    x = tl.reshape(x, [ROWS, GROUP, DIM // GROUP])
    return tl.reshape(tl.permute(x, (0, 2, 1)), [ROWS * (DIM // GROUP), GROUP])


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
    PAGE: tl.constexpr,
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
    # A key is the score's leading bits, then the coordinate: 15 bits hold a BF16 magnitude
    # exactly, 24 keep 16 bits of an FP32 mantissa. Keys are unique, so exactly as many survive
    # as should; the lowest coordinate wins a tie.
    if ROTATED:
        score = score * tl.load(selection + head * DIM + dims)[None, :]
        keys = (score.to(tl.int32, bitcast=True) >> 7) * DIM + (DIM - 1 - dims[None, :])
        kept = keep_largest(keys, KEEP, 31, BLOCK_N)
        # What is kept takes on the whole vector's energy, as in training.
        energy = tl.sum(x * x, axis=1)
        kept_energy = tl.sum(tl.where(kept != 0, x * x, 0.0), axis=1)
        x = x * tl.sqrt((energy + 1e-12) / (kept_energy + 1e-12))[:, None]
    else:
        groups: tl.constexpr = DIM // GROUP
        keys = deal_into_groups(score.to(tl.int32, bitcast=True) >> 16, DIM, BLOCK_N)
        keys = keys * GROUP + (GROUP - 1 - tl.arange(0, GROUP)[None, :])
        kept = keep_largest(keys, KEEP // groups, 19, BLOCK_N * groups)
        kept = tl.reshape(kept, [BLOCK_N, DIM])
        x = tl.reshape(deal_into_groups(x, DIM, BLOCK_N), [BLOCK_N, DIM])

    slot = tl.load(loc + row, mask=row_mask, other=0).to(tl.int64)
    # Slot 0 pads several rows of a batch at once, so no row may write it.
    row_mask = row_mask & (slot != 0)
    base = _vector_index(slot, head, HEADS, PAGE) * (DIM // 8 + KEEP)
    store_vectors(cache, base, _e4m3_codes(x), kept, row_mask, DIM, BLOCK_N)


def store_pruned_vectors(
    values: torch.Tensor,
    loc: torch.Tensor,
    cache: torch.Tensor,
    *,
    encoder: torch.Tensor | None = None,
    selection: torch.Tensor | None = None,
) -> None:
    """Keep each group's largest magnitudes of BF16 `values` [rows, heads, 128] and write them
    at `loc`.

    `cache` is [slots, heads, `vector_bytes`] in size, a whole number of pages. With a trained
    rotation, each head's vectors are multiplied by its FP32 `encoder` [heads, 128, 128] first,
    the largest ``|feature| * selection`` [heads, 128] of the whole vector are kept, and they are
    scaled up to its energy.
    """
    rows, heads, dim = values.shape
    assert values.dtype == torch.bfloat16 and dim == HEAD_DIM
    assert cache.is_contiguous() and cache.shape[1] == heads
    assert cache.shape[0] % PAGE_SIZE == 0
    assert (encoder is None) == (selection is None)
    assert (
        encoder is not None
        or (cache.shape[2] - BITMAP_BYTES) % (dim // GROUP.value) == 0
    )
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
        PAGE=PAGE_SIZE,
        ROTATED=encoder is not None,
        BLOCK_N=block_n,
        num_warps=4,
    )


@triton.jit
def _expand_codes(
    words, base, KEEP: tl.constexpr, DIM: tl.constexpr, GROUPED: tl.constexpr
):
    """Four E4M3 codes per int32 [rows, DIM // 4], zero where pruned, of the vectors that
    start at int32 `base` of `words`, in the order of their bitmaps."""
    # Load a vector whole and pick its words afterwards. When each lane loads its own word,
    # Triton's pipelined loops make that an async copy, 8x slower than native's decode (H200).
    group = tl.arange(0, DIM // 4)[None, :]
    vector = tl.load(
        words + base[:, None] + group, mask=group < DIM // 32 + KEEP // 4, other=0
    )
    if GROUPED:
        # Two groups share a bitmap word, and every group before this one kept as many codes.
        bitmap = tl.gather(
            vector, tl.broadcast_to(group // 8, [base.shape[0], DIM // 4]), 1
        )
        rank = tl.broadcast_to(group // 4 * (KEEP * GROUP // DIM), bitmap.shape)
        shift = group % 8 * 4
        below = (1 << shift) - (1 << group % 8 // 4 * GROUP)
    else:
        first = tl.zeros([base.shape[0], DIM // 4], tl.int32)
        # The word of the bitmap, and the number of codes kept in the words before it.
        bitmap = tl.gather(vector, first, 1)
        rank = first
        before = tl.extra.cuda.libdevice.popc(bitmap)
        for i in tl.static_range(1, DIM // 32):
            word = tl.gather(vector, first + i, 1)
            rank += tl.where(group >= 8 * i, before, 0)
            before = tl.extra.cuda.libdevice.popc(word)
            bitmap = tl.where(group >= 8 * i, word, bitmap)
        shift = group % 8 * 4
        below = (1 << shift) - 1
    rank += tl.extra.cuda.libdevice.popc(bitmap & below)
    kept = (bitmap >> shift) & 0xF
    # Their codes lie in two words. The last one also stands in for those past the vector.
    at, last = DIM // 32 + rank // 4, DIM // 32 + KEEP // 4 - 1
    low = tl.gather(vector, tl.minimum(at, last), 1)
    high = tl.gather(vector, tl.minimum(at + 1, last), 1)
    # Bit i of `kept` in hexadecimal digit i, then each digit's count of lower bits.
    digits = (kept | (kept << 6)) & 0x303
    digits = (digits | (digits << 3)) & 0x1111
    source = (digits * 0x1110 & 0xFFFF) + rank % 4 * 0x1111
    codes = tl.extra.cuda.libdevice.byte_perm(low, high, source)
    return codes & ((kept * 0x204081 & 0x1010101) * 0xFF)


@triton.jit
def read_vectors(
    words, base, KEEP: tl.constexpr, DIM: tl.constexpr, GROUPED: tl.constexpr
):
    """BF16 vectors [rows, DIM] that start at int32 `base` of `words`; zero where pruned."""
    codes = _expand_codes(words, base, KEEP, DIM, GROUPED)
    # Each code's sign and magnitude where FP32 has them; 2 ** 120 corrects the exponent.
    bits = codes[:, :, None] << (24 - 8 * tl.arange(0, 4))[None, None, :]
    x = ((bits >> 4) & -0x78100000).to(tl.float32, bitcast=True) * 2.0**120
    return tl.reshape(x, [base.shape[0], DIM]).to(tl.bfloat16)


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
    GROUPED: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    request = tl.program_id(0) // HEADS
    head = tl.program_id(0) % HEADS
    pages = tl.cdiv(tl.load(lengths + request), PAGE)
    dims = tl.arange(0, DIM)
    for index in range(tl.program_id(1), pages, tl.num_programs(1)):
        page = tl.load(page_table + request.to(tl.int64) * table_stride + index)
        for block in tl.static_range(PAGE // BLOCK_N):
            slot = page.to(tl.int64) * PAGE + block * BLOCK_N + tl.arange(0, BLOCK_N)
            base = _vector_index(slot, head, HEADS, PAGE) * ((DIM // 8 + KEEP) // 4)
            out = (slot * HEADS + head)[:, None] * DIM + dims[None, :]
            tl.store(out_k + out, read_vectors(k, base, KEEP, DIM, GROUPED))
            tl.store(out_v + out, read_vectors(v, base, KEEP, DIM, GROUPED))


def unpack_pruned_pages(
    k: torch.Tensor,
    v: torch.Tensor,
    out_k: torch.Tensor,
    out_v: torch.Tensor,
    page_table: torch.Tensor,
    lengths: torch.Tensor,
    *,
    page_size: int,
    grouped: bool = True,
) -> None:
    """Unpack every page that paged attention reads into the same slots of `out_k` and `out_v`.

    `k` and `v` are caches as `store_pruned_vectors` fills them, the BF16 outputs are laid out
    as [slots, heads, 128]. Coordinates stay in the order of the rows: `grouped` vectors come out
    as `stored_order` puts them, rotated ones (`grouped` false) as they are.
    Request `i` reads the first `lengths[i]` tokens of the pages in `page_table[i]`; its last
    page is unpacked whole. The grid depends only on shapes, so CUDA graphs can capture it.
    """
    slots, heads, _ = k.shape
    assert page_size == PAGE_SIZE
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
        k.view(torch.int32),
        v.view(torch.int32),
        out_k,
        out_v,
        page_table,
        lengths,
        page_table.stride(0),
        HEADS=heads,
        KEEP=k.shape[2] - BITMAP_BYTES,
        DIM=HEAD_DIM,
        PAGE=page_size,
        GROUPED=grouped,
        BLOCK_N=32,
        num_warps=4,
    )
