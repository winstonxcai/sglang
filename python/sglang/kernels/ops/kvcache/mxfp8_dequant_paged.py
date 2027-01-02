"""Dequantize the MXFP8 KV cache (e4m3 data, interleaved UE8M0 scales) to BF16.

The pool stores a 128-token page's scales for one head as 128 32-bit words; slot
t's word is (t % 32) * 4 + t // 32 and its byte j scales elements 32j..32j+31
(store_sf_interleaved). A UE8M0 byte e is 2 ** (e - 127), with e = 255 NaN.

``MATCHED`` is a control, off by default and set by the same variable as the decode control
(``inkling2_mxfp8_decode_sm90``): native's rows then get everything in the pruned cache's
unpacker (``inkling2_pruned_rows``) that has nothing to do with pruning. The layout of the pages
is the pool's part (``HeadMajorMXFP8KVPool``). It serves batches above ``NATIVE_BATCH`` requests
only: below, native's own way is faster
(150k tokens each on an H200: 0.27 against 0.32 ms for one, 1.34 against 1.26 for four).
"""

import os

import torch
import triton
import triton.language as tl

MXFP8_PAGE = 128
_HEAD_DIM = 128
MATCHED = os.environ.get("SGLANG_INKLING2_MXFP8_CUDA_DECODE") == "1"
NATIVE_BATCH = 2


def mxfp8_scale_words(scale: torch.Tensor, head_dim: int) -> torch.Tensor:
    """The pool's scales (pages, heads, 32, 4, 4) as int32 words (pages, heads, 128)."""
    assert head_dim == _HEAD_DIM and scale.is_contiguous()
    assert scale.shape[2:] == (32, MXFP8_PAGE // 32, head_dim // 32)
    return scale.view(scale.shape[0], scale.shape[1], -1).view(torch.int32)


@triton.jit
def _ue8m0_to_f32(e):
    bits = tl.where(e == 0, 0x400000, tl.where(e == 255, 0x7FC00000, e << 23))
    return bits.to(tl.float32, bitcast=True)


@triton.jit
def mxfp8_dequant_rows(x, Words, slot, mask, D: tl.constexpr):
    """x (rows, D) e4m3 at in-page slots `slot`; Words points at the (page, head)
    scale words. Returns the rows in BF16; masked rows read scale 2 ** -127."""
    word = tl.load(Words + (slot % 32) * 4 + slot // 32, mask, other=0)
    shift = tl.arange(0, D) // 32 * 8
    e = (word[:, None] >> shift[None, :]) & 0xFF
    y = (x.to(tl.float32) * _ue8m0_to_f32(e)).to(tl.bfloat16)
    # Triton sizes a dot operand's k-width from the narrowest load feeding it;
    # the impure copy hides the 8-bit load, so a dot sums as on a BF16 cache.
    return tl.inline_asm_elementwise(
        "mov.b32 $0, $1;", "=r,r", [y], dtype=tl.bfloat16, is_pure=False, pack=2
    )


@triton.jit
def _dequant_words(words, base, Scales, slot, D: tl.constexpr, BLOCK: tl.constexpr):
    """`mxfp8_dequant_rows` the way `read_vectors` unpacks pruned rows: vectors [BLOCK, D] that
    start at int32 `base` of `words`, four finite e4m3 codes to a word."""
    codes = tl.load(words + base[:, None] + tl.arange(0, D // 4)[None, :])
    # Each code's sign and magnitude where FP32 has them; 2 ** 120 corrects the exponent.
    bits = codes[:, :, None] << (24 - 8 * tl.arange(0, 4))[None, None, :]
    x = ((bits >> 4) & -0x78100000).to(tl.float32, bitcast=True) * 2.0**120
    scales = tl.load(Scales + (slot % 32) * 4 + slot // 32)
    e = (scales[:, None] >> (tl.arange(0, D // 4) // 8 * 8)[None, :]) & 0xFF
    x = x * _ue8m0_to_f32(e)[:, :, None]
    return tl.reshape(x, [BLOCK, D]).to(tl.bfloat16)


@triton.jit
def _dequant_pages(
    K,
    V,
    KWords,
    VWords,
    DK,
    DV,
    PageTable,
    SeqLens,
    CuSeqLensQ,
    SP,
    SK0: tl.constexpr,
    SV0: tl.constexpr,
    SW0: tl.constexpr,
    SW1: tl.constexpr,
    SDK0: tl.constexpr,
    SDV0: tl.constexpr,
    HEADS: tl.constexpr,
    D: tl.constexpr,
    PAGE: tl.constexpr,
    WINDOW: tl.constexpr,
    BLOCK: tl.constexpr,
    WORDS: tl.constexpr,
    BY_HEAD: tl.constexpr,
):
    b = tl.program_id(0) // HEADS
    h = tl.program_id(0) % HEADS
    seqlen = tl.load(SeqLens + b)
    first = 0
    if WINDOW >= 0:
        qlen = tl.load(CuSeqLensQ + b + 1) - tl.load(CuSeqLensQ + b)
        first = tl.maximum(seqlen - qlen - WINDOW, 0)
    d = tl.arange(0, D)
    for j in range(
        first // PAGE + tl.program_id(1), tl.cdiv(seqlen, PAGE), tl.num_programs(1)
    ):
        page = tl.load(PageTable + b.to(tl.int64) * SP + j).to(tl.int64)
        k_words = KWords + page * SW0 + h * SW1
        v_words = VWords + page * SW0 + h * SW1
        for sub in tl.static_range(PAGE // BLOCK):
            slot = sub * BLOCK + tl.arange(0, BLOCK)
            row = (page * PAGE + slot)[:, None]
            if BY_HEAD:
                k_at = ((page * HEADS + h) * PAGE + slot) * D
            else:
                k_at = (page * PAGE + slot) * SK0 + h * D
            if WORDS:
                k = _dequant_words(K, k_at // 4, k_words, slot, D, BLOCK)
            else:
                k = tl.load(K + k_at[:, None] + d[None, :])
                k = mxfp8_dequant_rows(k, k_words, slot, slot < PAGE, D)
            tl.store(DK + row * SDK0 + h * D + d[None, :], k)
            if BY_HEAD:
                v_at = ((page * HEADS + h) * PAGE + slot) * D
            else:
                v_at = (page * PAGE + slot) * SV0 + h * D
            if WORDS:
                v = _dequant_words(V, v_at // 4, v_words, slot, D, BLOCK)
            else:
                v = tl.load(V + v_at[:, None] + d[None, :])
                v = mxfp8_dequant_rows(v, v_words, slot, slot < PAGE, D)
            tl.store(DV + row * SDV0 + h * D + d[None, :], v)


def mxfp8_dequant_paged(
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    k_scale: torch.Tensor,
    v_scale: torch.Tensor,
    k_out: torch.Tensor,
    v_out: torch.Tensor,
    page_table: torch.Tensor,
    seqlens: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    *,
    window_left: int = -1,
    matched: bool | None = None,
    by_head: bool = False,
) -> None:
    """Dequantize every page a paged attention call reads into k_out/v_out at the
    same slots; whole pages, past a sequence's end included. k/v_cache e4m3 and
    k/v_out BF16, (slots, heads, 128); k/v_scale the pool's interleaved scales;
    page_table (batch, pages), 128-token pages; seqlens (batch,) keys;
    cu_seqlens_q (batch + 1,). window_left >= 0 skips pages wholly before every
    query's window. `matched` reads the cache as the pruned one is read, by default as
    `MATCHED` says;
    its codes must be finite, as the store leaves them. `by_head` pages hold the codes of
    one head after another (`HeadMajorMXFP8KVPool`); the outputs do not. The grid depends
    only on shapes, so CUDA graphs capture it."""
    slots, heads, head_dim = k_cache.shape
    assert k_cache.dtype == v_cache.dtype == torch.float8_e4m3fn
    assert k_out.dtype == v_out.dtype == torch.bfloat16
    assert k_out.shape[0] >= slots and k_out.shape[1:] == (heads, head_dim)
    assert v_cache.shape == k_cache.shape and v_out.shape == k_out.shape
    for t in (k_cache, v_cache, k_out, v_out):
        assert t.stride(1) == head_dim and t.stride(2) == 1
    k_words = mxfp8_scale_words(k_scale, head_dim)
    v_words = mxfp8_scale_words(v_scale, head_dim)
    assert k_words.stride() == v_words.stride()
    batch = seqlens.shape[0]
    if batch == 0:
        return
    if matched is None:
        matched = MATCHED and batch > NATIVE_BATCH
    if matched or by_head:
        assert k_cache.is_contiguous() and v_cache.is_contiguous()
    sms = 1
    if k_cache.is_cuda:
        sms = torch.cuda.get_device_properties(k_cache.device).multi_processor_count
    pages = max(1, min(page_table.shape[1], triton.cdiv(4 * sms, batch * heads)))
    _dequant_pages[(batch * heads, pages)](
        k_cache.view(torch.int32) if matched else k_cache,
        v_cache.view(torch.int32) if matched else v_cache,
        k_words,
        v_words,
        k_out,
        v_out,
        page_table,
        seqlens,
        cu_seqlens_q,
        page_table.stride(0),
        k_cache.stride(0),
        v_cache.stride(0),
        k_words.stride(0),
        k_words.stride(1),
        k_out.stride(0),
        v_out.stride(0),
        heads,
        head_dim,
        MXFP8_PAGE,
        window_left,
        32 if matched else 64,
        matched,
        by_head,
        num_warps=4,
    )
