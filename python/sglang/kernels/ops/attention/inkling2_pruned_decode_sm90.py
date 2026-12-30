"""Decode attention of Inkling 2 over a pruned cache on Hopper: the split-KV partials that
``combine_gate_sink`` reduces, for one query per sequence (``pruned_decode_sm90.cuh``).

Author: Winston Cai.
"""

import torch
import triton
import triton.language as tl

from sglang.kernels.arch import current_arch
from sglang.kernels.jit.utils import cache_once, load_jit
from sglang.kernels.ops.kvcache.inkling2_pruned_rows import (
    BITMAP_BYTES,
    HEAD_DIM,
    PAGE_SIZE,
)

TILE = 32  # keys that a split reads at a time
MAX_SPLITS = 128
# A split is a block of one warp, and an SM's registers hold 14 of them. Many rounds of blocks even
# out sequences of different lengths; more splits than this gain nothing on an H200.
BLOCKS_PER_SM = 14
ROUNDS = 8


@cache_once
def _module(keep_count: int, kv_heads: int, group: int):
    args = (keep_count, kv_heads, group)
    return load_jit(
        "inkling2_pruned_decode_sm90",
        *(str(arg) for arg in args),
        cuda_files=["inkling2/pruned_decode_sm90.cuh"],
        cuda_wrappers=[
            ("run", f"inkling2_pruned_decode::run<{', '.join(map(str, args))}>")
        ],
    )


def split_count(pairs: int, max_length: int) -> int:
    """Splits of each of `pairs` sequence x KV head pairs of at most `max_length` keys."""
    wanted = -(-ROUNDS * BLOCKS_PER_SM * current_arch().num_sms // pairs)
    return max(1, min(wanted, MAX_SPLITS, -(-max_length // TILE)))


def pruned_decode_partials(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    page_table: torch.Tensor,
    lengths: torch.Tensor,
    rel_bias: torch.Tensor,
    softmax_scale: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """BF16 `q` [batch, query heads, 128] over caches of `store_pruned_vectors`, shaped
    [pages, 128, KV heads, `vector_bytes`].

    `rel_bias` [batch, query heads, extent] is indexed by the distance to the key; keys past
    the extent get none. Returns what `decode_partials` returns for native's caches: each
    split's sums of ``exp(s - m) * v`` and of ``exp(s - m)``, and its largest score ``m``,
    shaped (splits, batch, 1, query heads[, 128]), as (o, m, l).
    """
    batch, heads, dim = q.shape
    _, page_size, kv_heads, row_bytes = k_cache.shape
    group = heads // kv_heads
    assert q.dtype == rel_bias.dtype == torch.bfloat16 and q.stride(-1) == 1
    assert dim == HEAD_DIM and page_size == PAGE_SIZE and lengths.shape[0] == batch
    assert group <= 4 and heads == kv_heads * group
    assert k_cache.shape == v_cache.shape and rel_bias.stride(-1) == 1
    assert k_cache.is_contiguous() and v_cache.is_contiguous()
    assert page_table.dtype == lengths.dtype == torch.int32
    splits = split_count(batch * kv_heads, page_table.shape[1] * page_size)
    shape = (splits, batch, 1, heads)
    o = torch.empty((*shape, dim), dtype=torch.float32, device=q.device)
    m = torch.empty(shape, dtype=torch.float32, device=q.device)
    l = torch.empty_like(m)
    _module(row_bytes - BITMAP_BYTES, kv_heads, group).run(
        q, k_cache, v_cache, page_table, lengths, rel_bias, o, m, l, softmax_scale
    )
    return o, m, l


@triton.jit
def _restore_partials(
    o_partial,
    m_partial,
    l_partial,
    decoder,
    o_out,
    m_out,
    l_out,
    splits,
    rows,
    HEADS: tl.constexpr,
    GROUP: tl.constexpr,
    DIM: tl.constexpr,
    SPLITS_P: tl.constexpr,
):
    head = tl.program_id(1)
    stat = tl.program_id(0) * HEADS + head
    dims = tl.arange(0, DIM)
    split_ids = tl.arange(0, SPLITS_P)
    at = tl.arange(0, SPLITS_P) * rows * HEADS + stat
    real = tl.arange(0, SPLITS_P) < splits
    largest = tl.load(m_partial + at, mask=real, other=float("-inf"))
    top = tl.max(largest, axis=0)
    # A split without keys holds -inf, and its sums are not read.
    active = largest > float("-inf")
    weight = tl.where(active, tl.exp(largest - top), 0.0)
    total = tl.sum(weight * tl.load(l_partial + at, mask=active, other=0), axis=0)
    values = tl.load(
        o_partial + at[:, None] * DIM + dims[None, :], mask=active[:, None], other=0
    )
    stored = tl.sum(weight[:, None] * values, axis=0)
    # out[i] = sum over j of decoder[i, j] * stored[j]
    basis = tl.load(
        decoder + head // GROUP * DIM * DIM + dims[:, None] * DIM + dims[None, :]
    )
    tl.store(o_out + stat * DIM + dims, tl.sum(basis * stored[None, :], axis=1))
    tl.store(m_out + stat, top)
    tl.store(l_out + stat, total)


def restore_partials(
    o_partial: torch.Tensor,
    m_partial: torch.Tensor,
    l_partial: torch.Tensor,
    decoder: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """`pruned_decode_partials` over values stored in a trained basis, as one split in the model's.

    `decoder` is FP32 [KV heads, 128, 128] with ``value = decoder @ stored``. Rotating every
    split's partial instead would repeat the product as many times as there are splits.
    """
    splits, rows, _, heads, dim = o_partial.shape
    kv_heads = decoder.shape[0]
    assert o_partial.is_contiguous() and decoder.is_contiguous()
    assert m_partial.is_contiguous() and l_partial.is_contiguous()
    assert decoder.dtype == torch.float32 and decoder.shape[1:] == (dim, dim)
    assert heads % kv_heads == 0
    o, m, l = (torch.empty_like(x[:1]) for x in (o_partial, m_partial, l_partial))
    _restore_partials[(rows, heads)](
        o_partial,
        m_partial,
        l_partial,
        decoder,
        o,
        m,
        l,
        splits,
        rows,
        HEADS=heads,
        GROUP=heads // kv_heads,
        DIM=dim,
        SPLITS_P=triton.next_power_of_2(splits),
        num_warps=4,
    )
    return o, m, l
