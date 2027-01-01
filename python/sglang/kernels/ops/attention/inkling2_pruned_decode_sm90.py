"""Decode attention of Inkling 2 over a pruned cache on Hopper: the split-KV partials that
``combine_gate_sink`` reduces, for one query per sequence (``pruned_decode_sm90.cuh``).

Author: Winston Cai.
"""

import torch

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
def _module(keep_count: int, kv_heads: int, group: int, grouped: bool):
    args = (keep_count, kv_heads, group, str(grouped).lower())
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
    grouped: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """BF16 `q` [batch, query heads, 128] over caches of `store_pruned_vectors`, shaped
    [pages, 128, KV heads, `vector_bytes`]. `grouped` is false for rotated rows.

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
    _module(row_bytes - BITMAP_BYTES, kv_heads, group, grouped).run(
        q, k_cache, v_cache, page_table, lengths, rel_bias, o, m, l, softmax_scale
    )
    return o, m, l
