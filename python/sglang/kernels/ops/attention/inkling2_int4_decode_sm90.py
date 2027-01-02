"""Decode attention of Inkling 2 over a 4-bit cache on Hopper: the split-KV partials that
``combine_gate_sink`` reduces, for one query per sequence (``int4_decode_sm90.cuh``).

Author: Winston Cai.
"""

import torch

from sglang.kernels.jit.utils import cache_once, load_jit
from sglang.kernels.ops.attention.inkling2_pruned_decode_sm90 import split_count
from sglang.kernels.ops.kvcache.inkling2_int4_rows import (
    HEAD_DIM,
    PAGE_SIZE,
    SIGNS,
    VECTOR_BYTES,
)


@cache_once
def _module(kv_heads: int, group: int):
    signs = ", ".join(f"{word}u" for word in SIGNS)
    return load_jit(
        "inkling2_int4_decode_sm90",
        str(kv_heads),
        str(group),
        cuda_files=["inkling2/pruned_decode_sm90.cuh", "inkling2/int4_decode_sm90.cuh"],
        cuda_wrappers=[
            ("run", f"inkling2_int4_decode::run<{kv_heads}, {group}, {signs}>")
        ],
    )


def int4_decode_partials(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    page_table: torch.Tensor,
    lengths: torch.Tensor,
    rel_bias: torch.Tensor,
    softmax_scale: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``pruned_decode_partials`` over caches of `store_int4_vectors`.

    `q` is in the model's coordinates, and so are the sums that it returns.
    """
    batch, heads, dim = q.shape
    _, page_size, kv_heads, row_bytes = k_cache.shape
    group = heads // kv_heads
    assert q.dtype == rel_bias.dtype == torch.bfloat16 and q.stride(-1) == 1
    assert dim == HEAD_DIM and page_size == PAGE_SIZE and lengths.shape[0] == batch
    assert group <= 4 and heads == kv_heads * group and row_bytes == VECTOR_BYTES
    assert k_cache.shape == v_cache.shape and rel_bias.stride(-1) == 1
    assert k_cache.is_contiguous() and v_cache.is_contiguous()
    assert page_table.dtype == lengths.dtype == torch.int32
    splits = split_count(batch * kv_heads, page_table.shape[1] * page_size)
    shape = (splits, batch, 1, heads)
    o = torch.empty((*shape, dim), dtype=torch.float32, device=q.device)
    m = torch.empty(shape, dtype=torch.float32, device=q.device)
    l = torch.empty_like(m)
    _module(kv_heads, group).run(
        q, k_cache, v_cache, page_table, lengths, rel_bias, o, m, l, softmax_scale
    )
    return o, m, l
