"""Qwen sparse attention over pruned cache rows on Hopper: every query reads the pool slots of the
tokens it selected, in place (``qsa_pruned_sm90.cuh``). Prefill and decode both use it.

Author: Winston Cai.
"""

import torch
import triton
import triton.language as tl

from sglang.kernels.jit.utils import cache_once, load_jit
from sglang.kernels.ops.kvcache.qsa_pruned_rows import BITMAP_BYTES, HEAD_DIM

QUERY_GROUP = 8  # query heads to a KV head


@cache_once
def _module(keep_count: int, kv_heads: int):
    args = (keep_count, HEAD_DIM, kv_heads)
    return load_jit(
        "qsa_pruned_sm90",
        *(str(arg) for arg in args),
        cuda_files=["attention/qsa_pruned_sm90.cuh"],
        cuda_wrappers=[("run", f"qsa_pruned::run<{', '.join(map(str, args))}>")],
    )


@triton.jit(do_not_specialize=["cols", "index_stride", "table_stride"])
def _resolve_slots(
    indices,
    slots,
    slot_table,
    table_rows,
    lengths,
    cols,
    index_stride,
    table_stride,
    WIDTH: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    col = tl.arange(0, WIDTH)
    position = tl.load(indices + row * index_stride + col, mask=col < cols, other=-1)
    valid = (position >= 0) & (position < tl.load(lengths + row))
    table = slot_table + tl.load(table_rows + row).to(tl.int64) * table_stride
    slot = tl.load(table + position, mask=valid, other=-1)
    tl.store(slots + row * cols + col, slot, mask=col < cols)


def resolve_slots(
    indices: torch.Tensor,
    slot_table: torch.Tensor,
    table_rows: torch.Tensor,
    lengths: torch.Tensor,
) -> torch.Tensor:
    """Pool slots of the positions in int32 `indices` [queries, selected], or -1.

    Query `i` looks up row `table_rows[i]` of `slot_table`. Negative positions, and those from
    `lengths[i]` on, have no slot. Looking them up inside the attention kernel would put a second
    dependent load in front of every row's.
    """
    queries, selected = indices.shape
    assert indices.stride(-1) == slot_table.stride(-1) == 1
    assert table_rows.shape == lengths.shape == (queries,)
    assert indices.dtype == slot_table.dtype == torch.int32
    slots = torch.empty_like(indices, memory_format=torch.contiguous_format)
    if indices.numel():
        _resolve_slots[(queries,)](
            indices,
            slots,
            slot_table,
            table_rows,
            lengths,
            selected,
            indices.stride(0),
            slot_table.stride(0),
            WIDTH=triton.next_power_of_2(selected),
            num_warps=4,
        )
    return slots


def qsa_pruned_attention(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    slots: torch.Tensor,
    softmax_scale: float,
) -> torch.Tensor:
    """Attention of BF16 `q` [queries, query heads, 256], each over its own row of `slots`.

    The caches are those of `store_pruned_rows`; `slots` are `resolve_slots`'s. Every KV head
    serves 8 query heads. The output has the shape and type of `q`, and is zero where a query has
    no slot. The launch depends only on shapes, so CUDA graphs can capture it.
    """
    queries, heads, dim = q.shape
    kv_heads = k_cache.shape[1]
    assert q.dtype == torch.bfloat16 and q.stride(-1) == 1 and dim == HEAD_DIM
    assert heads == QUERY_GROUP * kv_heads and slots.shape[0] == queries
    assert k_cache.shape == v_cache.shape and slots.is_contiguous()
    assert k_cache.is_contiguous() and v_cache.is_contiguous()
    out = torch.empty(q.shape, dtype=q.dtype, device=q.device)
    if queries:
        _module(k_cache.shape[2] - BITMAP_BYTES, kv_heads).run(
            q, k_cache, v_cache, slots, out, softmax_scale
        )
    return out
