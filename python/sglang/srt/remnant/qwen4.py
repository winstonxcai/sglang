"""Pruned full-attention K/V of Qwen4: the pool stores it, the QSA backend unpacks it.

Decode unpacks the tokens it selects. Prefill unpacks contexts, of a small chunk only the blocks
that its queries select, and a bounded number of tokens at a time. Both then run native's kernels.

Author: Winston Cai.
"""

from itertools import accumulate
from typing import Callable, Optional

import torch

from sglang.kernels.ops.kvcache.qsa_pruned_rows import (
    HEAD_DIM,
    mark_selected_blocks,
    row_bytes,
    store_pruned_rows,
    unpack_pruned_rows,
)
from sglang.srt.batch_invariant_ops import is_batch_invariant_mode_enabled
from sglang.srt.mem_cache.memory_pool import (
    HybridLinearKVPool,
    MHATokenToKVPool,
    unwrap_write_loc,
)
from sglang.srt.utils.async_probe import maybe_detect_oob

# 2 GiB of unpacked K and V at 2 KiB a token. The KV pool leaves about 11 GiB of an H200 free,
# and the contexts of one prefill batch can add up to more than that.
MAX_UNPACKED_TOKENS = 1 << 20
# Up to this many queries a request, on average, finding the blocks they select costs less than
# unpacking all blocks: in the LongSWE replay, 300 to 800 queries select a quarter of a
# 170,000-token context.
MAX_MARKING_QUERIES = 1024
# Up to this many queries, native's attention reads BF16 rows fastest in blocks of 64.
MAX_WIDE_QUERIES = 4096


def vector_bytes(survivors: int) -> int:
    """Bytes of one head's key, or value. `survivors` counts both: half are kept in each."""
    return row_bytes(survivors // 2)


class PrunedMHATokenToKVPool(MHATokenToKVPool):
    """Native pool whose key and value vectors are narrowed to a bitmap and the kept codes."""

    def __init__(self, *args, survivors: int, **kwargs) -> None:
        self.vector_bytes = vector_bytes(survivors)
        super().__init__(*args, **kwargs)

    def _kv_buffer_shapes(self):
        shape = (self.size + self.page_size, self.head_num, self.vector_bytes)
        return shape, shape

    def set_kv_buffer(
        self,
        layer,
        loc_info,
        cache_k: torch.Tensor,
        cache_v: torch.Tensor,
        k_scale: Optional[float] = None,
        v_scale: Optional[float] = None,
        layer_id_override: Optional[int] = None,
        dcp_kv_mask: Optional[torch.Tensor] = None,
    ) -> None:
        assert dcp_kv_mask is None
        loc, _, _ = unwrap_write_loc(loc_info)
        self._check_physical_write_loc(loc_info, "set_kv_buffer (pruned MHA)")
        maybe_detect_oob(
            loc, 0, self.size + self.page_size, "set_kv_buffer (pruned MHA)"
        )
        layer_id = layer.layer_id if layer_id_override is None else layer_id_override
        for values, buffers in ((cache_k, self.k_buffer), (cache_v, self.v_buffer)):
            store_pruned_rows(
                values.view(-1, self.head_num, HEAD_DIM),
                loc,
                buffers[layer_id - self.start_layer],
            )

    def set_kv_buffer_prefix_valid(self, *args, **kwargs) -> None:
        raise NotImplementedError("speculative decoding is not supported")


def is_pruned(pool) -> bool:
    """Whether a QSA backend's pool holds pruned rows."""
    return isinstance(pool, HybridLinearKVPool) and isinstance(
        pool.full_kv_pool, PrunedMHATokenToKVPool
    )


def unpack_contexts(
    k: torch.Tensor,
    v: torch.Tensor,
    req_to_token: torch.Tensor,
    req_indices: torch.Tensor,
    lengths: torch.Tensor,
    starts: torch.Tensor,
    *,
    total: int,
    max_length: int,
    marks: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """BF16 K and V of every request's context, one after another; with `marks`, only marked blocks.

    A chunk's queries read each selected token many times, so its codes are converted once here
    and not in the attention kernel, where that took 40% of its time on 8,192 queries.
    """
    shape = (total, k.shape[1], HEAD_DIM)
    out_k, out_v = (
        torch.empty(shape, dtype=torch.bfloat16, device=k.device) for _ in range(2)
    )
    unpack_pruned_rows(
        k,
        v,
        req_to_token,
        req_indices,
        lengths,
        starts,
        out_k,
        out_v,
        max_count=max_length,
        marks=marks,
    )
    return out_k, out_v


def context_groups(lengths: list[int]) -> list[tuple[int, int]]:
    """Split a batch into runs of requests that unpack at most `MAX_UNPACKED_TOKENS`.

    Returns `[first, end)` request ranges. A longer context gets a run of its own.
    """
    groups, first, held = [], 0, 0
    for index, length in enumerate(lengths):
        if index > first and held + length > MAX_UNPACKED_TOKENS:
            groups.append((first, index))
            first, held = index, 0
        held += length
    return [*groups, (first, len(lengths))]


def prefill_from_pruned(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    req_to_token: torch.Tensor,
    req_indices: torch.Tensor,
    topk_indices: torch.Tensor,
    query_lengths: list[int],
    lengths: list[int],
    scaling: float,
    attend: Callable[..., torch.Tensor],
) -> torch.Tensor:
    """Native's prefill attention `attend` over unpacked contexts, a group at a time."""
    outputs, row = [], 0
    wide = not is_batch_invariant_mode_enabled()
    for first, end in context_groups(lengths):
        rows, max_query = sum(query_lengths[first:end]), max(query_lengths[first:end])
        # One copy that the host doesn't wait for; the kernels are launched behind it.
        layout = torch.tensor(
            [
                lengths[first:end] + [0],
                [0, *accumulate(lengths[first:end])],
                [0, *accumulate(query_lengths[first:end])],
            ],
            dtype=torch.int32,
        )
        if q.is_cuda and torch.cuda.is_available():
            layout = layout.pin_memory()
        counts, starts, query_starts = layout.to(q.device, non_blocking=True)
        counts = counts[:-1]
        total, chosen = sum(lengths[first:end]), topk_indices[row : row + rows]
        marks = None
        if rows <= MAX_MARKING_QUERIES * (end - first):
            marks = mark_selected_blocks(
                chosen, query_starts, starts, total=total, max_queries=max_query
            )
        dense_k, dense_v = unpack_contexts(
            k,
            v,
            req_to_token,
            req_indices[first:end],
            counts,
            starts,
            total=total,
            max_length=max(lengths[first:end], default=1),
            marks=marks,
        )
        outputs.append(
            attend(
                q[row : row + rows].contiguous(),
                dense_k,
                dense_v,
                chosen,
                query_starts,
                starts,
                counts,
                scaling,
                max_q=max_query,
                config=(64, 4, 2) if wide and rows <= MAX_WIDE_QUERIES else None,
            )
        )
        row += rows
    return outputs[0] if len(outputs) == 1 else torch.cat(outputs)
