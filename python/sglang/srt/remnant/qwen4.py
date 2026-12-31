"""Pruned full-attention K/V of Qwen4: the pool stores it, the QSA backend unpacks it.

Decode unpacks the tokens it selects. Prefill unpacks contexts, of a small chunk only the blocks
that its queries select, and a bounded number of tokens at a time. Both then run native's kernels.

Attune stores keys and values in a trained basis, one per layer, KV head, and key or value. RoPE
comes before the key is stored and the output gate is per value, so neither product with the
basis folds into the model's weights: the backend rotates each query and output.

Author: Winston Cai.
"""

from contextlib import nullcontext
from itertools import accumulate
from typing import Callable, Optional, Sequence

import torch

from sglang.kernels.ops.kvcache.qsa_pruned_rows import (
    HEAD_DIM,
    mark_selected_blocks,
    row_bytes,
    store_pruned_rows,
    unpack_pruned_rows,
)
from sglang.srt.constants import GPU_MEMORY_TYPE_KV_CACHE
from sglang.srt.mem_cache.memory_pool import (
    HybridLinearKVPool,
    KvBufferDesc,
    MHATokenToKVPool,
    unwrap_write_loc,
)
from sglang.srt.remnant.host import pruned_buffer_info
from sglang.srt.remnant.rotation import KVBasis, LayerMask, layer_masks
from sglang.srt.remnant.survivors import layer_survivors
from sglang.srt.runtime_context import get_model, get_parallel
from sglang.srt.utils.async_probe import maybe_detect_oob

# 2 GiB of unpacked K and V at 1 KiB a token. The KV pool leaves about 11 GiB of an H200 free,
# and the contexts of one prefill batch can add up to more than that.
MAX_UNPACKED_TOKENS = 1 << 21
# Up to this many queries a request, on average, finding the blocks they select costs less than
# unpacking all blocks: in the LongSWE replay, 300 to 800 queries select a quarter of a
# 170,000-token context.
MAX_MARKING_QUERIES = 1024


def vector_bytes(survivors: int) -> int:
    """Bytes of one head's key, or value. `survivors` counts both: half are kept in each."""
    return row_bytes(survivors // 2)


def mask_shape(kv_heads: int) -> tuple[int, int, int]:
    """Shape of a mask's bias: key and value, all KV heads of the model, coordinates."""
    return 2, kv_heads, HEAD_DIM


def server_masks(kv_heads: int) -> list[LayerMask]:
    """The trained mask of each full-attention layer in order; empty without a profile."""
    masks = layer_masks(mask_shape(kv_heads))
    return [masks[layer] for layer in sorted(masks)]


def vector_sizes(masks: Sequence[LayerMask], layers: int) -> list[int]:
    """Bytes of one head's key, or value, in each full-attention layer."""
    if masks:
        return [vector_bytes(mask.keep_count) for mask in masks]
    if counts := layer_survivors():
        return [vector_bytes(count) for count in counts.values()]
    return [vector_bytes(get_model().kv_cache_survivors)] * layers


class PrunedMHATokenToKVPool(MHATokenToKVPool):
    """Native pool whose key and value vectors are narrowed to a bitmap and the kept codes.

    A global budget and trained masks may keep another count in each layer, so each has its own
    row width.
    """

    def __init__(self, *args, masks: Sequence[LayerMask] = (), **kwargs) -> None:
        self.masks = masks
        super().__init__(*args, **kwargs)
        self.bases = [KVBasis()] * self.layer_num
        if masks:
            first = get_parallel().attn_tp_rank * self.head_num
            heads = slice(first, first + self.head_num)
            self.bases = [KVBasis.from_mask(m, heads, self.device) for m in masks]

    def _layer_shapes(self) -> list[tuple[int, int, int]]:
        sizes = vector_sizes(self.masks, self.layer_num)
        assert len(sizes) == self.layer_num
        return [(self.size + self.page_size, self.head_num, size) for size in sizes]

    def _create_buffers_normal(self) -> None:
        with (
            self.memory_saver_adapter.region(GPU_MEMORY_TYPE_KV_CACHE),
            torch.cuda.use_mem_pool(self.custom_mem_pool)
            if self.enable_custom_mem_pool
            else nullcontext(),
        ):
            self.k_buffer, self.v_buffer = (
                [
                    torch.zeros(shape, dtype=self.store_dtype, device=self.device)
                    for shape in self._layer_shapes()
                ]
                for _ in range(2)
            )

    def _build_kv_buffer_descs(self) -> list[KvBufferDesc]:
        itemsize = self.store_dtype.itemsize
        return [
            KvBufferDesc(
                f"{part}{layer}",
                shape,
                row_bytes=shape[1] * shape[2] * itemsize,
                tokens_per_row=1,
            )
            for part in "kv"
            for layer, shape in enumerate(self._layer_shapes())
        ]

    def _mha_buffer_info(self):
        return pruned_buffer_info(super()._mha_buffer_info(), self.head_num)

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
        index = layer_id - self.start_layer
        basis = self.bases[index]
        for part, (values, buffers) in enumerate(
            ((cache_k, self.k_buffer), (cache_v, self.v_buffer))
        ):
            store_pruned_rows(
                values.view(-1, self.head_num, HEAD_DIM),
                loc,
                buffers[index],
                encoder=None if basis.encoder is None else basis.encoder[part],
                selection=None if basis.selection is None else basis.selection[part],
            )

    def set_kv_buffer_prefix_valid(self, *args, **kwargs) -> None:
        raise NotImplementedError("speculative decoding is not supported")


def is_pruned(pool) -> bool:
    """Whether a QSA backend's pool holds pruned rows."""
    return isinstance(pool, HybridLinearKVPool) and isinstance(
        pool.full_kv_pool, PrunedMHATokenToKVPool
    )


def layer_basis(pool, layer_id: int) -> KVBasis:
    """The trained basis of model layer `layer_id`; empty for Mustafar rows and native pools."""
    if not is_pruned(pool):
        return KVBasis()
    return pool.full_kv_pool.bases[pool.full_attention_layer_id_mapping[layer_id]]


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
    """E4M3 K and V of every request's context, one after another; with `marks`, only marked blocks.

    They stay E4M3, as in native's cache. Converting them here, once, makes the attention kernel
    faster, but native could do that too, so it would not be a gain of pruning.
    """
    shape = (total, k.shape[1], HEAD_DIM)
    out_k, out_v = (
        torch.empty(shape, dtype=torch.float8_e4m3fn, device=k.device) for _ in range(2)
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
            )
        )
        row += rows
    return outputs[0] if len(outputs) == 1 else torch.cat(outputs)
