"""Pruned full-attention K/V of Inkling 2, for ``--kv-cache-format mustafar`` and ``attune``.

Each KV head's key and value is a 128-value vector that keeps a quarter of the layer's count
of 512. The sliding-window layers stay native MXFP8. The FlashAttention backend reads the rows
where it reads native's: prefill unpacks the pages it needs into the pool's BF16 workspace, and
decode reads the rows in place.

Attune stores the vectors in a trained basis, one per layer, KV head, and key or value. Scores
are ``(q @ D_k) @ stored_k``, and the output is ``attention(stored_v) @ D_v.T``. The model
scales queries and gates outputs per value, so neither product folds into its weights.

Author: Winston Cai.
"""

from contextlib import nullcontext
from typing import Optional, Sequence

import torch

from sglang.kernels.ops.kvcache.inkling2_pruned_rows import (
    HEAD_DIM,
    store_pruned_vectors,
    vector_bytes,
)
from sglang.srt.constants import GPU_MEMORY_TYPE_KV_CACHE
from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool, unwrap_write_loc
from sglang.srt.remnant.host import pruned_buffer_info
from sglang.srt.remnant.rotation import KVBasis, LayerMask, layer_masks
from sglang.srt.remnant.survivors import layer_survivors
from sglang.srt.runtime_context import get_model, get_parallel
from sglang.srt.utils.async_probe import maybe_detect_oob

VECTORS_PER_COUNT = 4  # a layer's count is of 512 values, a vector has 128


def mask_shape(kv_heads: int) -> tuple[int, int, int]:
    """Shape of a mask's bias: key and value, all KV heads of the model, coordinates."""
    return 2, kv_heads, HEAD_DIM


def server_masks(kv_heads: int, layers: Sequence[int]) -> list[Optional[LayerMask]]:
    """The trained mask of each cache layer, or None for each without a profile."""
    masks = layer_masks(mask_shape(kv_heads))
    return [masks[layer] if masks else None for layer in layers]


def vector_sizes(
    masks: Sequence[Optional[LayerMask]], layers: Sequence[int]
) -> list[int]:
    """Bytes of one stored key or value vector in each of these cache layers."""
    budget, survivors = layer_survivors(), get_model().kv_cache_survivors
    counts = [
        mask.keep_count if mask else budget[layer] if budget else survivors
        for mask, layer in zip(masks, layers, strict=True)
    ]
    return [vector_bytes(count // VECTORS_PER_COUNT) for count in counts]


class PrunedVectorKVPool(MHATokenToKVPool):
    """Native pool whose key and value vectors are a bitmap and the kept E4M3 codes.

    `dq_k_buffer` and `dq_v_buffer` are the BF16 workspace that native's MXFP8 pool also has.
    """

    def __init__(
        self, *args, layer_ids: Sequence[int], kv_heads: int, **kwargs
    ) -> None:
        self.masks = server_masks(kv_heads, layer_ids)
        self.vector_sizes = vector_sizes(self.masks, layer_ids)
        super().__init__(*args, **kwargs)
        assert self.head_dim == self.v_head_dim == HEAD_DIM
        first = get_parallel().attn_tp_rank * self.head_num
        heads = slice(first, first + self.head_num)
        self.pruned_layers = [
            KVBasis.from_mask(mask, heads, self.device) for mask in self.masks
        ]

    def _create_buffers(self) -> None:
        shape = (self.size + self.page_size, self.head_num)
        self.k_scale_buffer = self.v_scale_buffer = None
        self.native_k_scale_buffer = self.native_v_scale_buffer = None
        self.dq_k_buffer = self.dq_v_buffer = None
        with (
            self.memory_saver_adapter.region(GPU_MEMORY_TYPE_KV_CACHE),
            torch.cuda.use_mem_pool(self.custom_mem_pool)
            if self.enable_custom_mem_pool
            else nullcontext(),
        ):
            self.k_buffer, self.v_buffer = (
                [
                    torch.zeros(
                        (*shape, size), dtype=self.store_dtype, device=self.device
                    )
                    for size in self.vector_sizes
                ]
                for _ in range(2)
            )
            if self.layer_num:
                self.dq_k_buffer, self.dq_v_buffer = (
                    torch.zeros(
                        (*shape, HEAD_DIM), dtype=torch.bfloat16, device=self.device
                    )
                    for _ in range(2)
                )
        self._init_data_ptrs_and_strides()

    def pruned_layer(self, layer_id: int) -> KVBasis:
        return self.pruned_layers[layer_id - self.start_layer]

    def _mha_buffer_info(self):
        # HiCache moves whole pages, so the order of a page's bytes does not matter to it.
        return pruned_buffer_info(super()._mha_buffer_info(), self.head_num)

    def set_kv_buffer(
        self,
        layer,
        loc_info,
        cache_k: torch.Tensor,
        cache_v: torch.Tensor,
        k_scale: Optional[torch.Tensor] = None,
        v_scale: Optional[torch.Tensor] = None,
        layer_id_override: Optional[int] = None,
        dcp_kv_mask: Optional[torch.Tensor] = None,
    ) -> None:
        assert dcp_kv_mask is None and k_scale is None and v_scale is None
        loc, _, _ = unwrap_write_loc(loc_info)
        maybe_detect_oob(
            loc, 0, self.size + self.page_size, "set_kv_buffer (pruned vectors)"
        )
        layer_id = layer.layer_id if layer_id_override is None else layer_id_override
        index = layer_id - self.start_layer
        basis = self.pruned_layers[index]
        for part, (values, buffers) in enumerate(
            ((cache_k, self.k_buffer), (cache_v, self.v_buffer))
        ):
            store_pruned_vectors(
                values.view(-1, self.head_num, HEAD_DIM),
                loc,
                buffers[index],
                encoder=None if basis.encoder is None else basis.encoder[part],
                selection=None if basis.selection is None else basis.selection[part],
            )

    def set_kv_buffer_prefix_valid(self, *args, **kwargs) -> None:
        raise NotImplementedError("speculative decoding is not supported")

    def _slot_copies_unsupported(self, *args, **kwargs):
        # A page holds one KV head after another, so a slot is not one run of bytes.
        raise NotImplementedError("pruned vectors can only be copied in whole pages")

    move_kv_cache = get_cpu_copy = load_cpu_copy = _slot_copies_unsupported
