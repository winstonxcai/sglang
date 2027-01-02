"""Pruned full-attention K/V of Inkling 2, for ``--kv-cache-format mustafar`` and ``attune``.

Each KV head's key and value is a 128-value vector that keeps a quarter of the layer's count
of 512: without a rotation, the same number from each group of 16 coordinates. The sliding-window layers stay native MXFP8. The FlashAttention backend reads the rows
where it reads native's: prefill unpacks the pages it needs into the pool's BF16 workspace, and
decode reads the rows in place. Grouped vectors stay in their stored order in the workspace, so
prefill reorders its queries and outputs, which are far fewer.

Attune stores the vectors in a trained basis, one per layer, KV head, and key or value. Scores
are ``(q @ D_k) @ stored_k``, and the output is ``attention(stored_v) @ D_v.T``. The model
scales queries and gates outputs per value, so neither product folds into its weights.

Author: Winston Cai.
"""

from contextlib import nullcontext
from typing import NamedTuple, Optional, Sequence

import torch
from sglang.kernels.ops.kvcache.inkling2_pruned_rows import (
    HEAD_DIM,
    natural_order,
    store_pruned_vectors,
    stored_order,
    vector_bytes,
)
from sglang.kernels.ops.kvcache.mxfp8_quant_store_kv import quant_store_kv_mxfp8
from sglang.srt.constants import GPU_MEMORY_TYPE_KV_CACHE
from sglang.srt.mem_cache.memory_pool import (
    MHATokenToKVPool,
    MHATokenToKVPoolMXFP8,
    unwrap_write_loc,
)
from sglang.srt.remnant.rotation import LayerMask, layer_masks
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


def vector_sizes(masks: Sequence[Optional[LayerMask]]) -> list[int]:
    """Bytes of one stored key or value vector in each layer."""
    survivors = get_model().kv_cache_survivors
    return [
        vector_bytes((mask.keep_count if mask else survivors) // VECTORS_PER_COUNT)
        for mask in masks
    ]


def _rotate(x: torch.Tensor, rotation: torch.Tensor) -> torch.Tensor:
    """``x @ rotation`` in FP32: x [..., query heads, 128], rotation [KV heads, 128, 128].

    Consecutive query heads share a KV head.
    """
    kv_heads = rotation.shape[0]
    grouped = x.reshape(-1, kv_heads, x.shape[-2] // kv_heads, HEAD_DIM).transpose(0, 1)
    rotated = grouped.reshape(kv_heads, -1, HEAD_DIM).float() @ rotation
    return rotated.view(grouped.shape).transpose(0, 1).reshape(x.shape)


class PrunedKVLayer(NamedTuple):
    """One layer's trained basis on this rank, each [2 (key, value), KV heads, ...]; or None."""

    encoder: Optional[torch.Tensor] = None  # E.T: ``stored = vector @ encoder``
    selection: Optional[torch.Tensor] = None  # factor on |feature| before pruning
    decoder: Optional[torch.Tensor] = None  # D

    @classmethod
    def from_mask(
        cls, mask: Optional[LayerMask], heads: slice, device
    ) -> "PrunedKVLayer":
        if mask is None:
            return cls()
        encoder, decoder, bias = (
            x[:, heads].to(device) for x in (mask.encoder, mask.decoder, mask.bias)
        )
        return cls(encoder.mT.contiguous(), bias.exp().contiguous(), decoder)

    @property
    def grouped(self) -> bool:
        """Whether the vectors keep the same number of values in each group of 16 coordinates."""
        return self.decoder is None

    def prefill_query(self, q: torch.Tensor) -> torch.Tensor:
        """Queries [..., query heads, 128] as the unpacked keys are: in their basis and order."""
        return stored_order(q) if self.grouped else self.rotate_query(q)

    def restore_prefill_output(self, output: torch.Tensor) -> torch.Tensor:
        """Attention outputs [..., query heads, 128] over unpacked values, as the model wants them."""
        return natural_order(output) if self.grouped else self.restore_output(output)

    def rotate_query(self, q: torch.Tensor) -> torch.Tensor:
        """Queries [..., query heads, 128] in the basis of the stored keys."""
        if self.decoder is None:
            return q
        return _rotate(q, self.decoder[0]).to(q.dtype)

    def restore_output(self, output: torch.Tensor) -> torch.Tensor:
        """Attention outputs [..., query heads, 128] from the basis of the stored values."""
        if self.decoder is None:
            return output
        return _rotate(output, self.decoder[1].mT).to(output.dtype)


def _slot_copies_unsupported(self, *args, **kwargs):
    raise NotImplementedError("pages by head can only be copied whole")


class HeadMajorMXFP8KVPool(MHATokenToKVPoolMXFP8):
    """Native's MXFP8 pool with the codes of a page one KV head after another, as pruned pages
    are. Part of the control (``inkling2_mxfp8_decode_sm90``): native's full-attention layers get
    the pruned cache's page layout, which has nothing to do with pruning. Buffers keep their
    shapes, [slots, heads, 128], so only the store and the two readers know the difference.
    """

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
        assert self.mxfp8_sf_interleaved and self.head_dim == HEAD_DIM
        loc, _, _ = unwrap_write_loc(loc_info)
        maybe_detect_oob(
            loc, 0, self.size + self.page_size, "set_kv_buffer (MXFP8 by head)"
        )
        layer_id = layer.layer_id if layer_id_override is None else layer_id_override
        index = layer_id - self.start_layer
        quant_store_kv_mxfp8(
            cache_k.view(-1, self.head_num, HEAD_DIM),
            cache_v.view(-1, self.head_num, HEAD_DIM),
            loc,
            self.k_buffer[index],
            self.v_buffer[index],
            self.k_scale_buffer[index],
            self.v_scale_buffer[index],
            page_size=self.page_size,
            by_head=True,
        )

    move_kv_cache = get_cpu_copy = load_cpu_copy = _slot_copies_unsupported


class PrunedVectorKVPool(MHATokenToKVPool):
    """Native pool whose key and value vectors are a bitmap and the kept E4M3 codes.

    `dq_k_buffer` and `dq_v_buffer` are the BF16 workspace that native's MXFP8 pool also has.
    """

    def __init__(
        self, *args, layer_ids: Sequence[int], kv_heads: int, **kwargs
    ) -> None:
        self.masks = server_masks(kv_heads, layer_ids)
        super().__init__(*args, **kwargs)
        assert self.head_dim == self.v_head_dim == HEAD_DIM
        first = get_parallel().attn_tp_rank * self.head_num
        heads = slice(first, first + self.head_num)
        self.pruned_layers = [
            PrunedKVLayer.from_mask(mask, heads, self.device) for mask in self.masks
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
                    for size in vector_sizes(self.masks)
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

    def pruned_layer(self, layer_id: int) -> PrunedKVLayer:
        return self.pruned_layers[layer_id - self.start_layer]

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

    # A page holds one KV head after another, so a slot is not one run of bytes.
    move_kv_cache = get_cpu_copy = load_cpu_copy = _slot_copies_unsupported
