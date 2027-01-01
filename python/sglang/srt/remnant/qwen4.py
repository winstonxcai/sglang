"""Pruned full-attention K/V of Qwen4: the pool stores it, the QSA backend reads it in place.

Author: Winston Cai.
"""

from typing import Optional

import torch
from sglang.kernels.ops.kvcache.qsa_pruned_rows import (
    HEAD_DIM,
    row_bytes,
    store_pruned_rows,
)
from sglang.srt.mem_cache.memory_pool import (
    HybridLinearKVPool,
    MHATokenToKVPool,
    unwrap_write_loc,
)
from sglang.srt.utils.async_probe import maybe_detect_oob


def vector_bytes(survivors: int) -> int:
    """Bytes of one head's key, or value. `survivors` counts both: half are kept in each."""
    return row_bytes(survivors // 2)


def mean_shape(model_config) -> tuple[int, int]:
    """[KV heads, values] of one layer's mean key, or value."""
    return model_config.get_total_num_kv_heads(), HEAD_DIM


class PrunedMHATokenToKVPool(MHATokenToKVPool):
    """Native pool whose key and value vectors are narrowed to a bitmap and the kept codes.

    With `means` [layers, key and value, heads, 256] the rows hold differences from them, and
    whoever reads the values adds `value_mean`.
    """

    def __init__(
        self, *args, survivors: int, means: Optional[torch.Tensor] = None, **kwargs
    ) -> None:
        self.vector_bytes = vector_bytes(survivors)
        super().__init__(*args, **kwargs)
        if means is not None:
            shape = (self.layer_num, 2, self.head_num, HEAD_DIM)
            assert means.shape == shape, (means.shape, shape)
            means = means.to(self.device)
        self.means = means

    def value_mean(self, index: int) -> Optional[torch.Tensor]:
        """[heads, 256] to add to the output of attention over the pool's layer `index`."""
        return None if self.means is None else self.means[index, 1]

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
        index = layer_id - self.start_layer
        for part, (values, buffers) in enumerate(
            ((cache_k, self.k_buffer), (cache_v, self.v_buffer))
        ):
            values = values.view(-1, self.head_num, HEAD_DIM)
            if self.means is not None:
                values = (values - self.means[index, part]).to(values.dtype)
            store_pruned_rows(values, loc, buffers[index])

    def set_kv_buffer_prefix_valid(self, *args, **kwargs) -> None:
        raise NotImplementedError("speculative decoding is not supported")


def is_pruned(pool) -> bool:
    """Whether a QSA backend's pool holds pruned rows."""
    return isinstance(pool, HybridLinearKVPool) and isinstance(
        pool.full_kv_pool, PrunedMHATokenToKVPool
    )
