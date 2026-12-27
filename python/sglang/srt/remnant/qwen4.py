"""Pruned full-attention K/V of Qwen4: the pool stores it, the QSA backend unpacks it.

Attention reads at most 2,051 tokens a query, so both prefill and decode unpack the tokens they
need to E4M3 and then run native's kernels.

Author: Winston Cai.
"""

from typing import Optional

import torch

from sglang.kernels.ops.kvcache.qsa_pruned_rows import (
    HEAD_DIM,
    row_bytes,
    store_pruned_rows,
    unpack_pruned_rows,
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
) -> tuple[torch.Tensor, torch.Tensor]:
    """E4M3 K and V of every request's whole context, one request after another."""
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
    )
    return out_k, out_v
