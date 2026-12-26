"""GLM-5.3-Flash pruned MLA rows: the producer writes them, native TileLang attention reads them.

Author: Winston Cai.
"""

import torch

from sglang.srt.mem_cache.memory_pool import DSATokenToKVPool


def normalize_and_store(
    pool, layer_id: int, raw: torch.Tensor, norm: torch.nn.Module, loc: torch.Tensor
) -> torch.Tensor:
    """RMSNorm of `raw` after pruning it, stored at `loc`. Pruning needs the raw magnitudes."""
    from sglang.kernels.ops.attention.dsa.remnant import remnant_normalize_and_store

    return remnant_normalize_and_store(
        raw, norm.weight, norm.variance_epsilon, loc, pool.get_key_buffer(layer_id)
    )


class RemnantDSATokenToKVPool(DSATokenToKVPool):
    """Native pool with `kv_cache_dim` narrowed to the kept bytes and the bitmap."""

    def _create_buffers(self) -> None:
        # A narrowed row is still raw FP8: no per-block scales, no one-shot dequantizer.
        self.dsa_kv_cache_store_fp8 = False
        super()._create_buffers()

    def set_mla_kv_buffer(self, *args, **kwargs) -> None:
        """`normalize_and_store` already wrote these rows."""
