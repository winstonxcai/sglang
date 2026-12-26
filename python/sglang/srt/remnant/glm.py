"""GLM-5.3-Flash pruned MLA rows: the producer writes them, native TileLang attention reads them.

Author: Winston Cai.
"""

from contextlib import nullcontext
from typing import Sequence

import torch

from sglang.srt.constants import GPU_MEMORY_TYPE_KV_CACHE
from sglang.srt.mem_cache.memory_pool import DSATokenToKVPool
from sglang.srt.remnant.rotation import keep_counts


def normalize_and_store(
    pool, layer_id: int, raw: torch.Tensor, norm: torch.nn.Module, loc: torch.Tensor
) -> torch.Tensor:
    """RMSNorm of `raw` after pruning it, stored at `loc`. Pruning needs the raw magnitudes.

    With a trained rotation the whole row is normalized first and pruned in the rotated basis.
    """
    from sglang.kernels.ops.attention.dsa.remnant import (
        remnant_normalize_and_store,
        rotated_store,
    )

    rotation = getattr(norm, "rotation", None)
    if rotation is not None:
        cache = pool.get_key_buffer(layer_id)
        return rotated_store(norm(raw), loc, cache, **rotation._asdict())
    return remnant_normalize_and_store(
        raw, norm.weight, norm.variance_epsilon, loc, pool.get_key_buffer(layer_id)
    )


def row_widths(layers: Sequence[int], survivors: int) -> list[int]:
    """Bytes of a row in each of `layers`: E4M3 codes and the 64-byte bitmap."""
    return [count + 64 for count in keep_counts(layers, survivors)]


class RemnantDSATokenToKVPool(DSATokenToKVPool):
    """Native pool with each layer's rows narrowed to the kept bytes and the bitmap."""

    def __init__(self, *args, row_widths: Sequence[int], **kwargs) -> None:
        self.row_widths = row_widths  # one per layer of this pool
        super().__init__(*args, **kwargs)

    def _create_buffers(self) -> None:
        # A narrowed row is still raw FP8: no per-block scales, no one-shot dequantizer.
        self.dsa_kv_cache_store_fp8 = False
        region = self.memory_saver_adapter.region(GPU_MEMORY_TYPE_KV_CACHE)
        mem_pool = self.custom_mem_pool
        with region, torch.cuda.use_mem_pool(mem_pool) if mem_pool else nullcontext():
            self.kv_buffer = [
                torch.zeros(
                    (self.size + self.page_size, 1, width),
                    dtype=self.store_dtype,
                    device=self.device,
                )
                for width in self.row_widths
            ]

    def set_mla_kv_buffer(self, *args, **kwargs) -> None:
        """`normalize_and_store` already wrote these rows."""
