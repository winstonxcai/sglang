"""DeepSeek-V4 and V4.1 pruned compressed caches: native pages with narrower rows, expanded before attention.

Author: Winston Cai.
"""

from functools import partial
from typing import Callable, Optional

import torch

from sglang.kernels.ops.attention.dsv4.compress import (
    CompressorDecodePlan,
    CompressorPrefillPlan,
)
from sglang.kernels.ops.attention.dsv4.remnant_rows import (
    Rope,
    expand_remnant_pages,
    expand_remnant_rows,
    norm_store_remnant_rows,
    store_remnant_rows,
)
from sglang.srt.layers.layernorm import RMSNorm
from sglang.srt.mem_cache.deepseek_v4_memory_pool import DeepSeekV4SingleKVPool


def row_bytes(keep_count: int) -> int:
    """E4M3 codes, the 64-byte bitmap and one scale per 64 coordinates."""
    return keep_count + 64 + 8


class RemnantKVPool(DeepSeekV4SingleKVPool):
    """V4.1's ratio-1 and ratio-2 caches, which receive finished rows."""

    rope: Optional[Rope] = None

    def __init__(self, *args, keep_count: int, **kwargs):
        self.keep_count = keep_count
        super().__init__(*args, **kwargs)

    def create_buffer(self, *, num_pages: int) -> torch.Tensor:
        self.kv_cache_total_dim = row_bytes(self.keep_count)
        self.bytes_per_page_padded = self.page_size * self.kv_cache_total_dim
        return torch.zeros(
            num_pages,
            self.bytes_per_page_padded,
            dtype=torch.uint8,
            device=self.device,
        )

    def set_key_buffer_fused(
        self,
        layer_id: int,
        loc: torch.Tensor,
        cache_k: torch.Tensor,
        freqs_cis: Optional[torch.Tensor] = None,
    ) -> None:
        assert freqs_cis is None, "magnitudes are compared after rotation"
        store_remnant_rows(
            cache_k,
            self.kv_buffer[layer_id],
            loc,
            page_size=self.page_size,
            keep_count=self.keep_count,
        )

    def expand_rows(
        self, layer_id: int, slots: torch.Tensor, out: torch.Tensor
    ) -> None:
        expand_remnant_rows(
            self.kv_buffer[layer_id],
            slots,
            out,
            page_size=self.page_size,
            keep_count=self.keep_count,
            rope=self.rope,
        )

    def expand_pages(
        self, layer_id: int, slots: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return expand_remnant_pages(
            self.kv_buffer[layer_id],
            slots,
            page_size=self.page_size,
            keep_count=self.keep_count,
            rope=self.rope,
        )


class RemnantC4KVPool(RemnantKVPool):
    """V4's ratio-4 cache. Its rows are pruned before RMSNorm and rotated when read."""

    def _create_buffers(self) -> None:
        super()._create_buffers()
        # Every layer writes the same slots, so they share one position per slot.
        num_slots = self.kv_buffer[0].shape[0] * self.page_size if self.kv_buffer else 0
        self.positions = torch.zeros(num_slots, dtype=torch.int32, device=self.device)

    def set_key_buffer_fused(self, *args, **kwargs) -> None:
        raise NotImplementedError("ratio-4 rows are stored by set_latents")

    def set_latents(
        self,
        layer_id: int,
        latents: torch.Tensor,
        plan: CompressorDecodePlan | CompressorPrefillPlan,
        norm: RMSNorm,
        freqs_cis: torch.Tensor,
        out_loc: torch.Tensor,
    ) -> None:
        # A layer compresses before it attends, so its reads see its own table.
        self.rope = torch.view_as_real(freqs_cis).flatten(-2), self.positions
        norm_store_remnant_rows(
            latents,
            plan,
            self.kv_buffer[layer_id],
            self.positions,
            norm_weight=norm.weight,
            norm_eps=norm.variance_epsilon,
            out_loc=out_loc,
            page_size=self.page_size,
            keep_count=self.keep_count,
        )


def pool_classes(keep_count: int) -> dict[int, Callable]:
    """The pruned pool of each compress ratio; the others stay native."""
    finished = partial(RemnantKVPool, keep_count=keep_count)
    return {
        1: finished,
        2: finished,
        4: partial(RemnantC4KVPool, keep_count=keep_count),
    }
