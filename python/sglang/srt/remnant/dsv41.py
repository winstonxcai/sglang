"""DeepSeek-V4.1 pruned compressed cache: native pages with narrower rows, expanded before attention.

Author: Winston Cai.
"""

from typing import Optional

import torch

from sglang.kernels.ops.attention.dsv4.remnant_rows import (
    expand_remnant_pages,
    expand_remnant_rows,
    store_remnant_rows,
)
from sglang.srt.mem_cache.deepseek_v4_memory_pool import DeepSeekV4SingleKVPool


def row_bytes(keep_count: int) -> int:
    """E4M3 codes, the 64-byte bitmap and one scale per 64 coordinates."""
    return keep_count + 64 + 8


class RemnantKVPool(DeepSeekV4SingleKVPool):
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
        )

    def expand_pages(
        self, layer_id: int, slots: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return expand_remnant_pages(
            self.kv_buffer[layer_id],
            slots,
            page_size=self.page_size,
            keep_count=self.keep_count,
        )
