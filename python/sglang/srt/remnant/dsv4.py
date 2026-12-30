"""DeepSeek-V4 and V4.1 pruned compressed caches: native pages with narrower rows, expanded before attention.

Author: Winston Cai.
"""

from functools import partial
from typing import Any, Callable, Optional, Sequence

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
from sglang.kernels.ops.attention.dsv4.rotated_rows import (
    store_rotated_finished_rows,
    store_rotated_rows,
)
from sglang.srt.layers.layernorm import RMSNorm
from sglang.srt.mem_cache.deepseek_v4_memory_pool import DeepSeekV4SingleKVPool
from sglang.srt.remnant.rotation import (
    LayerMask,
    RowWriter,
    finished_row_writer,
    keep_counts,
    layer_masks,
)


def row_bytes(keep_count: int) -> int:
    """E4M3 codes, the 64-byte bitmap and one scale per 64 coordinates."""
    return keep_count + 64 + 8


class RemnantKVPool(DeepSeekV4SingleKVPool):
    """V4.1's ratio-1 and ratio-2 caches, which receive finished rows."""

    rope: Optional[Rope] = None

    def __init__(
        self,
        *args,
        keep_counts: Sequence[int],
        masks: Sequence[Optional[LayerMask]] = (),
        **kwargs,
    ):
        # One of each per layer of this pool.
        self.keep_counts = keep_counts
        super().__init__(*args, **kwargs)
        self.writers = [
            None if mask is None else finished_row_writer(mask, self.device)
            for mask in masks
        ]

    def _create_buffers(self) -> None:
        self._widths = map(row_bytes, self.keep_counts)
        super()._create_buffers()

    def create_buffer(self, *, num_pages: int) -> torch.Tensor:
        return torch.zeros(
            num_pages,
            self.page_size * next(self._widths),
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
        writer = self.writers[layer_id]
        store = store_remnant_rows
        if writer is not None:
            store = partial(store_rotated_finished_rows, **writer._asdict())
        store(
            cache_k,
            self.kv_buffer[layer_id],
            loc,
            page_size=self.page_size,
            keep_count=self.keep_counts[layer_id],
        )

    def expand_rows(
        self, layer_id: int, slots: torch.Tensor, out: torch.Tensor
    ) -> None:
        expand_remnant_rows(
            self.kv_buffer[layer_id],
            slots,
            out,
            page_size=self.page_size,
            keep_count=self.keep_counts[layer_id],
            rope=self.rope,
        )

    def expand_pages(
        self, layer_id: int, slots: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return expand_remnant_pages(
            self.kv_buffer[layer_id],
            slots,
            page_size=self.page_size,
            keep_count=self.keep_counts[layer_id],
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
        rotation: Optional[RowWriter] = None,
    ) -> None:
        # A layer compresses before it attends, so its reads see its own table.
        self.rope = torch.view_as_real(freqs_cis).flatten(-2), self.positions
        if rotation is None:
            store = partial(norm_store_remnant_rows, norm_weight=norm.weight)
        else:  # the encoder includes the norm weight
            store = partial(store_rotated_rows, **rotation._asdict())
        store(
            latents,
            plan,
            self.kv_buffer[layer_id],
            self.positions,
            norm_eps=norm.variance_epsilon,
            out_loc=out_loc,
            page_size=self.page_size,
            keep_count=self.keep_counts[layer_id],
        )


class SharedPages:
    """Unpacks a decode step's rows once for all the layers that read them.

    Between two V4.1 index sources, every layer reads the same rows of the same owner. Native
    reads its cache in place, so only pruned rows have a copy to share.
    """

    def __init__(self, config: Any) -> None:
        self.sources = set(getattr(config, "index_source_layer_ids", ()))
        self.num_layers = config.num_hidden_layers
        self.pages: Optional[tuple[torch.Tensor, torch.Tensor]] = None

    def expand(
        self, layer_id: int, pool: RemnantKVPool, source: int, slots: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """`pool.expand_pages` of the rows that `layer_id` reads. Layers come in order."""
        if not self.sources:  # each V4 layer selects from its own rows
            return pool.expand_pages(source, slots)
        if layer_id in self.sources or self.pages is None:
            self.pages = pool.expand_pages(source, slots)
        pages = self.pages
        # The last reader lets go, so a CUDA graph can reuse the memory for the next copy.
        if layer_id + 1 in self.sources or layer_id + 1 == self.num_layers:
            self.pages = None
        return pages


def pool_classes(
    sources_by_ratio: dict[int, list[int]], keep_count: int
) -> dict[int, Callable]:
    """The pruned pool of each compress ratio; the others stay native."""
    masks = layer_masks()
    classes = {4: RemnantC4KVPool}
    for ratio in (1, 2):
        owners = sources_by_ratio.get(ratio, ())
        classes[ratio] = partial(RemnantKVPool, masks=[masks.get(i) for i in owners])
    return {
        ratio: partial(
            cls, keep_counts=keep_counts(sources_by_ratio.get(ratio, ()), keep_count)
        )
        for ratio, cls in classes.items()
    }
