"""Pruned MLA rows of Hy4-Flash and Hy4.1-Flash, for native's sparse attention.

`PrunedLatentNorm` zeroes the coordinates that a row drops, `PrunedDSATokenToKVPool` stores the
rest, and the DSA backend unpacks the rows it needs and then runs native's kernels. Every layer
is pruned: the sliding-window layers also keep a row for each token.

Author: Winston Cai.
"""

from typing import TYPE_CHECKING, Any, Optional, Sequence

import torch

from sglang.kernels.ops.kvcache.mla_pruned_rows import (
    keep_largest,
    row_width,
    store_pruned_rows,
    unpack_pruned_rows,
)
from sglang.srt.configs.hy_v4_flash import SLIDING_ATTENTION
from sglang.srt.layers.layernorm import RMSNorm
from sglang.srt.mem_cache.memory_pool import DSATokenToKVPool, unwrap_write_loc
from sglang.srt.remnant.rotation import RowWriter, keep_counts

if TYPE_CHECKING:
    from sglang.srt.layers.attention.dsa_backend import DSAMetadata


class PrunedLatentNorm(RMSNorm):
    """`kv_a_layernorm` whose output has at most `keep_count` nonzeros a row.

    Mustafar prunes the raw latent and then normalizes it. With a trained `rotation`, the whole
    latent is normalized, rotated, and pruned in the trained basis.
    """

    def __init__(self, hidden_size: int, eps: float, *, keep_count: int) -> None:
        super().__init__(hidden_size, eps=eps)
        self.keep_count = keep_count
        self.rotation: Optional[RowWriter] = None  # set when the weights are folded

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.rotation is None:
            return super().forward(keep_largest(x, self.keep_count))
        features = super().forward(x).float() @ self.rotation.encoder
        return keep_largest(
            features.bfloat16(),
            self.keep_count,
            magnitudes=features.abs() * self.rotation.selection,
        )


def row_widths(layers: Sequence[int]) -> list[int]:
    """BF16 words of a cache row in each of `layers`."""
    return [row_width(count) for count in keep_counts(layers)]


class PrunedDSATokenToKVPool(DSATokenToKVPool):
    """Native pool with each layer's rows narrowed to a bitmap, the RoPE part and the kept values."""

    def __init__(
        self,
        *args: Any,
        row_widths: Sequence[int],
        window_layers: frozenset[int],
        window: int,
        **kwargs: Any,
    ) -> None:
        self.row_widths = row_widths  # one per layer of this pool
        self.window_layers = window_layers  # absolute layer ids
        self.window = window
        super().__init__(*args, **kwargs)

    def layer_row_width(self, layer_index: int) -> int:
        return self.row_widths[layer_index]

    def set_mla_kv_buffer(
        self,
        layer: Any,
        loc_info: Any,
        cache_k_nope: torch.Tensor,
        cache_k_rope: torch.Tensor,
        layer_id_override: Optional[int] = None,
    ) -> None:
        loc, _, _ = unwrap_write_loc(loc_info)
        self._check_physical_write_loc(loc_info, "set_mla_kv_buffer (pruned MLA)")
        self.detect_mla_write_oob(loc, "set_mla_kv_buffer (pruned MLA)")
        layer_id = layer.layer_id if layer_id_override is None else layer_id_override
        store_pruned_rows(
            self.kv_buffer[layer_id - self.start_layer], loc, cache_k_nope, cache_k_rope
        )


def pruned_pool_kwargs(config: Any, layers: Sequence[int]) -> dict[str, Any]:
    """`PrunedDSATokenToKVPool` arguments for a pool of `layers`; `config` is the text config."""
    types = config.layer_types
    return dict(
        row_widths=row_widths(layers),
        window_layers=frozenset(i for i in layers if types[i] == SLIDING_ATTENTION),
        window=config.sliding_window,
    )


def window_rows(
    seq_lens: Sequence[int],
    extend_lens: Sequence[int],
    window: int,
    device: torch.device,
) -> torch.Tensor:
    """Rows of the batch's concatenated contexts that its new tokens' windows reach."""
    rows, start = [], 0
    for seq_len, extend_len in zip(seq_lens, extend_lens, strict=True):
        first = max(seq_len - extend_len - window + 1, 0)
        rows.append(torch.arange(start + first, start + seq_len, device=device))
        start += seq_len
    return torch.cat(rows)


def unpack_contexts(
    pool: PrunedDSATokenToKVPool, layer_id: int, metadata: "DSAMetadata"
) -> torch.Tensor:
    """BF16 [sum of lengths, 1, 576]: every request's context, one after another.

    On a sliding-window layer, only the rows that the new tokens can select are filled.
    """
    cache, slots = pool.get_key_buffer(layer_id), metadata.page_table_1_flattened
    if layer_id not in pool.window_layers:
        return unpack_pruned_rows(cache, slots)
    rows = metadata.pruned_window_rows
    return unpack_pruned_rows(
        cache, slots[rows], num_rows=slots.shape[0], out_rows=rows
    )


def unpack_selected(
    cache: torch.Tensor, slots: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """The rows that a decode step selects, and `slots` [queries, topk] renumbered to them."""
    rows = torch.arange(slots.numel(), dtype=slots.dtype, device=slots.device)
    indices = torch.where(slots >= 0, rows.view_as(slots), -1)
    return unpack_pruned_rows(cache, slots.contiguous().view(-1)), indices
