"""GLM-5.3 Flash Remnant producer and attention dispatch.

Author: Winston Cai.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from .glm_config import LATENT_DIM, SELECTION_COLUMNS


@dataclass(frozen=True)
class PackedCache:
    """Pool-owned uint8 [slots, keep_count] and MSB-first uint64 [slots, 8]."""

    values: torch.Tensor
    bitmaps: torch.Tensor


def normalize_and_store(
    raw: torch.Tensor,
    norm: torch.nn.Module,
    loc: torch.Tensor,
    values: torch.Tensor,
    bitmaps: torch.Tensor,
    *,
    first_slot: int = 0,
) -> torch.Tensor:
    from sglang.kernels.ops.attention.dsa.remnant import remnant_store

    raw = raw.reshape(-1, LATENT_DIM)
    if (
        raw.dtype != torch.bfloat16
        or raw.stride(-1) != 1
        or norm.weight.dtype != torch.bfloat16
        or norm.weight.shape != (LATENT_DIM,)
        or loc.dtype != torch.int64
        or loc.numel() != raw.shape[0]
        or values.ndim != 2
        or values.dtype != torch.uint8
        or bitmaps.dtype != torch.uint64
        or bitmaps.shape != (values.shape[0], 8)
        or not values.is_contiguous()
        or not bitmaps.is_contiguous()
    ):
        raise ValueError(
            "Invalid GLM Remnant BF16 latents, RMSNorm weights, locations or cache planes"
        )
    if not raw.shape[0]:
        return raw
    return remnant_store(values.shape[1])(
        raw,
        norm.weight.contiguous(),
        loc.reshape(-1).contiguous(),
        values,
        bitmaps,
        norm.variance_epsilon,
        first_slot,
    )


def attention(
    q: torch.Tensor, cache: PackedCache, indices: torch.Tensor, sm_scale: float
) -> torch.Tensor:
    from sglang.kernels.ops.attention.dsa.remnant import remnant_attention

    if indices.shape[-1] != SELECTION_COLUMNS:
        raise ValueError(
            f"GLM Remnant expects {SELECTION_COLUMNS} padded history/tail columns"
        )
    return remnant_attention(q, cache.values, cache.bitmaps, indices, sm_scale)
