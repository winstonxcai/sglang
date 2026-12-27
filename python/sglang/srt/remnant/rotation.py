"""Trained rotations of MLA cache rows, for ``--kv-cache-mask-profile``.

A profile has one rotation per layer: E encodes a row when it is written, and D is orthogonal
with ``row ~ D @ stored``. Attention reads the stored rows directly, because D is folded into
``w_kc`` and ``w_vc``: scores ``q @ w_kc @ row`` and values ``w_vc @ row`` are linear in the row.

Author: Winston Cai.
"""

import functools
import hashlib
import io
import logging
from pathlib import Path
from typing import NamedTuple, Sequence

import torch

from sglang.kernels.ops.kvcache.mla_pruned_rows import LATENT_DIM
from sglang.srt.runtime_context import get_model

logger = logging.getLogger(__name__)

FORMAT = "remnant-rotation-mask-v1"  # written by run-barry's training/methods/rotation


class LayerMask(NamedTuple):
    """One layer's rotation."""

    keep_count: int
    encoder: (
        torch.Tensor
    )  # E [512, 512], applied to normalized rows when they are written
    decoder: torch.Tensor  # D [512, 512], orthogonal
    bias: torch.Tensor  # [512], added to log|feature| before the largest are kept


class RowWriter(NamedTuple):
    """What a layer's norm needs to write rows in the trained basis."""

    encoder: torch.Tensor  # ``features = normalized @ encoder``
    selection: torch.Tensor  # factor on |feature| before the largest are kept


@functools.lru_cache(maxsize=1)
def load_masks(path: str, sha256: str) -> dict[int, LayerMask]:
    """The profile's masks by layer, on the CPU. Raises ValueError if it is not usable."""
    data = Path(path).read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    if digest != sha256:
        raise ValueError(f"mask profile hash is {digest}, expected {sha256}")
    profile = torch.load(io.BytesIO(data), map_location="cpu", weights_only=True)
    if profile.get("format") != FORMAT:
        raise ValueError(f"mask profile format must be {FORMAT}")
    masks = {layer: LayerMask(**mask) for layer, mask in profile["layers"].items()}
    square = (LATENT_DIM, LATENT_DIM)
    for layer, mask in masks.items():
        for name, shape in (
            ("encoder", square),
            ("decoder", square),
            ("bias", (LATENT_DIM,)),
        ):
            value = getattr(mask, name)
            if value.dtype != torch.float32 or value.shape != shape:
                raise ValueError(
                    f"mask profile layer {layer}: {name} is not FP32 {shape}"
                )
            if not value.isfinite().all():
                raise ValueError(f"mask profile layer {layer}: {name} is not finite")
        gram = mask.decoder.double().T @ mask.decoder.double()
        identity = torch.eye(LATENT_DIM, dtype=torch.float64)
        if (gram - identity).abs().max() > 1e-3:
            raise ValueError(f"mask profile layer {layer}: decoder is not orthogonal")
    return masks


def layer_masks() -> dict[int, LayerMask]:
    """This server's masks by absolute layer; empty without a profile."""
    args = get_model()
    if args.kv_cache_mask_profile is None:
        return {}
    return load_masks(args.kv_cache_mask_profile, args.kv_cache_mask_profile_sha256)


def keep_counts(layers: Sequence[int]) -> list[int]:
    """What each of `layers` keeps: its trained mask's count, or --kv-cache-survivors."""
    masks = layer_masks()
    if masks:
        return [masks[layer].keep_count for layer in layers]
    return [get_model().kv_cache_survivors] * len(layers)


def fold_attention(attn: torch.nn.Module, mask: LayerMask) -> None:
    """Move one layer into its mask's basis: ``q @ w_kc @ D`` and ``D.T @ w_vc``.

    Starts from `kv_b_proj`, which keeps the checkpoint's weight, and writes in place, so it can
    run again after a weight update.
    """
    weight = attn.kv_b_proj.weight.data
    if weight.dtype != torch.bfloat16:
        raise ValueError("--kv-cache-mask-profile needs a BF16 kv_b_proj")
    folded = weight.double() @ mask.decoder.to(weight.device).double()
    keys, values = (
        folded.bfloat16()
        .unflatten(0, (-1, attn.qk_nope_head_dim + attn.v_head_dim))
        .split([attn.qk_nope_head_dim, attn.v_head_dim], dim=1)
    )
    attn.w_kc.copy_(keys)
    attn.w_vc.copy_(values.transpose(1, 2))
    attn.kv_a_layernorm.rotation = RowWriter(
        encoder=mask.encoder.to(weight.device).T.contiguous(),
        selection=mask.bias.to(weight.device).exp(),
    )


@torch.no_grad()
def fold_model(model: torch.nn.Module) -> None:
    """Fold every layer of this pipeline stage."""
    masks = layer_masks()
    for layer_id in range(model.start_layer, model.end_layer):
        fold_attention(model.layers[layer_id].self_attn, masks[layer_id])
    logger.info(
        "Folded the trained rotations of layers %d to %d",
        model.start_layer,
        model.end_layer - 1,
    )
