"""Trained rotations of DeepSeek-V4, V4.1 and GLM-5.3 caches, for ``--kv-cache-mask-profile``.

A profile has one rotation per layer that owns compressed rows: V4's ratio-4 layers, and V4.1's
kv_source layers, whose rows the layers after them read too. Every reader works in the owner's basis.
GLM has one per full-attention layer.

A layer stores its rows in a trained basis: ``key = [D stored, stored_rope]``. Scores and
attention outputs are unchanged when each head's 448 non-RoPE rows of ``wq_b`` are multiplied
by ``D.T`` and the matching columns of ``wo_a`` by ``D``, so attention itself is native's.
GLM's rows have no RoPE, so D covers all 512 values and is folded into ``w_kc`` and ``w_vc``.

Author: Winston Cai.
"""

import functools
import hashlib
import io
import logging
from pathlib import Path
from typing import Any, NamedTuple, Sequence

import torch

from sglang.kernels.ops.attention.dsv4.rotated_rows import NOPE_DIM, write_encoder
from sglang.srt.runtime_context import get_model

logger = logging.getLogger(__name__)

FORMAT = "remnant-rotation-mask-v1"  # written by training/methods/rotation/export.py
HEAD_DIM = 512
E4M3_MAX = 448.0


class LayerMask(NamedTuple):
    """One layer's rotation. E and D are [448, 448], or [512, 512] on GLM."""

    keep_count: int
    encoder: torch.Tensor  # E, applied to compressed rows when they are written
    decoder: torch.Tensor  # D, orthogonal
    bias: torch.Tensor  # [512], added to log|feature| before the largest are kept


class RowWriter(NamedTuple):
    """What the rotated stores need of one layer."""

    encoder: torch.Tensor
    selection: torch.Tensor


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
    for layer, mask in masks.items():
        dim = mask.decoder.shape[0]
        if dim not in (NOPE_DIM, HEAD_DIM):
            raise ValueError(f"mask profile layer {layer}: decoder has {dim} rows")
        for name, shape in (
            ("encoder", (dim, dim)),
            ("decoder", (dim, dim)),
            ("bias", (HEAD_DIM,)),
        ):
            value = getattr(mask, name)
            if value.dtype != torch.float32 or value.shape != shape:
                raise ValueError(
                    f"mask profile layer {layer}: {name} is not FP32 {shape}"
                )
            if not value.isfinite().all():
                raise ValueError(f"mask profile layer {layer}: {name} is not finite")
        gram = mask.decoder.double().T @ mask.decoder.double()
        if (gram - torch.eye(dim, dtype=torch.float64)).abs().max() > 1e-3:
            raise ValueError(f"mask profile layer {layer}: decoder is not orthogonal")
    return masks


def layer_masks() -> dict[int, LayerMask]:
    """This server's masks by absolute layer; empty without a profile."""
    args = get_model()
    if args.kv_cache_mask_profile is None:
        return {}
    return load_masks(args.kv_cache_mask_profile, args.kv_cache_mask_profile_sha256)


def layer_survivors(pairs: str | None) -> dict[int, int]:
    """``--kv-cache-layer-survivors`` by layer. Raises ValueError if it is malformed."""
    counts = {}
    for pair in pairs.split(",") if pairs else ():
        layer, _, count = pair.partition("=")
        if int(layer) in counts:
            raise ValueError(f"layer {int(layer)} is given twice")
        counts[int(layer)] = int(count)
    return counts


def keep_counts(layers: Sequence[int], keep_count: int) -> list[int]:
    """What each of `layers` keeps: its own count from the launch, or `keep_count`."""
    counts = layer_survivors(get_model().kv_cache_layer_survivors)
    counts |= {layer: mask.keep_count for layer, mask in layer_masks().items()}
    return [counts.get(layer, keep_count) for layer in layers]


def rotated_dim(config: Any) -> int:
    """How many of a row's 512 values the rotation mixes: all of them but the RoPE part."""
    return HEAD_DIM if config.model_type == "glm5_next_text" else NOPE_DIM


def mask_owners(config: Any) -> dict[int, int]:
    """Each layer that reads maskable rows, and the layer that owns them."""
    if config.model_type == "glm5_next_text":
        types = config.layer_types
        return {i: i for i, t in enumerate(types) if t == "deepseek_sparse_attention"}
    ratios = config.compress_ratios
    sources = getattr(config, "kv_source_layer_ids", ())
    owners = {}
    for layer in range(config.num_hidden_layers):
        if ratios[layer] == 4:
            owners[layer] = layer
        elif ratios[layer] in (1, 2):  # the pool's `source_layer_of`
            owners[layer] = max(
                i for i in sources if i <= layer and ratios[i] == ratios[layer]
            )
    return owners


def finished_row_writer(mask: LayerMask, device: torch.device) -> RowWriter:
    """The writer of rows that are normalized already."""
    ones = torch.ones(HEAD_DIM, device=device)
    return RowWriter(
        encoder=write_encoder(mask.encoder.to(device), ones),
        selection=mask.bias.to(device).exp(),
    )


def dequantize_blocks(codes: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """FP64 weight of E4M3 codes with one scale per square block."""
    block = codes.shape[0] // scales.shape[0]
    scales = scales.double().repeat_interleave(block, 0).repeat_interleave(block, 1)
    return codes.double() * scales


def quantize_blocks(
    weight: torch.Tensor, block: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """E4M3 codes and power-of-two FP32 scales, one per `block` x `block` tile."""
    blocks = weight.unflatten(1, (-1, block)).unflatten(0, (-1, block))
    peak = blocks.abs().amax(dim=(1, 3), keepdim=True).clamp_min(1e-30)
    scales = torch.exp2(torch.ceil(torch.log2(peak / E4M3_MAX)))
    codes = (blocks / scales).float().to(torch.float8_e4m3fn)
    return codes.reshape(weight.shape), scales[:, 0, :, 0].float()


def fold_query_weight(weight: torch.Tensor, decoder: torch.Tensor) -> torch.Tensor:
    """FP64 `wq_b` [heads * 512, rank] with D.T on each head's 448 non-RoPE rows."""
    heads = weight.double().unflatten(0, (-1, HEAD_DIM))
    folded = decoder.double().T @ heads[:, :NOPE_DIM]
    return torch.cat((folded, heads[:, NOPE_DIM:]), dim=1).flatten(0, 1)


def fold_output_weight(weight: torch.Tensor, decoder: torch.Tensor) -> torch.Tensor:
    """FP64 `wo_a` [rank, heads * 512] with D on each head's 448 non-RoPE columns."""
    heads = weight.double().unflatten(1, (-1, HEAD_DIM))
    folded = heads[..., :NOPE_DIM] @ decoder.double()
    return torch.cat((folded, heads[..., NOPE_DIM:]), dim=2).flatten(1, 2)


def fold_attention(attn: torch.nn.Module, mask: LayerMask) -> None:
    """Move one layer's attention into its mask's basis, on freshly loaded weights.

    `wq_b` goes back to block FP8. `wo_a` stays BF16 and takes native's BF16 path, because
    rounding it to FP8 again costs about 5% of attention-output error on the trained masks.
    """
    wq_b, wo_a = attn.wq_b, attn.wo_a
    if getattr(attn, "is_rotated", False):
        raise RuntimeError(f"layer {attn.layer_id} is already rotated")
    attn.is_rotated = True
    if (
        wq_b.weight.dtype != torch.float8_e4m3fn
        or wq_b.weight_scale_inv.dtype != torch.float32
    ):
        raise ValueError("--kv-cache-mask-profile needs a block-FP8 checkpoint")
    decoder = mask.decoder.to(wq_b.weight.device)
    weight = dequantize_blocks(wq_b.weight.data, wq_b.weight_scale_inv.data)
    block = wq_b.weight.shape[0] // wq_b.weight_scale_inv.shape[0]
    codes, scales = quantize_blocks(fold_query_weight(weight, decoder), block)
    wq_b.weight.data.copy_(codes)
    wq_b.weight_scale_inv.data.copy_(scales)

    weight = wo_a.weight.data
    if attn.wo_a_fp8:
        weight = dequantize_blocks(weight, wo_a.weight_scale_inv.data)
        del wo_a.weight_scale_inv
        wo_a.quant_method = None
        attn.wo_a_fp8 = False
    folded = fold_output_weight(weight, decoder).to(torch.bfloat16)
    wo_a.weight = torch.nn.Parameter(folded, requires_grad=False)

    if attn.compress_ratio == 4:  # V4.1's pool holds its own writers
        norm_weight = attn.compressor.norm.weight.data
        attn.compressor.rotation = RowWriter(
            encoder=write_encoder(mask.encoder.to(norm_weight.device), norm_weight),
            selection=mask.bias.to(norm_weight.device).exp(),
        )


def fold_mla_attention(attn: torch.nn.Module, mask: LayerMask) -> None:
    """Move one GLM layer into its mask's basis: ``q @ w_kc @ D`` and ``D.T @ w_vc``.

    Starts from `kv_b_proj`, which keeps the checkpoint's weight, so folding twice is harmless.
    """
    weight = attn.kv_b_proj.weight.data
    if weight.dtype != torch.bfloat16:
        raise ValueError("--kv-cache-mask-profile needs a BF16 kv_b_proj")
    folded = weight.double() @ mask.decoder.to(weight.device).double()
    heads = folded.bfloat16().unflatten(
        0, (-1, attn.qk_nope_head_dim + attn.v_head_dim)
    )
    keys, values = heads.split([attn.qk_nope_head_dim, attn.v_head_dim], dim=1)
    # The memory layout that `DeepseekV2WeightLoaderMixin.post_load_weights` gives them.
    attn.w_kc = keys.transpose(1, 2).contiguous().transpose(1, 2)
    attn.w_vc = values.contiguous().transpose(1, 2)
    attn.kv_a_layernorm.rotation = finished_row_writer(mask, weight.device)


def fold_model(model: torch.nn.Module, config: Any) -> None:
    """Fold every layer of this pipeline stage that reads masked rows."""
    is_glm = config.model_type == "glm5_next_text"
    fold = fold_mla_attention if is_glm else fold_attention
    masks, owners = layer_masks(), mask_owners(config)
    layers = [i for i in owners if model.start_layer <= i < model.end_layer]
    for layer_id in layers:
        attn = model.layers[layer_id].self_attn
        fold(attn, masks[owners[layer_id]])
        attn._derived_weight_cache_error = (
            "Online weight updates are not supported with --kv-cache-mask-profile: its "
            "rotations are folded into the attention weights when they load."
        )
    if layers:
        logger.info("Folded the trained rotations of layers %s", layers)
