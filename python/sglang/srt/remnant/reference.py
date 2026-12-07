"""Pure Torch TopMag and rotation-mask row-format references.

Author: Winston Cai.

The producers run in FlashMLA and TileLang. These independent Torch references
compute selection from the original unmodified latent so ties and zeros retain
their original coordinate ordering.
"""

import torch

from . import config
from .bitmap import bitmap_to_mask, mask_to_bitmap


def topmag_keep_mask(latent: torch.Tensor, keep: float) -> torch.Tensor:
    """Exact-global TopMag keep-mask, bool [n, HEAD_DIM], True = keep.

    keep_k  = round(HEAD_DIM * keep)  retained coords per row
    prune_k = HEAD_DIM - keep_k       dropped coords per row
    Discard in ascending magnitude order, then ascending coordinate order.
    V4 C4 and GLM therefore retain the higher coordinates at the cutoff.
    """
    keep_k = int(round(config.HEAD_DIM * keep))
    prune_k = config.HEAD_DIM - keep_k
    mask = torch.ones(latent.shape, dtype=torch.bool, device=latent.device)
    if prune_k <= 0:
        return mask
    mag = latent.abs().float()
    idx = mag.argsort(dim=-1, stable=True)[..., :prune_k]
    # Advanced-index assignment with the Python scalar ``False`` triggers a
    # CPU-to-CUDA scalar copy, which CUDA graph capture rejects. scatter_
    # emits the same device-side mask update.
    mask.scatter_(dim=-1, index=idx, value=False)
    return mask


def _ue8m0_quantize(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Torch reference for SGLang's ceil-to-UE8M0 FP8 quantization."""
    if x.shape[0] == 0:
        return (
            torch.empty_like(x, dtype=torch.float8_e4m3fn),
            torch.empty((0, config.BITMAP_WORDS), dtype=torch.uint8, device=x.device),
        )
    tiles = x.float().reshape(-1, config.BITMAP_WORDS, config.TILE_SIZE)
    abs_max = tiles.abs().amax(dim=-1)
    raw_scale = abs_max.clamp_min(1.0e-4) / config.FP8_E4M3_MAX
    exponent = torch.ceil(torch.log2(raw_scale)).to(torch.int32)
    scale_codes = (exponent + 127).to(torch.uint8)
    scales = torch.exp2(exponent.float())
    quantized = torch.clamp(
        tiles / scales.unsqueeze(-1),
        -config.FP8_E4M3_MAX,
        config.FP8_E4M3_MAX,
    ).to(torch.float8_e4m3fn)
    return quantized.reshape(-1, config.HEAD_DIM), scale_codes


def _c4_inverse_rms(masked: torch.Tensor, eps: float) -> torch.Tensor:
    """FP32 producer rounding, including the reduction order at BF16 midpoints."""
    even, odd = masked[:, 0::2], masked[:, 1::2]
    # A separately rounded odd square and a fused multiply-add for the even
    # coordinate match C4's specified pair rounding. Reduce the 32 pair sums
    # in each 64-coordinate tile before adding the eight tile totals.
    pairs = torch.addcmul(odd.square(), even, even).reshape(masked.size(0), 8, 32)
    while pairs.size(-1) > 1:
        lo, hi = pairs.chunk(2, dim=-1)
        pairs = lo + hi
    totals = pairs.squeeze(-1)
    while totals.size(-1) > 1:
        lo, hi = totals.chunk(2, dim=-1)
        totals = lo + hi
    return torch.rsqrt(totals / config.HEAD_DIM + eps)


def pack_rows_ref(
    latent: torch.Tensor,
    keep_mask: torch.Tensor,
    norm_weight: torch.Tensor,
    norm_eps: float,
    *,
    keep_count: int = config.PACKED_KEPT_VALUES,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pure-Torch row-format reference, independent of page locations."""
    config.validate_keep_count(keep_count)
    if keep_mask.dtype != torch.bool or keep_mask.shape != latent.shape:
        raise ValueError("keep_mask must be bool and match latent")
    if latent.shape[-1] != config.HEAD_DIM:
        raise ValueError("packed rows must have 512 coordinates")
    if latent.shape[0] and not bool((keep_mask.sum(-1) == keep_count).all()):
        raise ValueError(
            f"every packed row must retain exactly {keep_count} coordinates"
        )
    masked = latent.float().masked_fill(~keep_mask, 0.0)
    inv_rms = _c4_inverse_rms(masked, norm_eps)
    normalized = (masked * inv_rms * norm_weight.float()).to(torch.bfloat16)
    quantized, scales = _ue8m0_quantize(normalized)
    columns = torch.nonzero(keep_mask, as_tuple=False)[:, 1].reshape(
        latent.shape[0], keep_count
    )
    codes = quantized.view(torch.uint8).gather(1, columns)
    bitmaps = mask_to_bitmap(keep_mask).view(torch.uint64)
    return codes, bitmaps, scales


def unpack_rows_ref(
    values: torch.Tensor,
    bitmaps: torch.Tensor,
    scales: torch.Tensor,
) -> torch.Tensor:
    """Reference pre-RoPE BF16 reconstruction for unit tests."""
    bits = bitmap_to_mask(bitmaps)
    rank = bits.cumsum(-1) - 1
    codes = values.gather(1, rank.clamp_min(0))
    q = codes.view(torch.float8_e4m3fn).float()
    scale = torch.exp2(scales.to(torch.int32).float() - 127)
    scale = scale.repeat_interleave(config.TILE_SIZE, dim=-1)
    return torch.where(bits, q * scale, torch.zeros_like(q)).to(torch.bfloat16)


# --- rotation mask: learned-basis exactly-K rows -----------------------------
# Write: f = [E u_448, u_rope]; keep the K largest of log|f| + bias; rescale the
# kept energy to the full row's; then the same BF16, UE8M0 and E4M3 codec.
# Read:  k = [D s_448, s_rope]. D is orthogonal and folds into the query and
# output projections, so no reader multiplies by it at serving time.
ROTATION_ENERGY_EPS = 1.0e-12


def rotation_features(
    latent: torch.Tensor,
    norm_weight: torch.Tensor,
    norm_eps: float,
    encoder: torch.Tensor,
) -> torch.Tensor:
    """FP32 features of full rows: RMSNorm of all 512 values, then E on the first 448."""
    if latent.shape[-1] != config.HEAD_DIM:
        raise ValueError("rotation mask rows must have 512 coordinates")
    if encoder.shape != (config.NOPE_DIM, config.NOPE_DIM):
        raise ValueError("rotation mask encoder must be 448 by 448")
    x = latent.float()
    u = x * torch.rsqrt(x.square().mean(-1, keepdim=True) + norm_eps)
    u = u * norm_weight.float()
    rotated = u[..., : config.NOPE_DIM] @ encoder.float().T
    return torch.cat((rotated, u[..., config.NOPE_DIM :]), -1)


def rotation_keep_mask(
    features: torch.Tensor, bias: torch.Tensor, keep_count: int
) -> torch.Tensor:
    """Keep the K largest log|f| + bias per row. Ties keep the lower coordinate."""
    config.validate_keep_count(keep_count)
    score = features.float().abs().clamp_min(1.0e-30).log() + bias.float()
    kept = score.argsort(dim=-1, descending=True, stable=True)[..., :keep_count]
    mask = torch.zeros(features.shape, dtype=torch.bool, device=features.device)
    mask.scatter_(dim=-1, index=kept, value=True)
    return mask


def rotation_pack_rows_ref(
    latent: torch.Tensor,
    norm_weight: torch.Tensor,
    norm_eps: float,
    encoder: torch.Tensor,
    bias: torch.Tensor,
    *,
    keep_count: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Rotation-mask row reference with the packed layout of ``pack_rows_ref``."""
    features = rotation_features(latent, norm_weight, norm_eps, encoder)
    keep_mask = rotation_keep_mask(features, bias, keep_count)
    kept = features.masked_fill(~keep_mask, 0.0)
    gain = torch.sqrt(
        (features.square().sum(-1, keepdim=True) + ROTATION_ENERGY_EPS)
        / (kept.square().sum(-1, keepdim=True) + ROTATION_ENERGY_EPS)
    )
    quantized, scales = _ue8m0_quantize((kept * gain).to(torch.bfloat16))
    columns = torch.nonzero(keep_mask, as_tuple=False)[:, 1].reshape(
        latent.shape[0], keep_count
    )
    codes = quantized.view(torch.uint8).gather(1, columns)
    bitmaps = mask_to_bitmap(keep_mask).view(torch.uint64)
    return codes, bitmaps, scales


def rotation_decode_rows_ref(
    values: torch.Tensor,
    bitmaps: torch.Tensor,
    scales: torch.Tensor,
    decoder: torch.Tensor,
) -> torch.Tensor:
    """Pre-RoPE BF16 keys in the model's own basis: k = [D s_448, s_rope].

    Serving never runs this product. It checks that reading the stored row with
    D folded into the projections equals reading these keys without the fold.
    """
    stored = unpack_rows_ref(values, bitmaps, scales).float()
    keys = stored[:, : config.NOPE_DIM] @ decoder.float().T
    return torch.cat((keys, stored[:, config.NOPE_DIM :]), -1).to(torch.bfloat16)


def rotate_window_rows_ref(keys: torch.Tensor, decoder: torch.Tensor) -> torch.Tensor:
    """Window rows in the stored basis: the first 448 values times D transpose."""
    x = keys.float()
    rotated = x[..., : config.NOPE_DIM] @ decoder.float()
    return torch.cat((rotated, x[..., config.NOPE_DIM :]), -1)
