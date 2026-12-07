"""Load-time fold of a rotation mask's decoder into DeepSeek V4 attention weights.

Author: Winston Cai.

Rows are stored in the basis s, with k = [D s_448, s_rope]. Scores q.k and the
output sum(p k) are then read from s once D transpose multiplies each head's 448
non-RoPE rows of wq_b and D multiplies each head's 448 non-RoPE columns of wo_a.
The folded wq_b goes back to block FP8. The folded wo_a stays BF16: rounding it
to FP8 again costs about 5% of attention-output error on the trained profile.
The two writes move rows into s: compressed rows through E with the norm weight
folded in, window rows through D.
"""

import hashlib

import torch

from . import config

WEIGHT_BLOCK = 128  # checkpoint block-FP8 tile, rows and columns


def dequantize_blocks(codes: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """FP64 weight [rows, cols] of E4M3 codes with one scale per 128 by 128 block."""
    rows, cols = codes.shape
    if codes.dtype != torch.float8_e4m3fn or tuple(scales.shape) != (
        rows // WEIGHT_BLOCK,
        cols // WEIGHT_BLOCK,
    ):
        raise ValueError(
            f"expected E4M3 codes with one scale per {WEIGHT_BLOCK} by {WEIGHT_BLOCK} "
            f"block, got {codes.dtype} {tuple(codes.shape)} and {tuple(scales.shape)}"
        )
    scale = scales.double().repeat_interleave(WEIGHT_BLOCK, dim=0)
    return codes.double() * scale.repeat_interleave(WEIGHT_BLOCK, dim=1)


def quantize_blocks(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """E4M3 codes and FP32 power-of-two scales, one per 128 by 128 block.

    E4M3 is a floating-point code, so a scale between two powers of two would
    not round any finer.
    """
    rows, cols = weight.shape
    blocks = weight.double().reshape(
        rows // WEIGHT_BLOCK, WEIGHT_BLOCK, cols // WEIGHT_BLOCK, WEIGHT_BLOCK
    )
    peak = blocks.abs().amax(dim=(1, 3), keepdim=True).clamp_min(1.0e-30)
    scale = torch.exp2(torch.ceil(torch.log2(peak / config.FP8_E4M3_MAX)))
    codes = (blocks / scale).float().to(torch.float8_e4m3fn).reshape(rows, cols)
    return codes, scale.reshape(rows // WEIGHT_BLOCK, cols // WEIGHT_BLOCK).float()


def fold_query_weight(weight: torch.Tensor, decoder: torch.Tensor) -> torch.Tensor:
    """wq_b [heads * 512, rank] with D transpose on each head's 448 non-RoPE rows."""
    folded = weight.double().reshape(-1, config.HEAD_DIM, weight.shape[-1]).clone()
    folded[:, : config.NOPE_DIM] = decoder.double().T @ folded[:, : config.NOPE_DIM]
    return folded.reshape(weight.shape)


def fold_output_weight(weight: torch.Tensor, decoder: torch.Tensor) -> torch.Tensor:
    """wo_a [groups * rank, group heads * 512] with D on each head's 448 non-RoPE columns."""
    folded = weight.double().reshape(weight.shape[0], -1, config.HEAD_DIM).clone()
    folded[..., : config.NOPE_DIM] = folded[..., : config.NOPE_DIM] @ decoder.double()
    return folded.reshape(weight.shape)


def folded_query_weight(
    *, codes: torch.Tensor, scales: torch.Tensor, decoder: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Block-FP8 wq_b of one TP rank, folded and requantized."""
    weight = dequantize_blocks(codes, scales)
    return quantize_blocks(fold_query_weight(weight, decoder.to(weight.device)))


def folded_output_weight(
    *, codes: torch.Tensor, scales: torch.Tensor, decoder: torch.Tensor
) -> torch.Tensor:
    """Block-FP8 wo_a of one TP rank, folded, as BF16 [groups * rank, group heads * 512]."""
    weight = dequantize_blocks(codes, scales)
    return fold_output_weight(weight, decoder.to(weight.device)).to(torch.bfloat16)


def write_encoder(*, encoder: torch.Tensor, norm_weight: torch.Tensor) -> torch.Tensor:
    """FP32 [512, 512] M with features = rmsnorm(row) @ M.

    The compressor's norm weight scales the rows of E transpose on the 448
    non-RoPE coordinates and stands alone on the RoPE diagonal.
    """
    weight = norm_weight.float()
    nope = config.NOPE_DIM
    matrix = torch.diag(weight)
    matrix[:nope, :nope] = weight[:nope, None] * encoder.to(weight.device).float().T
    return matrix


def rotate_window_rows(keys: torch.Tensor, decoder: torch.Tensor) -> torch.Tensor:
    """FP32 window rows in the stored basis: the 448 non-RoPE values times D."""
    rows = keys.float()
    nope = config.NOPE_DIM
    return torch.cat((rows[..., :nope] @ decoder, rows[..., nope:]), dim=-1)


def weight_digest(*tensors: torch.Tensor) -> str:
    """Short hash of folded weights, logged so two servers can be compared."""
    digest = hashlib.sha256()
    for tensor in tensors:
        raw = tensor.detach().contiguous().cpu()
        if raw.dtype == torch.bfloat16:
            raw = raw.view(torch.int16)
        elif raw.dtype == torch.float8_e4m3fn:
            raw = raw.view(torch.uint8)
        digest.update(raw.numpy().tobytes())
    return digest.hexdigest()[:16]
