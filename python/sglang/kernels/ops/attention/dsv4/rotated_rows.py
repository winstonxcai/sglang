"""V4 and V4.1 cache rows of a layer whose non-RoPE coordinates are stored in a trained basis.

With ``D`` orthogonal, keys are stored as ``k = [D s, s_rope]``, so attention reads ``s`` as it
is once ``D`` is folded into the query and output projections. Both caches of the layer move
into that basis when they are written: ratio-4 rows are encoded by a trained ``E`` close to
``D.T`` and pruned by ``|feature| * exp(bias)``, and window rows are multiplied by ``D``.
Readers do not change: pruned rows expand with ``remnant_rows``.

Author: Winston Cai.
"""

import torch

from sglang.kernels.jit.utils import cache_once, load_jit, make_cpp_args

from .compress import CompressorDecodePlan, CompressorPrefillPlan
from .compress_old import fused_norm_rope_inplace
from .utils import make_name

NOPE_DIM = 448
# Up to this many window rows take one launch; more take a GEMM, then a store.
WINDOW_LAUNCH_MAX_ROWS = 128


@cache_once
def _jit_rotated_rows_module(keep_count: int, page_size: int):
    args = make_cpp_args(keep_count, page_size)
    return load_jit(
        make_name("rotated_rows"),
        *args,
        cuda_files=["deepseek_v4/rotated_rows.cuh"],
        cuda_wrappers=[
            (name, f"RotatedRowsKernel<{args}>::{name}")
            for name in ("store", "store_finished", "encode_store")
        ],
    )


@cache_once
def _jit_rotated_window_module():
    names = ("store_rotated_window_rows", "store_rotated_window_values")
    return load_jit(
        make_name("rotated_window"),
        cuda_files=["deepseek_v4/rotated_window.cuh"],
        cuda_wrappers=[(name, name) for name in names],
    )


def write_encoder(encoder: torch.Tensor, norm_weight: torch.Tensor) -> torch.Tensor:
    """fp32 `[512, 512]` M with ``features = rmsnorm(row) @ M``, from E.

    E is `[448, 448]` with the 64 RoPE values left alone, or `[512, 512]` without RoPE.
    """
    weight = norm_weight.float()
    matrix = torch.diag(weight)
    n = encoder.shape[0]
    matrix[:n, :n] = weight[:n, None] * encoder.float().T
    return matrix


def store_rotated_rows(
    latents: torch.Tensor,
    plan: CompressorDecodePlan | CompressorPrefillPlan,
    cache: torch.Tensor,
    positions: torch.Tensor,
    *,
    encoder: torch.Tensor,
    selection: torch.Tensor,
    norm_eps: float,
    out_loc: torch.Tensor,
    page_size: int,
    keep_count: int,
) -> None:
    """`norm_store_remnant_rows` in a trained basis: keep the largest `|feature| * selection`.

    `encoder` is `write_encoder`'s matrix, which includes the norm weight.
    """
    module = _jit_rotated_rows_module(keep_count, page_size)
    where = (plan[1], out_loc, cache, positions, plan.compress_ratio)
    if plan.is_decode:
        module.encode_store(latents, encoder, norm_eps, selection, *where)
        return
    mean = latents.square().mean(dim=-1, keepdim=True)
    features = (latents * torch.rsqrt(mean + norm_eps)) @ encoder
    module.store(features, selection, *where)


def store_rotated_finished_rows(
    rows: torch.Tensor,
    cache: torch.Tensor,
    slots: torch.Tensor,
    *,
    encoder: torch.Tensor,
    selection: torch.Tensor,
    page_size: int,
    keep_count: int,
) -> None:
    """`store_remnant_rows` in a trained basis, for V4.1's finished bf16 rows.

    `encoder` is `write_encoder`'s matrix with a norm weight of ones.
    """
    _jit_rotated_rows_module(keep_count, page_size).store_finished(
        rows.float() @ encoder, selection, slots.long(), cache
    )


def store_rotated_window(
    kv: torch.Tensor,
    kv_weight: torch.Tensor,
    eps: float,
    freqs_cis: torch.Tensor,
    positions: torch.Tensor,
    out_loc: torch.Tensor,
    kvcache: torch.Tensor,
    page_size: int,
    *,
    decoder: torch.Tensor,
) -> None:
    """`fused_k_norm_rope_flashmla` for V4-layout pages, with the non-RoPE values times `decoder`.

    A negative `out_loc` skips its row.
    """
    module = _jit_rotated_window_module()
    if len(kv) <= WINDOW_LAUNCH_MAX_ROWS:
        freqs = torch.view_as_real(freqs_cis).flatten(-2)
        module.store_rotated_window_rows(
            kv, kv_weight, eps, freqs, positions, out_loc, decoder, kvcache, page_size
        )
        return
    rows = kv.clone(memory_format=torch.contiguous_format)
    fused_norm_rope_inplace(rows, kv_weight, eps, freqs_cis, positions.long())
    rows = rows.float()
    values = torch.cat((rows[:, :NOPE_DIM] @ decoder, rows[:, NOPE_DIM:]), dim=-1)
    module.store_rotated_window_values(values, out_loc, kvcache, page_size)
