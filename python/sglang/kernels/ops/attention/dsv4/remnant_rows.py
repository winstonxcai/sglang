"""Pruned DeepSeek-V4 and V4.1 compressed-cache rows: store, and expand for the native attention kernels.

The prefill expansion is native's ``dequantize_k_cache_paged`` with a different row read, so
its speed differs from native's only by what pruning changes.

V4 prunes the raw latent, before RMSNorm and RoPE, so its rows are stored unrotated and
``rope`` rotates them on the way out. V4.1 prunes finished rows and passes no ``rope``.

Author: Winston Cai. The page layout is documented in ``csrc/deepseek_v4/remnant_rows.cuh``.
"""

import torch
import triton
import triton.language as tl

from sglang.kernels.jit.utils import cache_once, load_jit, make_cpp_args

from .compress import CompressorDecodePlan, CompressorPrefillPlan
from .dequant_k_cache import fp8_dtype
from .kv_layout import KVLayout
from .utils import make_name

# Interleaved fp32 RoPE table `[max_positions, 64]` and each cache slot's position.
Rope = tuple[torch.Tensor, torch.Tensor]


@cache_once
def _jit_remnant_rows_module(keep_count: int, page_size: int, index_dtype: torch.dtype):
    args = make_cpp_args(keep_count, page_size, index_dtype)
    return load_jit(
        make_name("remnant_rows"),
        *args,
        cuda_files=["deepseek_v4/remnant_rows.cuh"],
        cuda_wrappers=[
            (name, f"RemnantRowsKernel<{args}>::{name}")
            for name in ("store", "norm_store", "to_pages", "to_rotated_pages")
        ],
    )


def store_remnant_rows(
    rows: torch.Tensor,
    cache: torch.Tensor,
    slots: torch.Tensor,
    *,
    page_size: int,
    keep_count: int,
) -> None:
    """Keep the `keep_count` largest of each finished bf16 row, in the V4 store's e4m3 codes."""
    _jit_remnant_rows_module(keep_count, page_size, slots.dtype).store(
        rows, cache, slots
    )


def norm_store_remnant_rows(
    latents: torch.Tensor,
    plan: CompressorDecodePlan | CompressorPrefillPlan,
    cache: torch.Tensor,
    positions: torch.Tensor,
    *,
    norm_weight: torch.Tensor,
    norm_eps: float,
    out_loc: torch.Tensor,
    page_size: int,
    keep_count: int,
) -> None:
    """`compress_norm_rope_store` for V4's pruned rows: `positions` replaces the rotation."""
    _jit_remnant_rows_module(keep_count, page_size, torch.int32).norm_store(
        latents,
        plan[1],
        norm_weight.to(latents.dtype),
        norm_eps,
        out_loc,
        cache,
        positions,
        plan.is_decode,
        plan.compress_ratio,
    )


@triton.jit
def _expand_remnant_rows_kernel(
    output_ptr,
    buf_fp8_ptr,
    buf_uint8_ptr,
    page_table_ptr,
    freqs_ptr,
    positions_ptr,
    output_stride_0,
    KEEP: tl.constexpr,
    KEEP_POW2: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    ROTATE: tl.constexpr,
):
    # One program per token, as in _dequantize_k_cache_paged_kernel.
    token_id = tl.program_id(0).to(tl.int64)
    loc = tl.load(page_table_ptr + token_id).to(tl.int64)
    page_idx = loc // PAGE_SIZE
    in_page = loc % PAGE_SIZE
    page_byte_base = page_idx * (PAGE_SIZE * (KEEP + 72))
    token_data_base = page_byte_base + in_page * (KEEP + 64)
    token_scale_base = page_byte_base + PAGE_SIZE * (KEEP + 64) + in_page * 8

    # Coordinate c is bit 63 - c % 64 of little-endian 64-bit word c // 64.
    offs = tl.arange(0, 512)
    bitmap_off = token_data_base + KEEP + (offs // 8 ^ 7)
    kept = (tl.load(buf_uint8_ptr + bitmap_off).to(tl.int32) >> (7 - offs % 8)) & 1
    rank = tl.cumsum(kept, 0) - kept

    code_offs = tl.arange(0, KEEP_POW2)
    codes = tl.load(
        buf_fp8_ptr + token_data_base + code_offs, mask=code_offs < KEEP, other=0.0
    )
    # The last ranks can equal KEEP, past the codes, but only for pruned coordinates.
    fp8_vals = tl.gather(codes, tl.minimum(rank, KEEP - 1), 0).to(tl.float32)
    fp8_vals = tl.where(kept != 0, fp8_vals, 0.0)

    scale_u8 = tl.load(buf_uint8_ptr + token_scale_base + offs // 64).to(tl.int32)
    scale_pow2 = tl.exp2((scale_u8 - 127).to(tl.float32))
    vals = fp8_vals * scale_pow2
    if ROTATE:
        real, imag = tl.split(tl.reshape(vals, [256, 2]))
        pairs = tl.arange(0, 256)
        position = tl.load(positions_ptr + loc).to(tl.int64)
        freq_ptr = freqs_ptr + position * 64 + (pairs - 224) * 2
        f_real = tl.load(freq_ptr, mask=pairs >= 224, other=1.0)
        f_imag = tl.load(freq_ptr + 1, mask=pairs >= 224, other=0.0)
        vals = tl.reshape(
            tl.join(real * f_real - imag * f_imag, real * f_imag + imag * f_real),
            [512],
        )
    tl.store(
        output_ptr + token_id * output_stride_0 + offs,
        vals.to(output_ptr.dtype.element_ty),
    )


def expand_remnant_rows(
    cache: torch.Tensor,
    slots: torch.Tensor,
    out: torch.Tensor,
    *,
    page_size: int,
    keep_count: int,
    rope: Rope | None = None,
) -> None:
    """`dequantize_k_cache_paged` for pruned rows: bf16 `out` `[n, 1, 512]`."""
    assert cache.is_contiguous() and cache.dtype == torch.uint8
    assert cache.shape[-1] == page_size * (keep_count + 72)
    assert slots.dtype in (torch.int32, torch.int64)
    assert out.shape == (len(slots), 1, 512) and out.dtype == torch.bfloat16
    freqs, positions = rope or (None, None)
    _expand_remnant_rows_kernel[(len(slots),)](
        out,
        cache.view(fp8_dtype).reshape(-1),
        cache.reshape(-1),
        slots,
        freqs,
        positions,
        out.stride(0),
        KEEP=keep_count,
        KEEP_POW2=triton.next_power_of_2(keep_count),
        PAGE_SIZE=page_size,
        ROTATE=rope is not None,
    )


def expand_remnant_pages(
    cache: torch.Tensor,
    slots: torch.Tensor,
    *,
    page_size: int,
    keep_count: int,
    rope: Rope | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Copy the selected rows into V4 pages, which ``flash_mla_with_kvcache`` reads.

    Returns the ``[pages, page_size, 1, 584]`` view and `slots` renumbered into it.
    """
    n = slots.numel()
    pages = cache.new_empty(
        -(-n // page_size), KVLayout.V4.page_bytes(page_size), dtype=torch.uint8
    )
    module = _jit_remnant_rows_module(keep_count, page_size, slots.dtype)
    if rope is None:
        module.to_pages(cache, slots.reshape(-1), pages)
    else:
        module.to_rotated_pages(cache, slots.reshape(-1), pages, *rope)
    row_bytes = KVLayout.V4.bytes_per_token
    view = pages[:, : page_size * row_bytes].view(-1, page_size, 1, row_bytes)
    order = torch.arange(n, dtype=slots.dtype, device=slots.device).view_as(slots)
    return view, torch.where(slots >= 0, order, -1)
