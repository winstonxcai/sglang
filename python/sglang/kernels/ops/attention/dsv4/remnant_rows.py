"""Pruned DeepSeek-V4.1 compressed-cache rows: store, and expand for the native attention kernels.

Author: Winston Cai. The page layout is documented in ``csrc/deepseek_v4/remnant_rows.cuh``.
"""

import torch

from sglang.kernels.jit.utils import cache_once, load_jit, make_cpp_args

from .kv_layout import KVLayout
from .utils import make_name


@cache_once
def _jit_remnant_rows_module(keep_count: int, page_size: int, index_dtype: torch.dtype):
    args = make_cpp_args(keep_count, page_size, index_dtype)
    return load_jit(
        make_name("remnant_rows"),
        *args,
        cuda_files=["deepseek_v4/remnant_rows.cuh"],
        cuda_wrappers=[
            (name, f"RemnantRowsKernel<{args}>::{name}")
            for name in ("store", "to_bf16", "to_pages")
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


def expand_remnant_rows(
    cache: torch.Tensor,
    slots: torch.Tensor,
    out: torch.Tensor,
    *,
    page_size: int,
    keep_count: int,
) -> None:
    """`dequantize_k_cache_paged` for pruned rows: bf16 `out` `[n, 1, 512]`."""
    _jit_remnant_rows_module(keep_count, page_size, slots.dtype).to_bf16(
        cache, slots, out.view(-1, 512)
    )


def expand_remnant_pages(
    cache: torch.Tensor, slots: torch.Tensor, *, page_size: int, keep_count: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Copy the selected rows into V4 pages, which ``flash_mla_with_kvcache`` reads.

    Returns the ``[pages, page_size, 1, 584]`` view and `slots` renumbered into it.
    """
    n = slots.numel()
    pages = cache.new_empty(
        -(-n // page_size), KVLayout.V4.page_bytes(page_size), dtype=torch.uint8
    )
    _jit_remnant_rows_module(keep_count, page_size, slots.dtype).to_pages(
        cache, slots.reshape(-1), pages
    )
    row_bytes = KVLayout.V4.bytes_per_token
    view = pages[:, : page_size * row_bytes].view(-1, page_size, 1, row_bytes)
    order = torch.arange(n, dtype=slots.dtype, device=slots.device).view_as(slots)
    return view, torch.where(slots >= 0, order, -1)
