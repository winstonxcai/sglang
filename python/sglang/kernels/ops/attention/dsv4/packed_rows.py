"""Readers of DeepSeek V4 packed C4 rows (Remnant row format)."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from sglang.kernels.jit.utils import cache_once, load_jit
from sglang.kernels.ops.attention.dsv4.utils import make_name

if TYPE_CHECKING:
    from tvm_ffi.module import Module


@cache_once
def _jit_packed_rows_expand_module() -> Module:
    return load_jit(
        make_name("packed_rows_expand"),
        cuda_files=["deepseek_v4/packed_rows_expand.cuh"],
        cuda_wrappers=[("expand_packed_rows", "expand_packed_rows")],
    )


def expand_packed_rows(
    *,
    out: torch.Tensor,
    values: torch.Tensor,
    bitmap: torch.Tensor,
    scales: torch.Tensor,
    slot_ids: torch.Tensor,
    raw_ids: torch.Tensor,
    freqs: torch.Tensor,
) -> torch.Tensor:
    """Expand packed C4 rows into the BF16 workspace of the stock sparse prefill.

    Row ``i`` of ``out`` is slot ``slot_ids[i]`` with RoPE applied to its last 64
    coordinates at position ``4 * raw_ids[i]``. A row whose slot or position is
    out of range becomes zero.

    * ``out``: BF16 ``[rows, 1, 512]``, 16-byte aligned; may be a workspace slice.
    * ``values``: uint8 ``[pages, page_size, keep]``, ``keep`` in 64..448 step 64.
    * ``bitmap``: uint64 ``[pages, page_size, 8]``, MSB-first within each word.
    * ``scales``: uint8 ``[pages, page_size, 8]`` UE8M0, one per 64 coordinates.
    * ``slot_ids``, ``raw_ids``: int32 ``[rows]``.
    * ``freqs``: float32 ``[positions, 32, 2]`` as (cos, sin).
    """
    _jit_packed_rows_expand_module().expand_packed_rows(
        out, values, bitmap, scales, slot_ids, raw_ids, freqs
    )
    return out
