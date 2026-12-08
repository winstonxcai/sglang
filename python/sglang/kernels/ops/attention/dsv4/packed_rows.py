"""Readers and the rotation-mask writer of DeepSeek V4 packed C4 rows (Remnant row format)."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from sglang.kernels.jit.utils import cache_once, load_jit
from sglang.kernels.ops.attention.dsv4.utils import make_name

if TYPE_CHECKING:
    from tvm_ffi.module import Module

DECODE_TILE = 64  # KV rows a decode block scores at once.
DECODE_MAX_SPLITS = 32
DECODE_PARTIAL = 514  # Per head: 512 numerators, maximum, sum.
# Two 16-head decode blocks fit on one H100 SM for every keep count; a wider block takes it alone.
DECODE_BLOCKS_PER_SM = 2
DECODE_NARROW_HEADS = 16


@cache_once
def _jit_packed_rows_module() -> Module:
    return load_jit(
        make_name("packed_rows"),
        # The decode source includes CuTe, which must come first.
        cuda_files=[
            "deepseek_v4/packed_rows_decode.cuh",
            "deepseek_v4/packed_rows_expand.cuh",
        ],
        cuda_wrappers=[
            ("packed_rows_decode", "packed_rows_decode"),
            ("expand_packed_rows", "expand_packed_rows"),
        ],
        extra_cuda_cflags=[
            "-DNDEBUG",
            "-DCUTE_USE_PACKED_TUPLE=1",
            "-DCUTLASS_ENABLE_TENSOR_CORE_MMA=1",
        ],
        extra_dependencies=["cutlass"],
    )


@cache_once
def _jit_packed_rows_store_module() -> Module:
    return load_jit(
        make_name("packed_rows_store"),
        cuda_files=[
            "deepseek_v4/packed_rows_store.cuh",
            "deepseek_v4/rotated_window_store.cuh",
        ],
        cuda_wrappers=[
            ("encode_rotation_rows", "encode_rotation_rows"),
            ("encode_store_rotation_rows", "encode_store_rotation_rows"),
            ("store_rotation_rows", "store_rotation_rows"),
            ("store_rotated_window_rows", "store_rotated_window_rows"),
            ("store_rotated_window_values", "store_rotated_window_values"),
        ],
        extra_cuda_cflags=["-lineinfo"],
    )


@cache_once
def _sm_count(device_index: int) -> int:
    return torch.cuda.get_device_properties(device_index).multi_processor_count


def decode_splits(
    *, queries: int, heads: int, window_width: int, width: int, sm_count: int
) -> int:
    """Partitions per query for the packed-row decode.

    Depends on shapes only, never on the live lengths, so a CUDA graph replays
    the same launch.
    """
    tiles = -(-window_width // DECODE_TILE) + -(-width // DECODE_TILE)
    blocks = (DECODE_BLOCKS_PER_SM if heads <= DECODE_NARROW_HEADS else 1) * sm_count
    return max(1, min(tiles, DECODE_MAX_SPLITS, blocks // max(queries, 1)))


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
      Rows on 64-byte boundaries are written as whole cache sectors.
    * ``values``: uint8 ``[pages, page_size, keep]``, ``keep`` in 64..448 step 64.
    * ``bitmap``: uint64 ``[pages, page_size, 8]``, MSB-first within each word.
    * ``scales``: uint8 ``[pages, page_size, 8]`` UE8M0, one per 64 coordinates;
      8-byte aligned.
    * ``slot_ids``, ``raw_ids``: int32 ``[rows]``.
    * ``freqs``: float32 ``[positions, 32, 2]`` as (cos, sin).
    """
    _jit_packed_rows_module().expand_packed_rows(
        out, values, bitmap, scales, slot_ids, raw_ids, freqs
    )
    return out


def decode_packed_rows(
    *,
    q: torch.Tensor,
    window: torch.Tensor,
    window_ids: torch.Tensor,
    window_lengths: torch.Tensor,
    values: torch.Tensor,
    bitmap: torch.Tensor,
    scales: torch.Tensor,
    slot_ids: torch.Tensor,
    raw_ids: torch.Tensor,
    lengths: torch.Tensor,
    freqs: torch.Tensor,
    scale: float,
    sink: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Decode attention over SWA rows followed by packed C4 rows, on SM90.

    Returns ``(out, lse)``: BF16 ``[queries, 1, heads, 512]`` and the natural-log
    LSE as float32 ``[queries, heads, 1]``. A row past its length, or whose slot
    or RoPE position is out of range, weighs nothing.

    * ``q``: BF16 ``[queries, 1, heads, 512]``, at most 64 heads; past 16, keep is at most 256.
    * ``window``: uint8 ``[pages, page_size, 1, 584]`` SWA pages, 16-byte aligned.
    * ``window_ids``: int32 ``[queries, 1, window_width]`` SWA slots.
    * ``window_lengths``, ``lengths``: int32 ``[queries]``.
    * ``values``, ``bitmap``, ``scales``: as in `expand_packed_rows`.
    * ``slot_ids``, ``raw_ids``: int32 ``[queries, 1, width]``; the RoPE position
      of a row is ``4 * raw_ids``.
    * ``freqs``: float32 ``[positions, 32, 2]`` as (cos, sin), 16-byte aligned.
    * ``sink``: float32 ``[heads]`` attention sink logits, or None.
    """
    queries, _, heads, _ = q.shape
    out = torch.empty_like(q)
    lse = torch.empty((queries, heads, 1), dtype=torch.float32, device=q.device)
    splits = decode_splits(
        queries=queries,
        heads=heads,
        window_width=window_ids.shape[-1],
        width=slot_ids.shape[-1],
        sm_count=_sm_count(q.device.index),
    )
    partials = None
    if splits > 1:
        partials = torch.empty(
            (queries, splits, heads, DECODE_PARTIAL),
            dtype=torch.float32,
            device=q.device,
        )
    _jit_packed_rows_module().packed_rows_decode(
        out,
        lse,
        partials,
        q,
        window,
        window_ids,
        window_lengths,
        values,
        bitmap,
        scales,
        slot_ids,
        raw_ids,
        lengths,
        freqs,
        sink,
        scale,
    )
    return out, lse


def encode_rotation_rows(
    *, rows: torch.Tensor, encoder: torch.Tensor, eps: float, plan: torch.Tensor
) -> torch.Tensor:
    """Features of a decode step's latent rows under a rotation mask, in one launch.

    Returns float32 ``[rows, 512]`` with ``rmsnorm(row) @ encoder`` for each row
    whose sequence length is a multiple of 4. `store_rotation_rows` skips the
    other rows, whose features stay uninitialized.

    * ``rows``: float32 ``[rows, 512]`` latents before RMSNorm.
    * ``encoder``: float32 ``[512, 512]``, the norm weight folded into its rows;
      the 64 RoPE coordinates must be diagonal.
    * ``eps``: RMSNorm epsilon.
    * ``plan``: int32 ``[rows, 4]`` decode plan words.
    """
    features = torch.empty_like(rows)
    _jit_packed_rows_store_module().encode_rotation_rows(
        rows, encoder, eps, plan, features
    )
    return features


def encode_store_rotation_rows(
    *,
    rows: torch.Tensor,
    encoder: torch.Tensor,
    eps: float,
    selection: torch.Tensor,
    plan: torch.Tensor,
    locations: torch.Tensor,
    values: torch.Tensor,
    bitmap: torch.Tensor,
    scales: torch.Tensor,
) -> None:
    """Write a decode step's rotation-mask packed rows from their latents, in one launch.

    Stores what `encode_rotation_rows` then `store_rotation_rows` store, with
    one location per row. Arguments are as in those two functions.
    """
    _jit_packed_rows_store_module().encode_store_rotation_rows(
        rows, encoder, eps, selection, plan, locations, values, bitmap, scales
    )


def store_rotation_rows(
    *,
    features: torch.Tensor,
    selection: torch.Tensor,
    plan: torch.Tensor,
    locations: torch.Tensor,
    decode: bool,
    values: torch.Tensor,
    bitmap: torch.Tensor,
    scales: torch.Tensor,
) -> None:
    """Write rotation-mask packed C4 rows into caller-owned planes.

    A row keeps the ``keep`` features with the largest ``|feature| * selection``,
    ties to the lower coordinate, scaled so the kept energy equals the row's,
    then rounded to BF16 and stored as E4M3 with one UE8M0 scale per 64.

    * ``features``: float32 ``[rows, 512]``.
    * ``selection``: float32 ``[512]``, exp of the score bias.
    * ``plan``: int32 ``[rows, 4]`` compressor plan words.
    * ``locations``: int32 or int64 destination slots. A decode plan has exactly
      one per row; a prefill plan indexes them. A negative slot skips its row.
    * ``values``, ``bitmap``, ``scales``: as in `expand_packed_rows`.
    """
    _jit_packed_rows_store_module().store_rotation_rows(
        features, selection, plan, locations, decode, values, bitmap, scales
    )


def store_rotated_window_rows(
    *,
    rows: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    freqs_cis: torch.Tensor,
    positions: torch.Tensor,
    locations: torch.Tensor,
    decoder: torch.Tensor,
    cache: torch.Tensor,
    page_size: int,
) -> None:
    """Write a rotation-mask layer's window rows in one launch.

    Each row is RMSNorm-ed and rounded to BF16; its last 64 values take RoPE and
    stay BF16, its first 448 are multiplied by ``decoder`` and stored as E4M3
    with one UE8M0 scale per 64, in the V4 FlashMLA page layout.

    * ``rows``: bfloat16 ``[tokens, 512]``, possibly a strided slice.
    * ``weight``: bfloat16 ``[512]`` RMSNorm weight.
    * ``freqs_cis``: complex64 ``[positions, 32]`` RoPE rotations.
    * ``positions``, ``locations``: int32 or int64 ``[tokens]``. A negative
      location skips its row.
    * ``decoder``: float32 ``[448, 448]``; stored values are ``value @ decoder``.
    * ``cache``: uint8 ``[pages, page_bytes]`` pages of ``page_size`` rows.
    """
    _jit_packed_rows_store_module().store_rotated_window_rows(
        rows,
        weight,
        eps,
        torch.view_as_real(freqs_cis).flatten(-2),
        positions,
        locations,
        decoder,
        cache,
        page_size,
    )


def store_rotated_window_values(
    *,
    values: torch.Tensor,
    locations: torch.Tensor,
    cache: torch.Tensor,
    page_size: int,
) -> None:
    """Store window values that are already rotated, as `fused_store_cache` would.

    Unlike that store, a negative location (a token outside the window) skips
    its row.

    * ``values``: float32 ``[tokens, 512]``, RoPE already on the last 64.
    * ``locations``: int32 or int64 ``[tokens]``.
    * ``cache``: uint8 ``[pages, page_bytes]`` pages of ``page_size`` rows.
    """
    _jit_packed_rows_store_module().store_rotated_window_values(
        values, locations, cache, page_size
    )
