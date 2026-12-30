"""Pruned GLM latent rows: `keep_count` raw E4M3 bytes followed by a 64-byte bitmap.

Author: Winston Cai. Attention over these rows is `pruned_attention` on SM90 and `tilelang_sparse_fwd`
with a different load elsewhere.
"""

from pathlib import Path

import tilelang
import tilelang.language as T
import torch

from sglang.kernels.jit.utils import cache_once, get_jit_cuda_arch, load_jit
from sglang.kernels.ops.attention.dsa.tilelang_kernel import pass_configs

_HEADERS = Path(__file__).resolve().parents[3] / "jit/include/sgl_kernel"

BITMAP_BYTES = 64
HEAD_GROUP = 16  # heads of a block of `pruned_attention`
TILE = 32  # rows that such a block reads at a time
BLOCKS_PER_SM = 2  # that an SM's registers hold


def remnant_source() -> str:
    # Embed contents, not an include path: helper changes invalidate JIT caches.
    return "".join(
        (_HEADERS / name).read_text()
        for name in ("remnant_rows.cuh", "glm_remnant.cuh")
    )


@tilelang.jit(out_idx=[4], pass_configs=pass_configs)
def remnant_store_kernel(keep_count: int):
    assert keep_count in range(64, 449, 64)
    rows, slots = T.symbolic("rows"), T.symbolic("slots")
    row_stride = T.symbolic("row_stride")
    source = remnant_source()
    store = f"glm_remnant_store<{keep_count}>"

    @T.prim_func
    def main(
        raw: T.StridedTensor([rows, 512], [row_stride, 1], T.bfloat16),
        weight: T.Tensor([512], T.bfloat16),
        loc: T.Tensor([rows], T.int64),
        cache: T.Tensor([slots, keep_count + 64], T.uint8),
        normed: T.Tensor([rows, 512], T.bfloat16),
        epsilon: T.float32,
    ):
        with T.Kernel(rows, threads=256) as row:
            T.import_source(source)
            keys = T.alloc_shared([512], T.uint32)
            sums = T.alloc_shared([2], T.float32)
            masks = T.alloc_shared([16], T.uint32)
            T.evaluate(
                T.call_extern(
                    "int32",
                    store,
                    T.access_ptr(raw, "r"),
                    T.access_ptr(weight, "r"),
                    T.access_ptr(loc, "r"),
                    T.access_ptr(cache, "w"),
                    T.access_ptr(normed, "w"),
                    T.access_ptr(keys, "rw"),
                    T.access_ptr(sums, "rw"),
                    T.access_ptr(masks, "rw"),
                    T.Cast("int64", row),
                    T.Cast("int64", row_stride),
                    epsilon,
                )
            )

    return main


def remnant_normalize_and_store(
    raw: torch.Tensor,
    norm_weight: torch.Tensor,
    epsilon: float,
    loc: torch.Tensor,
    cache: torch.Tensor,
) -> torch.Tensor:
    """Prune BF16 `raw` [rows, 512], RMSNorm it, store it at `loc` and return the BF16 rows."""
    if raw.shape[0] == 0:
        return raw
    cache = cache.view(torch.uint8).view(cache.shape[0], -1)
    return remnant_store_kernel(cache.shape[1] - 64)(
        raw, norm_weight, loc, cache, epsilon
    )


@tilelang.jit(out_idx=[4], pass_configs=pass_configs)
def rotated_store_kernel(keep_count: int):
    assert keep_count in range(64, 449, 64)
    rows, slots = T.symbolic("rows"), T.symbolic("slots")
    source = remnant_source()
    store = f"glm_rotated_store<{keep_count}>"

    @T.prim_func
    def main(
        features: T.Tensor([rows, 512], T.float32),
        selection: T.Tensor([512], T.float32),
        loc: T.Tensor([rows], T.int64),
        cache: T.Tensor([slots, keep_count + 64], T.uint8),
        stored: T.Tensor([rows, 512], T.bfloat16),
    ):
        with T.Kernel(rows, threads=256) as row:
            T.import_source(source)
            keys = T.alloc_shared([512], T.uint64)
            sums = T.alloc_shared([16], T.float32)
            masks = T.alloc_shared([16], T.uint32)
            T.evaluate(
                T.call_extern(
                    "int32",
                    store,
                    T.access_ptr(features, "r"),
                    T.access_ptr(selection, "r"),
                    T.access_ptr(loc, "r"),
                    T.access_ptr(cache, "w"),
                    T.access_ptr(stored, "w"),
                    T.access_ptr(keys, "rw"),
                    T.access_ptr(sums, "rw"),
                    T.access_ptr(masks, "rw"),
                    T.Cast("int64", row),
                )
            )

    return main


def rotated_store(
    normalized: torch.Tensor,
    loc: torch.Tensor,
    cache: torch.Tensor,
    *,
    encoder: torch.Tensor,
    selection: torch.Tensor,
) -> torch.Tensor:
    """Store the largest `|feature| * selection` of `normalized @ encoder` at `loc`.

    Returns the BF16 rows the stored ones round, in the trained basis.
    """
    if normalized.shape[0] == 0:
        return normalized
    cache = cache.view(torch.uint8).view(cache.shape[0], -1)
    return rotated_store_kernel(cache.shape[1] - 64)(
        normalized.float() @ encoder, selection, loc, cache
    )


@cache_once
def _attention_module(keep_count: int, warps: int):
    return load_jit(
        "glm_pruned_attention_sm90",
        str(keep_count),
        str(warps),
        cuda_files=["dsa/glm_pruned_attention_sm90.cuh"],
        cuda_wrappers=[
            ("run", f"sglang::glm_pruned_attention::run<{keep_count}, {warps}>")
        ],
    )


def supports_pruned_attention(num_heads: int) -> bool:
    arch = get_jit_cuda_arch()
    return (arch.major, arch.minor) == (9, 0) and num_heads % HEAD_GROUP == 0


def split_count(blocks: int, tiles: int, num_sms: int) -> int:
    """Parts of each query's rows, so that few queries still fill the GPU."""
    return max(1, min(BLOCKS_PER_SM * num_sms // blocks, tiles))


def pruned_attention(
    q: torch.Tensor,
    cache: torch.Tensor,
    indices: torch.Tensor,
    sm_scale: float,
    *,
    splits: int | None = None,
    warps: int = 4,
) -> torch.Tensor:
    """Attention of BF16 `q` [queries, heads, 512] over the rows `indices` [queries, n] select.

    A negative index selects none, and `n` is a multiple of 32. Returns BF16 [queries, heads, 512].
    """
    queries, heads, dim = q.shape
    cache = cache.view(torch.uint8).view(cache.shape[0], -1)
    assert q.dtype == torch.bfloat16 and dim == 512 and heads % HEAD_GROUP == 0
    assert indices.dtype == torch.int32 and indices.shape[1] % TILE == 0
    assert indices.shape[0] == queries and cache.is_contiguous()
    if queries == 0:
        return torch.empty_like(q)
    if splits is None:
        splits = split_count(
            queries * (heads // HEAD_GROUP),
            indices.shape[1] // TILE,
            torch.cuda.get_device_properties(q.device).multi_processor_count,
        )
    out = torch.empty(q.shape, dtype=q.dtype, device=q.device)
    parts = (queries, splits, heads) if splits > 1 else (0,)
    partial = torch.empty((*parts, dim), dtype=q.dtype, device=q.device)
    lse = torch.empty(parts, dtype=torch.float32, device=q.device)
    _attention_module(cache.shape[1] - BITMAP_BYTES, warps).run(
        q.contiguous(),
        cache,
        indices.contiguous(),
        out,
        partial,
        lse,
        splits,
        sm_scale,
    )
    return out
