"""Pruned GLM latent rows: `keep_count` raw E4M3 bytes followed by a 64-byte bitmap.

Author: Winston Cai. Attention over these rows is `tilelang_sparse_fwd` with a different load.
"""

from pathlib import Path

import tilelang
import tilelang.language as T
import torch

from sglang.kernels.ops.attention.dsa.tilelang_kernel import pass_configs

_HEADERS = Path(__file__).resolve().parents[3] / "jit/include/sgl_kernel"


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
