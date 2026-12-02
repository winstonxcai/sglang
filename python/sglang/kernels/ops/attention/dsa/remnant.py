"""TileLang kernels for GLM-5.3 Flash Remnant on SM90.

Author: Winston Cai. Attention uses upstream's FP8 MMA and split combine.
"""

from pathlib import Path

import tilelang
import tilelang.language as T
import torch

from . import tilelang_kernel
from .tilelang_kernel import (
    pass_configs,
    sparse_mla_fwd_decode_combine,
)

_HEADERS = Path(__file__).resolve().parents[3] / "jit/include/sgl_kernel"


@tilelang.jit(out_idx=[5], pass_configs=pass_configs)
def remnant_store(keep_count: int):
    """One block per BF16 row. Negative and out-of-range locations suppress stores."""
    assert keep_count in range(64, 449, 64)
    rows, slots = T.symbolic("rows"), T.symbolic("slots")
    row_stride = T.symbolic("row_stride")
    source = (_HEADERS / "glm_remnant_store.cuh").read_text()
    store = f"remnant_glm_store<{keep_count}>"

    @T.prim_func
    def main(
        raw: T.StridedTensor([rows, 512], [row_stride, 1], T.bfloat16),
        weight: T.Tensor([512], T.bfloat16),
        loc: T.Tensor([rows], T.int64),
        payload: T.Tensor([slots, keep_count], T.uint8),
        bitmap: T.Tensor([slots, 8], T.uint64),
        normed: T.Tensor([rows, 512], T.bfloat16),
        epsilon: T.float32,
        first_slot: T.int32,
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
                    T.access_ptr(payload, "w"),
                    T.access_ptr(bitmap, "w"),
                    T.access_ptr(normed, "w"),
                    T.access_ptr(keys, "rw"),
                    T.access_ptr(sums, "rw"),
                    T.access_ptr(masks, "rw"),
                    T.Cast("int64", row),
                    T.Cast("int64", slots),
                    T.Cast("int64", row_stride),
                    epsilon,
                    first_slot,
                )
            )

    return main


@tilelang.jit(out_idx=[-2, -1], pass_configs=pass_configs)
def remnant_partial(
    num_heads: int,
    topk: int,
    *,
    keep_count: int,
    sm_scale=None,
    block_I=32,
    inner_iter=1,
    threads=128,
    fast_prefill: bool = False,
):
    assert not fast_prefill or (
        num_heads == 16
        and topk == 2112
        and keep_count == 256
        and block_I == 32
        and inner_iter == 66
    )
    assert keep_count in range(64, 449, 64)
    d_v = 512
    virtual_padding = block_I in (64, 128)
    if not virtual_padding:
        assert topk % block_I == 0, "topk must be divisible by block_I"

    # Softmax scores are in [0, 1]. We scale by fp8_max_val before FP8 cast
    # to better utilize FP8 dynamic range, then apply the inverse scale after GEMM.
    # This is numerically safe because softmax output is bounded by 1.
    fp8_dtype = "float8_e4m3fn"
    fp8_max_val = 448.0
    s_inv_scale_const = fp8_max_val
    s_scale_const = 1.0 / fp8_max_val

    BI = block_I
    group_size = 128
    tile_count = (topk + BI - 1) // BI
    assert virtual_padding or tile_count % inner_iter == 0
    n_groups = (tile_count + inner_iter - 1) // inner_iter

    if sm_scale is None:
        sm_scale = (1.0 / d_v) ** 0.5 * 1.44269504
    else:
        sm_scale = sm_scale * 1.44269504

    h_per_block = 16
    # Match bf16 partial behavior: keep fixed 16-head tiles and use
    # sliced T.copy on H0:H1 for tail handling.
    assert num_heads <= h_per_block or num_heads % h_per_block == 0, (
        "num_heads must be <=16 or divisible by 16"
    )
    head_blocks_per_seq = (num_heads + h_per_block - 1) // h_per_block

    batch = 1
    kv_group = 1
    seq_len = T.symbolic("seq_len")
    num_pages = T.symbolic("num_pages")

    q_fp8_shape = [batch, seq_len, num_heads, d_v]
    kv_fp8_shape = [batch, num_pages, kv_group, keep_count]
    idx_shape = [batch, seq_len, kv_group, topk]
    partial_o_shape = [batch, seq_len, n_groups, num_heads, d_v]
    partial_lse_shape = [batch, seq_len, n_groups, num_heads]

    accum_dtype = T.float32
    dtype_bf16 = T.bfloat16

    # Embed contents, not an include path: helper changes invalidate JIT caches.
    packed_source = (_HEADERS / "glm_packed_decode.cuh").read_text()
    assert BI in (32, 64, 128) and threads == 128
    direct_indices = fast_prefill or (BI == 64 and topk % BI == 0)
    if fast_prefill:
        packed_loader = "remnant_glm_expand_tile<true, true, 256>"
    elif BI == 32:
        packed_loader = f"remnant_glm_expand_tile<false, false, {keep_count}>"
    else:
        packed_loader = (
            f"remnant_glm_expand_wide_tile<{BI}, {str(direct_indices).lower()}, {keep_count}>"
        )

    @T.prim_func
    def main(
        q_fp8: T.Tensor(q_fp8_shape, fp8_dtype),
        kv_fp8: T.Tensor(kv_fp8_shape, fp8_dtype),
        bitmap: T.Tensor([num_pages, 8], T.uint64),
        indices: T.Tensor(idx_shape, T.int32),
        partial_o: T.Tensor(partial_o_shape, dtype_bf16),
        partial_lse: T.Tensor(partial_lse_shape, accum_dtype),
    ):
        with T.Kernel(seq_len * head_blocks_per_seq, n_groups, threads=threads) as (
            bx,
            by,
        ):
            b_i, g_i = 0, 0
            s_i = bx // head_blocks_per_seq
            group_i = by
            H0 = (bx % head_blocks_per_seq) * h_per_block
            H1 = H0 + h_per_block

            # Split the main-dimension GEMM into 128-wide tiles.
            # Although this adds extra intermediate memory traffic,
            # it shortens the MFMA accumulation dependency chain and improves performance.
            q_tile0 = T.alloc_shared([h_per_block, group_size], fp8_dtype)
            q_tile1 = T.alloc_shared([h_per_block, group_size], fp8_dtype)
            kv_tile0 = T.alloc_shared([BI, group_size], fp8_dtype)
            kv_tile1 = T.alloc_shared([BI, group_size], fp8_dtype)
            q_tile2 = T.alloc_shared([h_per_block, group_size], fp8_dtype)
            q_tile3 = T.alloc_shared([h_per_block, group_size], fp8_dtype)
            kv_tile2 = T.alloc_shared([BI, group_size], fp8_dtype)
            kv_tile3 = T.alloc_shared([BI, group_size], fp8_dtype)
            s_fp8_shared = T.alloc_shared([h_per_block, BI], fp8_dtype)
            page_idx_shared = T.alloc_shared([BI], T.int32)
            T.import_source(packed_source)
            packed_scratch = T.alloc_shared([32, keep_count + 16], T.uint8)
            T.annotate_layout(
                {
                    kv_tile0: T.Layout([BI, 128], lambda i, j: (i, j ^ ((i & 7) << 4))),
                    kv_tile1: T.Layout([BI, 128], lambda i, j: (i, j ^ ((i & 7) << 4))),
                    kv_tile2: T.Layout([BI, 128], lambda i, j: (i, j ^ ((i & 7) << 4))),
                    kv_tile3: T.Layout([BI, 128], lambda i, j: (i, j ^ ((i & 7) << 4))),
                }
            )

            mask = T.alloc_fragment([BI], T.bool)
            acc_s = T.alloc_fragment([h_per_block, BI], accum_dtype)
            acc_tile = T.alloc_fragment([h_per_block, BI], accum_dtype)
            sv_tile = T.alloc_fragment([h_per_block, group_size], accum_dtype)
            sumexp = T.alloc_fragment([h_per_block], accum_dtype)
            sumexp_i = T.alloc_fragment([h_per_block], accum_dtype)
            alpha = T.alloc_fragment([h_per_block], accum_dtype)
            m_i = T.alloc_fragment([h_per_block], accum_dtype)
            m_i_prev = T.alloc_fragment([h_per_block], accum_dtype)
            inv_denom = T.alloc_fragment([h_per_block], accum_dtype)

            acc_o_tile0 = T.alloc_fragment([h_per_block, group_size], accum_dtype)
            acc_o_tile1 = T.alloc_fragment([h_per_block, group_size], accum_dtype)
            acc_o_tile2 = T.alloc_fragment([h_per_block, group_size], accum_dtype)
            acc_o_tile3 = T.alloc_fragment([h_per_block, group_size], accum_dtype)

            T.fill(acc_o_tile0, 0)
            T.fill(acc_o_tile1, 0)
            T.fill(acc_o_tile2, 0)
            T.fill(acc_o_tile3, 0)
            T.fill(sumexp, 0)
            T.fill(m_i, -(2**30))

            T.copy(q_fp8[b_i, s_i, H0:H1, 0:group_size], q_tile0)
            T.copy(q_fp8[b_i, s_i, H0:H1, group_size : 2 * group_size], q_tile1)
            T.copy(
                q_fp8[b_i, s_i, H0:H1, 2 * group_size : 3 * group_size],
                q_tile2,
            )
            T.copy(
                q_fp8[b_i, s_i, H0:H1, 3 * group_size : 4 * group_size],
                q_tile3,
            )

            # All four warps independently inspect the same immutable suffix.
            # Their warp votes agree, so every lane executes the same number of
            # iterations through the CTA barriers. Retain any interior holes.
            if fast_prefill:
                lane = T.get_thread_binding() % BI
                penultimate = indices[b_i, s_i, g_i, topk - 2 * BI + lane]
                last = indices[b_i, s_i, g_i, topk - BI + lane]
                slot_bound = T.Cast("uint64", num_pages)
                penultimate_active = T.any_sync(
                    T.Cast("uint64", T.Cast("int64", penultimate)) < slot_bound
                )
                last_active = T.any_sync(
                    T.Cast("uint64", T.Cast("int64", last)) < slot_bound
                )
                iterations = T.alloc_var(
                    T.int32,
                    init=T.if_then_else(
                        last_active != 0,
                        inner_iter,
                        T.if_then_else(
                            penultimate_active != 0, inner_iter - 1, inner_iter - 2
                        ),
                    ),
                )
            else:
                iterations = (
                    T.min(inner_iter, tile_count - group_i * inner_iter)
                    if virtual_padding
                    else inner_iter
                )
            for k_i in T.serial(iterations):
                topk_block_i = group_i * inner_iter + k_i

                for bi_i in T.Parallel(BI):
                    column = topk_block_i * BI + bi_i
                    # The loop already excludes whole virtual tiles. Only
                    # a partial final tile needs a per-column bounds check.
                    if virtual_padding and topk % BI != 0:
                        idx = T.if_then_else(
                            column < topk, indices[b_i, s_i, g_i, column], -1
                        )
                    else:
                        idx = indices[b_i, s_i, g_i, column]
                    if direct_indices:
                        valid = T.Cast("uint64", T.Cast("int64", idx)) < T.Cast(
                            "uint64", num_pages
                        )
                    else:
                        valid = (idx >= 0) & (idx < num_pages)
                    if not direct_indices:
                        page_idx_shared[bi_i] = idx
                    mask[bi_i] = valid

                T.sync_threads()
                T.evaluate(
                    T.call_extern(
                        "int32",
                        packed_loader,
                        T.access_ptr(
                            kv_fp8, "r", extent=T.Cast("int64", num_pages) * keep_count
                        ),
                        T.access_ptr(
                            bitmap, "r", extent=T.Cast("int64", num_pages) * 8
                        ),
                        T.access_ptr(indices, "r")
                        if direct_indices
                        else T.access_ptr(page_idx_shared, "r"),
                        T.access_ptr(packed_scratch, "rw"),
                        T.access_ptr(kv_tile0, "w"),
                        T.access_ptr(kv_tile1, "w"),
                        T.access_ptr(kv_tile2, "w"),
                        T.access_ptr(kv_tile3, "w"),
                        T.Cast("int64", num_pages),
                        T.Cast("int64", s_i) * topk + topk_block_i * BI
                        if direct_indices
                        else T.Cast("int64", 0),
                    )
                )
                T.sync_threads()

                for h_i, bi_i in T.Parallel(h_per_block, BI):
                    acc_s[h_i, bi_i] = T.if_then_else(
                        mask[bi_i], 0, -T.infinity(acc_s.dtype)
                    )

                T.gemm(q_tile0, kv_tile0, acc_s, transpose_B=True, clear_accum=False)
                T.gemm(q_tile1, kv_tile1, acc_tile, transpose_B=True, clear_accum=True)
                for h_i, bi_i in T.Parallel(h_per_block, BI):
                    acc_s[h_i, bi_i] += acc_tile[h_i, bi_i]
                T.gemm(
                    q_tile2,
                    kv_tile2,
                    acc_tile,
                    transpose_B=True,
                    clear_accum=True,
                )
                for h_i, bi_i in T.Parallel(h_per_block, BI):
                    acc_s[h_i, bi_i] += acc_tile[h_i, bi_i]
                T.gemm(
                    q_tile3,
                    kv_tile3,
                    acc_tile,
                    transpose_B=True,
                    clear_accum=True,
                )
                for h_i, bi_i in T.Parallel(h_per_block, BI):
                    acc_s[h_i, bi_i] += acc_tile[h_i, bi_i]

                T.copy(m_i, m_i_prev)
                T.reduce_max(acc_s, m_i, dim=1, clear=False)
                for h_i in T.Parallel(h_per_block):
                    alpha[h_i] = T.exp2((m_i_prev[h_i] - m_i[h_i]) * sm_scale)
                for h_i, bi_i in T.Parallel(h_per_block, BI):
                    acc_s[h_i, bi_i] = T.exp2(
                        acc_s[h_i, bi_i] * sm_scale - m_i[h_i] * sm_scale
                    )
                T.reduce_sum(acc_s, sumexp_i, dim=1)
                for h_i in T.Parallel(h_per_block):
                    sumexp[h_i] = sumexp[h_i] * alpha[h_i] + sumexp_i[h_i]
                for h_i, j in T.Parallel(h_per_block, group_size):
                    acc_o_tile0[h_i, j] *= alpha[h_i]
                    acc_o_tile1[h_i, j] *= alpha[h_i]
                    acc_o_tile2[h_i, j] *= alpha[h_i]
                    acc_o_tile3[h_i, j] *= alpha[h_i]

                for h_i, bi_i in T.Parallel(h_per_block, BI):
                    s_fp8_shared[h_i, bi_i] = T.clamp(
                        acc_s[h_i, bi_i] * s_inv_scale_const,
                        -fp8_max_val,
                        fp8_max_val,
                    )
                T.gemm(s_fp8_shared, kv_tile0, sv_tile, clear_accum=True)
                for h_i, j in T.Parallel(h_per_block, group_size):
                    acc_o_tile0[h_i, j] += sv_tile[h_i, j] * s_scale_const
                T.gemm(s_fp8_shared, kv_tile1, sv_tile, clear_accum=True)
                for h_i, j in T.Parallel(h_per_block, group_size):
                    acc_o_tile1[h_i, j] += sv_tile[h_i, j] * s_scale_const
                T.gemm(s_fp8_shared, kv_tile2, sv_tile, clear_accum=True)
                for h_i, j in T.Parallel(h_per_block, group_size):
                    acc_o_tile2[h_i, j] += sv_tile[h_i, j] * s_scale_const
                T.gemm(s_fp8_shared, kv_tile3, sv_tile, clear_accum=True)
                for h_i, j in T.Parallel(h_per_block, group_size):
                    acc_o_tile3[h_i, j] += sv_tile[h_i, j] * s_scale_const

            for h_i in T.Parallel(h_per_block):
                denom = T.if_then_else(sumexp[h_i] == 0.0, 1.0, sumexp[h_i])
                inv_denom[h_i] = 1.0 / denom
            for h_i, j in T.Parallel(h_per_block, group_size):
                acc_o_tile0[h_i, j] *= inv_denom[h_i]
                acc_o_tile1[h_i, j] *= inv_denom[h_i]
                acc_o_tile2[h_i, j] *= inv_denom[h_i]
                acc_o_tile3[h_i, j] *= inv_denom[h_i]

            for h_i in T.Parallel(h_per_block):
                sumexp[h_i] = T.if_then_else(
                    sumexp[h_i] == 0.0,
                    -(2**30),
                    T.log2(sumexp[h_i]) + m_i[h_i] * sm_scale,
                )

            T.copy(acc_o_tile0, partial_o[b_i, s_i, group_i, H0:H1, 0:group_size])
            T.copy(
                acc_o_tile1,
                partial_o[b_i, s_i, group_i, H0:H1, group_size : 2 * group_size],
            )
            T.copy(
                acc_o_tile2,
                partial_o[b_i, s_i, group_i, H0:H1, 2 * group_size : 3 * group_size],
            )
            T.copy(
                acc_o_tile3,
                partial_o[b_i, s_i, group_i, H0:H1, 3 * group_size : 4 * group_size],
            )

            T.copy(sumexp, partial_lse[b_i, s_i, group_i, H0:H1])

    return main.with_attr("global_symbol", "glm_packed_partial")


def remnant_attention(
    q, values, bitmap, indices, sm_scale, *, block_i=32, fast_prefill=False
):
    heads, topk, keep_count = q.shape[1], indices.shape[-1], values.shape[-1]
    if block_i not in (32, 64, 128) or topk % 64:
        raise ValueError(
            "GLM Remnant requires padded selection columns and a supported tile width"
        )
    tiles = (topk + block_i - 1) // block_i
    cu = torch.cuda.get_device_properties(q.device).multi_processor_count
    inner = (
        (tiles + 1) // 2
        if block_i != 32
        else tilelang_kernel._pick_inner_iter(q.shape[0], tiles, cu, 1)
    )
    if fast_prefill and (
        block_i != 32
        or heads != 16
        or keep_count != 256
        or topk != 2112
        or q.shape[0] not in (2048, 8192)
        or inner != tiles
    ):
        raise ValueError("Fast GLM prefill requires H16 Q2048/Q8192 and keep-count 256")
    partial = remnant_partial(
        heads,
        topk,
        keep_count=keep_count,
        sm_scale=sm_scale,
        block_I=block_i,
        inner_iter=inner,
        fast_prefill=fast_prefill,
    )
    outputs, lse = partial(
        q.to(torch.float8_e4m3fn).unsqueeze(0),
        values.view(torch.float8_e4m3fn).reshape(1, -1, 1, keep_count),
        bitmap,
        indices.unsqueeze(0),
    )
    if fast_prefill:
        # This specialization emits one normalized BF16 partial per query.
        return outputs.squeeze(2)
    groups = (tiles + inner - 1) // inner
    combine = sparse_mla_fwd_decode_combine(
        heads, 512, groups * block_i, head_per_block=4, block_I=block_i, threads=128
    )
    return combine(outputs, lse)
