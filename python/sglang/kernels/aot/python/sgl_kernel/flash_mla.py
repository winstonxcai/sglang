"""Python bindings and dispatch for the Remnant FlashMLA extension.

Author: Winston Cai.
"""

import dataclasses
from typing import Optional, Tuple

import torch

try:
    from sgl_kernel import flashmla_ops  # triggers TORCH extension registration
except Exception as _e:
    _flashmla_import_error = _e
else:
    _flashmla_import_error = None

_IMPORT_ERROR = ImportError(
    "Failed to load sgl_kernel.flashmla_ops extension. Ensure CUDA Driver >= 12.4"
)

# 512 fp8 values + 4 fp32 scales; FlashMLA's V4.1 format has the same size.
_V32_NO_ROPE_BYTES_PER_TOKEN = 528


@dataclasses.dataclass
class FlashMLASchedMeta:
    """Tile scheduler metadata for the newer FlashMLA Python API."""

    @dataclasses.dataclass
    class Config:
        b: int
        s_q: int
        h_q: int
        page_block_size: int
        h_k: int
        causal: bool
        is_fp8_kvcache: bool
        topk: Optional[int]
        extra_page_block_size: Optional[int]
        extra_topk: Optional[int]

    have_initialized: bool = False
    config: Optional[Config] = None
    tile_scheduler_metadata: Optional[torch.Tensor] = None
    num_splits: Optional[torch.Tensor] = None


def get_mla_metadata(
    cache_seqlens: Optional[torch.Tensor] = None,
    num_q_tokens_per_head_k: Optional[int] = None,
    num_heads_k: Optional[int] = None,
    num_heads_q: Optional[int] = None,
    is_fp8_kvcache: bool = False,
    topk: Optional[int] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Arguments:
        cache_seqlens: (batch_size), dtype torch.int32.
        num_q_tokens_per_head_k: Equals to num_q_tokens_per_q_seq * num_heads_q // num_heads_k.
        num_heads_k: The number of k heads.
        num_heads_q: The number of q heads. This argument is optional when sparse attention is not enabled
        is_fp8_kvcache: Whether the k_cache and v_cache are in fp8 format.
        topk: If not None, sparse attention will be enabled, and only tokens in the `indices` array passed to `flash_mla_with_kvcache_sm90` will be attended to.

    Returns:
        tile_scheduler_metadata: (num_sm_parts, TileSchedulerMetaDataSize), dtype torch.int32.
        num_splits: (batch_size + 1), dtype torch.int32.
    """
    if _flashmla_import_error is not None:
        raise _IMPORT_ERROR from _flashmla_import_error

    if cache_seqlens is None:
        return FlashMLASchedMeta(), None

    assert num_q_tokens_per_head_k is not None
    assert num_heads_k is not None

    if is_fp8_kvcache and topk is None:
        return torch.ops.sgl_kernel.get_mla_decoding_metadata_dense_fp8.default(
            cache_seqlens,
            num_q_tokens_per_head_k,
            num_heads_k,
        )
    return torch.ops.sgl_kernel.get_mla_decoding_metadata.default(
        cache_seqlens,
        num_q_tokens_per_head_k,
        num_heads_k,
        num_heads_q,
        is_fp8_kvcache,
        topk,
    )


def flash_mla_with_kvcache(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    block_table: Optional[torch.Tensor],
    cache_seqlens: Optional[torch.Tensor],
    head_dim_v: int,
    tile_scheduler_metadata: torch.Tensor | FlashMLASchedMeta,
    num_splits: Optional[torch.Tensor] = None,
    softmax_scale: Optional[float] = None,
    causal: bool = False,
    descale_q: torch.Tensor | None = None,
    descale_k: torch.Tensor | None = None,
    is_fp8_kvcache: bool = False,
    indices: Optional[torch.Tensor] = None,
    attn_sink: Optional[torch.Tensor] = None,
    extra_k_cache: Optional[torch.Tensor] = None,
    extra_indices_in_kvcache: Optional[torch.Tensor] = None,
    topk_length: Optional[torch.Tensor] = None,
    extra_topk_length: Optional[torch.Tensor] = None,
    kv_format: Optional[str] = None,
    remnant_buffers: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None,
    remnant_raw_indices: Optional[torch.Tensor] = None,
    remnant_freqs: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Arguments:
        q: (batch_size, seq_len_q, num_heads_q, head_dim).
        k_cache: (num_blocks, page_block_size, num_heads_k, head_dim).
        block_table: (batch_size, max_num_blocks_per_seq), torch.int32.
        cache_seqlens: (batch_size), torch.int32.
        head_dim_v: Head dimension of v.
        tile_scheduler_metadata: (num_sm_parts, TileSchedulerMetaDataSize), torch.int32, returned by get_mla_metadata.
        num_splits: (batch_size + 1), torch.int32, returned by get_mla_metadata.
        softmax_scale: float. The scale of QK^T before applying softmax. Default to 1 / sqrt(head_dim).
        causal: bool. Whether to apply causal attention mask.
        descale_q: (batch_size), torch.float32. Descaling factors for Q, used for fp8 quantization.
        descale_k: (batch_size), torch.float32. Descaling factors for K, used for fp8 quantization.
        is_fp8_kvcache: bool. Whether the k_cache and v_cache are in fp8 format. For the format of FP8 KV cache, please refer to README.md
        indices: (batch_size, seq_len_q, topk), torch.int32. If not None, sparse attention will be enabled, and only tokens in the `indices` array will be attended to. Invalid indices should be set to -1 or numbers >= total_seq_len_kv. For details about how to set up `indices`, please refer to README.md.
        kv_format: Optional[str]. Sparse attention only: the layout of `k_cache` ("V32", "V32_NO_ROPE", "V4", "V41"). When omitted it is detected from the shape. V3.2-no-RoPE and V4.1 are both 528 bytes per token with head_dim 512: with FlashMLASchedMeta such a cache is read as V41, with tensor tile_scheduler_metadata as V32_NO_ROPE.

    Returns:
        out: (batch_size, seq_len_q, num_heads_q, head_dim_v).
        softmax_lse: (batch_size, num_heads_q, seq_len_q), torch.float32.
    """
    if _flashmla_import_error is not None:
        raise _IMPORT_ERROR from _flashmla_import_error

    if softmax_scale is None:
        softmax_scale = q.shape[-1] ** (-0.5)
    if isinstance(tile_scheduler_metadata, FlashMLASchedMeta):
        return _flash_mla_with_kvcache_sched_meta(
            q=q,
            k_cache=k_cache,
            block_table=block_table,
            cache_seqlens=cache_seqlens,
            head_dim_v=head_dim_v,
            sched_meta=tile_scheduler_metadata,
            num_splits=num_splits,
            softmax_scale=softmax_scale,
            causal=causal,
            is_fp8_kvcache=is_fp8_kvcache,
            indices=indices,
            attn_sink=attn_sink,
            extra_k_cache=extra_k_cache,
            extra_indices_in_kvcache=extra_indices_in_kvcache,
            topk_length=topk_length,
            extra_topk_length=extra_topk_length,
            kv_format=kv_format,
            remnant_buffers=remnant_buffers,
            remnant_raw_indices=remnant_raw_indices,
            remnant_freqs=remnant_freqs,
        )

    if remnant_buffers is not None:
        raise ValueError(
            "Remnant requires FlashMLASchedMeta, not legacy tensor metadata"
        )
    assert num_splits is not None
    assert block_table is not None
    assert cache_seqlens is not None
    assert attn_sink is None
    assert extra_k_cache is None
    assert extra_indices_in_kvcache is None
    assert topk_length is None
    assert extra_topk_length is None
    if indices is not None:
        assert causal == False, "causal must be `false` if sparse attention is enabled."
    assert (descale_q is None) == (descale_k is None), (
        "descale_q and descale_k should be both None or both not None"
    )

    if indices is not None:
        assert is_fp8_kvcache, "is_fp8_kvcache must be True for sparse attention"
        # The tensor-metadata API predates V4.1, so its 528 B/token cache is V3.2 without RoPE.
        if (
            kv_format is None
            and q.shape[-1] == 512
            and k_cache.shape[-1] == _V32_NO_ROPE_BYTES_PER_TOKEN
        ):
            kv_format = "V32_NO_ROPE"
        out, softmax_lse, _, _ = torch.ops.sgl_kernel.sparse_decode_fwd.default(
            q,
            k_cache,
            indices,
            topk_length,
            attn_sink,
            tile_scheduler_metadata,
            num_splits,
            extra_k_cache,
            extra_indices_in_kvcache,
            extra_topk_length,
            head_dim_v,
            softmax_scale,
            kv_format,
        )
        return out, softmax_lse

    assert kv_format is None, "kv_format only applies to sparse attention"
    if q.element_size() == 1:
        out, softmax_lse = torch.ops.sgl_kernel.fwd_kvcache_mla_fp8.default(
            q,
            k_cache,
            head_dim_v,
            cache_seqlens,
            block_table,
            softmax_scale,
            causal,
            tile_scheduler_metadata,
            num_splits,
            descale_q,
            descale_k,
        )
    else:
        out, softmax_lse = torch.ops.sgl_kernel.fwd_kvcache_mla.default(
            q,
            k_cache,
            head_dim_v,
            cache_seqlens,
            block_table,
            softmax_scale,
            causal,
            tile_scheduler_metadata,
            num_splits,
            is_fp8_kvcache,
            None,
            attn_sink,
            extra_k_cache,
            extra_indices_in_kvcache,
            topk_length,
            extra_topk_length,
        )
    return out, softmax_lse


def _flash_mla_with_kvcache_sched_meta(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    block_table: Optional[torch.Tensor],
    cache_seqlens: Optional[torch.Tensor],
    head_dim_v: int,
    sched_meta: FlashMLASchedMeta,
    num_splits: Optional[torch.Tensor],
    softmax_scale: float,
    causal: bool,
    is_fp8_kvcache: bool,
    indices: Optional[torch.Tensor],
    attn_sink: Optional[torch.Tensor],
    extra_k_cache: Optional[torch.Tensor],
    extra_indices_in_kvcache: Optional[torch.Tensor],
    topk_length: Optional[torch.Tensor],
    extra_topk_length: Optional[torch.Tensor],
    kv_format: Optional[str],
    remnant_buffers: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    remnant_raw_indices: Optional[torch.Tensor],
    remnant_freqs: Optional[torch.Tensor],
) -> Tuple[torch.Tensor, torch.Tensor]:
    assert num_splits is None, "num_splits must be None with FlashMLASchedMeta"

    topk = indices.shape[-1] if indices is not None else None
    extra_page_block_size = (
        extra_k_cache.shape[1] if extra_k_cache is not None else None
    )
    extra_topk = (
        extra_indices_in_kvcache.shape[-1]
        if extra_indices_in_kvcache is not None
        else None
    )

    if not sched_meta.have_initialized:
        sched_meta.have_initialized = True
        sched_meta.config = FlashMLASchedMeta.Config(
            b=q.shape[0],
            s_q=q.shape[1],
            h_q=q.shape[2],
            page_block_size=k_cache.shape[1],
            h_k=k_cache.shape[2],
            causal=causal,
            is_fp8_kvcache=is_fp8_kvcache,
            topk=topk,
            extra_page_block_size=extra_page_block_size,
            extra_topk=extra_topk,
        )
    else:
        helper_msg = (
            " Input arguments are inconsistent with FlashMLASchedMeta. Reuse a "
            "scheduler only for matching tensor shapes and sparse settings."
        )
        assert sched_meta.config is not None
        assert sched_meta.config.b == q.shape[0], helper_msg
        assert sched_meta.config.s_q == q.shape[1], helper_msg
        assert sched_meta.config.h_q == q.shape[2], helper_msg
        assert sched_meta.config.page_block_size == k_cache.shape[1], helper_msg
        assert sched_meta.config.h_k == k_cache.shape[2], helper_msg
        assert sched_meta.config.causal == causal, helper_msg
        assert sched_meta.config.is_fp8_kvcache == is_fp8_kvcache, helper_msg
        assert sched_meta.config.topk == topk, helper_msg
        assert sched_meta.config.extra_page_block_size == extra_page_block_size, (
            helper_msg
        )
        assert sched_meta.config.extra_topk == extra_topk, helper_msg

    if topk is not None:
        assert not causal, "causal must be False when sparse attention is enabled"
        assert is_fp8_kvcache, "is_fp8_kvcache must be True for sparse attention"
        if remnant_buffers is not None:
            assert extra_k_cache is None
            assert remnant_raw_indices is not None and remnant_freqs is not None
            values, bitmaps, scales = remnant_buffers
            out, lse, new_tile_scheduler_metadata, new_num_splits = (
                torch.ops.sgl_kernel.remnant_sparse_decode_fwd.default(
                    q,
                    k_cache,
                    indices,
                    topk_length,
                    attn_sink,
                    sched_meta.tile_scheduler_metadata,
                    sched_meta.num_splits,
                    extra_indices_in_kvcache,
                    extra_topk_length,
                    values,
                    bitmaps,
                    scales,
                    remnant_raw_indices,
                    remnant_freqs,
                    head_dim_v,
                    softmax_scale,
                )
            )
            sched_meta.tile_scheduler_metadata = new_tile_scheduler_metadata
            sched_meta.num_splits = new_num_splits
            return out, lse
        out, lse, new_tile_scheduler_metadata, new_num_splits = (
            torch.ops.sgl_kernel.sparse_decode_fwd.default(
                q,
                k_cache,
                indices,
                topk_length,
                attn_sink,
                sched_meta.tile_scheduler_metadata,
                sched_meta.num_splits,
                extra_k_cache,
                extra_indices_in_kvcache,
                extra_topk_length,
                head_dim_v,
                softmax_scale,
                kv_format,
            )
        )
    else:
        assert kv_format is None, "kv_format only applies to sparse attention"
        assert block_table is not None and cache_seqlens is not None
        assert attn_sink is None
        assert extra_k_cache is None
        assert extra_indices_in_kvcache is None
        assert topk_length is None
        assert extra_topk_length is None
        out, lse, new_tile_scheduler_metadata, new_num_splits = (
            torch.ops.sgl_kernel.dense_decode_fwd.default(
                q,
                k_cache,
                head_dim_v,
                cache_seqlens,
                block_table,
                softmax_scale,
                causal,
                sched_meta.tile_scheduler_metadata,
                sched_meta.num_splits,
            )
        )

    sched_meta.tile_scheduler_metadata = new_tile_scheduler_metadata
    sched_meta.num_splits = new_num_splits
    return out, lse


def flash_mla_sparse_fwd(
    q: torch.Tensor,
    kv: torch.Tensor,
    indices: torch.Tensor,
    sm_scale: float,
    d_v: int = 512,
    attn_sink: Optional[torch.Tensor] = None,
    topk_length: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Sparse attention prefill kernel

    Args:
        q: [s_q, h_q, d_qk], bfloat16
        kv: [s_kv, h_kv, d_qk], bfloat16
        indices: [s_q, h_kv, topk], int32. Invalid indices should be set to -1 or numbers >= s_kv
        sm_scale: float
        d_v: The dimension of value vectors. Can only be 512

    Returns:
        (output, max_logits, lse)
        About the definition of output, max_logits and lse, please refer to README.md
        - output: [s_q, h_q, d_v], bfloat16
        - max_logits:  [s_q, h_q], float
        - lse: [s_q, h_q], float, 2-based log-sum-exp
    """
    if _flashmla_import_error is not None:
        raise _IMPORT_ERROR from _flashmla_import_error

    results = torch.ops.sgl_kernel.sparse_prefill_fwd.default(
        q, kv, indices, sm_scale, d_v, attn_sink, topk_length
    )
    return results


def flash_mla_fp4_sparse_fwd(
    q: torch.Tensor,
    kv: torch.Tensor,
    indices: torch.Tensor,
    sm_scale: float,
    d_v: int = 512,
    attn_sink: Optional[torch.Tensor] = None,
    topk_length: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """BF16 D512 SM90 prefill for explicit FP4 caches, including SWA-only layers.

    Author: Winston Cai. Inputs use the stock sparse prefill tensor contract;
    separate instantiations allow role-divergent named-barrier participation.
    """
    if _flashmla_import_error is not None:
        raise _IMPORT_ERROR from _flashmla_import_error

    return torch.ops.sgl_kernel.fp4_sparse_prefill_fwd.default(
        q, kv, indices, sm_scale, d_v, attn_sink, topk_length
    )


def flash_mla_with_fp4_kvcache(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    indices: torch.Tensor,
    extra_k_cache: torch.Tensor,
    extra_indices_in_kvcache: torch.Tensor,
    *,
    packed: bool = False,
    topk_length: Optional[torch.Tensor] = None,
    extra_topk_length: Optional[torch.Tensor] = None,
    attn_sink: Optional[torch.Tensor] = None,
    softmax_scale: Optional[float] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """SM90 decode over V4 SWA and post-RoPE V4.1 FP4 global pages.

    Author: Winston Cai.
    Pages are uint8 [pages,P,1,288 or 224] views over SoA bytes: P data
    rows (256 unpruned FP4 codes or 128 codes + 64 bitmap bytes), then P 32-byte E4M3
    scale rows. Eight bitmap words are MSB-first. Indices are physical int32
    [B,S,K] padded to 64; lengths [B] mask poison outside valid selections.
    Scheduling is regenerated on the current stream on every invocation,
    including graph replay with changing lengths. No cache reconstruction.
    """
    scale = softmax_scale if softmax_scale is not None else q.shape[-1] ** -0.5
    out, lse, _, _ = torch.ops.sgl_kernel.fp4_sparse_decode_fwd.default(
        q,
        k_cache,
        indices,
        topk_length,
        attn_sink,
        extra_k_cache,
        extra_indices_in_kvcache,
        extra_topk_length,
        packed,
        scale,
    )
    return out, lse


def verify_remnant_kernels() -> None:
    """Verify the extension and dispatch keys used for serving and tracing."""
    if _flashmla_import_error is not None:
        raise _IMPORT_ERROR from _flashmla_import_error
    for name, dispatch_key in (
        ("remnant_store_c4", "CUDA"),
        ("remnant_store_fp4", "CUDA"),
        ("remnant_store_fp8", "CUDA"),
        ("remnant_attention", "CUDA"),
        ("remnant_attention", "Meta"),
    ):
        qualified = f"sgl_kernel::{name}"
        if not hasattr(torch.ops.sgl_kernel, name):
            raise RuntimeError(f"serving FlashMLA extension is missing {qualified}")
        if not torch._C._dispatch_has_kernel_for_dispatch_key(qualified, dispatch_key):
            raise RuntimeError(f"{qualified} is missing its {dispatch_key} kernel")


def remnant_store_c4(latent, norm_weight, norm_eps, plan, locations, decode, buffers):
    """Write caller-owned C4 value, bitmap and scale planes on the current stream."""
    if _flashmla_import_error is not None:
        raise _IMPORT_ERROR from _flashmla_import_error
    return torch.ops.sgl_kernel.remnant_store_c4(
        latent, norm_weight, norm_eps, plan, locations, decode, *buffers
    )


def remnant_store_fp4(latent, locations, pages, page_size, count, freqs_cis=None):
    """Write post-RoPE FP4 rows into one V4.1 cache owner's paged storage."""
    if _flashmla_import_error is not None:
        raise _IMPORT_ERROR from _flashmla_import_error
    freqs = None if freqs_cis is None else torch.view_as_real(freqs_cis)
    return torch.ops.sgl_kernel.remnant_store_fp4(
        latent, locations, pages, page_size, count, freqs
    )


def remnant_store_fp8(rows, locations, pages, page_size, count):
    """Prune finished native rows into one V4.1 cache owner's FP8 paged storage."""
    if _flashmla_import_error is not None:
        raise _IMPORT_ERROR from _flashmla_import_error
    return torch.ops.sgl_kernel.remnant_store_fp8(
        rows, locations, pages, page_size, count
    )


def remnant_attention(
    q,
    swa,
    swa_ids,
    swa_lengths,
    extra_ids,
    extra_lengths,
    extra,
    bitmap,
    scales,
    raw_ids,
    freqs,
    sink,
    scale,
    keep_count,
):
    """Run packed prefill or decode with physical cache IDs and separate RoPE positions."""
    if _flashmla_import_error is not None:
        raise _IMPORT_ERROR from _flashmla_import_error
    return torch.ops.sgl_kernel.remnant_attention(
        q,
        swa.view(torch.uint8),
        swa_ids,
        swa_lengths,
        extra_ids,
        extra_lengths,
        extra.view(torch.uint8),
        bitmap,
        scales,
        raw_ids,
        freqs,
        sink,
        scale,
        keep_count,
    )
