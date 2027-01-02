"""The pruned cache's decode reader (``inkling2_pruned_decode_sm90``) for native's MXFP8 cache.

A control, off by default: with ``SGLANG_INKLING2_MXFP8_CUDA_DECODE=1`` native gets every speed-up
of that reader that has nothing to do with pruning (``mxfp8_decode_sm90.cuh``).
Its full-attention pages then also hold one KV head after another, as pruned pages do
(``HeadMajorMXFP8KVPool``).

Author: Winston Cai.
"""

import logging
import os

import torch

from sglang.kernels.jit.utils import cache_once, load_jit
from sglang.kernels.ops.attention.inkling2_pruned_decode_sm90 import split_count
from sglang.kernels.ops.kvcache.mxfp8_dequant_paged import (
    MXFP8_PAGE,
    mxfp8_scale_words,
)

ENABLED = os.environ.get("SGLANG_INKLING2_MXFP8_CUDA_DECODE") == "1"
HEAD_DIM = 128
logger = logging.getLogger(__name__)


@cache_once
def _module(kv_heads: int, group: int, by_head: bool):
    logger.info("Decoding native's MXFP8 cache with the control reader")
    return load_jit(
        "inkling2_mxfp8_decode_sm90",
        str(kv_heads),
        str(group),
        str(int(by_head)),
        cuda_files=[
            "inkling2/pruned_decode_sm90.cuh",
            "inkling2/mxfp8_decode_sm90.cuh",
        ],
        cuda_wrappers=[
            (
                "run",
                f"inkling2_mxfp8_decode::run<{kv_heads}, {group}, {str(by_head).lower()}>",
            )
        ],
    )


def mxfp8_decode_partials(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    page_table: torch.Tensor,
    lengths: torch.Tensor,
    rel_bias: torch.Tensor,
    softmax_scale: float,
    *,
    k_scale: torch.Tensor,
    v_scale: torch.Tensor,
    by_head: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``decode_partials`` for one query per sequence, no window and an MXFP8 cache. `by_head`:
    its pages hold the codes of one head after another (``HeadMajorMXFP8KVPool``)."""
    batch, heads, dim = q.shape
    _, page_size, kv_heads, _ = k_cache.shape
    group = heads // kv_heads
    assert q.dtype == rel_bias.dtype == torch.bfloat16 and q.stride(-1) == 1
    assert dim == HEAD_DIM and page_size == MXFP8_PAGE and lengths.shape[0] == batch
    assert group <= 4 and heads == kv_heads * group and rel_bias.stride(-1) == 1
    assert k_cache.shape == v_cache.shape and k_cache.shape[-1] == dim
    assert k_cache.dtype == v_cache.dtype == torch.float8_e4m3fn
    assert k_cache.is_contiguous() and v_cache.is_contiguous()
    assert page_table.dtype == lengths.dtype == torch.int32
    splits = split_count(batch * kv_heads, page_table.shape[1] * page_size)
    shape = (splits, batch, 1, heads)
    o = torch.empty((*shape, dim), dtype=torch.float32, device=q.device)
    m = torch.empty(shape, dtype=torch.float32, device=q.device)
    l = torch.empty_like(m)
    words = (mxfp8_scale_words(x, dim) for x in (k_scale, v_scale))
    _module(kv_heads, group, by_head).run(
        q, k_cache, v_cache, *words, page_table, lengths, rel_bias, o, m, l,
        softmax_scale,
    )  # fmt: skip
    return o, m, l
