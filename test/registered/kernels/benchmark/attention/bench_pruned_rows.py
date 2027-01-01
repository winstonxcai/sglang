"""Milliseconds of one layer's cache reads, native's FP8 rows against pruned ones (256 of 512).

Qwen4: chunk prefill, whose queries each select 512 blocks of 4 tokens. Inkling 2: unpacking
into prefill's BF16 workspace, and decode. Shapes are those of a LongSWE replay. Keys and values
are different tensors: one tensor for both would halve the memory traffic.

Author: Winston Cai.
"""

import time

import torch

from sglang.kernels.ops.attention.inkling2_mxfp8_decode_sm90 import (
    mxfp8_decode_partials,
)
from sglang.kernels.ops.attention.inkling2_pruned_decode_sm90 import (
    pruned_decode_partials,
)
from sglang.kernels.ops.attention.qsa_pruned_sm90 import (
    qsa_pruned_attention,
    resolve_slots,
)
from sglang.kernels.ops.kvcache import inkling2_pruned_rows as inkling2
from sglang.kernels.ops.kvcache import qsa_pruned_rows as qwen4
from sglang.kernels.ops.kvcache.mxfp8_dequant_paged import mxfp8_dequant_paged
from sglang.srt.layers.attention.qsa.sparse_attn import sparse_gqa_paged_prefill_triton

CHUNK = 1 << 18


def timed(run, repeat=20):
    for _ in range(3):
        run()
    found = []
    for _ in range(3):
        torch.cuda.synchronize()
        begin = time.perf_counter()
        for _ in range(repeat):
            run()
        torch.cuda.synchronize()
        found.append((time.perf_counter() - begin) / repeat * 1e3)
    return f"{sorted(found)[1]:.3f}"


def caches(slots, heads, dim, row_bytes, store):
    """Native FP8 keys and values, and the same vectors pruned."""
    full, pruned = (
        [torch.zeros(slots, heads, n, dtype=torch.float8_e4m3fn) for _ in range(2)]
        for n in (dim, row_bytes)
    )
    for part in range(2):
        for at in range(0, slots, CHUNK):
            loc = torch.arange(at, min(slots, at + CHUNK))
            x = torch.randn(len(loc), heads, dim).bfloat16()
            full[part][loc] = x.to(torch.float8_e4m3fn)
            store(x, loc, pruned[part])
    return full, pruned, x


def bench_qwen4():
    heads, kv_heads, dim, slots, length = 16, 2, qwen4.HEAD_DIM, 1_560_000, 183_000
    full, pruned, x = caches(
        slots, kv_heads, dim, qwen4.row_bytes(128), qwen4.store_pruned_rows
    )
    loc = torch.arange(1, 8193)
    print(
        f"qwen4 store 8192 tokens | pruned {timed(lambda: qwen4.store_pruned_rows(x[:8192], loc, pruned[0]))}"
    )
    # Pages of 64 tokens from anywhere in the pool.
    pages = torch.randperm(slots // 64 - 1)[: -(-length // 64), None]
    table = (pages * 64 + torch.arange(64) + 1).flatten()[None, :length].int()
    lengths = torch.tensor([length], dtype=torch.int32)
    for queries, used in (
        (24, 1.0),
        (100, 0.17),
        (400, 0.26),
        (1200, 0.39),
        (8192, 0.9),
    ):
        pool = torch.randperm(length // 4 - 1)[: int(used * length / 4)]
        blocks = torch.cat(
            [
                pool[torch.rand(min(1024, queries - at), len(pool)).topk(512).indices]
                for at in range(0, queries, 1024)
            ]
        )
        index = (blocks[..., None] * 4 + torch.arange(4)).flatten(1).int()
        q = torch.randn(queries, heads, dim).bfloat16()
        cu_q = torch.tensor([0, queries], dtype=torch.int32)
        rows = torch.zeros(queries, dtype=torch.int64)
        row_lengths = lengths.expand(queries).contiguous()

        def native():
            sparse_gqa_paged_prefill_triton(
                q, *full, table, index, cu_q, lengths, dim**-0.5, max_q=queries
            )

        def ours():
            picked = resolve_slots(index, table, rows, row_lengths)
            qsa_pruned_attention(q, *pruned, picked, dim**-0.5)

        print(
            f"qwen4 {queries} queries of {length} | native {timed(native)}, pruned {timed(ours)}",
            flush=True,
        )


def bench_inkling2():
    kv_heads, group, dim, page = 8, 3, inkling2.HEAD_DIM, inkling2.PAGE_SIZE
    batch, length = 16, 150_000
    pages = -(-length // page)
    slots = (1 + batch * pages) * page
    full, pruned, x = caches(
        slots, kv_heads, dim, inkling2.vector_bytes(64), inkling2.store_pruned_vectors
    )
    loc = torch.arange(1, 8193)
    print(
        f"inkling2 store 8192 tokens | pruned {timed(lambda: inkling2.store_pruned_vectors(x[:8192], loc, pruned[0]))}"
    )
    scales = [
        torch.randint(124, 129, (slots // page, kv_heads, 32, 4, 4), dtype=torch.uint8)
        for _ in range(2)
    ]
    table = (1 + torch.randperm(batch * pages)).view(batch, pages).int()
    lengths = torch.full((batch,), length, dtype=torch.int32)
    space = [torch.zeros(slots, kv_heads, dim, dtype=torch.bfloat16) for _ in range(2)]
    for count in (1, 4):
        cu_q = torch.arange(count + 1, dtype=torch.int32) * 1024
        native = timed(
            lambda: mxfp8_dequant_paged(
                *full, *scales, *space, table[:count], lengths[:count], cu_q
            )
        )
        ours = timed(
            lambda: inkling2.unpack_pruned_pages(
                *pruned, *space, table[:count], lengths[:count], page_size=page
            )
        )
        print(f"inkling2 unpack {count} x {length} | native {native}, pruned {ours}")
    q = torch.randn(batch, kv_heads * group, dim).bfloat16()
    bias = torch.randn(batch, kv_heads * group, 1024).bfloat16()
    k, v, kept_k, kept_v = (
        y.view(-1, page, kv_heads, y.shape[-1]) for y in (*full, *pruned)
    )
    native = timed(
        lambda: mxfp8_decode_partials(
            q, k, v, table, lengths, bias, 0.09, k_scale=scales[0], v_scale=scales[1]
        )
    )
    ours = timed(
        lambda: pruned_decode_partials(q, kept_k, kept_v, table, lengths, bias, 0.09)
    )
    print(
        f"inkling2 decode {batch} x {length} | native's rows, same reader {native}, pruned {ours}"
    )


if __name__ == "__main__":
    torch.manual_seed(0)
    torch.set_default_device("cuda")
    bench_qwen4()
    torch.cuda.empty_cache()
    bench_inkling2()
