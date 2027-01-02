"""Milliseconds of one Inkling 2 layer's cache reads, native's MXFP8 rows against pruned ones
(256 of 512): unpacking into prefill's BF16 workspace, and decode. Shapes are those of a LongSWE
replay. Native's rows are also unpacked with the pruned unpacker's general speed-ups (`matched`),
and with those from pages that hold one head after another, as pruned pages do. Keys and values are
different tensors: one tensor for both would halve the memory traffic.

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
from sglang.kernels.ops.kvcache import inkling2_pruned_rows as inkling2
from sglang.kernels.ops.kvcache.mxfp8_dequant_paged import mxfp8_dequant_paged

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
        case = (table[:count], lengths[:count], cu_q)
        native, matched = (
            timed(
                lambda: mxfp8_dequant_paged(
                    *full, *scales, *space, *case, matched=matched
                )
            )
            for matched in (False, True)
        )
        # One page per head, and one request per head to read it.
        by_head = (
            (table[:count, None] * kv_heads + torch.arange(kv_heads)[:, None])
            .flatten(0, 1)
            .int(),
            lengths[:count].repeat_interleave(kv_heads),
            torch.arange(count * kv_heads + 1, dtype=torch.int32) * 1024,
        )
        head_pages = timed(
            lambda: mxfp8_dequant_paged(
                *(x.view(-1, 1, dim) for x in full),
                *(x.view(-1, 1, 32, 4, 4) for x in scales),
                *(x.view(-1, 1, dim) for x in space),
                *by_head,
                matched=True,
            )
        )
        ours = timed(
            lambda: inkling2.unpack_pruned_pages(
                *pruned, *space, table[:count], lengths[:count], page_size=page
            )
        )
        print(
            f"inkling2 unpack {count} x {length} | native {native}, "
            f"matched {matched}, matched with pages by head {head_pages}, pruned {ours}"
        )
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
    bench_inkling2()
