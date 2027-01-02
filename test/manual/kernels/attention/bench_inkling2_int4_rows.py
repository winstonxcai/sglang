"""Milliseconds of one Inkling 2 layer's cache writes and reads: native's MXFP8 rows against
4-bit ones, in the server's own kernels.

Shapes are those of a LongSWE replay. Keys and values are different tensors: one tensor for
both would halve the memory traffic.

Author: Winston Cai.
"""

import time

import torch

from sglang.kernels.ops.attention.inkling2_int4_decode_sm90 import int4_decode_partials
from sglang.kernels.ops.attention.inkling2_mxfp8_decode_sm90 import (
    mxfp8_decode_partials,
)
from sglang.kernels.ops.kvcache.inkling2_int4_rows import (
    HEAD_DIM,
    PAGE_SIZE,
    VECTOR_BYTES,
    store_int4_vectors,
    unpack_int4_pages,
)
from sglang.kernels.ops.kvcache.mxfp8_dequant_paged import mxfp8_dequant_paged
from sglang.kernels.ops.kvcache.mxfp8_quant_store_kv import quant_store_kv_mxfp8

KV_HEADS, GROUP, BATCH, LENGTH = 8, 3, 24, 150_000
CHUNK = 1 << 17


def timed(run, repeat=20) -> float:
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
    return sorted(found)[1]


def report(what, native, int4) -> None:
    print(f"{what} | native {timed(native):.3f}, int4 {timed(int4):.3f}", flush=True)


def main() -> None:
    pages = -(-LENGTH // PAGE_SIZE)
    slots = (1 + BATCH * pages) * PAGE_SIZE
    full = [
        torch.zeros(slots, KV_HEADS, HEAD_DIM, dtype=torch.float8_e4m3fn)
        for _ in range(2)
    ]
    scales = [
        torch.zeros(slots // PAGE_SIZE, KV_HEADS, 32, 4, 4, dtype=torch.uint8)
        for _ in range(2)
    ]
    packed = [
        torch.zeros(slots, KV_HEADS, VECTOR_BYTES, dtype=torch.uint8) for _ in range(2)
    ]
    for at in range(0, slots, CHUNK):
        loc = torch.arange(at, min(slots, at + CHUNK))
        k, v = torch.randn(2, len(loc), KV_HEADS, HEAD_DIM).bfloat16()
        quant_store_kv_mxfp8(k, v, loc, *full, *scales)
        store_int4_vectors(k, loc, packed[0])
        store_int4_vectors(v, loc, packed[1])

    for tokens in (BATCH, 8192):
        loc = 1 + torch.randperm(slots - 1)[:tokens]
        k, v = torch.randn(2, tokens, KV_HEADS, HEAD_DIM).bfloat16()

        def store():
            store_int4_vectors(k, loc, packed[0])
            store_int4_vectors(v, loc, packed[1])

        report(
            f"write {tokens} tokens",
            lambda: quant_store_kv_mxfp8(k, v, loc, *full, *scales),
            store,
        )

    table = (1 + torch.randperm(BATCH * pages)).view(BATCH, pages).int()
    lengths = torch.full((BATCH,), LENGTH, dtype=torch.int32)
    space = [torch.zeros(slots, KV_HEADS, HEAD_DIM).bfloat16() for _ in range(2)]
    for count in (1, 4):
        where = table[:count], lengths[:count]
        cu_q = torch.arange(count + 1, dtype=torch.int32) * 1024
        report(
            f"unpack {count} x {LENGTH}",
            lambda: mxfp8_dequant_paged(*full, *scales, *space, *where, cu_q),
            lambda: unpack_int4_pages(*packed, *space, *where, page_size=PAGE_SIZE),
        )

    bias = torch.randn(BATCH, KV_HEADS * GROUP, 1024).bfloat16()
    q = torch.randn(BATCH, KV_HEADS * GROUP, HEAD_DIM).bfloat16()
    full, packed = (
        [x.view(-1, PAGE_SIZE, KV_HEADS, x.shape[-1]) for x in cache]
        for cache in (full, packed)
    )
    for count in (1, 8, 16, 24):
        args = table[:count], lengths[:count], bias[:count], 0.09
        report(
            f"decode {count} x {LENGTH} (native's rows in our reader)",
            lambda: mxfp8_decode_partials(
                q[:count], *full, *args, k_scale=scales[0], v_scale=scales[1]
            ),
            lambda: int4_decode_partials(q[:count], *packed, *args),
        )


if __name__ == "__main__":
    torch.manual_seed(0)
    torch.set_default_device("cuda")
    main()
