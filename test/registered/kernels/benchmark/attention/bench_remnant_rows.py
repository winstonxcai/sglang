"""Benchmark pruned cache rows against the native rows they replace.

- ``v41_store``: finished rows into the cache. Pruned rows also find their largest values.
- ``v41_prefill``: selected rows to the BF16 workspace, for one chunk.
- ``v41_decode``: selected rows to V4 pages. Native reads its cache in place, so this
  whole step is extra; ``bs`` requests select 512 rows each.
- ``glm_decode``: TileLang attention over ``bs`` queries of 16 heads (TP4).

Author: Winston Cai.
"""

from functools import partial

import torch

from sglang.kernels.jit.benchmark import marker
from sglang.kernels.jit.benchmark.utils import DEFAULT_DEVICE, create_random
from sglang.kernels.ops.attention.dsa.tilelang_kernel import tilelang_sparse_fwd
from sglang.kernels.ops.attention.dsv4.attn import fused_store_cache
from sglang.kernels.ops.attention.dsv4.dequant_k_cache import dequantize_k_cache_paged
from sglang.kernels.ops.attention.dsv4.kv_layout import KVLayout
from sglang.kernels.ops.attention.dsv4.remnant_rows import (
    expand_remnant_pages,
    expand_remnant_rows,
    store_remnant_rows,
)
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(
    est_time=60,
    stage="base-b-kernel-benchmark",
    runner_config="1-gpu-large",
    disabled="needs an SM90 GPU",
)

KEEP = 256
PAGE_SIZE = 128
NUM_SLOTS = 512 * PAGE_SIZE

# Most of each cache is not read, so argument sizes say nothing about bandwidth.
bench = partial(marker.do_bench, disable_log_bandwidth=True)


def v41_native_cache() -> torch.Tensor:
    shape = (NUM_SLOTS // PAGE_SIZE, KVLayout.V4.page_bytes(PAGE_SIZE))
    return torch.zeros(shape, dtype=torch.uint8, device=DEFAULT_DEVICE)


def v41_cache() -> torch.Tensor:
    cache = torch.zeros(
        (NUM_SLOTS // PAGE_SIZE, PAGE_SIZE * (KEEP + 72)),
        dtype=torch.uint8,
        device=DEFAULT_DEVICE,
    )
    slots = torch.arange(NUM_SLOTS, device=DEFAULT_DEVICE)
    store_remnant_rows(
        create_random(NUM_SLOTS, 512),
        cache,
        slots,
        page_size=PAGE_SIZE,
        keep_count=KEEP,
    )
    return cache


@marker.parametrize("num_rows", [64, 1024, 8192], [1024])
@marker.benchmark("rows", ["native", "pruned"])
def v41_store(num_rows: int, rows: str):
    x = create_random(num_rows, 512)
    slots = torch.randperm(NUM_SLOTS - 1, device=DEFAULT_DEVICE)[:num_rows] + 1
    if rows == "pruned":
        return bench(
            store_remnant_rows,
            input_args=(x, v41_cache(), slots),
            input_kwargs=dict(page_size=PAGE_SIZE, keep_count=KEEP),
        )
    return bench(
        fused_store_cache,
        input_args=(x, v41_native_cache(), slots),
        input_kwargs=dict(page_size=PAGE_SIZE, type="flashmla", layout=KVLayout.V4),
    )


@marker.parametrize("num_rows", [4096, 16384, 65536], [4096])
@marker.benchmark("rows", ["native", "pruned"])
def v41_prefill(num_rows: int, rows: str):
    slots = torch.randint(0, NUM_SLOTS, (num_rows,), device=DEFAULT_DEVICE)
    out = torch.empty((num_rows, 1, 512), dtype=torch.bfloat16, device=DEFAULT_DEVICE)
    if rows == "pruned":
        return bench(
            expand_remnant_rows,
            input_args=(v41_cache(), slots, out),
            input_kwargs=dict(page_size=PAGE_SIZE, keep_count=KEEP),
        )
    return bench(
        dequantize_k_cache_paged,
        input_args=(v41_native_cache(), slots, PAGE_SIZE),
        input_kwargs=dict(out=out, layout=KVLayout.V4),
    )


@marker.parametrize("bs", [1, 16, 32, 64], [16])
@marker.benchmark("rows", ["pruned"])
def v41_decode(bs: int, rows: str):
    slots = torch.randint(
        0, NUM_SLOTS, (bs, 1, 512), device=DEFAULT_DEVICE, dtype=torch.int32
    )
    return bench(
        expand_remnant_pages,
        input_args=(v41_cache(), slots),
        input_kwargs=dict(page_size=PAGE_SIZE, keep_count=KEEP),
    )


@marker.parametrize("bs", [1, 16, 32, 64], [16])
@marker.benchmark("rows", ["native", "pruned"])
def glm_decode(bs: int, rows: str):
    width = 512 if rows == "native" else KEEP + 64
    cache = torch.randint(
        0, 100, (NUM_SLOTS, 1, width), dtype=torch.uint8, device=DEFAULT_DEVICE
    )
    if rows == "pruned":
        cache[:, :, KEEP:] = 0x55  # every other coordinate is kept
    indices = torch.randint(
        1, NUM_SLOTS, (bs, 1, 2112), device=DEFAULT_DEVICE, dtype=torch.int32
    )
    return bench(
        tilelang_sparse_fwd,
        input_args=(
            create_random(bs, 16, 512),
            cache.view(torch.float8_e4m3fn),
            indices,
            512**-0.5,
        ),
    )


if __name__ == "__main__":
    v41_store.run()
    v41_prefill.run()
    v41_decode.run()
    glm_decode.run()
