"""Benchmark pruned cache rows against the native rows they replace.

- ``v4_store``: latents from V4's compressor through RMSNorm into the cache. Native also
  rotates them here; pruned rows find their largest values and are rotated when read.
- ``v41_store``: finished rows into the cache.
- ``glm_store``: latents through RMSNorm into the cache.
- ``prefill_unpack``: selected rows to the BF16 workspace, for one chunk.
- ``decode_unpack``: selected rows to V4 pages. Native reads its cache in place, so this
  whole step is extra; ``bs`` requests select 512 rows each.
- ``glm_decode``: TileLang attention over ``bs`` queries of 16 heads (TP4).

Author: Winston Cai.
"""

from functools import partial

import torch

from sglang.kernels.jit.benchmark import marker
from sglang.kernels.jit.benchmark.utils import DEFAULT_DEVICE, create_random
from sglang.kernels.ops.attention.dsa.remnant import remnant_normalize_and_store
from sglang.kernels.ops.attention.dsa.tilelang_kernel import tilelang_sparse_fwd
from sglang.kernels.ops.attention.dsv4.attn import fused_store_cache
from sglang.kernels.ops.attention.dsv4.compress import (
    CompressorDecodePlan,
    compress_norm_rope_store,
)
from sglang.kernels.ops.attention.dsv4.dequant_k_cache import dequantize_k_cache_paged
from sglang.kernels.ops.attention.dsv4.kv_layout import KVLayout
from sglang.kernels.ops.attention.dsv4.remnant_rows import (
    expand_remnant_pages,
    expand_remnant_rows,
    norm_store_remnant_rows,
    store_remnant_rows,
)
from sglang.kernels.ops.kvcache.mla_buffer import set_mla_kv_buffer_triton
from sglang.srt.layers.layernorm import RMSNorm
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(
    est_time=60,
    stage="base-b-kernel-benchmark",
    runner_config="1-gpu-large",
    disabled="needs an SM90 GPU",
)

KEEP = 256
PAGE_SIZE = {"v4": 64, "v41": 128}  # ratio 4 and ratio 2 of a 256-token page
NUM_SLOTS = 65536
MAX_POSITIONS = 131072

# Most of each cache is not read, so argument sizes say nothing about bandwidth.
bench = partial(marker.do_bench, disable_log_bandwidth=True)


def native_cache(page_size: int) -> torch.Tensor:
    shape = (NUM_SLOTS // page_size, KVLayout.V4.page_bytes(page_size))
    return torch.zeros(shape, dtype=torch.uint8, device=DEFAULT_DEVICE)


def pruned_cache(page_size: int) -> torch.Tensor:
    cache = torch.zeros(
        (NUM_SLOTS // page_size, page_size * (KEEP + 72)),
        dtype=torch.uint8,
        device=DEFAULT_DEVICE,
    )
    slots = torch.arange(NUM_SLOTS, device=DEFAULT_DEVICE)
    rows = create_random(NUM_SLOTS, 512)
    store_remnant_rows(rows, cache, slots, page_size=page_size, keep_count=KEEP)
    return cache


def read_kwargs(model: str) -> dict:
    kwargs = dict(page_size=PAGE_SIZE[model], keep_count=KEEP)
    if model == "v4":
        freqs = create_random(MAX_POSITIONS, 64, dtype=torch.float32)
        positions = torch.randint(
            0, MAX_POSITIONS, (NUM_SLOTS,), device=DEFAULT_DEVICE, dtype=torch.int32
        )
        kwargs["rope"] = freqs, positions
    return kwargs


def random_slots(n: int) -> torch.Tensor:
    return torch.randperm(NUM_SLOTS - 1, device=DEFAULT_DEVICE)[:n] + 1


@marker.parametrize("num_rows", [64, 1024, 8192], [1024])
@marker.benchmark("rows", ["native", "pruned"])
def v4_store(num_rows: int, rows: str):
    page_size = PAGE_SIZE["v4"]
    latents = create_random(num_rows, 512, dtype=torch.float32)
    words = torch.zeros((num_rows, 4), dtype=torch.int32, device=DEFAULT_DEVICE)
    words[:, 0] = 4 * torch.arange(num_rows, device=DEFAULT_DEVICE) + 4
    plan = CompressorDecodePlan(4, words.view(torch.uint8))
    kwargs = dict(
        norm_weight=torch.ones(512, device=DEFAULT_DEVICE),
        norm_eps=1e-6,
        out_loc=random_slots(num_rows),
        page_size=page_size,
    )
    if rows == "pruned":
        positions = torch.zeros(NUM_SLOTS, dtype=torch.int32, device=DEFAULT_DEVICE)
        return bench(
            partial(norm_store_remnant_rows, plan=plan, keep_count=KEEP),
            input_args=(latents,),
            input_kwargs=dict(
                cache=pruned_cache(page_size), positions=positions, **kwargs
            ),
        )
    angles = create_random(MAX_POSITIONS, 32, dtype=torch.float32)
    return bench(
        partial(compress_norm_rope_store, plan=plan),
        input_args=(latents,),
        input_kwargs=dict(
            kvcache=native_cache(page_size),
            freq_cis=torch.polar(torch.ones_like(angles), angles),
            **kwargs,
        ),
    )


@marker.parametrize("num_rows", [64, 1024, 8192], [1024])
@marker.benchmark("rows", ["native", "pruned"])
def v41_store(num_rows: int, rows: str):
    page_size = PAGE_SIZE["v41"]
    x, slots = create_random(num_rows, 512), random_slots(num_rows)
    if rows == "pruned":
        return bench(
            store_remnant_rows,
            input_args=(x, pruned_cache(page_size), slots),
            input_kwargs=dict(page_size=page_size, keep_count=KEEP),
        )
    return bench(
        fused_store_cache,
        input_args=(x, native_cache(page_size), slots),
        input_kwargs=dict(page_size=page_size, type="flashmla", layout=KVLayout.V4),
    )


@marker.parametrize("num_rows", [64, 1024, 8192], [1024])
@marker.benchmark("rows", ["native", "pruned"])
def glm_store(num_rows: int, rows: str):
    norm = RMSNorm(512, eps=1e-5).to(DEFAULT_DEVICE, torch.bfloat16)
    weight = norm.weight.detach()

    def native(x, cache, slots):
        codes = norm(x).to(torch.float8_e4m3fn).view(torch.uint8)
        set_mla_kv_buffer_triton(cache, slots, codes, codes[:, :0])

    def pruned(x, cache, slots):
        remnant_normalize_and_store(x, weight, 1e-5, slots, cache)

    width = 512 if rows == "native" else KEEP + 64
    cache = torch.zeros((NUM_SLOTS, width), dtype=torch.uint8, device=DEFAULT_DEVICE)
    with torch.no_grad():
        return bench(
            native if rows == "native" else pruned,
            input_args=(create_random(num_rows, 512), cache, random_slots(num_rows)),
        )


@marker.parametrize("model", ["v4", "v41"])
@marker.parametrize("num_rows", [4096, 16384, 65536], [4096])
@marker.benchmark("rows", ["native", "pruned"])
def prefill_unpack(model: str, num_rows: int, rows: str):
    slots = torch.randint(0, NUM_SLOTS, (num_rows,), device=DEFAULT_DEVICE)
    out = torch.empty((num_rows, 1, 512), dtype=torch.bfloat16, device=DEFAULT_DEVICE)
    page_size = PAGE_SIZE[model]
    if rows == "pruned":
        return bench(
            expand_remnant_rows,
            input_args=(pruned_cache(page_size), slots, out),
            input_kwargs=read_kwargs(model),
        )
    return bench(
        dequantize_k_cache_paged,
        input_args=(native_cache(page_size), slots, page_size),
        input_kwargs=dict(out=out, layout=KVLayout.V4),
    )


@marker.parametrize("model", ["v4", "v41"])
@marker.parametrize("bs", [1, 16, 32, 64], [16])
@marker.benchmark("rows", ["pruned"])
def decode_unpack(model: str, bs: int, rows: str):
    slots = torch.randint(
        0, NUM_SLOTS, (bs, 1, 512), device=DEFAULT_DEVICE, dtype=torch.int32
    )
    return bench(
        expand_remnant_pages,
        input_args=(pruned_cache(PAGE_SIZE[model]), slots),
        input_kwargs=read_kwargs(model),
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
    for benchmark in (
        v4_store,
        v41_store,
        glm_store,
        prefill_unpack,
        decode_unpack,
        glm_decode,
    ):
        benchmark.run()
