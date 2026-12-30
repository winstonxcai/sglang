"""Benchmark pruned cache rows against the native rows they replace.

- ``v4_store``: latents from V4's compressor through RMSNorm into the cache. Native also
  rotates them here; pruned rows find their largest values and are rotated when read.
  ``rotated`` keeps 128 values in a trained basis: in one launch at decode sizes (up to 64
  rows), and as a GEMM and a store above that.
- ``v4_window_store``: V4's sliding-window rows, which a rotated layer multiplies by ``D``.
- ``v41_store``: finished rows into the cache.
- ``glm_store``: latents through RMSNorm into the cache.
- ``prefill_unpack``: selected rows to the BF16 workspace, for one chunk.
- ``decode_unpack``: selected rows to V4 pages. Native reads its cache in place, so this
  whole step is extra; ``bs`` requests select 512 rows each.
- ``glm_attention``: attention of ``queries`` queries of 16 heads (TP4) over 2,048 rows each, in
  runs of four as the index pools them. Native is TileLang's kernel. Up to 64 queries are decode
  steps, and more are a prefill chunk.

``pruned`` keeps 256 values and ``pruned128`` keeps 128, as rotated rows do; the same kernels
read both.

A model reads other layers' weights between two writes of one layer, so rotated stores take
a different copy of their 1 MB matrix at each call, enough copies to keep it out of L2.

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
    CompressorPrefillPlan,
    compress_norm_rope_store,
)
from sglang.kernels.ops.attention.dsv4.dequant_k_cache import dequantize_k_cache_paged
from sglang.kernels.ops.attention.dsv4.elementwise import fused_k_norm_rope_flashmla
from sglang.kernels.ops.attention.dsv4.kv_layout import KVLayout
from sglang.kernels.ops.attention.dsv4.remnant_rows import (
    expand_remnant_pages,
    expand_remnant_rows,
    norm_store_remnant_rows,
    store_remnant_rows,
)
from sglang.kernels.ops.attention.dsv4.rotated_rows import (
    store_rotated_rows,
    store_rotated_window,
    write_encoder,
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
ROTATED_KEEP = 128
PAGE_SIZE = {"v4": 64, "v41": 128}  # ratio 4 and ratio 2 of a 256-token page
NUM_SLOTS = 65536
MAX_POSITIONS = 131072

# Most of each cache is not read, so argument sizes say nothing about bandwidth.
bench = partial(marker.do_bench, disable_log_bandwidth=True)


def native_cache(page_size: int) -> torch.Tensor:
    shape = (NUM_SLOTS // page_size, KVLayout.V4.page_bytes(page_size))
    return torch.zeros(shape, dtype=torch.uint8, device=DEFAULT_DEVICE)


def pruned_cache(page_size: int, keep: int = KEEP) -> torch.Tensor:
    cache = torch.zeros(
        (NUM_SLOTS // page_size, page_size * (keep + 72)),
        dtype=torch.uint8,
        device=DEFAULT_DEVICE,
    )
    slots = torch.arange(NUM_SLOTS, device=DEFAULT_DEVICE)
    rows = create_random(NUM_SLOTS, 512)
    store_remnant_rows(rows, cache, slots, page_size=page_size, keep_count=keep)
    return cache


def read_kwargs(model: str, keep: int) -> dict:
    kwargs = dict(page_size=PAGE_SIZE[model], keep_count=keep)
    if model == "v4":
        freqs = create_random(MAX_POSITIONS, 64, dtype=torch.float32)
        positions = torch.randint(
            0, MAX_POSITIONS, (NUM_SLOTS,), device=DEFAULT_DEVICE, dtype=torch.int32
        )
        kwargs["rope"] = freqs, positions
    return kwargs


def kept(rows: str) -> int:
    return ROTATED_KEEP if rows in ("pruned128", "rotated") else KEEP


def random_basis() -> torch.Tensor:
    square = torch.randn(448, 448, device=DEFAULT_DEVICE)
    return torch.linalg.qr(square)[0].contiguous()


def random_slots(n: int) -> torch.Tensor:
    return torch.randperm(NUM_SLOTS - 1, device=DEFAULT_DEVICE)[:n] + 1


@marker.parametrize("num_rows", [32, 64, 1024, 8192], [1024])
@marker.benchmark("rows", ["native", "pruned", "rotated"])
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
    if rows == "rotated":
        if num_rows > 64:
            words[:, 1] = torch.arange(num_rows, device=DEFAULT_DEVICE)
            plan = CompressorPrefillPlan(4, words.view(torch.uint8), None)
        encoder = write_encoder(random_basis().T, kwargs.pop("norm_weight"))
        return bench(
            partial(store_rotated_rows, plan=plan, keep_count=ROTATED_KEEP),
            input_args=(latents,),
            input_kwargs=dict(
                cache=pruned_cache(page_size, ROTATED_KEEP),
                positions=torch.zeros(
                    NUM_SLOTS, dtype=torch.int32, device=DEFAULT_DEVICE
                ),
                encoder=encoder,
                selection=torch.ones(512, device=DEFAULT_DEVICE),
                **kwargs,
            ),
            graph_clone_kwargs=["encoder"],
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


@marker.parametrize("num_rows", [32, 64, 1024, 8192], [1024])
@marker.benchmark("rows", ["native", "rotated"])
def v4_window_store(num_rows: int, rows: str):
    angles = create_random(MAX_POSITIONS, 32, dtype=torch.float32)
    kwargs = dict(
        kv_weight=torch.ones(512, dtype=torch.bfloat16, device=DEFAULT_DEVICE),
        eps=1e-6,
        freqs_cis=torch.polar(torch.ones_like(angles), angles),
        positions=torch.arange(num_rows, dtype=torch.int32, device=DEFAULT_DEVICE),
        out_loc=random_slots(num_rows).int(),
        kvcache=native_cache(PAGE_SIZE["v4"]),
        page_size=PAGE_SIZE["v4"],
    )
    kv = create_random(num_rows, 512)
    if rows == "rotated":
        return bench(
            store_rotated_window,
            input_args=(kv,),
            input_kwargs=dict(decoder=random_basis(), **kwargs),
            graph_clone_kwargs=["decoder"],
        )
    return bench(fused_k_norm_rope_flashmla, input_args=(kv,), input_kwargs=kwargs)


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
@marker.benchmark("rows", ["native", "pruned", "pruned128"])
def prefill_unpack(model: str, num_rows: int, rows: str):
    slots = torch.randint(0, NUM_SLOTS, (num_rows,), device=DEFAULT_DEVICE)
    out = torch.empty((num_rows, 1, 512), dtype=torch.bfloat16, device=DEFAULT_DEVICE)
    page_size = PAGE_SIZE[model]
    if rows != "native":
        return bench(
            expand_remnant_rows,
            input_args=(pruned_cache(page_size, kept(rows)), slots, out),
            input_kwargs=read_kwargs(model, kept(rows)),
        )
    return bench(
        dequantize_k_cache_paged,
        input_args=(native_cache(page_size), slots, page_size),
        input_kwargs=dict(out=out, layout=KVLayout.V4),
    )


@marker.parametrize("model", ["v4", "v41"])
@marker.parametrize("bs", [1, 16, 32, 64], [16])
@marker.benchmark("rows", ["pruned", "pruned128"])
def decode_unpack(model: str, bs: int, rows: str):
    slots = torch.randint(
        0, NUM_SLOTS, (bs, 1, 512), device=DEFAULT_DEVICE, dtype=torch.int32
    )
    return bench(
        expand_remnant_pages,
        input_args=(pruned_cache(PAGE_SIZE[model], kept(rows)), slots),
        input_kwargs=read_kwargs(model, kept(rows)),
    )


@marker.parametrize("queries", [1, 16, 64, 512, 2048], [16])
@marker.benchmark("rows", ["native", "pruned", "pruned128"])
def glm_attention(queries: int, rows: str):
    slots = 1 << 20  # many times L2
    width = 512 if rows == "native" else kept(rows) + 64
    cache = torch.randint(
        0, 100, (slots, 1, width), dtype=torch.uint8, device=DEFAULT_DEVICE
    )
    if rows != "native":  # every other or every fourth coordinate is kept
        cache[:, :, kept(rows) :] = 0x55 if kept(rows) == 256 else 0x11
    runs = torch.randint(
        1, slots // 4, (queries, 512, 1), device=DEFAULT_DEVICE, dtype=torch.int32
    )
    selected = runs * 4 + torch.arange(4, device=DEFAULT_DEVICE, dtype=torch.int32)
    # The backend pads the pool's unfinished tail to a multiple of 64.
    indices = torch.nn.functional.pad(selected.flatten(1), (0, 64), value=-1)
    return bench(
        partial(tilelang_sparse_fwd, pruned=rows != "native"),
        input_args=(
            create_random(queries, 16, 512),
            cache.view(torch.float8_e4m3fn),
            indices[:, None],
            512**-0.5,
        ),
    )


if __name__ == "__main__":
    for benchmark in (
        v4_store,
        v4_window_store,
        v41_store,
        glm_store,
        prefill_unpack,
        decode_unpack,
        glm_attention,
    ):
        benchmark.run()
