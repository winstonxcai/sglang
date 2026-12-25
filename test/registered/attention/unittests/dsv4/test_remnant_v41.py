"""Model-free SM90 FP4 contracts using the upstream independent CPU oracle.

Author: Winston Cai.
These fixtures qualify storage/attention engineering, never model/task quality.
"""

from __future__ import annotations

import gc
import json
import math
import os
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from sglang.kernels.ops.attention.dsv4.kv_layout import KVLayout
from sglang.srt.remnant.config import (
    resolve_cache_profile,
)
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.kernels.deepseek_v4.dsv41_kv_quant_reference import (
    dequantize_k_cache_v41_fp4,
    quantize_k_cache_v41_fp4,
)

from .test_remnant_flashmla import _make_swa_cache
from .test_remnant_pool import _gpu_storages

# This model-free suite is run by the budgeted Modal runner, never broad CI.
register_cuda_ci(
    120, "stage-b-test-1-gpu-small", disabled="Modal-only H100 qualification"
)

GPU = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires Modal H100")
RATIOS = [0] * 2 + [2] * 18 + [1] * 20
SOURCES = (2, 8, 14, 20)
COUNTS = range(64, 449, 64)


def _profile(count=256, overrides=None):
    return resolve_cache_profile(
        SimpleNamespace(
            kv_cache_format="remnant",
            kv_cache_keep_count=count,
            kv_cache_layer_keep_counts=overrides,
            _kv_cache_model_family="dsv41",
        ),
        SimpleNamespace(
            model_type="deepseek_v41",
            compress_ratios=RATIOS,
            kv_source_layer_ids=SOURCES,
        ),
    )


def _oracle(x: torch.Tensor, keep_count: int) -> tuple[torch.Tensor, torch.Tensor]:
    """CPU-only oracle: dense quantization precedes independent stable selection."""
    assert x.device.type == "cpu" and x.ndim == 3
    x = x.detach()
    dense = quantize_k_cache_v41_fp4(x)
    p = x.shape[1]
    values = dequantize_k_cache_v41_fp4(dense, p)
    pages = x.shape[0]
    value_bytes = keep_count // 2
    data_bytes = value_bytes + 64
    out = torch.zeros((pages, p * (data_bytes + 32)), dtype=torch.uint8)
    data = dense[:, : p * 256].reshape(pages, p, 256)
    codes = torch.stack((data & 15, data >> 4), dim=-1).flatten(-2)
    selected = (
        torch.argsort(values.abs(), dim=-1, descending=True, stable=True)[
            ..., :keep_count
        ]
        .sort(dim=-1)
        .values
    )
    kept_codes = codes.gather(-1, selected)
    dst = out[:, : p * data_bytes].reshape(pages, p, data_bytes)
    dst[..., :value_bytes] = kept_codes[..., 0::2] | (kept_codes[..., 1::2] << 4)
    mask = torch.zeros_like(values, dtype=torch.bool).scatter_(-1, selected, True)
    # Form bytes in coordinate order, then reverse each word's eight bytes for
    # little-endian uint64 storage. This avoids production rank/prefix logic.
    weights = torch.tensor([128, 64, 32, 16, 8, 4, 2, 1], dtype=torch.int64)
    bitmap_bytes = (mask.reshape(pages, p, 8, 8, 8) * weights).sum(-1).flip(-1)
    dst[..., value_bytes:] = bitmap_bytes.flatten(-2).to(torch.uint8)
    values.masked_fill_(~mask, 0)
    out[:, p * data_bytes :] = dense[:, p * 256 : p * 288]
    return out, values


def test_fp4_startup_contract():
    profile = _profile(64, {2: 448, 20: 256})
    assert profile.row_bytes(2) == profile.row_bytes(3) == 320
    assert profile.row_bytes(8) == 128
    assert profile.row_bytes(20) == 224


@GPU
@pytest.mark.parametrize("keep_count", COUNTS)
@pytest.mark.parametrize("page", [128, 256])
@pytest.mark.parametrize("pattern", ["random", "ties", "zeros", "boundaries"])
def test_fp4_store_and_reader(keep_count, page, pattern):
    from sgl_kernel.flash_mla import remnant_store_fp4

    g = torch.Generator().manual_seed(73)
    x = torch.randn((page, 512), generator=g).bfloat16()
    if pattern == "ties":
        x[:] = 1
        x[:, 448:] = 2  # selected tail coordinates exercise bitmap word 7
    elif pattern == "zeros":
        x.zero_()
        x[:, 1::2] = -0.0
    elif pattern == "boundaries":
        x[:] = torch.tensor(
            [0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0, 6.0] * 64
        ).bfloat16()
    # Per-row RoPE, BF16 tail rounding, then quantize exactly once.
    angle = torch.arange(page * 32, dtype=torch.float32).reshape(page, 32) * 0.003
    freq = torch.polar(torch.ones_like(angle), angle)
    rotated = x.clone()
    pairs = x[:, 448:].float().reshape(page, 32, 2)
    rot = torch.view_as_complex(pairs) * freq
    rotated[:, 448:] = torch.view_as_real(rot).flatten(1).bfloat16()
    source = torch.zeros((2, page, 512), dtype=torch.bfloat16)
    source[1] = rotated
    expected, _ = _oracle(source, keep_count)
    # Page zero is reserved and remains byte-zero (not quantized zero scales).
    expected[0].zero_()
    cache = torch.zeros_like(expected, device="cuda")
    locations = torch.arange(page, page * 2, device="cuda", dtype=torch.int64)
    x_gpu, f_gpu = x.cuda(), freq.cuda()
    remnant_store_fp4(x_gpu, locations, cache, page, keep_count, f_gpu)
    torch.testing.assert_close(cache.cpu(), expected, rtol=0, atol=0)
    # A valid base does not imply aligned later pages.
    misaligned_pages = torch.empty(
        (2, cache.shape[1] + 1), device="cuda", dtype=torch.uint8
    )
    with pytest.raises(RuntimeError, match="aligned padded"):
        remnant_store_fp4(
            x_gpu[:1], locations[:1], misaligned_pages, page, keep_count, None
        )
    before = cache.clone()
    bad = torch.tensor([0, -1, page * 2], device="cuda", dtype=torch.int64)
    remnant_store_fp4(x_gpu[:3], bad, cache, page, keep_count, f_gpu[:3])
    assert torch.equal(cache, before)


def _attention_case(keep_count: int, heads: int, page: int):
    from sgl_kernel.flash_mla import remnant_store_fp4

    torch.manual_seed(37)
    x = torch.randn((2, page, 512)).bfloat16()
    x[0].zero_()
    expected, values = _oracle(x, keep_count)
    expected[0].zero_()
    cache = torch.zeros_like(expected, device="cuda")
    loc = torch.arange(page, 2 * page, device="cuda", dtype=torch.int64)
    x_gpu = x[1].cuda()
    remnant_store_fp4(x_gpu, loc, cache, page, keep_count, None)
    swa = _make_swa_cache(2, 128, torch.device("cuda"))
    swa_raw = swa.view(torch.uint8).as_strided((2, swa.stride(0)), (swa.stride(0), 1))
    # Balance SWA and global contributions so loader faults cannot hide behind
    # a large SWA output or the relative-tolerance allowance. UE8M0 120 = 2^-7.
    swa_raw[:, 128 * 576 : 128 * 584].fill_(120)
    swa_values = torch.cat(
        (
            swa_raw[:, : 128 * 576]
            .reshape(2, 128, 576)[:, :, :448]
            .contiguous()
            .view(torch.float8_e4m3fn)
            .bfloat16()
            * 2.0**-7,
            swa_raw[:, : 128 * 576]
            .reshape(2, 128, 576)[:, :, 448:]
            .contiguous()
            .view(torch.bfloat16),
        ),
        dim=-1,
    ).reshape(-1, 512)
    b = 8
    q = torch.randn((b, 1, heads, 512), device="cuda").bfloat16()
    indices = (
        torch.arange(64, device="cuda", dtype=torch.int32)
        .reshape(1, 1, 64)
        .expand(b, 1, 64)
        .contiguous()
    )
    extra = (
        (torch.arange(512, device="cuda", dtype=torch.int32) % page + page)
        .reshape(1, 1, 512)
        .expand(b, 1, 512)
        .contiguous()
    )
    lengths = torch.tensor(
        [0, 1, 63, 64, 65, 317, 511, 512], device="cuda", dtype=torch.int32
    )
    valid = torch.arange(512, device="cuda")[None, None, :] < lengths[:, None, None]
    extra[~valid] = 2**31 - 1
    extra[:, 0, 2] = -1
    extra[-1, 0, 5] = 2**31 - 1  # invalid physical selection inside the live length
    sink = torch.linspace(-1, 1, heads, device="cuda")
    return SimpleNamespace(
        q=q,
        swa=swa,
        indices=indices,
        cache=cache,
        cache_view=cache.view(2, page, 1, keep_count // 2 + 96),
        extra=extra,
        lengths=lengths,
        swa_values=swa_values,
        values=values.reshape(-1, 512).cuda(),
        sink=sink,
        x=x_gpu,
        loc=loc,
        page=page,
        keep_count=keep_count,
    )


def _attention_reference(t):
    # Author: Winston Cai. Keep independent FP32 oracle work on CPU so strict
    # sanitizers instrument production GPU paths rather than reference cuBLAS.
    # Copies occur outside graph capture on the active stream after replay.
    t = SimpleNamespace(
        **{
            key: getattr(t, key).cpu()
            for key in (
                "q",
                "extra",
                "lengths",
                "values",
                "swa_values",
                "indices",
                "sink",
            )
        }
    )
    idx = t.extra.long()
    mask = (
        (idx >= 0)
        & (idx < t.values.shape[0])
        & (
            torch.arange(idx.shape[-1])[None, None, :]
            < t.lengths.reshape(*idx.shape[:2], 1)
        )
    )
    gathered = t.values[idx.clamp(0, t.values.shape[0] - 1)]
    kv = torch.cat((t.swa_values[t.indices.long()], gathered), dim=2).float()
    valid = torch.cat((torch.ones_like(t.indices, dtype=torch.bool), mask), dim=-1)
    scores = torch.einsum("bshd,bskd->bshk", t.q.float(), kv) * 512**-0.5
    scores.masked_fill_(~valid[:, :, None, :], -float("inf"))
    lse = scores.logsumexp(-1)
    weights = torch.exp(
        scores - torch.logaddexp(lse, t.sink[None, None, :])[:, :, :, None]
    )
    out = torch.einsum("bshk,bskd->bshd", weights, kv).bfloat16()
    return out, lse.transpose(1, 2)


def _run_remnant(t):
    from sgl_kernel.flash_mla import remnant_attention

    return remnant_attention(
        t.q,
        t.swa,
        t.indices,
        None,
        t.extra,
        t.lengths,
        t.cache_view,
        None,
        None,
        None,
        None,
        t.sink,
        512**-0.5,
        t.keep_count,
    )


@GPU
@pytest.mark.parametrize("keep_count", COUNTS)
@pytest.mark.parametrize("heads", [64, 128])
@pytest.mark.parametrize("page", [128, 256])
def test_fp4_remnant(keep_count, heads, page):
    t = _attention_case(keep_count, heads, page)
    for actual, reference in zip(_run_remnant(t), _attention_reference(t)):
        torch.testing.assert_close(actual.cpu(), reference, atol=0.02, rtol=0.02)


@GPU
def test_fp4_large_offsets():
    """Place the second physical page beyond 2 GiB for both writer and reader."""
    from sgl_kernel.flash_mla import remnant_store_fp4

    t = _attention_case(256, 64, 128)
    row_bytes = 224
    stride = 2**31 + 256
    storage = torch.empty(stride + t.page * row_bytes, device="cuda", dtype=torch.uint8)
    pages = storage.as_strided((2, t.page * row_bytes), (stride, 1))
    remnant_store_fp4(t.x, t.loc, pages, t.page, 256, None)
    torch.testing.assert_close(pages[1], t.cache[1], rtol=0, atol=0)
    t.cache_view = storage.as_strided(
        (2, t.page, 1, row_bytes), (stride, row_bytes, row_bytes, 1)
    )
    for actual, expected in zip(_run_remnant(t), _attention_reference(t)):
        torch.testing.assert_close(actual.cpu(), expected, atol=0.02, rtol=0.02)


@GPU
@pytest.mark.parametrize("keep_count", [64, 256, 448])
@pytest.mark.parametrize("heads", [64, 128])
def test_fp4_graph_and_stream(keep_count, heads):
    from sgl_kernel.flash_mla import remnant_store_fp4

    t = _attention_case(keep_count, heads, 128)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):

        def run():
            remnant_store_fp4(t.x, t.loc, t.cache, t.page, keep_count, None)
            return _run_remnant(t)

        run()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            captured = run()
        for step in range(2):
            t.x.copy_(t.x.roll(17, 1) * -0.7)
            t.extra[-1, 0, :4] = torch.tensor(
                [128 + step, -1, 129, 128], device="cuda", dtype=torch.int32
            )
            t.q.neg_()
            t.lengths[-1] = 65 + step
            graph.replay()
            x = t.x.cpu()
            pages, values = _oracle(torch.stack([torch.zeros_like(x), x]), keep_count)
            pages[0].zero_()
            torch.testing.assert_close(t.cache.cpu(), pages, rtol=0, atol=0)
            t.values = values.reshape(-1, 512)
            for actual, expected in zip(captured, _attention_reference(t)):
                torch.testing.assert_close(actual.cpu(), expected, atol=0.02, rtol=0.02)
    torch.cuda.current_stream().wait_stream(stream)


@GPU
def test_fp4_pool_allocations(tmp_path):
    """Reconcile actual fixed-capacity storage, separately accounting for shared layers."""
    from sglang.srt.mem_cache.deepseek_v4_memory_pool import (
        DeepSeekV4SingleKVPool,
        DeepSeekV4TokenToKVPool,
    )
    from sglang.srt.runtime_context import get_context

    report = {
        "modes": [],
        "scope": "actual storage for equal numbers of model-free cache slots",
    }
    full, swa_slots = 4096, 512
    mixed = _profile(256, {2: 64, 14: 448})
    for mode, profile, layout in (
        ("baseline", None, None),
        ("remnant", mixed, "sm90_remnant"),
    ):
        with get_context().override_server_args(
            device="cuda",
            dsv4_attn_backend="flashmla",
            page_size=256,
            max_running_requests=8,
            chunked_prefill_size=512,
            _kv_cache_model_family="dsv41",
            kv_cache_format=mode,
            _remnant_cache_profile=profile,
        ):
            for page in (128, 256):
                for rows in (0, 1, page - 1, page, page + 1):
                    edge = DeepSeekV4SingleKVPool(
                        rows,
                        page,
                        torch.float8_e4m3fn,
                        448,
                        64,
                        1,
                        "cuda",
                        False,
                        global_page_size=256,
                        remnant_owner_layers=(2,),
                        kv_layout=KVLayout.V4
                        if profile is None
                        else KVLayout.V41_FP4_REMNANT,
                    )
                    stride = (
                        math.ceil(page * 584 / 576) * 576
                        if profile is None
                        else page * 128
                    )
                    assert (
                        sum(_gpu_storages(edge).values())
                        == math.ceil((rows + 256) / page) * stride
                    )
                    del edge
            pool = DeepSeekV4TokenToKVPool(
                max_num_reqs=8,
                swa_size=swa_slots,
                c4_size=0,
                c128_size=0,
                c4_state_pool_size=0,
                c128_state_pool_size=0,
                page_size=256,
                swa_page_size=256,
                dtype=torch.float8_e4m3fn,
                c4_state_dtype=torch.float32,
                c128_state_dtype=torch.float32,
                qk_nope_head_dim=448,
                qk_rope_head_dim=64,
                indexer_head_dim=128,
                layer_num=40,
                device="cuda",
                enable_memory_saver=False,
                compression_ratios=RATIOS,
                kv_source_layers=SOURCES,
                full_size=full,
                kv_layout=KVLayout.V4,
                compressed_kv_layout=layout,
            )
            assert pool.kv_pools[2].layer_num == 3 and pool.kv_pools[1].layer_num == 1
            assert (
                pool.get_extra_key_page_size(2) == 128
                and pool.get_extra_key_page_size(20) == 256
            )
            assert (
                pool.get_extra_key_buffer(2).data_ptr()
                == pool.get_extra_key_buffer(3).data_ptr()
            )
            ownership = {}
            groups = {}
            for name, obj in dict(
                swa=pool.swa_kv_pool,
                global_kv=pool.kv_pools,
                indexer=pool.index_pools,
                compressor_state=(
                    pool.compress_state_pools,
                    pool.indexer_compress_state_pools,
                ),
            ).items():
                storages = _gpu_storages(obj)
                assert ownership.keys().isdisjoint(storages), name
                ownership.update(storages)
                groups[name] = sum(storages.values())
            assert ownership == _gpu_storages(pool), "unaccounted pool-owned storage"
            # Real C2 request rings, across split calls and an in-batch chain.
            from sglang.srt.layers.attention.deepseek_v4_backend import (
                DeepseekV4AttnBackend,
            )

            backend = SimpleNamespace(token_to_kv_pool=pool)
            partner = DeepseekV4AttnBackend._low_ratio_pair_partners
            req = torch.tensor([1, 2], device="cuda", dtype=torch.int64)
            even = (
                torch.arange(1024, device="cuda", dtype=torch.float32).reshape(2, 512)
                / 1024
            )
            score = even * 0.13
            pad = torch.zeros(2, device="cuda", dtype=torch.bool)
            carried = partner(
                backend,
                layer_id=2,
                kv=even,
                score=score,
                req=req,
                pos=torch.zeros_like(req),
                pad=pad,
            )
            assert torch.count_nonzero(carried[0]) == 0
            assert torch.isneginf(carried[1]).all()
            odd = even + 2
            carried = partner(
                backend,
                layer_id=2,
                kv=odd,
                score=score + 1,
                req=req,
                pos=torch.ones_like(req),
                pad=pad,
            )
            torch.testing.assert_close(carried[0], even, rtol=0, atol=0)
            torch.testing.assert_close(carried[1], score, rtol=0, atol=0)
            chain = (
                torch.arange(2048, device="cuda", dtype=torch.float32).reshape(4, 512)
                / 256
            )
            carried = partner(
                backend,
                layer_id=2,
                kv=chain,
                score=chain * 0.17,
                req=torch.ones(4, device="cuda", dtype=torch.int64),
                pos=torch.arange(2, 6, device="cuda", dtype=torch.int64),
                pad=torch.zeros(4, device="cuda", dtype=torch.bool),
            )
            torch.testing.assert_close(
                carried[0], torch.cat((odd[:1], chain[:-1])), rtol=0, atol=0
            )
            torch.testing.assert_close(
                carried[1],
                torch.cat((score[:1] + 1, chain[:-1] * 0.17)),
                rtol=0,
                atol=0,
            )
            # Source layers 2/8/14 own C2 rows, layer 20 owns C1 rows.
            # Stock H100 pages align a 584-byte row area to 576 bytes.
            expected_global = 0
            for layer, row_bytes in zip(SOURCES, (128, 224, 320, 224)):
                page = 256 // RATIOS[layer]
                slots = full // RATIOS[layer]
                stride = (
                    math.ceil(page * 584 / 576) * 576
                    if mode == "baseline"
                    else page * row_bytes
                )
                expected_global += math.ceil((slots + 256) / page) * stride
                assert pool.get_extra_key_buffer(layer).stride(0) == stride
            assert groups["global_kv"] == expected_global
            from sglang.srt.mem_cache.deepseek_v4_memory_pool import (
                DSV41_INDEX_PAGE_SIZE,
            )

            ip = DSV41_INDEX_PAGE_SIZE
            expected_index = (
                math.ceil(((full + 256) // 2 + ip) / ip) * ip * 3
                + math.ceil((full + 256 + ip) / ip) * ip
            ) * 68
            assert groups["indexer"] == expected_index
            report["modes"].append(
                {"mode": mode, "groups": groups, "full_tokens": full}
            )
            del pool
            gc.collect()
    baseline, remnant = report["modes"]
    for group in ("swa", "compressor_state", "indexer"):
        assert baseline["groups"][group] == remnant["groups"][group]
    assert baseline["groups"]["global_kv"] > remnant["groups"]["global_kv"]
    report["status"] = "passed"
    Path(
        os.environ.get("REMNANT_ALLOCATION_REPORT", str(tmp_path / "allocation.json"))
    ).write_text(json.dumps(report, indent=2) + "\n")


@GPU
@pytest.mark.parametrize("ratio", [1, 2])
@pytest.mark.parametrize("keep_count", [64, 256, 448])
def test_fp4_compressor_boundary(ratio, keep_count):
    from sgl_kernel.flash_mla import remnant_store_fp4
    from sglang.srt.layers.attention.deepseek_v4_backend import DeepseekV4AttnBackend
    from sglang.srt.layers.attention.dsv4.dsv41_sparse import DeepseekV41Compressor

    torch.manual_seed(71)
    compressor = DeepseekV41Compressor(
        512, 512, ratio, 1e-6, fused_compress=False
    ).cuda()
    with torch.no_grad():
        compressor.norm.weight.copy_(torch.linspace(0.5, 1.5, 512, device="cuda"))
    x = torch.randn((8, 512), device="cuda", dtype=torch.bfloat16)
    kv, score = compressor.project(x)
    pooled = (
        kv
        if ratio == 1
        else compressor.pool_pairs(kv.reshape(4, 2, 512), score.reshape(4, 2, 512))
    )
    n = pooled.shape[0]
    captured = {}

    def index_keys(latent, freq):
        captured["index_latent"] = latent.clone()
        return torch.zeros((n, 128), device="cuda", dtype=torch.bfloat16)

    layout = KVLayout.V41_FP4_REMNANT
    cache = torch.zeros(
        (2, 128 * (keep_count // 2 + 96)), device="cuda", dtype=torch.uint8
    )

    def store(**kwargs):
        remnant_store_fp4(
            kwargs["cache_k"],
            kwargs["loc"],
            cache,
            128,
            keep_count,
            kwargs["freqs_cis"],
        )

    def index_store(**kwargs):
        captured["index_written"] = kwargs["cache_k"].clone()

    pool = SimpleNamespace(
        get_extra_key_layout=lambda _: layout,
        set_extra_key_buffer_fused=store,
        set_index_k_fp4=index_store,
    )
    angle = (
        torch.arange(n * 32, device="cuda", dtype=torch.float32).reshape(n, 32) * 0.021
    )
    freq = torch.polar(torch.ones_like(angle), angle)
    layer = SimpleNamespace(
        layer_id=20 if ratio == 1 else 2,
        compressor=compressor,
        freqs_cis=freq,
        rope_head_dim=64,
        indexer=SimpleNamespace(owns_k=True, index_keys=index_keys),
    )
    backend = SimpleNamespace(token_to_kv_pool=pool)
    slots = torch.arange(128, 128 + n, device="cuda", dtype=torch.int64)
    DeepseekV4AttnBackend._low_ratio_write_group(
        backend, layer, pooled, slots, torch.arange(n, device="cuda", dtype=torch.int64)
    )
    latent = captured["index_latent"]
    assert latent.dtype == torch.bfloat16 and captured["index_written"].shape == (
        n,
        128,
    )
    # Independent normalization check also catches pruning before normalization.
    v = pooled.bfloat16().float()
    expected_norm = (
        v
        * torch.rsqrt(v.square().mean(-1, keepdim=True) + 1e-6)
        * compressor.norm.weight.float()
    ).bfloat16()
    torch.testing.assert_close(latent, expected_norm, rtol=2**-6, atol=2**-20)
    from sglang.srt.layers.attention.dsv4.dsv41_sparse import rope_tail

    rotated = rope_tail(latent, freq, 64).cpu()
    source = torch.zeros((2, 128, 512), dtype=torch.bfloat16)
    source[1, :n] = rotated
    expected, _ = _oracle(source, keep_count)
    expected[0].zero_()
    # Untouched rows stay byte-zero rather than receiving quantized zero scales.
    expected[1, n * (keep_count // 2 + 64) : 128 * (keep_count // 2 + 64)].zero_()
    expected[1, 128 * (keep_count // 2 + 64) + n * 32 :].zero_()
    torch.testing.assert_close(cache.cpu(), expected, rtol=0, atol=0)


@GPU
@pytest.mark.parametrize("keep_count", [64, 256, 448])
@torch.inference_mode()
def test_fp4_c2_decode_store(keep_count, monkeypatch):
    """Actual C2 decode pooling carries state into the unpruned/Remnant FP4 writer.

    Author: Winston Cai. Synthetic identity/zero-gate projections make the CPU
    expected pair an exact average, independent of the production pooling code.
    Staggered requests mix complete, incomplete and padded rows in one call.
    """
    from types import MethodType

    from sglang.srt.layers.attention.deepseek_v4_backend import DeepseekV4AttnBackend
    from sglang.srt.layers.attention.dsv4.dsv41_sparse import DeepseekV41Compressor
    from sglang.srt.mem_cache.deepseek_v4_compress_state import CompressStatePool
    from sglang.srt.mem_cache.deepseek_v4_memory_pool import (
        DeepSeekV4SingleKVPool,
        get_compress_state_ring_size,
    )

    compressor = DeepseekV41Compressor(512, 512, 2, 1e-6).cuda()
    assert not compressor.use_fused_compress, "this fixture exercises H100 decode"
    norm_weight = torch.tensor([0.5, 0.75, 1.0, 1.5] * 128)
    compressor.wkv.weight.copy_(torch.eye(512, dtype=torch.bfloat16))
    compressor.wgate.weight.zero_()
    compressor.norm.weight.copy_(norm_weight)
    ring = get_compress_state_ring_size(2)
    state = CompressStatePool(
        size=2 * ring,
        ring_size=ring,
        overlap=False,
        head_dim=512,
        dtype=torch.float32,
        device="cuda",
        enable_memory_saver=False,
        ratio=2,
        request_scoped=True,
    )
    layout = KVLayout.V41_FP4_REMNANT
    page = 128
    from sglang.srt.mem_cache import deepseek_v4_memory_pool as pool_module

    monkeypatch.setattr(
        pool_module,
        "get_model",
        lambda: SimpleNamespace(remnant_profile=_profile(keep_count)),
    )
    kv_pool = DeepSeekV4SingleKVPool(
        size=256,
        page_size=page,
        dtype=torch.float8_e4m3fn,
        qk_nope_head_dim=448,
        qk_rope_head_dim=64,
        layer_num=1,
        device="cuda",
        enable_memory_saver=False,
        kv_layout=layout,
        global_page_size=256,
        remnant_owner_layers=(2,),
    )
    captured = {}

    def index_keys(latent, freqs):
        captured["index_latent"] = latent.clone()
        return latent[:, :128].contiguous()

    def index_store(**kwargs):
        captured["index_locations"] = kwargs["loc"].clone()

    def store(*, layer_id, loc, cache_k, freqs_cis):
        kv_pool.set_key_buffer_fused(0, loc, cache_k, freqs_cis)

    pool = SimpleNamespace(
        get_attention_compress_states=lambda _: state,
        get_extra_key_layout=lambda _: layout,
        set_extra_key_buffer_fused=store,
        set_index_k_fp4=index_store,
    )
    # Exact quarter-turns still distinguish the pair's first position from its
    # odd completion position without a CPU/GPU transcendental discrepancy.
    phase = (torch.arange(4)[:, None] + torch.arange(32)[None, :]) % 4
    freqs_cpu = torch.complex(
        torch.tensor([1.0, 0.0, -1.0, 0.0])[phase],
        torch.tensor([0.0, 1.0, 0.0, -1.0])[phase],
    )
    layer = SimpleNamespace(
        layer_id=2,
        compress_ratio=2,
        compressor=compressor,
        freqs_cis=freqs_cpu.cuda(),
        rope_head_dim=64,
        indexer=SimpleNamespace(owns_k=True, index_keys=index_keys),
    )
    core = SimpleNamespace()
    backend = SimpleNamespace(
        token_to_kv_pool=pool,
        forward_metadata=SimpleNamespace(core_metadata=core),
    )
    backend._low_ratio_write_group = MethodType(
        DeepseekV4AttnBackend._low_ratio_write_group, backend
    )
    req_cpu = torch.tensor([0, 1, 0], dtype=torch.int64)
    req = req_cpu.cuda()
    # Padding deliberately reuses live request 0; it must never write its ring.
    calls = (
        ((0, 0, 0), (256, 0, 0), (-1, 0, 0)),
        ((1, 0, 1), (257, 512, 0), (128, -1, 0)),
        ((2, 1, 2), (258, 513, 0), (-1, 256, 0)),
        ((3, 2, 3), (259, 514, 0), (129, -1, 0)),
        ((0, 3, 0), (0, 515, 0), (0, 257, 0)),
    )
    history = {}
    expected_state = torch.zeros(state.kv_score_buffer.shape)
    expected_state[:, 512:] = -float("inf")
    expected_cache = torch.zeros(kv_pool.kv_buffer[0].shape, dtype=torch.uint8)
    # Independent physical record widths, also asserted by the startup fixture.
    data_bytes = keep_count // 2 + 64
    coordinates = torch.arange(512)
    for step, (positions, raw_locations, output_locations) in enumerate(calls):
        x_cpu = torch.stack(
            [
                (
                    (1 - 2 * ((coordinates // (1 << ((step + row) % 4))) % 2))
                    * (2 + 2 * ((step + row) % 3))
                ).bfloat16()
                for row in range(3)
            ]
        )
        pooled = x_cpu.float().clone()
        for row, (request, position, raw_loc) in enumerate(
            zip(req_cpu.tolist(), positions, raw_locations)
        ):
            if not raw_loc:
                continue
            if position:
                pooled[row] = (history[request, position - 1] + pooled[row]) / 2
            history[request, position] = x_cpu[row].float()
            state_row = request * ring + position % ring
            expected_state[state_row, :512] = x_cpu[row]
            expected_state[state_row, 512:] = 0
        v = pooled.bfloat16().float()
        expected_latent = (
            v * torch.rsqrt(v.square().mean(-1, keepdim=True) + 1e-6) * norm_weight
        ).bfloat16()
        group_positions = torch.tensor(positions) // 2 * 2
        rotated = expected_latent.clone()
        tail = torch.view_as_complex(expected_latent[:, 448:].float().reshape(3, 32, 2))
        rotated[:, 448:] = (
            torch.view_as_real(tail * freqs_cpu[group_positions]).flatten(1).bfloat16()
        )
        for row, loc in enumerate(output_locations):
            if loc <= 0:
                continue
            # The indexer must see all coordinates even when the global writer
            # subsequently removes half of them in Packed mode.
            assert torch.count_nonzero(expected_latent[row]) == 512
            record, _ = _oracle(rotated[row].reshape(1, 1, 512), keep_count)
            page_id, slot = divmod(loc, page)
            expected_cache[page_id, slot * data_bytes : (slot + 1) * data_bytes] = (
                record[0, :data_bytes]
            )
            scale_start = page * data_bytes + slot * 32
            expected_cache[page_id, scale_start : scale_start + 32] = record[
                0, data_bytes : data_bytes + 32
            ]
        core.raw_out_loc = torch.tensor(raw_locations, device="cuda", dtype=torch.int64)
        core.c2_out_loc = torch.tensor(
            output_locations, device="cuda", dtype=torch.int64
        )
        captured.clear()
        DeepseekV4AttnBackend._low_ratio_compress_decode(
            backend,
            layer,
            x_cpu.cuda(),
            req,
            torch.tensor(positions, device="cuda", dtype=torch.int64),
        )
        torch.testing.assert_close(
            captured["index_latent"].cpu(), expected_latent, rtol=0, atol=0
        )
        torch.testing.assert_close(
            captured["index_locations"].cpu(),
            torch.tensor([max(loc, 0) for loc in output_locations]),
            rtol=0,
            atol=0,
        )
        torch.testing.assert_close(
            state.kv_score_buffer.kv_score.cpu(), expected_state, rtol=0, atol=0
        )
        torch.testing.assert_close(
            kv_pool.kv_buffer[0].cpu(), expected_cache, rtol=0, atol=0
        )


def test_fp4_backend_dispatch():
    import sys
    from unittest import mock

    from sglang.srt.layers.attention import deepseek_v4_backend as module
    from sglang.srt.layers.attention.deepseek_v4_backend import DSV4AttnMetadata
    from sglang.srt.remnant import capture

    for ratio, layer_id in ((1, 20), (2, 3)):
        profile = _profile(64, {2: 448})
        row_bytes = 96 + profile.count_for(layer_id) // 2
        core = mock.Mock(spec=DSV4AttnMetadata)
        core.swa_page_indices = torch.zeros((1, 64), dtype=torch.int32)
        core.swa_topk_lengths = torch.tensor([64], dtype=torch.int32)
        core.sparse_page_indices.return_value = torch.ones((1, 64), dtype=torch.int32)
        core.sparse_topk_lengths.return_value = torch.tensor([1], dtype=torch.int32)
        pool = mock.Mock(spec=module.DeepSeekV4TokenToKVPool)
        pool.request_window = None
        pool.get_swa_key_buffer_radix.return_value = torch.zeros(
            (1, 128 * 584), dtype=torch.uint8
        )
        pool.get_swa_key_page_size.return_value = 128
        pool.get_swa_key_bytes_per_token.return_value = 584
        pool.get_extra_key_buffer.return_value = torch.zeros(
            (1, 128 * row_bytes), dtype=torch.uint8
        )
        pool.get_extra_key_page_size.return_value = 128
        pool.get_extra_key_bytes_per_token.return_value = row_bytes
        pool.get_extra_key_layout.return_value = KVLayout.V41_FP4_REMNANT
        backend = SimpleNamespace(
            mtp_enabled=False,
            trtllm_attn=False,
            is_dsv41=True,
            _use_sparse_prefill=lambda *a, **k: False,
            remnant_workspace=None,
            forward_metadata=SimpleNamespace(
                core_attn_metadata=core, late_layer_tail=None
            ),
            token_to_kv_pool=pool,
            head_dim_v=512,
            softmax_scale=512**-0.5,
        )
        q = torch.ones((1, 64, 512), dtype=torch.bfloat16)
        remnant = mock.Mock(return_value=(q[:, None], torch.zeros((1, 64, 1))))
        with (
            mock.patch.object(
                module,
                "get_platform",
                return_value=SimpleNamespace(
                    is_sm90=True, is_sm100=False, is_sm120=False
                ),
            ),
            mock.patch.object(
                module,
                "get_model",
                return_value=SimpleNamespace(remnant_profile=profile),
            ),
            mock.patch.object(capture, "enabled", return_value=False),
            mock.patch.dict(
                sys.modules,
                {"sgl_kernel.flash_mla": SimpleNamespace(remnant_attention=remnant)},
            ),
        ):
            actual = module.DeepseekV4AttnBackend._forward_attention(
                backend,
                q,
                q,
                q,
                SimpleNamespace(layer_id=layer_id),
                SimpleNamespace(),
                compress_ratio=ratio,
                save_kv_cache=False,
                attn_sink=torch.zeros(64),
            )
        assert torch.equal(actual, q)
        remnant.assert_called_once()
        assert remnant.call_args.args[6].shape[-1] == row_bytes
        assert remnant.call_args.args[-1] == profile.count_for(layer_id)


@GPU
@pytest.mark.parametrize("heads", [64, 128])
def test_fp4_fragment_masks(heads):
    # Multiple queries, partial final tiles and a validity mask that changes by query.
    t = _attention_case(256, heads, 128)
    t.q = t.q[:, :1].expand(-1, 3, -1, -1).contiguous()
    t.indices = t.indices.expand(-1, 3, -1)
    t.extra = t.extra[:, :, :73].expand(-1, 3, -1).clone()
    t.extra[:, 1, ::7] = -1
    t.extra[:, 2, 1::11] = 2**31 - 1
    t.lengths = torch.tensor([0, 65, 73], dtype=torch.int32, device="cuda").expand(
        8, -1
    )
    for actual, expected in zip(_run_remnant(t), _attention_reference(t)):
        torch.testing.assert_close(actual.cpu(), expected, atol=0.02, rtol=0.02)
