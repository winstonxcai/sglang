"""Rotation-mask serving path without a model: window rows, the load-time fold, the folded read.

Author: Winston Cai.
"""

import math
from types import SimpleNamespace

import pytest
import torch

from sglang.kernels.ops.attention.dsv4.attn import fused_store_cache
from sglang.kernels.ops.attention.dsv4.compress import (
    CompressorDecodePlan,
    CompressorPrefillPlan,
)
from sglang.kernels.ops.attention.dsv4.kv_layout import KVLayout
from sglang.kernels.ops.attention.dsv4.packed_rows import (
    decode_packed_rows,
    expand_packed_rows,
    store_rotated_window_values,
)
from sglang.srt.layers.attention.dsv4.compressor_v2 import _store_rotation_mask_rows
from sglang.srt.mem_cache import deepseek_v4_memory_pool as pool_module
from sglang.srt.mem_cache.deepseek_v4_memory_pool import DeepSeekV4TokenToKVPool
from sglang.srt.models.deepseek_v4 import MqaAttentionBase
from sglang.srt.remnant import config, fold
from sglang.srt.remnant.mask_profile import LayerMask
from sglang.srt.remnant.reference import rotation_decode_rows_ref, rotation_features
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(
    est_time=0,
    stage="base-a",
    runner_config="1-gpu-small",
    disabled="Requires the independently pinned SGLang/FlashMLA build; qualified by scripts/modal/kernels.py",
)

needs_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")

NOPE = config.NOPE_DIM
PAGE = 64
EPS = 1e-6
SCALE = 512**-0.5


def layer_mask(count, device, seed=20261208):
    generator = torch.Generator().manual_seed(seed)
    decoder = torch.linalg.qr(
        torch.randn(NOPE, NOPE, generator=generator, dtype=torch.float64)
    )[0].float()
    # QR returns a transposed view; a loaded profile's decoder is row-major.
    decoder = decoder.contiguous()
    encoder = decoder.T + 0.02 * torch.randn(NOPE, NOPE, generator=generator)
    bias = 0.5 * torch.randn(config.HEAD_DIM, generator=generator)
    return LayerMask(
        keep_count=count,
        encoder=encoder.to(device),
        decoder=decoder.to(device),
        bias=bias.to(device),
    )


def frequencies(positions):
    angle = (
        (torch.arange(positions, device="cuda", dtype=torch.float32)[:, None] + 1)
        * (torch.arange(32, device="cuda") + 1)
        * 0.0017
    )
    return torch.polar(torch.ones_like(angle), angle).contiguous()


def rotate_tail(rows, positions, freqs):
    """FP32 rows with RoPE on the last 64 coordinates."""
    tail = torch.view_as_complex(rows[:, NOPE:].float().reshape(-1, 32, 2).contiguous())
    rotated = torch.view_as_real(tail * freqs[positions.long()]).flatten(-2)
    return torch.cat((rows[:, :NOPE].float(), rotated), dim=-1)


def window_pool(mask, pages):
    """A pool that owns only layer 0's window pages, with a guard page on each side."""
    pool = object.__new__(DeepSeekV4TokenToKVPool)
    pool.uniform_fp8 = False
    pool.swa_page_size = PAGE
    pool.kv_layout = KVLayout.V4
    pool.window_decoders = {0: mask.decoder}
    backing = torch.zeros(
        (pages + 2, -(-PAGE * 584 // 576) * 576), dtype=torch.uint8, device="cuda"
    )
    storage = backing[1:-1]
    pool.get_swa_raw_buffer = lambda layer_id: storage
    return pool, storage, backing


def write_window(pool, kv, weight, freqs, positions, locations=None):
    DeepSeekV4TokenToKVPool.set_swa_key_buffer_radix_fused_norm_rope(
        pool,
        layer_id=0,
        swa_loc=torch.arange(len(kv), device="cuda") if locations is None else locations,
        kv=kv,
        kv_weight=weight,
        eps=EPS,
        freqs_cis=freqs,
        positions=positions,
    )


def stored_window_rows(storage):
    """FP32 [slots, 512] as the pages hold them: a page's value bytes, then its scales."""
    codes = storage[:, : PAGE * 576].reshape(-1, 576)
    scales = storage[:, PAGE * 576 : PAGE * 584].reshape(-1, 8)
    nope = codes[:, :NOPE].contiguous().view(torch.float8_e4m3fn).float()
    nope = nope * torch.exp2(scales[:, :7].float() - 127).repeat_interleave(64, dim=-1)
    tail = codes[:, NOPE:].contiguous().view(torch.bfloat16).float()
    return torch.cat((nope, tail), dim=-1)


def to_model_basis(rows, decoder):
    return torch.cat((rows[..., :NOPE] @ decoder.to(rows.dtype).T, rows[..., NOPE:]), -1)


def attention(q, keys, valid, sink):
    """FP64 [queries, heads, 512] attention output; the sink only joins the denominator."""
    score = (q @ keys.transpose(-1, -2) * SCALE).masked_fill(~valid[:, None], -math.inf)
    sink = sink.double()[None, :, None].expand(len(q), -1, 1)
    return torch.softmax(torch.cat((score, sink), -1), -1)[..., :-1] @ keys


# Row limits that send every write to the GEMM path, or to the one-launch kernel.
WINDOW_WRITES = pytest.mark.parametrize(
    "kernel_rows", [0, 1 << 30], ids=["gemm", "one-launch"]
)


@needs_cuda
@WINDOW_WRITES
def test_window_rows_are_stored_in_the_mask_basis(kernel_rows, monkeypatch):
    """A rotation layer's window row is its normed, RoPE'd key times D, rounded to FP8 once."""
    monkeypatch.setattr(pool_module, "ROTATED_WINDOW_KERNEL_MAX_ROWS", kernel_rows)
    torch.manual_seed(20261208)
    mask = layer_mask(128, "cuda")
    rows = 3 * PAGE - 5
    kv = torch.randn((rows, 512), device="cuda", dtype=torch.bfloat16)
    weight = torch.linspace(0.5, 1.5, 512, device="cuda").to(torch.bfloat16)
    positions = torch.arange(rows, device="cuda") * 3 + 11
    freqs = frequencies(int(positions[-1]) + 1)
    pool, storage, _ = window_pool(mask, pages=3)
    source = kv.clone()
    write_window(pool, kv, weight, freqs, positions)
    # The model hands in a slice of the fused wq_a/wkv output.
    assert torch.equal(kv, source)

    x = kv.float()
    normed = x * torch.rsqrt(x.square().mean(-1, keepdim=True) + EPS) * weight.float()
    keys = rotate_tail(normed, positions, freqs)
    stored = to_model_basis(stored_window_rows(storage)[:rows], mask.decoder)
    error = (stored - keys)[:, :NOPE].norm(dim=-1) / keys[:, :NOPE].norm(dim=-1)
    # E4M3 keeps 3 mantissa bits, about 3% of a row's norm; the transposed
    # rotation would be off by 140%.
    assert float(error.max()) < 0.05
    torch.testing.assert_close(stored[:, NOPE:], keys[:, NOPE:], atol=2e-2, rtol=2e-2)


@needs_cuda
def test_both_window_writes_store_the_same_rows_and_skip_tokens_without_a_slot(
    monkeypatch,
):
    """Decode and prefill write window rows differently; a token stores one row either way.

    A token outside the window has location -1. The stock store would write it
    before the first page, so neither write may touch a guard page.
    """
    torch.manual_seed(20261209)
    mask = layer_mask(128, "cuda")
    rows = 2 * PAGE + 9
    # The model hands in a strided slice of the fused wq_a/wkv output.
    kv = torch.randn((rows, 640), device="cuda", dtype=torch.bfloat16)[:, 128:]
    weight = torch.linspace(0.5, 1.5, 512, device="cuda").to(torch.bfloat16)
    positions = torch.arange(rows, device="cuda", dtype=torch.int32) * 3 + 11
    freqs = frequencies(int(positions[-1]) + 1)
    locations = torch.randperm(3 * PAGE, device="cuda")[:rows].to(torch.int32)
    locations[::7] = -1
    stored = {}
    for name, kernel_rows in (("gemm", 0), ("one-launch", rows)):
        monkeypatch.setattr(pool_module, "ROTATED_WINDOW_KERNEL_MAX_ROWS", kernel_rows)
        pool, storage, backing = window_pool(mask, pages=3)
        write_window(pool, kv, weight, freqs, positions, locations)
        assert int(backing[0].count_nonzero()) == 0, name
        assert int(backing[-1].count_nonzero()) == 0, name
        stored[name] = stored_window_rows(storage)
    written = torch.zeros(3 * PAGE, dtype=torch.bool, device="cuda")
    written[locations[locations >= 0].long()] = True
    assert int(stored["gemm"][~written].count_nonzero()) == 0
    assert int(stored["one-launch"][~written].count_nonzero()) == 0
    assert bool(stored["gemm"][written].abs().sum(-1).gt(0).all())
    # The two sum a value's 448 products in different orders, so one on a
    # rounding boundary may land an E4M3 step away, or a tile on its next scale.
    same = stored["gemm"] == stored["one-launch"]
    assert float(same.float().mean()) > 0.999
    torch.testing.assert_close(
        stored["one-launch"], stored["gemm"], rtol=0.13, atol=1e-2
    )


@needs_cuda
def test_rotated_window_values_store_writes_the_stock_bytes():
    """The store that skips missing slots quantizes exactly as the stock store does."""
    torch.manual_seed(20261210)
    rows = 2 * PAGE + 9
    values = torch.randn((rows, 512), device="cuda") * 3
    locations = torch.randperm(3 * PAGE, device="cuda")[:rows].to(torch.int32)
    _, storage, _ = window_pool(layer_mask(128, "cuda"), pages=3)
    store_rotated_window_values(
        values=values, locations=locations, cache=storage, page_size=PAGE
    )
    stock = torch.zeros_like(storage)
    fused_store_cache(values, stock, locations, page_size=PAGE, type="flashmla")
    assert torch.equal(storage, stock)


@needs_cuda
@pytest.mark.parametrize("count", [64, 128, 192])
@pytest.mark.parametrize("phase", ["decode", "prefill"])
@pytest.mark.parametrize("heads", [16, 64])
def test_folded_read_matches_the_model_basis_reference(count, phase, heads):
    """Stored rows read through folded weights give what the model's own keys give unfolded.

    Decode reads the stored rows with the tensor-core reader, whose 64-head
    block splits heads and coordinates between its warpgroups. Prefill expands
    them for the stock sparse kernel, whose softmax is taken here in Torch.
    """
    torch.manual_seed(20261208 + count)
    mask = layer_mask(count, "cuda")
    batch, groups, topk, window, rank, out_rank = 4, 2, 128, 64, 96, 32
    rows = batch * topk
    norm_weight = torch.linspace(0.5, 1.5, 512, device="cuda")
    raw_rows = torch.arange(rows, device="cuda", dtype=torch.int32) * 3 + 17
    freqs = frequencies(int(raw_rows[-1]) * 4 + 1)

    planes = (
        torch.zeros((rows // PAGE, PAGE, count), dtype=torch.uint8, device="cuda"),
        torch.zeros((rows // PAGE, PAGE, 8), dtype=torch.uint64, device="cuda"),
        torch.zeros((rows // PAGE, PAGE, 8), dtype=torch.uint8, device="cuda"),
    )
    words = torch.zeros((rows, 4), dtype=torch.int32, device="cuda")
    words[:, 0] = (raw_rows + 1) * 4
    words[:, 1] = torch.arange(rows, device="cuda")
    blob = words.view(torch.uint8)
    plan = (
        CompressorDecodePlan(4, blob)
        if phase == "decode"
        else CompressorPrefillPlan(
            4, blob, torch.zeros((1, 8), dtype=torch.uint8, device="cuda")
        )
    )
    _store_rotation_mask_rows(
        latent=torch.randn((rows, 512), device="cuda"),
        eps=EPS,
        plan=plan,
        out_loc=torch.arange(rows, device="cuda"),
        encoder=fold.write_encoder(encoder=mask.encoder, norm_weight=norm_weight),
        selection=mask.bias.exp(),
        buffers=planes,
    )
    pool, storage, _ = window_pool(mask, pages=batch * window // PAGE)
    write_window(
        pool,
        torch.randn((batch * window, 512), device="cuda", dtype=torch.bfloat16),
        norm_weight.to(torch.bfloat16),
        freqs,
        torch.arange(batch * window, device="cuda") * 5 + 3,
    )

    wq = torch.randn((heads * 512, rank), device="cuda", dtype=torch.float64)
    wo = torch.randn(
        (groups * out_rank, heads // groups * 512), device="cuda", dtype=torch.float64
    )
    x = torch.randn((batch, rank), device="cuda", dtype=torch.float64) / rank**0.5
    q = (x @ wq.T).reshape(batch, heads, 512).to(torch.bfloat16)
    q_folded = (x @ fold.fold_query_weight(wq, mask.decoder).T).reshape(q.shape)
    q_folded = q_folded.to(torch.bfloat16)

    lengths = torch.tensor([topk, 100, 1, 77], dtype=torch.int32, device="cuda")
    window_lengths = torch.tensor([window, 37, window, 5], dtype=torch.int32, device="cuda")
    live = torch.arange(topk, device="cuda")[None] < lengths[:, None]
    window_live = torch.arange(window, device="cuda")[None] < window_lengths[:, None]
    valid = torch.cat((window_live, live), dim=1)
    sink = torch.linspace(-1, 1, heads, device="cuda")

    stored_window = stored_window_rows(storage).reshape(batch, window, 512)
    values, bitmap, scales = (plane.flatten(0, 1) for plane in planes)
    model_rows = rotate_tail(
        rotation_decode_rows_ref(values, bitmap, scales, mask.decoder), raw_rows * 4, freqs
    )
    model_keys = torch.cat(
        (to_model_basis(stored_window, mask.decoder), model_rows.reshape(batch, topk, 512)),
        dim=1,
    ).double()
    expected = attention(q.double(), model_keys, valid, sink)

    freqs_real = torch.view_as_real(freqs)
    if phase == "decode":
        # Padding as serving leaves it: slot 0 and no RoPE position.
        slot_ids = torch.arange(rows, dtype=torch.int32, device="cuda").reshape(batch, topk)
        raw_ids = raw_rows.reshape(batch, topk).clone()
        slot_ids[~live], raw_ids[~live] = 0, -1
        out, _ = decode_packed_rows(
            q=q_folded[:, None].contiguous(),
            window=storage[:, : PAGE * 584].view(-1, PAGE, 1, 584),
            window_ids=torch.arange(
                batch * window, dtype=torch.int32, device="cuda"
            ).reshape(batch, 1, window),
            window_lengths=window_lengths,
            values=planes[0],
            bitmap=planes[1],
            scales=planes[2],
            slot_ids=slot_ids[:, None].contiguous(),
            raw_ids=raw_ids[:, None].contiguous(),
            lengths=lengths,
            freqs=freqs_real,
            scale=SCALE,
            sink=sink,
        )
        read = out[:, 0].double()
    else:
        expanded = torch.empty((rows, 1, 512), dtype=torch.bfloat16, device="cuda")
        expand_packed_rows(
            out=expanded,
            values=planes[0],
            bitmap=planes[1],
            scales=planes[2],
            slot_ids=torch.arange(rows, dtype=torch.int32, device="cuda"),
            raw_ids=raw_rows,
            freqs=freqs_real,
        )
        stored_keys = torch.cat(
            (stored_window, expanded.reshape(batch, topk, 512).float()), dim=1
        ).double()
        read = attention(q_folded.double(), stored_keys, valid, sink)

    torch.testing.assert_close(
        to_model_basis(read, mask.decoder), expected, atol=2e-2, rtol=2e-2
    )
    projected = torch.einsum(
        "tgd,grd->tgr",
        read.reshape(batch, groups, -1),
        fold.fold_output_weight(wo, mask.decoder).reshape(groups, out_rank, -1),
    )
    wanted = torch.einsum(
        "tgd,grd->tgr",
        expected.reshape(batch, groups, -1),
        wo.reshape(groups, out_rank, -1),
    )
    assert float((projected - wanted).norm() / wanted.norm()) < 1e-2


def test_installing_a_mask_folds_the_checkpoint_weights_once():
    """wq_b stays block FP8, wo_a gains its BF16 fold, and the compressor gets its write matrices."""
    heads, groups, rank, out_rank = 4, 2, 256, 128
    mask = layer_mask(128, "cpu")
    generator = torch.Generator().manual_seed(3)
    wq = fold.quantize_blocks(torch.randn(heads * 512, rank, generator=generator))
    wo = fold.quantize_blocks(
        torch.randn(groups * out_rank, heads // groups * 512, generator=generator)
    )
    norm_weight = torch.linspace(0.5, 1.5, 512)

    def linear(codes, scales):
        return SimpleNamespace(
            weight=torch.nn.Parameter(codes.clone(), requires_grad=False),
            weight_scale_inv=torch.nn.Parameter(scales.clone(), requires_grad=False),
        )

    layer = SimpleNamespace(
        layer_id=7,
        attn_tp_rank=0,
        compress_ratio=4,
        wo_a_fp8=True,
        wo_a_folded=None,
        n_local_groups=groups,
        o_lora_rank=out_rank,
        wq_b=linear(*wq),
        wo_a=linear(*wo),
        compressor=SimpleNamespace(
            norm=SimpleNamespace(weight=torch.nn.Parameter(norm_weight)),
            mask_encoder=None,
            mask_selection=None,
        ),
        _derived_weight_cache_error=None,
    )
    MqaAttentionBase.install_rotation_mask(layer, mask)

    original = fold.dequantize_blocks(*wq)
    exact = fold.fold_query_weight(original, mask.decoder)
    assert layer.wq_b.weight.dtype == torch.float8_e4m3fn
    served = fold.dequantize_blocks(
        layer.wq_b.weight.data, layer.wq_b.weight_scale_inv.data
    )
    # One more block-FP8 rounding of the fold, not the checkpoint's own weight.
    assert float((served - exact).norm() / exact.norm()) < 0.05
    assert float((served - original).norm() / exact.norm()) > 0.5
    assert layer.wo_a_folded.shape == (groups, out_rank, heads // groups * 512)
    assert torch.equal(
        layer.wo_a_folded.reshape(wo[0].shape),
        fold.folded_output_weight(codes=wo[0], scales=wo[1], decoder=mask.decoder),
    )

    latent = torch.randn(5, 512, generator=generator)
    normed = latent * torch.rsqrt(latent.square().mean(-1, keepdim=True) + EPS)
    torch.testing.assert_close(
        normed @ layer.compressor.mask_encoder,
        rotation_features(latent, norm_weight, EPS, mask.encoder),
        atol=1e-5,
        rtol=1e-5,
    )
    assert torch.equal(layer.compressor.mask_selection, mask.bias.exp())
    assert "--kv-cache-mask-profile" in layer._derived_weight_cache_error
    # A second fold would rotate the weights twice.
    with pytest.raises(RuntimeError, match="already has a rotation mask"):
        MqaAttentionBase.install_rotation_mask(layer, mask)

    # The full model on H100 loaded wo_a dequantized to BF16 and refused the mask.
    bf16 = fold.dequantize_blocks(*wo).to(torch.bfloat16)
    layer.wq_b, layer.wo_a_folded, layer.wo_a_fp8 = linear(*wq), None, False
    layer.wo_a = SimpleNamespace(weight=torch.nn.Parameter(bf16, requires_grad=False))
    MqaAttentionBase.install_rotation_mask(layer, mask)
    assert torch.equal(
        layer.wo_a_folded.reshape(wo[0].shape),
        fold.folded_output_weight(codes=wo[0], scales=wo[1], decoder=mask.decoder),
    )
