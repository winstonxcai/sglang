"""Pruned and 4-bit Inkling 2 cache rows (`--kv-cache-format`): the kernels, and FlashAttention
over them.

Every check compares with the same computation on dense tensors that hold what the rows do. Without a GPU our Triton kernels run in its interpreter on smaller inputs, and both
attention kernels are replaced by the reference.

Author: Winston Cai.
"""

import hashlib
import os
import sys
from functools import partial
from types import SimpleNamespace

import numpy as np
import pytest
import torch

GPU = torch.cuda.is_available()
if not GPU:
    os.environ["TRITON_INTERPRET"] = "1"  # read when a kernel is defined

from sglang.test.test_utils import maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

import triton.language as tl
from triton.runtime.interpreter import InterpreterBuilder, TensorHandle

from sglang.kernels.ops.attention import inkling2_int4_decode_sm90 as int4_decode
from sglang.kernels.ops.attention import inkling2_pruned_decode_sm90 as pruned_decode
from sglang.kernels.ops.kvcache.inkling2_int4_rows import (
    CODE_BYTES,
    STEP,
    VECTOR_BYTES,
    rotation,
    store_int4_vectors,
    unpack_int4_pages,
)
from sglang.kernels.ops.kvcache.inkling2_pruned_rows import (
    BITMAP_BYTES,
    HEAD_DIM,
    store_pruned_vectors,
    unpack_pruned_pages,
    vector_bytes,
)
from sglang.srt.configs.model_config import AttentionArch
from sglang.srt.layers.attention import flashattention_backend as fa_module
from sglang.srt.layers.radix_attention import RadixAttention
from sglang.srt.mem_cache.kv.alloc.runner_ids import RunnerIds
from sglang.srt.mem_cache.memory_pool import MHATokenToKVPoolMXFP8
from sglang.srt.mem_cache.swa_memory_pool import SWAKVPool
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.remnant.inkling2 import full_kv_pool_class, mask_shape
from sglang.srt.remnant.rotation import FORMAT
from sglang.srt.runtime_context import get_context, get_model, get_parallel
from sglang.srt.utils import is_sm90_supported
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=60, stage="base-b-kernel-unit", runner_config="1-gpu-large")

pytestmark = pytest.mark.skipif(
    GPU and not is_sm90_supported(), reason="the format is supported on SM90 only"
)

DEVICE = "cuda" if GPU else "cpu"
PAGE, KV_HEADS, GROUP, REL_EXTENT = 128, 2, 3, 1024
LENGTHS = [2900, 1537, 130, 128, 1] if GPU else [300, 128, 1]


@pytest.fixture(autouse=True)
def _run_without_gpu(monkeypatch):
    """Stand in for CUDA's bit functions, which the interpreter lacks, and for the decode kernels,
    which are CUDA code. And round to BF16 as a GPU does: the interpreter truncates."""
    if GPU:
        return
    monkeypatch.setattr(tl.extra.cuda.libdevice, "popc", _popc)
    monkeypatch.setattr(tl.extra.cuda.libdevice, "byte_perm", _byte_perm)
    monkeypatch.setattr(InterpreterBuilder, "cast_impl", _cast)
    monkeypatch.setattr(pruned_decode, "pruned_decode_partials", _reference_decode)
    monkeypatch.setattr(int4_decode, "int4_decode_partials", _reference_decode)


_cast_truncating = InterpreterBuilder.cast_impl


def _cast(self, src, dst_type):
    if src.dtype.scalar != tl.float32 or dst_type.scalar != tl.bfloat16:
        return _cast_truncating(self, src, dst_type)
    rounded = torch.from_numpy(np.ascontiguousarray(src.data)).bfloat16()
    return TensorHandle(rounded.view(torch.uint16).numpy(), tl.bfloat16)


def _reference_decode(q, k_cache, v_cache, page_table, lengths, rel_bias, scale):
    """One split of `pruned_decode_partials` or `int4_decode_partials`."""
    if k_cache.shape[-1] == VECTOR_BYTES:
        k, v = (_unpack_int4(x.flatten(0, 1)) for x in (k_cache, v_cache))
    else:
        keep = k_cache.shape[-1] - BITMAP_BYTES
        k, v = (_unpack(x.flatten(0, 1), keep)[0] for x in (k_cache, v_cache))
    out = []
    for row, length in enumerate(lengths.tolist()):
        slots = (page_table[row].long()[:, None] * PAGE + torch.arange(PAGE)).flatten()
        read = slots[:length]
        out.append(_attend(q[row], k[read], v[read], rel_bias[row], scale))
    o, lse = (torch.stack(x)[None, :, None].float() for x in zip(*out))
    return o, lse, torch.ones_like(lse)


def _int32(data, like):
    return tl.tensor(TensorHandle(data.astype(np.int32), like.dtype.scalar), like.type)


def _popc(x):
    return _int32(np.bitwise_count(x.handle.data.astype(np.uint32)), x)


def _byte_perm(low, high, selector):
    low, high = (x.handle.data.astype(np.uint32).astype(np.uint64) for x in (low, high))
    source, out = low | high << np.uint64(32), 0
    for i in range(4):
        byte = (selector.handle.data >> 4 * i & 7).astype(np.uint64)
        out |= (source >> np.uint64(8) * byte & np.uint64(0xFF)) << np.uint64(8 * i)
    return _int32(out.astype(np.uint32), selector)


def _vectors(rows, seed):
    gen = torch.Generator().manual_seed(seed)
    x = torch.randn(rows, KV_HEADS, HEAD_DIM, generator=gen)
    x *= 2.0 ** torch.randint(-9, 4, x.shape, generator=gen)  # subnormal codes too
    return x.bfloat16().to(DEVICE)


def _rotation(seed):
    gen = torch.Generator().manual_seed(seed)
    basis = torch.linalg.qr(torch.randn(KV_HEADS, HEAD_DIM, HEAD_DIM, generator=gen)).Q
    selection = torch.randn(KV_HEADS, HEAD_DIM, generator=gen).mul(0.3).exp()
    return basis.contiguous().to(DEVICE), selection.to(DEVICE)


def _prune(x, keep, encoder=None, selection=None):
    """What a row must read back as: `keep` E4M3 values of each vector, zeros elsewhere."""
    x = x.float()
    score = x.abs()
    if encoder is not None:
        x = torch.einsum("nhd,hde->nhe", x, encoder)
        score = x.abs() * selection
    # The lowest coordinate comes first on a tie.
    order = score.sort(dim=-1, descending=True, stable=True).indices
    mask = torch.zeros_like(x, dtype=torch.bool).scatter(-1, order[..., :keep], True)
    kept = torch.where(mask, x, 0.0)
    if encoder is not None:
        energy, kept_energy = (y.square().sum(-1, keepdim=True) for y in (x, kept))
        kept *= ((energy + 1e-12) / (kept_energy + 1e-12)).sqrt()
    return kept.to(torch.float8_e4m3fn).bfloat16(), mask


def _cache(slots, keep):
    """Room for `slots` rows, in whole pages."""
    shape = (-(-slots // PAGE) * PAGE, KV_HEADS, vector_bytes(keep))
    return torch.zeros(shape, dtype=torch.float8_e4m3fn, device=DEVICE)


def _by_slot(cache):
    """A cache's bytes as [slots, KV heads, vector bytes]; a page holds one head after another."""
    paged = cache.view(torch.uint8).view(-1, KV_HEADS, PAGE, cache.shape[-1])
    return paged.transpose(1, 2).flatten(0, 1)


def _unpack(cache, keep):
    """A dense reading [slots, KV heads, 128] of a cache, independent of the kernels."""
    raw = _by_slot(cache)
    dims = torch.arange(HEAD_DIM, device=DEVICE)
    mask = (raw[..., dims // 8] >> (dims % 8) & 1).bool()
    rank = (mask.cumsum(-1) - 1).clamp(0, keep - 1)
    codes = raw[..., BITMAP_BYTES:].gather(-1, rank).view(torch.float8_e4m3fn)
    return torch.where(mask, codes.bfloat16(), 0.0), mask


@pytest.mark.parametrize("keep", [16, 32, 64, 112])
@pytest.mark.parametrize("rotated", [False, True])
def test_store_keeps_the_largest_values(keep, rotated):
    rows = 5000 if GPU else 37
    x = _vectors(rows, 1)
    x[3] = 0
    x[4] = x[4].sign()  # all magnitudes tie
    rotation = _rotation(2) if rotated else (None, None)
    slots = 1 + torch.randperm(rows + 9, device=DEVICE)[:rows]
    cache = _cache(rows + 10, keep)
    store_pruned_vectors(x, slots, cache, encoder=rotation[0], selection=rotation[1])
    got, got_mask = _unpack(cache, keep)
    assert (got_mask[slots].sum(-1) == keep).all()
    untouched = torch.ones(len(cache), dtype=torch.bool, device=DEVICE)
    untouched[slots] = False
    assert not _by_slot(cache)[untouched].any()

    want, want_mask = _prune(x, keep, *rotation)
    if rotated:
        # FP32 rounding of the rotation can flip a near tie or the last code bit.
        assert (got_mask[slots] == want_mask).float().mean() > 0.999
        error = (got[slots].float() - want.float()).square().sum()
        assert error < 1e-3 * want.float().square().sum()
    else:
        assert torch.equal(got_mask[slots], want_mask)
        assert torch.equal(got[slots], want)


def test_store_rounds_every_bf16_value_as_torch_does():
    bits = torch.arange(1 << 16, dtype=torch.int32).to(torch.int16)
    x = bits.view(torch.bfloat16)
    x = x[x.abs() <= 448]  # finite and in E4M3's range
    x = x[: x.numel() // HEAD_DIM * HEAD_DIM]
    x = x[:: 1 if GPU else 16]
    x = x[: x.numel() // (KV_HEADS * 64) * KV_HEADS * 64]
    # Half of each vector is zero, so every other value is kept.
    x = torch.cat(
        [x.view(-1, KV_HEADS, 64), torch.zeros_like(x).view(-1, KV_HEADS, 64)], -1
    )
    x = x.to(DEVICE)
    cache = _cache(len(x) + 1, 64)
    store_pruned_vectors(x, 1 + torch.arange(len(x), device=DEVICE), cache)
    assert torch.equal(
        _unpack(cache, 64)[0][1 : 1 + len(x)], x.to(torch.float8_e4m3fn).bfloat16()
    )


def test_store_never_writes_the_padding_slot():
    cache = _cache(8, 64)
    slots = torch.tensor([0, 5, 0], device=DEVICE)
    store_pruned_vectors(_vectors(3, 1), slots, cache)
    written = _by_slot(cache).flatten(1).any(-1)
    assert written.nonzero().flatten().tolist() == [5]


def _round_int4(x, scale=None):
    """Codes [..., 128] and BF16 scales [...] of `x`, from the format's definition."""
    y = x.double() @ rotation().double().to(x.device)
    if scale is None:
        scale = (y.square().mean(-1).sqrt() * STEP).clamp(min=1e-30).bfloat16()
    return (y / scale.double()[..., None] + 8).floor().clamp(0, 15), scale


def _dense_int4(codes, scale):
    """The vectors that codes and scales stand for, in the model's coordinates."""
    stored = (codes.double() - 7.5) * scale.double()[..., None]
    return stored @ rotation().double().to(codes.device).T


def _read_int4(cache):
    """Codes [slots, KV heads, 128] and scales of a cache, independent of the kernels."""
    blocks = cache.view(torch.uint8).view(-1, KV_HEADS, PAGE * VECTOR_BYTES)
    packed, scales = blocks.split([PAGE * CODE_BYTES, PAGE * 2], dim=-1)
    packed = packed.reshape(-1, KV_HEADS, PAGE, HEAD_DIM // 8, 4)
    codes = torch.stack([packed & 15, packed >> 4], dim=-2).flatten(-3)
    scales = scales.contiguous().view(torch.bfloat16)
    return tuple(x.transpose(1, 2).flatten(0, 1) for x in (codes, scales))


def _unpack_int4(cache):
    return _dense_int4(*_read_int4(cache))


def test_int4_rotation_is_orthogonal_and_mixes_every_coordinate():
    matrix = rotation().double()
    torch.testing.assert_close(matrix @ matrix.T, torch.eye(HEAD_DIM).double())
    assert (matrix.abs() * HEAD_DIM**0.5 - 1).abs().max() < 1e-6


def test_int4_store_rounds_rotated_vectors():
    rows = 5000 if GPU else 37
    x = _vectors(rows, 1)
    x[3] = 0
    x[4, :, 1:] = 0  # one coordinate has all the energy
    slots = 1 + torch.randperm(rows + 9, device=DEVICE)[:rows]
    slots[5] = 0  # the padding slot is never written
    cache = _int4_cache(rows + 10)
    store_int4_vectors(x, slots, cache)
    codes, scales = _read_int4(cache)
    written = torch.zeros(len(codes), dtype=torch.bool, device=DEVICE)
    written[slots] = True
    written[0] = False
    assert not codes[~written].any() and not scales[~written].any()

    keep = slots != 0
    got_codes, got_scales = codes[slots[keep]], scales[slots[keep]]
    want_scales = _round_int4(x[keep])[1]
    # FP32 rounding of the rotation can flip a near tie.
    torch.testing.assert_close(got_scales, want_scales, rtol=0.008, atol=0)
    assert (got_scales == want_scales).float().mean() > 0.98
    want_codes = _round_int4(x[keep], got_scales)[0]
    assert (got_codes - want_codes).abs().max() <= 1
    assert (got_codes == want_codes).float().mean() > 0.995

    want = x[keep].double()
    error = (_dense_int4(got_codes, got_scales) - want).norm(dim=-1)
    assert (error <= 0.25 * want.norm(dim=-1) + 1e-20).all()


def _int4_cache(slots):
    shape = (-(-slots // PAGE) * PAGE, KV_HEADS, VECTOR_BYTES)
    return torch.zeros(shape, dtype=torch.float8_e4m3fn, device=DEVICE)


def _paged_case(keep):
    """K and V pools, their dense readings, and each request's page table. The rows are
    pruned to `keep` values, or 4-bit if that is None."""
    pages = [-(-n // PAGE) for n in LENGTHS]
    slots = (1 + sum(pages)) * PAGE
    table = torch.zeros(len(pages), max(pages) + 3, dtype=torch.int32, device=DEVICE)
    ids = 1 + torch.randperm(sum(pages), device=DEVICE).int()
    for row, owned in zip(table, ids.split(pages)):
        row[: len(owned)] = owned
    lengths = torch.tensor(LENGTHS, dtype=torch.int32, device=DEVICE)
    store = store_int4_vectors if keep is None else store_pruned_vectors
    new = (
        (lambda: _int4_cache(slots)) if keep is None else (lambda: _cache(slots, keep))
    )
    pools = [new() for _ in range(2)]
    for seed, pool in enumerate(pools):
        x = _vectors(slots, 3 + seed).clamp(-3, 3)
        store(x, torch.arange(slots, device=DEVICE), pool)
    if keep is None:
        return pools, [_unpack_int4(pool) for pool in pools], table, lengths
    return pools, [_unpack(pool, keep)[0] for pool in pools], table, lengths


@pytest.mark.parametrize("keep", [32, 64, 112])
def test_unpack_fills_only_the_pages_in_use(keep):
    pools, dense, table, lengths = _paged_case(keep)
    out = [torch.ones_like(x) for x in dense]
    unpack_pruned_pages(*pools, *out, table, lengths, page_size=PAGE)
    for got, want in zip(out, dense):
        assert torch.equal(got[PAGE:], want[PAGE:])
        assert (got[:PAGE] == 1).all()  # page 0 only pads the table


def test_int4_unpack_fills_only_the_pages_in_use():
    pools, dense, table, lengths = _paged_case(None)
    shape = (len(pools[0]), KV_HEADS, HEAD_DIM)
    out = [torch.ones(shape, dtype=torch.bfloat16, device=DEVICE) for _ in range(2)]
    unpack_int4_pages(*pools, *out, table, lengths, page_size=PAGE)
    for got, want in zip(out, dense):
        assert (got[:PAGE] == 1).all()  # page 0 only pads the table
        want = (want[PAGE:] @ rotation().double().to(DEVICE)).bfloat16()
        torch.testing.assert_close(got[PAGE:], want, rtol=0.008, atol=1e-6)


@pytest.mark.skipif(not GPU, reason="the decode kernels are CUDA code")
@pytest.mark.parametrize("keep", [16, 32, 64, 112, None])  # None: 4-bit
@pytest.mark.parametrize("spread", [1, 200])  # of the queries' magnitudes
def test_decode_reads_rows_in_place(keep, spread):
    pools, dense, table, lengths = _paged_case(keep)
    batch, heads = len(LENGTHS), KV_HEADS * GROUP
    gen = torch.Generator().manual_seed(9)
    q = torch.randn(batch, heads, HEAD_DIM, generator=gen)
    q *= spread ** (torch.rand(HEAD_DIM, generator=gen) * 2 - 1)
    q = q.bfloat16().to(DEVICE)
    bias = torch.randn(batch, heads, REL_EXTENT, generator=gen).bfloat16().to(DEVICE)
    scale = 1 / q.float().norm(dim=-1).max().item()
    decode = pruned_decode.pruned_decode_partials
    if keep is None:
        decode = int4_decode.int4_decode_partials
    o, m, l = decode(
        q,
        *(x.view(-1, PAGE, KV_HEADS, x.shape[-1]) for x in pools),
        table,
        lengths,
        bias,
        scale,
    )
    # A split holds its largest score m, and the sums of exp(s - m) and of exp(s - m) * v.
    o, m, l = (x[:, :, 0].double() for x in (o, m, l))
    weight = (m - m.max(0).values).exp()
    got = (weight[..., None] * o).sum(0) / (weight * l).sum(0)[..., None]

    for row, length in enumerate(LENGTHS):
        pages = table[row, : -(-length // PAGE)].long()
        read = (pages[:, None] * PAGE + torch.arange(PAGE, device=DEVICE)).flatten()
        k, v = (x[read[:length]] for x in dense)
        want = _attend(q[row], k, v, bias[row], scale)[0]
        # Queries and weights go in as F16, and exp2 is approximate.
        torch.testing.assert_close(got[row], want, rtol=2e-3, atol=2e-3)


def _attend(q, k, v, bias, scale):
    """FP64 output and LSE of one query [heads, 128] that is the last of the keys' positions."""
    k, v = (x.double().repeat_interleave(GROUP, dim=1) for x in (k, v))
    scores = torch.einsum("hd,nhd->hn", q.double(), k) * scale
    distance = len(k) - 1 - torch.arange(len(k), device=k.device)
    near = distance < REL_EXTENT
    scores[:, near] += bias[:, distance[near]].double()
    out = torch.einsum("hn,nhd->hd", scores.softmax(-1), v)
    return out, scores.logsumexp(-1)


def _reference_fa4(
    q,
    k_cache,
    v_cache,
    page_table,
    cache_seqlens,
    cu_seqlens_q,
    softmax_scale,
    rel_bias,
    **_,
):
    """FA4's paged causal prefill."""
    outs, lses = [], []
    for row, length in enumerate(cache_seqlens.tolist()):
        start, end = cu_seqlens_q[row : row + 2].tolist()
        read = page_table[row, : -(-length // PAGE)].long()
        k, v = (x[read].flatten(0, 1) for x in (k_cache, v_cache))
        for i in range(start, end):
            seen = length - (end - 1 - i)
            out, lse = _attend(q[i], k[:seen], v[:seen], rel_bias[i], softmax_scale)
            outs.append(out)
            lses.append(lse)
    return torch.stack(outs).float(), torch.stack(lses, 1).float()


FULL_LAYERS, WINDOW_LAYER = [5, 29], 0
TP_RANK, TP_SIZE = 1, 2


def _write_profile(path):
    """Rotations for two KV heads on each of two ranks. D is not E's inverse, unlike a trained
    one, so that neither can stand in for the other."""
    gen = torch.Generator().manual_seed(12)
    shape = mask_shape(TP_SIZE * KV_HEADS)

    def basis():
        return torch.linalg.qr(torch.randn(*shape, HEAD_DIM, generator=gen)).Q.clone()

    layers = {
        layer: dict(
            keep_count=keep_count,
            encoder=basis(),
            decoder=basis(),
            bias=torch.randn(shape, generator=gen) * 0.3,
        )
        for layer, keep_count in zip(FULL_LAYERS, (128, 320))
    }
    torch.save(dict(format=FORMAT, layers=layers), path)
    return layers


class _Server:
    """A FlashAttention backend over a hybrid pool with compressed full-attention rows."""

    def __init__(self, monkeypatch, tmp_path, kv_cache_format):
        fields = dict(kv_cache_format=kv_cache_format, kv_cache_dtype="mxfp8")
        self.profile = None
        if kv_cache_format == "attune":
            path = tmp_path / "profile.pt"
            self.profile = _write_profile(path)
            fields.update(
                kv_cache_mask_profile=str(path),
                kv_cache_mask_profile_sha256=hashlib.sha256(
                    path.read_bytes()
                ).hexdigest(),
            )
        else:
            fields.update(kv_cache_survivors=256)
        override = get_context().override_server_args(**fields)
        override.install()
        self.restore = override.restore
        if not GPU:
            sm90 = SimpleNamespace(is_sm90=True, is_sm120=False, device_sm=90)
            for name in (
                "sglang.srt.layers.attention.flashattention_backend.get_platform",
                "sglang.srt.mem_cache.memory_pool.get_platform",
                "sglang.srt.runtime_context.get_platform",
            ):
                monkeypatch.setattr(name, lambda: sm90)
            monkeypatch.setattr(fa_module, "get_device_capability", lambda *_: (9, 0))
            monkeypatch.setattr(
                fa_module, "_load_fa4_kernels", lambda _: (None, _reference_fa4, None)
            )
        slots = 1 + sum(-(-n // PAGE) for n in LENGTHS)
        with get_parallel().override(
            tp_rank=TP_RANK,
            tp_size=TP_SIZE,
            attn_tp_rank=TP_RANK,
            attn_tp_size=TP_SIZE,
            moe_tp_size=TP_SIZE,
        ):
            pool = SWAKVPool(
                size=slots * PAGE,
                size_swa=PAGE,
                page_size=PAGE,
                dtype=torch.float8_e4m3fn,
                head_num=KV_HEADS,
                head_dim=HEAD_DIM,
                swa_attention_layer_ids=[WINDOW_LAYER],
                full_attention_layer_ids=FULL_LAYERS,
                device=DEVICE,
                token_to_kv_pool_class=MHATokenToKVPoolMXFP8,
                full_kv_pool_class=partial(
                    full_kv_pool_class(),
                    layer_ids=FULL_LAYERS,
                    kv_heads=TP_SIZE * KV_HEADS,
                ),
            )
        self.pool = pool
        # No window layer runs here, so its slots only need a mapping.
        pool.register_mapping(
            torch.zeros((slots + 1) * PAGE, dtype=torch.int64, device=DEVICE)
        )
        width = max(LENGTHS) + PAGE
        self.table = torch.zeros(len(LENGTHS), width, dtype=torch.int32, device=DEVICE)
        pages = 1 + torch.randperm(slots - 1, device=DEVICE)
        owned = (pages[:, None] * PAGE + torch.arange(PAGE, device=DEVICE)).int()
        for row, mine in zip(self.table, owned.split([-(-n // PAGE) for n in LENGTHS])):
            row[: mine.numel()] = mine.flatten()
        req_pool = SimpleNamespace(
            row_width=width, req_to_token=self.table, size=len(LENGTHS)
        )
        runner = SimpleNamespace(
            sliding_window_size=None,
            model_config=SimpleNamespace(
                is_encoder_decoder=False,
                context_len=width,
                attention_arch=AttentionArch.MHA,
                is_local_attention_model=False,
                head_dim=HEAD_DIM,
                hf_text_config=SimpleNamespace(num_attention_heads=KV_HEADS * GROUP),
                get_num_kv_heads=lambda _: KV_HEADS,
            ),
            device=DEVICE,
            req_to_token_pool=req_pool,
            token_to_kv_pool=pool,
            kv_cache_dtype=torch.float8_e4m3fn,
            kv_cache_dtype_str="mxfp8",
            page_size=PAGE,
            is_draft_worker=False,
            runner_ids=RunnerIds(
                req_to_token=self.table,
                token_to_kv_pool_allocator=SimpleNamespace(hands_out_virtual_ids=False),
                token_to_kv_pool=pool,
                page_size=PAGE,
                device=DEVICE,
            ),
        )
        self.backend = fa_module.FlashAttentionBackend(runner, fa_impl_ver=4)

    def batch(self, mode, spans):
        """The tokens `spans[r]` of every request r, as one forward batch."""
        new = [b - a for a, b in spans]
        ends = [b for _, b in spans]
        starts = [a for a, _ in spans]

        def tensor(values):
            return torch.tensor(values, device=DEVICE)

        batch = ForwardBatch(
            forward_mode=mode,
            batch_size=len(spans),
            input_ids=torch.zeros(sum(new), device=DEVICE, dtype=torch.int64),
            req_pool_indices=torch.arange(len(spans), device=DEVICE),
            seq_lens=tensor(ends),
            seq_lens_cpu=torch.tensor(ends),
            seq_lens_sum=sum(ends),
            out_cache_loc=torch.cat(
                [self.table[r, a:b] for r, (a, b) in enumerate(spans)]
            ).long(),
            extend_num_tokens=sum(new),
            extend_prefix_lens_cpu=starts,
            extend_seq_lens_cpu=new,
            extend_seq_lens=tensor(new),
            extend_prefix_lens=tensor(starts),
            extend_start_loc=tensor(new).cumsum(0) - tensor(new),
        )
        self.backend.init_forward_metadata(batch)
        return batch

    def as_read(self, layer_id, k, v):
        """K and V as attention must see them: compressed, and back in the model's basis."""
        if get_model().kv_cache_format == "int4":
            return [_dense_int4(*_round_int4(x)) for x in (k, v)]
        if self.profile is None:
            return (_prune(x, 64)[0].double() for x in (k, v))
        mask = self.profile[layer_id]
        rank = slice(TP_RANK * KV_HEADS, (TP_RANK + 1) * KV_HEADS)
        out = []
        for part, x in enumerate((k, v)):
            encoder, decoder, bias = (
                mask[name][part, rank].to(DEVICE)
                for name in ("encoder", "decoder", "bias")
            )
            stored = _prune(x, mask["keep_count"] // 4, encoder.mT, bias.exp())[0]
            out.append(torch.einsum("nhd,hed->nhe", stored.double(), decoder.double()))
        return out


@pytest.mark.parametrize("kv_cache_format", ["mustafar", "attune", "int4"])
def test_backend_attends_to_compressed_rows(monkeypatch, tmp_path, kv_cache_format):
    """Prefill in two chunks, then one decode step, on each full-attention cache layer."""
    server = _Server(monkeypatch, tmp_path, kv_cache_format)
    try:
        for layer_id in FULL_LAYERS:
            _check_layer(server, layer_id)
    finally:
        server.restore()


def _check_layer(server, layer_id):
    heads, scale = KV_HEADS * GROUP, HEAD_DIM**-0.5
    layer = RadixAttention(
        heads,
        HEAD_DIM,
        scale,
        KV_HEADS,
        layer_id,
        out_dtype=torch.float32,
        num_splits=1,
        pack_gqa=False,
        strided_lse=True,
    )
    gen = torch.Generator().manual_seed(layer_id)
    k, v = (
        [_vectors(n, seed + r).clamp(-3, 3) for r, n in enumerate(LENGTHS)]
        for seed in (20, 40)
    )
    seen = [server.as_read(layer_id, *kv) for kv in zip(k, v)]
    seen = [tuple(kv) for kv in seen]
    # The last chunk of prefill is short: the reference is a loop over its queries.
    first = [(0, max(0, n - 9)) for n in LENGTHS]
    last = [(b, max(b, n - 1)) for (_, b), n in zip(first, LENGTHS)]
    step = [(n - 1, n) for n in LENGTHS]
    for mode, spans in (
        (None, first),
        (ForwardMode.EXTEND, last),
        (ForwardMode.DECODE, step),
    ):
        new_k, new_v = (
            torch.cat([x[r][a:b] for r, (a, b) in enumerate(spans)]) for x in (k, v)
        )
        if mode is None:
            loc = torch.cat([server.table[r, a:b] for r, (a, b) in enumerate(spans)])
            index = FULL_LAYERS.index(layer_id)
            server.pool.full_kv_pool.set_kv_buffer(
                layer, loc.long(), new_k, new_v, layer_id_override=index
            )
            continue
        rows = [(r, p) for r, (a, b) in enumerate(spans) for p in range(a, b)]
        q = torch.randn(len(rows), heads, HEAD_DIM, generator=gen).bfloat16().to(DEVICE)
        bias = torch.randn(len(rows), heads, REL_EXTENT, generator=gen)
        bias = bias.bfloat16().to(DEVICE)
        batch = server.batch(mode, spans)
        if mode == ForwardMode.DECODE:
            out = server.backend.forward_decode(
                q,
                new_k,
                new_v,
                layer,
                batch,
                rel_bias=bias,
                rel_bias_compact_decode=True,
                rel_bias_decode_epilogue=_combine,
            )
        else:
            out, lse = server.backend.forward_extend(
                q, new_k, new_v, layer, batch, rel_bias=bias, return_lse=True
            )
        for i, (request, position) in enumerate(rows):
            keys, values = (x[: position + 1] for x in seen[request])
            want, want_lse = _attend(q[i], keys, values, bias[i], scale)
            got = out[i].view(heads, HEAD_DIM).double()
            torch.testing.assert_close(got, want, rtol=2e-2, atol=1e-2)
            if mode == ForwardMode.EXTEND:
                torch.testing.assert_close(lse[i].double(), want_lse, rtol=0, atol=1e-2)


def _combine(o, m, l):
    """What combine_gate_sink does, without the gate and the sink."""
    assert o.is_contiguous()  # combine_gate_sink needs it
    weight = (m - m.amax(0)).exp()
    return (o * weight[..., None]).sum(0) / (l * weight).sum(0)[..., None]


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
