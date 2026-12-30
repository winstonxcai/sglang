"""Pruned cache rows against a plain-torch reference, and native attention over them.

Author: Winston Cai.
"""

from types import SimpleNamespace

import pytest
import torch

from sglang.kernels.ops.attention.dsv4.torch_quant import (
    ceil_pow2,
    fake_quant_compressed_kv,
)
from sglang.srt.runtime_context import get_context
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(
    est_time=120,
    stage="base-a",
    runner_config="1-gpu-small",
    disabled="needs an SM90 GPU; run by hand before a replay",
)

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")

KEEP_COUNTS = [64, 128, 192, 256, 384, 448]
ROTATED_KEEP_COUNTS = [64, 128, 192]
PATTERNS = ["finished", "random", "ties", "zeros", "wide"]
V4_PATTERNS = ["random", "ties", "zeros", "wide"]
C4_PAGE = 64
SCALE = 512**-0.5


def make_rows(n, pattern):
    generator = torch.Generator().manual_seed(7)
    x = torch.randn((n, 512), generator=generator).bfloat16()
    if pattern == "finished":  # what the V4.1 compressor hands to the store
        x = fake_quant_compressed_kv(x)
    elif pattern == "ties":
        x[:] = 1
        x[:, 448:] = -2
    elif pattern == "zeros":
        x.zero_()
        x[:, 5] = 1e-6
    elif pattern == "wide":
        exponent = torch.randint(-20, 12, (n, 512), generator=generator)
        x = (x * torch.exp2(exponent.float())).bfloat16()
    return x


def largest(x, keep, lower_wins):
    """Mask of the `keep` largest magnitudes; ties go to the lower or higher index."""
    magnitude = x.float().abs()
    if not lower_wins:
        magnitude = magnitude.flip(-1)
    order = magnitude.argsort(dim=-1, descending=True, stable=True)[:, :keep]
    mask = torch.zeros(x.shape, dtype=torch.bool).scatter_(-1, order, True)
    return mask if lower_wins else mask.flip(-1)


def pack(codes, mask, keep):
    weights = torch.tensor([128, 64, 32, 16, 8, 4, 2, 1])
    # Coordinate 0 is the top bit of a little-endian 64-bit word.
    bitmap = (mask.unflatten(-1, (8, 8, 8)) * weights).sum(-1).flip(-1)
    return torch.cat(
        (codes[mask].view(-1, keep), bitmap.flatten(-2).to(torch.uint8)), dim=-1
    )


def v41_reference(x, keep):
    """Packed codes and bitmaps, their scales, and the dense values they stand for."""
    tiles = x.float().unflatten(-1, (8, 64))
    scale = ceil_pow2(tiles.abs().amax(-1).clamp_min(1e-4) / 448)
    codes = (tiles / scale[..., None]).to(torch.float8_e4m3fn)
    mask = largest(x, keep, lower_wins=True)
    values = (codes.float() * scale[..., None]).flatten(-2).masked_fill(~mask, 0)
    rows = pack(codes.view(torch.uint8).flatten(-2), mask, keep)
    return rows, (torch.log2(scale) + 127).to(torch.uint8), values.bfloat16()


@pytest.mark.parametrize("pattern", PATTERNS)
@pytest.mark.parametrize("page_size", [128, 256])
@pytest.mark.parametrize("keep", KEEP_COUNTS)
def test_v41_store_and_expand(keep, page_size, pattern):
    from sglang.kernels.ops.attention.dsv4.remnant_rows import (
        expand_remnant_pages,
        expand_remnant_rows,
        store_remnant_rows,
    )

    layout = dict(page_size=page_size, keep_count=keep)
    x = make_rows(page_size + 3, pattern)
    slots = torch.randperm(2 * page_size - 1)[: len(x)] + page_size + 1
    slots[:2] = torch.tensor([0, -1])  # padding rows are not written
    rows, scales, values = v41_reference(x, keep)
    split = page_size * (keep + 64)
    expected = torch.zeros((3, page_size * (keep + 72)), dtype=torch.uint8)
    dense = torch.zeros((3 * page_size, 512), dtype=torch.bfloat16)
    for i, slot in enumerate(slots.tolist()):
        if slot > 0:
            page, row = divmod(slot, page_size)
            expected[page, row * (keep + 64) :][: keep + 64] = rows[i]
            expected[page, split + row * 8 :][:8] = scales[i]
            dense[slot] = values[i]

    cache = torch.zeros_like(expected, device="cuda")
    store_remnant_rows(x.cuda(), cache, slots.cuda(), **layout)
    assert torch.equal(cache.cpu(), expected)

    wanted = torch.cat((slots[2:], slots[5:40], torch.tensor([-1, 0])))
    out = torch.empty((len(wanted) - 2, 1, 512), dtype=torch.bfloat16, device="cuda")
    expand_remnant_rows(cache, wanted[:-2].cuda(), out, **layout)
    assert torch.equal(out[:, 0].cpu(), dense[wanted[:-2]])

    view, indices = expand_remnant_pages(cache, wanted.cuda().int()[None], **layout)
    assert view.shape[1:] == (page_size, 1, 584)
    assert indices.tolist() == [[*range(len(wanted) - 2), -1, len(wanted) - 1]]
    assert torch.equal(page_values(view, len(wanted) - 2), dense[wanted[:-2]])


def page_values(view, n):
    """The first `n` rows of V4 pages as BF16 values."""
    page_size = view.shape[1]
    pages = view.flatten(1).cpu()
    data = pages[:, : page_size * 576].reshape(-1, 576)[:n]
    scale = pages[:, page_size * 576 :].reshape(-1, 8)[:n, :7]
    head = data[:, :448].contiguous().view(torch.float8_e4m3fn).float()
    head *= torch.exp2(scale.float() - 127).repeat_interleave(64, dim=1)
    tail = data[:, 448:].contiguous().view(torch.bfloat16)
    return torch.cat((head.bfloat16(), tail), dim=1)


def v4_store(x, slots, plan_kind, keep, skipped=()):
    """Arguments of native's norm, rope and store step, and the pruned cache it fills."""
    from sglang.kernels.ops.attention.dsv4.compress import (
        CompressorDecodePlan,
        CompressorPrefillPlan,
    )
    from sglang.kernels.ops.attention.dsv4.remnant_rows import norm_store_remnant_rows

    # A row holds four tokens. Decode skips a step that ends none, prefill a -1.
    words = torch.zeros((len(x), 4), dtype=torch.int32)
    words[:, 0] = 4 * torch.randperm(len(x)) + 4
    skipped = list(skipped)
    if plan_kind == "decode":
        words[skipped, 0] += 1
        plan = CompressorDecodePlan(4, words.view(torch.uint8).cuda())
        out_loc = slots
    else:
        words[skipped, 0] = -1
        ragged_ids = torch.randperm(len(x))
        words[:, 1] = ragged_ids.int() | 3 << 16  # the high half is buffer_len
        plan = CompressorPrefillPlan(4, words.view(torch.uint8).cuda(), None)
        out_loc = torch.empty_like(slots)
        out_loc[ragged_ids] = slots
    angles = 4 * torch.arange(len(x))[:, None] / 10000 ** (torch.arange(32) / 32)
    freqs_cis = torch.polar(torch.ones_like(angles), angles)
    freqs_cis = freqs_cis.repeat_interleave(4, dim=0).cuda()
    native = dict(
        plan=plan,
        norm_weight=torch.linspace(0.5, 1.5, 512).cuda(),
        norm_eps=1e-6,
        freq_cis=freqs_cis,
        out_loc=out_loc.cuda(),
        page_size=C4_PAGE,
    )
    cache = torch.zeros((8, C4_PAGE * (keep + 72)), dtype=torch.uint8, device="cuda")
    positions = torch.zeros(8 * C4_PAGE, dtype=torch.int32, device="cuda")
    kwargs = {name: value for name, value in native.items() if name != "freq_cis"}
    norm_store_remnant_rows(
        x.cuda(), cache=cache, positions=positions, keep_count=keep, **kwargs
    )
    return native, cache, (torch.view_as_real(freqs_cis).flatten(-2), positions)


@pytest.mark.parametrize("pattern", V4_PATTERNS)
@pytest.mark.parametrize("plan_kind", ["prefill", "decode"])
@pytest.mark.parametrize("keep", KEEP_COUNTS)
def test_v4_rows_match_native_on_pruned_latents(keep, plan_kind, pattern):
    from sglang.kernels.ops.attention.dsv4.compress import compress_norm_rope_store
    from sglang.kernels.ops.attention.dsv4.dequant_k_cache import (
        dequantize_k_cache_paged,
    )
    from sglang.kernels.ops.attention.dsv4.kv_layout import KVLayout
    from sglang.kernels.ops.attention.dsv4.remnant_rows import (
        expand_remnant_pages,
        expand_remnant_rows,
    )

    x = make_rows(200, pattern).float()
    if pattern in ("random", "wide"):
        x *= 1 + torch.rand_like(x) * 2**-9  # neighbors that BF16 cannot tell apart
    slots = torch.randperm(8 * C4_PAGE - 1)[: len(x)] + 1
    slots[0] = 0  # a padding row is not written
    skipped = range(5, len(x), 7)
    native, cache, rope = v4_store(x, slots, plan_kind, keep, skipped)
    mask = largest(x, keep, lower_wins=False)

    stored = torch.ones(len(x), dtype=torch.bool)
    stored[[0, *skipped]] = False
    bitmaps = torch.zeros((8 * C4_PAGE, 64), dtype=torch.uint8)
    codes = torch.zeros(x.shape, dtype=torch.uint8)
    bitmaps[slots[stored]] = pack(codes, mask, keep)[stored, keep:]
    rows = cache[:, : C4_PAGE * (keep + 64)].reshape(-1, keep + 64).cpu()
    assert torch.equal(rows[:, keep:], bitmaps)

    # Native stores the same latents with the pruned coordinates set to zero.
    pages = torch.zeros((8, KVLayout.V4.page_bytes(C4_PAGE)), dtype=torch.uint8)
    pages = pages.cuda()
    compress_norm_rope_store(x.masked_fill(~mask, 0).cuda(), kvcache=pages, **native)
    wanted = torch.arange(1, 8 * C4_PAGE, device="cuda")
    out = torch.empty((len(wanted), 1, 512), dtype=torch.bfloat16, device="cuda")
    expected = torch.empty_like(out)
    dequantize_k_cache_paged(pages, wanted, C4_PAGE, out=expected, layout=KVLayout.V4)
    layout = dict(page_size=C4_PAGE, keep_count=keep, rope=rope)
    expand_remnant_rows(cache, wanted, out, **layout)
    out, expected = out[:, 0].cpu(), expected[:, 0].cpu()
    # The RMS sums may differ in their last bit, which moves few values by one FP8 step.
    head, native_head = out[:, :448], expected[:, :448]
    torch.testing.assert_close(head, native_head, rtol=1 / 8, atol=2**-12)
    assert head.eq(native_head).float().mean() > 0.999
    # Native keeps the rotated pairs in BF16; a pruned row rounds them to FP8 first.
    error = (out[:, 448:].float() - expected[:, 448:].float()).unflatten(-1, (32, 2))
    length = expected[:, 448:].float().unflatten(-1, (32, 2)).norm(dim=-1)
    assert (error.norm(dim=-1) <= 0.08 * length + 2**-12).all()

    view, _ = expand_remnant_pages(cache, wanted.int()[None], **layout)
    values = page_values(view, len(wanted))
    assert torch.equal(values[:, :448], out[:, :448])
    torch.testing.assert_close(values[:, 448:], out[:, 448:], rtol=2**-7, atol=1e-5)


def softmax_attention(q, values, indices, valid):
    kv = values[indices.clamp_min(0).long()].float()
    scores = torch.einsum("bhd,bkd->bhk", q.float(), kv) * SCALE
    scores.masked_fill_(~valid[:, None], -float("inf"))
    return torch.einsum("bhk,bkd->bhd", scores.softmax(-1), kv).bfloat16()


def random_reads():
    """64 main and up to 512 extra slots for each of 6 queries, all from 128 to 511."""
    main = torch.randint(128, 512, (6, 64), device="cuda", dtype=torch.int32)
    extra = torch.randint(128, 512, (6, 512), device="cuda", dtype=torch.int32)
    lengths = torch.tensor([0, 1, 64, 65, 511, 512], device="cuda", dtype=torch.int32)
    valid = torch.arange(512, device="cuda") < lengths[:, None]
    extra.masked_fill_(~valid, -1)
    valid = torch.cat((torch.ones_like(main, dtype=torch.bool), valid), dim=1)
    return main, extra, lengths, valid


def decode_attention(q, pages, indices, extra_pages, extra_indices, extra_lengths):
    from sgl_kernel.flash_mla import FlashMLASchedMeta, flash_mla_with_kvcache

    out, _ = flash_mla_with_kvcache(
        q=q[:, None],
        k_cache=pages,
        block_table=None,
        cache_seqlens=None,
        head_dim_v=512,
        tile_scheduler_metadata=FlashMLASchedMeta(),
        softmax_scale=SCALE,
        is_fp8_kvcache=True,
        indices=indices,
        topk_length=torch.full_like(extra_lengths, indices.shape[-1]),
        extra_k_cache=extra_pages,
        extra_indices_in_kvcache=extra_indices,
        extra_topk_length=extra_lengths,
    )
    return out[:, 0]


def prefill_attention(q, workspace, main, extra, extra_lengths, valid):
    from sgl_kernel.flash_mla import flash_mla_sparse_fwd

    indices = torch.cat((main, extra), dim=1).masked_fill(~valid, -1)
    # The kernel wants a multiple of 128 indices.
    indices = torch.nn.functional.pad(indices, (0, -indices.shape[1] % 128), value=-1)
    out, _, _ = flash_mla_sparse_fwd(
        q=q,
        kv=workspace,
        indices=indices[:, None],
        sm_scale=SCALE,
        d_v=512,
        topk_length=extra_lengths + main.shape[1],
    )
    return out


def filled_cache(model, keep):
    """A cache with slots 128 to 511 written, how to read it, and its dense values."""
    from sglang.kernels.ops.attention.dsv4.remnant_rows import (
        expand_remnant_rows,
        store_remnant_rows,
    )

    slots = torch.arange(128, 512)
    if model == "v4":
        x = make_rows(384, "random").float()
        _, cache, rope = v4_store(x, slots, "prefill", keep)
        layout = dict(page_size=C4_PAGE, keep_count=keep, rope=rope)
        values = torch.empty((512, 1, 512), dtype=torch.bfloat16, device="cuda")
        expand_remnant_rows(cache, torch.arange(512).cuda(), values, **layout)
        return cache, layout, values[:, 0]
    layout = dict(page_size=128, keep_count=keep)
    x = make_rows(384, "finished")
    cache = torch.zeros((4, 128 * (keep + 72)), dtype=torch.uint8, device="cuda")
    store_remnant_rows(x.cuda(), cache, slots.cuda(), **layout)
    values = torch.cat((torch.zeros(128, 512), v41_reference(x, keep)[2])).cuda()
    return cache, layout, values


@pytest.mark.parametrize("model", ["v4", "v41"])
@pytest.mark.parametrize("keep", KEEP_COUNTS)
def test_native_attention_reads_expanded_rows(keep, model):
    from sglang.kernels.ops.attention.dsv4.remnant_rows import (
        expand_remnant_pages,
        expand_remnant_rows,
    )

    cache, layout, values = filled_cache(model, keep)
    # The main cache holds expanded rows as well, so every value read is known.
    main, extra, lengths, valid = random_reads()
    q = torch.randn((6, 64, 512), device="cuda", dtype=torch.bfloat16)
    out = decode_attention(
        q,
        *expand_remnant_pages(cache, main[:, None], **layout),
        *expand_remnant_pages(cache, extra[:, None], **layout),
        lengths,
    )
    expected = softmax_attention(q, values, torch.cat((main, extra), dim=1), valid)
    torch.testing.assert_close(out, expected, atol=0.02, rtol=0.02)

    slots = torch.arange(128, 512, device="cuda")
    workspace = torch.empty((384, 1, 512), device="cuda", dtype=torch.bfloat16)
    expand_remnant_rows(cache, slots, workspace, **layout)
    # Prefill indexes the workspace, whose rows start at slot 128.
    out = prefill_attention(q, workspace, main - 128, extra - 128, lengths, valid)
    torch.testing.assert_close(out, expected, atol=0.02, rtol=0.02)


def rotation():
    """A stand-in for one trained layer: E, D and the score bias."""
    generator = torch.Generator().manual_seed(11)
    square = torch.randn((448, 448), generator=generator, dtype=torch.float64)
    decoder = torch.linalg.qr(square)[0].float().contiguous()
    encoder = decoder.T + 0.02 * torch.randn((448, 448), generator=generator)
    return encoder, decoder, 0.5 * torch.randn(512, generator=generator)


def rotate(x, matrix):
    """The 448 non-RoPE values times `matrix`."""
    return torch.cat((x[..., :448] @ matrix, x[..., 448:]), dim=-1)


def quantize(x):
    """The V4 store's E4M3 rounding, with one scale per 64 coordinates."""
    tiles = x.unflatten(-1, (-1, 64))
    scale = ceil_pow2(tiles.abs().amax(-1, keepdim=True).clamp_min(1e-4) / 448)
    return ((tiles / scale).to(torch.float8_e4m3fn).float() * scale).flatten(-2)


def rotated_store(x, slots, plan_kind, keep, trained, skipped=()):
    """The plan and cache of `x` stored under `trained`: E, the norm weight and the bias."""
    from sglang.kernels.ops.attention.dsv4.rotated_rows import (
        store_rotated_rows,
        write_encoder,
    )

    encoder, weight, bias = trained
    native, cache, rope = v4_store(x, slots, plan_kind, keep, skipped)
    cache.zero_()
    rope[1].zero_()
    store_rotated_rows(
        x.cuda(),
        native["plan"],
        cache,
        rope[1],
        encoder=write_encoder(encoder.cuda(), weight.cuda()),
        selection=bias.exp().cuda(),
        norm_eps=native["norm_eps"],
        out_loc=native["out_loc"],
        page_size=C4_PAGE,
        keep_count=keep,
    )
    return native["plan"], cache, rope


@pytest.mark.parametrize("pattern", ["random", "wide", "ties"])
# The row counts reach every number of rows that one cluster writes in decode.
@pytest.mark.parametrize(
    "plan_kind,n",
    [("prefill", 200), *(("decode", n) for n in (3, 12, 24, 50, 200))],
)
@pytest.mark.parametrize("keep", ROTATED_KEEP_COUNTS)
def test_rotated_rows_match_reference(keep, plan_kind, n, pattern):
    x = make_rows(n, pattern).float()
    encoder, _, bias = rotation()
    weight = torch.linspace(0.5, 1.5, 512)
    if pattern == "ties":  # only an identity layer leaves equal magnitudes equal
        encoder, weight, bias = torch.eye(448), torch.ones(512), torch.zeros(512)
    slots = torch.randperm(8 * C4_PAGE - 1)[:n] + 1
    slots[0] = 0  # a padding row is not written
    skipped = list(range(2, n, 7))
    plan, cache, (_, positions) = rotated_store(
        x, slots, plan_kind, keep, (encoder, weight, bias), skipped
    )

    x = x.double()
    normed = x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-6)
    features = rotate(normed * weight, encoder.double().T)
    mask = largest((features * bias.double().exp()).float(), keep, lower_wins=True)
    kept = features.masked_fill(~mask, 0)
    gain = features.norm(dim=-1, keepdim=True) / kept.norm(dim=-1, keepdim=True)
    stored = torch.ones(n, dtype=torch.bool)
    stored[[0, *skipped]] = False
    expected = torch.zeros((8 * C4_PAGE, 512))
    # This store rounds to BF16 before FP8; the window store does not.
    expected[slots[stored]] = quantize((kept * gain).bfloat16().float())[stored]
    bitmaps = torch.zeros((8 * C4_PAGE, 64), dtype=torch.uint8)
    codes = torch.zeros(x.shape, dtype=torch.uint8)
    bitmaps[slots[stored]] = pack(codes, mask, keep)[stored, keep:]
    seq_len = plan[1].view(torch.int32)[:, 0].cpu()
    wanted = torch.zeros(8 * C4_PAGE, dtype=torch.int32)
    wanted[slots[stored]] = seq_len[stored] - 4
    assert torch.equal(positions.cpu(), wanted)

    values, stored_bitmaps = unrotated_values(cache, keep)
    same = stored_bitmaps.eq(bitmaps).all(-1)
    # Sums in another order may swap two scores that agree to about six digits.
    assert (~same).sum() <= 1 + n // 100
    assert same[expected.eq(0).all(-1)].all()  # slots that no row was stored in
    # A value on a rounding boundary may land one E4M3 step away.
    torch.testing.assert_close(values[same], expected[same], rtol=0.13, atol=2**-8)
    assert values[same].eq(expected[same]).float().mean() > 0.999


@pytest.mark.parametrize("pattern", ["finished", "zeros"])
@pytest.mark.parametrize("n", [1, 64, 1000])
@pytest.mark.parametrize("keep", ROTATED_KEEP_COUNTS)
def test_v41_rotated_rows_match_reference(keep, n, pattern):
    """Rows that already carry their norm and RoPE, at the slots given."""
    from sglang.kernels.ops.attention.dsv4.remnant_rows import expand_remnant_rows
    from sglang.kernels.ops.attention.dsv4.rotated_rows import (
        store_rotated_finished_rows,
        write_encoder,
    )

    page_size = 128
    x = make_rows(n, pattern)
    encoder, _, bias = rotation()
    slots = torch.randperm(8 * page_size - 1)[:n] + 1
    slots[2:4] = torch.tensor([0, -1])[: max(n - 2, 0)]  # padding is not written
    cache = torch.zeros((8, page_size * (keep + 72)), dtype=torch.uint8, device="cuda")
    layout = dict(page_size=page_size, keep_count=keep)
    store_rotated_finished_rows(
        x.cuda(),
        cache,
        slots.int().cuda(),
        encoder=write_encoder(encoder, torch.ones(512)).cuda(),
        selection=bias.exp().cuda(),
        **layout,
    )

    features = rotate(x.double(), encoder.double().T)
    mask = largest((features * bias.double().exp()).float(), keep, lower_wins=True)
    kept = features.masked_fill(~mask, 0)
    # The floor matters here: a "zeros" row holds about 1e-12 of energy.
    energy, left = (v.square().sum(-1, keepdim=True) + 1e-12 for v in (features, kept))
    gain = (energy / left).sqrt()
    written = slots > 0
    expected = torch.zeros((8 * page_size, 512))
    expected[slots[written]] = quantize((kept * gain).bfloat16().float())[written]
    out = torch.empty((8 * page_size, 1, 512), dtype=torch.bfloat16, device="cuda")
    expand_remnant_rows(cache, torch.arange(len(out)).cuda(), out, **layout)
    values = out[:, 0].float().cpu()
    same = values.ne(0).eq(expected.ne(0)).all(-1)
    # As above: two scores may swap, and a value may land one E4M3 step away.
    assert (~same).sum() <= 1 + n // 100
    assert same[expected.eq(0).all(-1)].all()
    torch.testing.assert_close(values[same], expected[same], rtol=0.13, atol=2**-8)
    assert values[same].eq(expected[same]).float().mean() > 0.999


def unrotated_values(cache, keep):
    """The dense values of a cache's rows before RoPE, and their bitmap bytes."""
    from sglang.kernels.ops.attention.dsv4.remnant_rows import expand_remnant_rows

    slots = torch.arange(8 * C4_PAGE, device="cuda")
    out = torch.empty((len(slots), 1, 512), dtype=torch.bfloat16, device="cuda")
    expand_remnant_rows(cache, slots, out, page_size=C4_PAGE, keep_count=keep)
    rows = cache[:, : C4_PAGE * (keep + 64)].reshape(-1, keep + 64)
    return out[:, 0].float().cpu(), rows[:, keep:].cpu()


def window_inputs(n):
    """Arguments of native's window store. `kv` is a slice, as the model passes it."""
    generator = torch.Generator().manual_seed(13)
    angles = torch.arange(3 * n + 12)[:, None] / 10000 ** (torch.arange(32) / 32)
    return dict(
        kv=torch.randn((n, 640), generator=generator).bfloat16().cuda()[:, 128:],
        kv_weight=torch.linspace(0.5, 1.5, 512).bfloat16().cuda(),
        eps=1e-6,
        freqs_cis=torch.polar(torch.ones_like(angles), angles).cuda(),
        positions=3 * torch.arange(n, device="cuda", dtype=torch.int32) + 11,
        page_size=C4_PAGE,
    )


def page_view(pages):
    """V4 pages as the attention kernel takes them."""
    return pages[:, : C4_PAGE * 584].view(-1, C4_PAGE, 1, 584)


def window_pages(n):
    from sglang.kernels.ops.attention.dsv4.kv_layout import KVLayout

    shape = (-(-n // C4_PAGE), KVLayout.V4.page_bytes(C4_PAGE))
    return torch.zeros(shape, dtype=torch.uint8, device="cuda")


# One, several and sixteen rows a cluster, then the GEMM path.
@pytest.mark.parametrize("n", [1, 5, 40, 128, 129, 1000])
def test_rotated_window_rows_match_reference(n):
    from sglang.kernels.ops.attention.dsv4.rotated_rows import store_rotated_window

    decoder = rotation()[1]
    inputs = window_inputs(n)
    source = inputs["kv"].clone()
    slots = torch.randperm(n + 60)[:n].int()
    slots[3::7] = -1  # a token outside the window is not written
    pages = window_pages(n + 60 + 2 * C4_PAGE)  # with a guard page on each side
    store_rotated_window(
        **inputs, out_loc=slots.cuda(), kvcache=pages[1:-1], decoder=decoder.cuda()
    )
    assert torch.equal(inputs["kv"], source)
    assert not pages[0].any() and not pages[-1].any()

    x = source.double().cpu()
    normed = x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-6)
    normed = (normed * inputs["kv_weight"].cpu().double()).bfloat16().double()
    tail = torch.view_as_complex(normed[:, 448:].unflatten(-1, (32, 2)).contiguous())
    tail = tail * inputs["freqs_cis"].cpu()[inputs["positions"].cpu().long()]
    head = quantize((normed[:, :448] @ decoder.double()).float())
    values = page_values(page_view(pages[1:-1]), (len(pages) - 2) * C4_PAGE).float()
    written = slots >= 0
    actual = values[slots[written].long()]
    # E4M3 rounding is coarse: a value on a boundary may land one step away.
    torch.testing.assert_close(actual[:, :448], head[written], rtol=0.13, atol=2**-8)
    # The GEMM path multiplies BF16 rows in FP32; one launch sums in another order.
    assert actual[:, :448].eq(head[written]).float().mean() > 0.99
    expected = torch.view_as_real(tail).flatten(-2).float()[written]
    torch.testing.assert_close(actual[:, 448:], expected, rtol=2**-6, atol=2**-5)
    values[slots[written].long()] = 0
    assert not values.any()


@pytest.mark.parametrize("keep", ROTATED_KEEP_COUNTS)
def test_native_attention_reads_rotated_rows(keep):
    """Folded queries over both rotated caches give what native's own window rows give."""
    from sglang.kernels.ops.attention.dsv4 import fused_k_norm_rope_flashmla
    from sglang.kernels.ops.attention.dsv4.remnant_rows import (
        expand_remnant_pages,
        expand_remnant_rows,
    )
    from sglang.kernels.ops.attention.dsv4.rotated_rows import store_rotated_window

    encoder, decoder, bias = rotation()
    decoder = decoder.cuda()
    x = make_rows(384, "random").float()
    slots = torch.arange(128, 512)
    trained = encoder, torch.linspace(0.5, 1.5, 512), bias
    _, cache, rope = rotated_store(x, slots, "prefill", keep, trained)
    layout = dict(page_size=C4_PAGE, keep_count=keep, rope=rope)
    rows = torch.empty((384, 1, 512), dtype=torch.bfloat16, device="cuda")
    expand_remnant_rows(cache, slots.cuda(), rows, **layout)

    inputs = window_inputs(512)
    locations = torch.arange(512, device="cuda", dtype=torch.int32)
    native, rotated = window_pages(512), window_pages(512)
    fused_k_norm_rope_flashmla(**inputs, out_loc=locations, kvcache=native)
    store_rotated_window(**inputs, out_loc=locations, kvcache=rotated, decoder=decoder)
    window = page_values(page_view(rotated), 512).cuda()

    # In the model's basis, values 0 to 511 are window rows and the rest pruned rows.
    window_rows = rotate(window.float(), decoder.T)
    pruned_rows = rotate(rows[:, 0].float(), decoder.T)
    main, extra, lengths, valid = random_reads()
    indices = torch.cat((main, extra + 384), dim=1)
    q = torch.randn((6, 64, 512), device="cuda", dtype=torch.bfloat16)
    folded = rotate(q.float(), decoder).bfloat16()
    expected = softmax_attention(
        q, torch.cat((window_rows, pruned_rows)), indices, valid
    ).float()
    native_rows = page_values(page_view(native), 512).cuda().float()
    reference = softmax_attention(
        q, torch.cat((native_rows, pruned_rows)), indices, valid
    ).float()

    def check(out):
        out = rotate(out.float(), decoder.T)
        torch.testing.assert_close(out, expected, atol=0.02, rtol=0.02)
        # Native rounds window rows to FP8 in another basis, so only the size of the
        # whole error is bounded: a few percent, the rounding error of E4M3.
        assert (out - reference).norm() <= 0.05 * reference.norm()

    extra_view = expand_remnant_pages(cache, extra[:, None], **layout)
    check(
        decode_attention(
            folded, page_view(rotated), main[:, None], *extra_view, lengths
        )
    )
    workspace = torch.cat((window[:, None], rows))
    check(prefill_attention(folded, workspace, main, extra + 384, lengths, valid))


def glm_cache(keep, n=513):
    """Stored rows, the dense FP8 rows they stand for and the returned latents."""
    from sglang.srt.remnant.glm import normalize_and_store

    raw = make_rows(n, "random")
    raw[0], raw[1] = 0, 1
    raw[2, ::2] = 0
    weight = torch.linspace(0.5, 1.5, 512).bfloat16()
    norm = SimpleNamespace(weight=weight.cuda(), variance_epsilon=1e-5)
    cache = torch.zeros((n + 257, 1, keep + 64), dtype=torch.uint8, device="cuda")
    cache = cache.view(torch.float8_e4m3fn)
    pool = SimpleNamespace(get_key_buffer=lambda layer_id: cache)
    slots = torch.arange(256, 256 + n, device="cuda")
    normalized = normalize_and_store(pool, 0, raw.cuda(), norm, slots)

    mask = largest(raw, keep, lower_wins=False)
    kept = raw.float().masked_fill(~mask, 0)
    rms = torch.rsqrt(kept.square().mean(-1, keepdim=True) + 1e-5)
    expected = (kept * rms * weight.float()).bfloat16()
    torch.testing.assert_close(normalized.cpu(), expected, rtol=2**-6, atol=0)
    codes = normalized.to(torch.float8_e4m3fn).view(torch.uint8).cpu()
    stored = torch.zeros((n + 257, keep + 64), dtype=torch.uint8)
    stored[256 : 256 + n] = pack(codes, mask, keep)
    assert torch.equal(cache.view(torch.uint8)[:, 0].cpu(), stored)
    before = cache.clone()
    normalize_and_store(pool, 0, raw[4:6].cuda(), norm, torch.tensor([0, -1]).cuda())
    assert torch.equal(cache.view(torch.uint8), before.view(torch.uint8))

    dense = torch.zeros((n + 257, 1, 512), dtype=torch.uint8)
    dense[256 : 256 + n, 0] = codes.masked_fill(~mask, 0)
    return cache, dense.cuda().view(torch.float8_e4m3fn)


@pytest.mark.parametrize("n", [1, 64, 1000])
@pytest.mark.parametrize("keep", ROTATED_KEEP_COUNTS)
def test_glm_rotated_rows_match_reference(keep, n):
    from sglang.srt.remnant import glm
    from sglang.srt.remnant.rotation import LayerMask, finished_row_writer

    generator = torch.Generator().manual_seed(11)
    square = torch.randn((512, 512), generator=generator, dtype=torch.float64)
    decoder = torch.linalg.qr(square)[0].float().contiguous()
    encoder = decoder.T + 0.02 * torch.randn((512, 512), generator=generator)
    mask = LayerMask(
        keep, encoder, decoder, 0.5 * torch.randn(512, generator=generator)
    )
    x = make_rows(n, "random")
    if n > 4:
        x[0] = 0
    norm = torch.nn.Identity()  # stands in for RMSNorm: only the store is under test
    norm.rotation = finished_row_writer(mask, torch.device("cuda"))
    cache = torch.zeros((n + 257, 1, keep + 64), dtype=torch.uint8, device="cuda")
    cache = cache.view(torch.float8_e4m3fn)
    pool = SimpleNamespace(get_key_buffer=lambda layer_id: cache)
    slots = torch.arange(256, 256 + n)
    slots[2:4] = torch.tensor([0, -1])[: max(n - 2, 0)]  # padding is not written
    out = glm.normalize_and_store(pool, 0, x.cuda(), norm, slots.cuda()).cpu()

    features = x.double() @ encoder.double().T
    scores = (features * mask.bias.double().exp()).float()
    kept = largest(scores, keep, lower_wins=True)
    pruned = features.masked_fill(~kept, 0)
    gain = (features.norm(dim=-1) + 1e-12) / (pruned.norm(dim=-1) + 1e-12)
    expected = (pruned * gain[:, None]).bfloat16()
    same = out.ne(0).eq(expected.ne(0)).all(-1)
    # The GEMM rounds differently here, so two nearly equal scores may swap.
    assert (~same).sum() <= 1 + n // 100
    torch.testing.assert_close(out[same], expected[same], rtol=0.01, atol=1e-3)
    # The stored bytes are the returned rows, whichever scores won.
    chosen = out.ne(0)
    if n > 4:
        chosen[0] = kept[0]
    full = chosen.sum(-1) == keep
    assert full.sum() >= n - 1 - n // 100
    codes = out.to(torch.float8_e4m3fn).view(torch.uint8)
    written = (slots > 0) & full
    stored = cache.view(torch.uint8)[:, 0].cpu()
    packed = pack(codes[written], chosen[written], keep)
    assert torch.equal(stored[slots[written]], packed)
    assert not stored[:256].any()


@pytest.mark.parametrize("splits", [None, 1, 5, 66])
@pytest.mark.parametrize("batch", [1, 24, 128])
@pytest.mark.parametrize("heads", [16, 64])
@pytest.mark.parametrize("keep", KEEP_COUNTS)
def test_glm_attention_matches_exact_arithmetic(keep, heads, batch, splits):
    from sglang.kernels.ops.attention.dsa.remnant import pruned_attention
    from sglang.kernels.ops.attention.dsa.tilelang_kernel import tilelang_sparse_fwd

    with get_context().override_server_args(device="cuda"):
        cache, dense = glm_cache(keep)
        cache.view(torch.uint8)[0] = 0x7F  # NaN: a masked index must not read slot 0
        indices = torch.randint(256, 769, (batch, 1, 2112), device="cuda").int()
        indices[:, :, 2050:] = -1
        indices[0, :, :1000] = -1
        if batch > 1:
            indices[1] = -1
        q = torch.randn((batch, heads, 512), device="cuda", dtype=torch.bfloat16)
        q *= torch.logspace(-2, 2, batch * heads, device="cuda").view(batch, heads, 1)
        if splits is None:
            out = tilelang_sparse_fwd(q, cache, indices, SCALE, pruned=True)
        else:
            out = pruned_attention(q, cache, indices[:, 0], SCALE, splits=splits)
        values = dense[:, 0].float()
        for i in range(batch):
            rows = values[indices[i, 0][indices[i, 0] >= 0].long()]
            weights = (q[i].float() @ rows.T * SCALE).softmax(-1)
            # The queries keep FP16's 11 bits, and the output BF16's 8.
            torch.testing.assert_close(
                out[i].float(), weights @ rows, rtol=2**-7, atol=2e-3
            )


@pytest.mark.parametrize("keep", KEEP_COUNTS)
def test_glm_attention_of_other_head_counts_matches_native(keep):
    from sglang.kernels.ops.attention.dsa.tilelang_kernel import tilelang_sparse_fwd

    with get_context().override_server_args(device="cuda"):
        cache, dense = glm_cache(keep)
        indices = torch.randint(256, 769, (24, 1, 2112), device="cuda").int()
        indices[:, :, 2050:] = -1
        q = torch.randn((24, 8, 512), device="cuda", dtype=torch.bfloat16)
        torch.testing.assert_close(
            tilelang_sparse_fwd(q, cache, indices, SCALE, pruned=True),
            tilelang_sparse_fwd(q, dense, indices, SCALE),
            rtol=0,
            atol=0,
        )
