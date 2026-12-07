"""Production fused-store bytes, plan routing and live graph inputs.

Author: Winston Cai.
"""

import pytest
import torch

from sglang.benchmark.remnant.cases import store_cases
from sglang.kernels.ops.attention.dsv4.compress import (
    CompressorDecodePlan,
    CompressorPrefillPlan,
)
from sgl_kernel.flash_mla import remnant_store_c4
from sglang.srt.layers.attention.dsv4.compressor_v2 import _store_rotation_mask_rows
from sglang.srt.remnant import fold
from sglang.srt.remnant.bitmap import bitmap_to_mask
from sglang.srt.remnant.reference import (
    pack_rows_ref,
    rotation_features,
    rotation_pack_rows_ref,
    unpack_rows_ref,
)
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(
    est_time=0,
    stage="base-a",
    runner_config="1-gpu-small",
    disabled="Requires the independently pinned SGLang/FlashMLA build; qualified by scripts/modal/kernels.py",
)

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def plan_and_locations(rows, phase, layout, device):
    words = torch.zeros((rows, 4), dtype=torch.int32, device=device)
    words[:, 0] = 4
    words[:, 1] = torch.arange(rows, device=device)
    locations = torch.arange(rows, device=device, dtype=torch.int32)
    if layout == "shuffled":
        locations = locations.flip(0)
    if layout in ("staggered", "no_boundary"):
        words[:, 0] = 5
        if layout == "staggered":
            words[::4, 0] = 4
    if layout in ("padded", "all_invalid"):
        words[:: 4 if layout == "padded" else 1, 0] = -1
        words[words[:, 0] < 0, 1] = 65535
    if layout == "invalid_dest":
        locations[::4] = -1
    blob = words.view(torch.uint8)
    if phase == "decode":
        plan = CompressorDecodePlan(4, blob)
    else:
        # Deliberately unrelated WritePlan catches plan[2] regressions.
        plan = CompressorPrefillPlan(
            4, blob, torch.zeros((1, 8), device=device, dtype=torch.uint8)
        )
    return plan, locations


def sentinel(rows, device, count):
    return (
        torch.full((1, rows + 7, count), 165, dtype=torch.uint8, device=device),
        torch.full(
            (1, rows + 7, 8), 0x123456789ABCDEF, dtype=torch.uint64, device=device
        ),
        torch.full((1, rows + 7, 8), 165, dtype=torch.uint8, device=device),
    )


def store(x, w, eps, plan, loc, actual):
    remnant_store_c4(x, w, eps, plan[1].view(torch.int32), loc, plan.is_decode, actual)


def destinations(plan, loc, slots):
    """Which rows the plan writes, and the slot of each row."""
    words = plan[1].view(torch.int32)
    if plan.is_decode:
        valid = (words[:, 0] >= 0) & (words[:, 0] % 4 == 0)
        dest = loc.long()
    else:
        offsets = words[:, 1].long() & 65535
        valid = (words[:, 0] >= 0) & (offsets < loc.numel())
        dest = loc[offsets.clamp(max=loc.numel() - 1)].long()
    return valid & (dest >= 0) & (dest < slots), dest


def reference(x, weight, eps, plan, loc, expected):
    count = expected[0].size(-1)
    mask = torch.ones_like(x, dtype=torch.bool)
    discarded = torch.argsort(x.abs(), stable=True)[:, : 512 - count]
    mask.scatter_(1, discarded, False)
    rows = pack_rows_ref(x, mask, weight, eps, keep_count=count)
    valid, dest = destinations(plan, loc, expected[0].size(1))
    for out, source in zip(expected, rows):
        # GPU advanced indexing supports byte views for all three planes.
        out.view(torch.uint8)[0, dest[valid]] = source.view(torch.uint8)[valid]


def fixture(name):
    torch.manual_seed(20261010)
    rows = 8192 if name.startswith("large") else 257
    x = torch.randn((rows, 512), device="cuda", dtype=torch.float32)
    if name == "natural_zeros":
        x[:, ::3] = 0
    if name == "cutoff_ties":
        x.fill_(1)
        x[:, :128] = 0
    if name == "signed_zero":
        x.zero_()
        x[:, ::2] = -0.0
    if name in ("quantized_ties", "large_ties"):
        x = torch.randint(-4, 5, x.shape, device="cuda").float()
    if name == "nearby_fp32":
        x = (
            (1 + torch.arange(512, device="cuda", dtype=torch.float32) * 2**-20)[None]
            .expand(rows, -1)
            .contiguous()
        )
        x[:, 1::2] *= -1
    if name == "finite_extremes":
        bits = torch.randint(0, 0x7F800000, x.shape, device="cuda", dtype=torch.int32)
        bits[:, 1::2] |= -2147483648
        x = bits.view(torch.float32)
    return x


def assert_bytes(x, phase, layout, count=256, eps=1e-6):
    rows = len(x)
    plan, loc = plan_and_locations(rows, phase, layout, x.device)
    weight = torch.linspace(0.5, 1.5, 512, device=x.device, dtype=torch.float32)
    expected, actual = sentinel(rows, x.device, count), sentinel(rows, x.device, count)
    reference(x, weight, eps, plan, loc, expected)
    store(x, weight, eps, plan, loc, actual)
    for a, b in zip(actual, expected):
        assert torch.equal(a.view(torch.uint8), b.view(torch.uint8))


@pytest.mark.parametrize(
    "name",
    [
        "normal",
        "natural_zeros",
        "cutoff_ties",
        "signed_zero",
        "quantized_ties",
        "nearby_fp32",
        "large_normal",
        "large_ties",
        "finite_extremes",
    ],
)
@pytest.mark.parametrize(
    "phase,layout",
    [("decode", "all_valid"), ("decode", "staggered"), ("prefill", "padded")],
)
@pytest.mark.parametrize("count", [64, 256, 448])
def test_adversarial_masks_and_bytes(name, phase, layout, count):
    assert_bytes(fixture(name), phase, layout, count)


COVERAGE = [(c.phase, c.rows, c.layout) for c in store_cases()]


@pytest.mark.parametrize("phase,rows,layout", COVERAGE)
def test_shared_coverage(phase, rows, layout):
    assert_bytes(torch.randn((rows, 512), device="cuda"), phase, layout)


@pytest.mark.parametrize("phase", ["decode", "prefill"])
def test_graph_replay_with_changed_inputs_and_plans(phase):
    x = torch.randn((32, 512), device="cuda")
    w = torch.ones(512, device="cuda")
    plan, loc = plan_and_locations(32, phase, "all_valid", x.device)
    actual, expected = sentinel(32, x.device, 256), sentinel(32, x.device, 256)
    store(x, w, 1e-5, plan, loc, actual)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        store(x, w, 1e-5, plan, loc, actual)
    for iteration in range(2):
        x.normal_()
        loc.copy_(
            torch.arange(32, device=x.device, dtype=loc.dtype).roll(iteration + 1)
        )
        words = plan[1].view(torch.int32)
        words[:, 0] = 5 if phase == "decode" else -1
        words[iteration::2, 0] = 4
        for a, b in zip(actual, expected):
            a.copy_(b)
        graph.replay()
        reference(x, w, 1e-5, plan, loc, expected)
        torch.cuda.synchronize()
        for a, b in zip(actual, expected):
            assert torch.equal(a.view(torch.uint8), b.view(torch.uint8))


@pytest.mark.parametrize(
    "heads,batch,length", [(64, 8, 512), (128, 16, 512), (128, 16, 317)]
)
def test_nonuniform_fp32_weights_preserve_production_pair_rounding(
    heads, batch, length
):
    from sglang.benchmark.remnant.cases import SEED, DecodeCase, case_seed

    generator = torch.Generator(device="cuda").manual_seed(
        case_seed(DecodeCase(heads, batch, length), SEED)
    )
    rows = batch * 512
    x = torch.randn(
        (rows, 512), device="cuda", dtype=torch.float32, generator=generator
    )
    weight = torch.linspace(0.5, 1.5, 512, device="cuda", dtype=torch.float32)
    plan, locations = plan_and_locations(rows, "prefill", "all_valid", x.device)
    locations = locations.to(torch.int64)
    actual, expected = sentinel(rows, x.device, 256), sentinel(rows, x.device, 256)
    store(x, weight, 1e-6, plan, locations, actual)
    reference(x, weight, 1e-6, plan, locations, expected)
    for a, b in zip(actual, expected):
        assert torch.equal(a.view(torch.uint8), b.view(torch.uint8))


def rotation_mask(identity=False):
    """(encoder, score bias, norm weight) of one layer; identity makes features the normed row."""
    if identity:
        return (
            torch.eye(448, device="cuda"),
            torch.zeros(512, device="cuda"),
            torch.ones(512, device="cuda"),
        )
    generator = torch.Generator().manual_seed(20261208)
    decoder = torch.linalg.qr(
        torch.randn(448, 448, generator=generator, dtype=torch.float64)
    )[0]
    encoder = decoder.T.float() + 0.02 * torch.randn(448, 448, generator=generator)
    bias = 0.5 * torch.randn(512, generator=generator)
    return encoder.cuda(), bias.cuda(), torch.linspace(0.5, 1.5, 512, device="cuda")


def slot_rows(planes, slots):
    """The planes' rows at the given slots, with bitmaps as int64 words."""
    values, bitmap, scales = planes
    return values[0, slots], bitmap.view(torch.int64)[0, slots], scales[0, slots]


def rotation_store(x, mask, plan, loc, actual, eps=1e-6):
    encoder, bias, weight = mask
    _store_rotation_mask_rows(
        latent=x,
        eps=eps,
        plan=plan,
        out_loc=loc,
        encoder=fold.write_encoder(encoder=encoder, norm_weight=weight),
        selection=bias.exp(),
        buffers=actual,
    )


def rotation_rows(x, mask, plan, loc, count):
    """(stored rows, reference rows, written row mask), rows in plan order."""
    encoder, bias, weight = mask
    actual, clean = sentinel(len(x), x.device, count), sentinel(len(x), x.device, count)
    rotation_store(x, mask, plan, loc, actual)
    valid, dest = destinations(plan, loc, actual[0].size(1))
    skipped = torch.ones(actual[0].size(1), dtype=torch.bool, device=x.device)
    skipped[dest[valid]] = False
    for a, b in zip(slot_rows(actual, skipped), slot_rows(clean, skipped)):
        assert torch.equal(a, b), "a slot no row maps to was written"
    rows = rotation_pack_rows_ref(x, weight, 1e-6, encoder, bias, keep_count=count)
    expected = (rows[0][valid], rows[1].view(torch.int64)[valid], rows[2][valid])
    return slot_rows(actual, dest[valid]), expected, valid


def assert_stored_values_match(written, expected):
    """Rows with the reference's coordinates hold the reference's values."""
    same = (written[1] == expected[1]).all(-1)
    a = unpack_rows_ref(*(plane[same] for plane in written)).float()
    b = unpack_rows_ref(*(plane[same] for plane in expected)).float()
    # A feature that differs in its last FP32 bits can round to the next BF16
    # value, and then to the next E4M3 code or, at a tile's peak, the next scale.
    assert float((a == b).float().mean()) > 0.9999
    torch.testing.assert_close(a, b, rtol=0.13, atol=1e-2)


@pytest.mark.parametrize("count", [64, 128, 192])
@pytest.mark.parametrize(
    "phase,layout",
    [
        ("decode", "all_valid"),
        ("decode", "staggered"),
        ("prefill", "padded"),
        ("prefill", "invalid_dest"),
    ],
)
def test_rotation_mask_rows_match_the_reference(count, phase, layout):
    """Decode multiplies by the encoder in the kernel; prefill hands it one GEMM's features."""
    torch.manual_seed(20261208)
    x = torch.randn((2048, 512), device="cuda")
    x *= torch.randn((2048, 1), device="cuda").exp()
    mask = rotation_mask()
    plan, loc = plan_and_locations(len(x), phase, layout, x.device)
    written, expected, valid = rotation_rows(x, mask, plan, loc, count)

    encoder, bias, weight = mask
    features = rotation_features(x, weight, 1e-6, encoder)[valid]
    score = features.abs().clamp_min(1.0e-30).log() + bias
    ordered = score.sort(-1, descending=True).values
    kept = bitmap_to_mask(written[1])
    assert bool((kept.sum(-1) == count).all())
    # The kernel and the reference sum a feature in different orders, which
    # moves a score by about 1e-6; two scores closer than that may swap.
    lowest_kept = score.masked_fill(~kept, torch.inf).amin(-1)
    highest_dropped = score.masked_fill(kept, -torch.inf).amax(-1)
    assert bool((lowest_kept >= ordered[:, count - 1] - 1e-5).all())
    assert bool((highest_dropped <= ordered[:, count] + 1e-5).all())
    assert float((written[1] == expected[1]).all(-1).float().mean()) > 0.99
    assert_stored_values_match(written, expected)


@pytest.mark.parametrize("count", [64, 128, 192])
@pytest.mark.parametrize("phase", ["decode", "prefill"])
@pytest.mark.parametrize("name", ["quantized_ties", "mostly_zero"])
def test_rotation_mask_ties_keep_the_lower_coordinate(count, phase, name):
    """Equal scores keep the lower coordinate, as the reference's stable sort does."""
    torch.manual_seed(20261208)
    x = torch.randint(-4, 5, (257, 512), device="cuda").float()
    if name == "mostly_zero":
        # Fewer nonzero features than the keep count: zeros fill the row in order.
        x[:, 60:] = 0
    plan, loc = plan_and_locations(len(x), phase, "all_valid", x.device)
    written, expected, _ = rotation_rows(x, rotation_mask(identity=True), plan, loc, count)
    assert torch.equal(written[1], expected[1])
    assert_stored_values_match(written, expected)


def test_rotation_mask_decode_store_replays_changed_inputs():
    """The decode store sits in the captured decode graph: a replay reads live rows, plan and slots."""
    x = torch.randn((32, 512), device="cuda")
    mask = rotation_mask()
    plan, loc = plan_and_locations(32, "decode", "all_valid", x.device)
    replayed, eager = sentinel(32, x.device, 128), sentinel(32, x.device, 128)
    clean = sentinel(32, x.device, 128)
    rotation_store(x, mask, plan, loc, replayed)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        rotation_store(x, mask, plan, loc, replayed)
    for iteration in range(2):
        x.normal_()
        loc.copy_(torch.arange(32, device=x.device, dtype=loc.dtype).roll(iteration + 1))
        words = plan[1].view(torch.int32)
        words[:, 0] = 5
        words[iteration::2, 0] = 4
        for planes in (replayed, eager):
            for a, b in zip(planes, clean):
                a.copy_(b)
        graph.replay()
        rotation_store(x, mask, plan, loc, eager)
        torch.cuda.synchronize()
        for a, b in zip(replayed, eager):
            assert torch.equal(a.view(torch.uint8), b.view(torch.uint8))
        assert not torch.equal(eager[0], clean[0])


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))


def test_pair_rounding_at_fp8_midpoint():
    latent = torch.zeros((1, 512), dtype=torch.float32, device="cuda")
    latent[0, :2] = torch.tensor([2.95278263092041, 2.0462028980255127], device="cuda")
    weight = torch.zeros(512, device="cuda")
    weight[0] = 0.0573401115834713
    plan, loc = plan_and_locations(1, "prefill", "all_valid", latent.device)
    actual = sentinel(1, latent.device, 256)
    expected = sentinel(1, latent.device, 256)
    reference(latent, weight, 1e-6, plan, loc, expected)
    store(latent, weight, 1e-6, plan, loc, actual)
    # The fused pair sum rounds the BF16 first coordinate above the E4M3
    # midpoint, to code 0x79 (288 * 2^-8); separate squares yield 0x78.
    assert expected[0][0, 0, 0].item() == 0x79
    for result, ref in zip(actual, expected):
        assert torch.equal(result.view(torch.uint8), ref.view(torch.uint8))
