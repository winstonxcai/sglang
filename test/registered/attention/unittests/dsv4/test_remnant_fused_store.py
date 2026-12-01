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
from sglang.srt.remnant.reference import pack_rows_ref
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


def reference(x, weight, eps, plan, loc, expected):
    count = expected[0].size(-1)
    mask = torch.ones_like(x, dtype=torch.bool)
    discarded = torch.argsort(x.abs(), stable=True)[:, : 512 - count]
    mask.scatter_(1, discarded, False)
    rows = pack_rows_ref(x, mask, weight, eps, keep_count=count)
    words = plan[1].view(torch.int32)
    if plan.is_decode:
        valid = (words[:, 0] >= 0) & (words[:, 0] % 4 == 0)
        dest = loc.long()
    else:
        offsets = words[:, 1].long() & 65535
        valid = (words[:, 0] >= 0) & (offsets < loc.numel())
        dest = loc[offsets.clamp(max=loc.numel() - 1)].long()
    valid &= (dest >= 0) & (dest < expected[0].size(1))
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
