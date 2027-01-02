"""The control decode reader for native's MXFP8 cache gives what native's own kernel gives.

Author: Winston Cai.
"""

import sys

import pytest
import torch

from sglang.kernels.ops.attention.inkling2_decode_attention_sm90 import decode_partials
from sglang.kernels.ops.attention.inkling2_mxfp8_decode_sm90 import (
    mxfp8_decode_partials,
)
from sglang.srt.utils import is_sm90_supported
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=30, stage="base-b-kernel-unit", runner_config="1-gpu-large")

pytestmark = pytest.mark.skipif(
    not (torch.cuda.is_available() and is_sm90_supported()), reason="needs SM90"
)

PAGE, KV_HEADS, GROUP, EXTENT = 128, 8, 3, 1024


def _merge(o, m, l):
    weight = (m - m.amax(0)).double().exp()
    return (o * weight[..., None]).sum(0) / (l * weight).sum(0)[..., None]


@pytest.mark.parametrize("lengths", [[1], [2900, 1537, 130, 128, 1], [70000, 9000]])
@pytest.mark.parametrize("magnitude", [1e-3, 1.0, 200.0])  # of the queries
@pytest.mark.parametrize("by_head", [False, True])  # the order of a page's codes
def test_matches_native(lengths, magnitude, by_head):
    gen = torch.Generator("cuda").manual_seed(len(lengths))
    cuda = dict(device="cuda", generator=gen)
    pages = [-(-n // PAGE) for n in lengths]
    table = torch.zeros(len(lengths), max(pages), dtype=torch.int32, device="cuda")
    ids = 1 + torch.randperm(sum(pages), **cuda).int()
    for row, owned in zip(table, ids.split(pages)):
        row[: len(owned)] = owned
    total = 1 + sum(pages)
    rows, scales = [], []
    for _ in range(2):
        x = torch.randn(total, PAGE, KV_HEADS, 128, **cuda)
        rows.append(x.to(torch.float8_e4m3fn))
        # Every 32 values have their own power of two, up to 2 ** 13 apart.
        scales.append(
            torch.randint(
                115, 129, (total, KV_HEADS, 32, 4, 4), dtype=torch.uint8, **cuda
            )
        )
    heads = KV_HEADS * GROUP
    q = (torch.randn(len(lengths), heads, 128, **cuda) * magnitude).bfloat16()
    bias = torch.randn(len(lengths), heads, EXTENT, **cuda).bfloat16()
    used = torch.tensor(lengths, dtype=torch.int32, device="cuda")
    ours = rows
    if by_head:
        ours = [x.transpose(1, 2).contiguous().view_as(x) for x in rows]
    args = (table, used, bias, 0.09 / magnitude)
    scales = dict(k_scale=scales[0], v_scale=scales[1])
    got = _merge(*mxfp8_decode_partials(q, *ours, *args, **scales, by_head=by_head))
    want = _merge(*decode_partials(q, *rows, *args, **scales))
    assert want.isfinite().all()
    # Both read the cache exactly; native rounds its weights to BF16, the control to F16.
    error = (got - want).norm(dim=-1) / want.norm(dim=-1)
    assert error.max() < 1e-2 and error.mean() < 4e-3


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
