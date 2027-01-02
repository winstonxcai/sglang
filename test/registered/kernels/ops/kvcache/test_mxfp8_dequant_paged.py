"""Both ways of unpacking native's MXFP8 pages to BF16: its own, and the control that reads
them as pruned rows are read. Without a GPU the control runs in Triton's interpreter.

Author: Winston Cai.
"""

import os
import sys

import pytest
import torch

GPU = torch.cuda.is_available()
if not GPU:
    os.environ["TRITON_INTERPRET"] = "1"  # read when a kernel is defined

from sglang.kernels.ops.kvcache.mxfp8_dequant_paged import mxfp8_dequant_paged
from sglang.kernels.ops.kvcache.mxfp8_quant_store_kv import quant_store_kv_mxfp8
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=20, stage="base-b-kernel-unit", runner_config="1-gpu-large")

DEVICE = "cuda" if GPU else "cpu"
PAGE, HEADS, DIM = 128, 2, 128


@pytest.mark.parametrize("window", [-1, 200])
@pytest.mark.parametrize(
    "matched,by_head",
    [
        (True, False),
        (True, True),
        *(
            pytest.param(
                False,
                by_head,
                marks=pytest.mark.skipif(not GPU, reason="inline assembly needs a GPU"),
            )
            for by_head in (False, True)
        ),
    ],
)
def test_unpacks_the_pages_in_use(matched, by_head, window):
    gen = torch.Generator().manual_seed(1)
    lengths, new = [900, 128, 1], [3, 5, 1]
    used = [-(-n // PAGE) for n in lengths]
    pages = 2 + sum(used)  # page 0 pads the table, the last one is free
    codes = torch.randint(0, 255, (2, pages * PAGE, HEADS, DIM), generator=gen).byte()
    codes[codes & 0x7F == 0x7F] = 0x7E  # the store saturates and never writes NaN
    exponents = torch.randint(100, 150, (2, pages, HEADS, 32, 4, 4), generator=gen)
    if GPU:  # the smallest scale; the interpreter rounds subnormal BF16 wrong
        exponents[:, :, :, 0, 0] = 0
    ids = 1 + torch.randperm(pages - 2, generator=gen).int()
    table = torch.zeros(len(used), max(used) + 2, dtype=torch.int32)
    read = torch.zeros(pages, dtype=torch.bool)
    for row, mine, length, count in zip(table, ids.split(used), lengths, new):
        row[: len(mine)] = mine
        first = max(length - count - window, 0) // PAGE if window >= 0 else 0
        read[mine[first:].long()] = True

    # Slot t's scales are at [t % 32, t // 32]; each covers 32 values.
    scale = 2.0 ** (exponents.double() - 127)
    scale = scale.permute(0, 1, 4, 3, 2, 5).flatten(1, 3).repeat_interleave(32, -1)
    want = (codes.view(torch.float8_e4m3fn).double() * scale).bfloat16()
    want[:, ~read.repeat_interleave(PAGE)] = 1

    if by_head:
        codes = codes.view(2, pages, PAGE, HEADS, DIM).transpose(2, 3).contiguous()
        codes = codes.view(2, pages * PAGE, HEADS, DIM)
    cache = codes.view(torch.float8_e4m3fn).to(DEVICE)
    out = torch.ones(want.shape, dtype=torch.bfloat16, device=DEVICE)
    mxfp8_dequant_paged(
        *cache,
        *exponents.byte().to(DEVICE),
        *out,
        table.to(DEVICE),
        torch.tensor(lengths, dtype=torch.int32, device=DEVICE),
        torch.tensor([0, *new], device=DEVICE).cumsum(0).int(),
        window_left=window,
        matched=matched,
        by_head=by_head,
    )
    assert torch.equal(out.cpu(), want)


@pytest.mark.skipif(not GPU, reason="the interpreter has no FP8 stores")
def test_store_by_head_moves_only_the_codes():
    gen = torch.Generator().manual_seed(2)
    rows, slots = 300, 4 * PAGE
    k, v = (torch.randn(rows, HEADS, DIM, generator=gen).bfloat16() for _ in range(2))
    loc = torch.randperm(slots, generator=gen)[:rows]
    loc[0] = 0  # the padding slot, which no row may write
    stored = []
    for by_head in (False, True):
        cache = torch.zeros(2, slots, HEADS, DIM, dtype=torch.float8_e4m3fn).to(DEVICE)
        scales = torch.zeros(2, 4, HEADS, 32, 4, 4, dtype=torch.uint8, device=DEVICE)
        quant_store_kv_mxfp8(
            k.to(DEVICE), v.to(DEVICE), loc.to(DEVICE), *cache, *scales, by_head=by_head
        )
        stored.append((cache.view(torch.uint8), scales))
    (by_token, token_scales), (by_head, head_scales) = stored
    assert by_token.any() and torch.equal(token_scales, head_scales)
    by_head = by_head.view(2, 4, HEADS, PAGE, DIM).transpose(2, 3)
    assert torch.equal(by_head, by_token.view(2, 4, PAGE, HEADS, DIM))


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
