"""Launch every rotation-mask kernel on edge-case shapes, for compute-sanitizer.

Author: Winston Cai.

    compute-sanitizer --tool memcheck --kernel-name regex=<kernels> \\
        python benchmark/remnant/sanitize_rotation_kernels.py --keep-counts 64,128,192

Under a sanitizer every Torch launch costs about 0.3 s on an H100, even when the
kernel filter leaves it unchecked, so the pytest cases with their FP64
references take minutes each. Values are checked by those tests; this script
only reaches each kernel's edges: skipped and out-of-range rows, partial pages
and blocks, both location dtypes, strided inputs, split and unsplit decode.
Inputs are built on the CPU and copied once.
"""

from __future__ import annotations

import argparse

import torch
from sglang.kernels.ops.attention.dsv4 import packed_rows

PAGE = 64
NOPE = 448
WINDOW_PAGE_BYTES = -(-PAGE * 584 // 576) * 576
EPS = 1e-6


def _cuda(tensor: torch.Tensor) -> torch.Tensor:
    return tensor.to("cuda", non_blocking=False)


def _frequencies(positions: int) -> torch.Tensor:
    """complex64 [positions, 32] RoPE rotations."""
    angle = torch.arange(positions, dtype=torch.float32)[:, None] * 0.0017 * torch.arange(1, 33)
    return _cuda(torch.polar(torch.ones_like(angle), angle))


def _window_cache(pages: int) -> torch.Tensor:
    """Window pages with a zero guard page on each side."""
    return _cuda(torch.zeros((pages + 2, WINDOW_PAGE_BYTES), dtype=torch.uint8))


def _check_guards(cache: torch.Tensor, name: str) -> None:
    host = cache.cpu()
    if host[0].count_nonzero() or host[-1].count_nonzero():
        raise SystemExit(f"{name} wrote a guard page")


def write_window(*, generator: torch.Generator, location_dtype: torch.dtype) -> torch.Tensor:
    """Both window writes into 3 pages: a strided slice, missing slots, a partial last page."""
    rows = 2 * PAGE + 9
    source = torch.randn((rows, 640), generator=generator).to(torch.bfloat16)
    positions = torch.arange(rows, dtype=location_dtype) * 3 + 11
    locations = torch.randperm(3 * PAGE, generator=generator)[:rows].to(location_dtype)
    locations[::7] = -1
    cache = _window_cache(pages=3)
    packed_rows.store_rotated_window_rows(
        rows=_cuda(source)[:, 128:], weight=_cuda(torch.linspace(0.5, 1.5, 512).to(torch.bfloat16)),
        eps=EPS, freqs_cis=_frequencies(int(positions[-1]) + 1), positions=_cuda(positions),
        locations=_cuda(locations), decoder=_cuda(torch.randn((NOPE, NOPE), generator=generator) / NOPE**0.5),
        cache=cache[1:-1], page_size=PAGE,
    )
    _check_guards(cache, "store_rotated_window_rows")
    values_cache = _window_cache(pages=3)
    packed_rows.store_rotated_window_values(
        values=_cuda(torch.randn((rows, 512), generator=generator)), locations=_cuda(locations),
        cache=values_cache[1:-1], page_size=PAGE,
    )
    _check_guards(values_cache, "store_rotated_window_values")
    return cache[1:-1]


def store_rows(*, keep: int, rows: int, generator: torch.Generator) -> tuple[torch.Tensor, ...]:
    """Decode then prefill writes into `rows` slots; some rows skip, some land out of range."""
    pages = -(-rows // PAGE)
    planes = (
        _cuda(torch.zeros((pages, PAGE, keep), dtype=torch.uint8)),
        _cuda(torch.zeros((pages, PAGE, 8), dtype=torch.uint64)),
        _cuda(torch.zeros((pages, PAGE, 8), dtype=torch.uint8)),
    )
    words = torch.zeros((rows, 4), dtype=torch.int32)
    words[:, 0] = (torch.arange(rows, dtype=torch.int32) * 3 + 18) * 4
    words[1::5, 0] += 1  # Not a multiple of 4: decode skips the row.
    words[2::11, 0] = -1
    words[:, 1] = torch.arange(rows, dtype=torch.int32).flip(0)
    words[3::13, 1] = rows + 5  # A prefill index past the locations.
    locations = torch.arange(rows, dtype=torch.int64)
    locations[4::9] = -1
    locations[5::17] = pages * PAGE + 3
    plan = _cuda(words)
    selection = _cuda(torch.rand(512, generator=generator) + 0.5)
    latents = _cuda(torch.randn((rows, 512), generator=generator))
    encoder = _cuda(torch.randn((512, 512), generator=generator) / 512**0.5)
    features = packed_rows.encode_rotation_rows(rows=latents, encoder=encoder, eps=EPS, plan=plan)
    for decode, dtype in ((True, torch.int64), (False, torch.int32)):
        packed_rows.store_rotation_rows(
            features=features, selection=selection, plan=plan, locations=_cuda(locations.to(dtype)),
            decode=decode, values=planes[0], bitmap=planes[1], scales=planes[2],
        )
    packed_rows.encode_store_rotation_rows(
        rows=latents, encoder=encoder, eps=EPS, selection=selection, plan=plan,
        locations=_cuda(locations.to(torch.int32)), values=planes[0], bitmap=planes[1], scales=planes[2],
    )
    if not planes[1].cpu().any():
        raise SystemExit(f"store_rotation_rows wrote no row at keep {keep}")
    return planes


def expand_rows(*, planes: tuple[torch.Tensor, ...], generator: torch.Generator) -> None:
    """Expand into a workspace slice; a partial block, out-of-range slots and positions."""
    slots = planes[0].shape[0] * PAGE
    rows = 2 * 32 + 7
    slot_ids = torch.randint(0, slots, (rows,), generator=generator, dtype=torch.int32)
    slot_ids[::6], slot_ids[1::10] = -1, slots
    raw_ids = torch.randint(0, 200, (rows,), generator=generator, dtype=torch.int32)
    raw_ids[2::7], raw_ids[3::9] = -1, 10_000
    workspace = _cuda(torch.empty((rows + 4, 1, 512), dtype=torch.bfloat16))
    packed_rows.expand_packed_rows(
        out=workspace[4:], values=planes[0], bitmap=planes[1], scales=planes[2],
        slot_ids=_cuda(slot_ids), raw_ids=_cuda(raw_ids),
        freqs=torch.view_as_real(_frequencies(800)).contiguous(),
    )


def decode_rows(*, planes: tuple[torch.Tensor, ...], window: torch.Tensor, queries: int, heads: int,
                sink: bool, generator: torch.Generator) -> None:
    """One decode read; few queries split it across blocks, many leave it whole."""
    slots, window_slots, width, window_width = planes[0].shape[0] * PAGE, window.shape[0] * PAGE, 128, 64
    lengths = torch.randint(0, width + 1, (queries,), generator=generator, dtype=torch.int32)
    lengths[0], lengths[-1] = width, 0
    window_lengths = torch.randint(0, window_width + 1, (queries,), generator=generator, dtype=torch.int32)
    slot_ids = torch.randint(0, slots, (queries, 1, width), generator=generator, dtype=torch.int32)
    slot_ids[:, :, ::9] = slots
    raw_ids = torch.randint(-1, 200, (queries, 1, width), generator=generator, dtype=torch.int32)
    window_ids = torch.randint(0, window_slots, (queries, 1, window_width), generator=generator,
                               dtype=torch.int32)
    packed_rows.decode_packed_rows(
        q=_cuda(torch.randn((queries, 1, heads, 512), generator=generator).to(torch.bfloat16)),
        window=window[:, : PAGE * 584].view(-1, PAGE, 1, 584), window_ids=_cuda(window_ids),
        window_lengths=_cuda(window_lengths), values=planes[0], bitmap=planes[1], scales=planes[2],
        slot_ids=_cuda(slot_ids), raw_ids=_cuda(raw_ids), lengths=_cuda(lengths),
        freqs=torch.view_as_real(_frequencies(800)).contiguous(), scale=512**-0.5,
        sink=_cuda(torch.linspace(-1, 1, heads)) if sink else None,
    )


# Each entry point of packed_rows and the launcher that reaches it here.
CASES = {
    "store_rotated_window_rows": write_window,
    "store_rotated_window_values": write_window,
    "encode_rotation_rows": store_rows,
    "encode_store_rotation_rows": store_rows,
    "store_rotation_rows": store_rows,
    "expand_packed_rows": expand_rows,
    "decode_packed_rows": decode_rows,
}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--keep-counts", default="64,128,192")
    args = parser.parse_args(argv)
    generator = torch.Generator().manual_seed(20261208)
    window = write_window(generator=generator, location_dtype=torch.int32)
    write_window(generator=generator, location_dtype=torch.int64)
    for keep in (int(count) for count in args.keep_counts.split(",")):
        planes = store_rows(keep=keep, rows=3 * PAGE - 5, generator=generator)
        expand_rows(planes=planes, generator=generator)
        # 4 queries split and 300 do not; past 16 heads the pipelined wide block runs.
        for queries, heads, sink in ((4, 16, True), (300, 16, False), (3, 8, True), (4, 64, True),
                                     (300, 64, False), (3, 40, True)):
            decode_rows(planes=planes, window=window, queries=queries, heads=heads, sink=sink,
                        generator=generator)
    torch.cuda.synchronize()
    print(f"launched every rotation-mask kernel at keep counts {args.keep_counts}")


if __name__ == "__main__":
    main()
