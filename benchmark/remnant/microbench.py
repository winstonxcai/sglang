"""Production baseline and Remnant on one H100, without weights.

Author: Winston Cai.
Decode and post-compressor store are separate measurements. The baseline retains
all coordinates. Remnant retains a configured multiple of 64, below 512.
A matched Torch reference validates Remnant. Times are milliseconds per
complete operation; p95 describes round-average timings, not request latency.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import importlib.metadata
import json
import math
import os
import sys
from contextlib import nullcontext
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable

# Dispatch before importing DeepSeek/FlashMLA-only dependencies.
if __name__ == "__main__":
    import argparse

    family_parser = argparse.ArgumentParser(add_help=False)
    family_parser.add_argument(
        "--model-family", choices=("dsv4", "glm53"), default="dsv4"
    )
    family, _ = family_parser.parse_known_args()
    if family.model_family == "glm53":
        from sglang.benchmark.remnant.glm_attention import main as glm_main

        glm_main()
        raise SystemExit(0)

import torch
from sgl_kernel import flash_mla

from sglang.benchmark.remnant.cases import (
    FP4_DECODE_MODES,
    FP4_DECODE_PROTOCOL,
    PREFILL_BACKEND,
    PREFILL_KEEP_COUNTS,
    PREFILL_PROTOCOL,
    PROTOCOL,
    RESULT_SCHEMA_VERSION,
    ROTATION_KEEP_COUNTS,
    ROTATION_STORE_PROTOCOL,
    ROTATION_WEIGHT_BANKS,
    UPSTREAM_FLASHMLA_SHA,
    WINDOW_PAGE_SIZE,
    DecodeCase,
    FP4DecodeCase,
    PrefillReadCase,
    StoreCase,
    benchmark_modes,
    case_seed,
    case_suite,
    decode_banks,
    fold_head_groups,
    matrix_digest,
    padded_native_heads as cases_padded_heads,
    paired_ratios,
    parse_decode_row_formats,
    parse_keep_counts,
    parse_prefill_keep_counts,
    parser,
    prefill_path_layouts,
    selected_cases,
    store_layout,
    summary,
    tensor_head_groups,
    unfold_head_groups,
    verify_profile_replay,
    write_results,
)
from sglang.benchmark.remnant.quantization import (
    check_fp8_storage,
    v41_baseline_fp8_reference,
    v41_keep_indices,
)
from sglang.benchmark.remnant.timing import measure, paired_samples
from sglang.kernels.ops.attention.dsv4.compress import (
    CompressorDecodePlan,
    CompressorPrefillPlan,
)
from sglang.kernels.ops.attention.dsv4.kv_layout import KVLayout
from sglang.kernels.ops.attention.dsv4.packed_rows import DECODE_PARTIAL, decode_splits
from sglang.srt.layers.attention.dsv4.compressor_v2 import _store_rotation_mask_rows
from sglang.srt.mem_cache.deepseek_v4_memory_pool import (
    ROTATED_WINDOW_KERNEL_MAX_ROWS,
    DeepSeekV4TokenToKVPool,
)
from sglang.srt.remnant.fold import write_encoder
from sglang.srt.remnant.reference import (
    _ue8m0_quantize,
    pack_rows_ref,
    rotation_pack_rows_ref,
    topmag_keep_mask,
    unpack_rows_ref,
)

PAGE_SIZE = 64  # Production C4 geometry: base page 256 / compress ratio 4.
EPS = 1e-6
ATOL = RTOL = 2e-2
BASELINE_STORE_MODULE = None
PACKED_ROWS_MODULE = None


def configure(mode: str, keep_count: int = 256) -> None:
    benchmark_modes(keep_count, mode)


def frequencies(positions: int) -> torch.Tensor:
    angle = (
        (torch.arange(positions, device="cuda", dtype=torch.float32)[:, None] + 1)
        * (torch.arange(32, device="cuda") + 1)
        * 0.0017
    )
    return torch.polar(torch.ones_like(angle), angle).contiguous()


def plan(seq: list[int] | torch.Tensor, ragged: list[int] | torch.Tensor, phase: str):
    seq = torch.as_tensor(seq, dtype=torch.int32, device="cuda")
    ragged = torch.as_tensor(ragged, dtype=torch.int32, device="cuda")
    words = torch.zeros((len(seq), 4), dtype=torch.int32, device="cuda")
    words[:, 0], words[:, 1] = seq, torch.where(seq < 0, 65535, ragged)
    blob = words.view(torch.uint8)
    return (
        CompressorDecodePlan(4, blob)
        if phase == "decode"
        else CompressorPrefillPlan(
            4, blob, torch.empty((0, 8), dtype=torch.uint8, device="cuda")
        )
    )


def baseline_storage(rows: int, page_size: int = PAGE_SIZE) -> torch.Tensor:
    pages = (rows + page_size - 1) // page_size
    size = ((page_size * 584 + 575) // 576) * 576
    return torch.zeros((pages, size), device="cuda", dtype=torch.uint8)


def baseline_view(storage: torch.Tensor, page_size: int = PAGE_SIZE) -> torch.Tensor:
    return storage.as_strided(
        (len(storage), page_size, 1, 584), (storage.stride(0), 584, 584, 1)
    )


def repage_baseline(storage: torch.Tensor, rows: int, page_size: int) -> torch.Tensor:
    """Retile CPU-built page64 producer bytes for the SWA page geometry, untimed."""
    pages = (rows + page_size - 1) // page_size
    size = ((page_size * 584 + 575) // 576) * 576
    result = torch.zeros((pages, size), dtype=torch.uint8, device=storage.device)
    for width, source_start, target_start in (
        (576, 0, 0),
        (8, PAGE_SIZE * 576, page_size * 576),
    ):
        source = storage[:, source_start : source_start + PAGE_SIZE * width]
        target = result[:, target_start : target_start + page_size * width]
        # Page padding means reshape may copy. Assign through page views.
        flat = torch.zeros(
            (pages * page_size, width), dtype=torch.uint8, device=storage.device
        )
        flat[:rows].copy_(source.reshape(-1, width)[:rows])
        target.copy_(flat.reshape(pages, page_size * width))
    return result


def packed_storage(rows: int, keep_count: int = 256) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    pages = (rows + PAGE_SIZE - 1) // PAGE_SIZE
    return (
        torch.zeros((pages, PAGE_SIZE, keep_count), device="cuda", dtype=torch.uint8),
        torch.zeros((pages, PAGE_SIZE, 8), device="cuda", dtype=torch.uint64),
        torch.zeros((pages, PAGE_SIZE, 8), device="cuda", dtype=torch.uint8),
    )


def baseline_write(x, weight, metadata, locations, freqs, storage):
    if BASELINE_STORE_MODULE is None:
        raise RuntimeError(
            "baseline store library must be built on CPU before GPU execution"
        )
    # Exact underlying production FFI entry point; loading its verified library
    # directly prevents a cache miss from triggering nvcc on the GPU worker.
    BASELINE_STORE_MODULE.forward(
        x,
        metadata[1],
        weight,
        EPS,
        torch.view_as_real(freqs).flatten(-2),
        locations,
        storage,
        metadata.is_decode,
        metadata.compress_ratio,
    )


def packed_write(mode, x, weight, metadata, locations, buffers):
    flash_mla.remnant_store_c4(x, weight, EPS, metadata[1].view(torch.int32), locations,
                               metadata.is_decode, buffers)


def decode_baseline(storage: torch.Tensor, page_size: int = PAGE_SIZE) -> torch.Tensor:
    """Independent page reader: value bytes and scales have separate regions."""
    codes = storage[:, : page_size * 576].reshape(-1, 576)
    scales = storage[:, page_size * 576 : page_size * 584].reshape(-1, 8)
    nope = codes[:, :448].contiguous().view(torch.float8_e4m3fn).float()
    nope *= torch.exp2(scales[:, :7].float() - 127).repeat_interleave(64, dim=-1)
    tail = codes[:, 448:576].contiguous().view(torch.bfloat16).float()
    return torch.cat((nope, tail), dim=-1)


def rotate_tail(
    dense: torch.Tensor, positions: torch.Tensor, freqs: torch.Tensor
) -> torch.Tensor:
    tail = torch.view_as_complex(dense[:, 448:].float().reshape(-1, 32, 2).contiguous())
    rotated = (
        torch.view_as_real(tail * freqs[positions.long()])
        .flatten(-2)
        .to(torch.bfloat16)
    )
    return torch.cat((dense[:, :448].float(), rotated.float()), dim=-1)


def baseline_reference(
    x: torch.Tensor, weight: torch.Tensor, positions: torch.Tensor, freqs: torch.Tensor
) -> torch.Tensor:
    normalized = (
        x.float()
        * torch.rsqrt(x.float().square().mean(-1, keepdim=True) + EPS)
        * weight.float()
    )
    quantized, scales = _ue8m0_quantize(normalized.to(torch.bfloat16))
    nope = quantized[:, :448].float() * torch.exp2(
        scales[:, :7].float() - 127
    ).repeat_interleave(64, dim=-1)
    # Stock baseline rotates FP32 normalized tail before its single BF16 rounding.
    tail = torch.view_as_complex(normalized[:, 448:].reshape(-1, 32, 2).contiguous())
    rotated = (
        torch.view_as_real(tail * freqs[positions.long()])
        .flatten(-2)
        .to(torch.bfloat16)
    )
    return torch.cat((nope, rotated.float()), dim=-1)


def native_query(q: torch.Tensor, sink: torch.Tensor | None = None):
    """Serving's TP head padding: (scratch, padded sink, real heads) or (q, sink, None).

    The stock SM90 kernels take 64 or 128 query heads; a TP rank with fewer
    copies its heads into a zeroed 64-head scratch on every call.
    """
    heads = q.shape[-2]
    padded = cases_padded_heads(heads)
    if padded == heads:
        return q, sink, None
    scratch = torch.zeros((*q.shape[:-2], padded, q.shape[-1]), device=q.device, dtype=q.dtype)
    padded_sink = None
    if sink is not None:
        padded_sink = torch.zeros(padded, device=sink.device, dtype=sink.dtype)
        padded_sink[:heads] = sink
    return scratch, padded_sink, heads


def attention_reference(q, swa, rows, physical, lengths):
    selected = rows[physical.clamp_min(0).long()[:, 0]]
    valid = (
        torch.arange(physical.shape[-1], device="cuda")[None] < lengths[:, None]
    ) & (physical[:, 0] >= 0)
    kv = torch.cat((swa, selected), dim=1).float()
    valid = torch.cat(
        (torch.ones(swa.shape[:2], device="cuda", dtype=torch.bool), valid), dim=-1
    )
    score = q[:, 0].float() @ kv.transpose(-1, -2) * 512**-0.5
    score.masked_fill_(~valid[:, None], -math.inf)
    output = (score.softmax(-1) @ kv).to(torch.bfloat16)[:, None]
    # FlashMLA's completed decode returns natural-log LSE, [B,H,Q].
    return output, score.logsumexp(-1)[:, :, None]


def check_output(actual, expected, name: str) -> None:
    for label, a, e in zip(("output", "lse"), actual, expected):
        if not bool(torch.isfinite(a).all()):
            raise RuntimeError(f"{name}: nonfinite {label}")
        torch.testing.assert_close(a, e, atol=ATOL, rtol=RTOL, msg=f"{name}: {label}")


def tensor_hash(values: dict) -> str:
    digest = hashlib.sha256()
    for name, value in sorted(values.items()):
        tensors = value if isinstance(value, (tuple, list)) else (value,)
        for t in tensors:
            digest.update(str((name, tuple(t.shape), str(t.dtype))).encode())
            digest.update(
                t.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes()
            )
    return digest.hexdigest()


@dataclass
class Operation:
    mode: str
    call: Callable
    # Retain every allocation referenced by closures/graphs, including outputs.
    owned: tuple
    validate: Callable
    expected_kernels: tuple[str, ...]
    keep_count: int = 256
    label: str | None = None
    validate_output: Callable | None = None
    # Kernel calls one `call` performs, over rotating copies; timing reports one of them.
    inner_calls: int = 1

    @property
    def key(self) -> str:
        return self.label or self.mode


def repeated(call: Callable, times: int) -> Callable:
    """`call` run `times` times, returning its last output."""

    def run():
        for _ in range(times):
            output = call()
        return output

    return run


def check_baseline_storage(storage, x, weight, positions, freqs, name, destinations=None):
    decoded = decode_baseline(storage)
    scales = storage[:, PAGE_SIZE * 576 : PAGE_SIZE * 584].reshape(-1, 8)[:, :7]
    if destinations is not None:
        decoded, scales = decoded[destinations], scales[destinations]
    else:
        decoded, scales = decoded[: len(x)], scales[: len(x)]
    check_fp8_storage(decoded[:, :448], scales, x, weight, EPS, name)
    torch.testing.assert_close(
        decoded[:, 448:],
        baseline_reference(x, weight, positions, freqs)[:, 448:],
        atol=ATOL,
        rtol=RTOL,
    )


def indexed_rows(tensor: torch.Tensor, indices) -> torch.Tensor:
    # CUDA advanced indexing does not implement UInt64. Reinterpret bitmap bits
    # as signed integers for indexing, then restore the original unsigned type.
    if tensor.dtype == torch.uint64:
        return tensor.view(torch.int64)[indices].view(torch.uint64)
    return tensor[indices]


def upstream_baseline_control():
    """Load only the CPU-built, source-bound upstream control. Author: Winston Cai."""
    import flash_mla
    import flash_mla.cuda
    import flash_mla.flash_mla_interface

    path = os.environ.get("REMNANT_BASELINE_CONTROL_MANIFEST")
    if not path:
        raise RuntimeError(
            "V4.1 baseline requires the CPU-built upstream control manifest"
        )
    control = json.loads(Path(path).read_text())
    if control.get("source_commit") != UPSTREAM_FLASHMLA_SHA or control.get(
        "architectures"
    ) != ["sm_90a"]:
        raise RuntimeError(f"V4.1 baseline control source/target mismatch: {path}")
    for name, module in (
        ("binary", flash_mla.cuda),
        ("python", flash_mla.flash_mla_interface),
    ):
        actual = Path(module.__file__).resolve()
        if (
            str(actual) != control[name]
            or hashlib.sha256(actual.read_bytes()).hexdigest()
            != control[name + "_sha256"]
        ):
            raise RuntimeError(f"V4.1 baseline loaded an unverified {name}: {actual}")
    return flash_mla, control


def fp4_decode_operations(case: FP4DecodeCase, seed: int, keep_count: int = 256, modes=None):
    """Upstream H100 baseline versus Remnant FP4; setup is outside timing.

    Both oracles start from the same pre-store BF16 latent.
    """
    upstream_flash_mla, baseline_control = upstream_baseline_control()

    from sglang.kernels.ops.attention.dsv4.attn import fused_store_cache
    from sglang.kernels.ops.attention.dsv4.kv_layout import KVLayout
    from sglang.test.kernels.deepseek_v4.dsv41_kv_quant_reference import (
        dequantize_k_cache_v41_fp4,
        quantize_k_cache_v41_fp4,
    )

    page, rows = case.global_page_size, case.batch * 512
    rng = torch.Generator().manual_seed(case_seed(case, seed))
    # Post-normalization/post-RoPE BF16 producer boundary, shared by all paths.
    x = torch.randn((rows, 512), generator=rng).bfloat16()
    dense_bytes = quantize_k_cache_v41_fp4(x.reshape(-1, page, 512))
    dense_fp4_values = dequantize_k_cache_v41_fp4(dense_bytes, page).reshape(rows, 512)
    baseline_values = v41_baseline_fp8_reference(dense_fp4_values)
    selected = v41_keep_indices(dense_fp4_values, keep_count)
    packed_values = torch.zeros_like(dense_fp4_values).scatter_(
        1, selected, dense_fp4_values.gather(1, selected)
    )
    q_cpu = torch.randn((case.batch, 1, case.heads, 512), generator=rng).bfloat16()
    q = q_cpu.cuda()
    physical_cpu = torch.randperm(rows, generator=rng).reshape(case.batch, 1, 512)
    physical = (physical_cpu + page).to(device="cuda", dtype=torch.int32)
    lengths = torch.full((case.batch,), 512, device="cuda", dtype=torch.int32)
    # Existing production V4 writer is also the unchanged H100 SWA writer.
    swa_x = torch.randn(
        (case.batch * case.swa_length, 512),
        device="cuda",
        generator=torch.Generator(device="cuda").manual_seed(case_seed(case, seed)),
    )
    weight = torch.ones(512, device="cuda", dtype=torch.float32)
    freqs = frequencies(len(swa_x) * 4 + 1)
    swa_plan = plan([4] * len(swa_x), list(range(len(swa_x))), "prefill")
    swa_storage = baseline_storage(len(swa_x))
    baseline_write(
        swa_x,
        weight,
        swa_plan,
        torch.arange(len(swa_x), device="cuda", dtype=torch.int64),
        freqs,
        swa_storage,
    )
    swa_values = (
        decode_baseline(swa_storage)[: len(swa_x)]
        .cpu()
        .reshape(case.batch, case.swa_length, 512)
    )
    swa_cache = repage_baseline(swa_storage, len(swa_x), case.swa_page_size)
    swa_view = swa_cache.as_strided(
        (len(swa_cache), case.swa_page_size, 1, 584), (swa_cache.stride(0), 584, 584, 1)
    )
    swa_indices = torch.arange(len(swa_x), device="cuda", dtype=torch.int32).reshape(
        case.batch, 1, case.swa_length
    )
    swa_lengths = torch.full_like(lengths, case.swa_length)
    sink_cpu = torch.linspace(-1, 1, case.heads)
    sink = sink_cpu.cuda()
    loc = torch.arange(page, page + rows, device="cuda", dtype=torch.int64)
    x_gpu = x.cuda()
    operations = []
    for mode, values in (("baseline", baseline_values), ("remnant", packed_values)):
        record_bytes = 584 if mode == "baseline" else keep_count // 2 + 96
        page_bytes = KVLayout.V4.page_bytes(page) if mode == "baseline" else page * record_bytes
        cache = torch.zeros(
            (rows // page + 1, page_bytes), device="cuda", dtype=torch.uint8
        )
        if mode == "baseline":
            # The upstream C1/C2 producer fake-quantizes to FP4, then the H100
            # auto pool stores that unpruned latent in its V4 cache format.
            fused_store_cache(
                dense_fp4_values.cuda(),
                cache,
                loc,
                page_size=page,
                type="flashmla",
                layout=KVLayout.V4,
            )
            decoded = decode_baseline(cache.cpu(), page)[page : page + rows].bfloat16()
            torch.testing.assert_close(decoded, values, rtol=0, atol=0)
        else:
            flash_mla.remnant_store_fp4(x_gpu, loc, cache, page, keep_count, None)
        cache_view = cache.as_strided(
            (len(cache), page, 1, record_bytes),
            (cache.stride(0), record_bytes, record_bytes, 1),
        )
        gathered = values[physical_cpu.long()]
        kv = torch.cat((swa_values[:, None], gathered), dim=2).float()
        scores = torch.einsum("bshd,bskd->bshk", q_cpu.float(), kv) * 512**-0.5
        lse = scores.logsumexp(-1)
        probabilities = torch.exp(
            scores - torch.logaddexp(lse, sink_cpu[None, None, :])[:, :, :, None]
        )
        expected = (
            torch.einsum("bshk,bskd->bshd", probabilities, kv).bfloat16(),
            lse.transpose(1, 2),
        )

        def call(cache_view=cache_view, mode=mode):
            if mode == "baseline":
                # SGLang resets metadata after graph warmup, so capture records
                # the first use of each ratio's schedule. Create it here to
                # include scheduling in every replay of this standalone call.
                scheduler = upstream_flash_mla.get_mla_metadata()[0]
                return upstream_flash_mla.flash_mla_with_kvcache(
                    q,
                    swa_view,
                    None,
                    None,
                    512,
                    scheduler,
                    softmax_scale=512**-0.5,
                    is_fp8_kvcache=True,
                    indices=swa_indices,
                    topk_length=swa_lengths,
                    extra_k_cache=cache_view,
                    extra_indices_in_kvcache=physical,
                    extra_topk_length=lengths,
                    attn_sink=sink,
                )
            return flash_mla.remnant_attention(
                q, swa_view, swa_indices, swa_lengths, physical, lengths,
                cache_view, None, None, None, None, sink, 512**-0.5, keep_count,
            )

        def validate_output(output, expected=expected, mode=mode):
            for actual, target in zip(output, expected):
                torch.testing.assert_close(
                    actual.cpu(),
                    target,
                    atol=ATOL,
                    rtol=RTOL,
                    msg=f"{case.name}/{mode}",
                )

        def validate(call=call, validate_output=validate_output):
            validate_output(call())

        operations.append(
            Operation(
                mode=mode,
                call=call,
                owned=(
                    cache,
                    q,
                    physical,
                    swa_cache,
                    sink,
                    lengths,
                    swa_lengths,
                ),
                validate=validate,
                expected_kernels=(),
                keep_count=keep_count,
                validate_output=validate_output,
            )
        )
    return operations, {
        "common_inputs_sha256": tensor_hash(
            {
                "x": x,
                "upstream_store_input": dense_fp4_values,
                "q": q_cpu,
                "physical": physical_cpu,
                "swa": swa_values,
                "sink": sink_cpu,
            }
        ),
        "path_layouts": {
            "baseline": {
                "implementation": "Upstream H100 auto FP8/BF16",
                "record_bytes": 584,
                "packed_keep_count": 512,
            },
            "remnant": {
                "implementation": "Remnant FP4",
                "record_bytes": keep_count // 2 + 96,
                "packed_keep_count": keep_count,
            },
        },
        "global_page_size": page,
        "baseline": "upstream H100 auto FP8/BF16",
        "baseline_control": baseline_control,
        "baseline_scheduler": "first use per ratio; regenerated inside graph",
    }


def decode_operations(
    case: DecodeCase,
    seed: int,
    keep_count: int = 256,
    modes: tuple[str, ...] | None = None,
    reader: str = "scalar",
    keep_counts: tuple[int, ...] = (),
    row_formats: tuple[str, ...] = ("packed",),
) -> tuple[list[Operation], dict]:
    modes = benchmark_modes(keep_count, None if modes is None else ",".join(modes))
    # (mode, count, label): `keep_counts` times the packed mode once per count.
    paths = [
        (mode, count, f"packed{count}" if keep_counts and mode != "baseline" else None)
        for mode in modes
        for count in ((keep_count,) if mode == "baseline" else keep_counts or (keep_count,))
    ]
    rows = case.batch * case.topk
    rng = torch.Generator(device="cuda").manual_seed(case_seed(case, seed))
    x = torch.randn((rows, 512), device="cuda", generator=rng, dtype=torch.float32)
    weight = torch.linspace(0.5, 1.5, 512, device="cuda", dtype=torch.float32)
    q = torch.randn(
        (case.batch, 1, case.heads, 512),
        device="cuda",
        generator=rng,
        dtype=torch.bfloat16,
    )
    raw_rows = torch.arange(rows, device="cuda", dtype=torch.int32) * 3 + 17
    freqs = frequencies(int(raw_rows[-1]) * 4 + 1)
    loc = torch.arange(rows, device="cuda", dtype=torch.int64)
    metadata = plan((raw_rows + 1) * 4, torch.arange(rows, device="cuda"), "prefill")
    physical = torch.arange(rows, device="cuda", dtype=torch.int32).reshape(
        case.batch, 1, case.topk
    )
    raw = raw_rows.reshape(case.batch, 1, case.topk).clone()
    lengths = torch.full(
        (case.batch,), case.topk_length, device="cuda", dtype=torch.int32
    )
    # Keep the frozen matrix's padding: physical=0, raw=-1 beyond active length.
    physical[:, :, case.topk_length :] = 0
    raw[:, :, case.topk_length :] = -1
    swa_x = torch.randn(
        (case.batch * case.swa_length, 512), device="cuda", generator=rng
    )
    swa_storage = baseline_storage(len(swa_x))
    swa_plan = plan([4] * len(swa_x), list(range(len(swa_x))), "prefill")
    baseline_write(
        swa_x,
        weight,
        swa_plan,
        torch.arange(len(swa_x), device="cuda", dtype=torch.int64),
        freqs,
        swa_storage,
    )
    swa = decode_baseline(swa_storage)[: len(swa_x)].reshape(
        case.batch, case.swa_length, 512
    )
    swa_indices = torch.arange(len(swa_x), device="cuda", dtype=torch.int32).reshape(
        case.batch, 1, case.swa_length
    )
    swa_lengths = torch.full_like(lengths, case.swa_length)
    baseline_cache = baseline_storage(rows)
    baseline_write(x, weight, metadata, loc, freqs, baseline_cache)
    check_baseline_storage(
        baseline_cache, x, weight, raw_rows * 4, freqs, case.name + "/baseline"
    )
    # Keyed like the operations: the mode, or packed<count> under `keep_counts`.
    caches, matched = {}, {}
    for mode, count, label in paths:
        if mode == "baseline":
            continue
        key = label or mode
        configure(mode, count)
        caches[key] = packed_storage(rows, count)
        packed_write(mode, x, weight, metadata, loc, caches[key])
        buffers = tuple(t.flatten(0, 1)[:rows] for t in caches[key])
        mask = topmag_keep_mask(x, count / 512)
        expected = pack_rows_ref(x, mask, weight, EPS, keep_count=count)
        assert torch.equal(buffers[1], expected[1]), (
            f"{case.name}/{key}: selection differs"
        )
        decoded = unpack_rows_ref(*buffers)
        check_fp8_storage(
            decoded, buffers[2], x, weight, EPS, case.name + "/" + key, mask
        )
        matched[key] = rotate_tail(decoded, raw_rows * 4, freqs)
    banks = decode_banks(
        case, min(584 if mode == "baseline" else count + 72 for mode, count, _ in paths)
    )
    # Bank 0 is the checked storage; the others are byte copies of it.
    spare = range(banks - 1)
    swa_banks = [swa_storage] + [swa_storage.clone() for _ in spare]
    baseline_banks = [baseline_cache] + [
        baseline_cache.clone() for _ in (spare if "baseline" in modes else ())
    ]
    cache_banks = {
        key: [cache] + [tuple(t.clone() for t in cache) for _ in spare]
        for key, cache in caches.items()
    }
    operations = []
    native_q, _, real_heads = native_query(q)
    freqs_real = torch.view_as_real(freqs)
    # Past 64 heads the tensor reader takes each group of 64 as its own query.
    groups = tensor_head_groups(case.heads) if reader == "tensor" else 1
    folded = {
        name: fold_head_groups(value, groups)
        for name, value in dict(
            q=q, swa_indices=swa_indices, swa_lengths=swa_lengths,
            physical=physical, raw=raw, lengths=lengths,
        ).items()
    }
    tensor_splits = decode_splits(
        queries=case.batch * groups,
        heads=case.heads // groups,
        window_width=case.swa_length,
        width=case.topk,
        sm_count=torch.cuda.get_device_properties(0).multi_processor_count,
    )
    for mode, count, label in paths:
        configure(mode, count)
        mla_meta = flash_mla.get_mla_metadata()[0]
        tensor = mode == "remnant" and reader == "tensor"
        key = label or mode

        def read(bank, mode=mode, count=count, key=key, mla_meta=mla_meta, tensor=tensor):
            window = baseline_view(swa_banks[bank])
            if tensor:
                f = folded
                return tensor_decode(
                    q=f["q"], window=window, window_ids=f["swa_indices"],
                    window_lengths=f["swa_lengths"], packed=cache_banks[key][bank],
                    slot_ids=f["physical"], raw_ids=f["raw"], lengths=f["lengths"],
                    freqs=freqs_real, splits=tensor_splits,
                )
            if mode == "remnant":
                return flash_mla.remnant_attention(
                    q, window, swa_indices, swa_lengths, physical, lengths,
                    *cache_banks[key][bank], raw, torch.view_as_real(freqs), None, 512**-0.5, count,
                )
            if real_heads is not None:
                native_q[..., :real_heads, :].copy_(q)
            out, lse = flash_mla.flash_mla_with_kvcache(
                native_q,
                window,
                None,
                None,
                512,
                mla_meta,
                softmax_scale=512**-0.5,
                is_fp8_kvcache=True,
                indices=swa_indices,
                topk_length=swa_lengths,
                extra_topk_length=lengths,
                extra_indices_in_kvcache=physical,
                extra_k_cache=baseline_view(baseline_banks[bank]),
            )
            # Output is [B,Q,H,512] and LSE [B,H,Q].
            return (out, lse) if real_heads is None else (out[:, :, :real_heads], lse[:, :real_heads])

        def call(read=read):
            for bank in range(banks):
                output = read(bank)
            return output

        def reference(mode=mode, key=key):
            dense = decode_baseline(baseline_cache)[:rows] if mode == "baseline" else matched[key]
            return attention_reference(q, swa, dense, physical, lengths)

        def validate(mode=mode, count=count, key=key, read=read, call=call, reference=reference,
                     tensor=tensor):
            configure(mode, count)
            expected = reference()
            restore = (lambda o: unfold_head_groups(*o, groups)) if tensor else (lambda o: o)
            check_output(restore(call()), expected, f"{case.name}/{key}")
            if banks > 1:
                # `call` returned its last copy's output; bank 0 is the checked storage.
                check_output(restore(read(0)), expected, f"{case.name}/{key}")

        kernels = ("attention_kernel",) if mode == "remnant" else ("splitkv", "combine")
        if tensor:
            kernels = ("packed_decode_kernel",) + (
                ("packed_decode_combine_kernel",) if tensor_splits > 1 else ()
            )
        operations.append(
            Operation(
                mode,
                call,
                (
                    x,
                    q,
                    caches,
                    baseline_cache,
                    swa_storage,
                    mla_meta,
                    freqs,
                    physical,
                    raw,
                    lengths,
                    (swa_banks, baseline_banks, cache_banks),
                ),
                validate,
                kernels,
                count,
                label,
                inner_calls=banks,
            )
        )
    if "native" in row_formats:
        operations.append(native_rows_operation(
            case=case, q=q, swa=swa, swa_banks=swa_banks, baseline_cache=baseline_cache,
            swa_indices=swa_indices, swa_lengths=swa_lengths, physical=physical, lengths=lengths,
            rows=rows, groups=groups, splits=tensor_splits, freqs=freqs_real, banks=banks,
        ))
    identity = {
        "common_inputs_sha256": tensor_hash(
            dict(
                x=x,
                weight=weight,
                q=q,
                physical=physical,
                raw=raw,
                lengths=lengths,
                freqs=freqs,
                swa=swa,
            )
        ),
        "packed_bytes_sha256": (
            tensor_hash(dict(buffers=next(iter(caches.values())))) if caches else None
        ),
        "packed_keep_count": keep_count,
        "packed_record_bytes": keep_count + 72,
        "baseline_layout": "unpruned upstream layout",
        "baseline_query_heads": native_q.shape[-2],
        **({"tensor_head_groups": groups} if reader == "tensor" else {}),
        **({"decode_row_formats": list(row_formats)} if row_formats != ("packed",) else {}),
        "page_size": PAGE_SIZE,
        "cache_policy": case.cache_policy,
        "buffer_banks": banks,
    }
    if keep_counts:
        del identity["packed_keep_count"], identity["packed_record_bytes"]
        identity["path_layouts"] = prefill_path_layouts(keep_counts, reader)
    return operations, identity


def tensor_decode(
    *, q, window, window_ids, window_lengths, packed, slot_ids, raw_ids, lengths, freqs, splits
):
    """One packed-row tensor decode launch (and its combine); q holds 16 heads at most."""
    queries, _, heads, _ = q.shape
    out = torch.empty_like(q)
    lse = torch.empty((queries, heads, 1), device="cuda")
    partials = None
    if splits > 1:
        partials = torch.empty((queries, splits, heads, DECODE_PARTIAL), device="cuda")
    PACKED_ROWS_MODULE.packed_rows_decode(
        out, lse, partials, q, window, window_ids, window_lengths,
        *packed, slot_ids, raw_ids, lengths, freqs, None, 512**-0.5,
    )
    return out, lse


def native_rows_operation(
    *, case, q, swa, swa_banks, baseline_cache, swa_indices, swa_lengths, physical, lengths,
    rows, groups, splits, freqs, banks,
) -> Operation:
    """The tensor reader over the stock FP8 C4 rows, isolating the reader from the row format.

    The C4 pages follow the SWA pages in one pool and its rows follow the SWA rows
    in the window list; with a 64-row window that is the packed path's tile walk.
    No packed row is read, so a 64-coordinate placeholder fills those arguments.
    """
    offset = len(swa_banks[0]) * PAGE_SIZE
    pools = [torch.cat((swa_bank, baseline_cache)) for swa_bank in swa_banks]
    window_ids = fold_head_groups(torch.cat((swa_indices, physical + offset), dim=-1), groups)
    window_lengths = fold_head_groups(swa_lengths + lengths, groups)
    folded_q = fold_head_groups(q, groups)
    empty = torch.zeros((len(window_ids), 1, 1), device="cuda", dtype=torch.int32)
    placeholder = packed_storage(PAGE_SIZE, 64)

    def read(bank):
        return tensor_decode(
            q=folded_q, window=baseline_view(pools[bank]), window_ids=window_ids,
            window_lengths=window_lengths, packed=placeholder, slot_ids=empty, raw_ids=empty,
            lengths=empty[:, 0, 0], freqs=freqs, splits=splits,
        )

    def call():
        for bank in range(banks):
            output = read(bank)
        return output

    def validate():
        configure("remnant", 64)
        expected = attention_reference(q, swa, decode_baseline(baseline_cache)[:rows], physical, lengths)
        check_output(unfold_head_groups(*call(), groups), expected, f"{case.name}/native-rows")
        if banks > 1:
            check_output(unfold_head_groups(*read(0), groups), expected, f"{case.name}/native-rows")

    kernels = ("packed_decode_kernel",) + (("packed_decode_combine_kernel",) if splits > 1 else ())
    return Operation(
        "remnant", call, (pools, window_ids, window_lengths, folded_q, empty, placeholder),
        validate, kernels, 64, "native-rows", inner_calls=banks,
    )


def store_inputs(case: StoreCase, seed: int):
    """Layout lists, FP32 latents [rows, 512], norm weight, slots and plan of one store case."""
    seq, ragged, locations = store_layout(case, seed)
    rng = torch.Generator(device="cuda").manual_seed(case_seed(case, seed))
    x = torch.randn((case.rows, 512), device="cuda", dtype=torch.float32, generator=rng)
    weight = torch.linspace(0.5, 1.5, 512, device="cuda", dtype=torch.float32)
    loc = torch.tensor(locations, device="cuda", dtype=torch.int64)
    return seq, ragged, locations, x, weight, loc, plan(seq, ragged, case.phase)


def store_operations(
    case: StoreCase,
    seed: int,
    keep_count: int = 256,
    modes: tuple[str, ...] | None = None,
) -> tuple[list[Operation], dict]:
    modes = benchmark_modes(keep_count, None if modes is None else ",".join(modes))
    seq, ragged, locations, x, weight, loc, metadata = store_inputs(case, seed)
    destinations = [
        locations[i if case.phase == "decode" else ragged[i]] for i in range(case.rows)
    ]
    valid = [
        i
        for i, s in enumerate(seq)
        if s >= 0 and (case.phase == "prefill" or s % 4 == 0) and destinations[i] >= 0
    ]
    # baseline's API accepts only valid destinations. Represent identical skipped
    # writes in its plan, before timing, without passing negative pointers.
    baseline_seq = [
        s if destinations[i] >= 0 else (5 if case.phase == "decode" else -1)
        for i, s in enumerate(seq)
    ]
    if case.phase == "decode":
        baseline_seq = [5 if s < 0 else s for s in baseline_seq]
    baseline_plan = plan(baseline_seq, ragged, case.phase)
    baseline_loc = loc.clamp_min(0)
    freqs = frequencies(max(4, max(seq) + 1))
    capacity = case.rows + 7
    baseline_cache = baseline_storage(capacity)
    caches = {m: packed_storage(capacity, keep_count) for m in modes if m != "baseline"}
    expected_packed = (
        pack_rows_ref(
            x, topmag_keep_mask(x, keep_count / 512), weight, EPS, keep_count=keep_count
        )
        if caches
        else None
    )
    operations = []
    for mode in modes:

        def call(mode=mode):
            if mode == "baseline":
                baseline_write(x, weight, baseline_plan, baseline_loc, freqs, baseline_cache)
                return baseline_cache
            packed_write(mode, x, weight, metadata, loc, caches[mode])
            return caches[mode]

        def validate(mode=mode, call=call):
            configure(mode, keep_count)
            call()
            if valid:
                ids = torch.tensor(valid, device="cuda", dtype=torch.long)
                dest = torch.tensor(
                    [destinations[i] for i in valid], device="cuda", dtype=torch.long
                )
                if mode == "baseline":
                    check_baseline_storage(
                        baseline_cache,
                        x[ids],
                        weight,
                        torch.tensor(
                            [max(seq[i] - 4, 0) for i in valid], device="cuda"
                        ),
                        freqs,
                        case.name + "/baseline",
                        dest,
                    )
                else:
                    actual = tuple(
                        indexed_rows(t.flatten(0, 1), dest) for t in caches[mode]
                    )
                    assert torch.equal(
                        actual[1], indexed_rows(expected_packed[1], ids)
                    ), f"{case.name}/{mode}: selection differs"
                    check_fp8_storage(
                        unpack_rows_ref(*actual),
                        actual[2],
                        x[ids],
                        weight,
                        EPS,
                        case.name + "/" + mode,
                        topmag_keep_mask(x[ids], keep_count / 512),
                    )
            written = set(destinations[i] for i in valid)
            untouched = [i for i in range(capacity) if i not in written]
            if untouched:
                if mode == "baseline":
                    assert (
                        torch.count_nonzero(decode_baseline(baseline_cache)[untouched]) == 0
                    )
                else:
                    for t in caches[mode]:
                        assert (
                            torch.count_nonzero(
                                indexed_rows(t.flatten(0, 1), untouched).view(
                                    torch.uint8
                                )
                            )
                            == 0
                        )

        kernels = ("store_c4_kernel",) if mode == "remnant" else ("fused_norm_rope_flashmla",)
        operations.append(
            Operation(
                mode,
                call,
                (
                    x,
                    weight,
                    metadata,
                    baseline_plan,
                    baseline_cache,
                    caches,
                    freqs,
                    loc,
                    baseline_loc,
                ),
                validate,
                kernels,
                keep_count,
            )
        )
    for op in operations:
        op.validate()
    return operations, {
        "common_inputs_sha256": tensor_hash(
            dict(x=x, weight=weight, plan=metadata[1], locations=loc, freqs=freqs)
        ),
        "valid_store_rows": len(valid),
        "capacity_rows": capacity,
        "packed_keep_count": keep_count,
        "packed_record_bytes": keep_count + 72,
        "dtype": "float32",
        "baseline_invalid_destinations": "represented by skipped plan entries before timing",
    }


def rotation_mask(seed: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Stand-in for one trained layer: FP32 encoder and decoder [448, 448], score bias [512]."""
    generator = torch.Generator().manual_seed(seed)
    decoder = torch.linalg.qr(
        torch.randn(448, 448, generator=generator, dtype=torch.float64)
    )[0].float()
    # QR returns a transposed view; a loaded profile's decoder is row-major.
    decoder = decoder.contiguous()
    encoder = decoder.T + 0.02 * torch.randn(448, 448, generator=generator)
    bias = 0.5 * torch.randn(512, generator=generator)
    return encoder.cuda(), decoder.cuda(), bias.cuda()


def check_rotation_rows(buffers, expected, rows: int, name: str) -> None:
    """Stored rotation rows against the Torch reference; an all_valid case fills slots in order."""
    actual = tuple(plane.flatten(0, 1)[:rows] for plane in buffers)
    same = (actual[1].view(torch.int64) == expected[1].view(torch.int64)).all(-1)
    # The kernel sums a feature in another order than the reference, so two
    # scores within 1e-6 may swap, and a value may land one E4M3 step away.
    assert float(same.float().mean()) > 0.99, f"{name}: selection differs"
    torch.testing.assert_close(
        unpack_rows_ref(*(indexed_rows(plane, same) for plane in actual)).float(),
        unpack_rows_ref(*(indexed_rows(plane, same) for plane in expected)).float(),
        rtol=0.13,
        atol=1e-2,
    )


def rotation_store_operations(case: StoreCase, seed: int) -> tuple[list[Operation], dict]:
    """A rotation-mask layer's compressed-row write beside the baseline and top-magnitude 256."""
    if case.layout == "window":
        return window_store_operations(case, seed)
    operations, identity = store_operations(case, seed)
    operations[1].label = "packed256"
    _, _, _, x, weight, loc, metadata = store_inputs(case, seed)
    encoder, _, bias = rotation_mask(case_seed(case, seed))
    matrix = write_encoder(encoder=encoder, norm_weight=weight)
    selection = bias.exp()
    # Decode computes features in a launch of its own; prefill uses a GEMM.
    kernels = ("store_rotation_rows_kernel",)
    if case.phase == "decode":
        kernels = ("encode_rotation_rows_kernel", *kernels)
    # A decode step reads every layer's weights between two writes of one layer,
    # so a timed decode write takes the encoder from a different copy each time.
    banks = ROTATION_WEIGHT_BANKS if case.phase == "decode" else 1
    matrices = [matrix] + [matrix.clone() for _ in range(banks - 1)]
    for op in operations:
        op.call, op.inner_calls = repeated(op.call, banks), banks
    for count in ROTATION_KEEP_COUNTS:
        buffers = packed_storage(case.rows, count)

        def call(buffers=buffers):
            for bank in matrices:
                _store_rotation_mask_rows(
                    latent=x,
                    eps=EPS,
                    plan=metadata,
                    out_loc=loc,
                    encoder=bank,
                    selection=selection,
                    buffers=buffers,
                )
            return buffers

        def validate(count=count, call=call, buffers=buffers):
            call()
            expected = rotation_pack_rows_ref(
                x, weight, EPS, encoder, bias, keep_count=count
            )
            check_rotation_rows(
                buffers, expected, case.rows, f"{case.name}/rotation{count}"
            )

        validate()
        operations.append(
            Operation(
                "remnant",
                call,
                (x, weight, metadata, loc, matrices, selection, buffers),
                validate,
                kernels,
                count,
                f"rotation{count}",
                inner_calls=banks,
            )
        )
    identity["path_layouts"] = {
        f"rotation{count}": {
            "implementation": "rotation-mask row writer",
            "packed_keep_count": count,
            "record_bytes": count + 72,
        }
        for count in ROTATION_KEEP_COUNTS
    }
    # A prefill chunk is timed warm: its rows and host launches bound it.
    identity["cache_state"] = "cold weights" if banks > 1 else "warm"
    identity["weight_banks"] = banks
    return operations, identity


def window_pool(storage: torch.Tensor, decoder: torch.Tensor | None):
    """A pool owning one layer's window pages, so the timed call is the serving method."""
    pool = object.__new__(DeepSeekV4TokenToKVPool)
    pool.uniform_fp8 = False
    pool.swa_page_size = WINDOW_PAGE_SIZE
    pool.kv_layout = KVLayout.V4
    pool.window_decoders = {} if decoder is None else {0: decoder}
    pool.get_swa_raw_buffer = lambda layer_id: storage
    return pool


def check_window_rows(storage, keys, decoder, name: str) -> None:
    """Stored window rows against FP32 keys [rows, 512], in the model basis."""
    stored = decode_baseline(storage, WINDOW_PAGE_SIZE)[: len(keys)]
    nope = stored[:, :448] if decoder is None else stored[:, :448] @ decoder.T
    error = (nope - keys[:, :448]).norm(dim=-1) / keys[:, :448].norm(dim=-1)
    # E4M3 keeps 3 mantissa bits, about 3% of a row's norm.
    assert float(error.max()) < 0.05, f"{name}: window rows differ"
    torch.testing.assert_close(stored[:, 448:], keys[:, 448:], atol=ATOL, rtol=RTOL)


def window_store_operations(case: StoreCase, seed: int) -> tuple[list[Operation], dict]:
    """Window-row writes, one row per token: the stock fused write beside a rotation layer's."""
    rng = torch.Generator(device="cuda").manual_seed(case_seed(case, seed))
    kv = torch.randn((case.rows, 512), device="cuda", generator=rng).to(torch.bfloat16)
    weight = torch.linspace(0.5, 1.5, 512, device="cuda").to(torch.bfloat16)
    positions = torch.arange(case.rows, device="cuda") + 4
    loc = torch.arange(case.rows, device="cuda", dtype=torch.int32)
    freqs = frequencies(case.rows + 4)
    _, decoder, _ = rotation_mask(case_seed(case, seed))
    row = kv.float()
    normed = row * torch.rsqrt(row.square().mean(-1, keepdim=True) + EPS) * weight.float()
    keys = rotate_tail(normed, positions, freqs)
    operations = []
    # As for compressed rows: a timed decode write takes a cold decoder.
    banks = ROTATION_WEIGHT_BANKS if case.phase == "decode" else 1
    for key, basis in (("baseline", None), ("rotation", decoder)):
        storage = baseline_storage(case.rows, WINDOW_PAGE_SIZE)
        if basis is None:
            pools = [window_pool(storage, None)] * banks
        else:
            pools = [window_pool(storage, basis.clone()) for _ in range(banks)]

        def call(pools=pools, storage=storage):
            for pool in pools:
                pool.set_swa_key_buffer_radix_fused_norm_rope(
                    layer_id=0,
                    swa_loc=loc,
                    kv=kv,
                    kv_weight=weight,
                    eps=EPS,
                    freqs_cis=freqs,
                    positions=positions,
                )
            return storage

        def validate(key=key, basis=basis, call=call, storage=storage):
            call()
            check_window_rows(storage, keys, basis, f"{case.name}/{key}")

        validate()
        kernels = (
            ("fused_k_norm_rope_flashmla",)
            if key == "baseline"
            else ("store_rotated_window_rows_kernel",)
            if case.rows <= ROTATED_WINDOW_KERNEL_MAX_ROWS
            else ("fused_norm_rope", "store_rotated_window_values_kernel")
        )
        operations.append(
            Operation(
                "baseline" if key == "baseline" else "remnant",
                call,
                (kv, weight, positions, loc, freqs, pools, storage),
                validate,
                kernels,
                label=key,
                inner_calls=banks,
            )
        )
    return operations, {
        "common_inputs_sha256": tensor_hash(
            dict(kv=kv, weight=weight, positions=positions, locations=loc, freqs=freqs)
        ),
        "window_rows": case.rows,
        "page_size": WINDOW_PAGE_SIZE,
        "dtype": "bfloat16",
        "path_layouts": {
            key: {"implementation": text, "record_bytes": 584, "packed_keep_count": 512}
            for key, text in (
                ("baseline", "stock fused norm, RoPE and store"),
                ("rotation", "one launch for a decode batch, else norm, GEMM and store"),
            )
        },
        "cache_state": "cold weights" if banks > 1 else "warm",
        "weight_banks": banks,
    }


def check_expanded_rows(actual: torch.Tensor, expected: torch.Tensor, name: str) -> None:
    """Expanded BF16 [rows,512] against the Torch decode of the same packed rows."""
    actual = actual.float()
    if not torch.equal(actual[:, :448], expected[:, :448]):
        raise AssertionError(f"{name}: expanded coordinates differ from the row decode")
    # The kernel rounds one fused multiply-add; Torch rounds a complex product.
    torch.testing.assert_close(
        actual[:, 448:], expected[:, 448:], rtol=2**-7, atol=1e-5, msg=f"{name}: rotated tail"
    )


def prefill_compressed_selection(selected, physical, available):
    """Build matching [query, 1, top-k] raw/physical IDs and int32 live lengths."""
    raw_ids = selected.unsqueeze(1)
    compressed_ids = physical[raw_ids.long().clamp_min(0)]
    compressed_ids.masked_fill_(raw_ids < 0, -1)
    return raw_ids, compressed_ids, available.clamp_max(selected.shape[-1])


def prefill_read_operations(
    case: PrefillReadCase,
    seed: int,
    keep_counts: tuple[int, ...] = PREFILL_KEEP_COUNTS,
    reader: str = "scalar",
) -> tuple[list[Operation], dict]:
    """Production C4/SWA preparation and sparse prefill, with variant-owned banks.

    Queries are BF16 [Q,H,512]. C4 rows are raw FP32 [S//4,512], stored in
    shuffled physical slots; raw IDs retain their logical RoPE positions.
    Each bank owns its persistent caches and BF16 [C4+SWA,1,512] workspace.
    Four rotating banks approximate a larger working set, without a timed flush.
    """
    from sglang.kernels.ops.attention.dsv4.dequant_k_cache import (
        dequantize_k_cache_paged,
    )
    from sglang.srt.layers.attention.dsv4.sparse_prefill_utils import (
        combine_topk_swa_indices,
    )

    rng = torch.Generator(device="cuda").manual_seed(case_seed(case, seed))
    rows = case.history_length // 4
    swa_rows = case.query_length + case.swa_length - 1
    x = torch.randn((rows, 512), device="cuda", dtype=torch.float32, generator=rng)
    weight = torch.linspace(0.5, 1.5, 512, device="cuda", dtype=torch.float32)
    q = torch.randn(
        (case.query_length, case.heads, 512),
        device="cuda",
        dtype=torch.bfloat16,
        generator=rng,
    )
    freqs = frequencies(case.history_length + 4)
    raw = torch.arange(rows, device="cuda", dtype=torch.int32)
    physical = torch.randperm(rows, device="cuda", generator=rng).to(torch.int32)
    metadata = plan((raw + 1) * 4, raw, "prefill")
    baseline = baseline_storage(rows)
    baseline_write(x, weight, metadata, physical.long(), freqs, baseline)
    check_baseline_storage(
        baseline, x, weight, raw * 4, freqs, case.name + "/baseline", physical.long()
    )
    swa_x = torch.randn(
        (swa_rows, 512), device="cuda", dtype=torch.float32, generator=rng
    )
    swa_positions = torch.arange(
        case.history_length - swa_rows,
        case.history_length,
        device="cuda",
        dtype=torch.int32,
    )
    swa_plan = plan(swa_positions + 4, torch.arange(swa_rows, device="cuda"), "prefill")
    swa_source = baseline_storage(swa_rows)
    baseline_write(
        swa_x,
        weight,
        swa_plan,
        torch.arange(swa_rows, device="cuda"),
        freqs,
        swa_source,
    )
    check_baseline_storage(
        swa_source, swa_x, weight, swa_positions, freqs, case.name + "/swa"
    )
    swa_source = repage_baseline(swa_source, swa_rows, case.swa_page_size)
    swa_expected = decode_baseline(swa_source, case.swa_page_size)[:swa_rows]
    swa_ids = torch.arange(swa_rows, device="cuda", dtype=torch.int32)
    positions = torch.arange(
        case.history_length - case.query_length,
        case.history_length,
        device="cuda",
        dtype=torch.int32,
    )
    available = ((positions + 1) // 4).clamp_max(rows)
    selected = torch.randint(
        0,
        rows,
        (case.query_length, case.topk),
        device="cuda",
        dtype=torch.int32,
        generator=rng,
    )
    selected = (selected.long() % available[:, None]).to(torch.int32)
    combined, lengths = combine_topk_swa_indices(
        topk_indices=selected,
        query_pos=positions,
        query_start_loc=torch.tensor(
            [0, case.query_length], device="cuda", dtype=torch.int32
        ),
        seq_lens=torch.tensor([case.history_length], device="cuda", dtype=torch.int32),
        gather_lens=torch.tensor([swa_rows], device="cuda", dtype=torch.int32),
        compressed_base=torch.tensor([0], device="cuda", dtype=torch.int32),
        swa_base=torch.tensor([rows], device="cuda", dtype=torch.int32),
        window_size=case.swa_length,
        compress_ratio=4,
        topk=case.topk,
    )
    raw_ids, compressed_ids, compressed_lengths = prefill_compressed_selection(
        selected, physical, available
    )
    indices = combined[:, None].contiguous()
    sink = torch.linspace(-1, 1, case.heads, device="cuda", dtype=torch.float32)
    sample_ids = (
        torch.linspace(
            0, case.query_length - 1, min(8, case.query_length), device="cuda"
        )
        .long()
        .unique()
    )
    banks = 4 if case.cache_policy == "rotating" else 1
    common_hash = tensor_hash(
        dict(
            x=x,
            weight=weight,
            q=q,
            physical=physical,
            raw=raw,
            freqs=freqs,
            swa=swa_expected,
            indices=indices,
            lengths=lengths,
            compressed_ids=compressed_ids,
            compressed_lengths=compressed_lengths,
            sink=sink,
        )
    )
    operations = []
    native_q, native_sink, real_heads = native_query(q, sink)
    freqs_real = torch.view_as_real(freqs)
    for label, layout in prefill_path_layouts(keep_counts, reader).items():
        mode = layout["implementation"]
        keep_count = layout["packed_keep_count"] or 256
        # Both read through the stock kernel's BF16 [C4+SWA,1,512] workspace.
        stock = mode == "baseline" or reader == "expand"
        configure(mode, keep_count)
        if mode == "baseline":
            source = baseline
            expected_c4 = decode_baseline(baseline)[physical.long()]
        else:
            source = packed_storage(rows, keep_count)
            packed_write("remnant", x, weight, metadata, physical.long(), source)
            actual = tuple(
                indexed_rows(t.flatten(0, 1), physical.long()) for t in source
            )
            mask = topmag_keep_mask(x, keep_count / 512)
            expected = pack_rows_ref(x, mask, weight, EPS, keep_count=keep_count)
            assert torch.equal(actual[1], expected[1]), (
                f"{case.name}/{label}: selection differs"
            )
            decoded = unpack_rows_ref(*actual)
            check_fp8_storage(
                decoded, actual[2], x, weight, EPS, case.name + "/" + label, mask
            )
            expected_c4 = rotate_tail(decoded, raw * 4, freqs)
        expected_workspace = torch.cat((expected_c4, swa_expected), dim=0)
        sources = [
            (
                source
                if i == 0
                else (
                    source.clone()
                    if mode == "baseline"
                    else tuple(t.clone() for t in source)
                )
            )
            for i in range(banks)
        ]
        swa_sources = [swa_source.clone() for _ in range(banks)]
        workspaces = (
            [torch.empty((rows + swa_rows, 1, 512), device="cuda", dtype=torch.bfloat16) for _ in range(banks)]
            if stock else []
        )
        # The stock gather combines logical C4 and SWA IDs. The packed kernel
        # takes physical pages and retains separate raw IDs for C4 RoPE.
        local_ids = (torch.arange(case.query_length, device="cuda", dtype=torch.int32)[:, None]
                     + torch.arange(case.swa_length, device="cuda", dtype=torch.int32))[:, None]
        local_views = [baseline_view(src, case.swa_page_size) for src in swa_sources]
        cursor = [0]

        def call(mode=mode, sources=sources, local_views=local_views, swa_sources=swa_sources,
                 workspaces=workspaces, keep_count=keep_count, cursor=cursor, stock=stock):
            bank = cursor[0] % banks
            cursor[0] += 1
            if stock:
                workspace = workspaces[bank]
                if mode == "baseline":
                    dequantize_k_cache_paged(sources[bank], physical, PAGE_SIZE, out=workspace[:rows])
                else:
                    PACKED_ROWS_MODULE.expand_packed_rows(
                        workspace[:rows], *sources[bank], physical, raw, freqs_real)
                dequantize_k_cache_paged(swa_sources[bank], swa_ids, case.swa_page_size, out=workspace[rows:])
                if real_heads is not None:
                    native_q[:, :real_heads].copy_(q)
                result = flash_mla.flash_mla_sparse_fwd(
                    native_q, workspace, indices, 512**-0.5, 512, native_sink, lengths)
                # Output is [Q,H,512]; maximum logits and LSE are [Q,H].
                return result if real_heads is None else tuple(t[:, :real_heads] for t in result)
            return flash_mla.remnant_attention(
                q[:, None],
                local_views[bank],
                local_ids,
                None,
                compressed_ids,
                compressed_lengths,
                *sources[bank],
                raw_ids,
                torch.view_as_real(freqs),
                sink,
                512**-0.5,
                keep_count,
            )

        def validate(mode=mode, call=call, cursor=cursor, expected_workspace=expected_workspace,
                     stock=stock, workspaces=workspaces, label=label):
            ids = indices[sample_ids, 0].long()
            valid = (torch.arange(ids.shape[1], device="cuda") < lengths[sample_ids, None]) & (ids >= 0)
            kv = expected_workspace[ids.clamp_min(0)].float()
            scores = torch.einsum("qhd,qkd->qhk", q[sample_ids].float(), kv) * 512**-0.5
            scores.masked_fill_(~valid[:, None], -torch.inf)
            lse = scores.logsumexp(-1)
            probs = (scores - torch.logaddexp(lse, sink)[..., None]).exp()
            expected = torch.einsum("qhk,qkd->qhd", probs, kv).bfloat16()
            for _ in range(banks):
                bank = cursor[0] % banks
                result = call()
                if stock and mode != "baseline":
                    check_expanded_rows(workspaces[bank][:rows, 0], expected_workspace[:rows], label)
                if stock:
                    out, max_logits, logs = result
                    torch.testing.assert_close(max_logits[sample_ids], scores.amax(-1) / math.log(2), atol=ATOL, rtol=RTOL)
                    torch.testing.assert_close(logs[sample_ids], lse / math.log(2), atol=ATOL, rtol=RTOL)
                else:
                    out, logs = result
                    out = out[:, 0]
                    torch.testing.assert_close(logs[sample_ids, :, 0], lse, atol=ATOL, rtol=RTOL)
                torch.testing.assert_close(out[sample_ids], expected, atol=ATOL, rtol=RTOL)
            cursor[0] = 0

        kernels = ("dequantize_k_cache_paged", "sparse_attn_fwd_kernel") if stock else ("attention_kernel",)
        if stock and mode != "baseline":
            kernels = ("expand_packed_rows_kernel", *kernels)
        operations.append(Operation(mode, call, (sources, swa_sources, workspaces), validate, kernels,
                                    keep_count=keep_count, label=label))
    return operations, {
        "common_inputs_sha256": common_hash,
        "prefill_backend": PREFILL_BACKEND,
        "path_layouts": prefill_path_layouts(keep_counts, reader),
        "baseline_query_heads": native_q.shape[-2],
        "c4_rows": rows, "swa_rows": swa_rows, "cache_policy": case.cache_policy, "buffer_banks": banks,
        "workspace_bytes": {
            "baseline": (rows + swa_rows) * 1024,
            "remnant": (rows + swa_rows) * 1024 if reader == "expand" else 0,
        },
        "validation": {"sampled_query_ids": sample_ids.tolist(), "attention_reference": "Torch softmax including sink"},
    }


def capture(op: Operation, warmup: int) -> tuple[torch.cuda.CUDAGraph, object]:
    configure(op.mode, op.keep_count)
    for _ in range(max(3, warmup)):
        op.call()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        output = op.call()
    graph.replay()
    torch.cuda.synchronize()
    if op.validate_output is not None:
        op.validate_output(output)
    else:
        op.validate()
    return graph, output


def time_case(case, operations: list[Operation], args) -> dict:
    graph_mode = isinstance(case, DecodeCase) or case.phase == "decode"
    inner_calls = {op.inner_calls for op in operations}
    if len(inner_calls) != 1:
        raise ValueError("the operations of a case must perform equally many inner calls")
    inner_calls = inner_calls.pop()
    # A sample still covers about the requested number of kernel calls.
    repeats = max(1, (args.repeats if graph_mode else args.prefill_repeats) // inner_calls)
    calls, retained = {}, []
    for op in operations:
        op.validate()
        if graph_mode:
            graph, output = capture(op, args.warmup)
            calls[op.key] = graph.replay
            retained.append((graph, output, op))
        else:
            configure(op.mode, op.keep_count)
            for _ in range(args.warmup):
                op.call()
            calls[op.key] = op.call
    by_key = {op.key: op for op in operations}
    samples, _ = paired_samples(
        calls,
        args.rounds,
        case_seed(case, args.seed),
        repeats,
        before=lambda key: configure(by_key[key].mode, by_key[key].keep_count),
        balanced=args.round_order == "balanced",
        sample=lambda call, count: measure(call, count) / inner_calls,
    )
    for op in operations:
        op.validate()
    for _, output, op in retained:
        if op.validate_output is not None:
            op.validate_output(output)
    return {
        "execution": "cuda_graph" if graph_mode else "eager",
        "repeats": repeats,
        **({"inner_calls": inner_calls} if inner_calls > 1 else {}),
        "paths": {m: summary(v) for m, v in samples.items()},
        "paired_ratios": paired_ratios(samples),
    }


def profile_case(case, op: Operation, args) -> dict:
    op.validate()
    configure(op.mode, op.keep_count)
    for _ in range(max(3, args.warmup)):
        op.call()
    torch.cuda.synchronize()
    start = torch.cuda.cudart().cudaProfilerStart()
    if (start[0] if isinstance(start, tuple) else start) != 0:
        raise RuntimeError("cudaProfilerStart failed")
    capture_range = f"remnant_{case.name}_{op.key}"
    try:
        # NVTX identifies each operation inside a batched application replay.
        # It wraps only the warmed operation, never fixture setup/validation.
        context = (
            torch.cuda.nvtx.range(capture_range)
            if isinstance(case, PrefillReadCase)
            else nullcontext()
        )
        with context:
            output = op.call()
            torch.cuda.synchronize()
    finally:
        stop = torch.cuda.cudart().cudaProfilerStop()
        if (stop[0] if isinstance(stop, tuple) else stop) != 0:
            raise RuntimeError("cudaProfilerStop failed")
    op.validate()
    minimum_launches = {}
    forbidden_launches = []
    if isinstance(case, PrefillReadCase):
        if op.mode == "baseline":
            # Both output log conversions belong to the stock complete call.
            minimum_launches = {
                "dequantize_k_cache_paged": 2,
                "sparse_attn_fwd_kernel": 1,
                "elementwise.*MulFunctor": 2,
            }
        else:
            minimum_launches = {"attention_kernel": 1}
            forbidden_launches = [
                "dequantize_k_cache_paged",
                "sparse_attn_fwd_kernel",
                "elementwise.*MulFunctor",
                "packed_to_native|unpack|reconstruct",
            ]
    return {
        "execution": "profiled_eager",
        "mode": op.mode,
        "path": op.key,
        "keep_count": op.keep_count,
        "calls": 1,
        "capture_range": capture_range,
        "expected_kernels": op.expected_kernels,
        "minimum_launches": minimum_launches,
        "forbidden_launches": forbidden_launches,
        "acceptance_timing": False,
    }


def source_manifest() -> dict:
    import sglang.benchmark.remnant.cases as cases_module
    import sglang.benchmark.remnant.quantization as quantization_module
    import sglang.kernels.ops.attention.dsv4.compress as compress_module
    import sglang.srt.remnant.config as config_module
    from sglang.kernels.ops.attention.dsv4 import (
        dequant_k_cache,
        sparse_prefill_kernels,
    )
    from sglang.srt.layers.attention.dsv4 import sparse_prefill_utils

    roots = [
        Path(config_module.__file__).parent,
        Path(compress_module.__file__).parents[3] / "jit",
    ]
    files = [
        Path(__file__),
        Path(cases_module.__file__),
        Path(quantization_module.__file__),
        Path(compress_module.__file__),
        Path(flash_mla.__file__),
        Path(dequant_k_cache.__file__),
        Path(sparse_prefill_kernels.__file__),
        Path(sparse_prefill_utils.__file__),
    ]
    for root in roots:
        files += [
            p
            for p in root.rglob("*")
            if p.is_file() and p.suffix in {".py", ".cu", ".cuh", ".h", ".hpp"}
        ]
    sources = {
        str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(set(files))
    }
    binaries = {}
    for name, module in tuple(sys.modules.items()):
        path = getattr(module, "__file__", None)
        if (
            name.startswith(("sgl_kernel", "flash_mla"))
            and path
            and path.endswith(".so")
        ):
            binaries[path] = hashlib.sha256(Path(path).read_bytes()).hexdigest()
    return {
        "revisions": {
            k: os.environ.get("REMNANT_" + k.upper() + "_SHA", "unknown")
            for k in ("parent", "sglang", "flashmla")
        },
        "sources": sources,
        "binaries": binaries,
        "compiled_build": (
            json.loads(Path(os.environ["REMNANT_BUILD_MANIFEST_PATH"]).read_text())
            if "REMNANT_BUILD_MANIFEST_PATH" in os.environ
            else {}
        ),
    }


def main() -> None:
    args = parser().parse_args()
    cases = selected_cases(args)
    is_prefill = args.suite == "prefill-read"
    is_fp4 = args.suite == "v41-fp4-decode"
    is_rotation = args.suite == "rotation-store"
    fixed_paths = is_prefill or is_rotation
    modes = (
        FP4_DECODE_MODES
        if is_fp4
        else (() if fixed_paths else benchmark_modes(args.keep_count, args.modes))
    )
    if not fixed_paths:
        args.modes = ",".join(modes)
    if args.check_imports:
        if is_fp4:
            upstream_baseline_control()

        flash_mla.verify_remnant_kernels()
        if is_prefill and not hasattr(torch.ops.sgl_kernel, "sparse_prefill_fwd"):
            raise RuntimeError("verified sparse prefill operator is missing")
        if args.baseline_store_library:
            from tvm_ffi import load_module

            module = load_module(args.baseline_store_library)
            if not callable(module.forward):
                raise RuntimeError(
                    "baseline CPU binary lacks production forward entry point"
                )
        if args.packed_rows_library:
            from tvm_ffi import load_module

            rows_module = load_module(args.packed_rows_library)
            if not callable(rows_module.expand_packed_rows) or not callable(
                rows_module.packed_rows_decode
            ):
                raise RuntimeError("packed-row CPU binary lacks a reader entry point")
        print(json.dumps({"protocol": PROTOCOL, "cases": len(cases), "modes": modes}))
        return
    if (
        not torch.cuda.is_available()
        or torch.cuda.get_device_capability() != (9, 0)
        or "H100" not in torch.cuda.get_device_name()
    ):
        raise RuntimeError("Requires one H100/SM90")
    global BASELINE_STORE_MODULE
    if not args.baseline_store_library or not Path(args.baseline_store_library).is_file():
        raise RuntimeError(
            "--baseline-store-library must point to the CPU-built baseline store library"
        )
    from tvm_ffi import load_module

    BASELINE_STORE_MODULE = load_module(args.baseline_store_library)
    if args.prefill_reader == "expand" or args.decode_reader == "tensor":
        global PACKED_ROWS_MODULE
        if not args.packed_rows_library or not Path(args.packed_rows_library).is_file():
            raise RuntimeError(
                "the expand and tensor readers need the CPU-built --packed-rows-library"
            )
        PACKED_ROWS_MODULE = load_module(args.packed_rows_library)
    stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    base = Path(args.output or f"microbench-{stamp}").with_suffix("")
    if is_prefill:
        args.prefill_backend = PREFILL_BACKEND
    replay_payload = None
    if base.with_suffix(".json").exists() or base.with_suffix(".csv").exists():
        if not base.with_suffix(".json").is_file():
            raise FileExistsError(f"refusing to overwrite {base}")
        replay_payload = json.loads(base.with_suffix(".json").read_text())
        verify_profile_replay(replay_payload, vars(args))
        if replay_payload.get("matrix_sha256") != matrix_digest(cases) or [
            r["name"] for r in replay_payload["cases"]
        ] != [c.name for c in cases]:
            raise RuntimeError("Profiler application replay matrix changed")
        for path, digest in replay_payload.get("source", {}).get("sources", {}).items():
            if hashlib.sha256(Path(path).read_bytes()).hexdigest() != digest:
                raise RuntimeError(
                    f"Profiler application replay source changed: {path}"
                )
        for path, digest in (
            replay_payload.get("source", {}).get("binaries", {}).items()
        ):
            if hashlib.sha256(Path(path).read_bytes()).hexdigest() != digest:
                raise RuntimeError(
                    f"Profiler application replay binary changed: {path}"
                )
    can_write = replay_payload is None
    payload = {
        "schema_version": RESULT_SCHEMA_VERSION,
        "protocol": FP4_DECODE_PROTOCOL
        if is_fp4
        else (
            PREFILL_PROTOCOL
            if is_prefill
            else (ROTATION_STORE_PROTOCOL if is_rotation else PROTOCOL)
        ),
        "config": vars(args),
        "matrix_sha256": matrix_digest(cases),
        "environment": {
            "device": torch.cuda.get_device_name(),
            "capability": list(torch.cuda.get_device_capability()),
            "python": sys.version,
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "tvm_ffi": importlib.metadata.version("apache-tvm-ffi"),
        },
        "scope": (
            "model-free complete C4/SWA prefill with stock or packed page reads"
            if is_prefill
            else (
                "model-free writes of a rotation-mask layer; compressed rows and window rows measured separately"
                if is_rotation
                else "model-free production functions; decode and post-compressor store measured separately"
            )
        ),
        "started_at": stamp,
        "cases": [],
        "status": "running",
    }
    try:
        with torch.inference_mode():
            for case in cases:
                factory = (
                    prefill_read_operations
                    if isinstance(case, PrefillReadCase)
                    else (
                        (
                            fp4_decode_operations
                            if isinstance(case, FP4DecodeCase)
                            else decode_operations
                        )
                        if isinstance(case, DecodeCase)
                        else (rotation_store_operations if is_rotation else store_operations)
                    )
                )
                record = {
                    "suite": case_suite(case),
                    "name": case.name,
                    "case": asdict(case),
                    "valid": False,
                }
                payload["cases"].append(record)
                if can_write:
                    write_results(payload, base)
                if is_prefill:
                    operations, identity = factory(
                        case, args.seed, parse_prefill_keep_counts(args.prefill_keep_counts),
                        args.prefill_reader,
                    )
                elif factory is decode_operations:
                    operations, identity = factory(
                        case, args.seed, args.keep_count, modes, args.decode_reader,
                        parse_keep_counts(args.decode_keep_counts, "--decode-keep-counts")
                        if args.decode_keep_counts
                        else (),
                        parse_decode_row_formats(args.decode_row_formats),
                    )
                elif is_rotation:
                    operations, identity = factory(case, args.seed)
                else:
                    operations, identity = factory(case, args.seed, args.keep_count, modes)
                record.update(identity)
                if replay_payload is not None:
                    prior = next(
                        (r for r in replay_payload["cases"] if r["name"] == case.name),
                        None,
                    )
                    if (
                        prior is None
                        or identity["common_inputs_sha256"]
                        != prior["common_inputs_sha256"]
                    ):
                        raise RuntimeError(
                            "Profiler application replay input hash changed"
                        )
                    can_write = True
                if args.profile_mode or args.profile_path:
                    record.update(
                        profile_case(
                            case,
                            next(
                                o
                                for o in operations
                                if (
                                    o.key == args.profile_path
                                    if is_prefill
                                    else o.mode == args.profile_mode
                                )
                            ),
                            args,
                        )
                    )
                else:
                    record.update(time_case(case, operations, args))
                record["valid"] = True
                write_results(payload, base)
                print(
                    json.dumps(
                        {k: record[k] for k in ("suite", "name", "valid", "execution")}
                    ),
                    flush=True,
                )
        payload["status"] = "passed"
    except BaseException as e:
        payload.update(status="failed", error=repr(e))
        raise
    finally:
        configure("baseline")
        payload["source"] = source_manifest()
        for library in (args.baseline_store_library, args.packed_rows_library):
            if library:
                payload["source"]["binaries"][library] = hashlib.sha256(
                    Path(library).read_bytes()
                ).hexdigest()
        payload["finished_at"] = dt.datetime.now(dt.timezone.utc).isoformat()
        if can_write:
            write_results(payload, base)
    print(f"json_output={base.with_suffix('.json')}")


if __name__ == "__main__":
    main()
