"""Versioned model-free cache benchmark cases and measurement summaries.

Author: Winston Cai. No CUDA imports: shared by the benchmark and contract tests.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import random
import re
from dataclasses import asdict, dataclass
from pathlib import Path

PROTOCOL = "remnant-shared-cache-v3"
PREFILL_PROTOCOL = "remnant-packed-prefill-v3"
ROTATION_STORE_PROTOCOL = "remnant-rotation-store-v3"
FP4_DECODE_PROTOCOL = "remnant-v41-shared-cache-v3"
RESULT_SCHEMA_VERSION = 3
PREFILL_BACKEND = "flashmla"
FP4_DECODE_MODES = ("baseline", "remnant")
UPSTREAM_FLASHMLA_SHA = "3620b63fc4ebe33950c50e1b7701b6607f44150e"
SEED = 20260919
MODES = ("baseline", "remnant")
DEFAULT_DECODE_BATCHES = (8, 16, 24, 28, 32)
DEFAULT_PREFILL_QUERY_CHUNKS = (128, 512, 1536, 4096, 8192)
KEEP_COUNTS = tuple(range(64, 512, 64))
PREFILL_KEEP_COUNTS = (192, 256)
# scalar: remnant_attention reads packed rows itself. expand: packed rows are
# unpacked into the workspace of the stock sparse prefill kernel.
PREFILL_READERS = ("scalar", "expand")
# scalar: remnant_attention. tensor: the packed-row WGMMA decode, 64 heads a launch.
DECODE_READERS = ("scalar", "tensor")
# Rows the tensor decode reads: packed C4 rows, and optionally the stock FP8 rows.
DECODE_ROW_FORMATS = ("packed", "native")
ROTATION_KEEP_COUNTS = (64, 128, 192)  # The K a rotation-mask profile serves.
# Copies of a rotation layer's 1 MB matrices that a timed decode write takes in
# turn; 256 MB pass through the 50 MB L2 of an H100 between two uses of one.
ROTATION_WEIGHT_BANKS = 256
WINDOW_PAGE_SIZE = 128  # Window (SWA) rows per page, as PrefillReadCase reads them.
DECODE_TENSOR_MAX_HEADS = 64


def prefill_variants(keep_counts: tuple[int, ...] = PREFILL_KEEP_COUNTS) -> tuple[str, ...]:
    return ("baseline", *(f"packed{k}" for k in keep_counts))


PREFILL_VARIANTS = prefill_variants()
PREFILL_STAGES = ("complete",)
PREFILL_POLICIES = ("warm", "rotating")
DECODE_POLICIES = ("warm", "rotating")
ROUND_ORDERS = ("shuffled", "balanced")
# Four times the 50 MB L2 of an H100, walked between two uses of one buffer copy.
DECODE_ROTATING_BYTES = 200 << 20
DECODE_MAX_BANKS = 2048  # Arbitrary; bounds a graph of the smallest decode case.


@dataclass(frozen=True)
class DecodeCase:
    heads: int
    batch: int
    topk_length: int
    topk: int = 512
    swa_length: int = 64
    query_length: int = 1
    cache_policy: str = "warm"

    def __post_init__(self) -> None:
        if self.cache_policy not in DECODE_POLICIES:
            raise ValueError(f"unsupported decode case: {self}")

    @property
    def fixture_name(self) -> str:
        # The cache policy must not change shared numerical inputs.
        return f"h{self.heads}_b{self.batch}_k{self.topk_length}"

    @property
    def name(self) -> str:
        suffix = "" if self.cache_policy == "warm" else f"_{self.cache_policy}"
        return self.fixture_name + suffix


@dataclass(frozen=True)
class FP4DecodeCase(DecodeCase):
    """Production V4.1 H100 decode geometry with explicit C1/C2 pages."""

    swa_length: int = 128

    global_page_size: int = 256
    swa_page_size: int = 256

    @property
    def fixture_name(self) -> str:
        return f"v41_{super().fixture_name}_swa{self.swa_length}_p{self.swa_page_size}_g{self.global_page_size}"


def fp4_decode_cases() -> list[FP4DecodeCase]:
    return [
        # Compare 64-head V4.1 paths with the same query geometry.
        # Its 256-token logical pages hold 256 C1 or 128 C2 compressed rows.
        FP4DecodeCase(64, b, 512, global_page_size=page)
        for page in (256, 128)
        for b in DEFAULT_DECODE_BATCHES
    ]


@dataclass(frozen=True)
class StoreCase:
    phase: str
    rows: int
    layout: str = "all_valid"

    @property
    def name(self) -> str:
        return f"{self.phase}-r{self.rows}-{self.layout}"


@dataclass(frozen=True)
class PrefillReadCase:
    heads: int
    history_length: int
    query_length: int
    stage: str = "complete"
    cache_policy: str = "warm"
    topk: int = 512
    swa_length: int = 128
    swa_page_size: int = 128

    def __post_init__(self) -> None:
        if (
            any(
                type(x) is not int
                for x in (
                    self.heads,
                    self.history_length,
                    self.query_length,
                    self.topk,
                    self.swa_length,
                    self.swa_page_size,
                )
            )
            or self.heads not in (16, 64, 128)  # 16 is one TP4 rank of 64
            or self.query_length < 1
            or self.history_length < max(2048, self.query_length + 127)
            or self.topk != 512
            or self.swa_length != 128
            or self.swa_page_size not in (64, 128, 256)
            or self.stage not in PREFILL_STAGES
            or self.cache_policy not in PREFILL_POLICIES
        ):
            raise ValueError(f"unsupported prefill-read case: {self}")

    @property
    def fixture_name(self) -> str:
        # Stage/cache policy must not change shared numerical inputs.
        return f"prefill_h{self.heads}_s{self.history_length}_q{self.query_length}"

    @property
    def name(self) -> str:
        return f"{self.fixture_name}_{self.cache_policy}_{self.stage}"

    @property
    def phase(self) -> str:
        return "prefill"


def padded_native_heads(heads: int) -> int:
    """Query heads the stock SM90 attention kernels run for a rank with `heads`."""
    if not 1 <= heads <= 128:
        raise ValueError(f"unsupported query heads: {heads}")
    return 64 if heads <= 64 else 128


def prefill_read_cases(
    heads: tuple[int, ...] = (64, 128),
    histories: tuple[int, ...] = (143360,),
    queries: tuple[int, ...] = DEFAULT_PREFILL_QUERY_CHUNKS,
) -> list[PrefillReadCase]:
    return [
        PrefillReadCase(h, s, q, stage, policy)
        for h in heads
        for s in histories
        for q in queries
        for policy in PREFILL_POLICIES
        for stage in PREFILL_STAGES
    ]


def store_cases() -> list[StoreCase]:
    return (
        [StoreCase("decode", n) for n in (1, 8, 16, 24, 25, 32, 64, 128)]
        + [StoreCase("decode", n, "staggered") for n in (1, 25, 32, 64)]
        + [
            StoreCase("decode", 32, s)
            for s in ("no_boundary", "shuffled", "invalid_dest")
        ]
        + [StoreCase("prefill", n) for n in (1, 64, 257, 1024, 4096, 8192)]
        + [
            StoreCase("prefill", 8192, s)
            for s in ("shuffled", "padded", "invalid_dest", "all_invalid")
        ]
    )


def rotation_store_cases() -> list[StoreCase]:
    """Writes of a rotation-mask layer: compressed rows, then window rows (one per token)."""
    return [
        StoreCase(phase, rows, layout)
        for layout in ("all_valid", "window")
        for phase, counts in (("decode", (1, 8, 32, 128)), ("prefill", (64, 1024, 8192)))
        for rows in counts
    ]


def case_seed(case: DecodeCase | StoreCase | PrefillReadCase, seed: int) -> int:
    # Local generators make a case independent of selection or iteration order.
    # Keep random inputs identical across result schema revisions.
    namespace, name = (
        ("remnant-packed-prefill-v1", case.fixture_name)
        if isinstance(case, PrefillReadCase)
        else (
            "remnant-shared-cache-v1",
            case.fixture_name if isinstance(case, DecodeCase) else case.name,
        )
    )
    return int.from_bytes(
        hashlib.sha256(f"{namespace}:{seed}:{name}".encode()).digest()[:4], "little"
    )


def store_layout(case: StoreCase, seed: int) -> tuple[list[int], list[int], list[int]]:
    if case not in store_cases():
        raise ValueError(f"unsupported store case: {case}")
    n = case.rows
    seq, ragged, loc = [4] * n, list(range(n)), list(range(n))
    rng = random.Random(case_seed(case, seed))
    if case.layout in ("shuffled", "padded", "invalid_dest"):
        rng.shuffle(loc)
        if case.phase == "prefill":
            rng.shuffle(ragged)
    if case.layout == "staggered":
        seq = [4 + i % 4 for i in range(n)]
    elif case.layout == "no_boundary":
        seq = [5] * n
    elif case.layout == "padded":
        seq = [-1 if i % 4 == 0 else 4 for i in range(n)]
    elif case.layout == "all_invalid":
        seq = [-1] * n
    elif case.layout == "invalid_dest":
        loc = [-1 if i % 4 == 0 else v for i, v in enumerate(loc)]
    return seq, ragged, loc


def positive_ints(value: str, name: str, maximum: int | None = None) -> list[int]:
    try:
        result = [int(x) for x in value.split(",")]
    except ValueError as e:
        raise ValueError(f"{name}: expected comma-separated positive integers") from e
    if (
        not result
        or len(set(result)) != len(result)
        or any(x < 1 or (maximum and x > maximum) for x in result)
    ):
        raise ValueError(f"{name}: invalid or duplicate values {result}")
    return result


def parse_modes(value: str) -> tuple[str, ...]:
    result = tuple(value.split(","))
    if (
        not result
        or len(set(result)) != len(result)
        or any(x not in MODES for x in result)
    ):
        raise ValueError(f"--modes: choose unique modes from {MODES}")
    return result


def parse_keep_counts(value: str, name: str) -> tuple[int, ...]:
    result = tuple(positive_ints(value, name))
    if list(result) != sorted(result) or any(k not in KEEP_COUNTS for k in result):
        raise ValueError(f"{name}: ascending values from {KEEP_COUNTS}")
    return result


def parse_prefill_keep_counts(value: str) -> tuple[int, ...]:
    return parse_keep_counts(value, "--prefill-keep-counts")


def parse_decode_policies(value: str) -> tuple[str, ...]:
    result = tuple(value.split(","))
    if len(set(result)) != len(result) or any(x not in DECODE_POLICIES for x in result):
        raise ValueError(f"--decode-policies: choose unique policies from {DECODE_POLICIES}")
    return result


def parse_decode_row_formats(value: str) -> tuple[str, ...]:
    result = tuple(value.split(","))
    if result not in (("packed",), DECODE_ROW_FORMATS):
        raise ValueError(f"--decode-row-formats: packed, or {','.join(DECODE_ROW_FORMATS)}")
    return result


def tensor_head_groups(heads: int) -> int:
    """Launch-sized groups of query heads; a group past the first is folded into the query axis."""
    return 1 if heads <= DECODE_TENSOR_MAX_HEADS else heads // DECODE_TENSOR_MAX_HEADS


def fold_head_groups(t, groups: int):
    """[B, 1, G*h, D] queries become [B*G, 1, h, D]; per-query tensors [B, ...] repeat G times."""
    if t.dim() == 4 and groups > 1:
        b, s, heads, d = t.shape
        return t.reshape(b, s, groups, heads // groups, d).transpose(1, 2).reshape(b * groups, s, heads // groups, d)
    return t.repeat_interleave(groups, dim=0)


def unfold_head_groups(out, lse, groups: int):
    """Inverse of fold_head_groups for the output [B*G, 1, h, D] and LSE [B*G, h, 1]."""
    b, s, heads, d = out.shape
    b //= groups
    return (
        out.reshape(b, groups, s, heads, d).transpose(1, 2).reshape(b, s, groups * heads, d),
        lse.reshape(b, groups * heads, 1),
    )


def decode_banks(case: DecodeCase, record_bytes: int) -> int:
    """Buffer copies a decode case cycles through, given its smallest row record.

    A decode step reads every other layer between two reads of one layer, so the
    rows a serving read touches are not in L2. Warm cases keep one copy.
    """
    if case.cache_policy == "warm":
        return 1
    # A window row is a 584-byte stock record in every variant.
    call_bytes = case.batch * (case.topk * record_bytes + case.swa_length * 584)
    return max(4, min(DECODE_MAX_BANKS, -(-DECODE_ROTATING_BYTES // call_bytes)))


def benchmark_modes(keep_count: int = 256, modes: str | None = None) -> tuple[str, ...]:
    """Resolve supported paths before allocating or capturing GPU buffers."""
    if type(keep_count) is not int or keep_count not in KEEP_COUNTS:
        raise ValueError(f"--keep-count must be one of {KEEP_COUNTS}; 512 is invalid")
    result = parse_modes(modes) if modes is not None else MODES
    return result


# CPU contracts also import this file directly without serving dependencies.
import importlib.util as _import_util

_timing_spec = _import_util.spec_from_file_location(
    "_remnant_timing_statistics", Path(__file__).with_name("timing.py")
)
_timing = _import_util.module_from_spec(_timing_spec)
_timing_spec.loader.exec_module(_timing)
summary = _timing.summary
paired_ratio_summary = _timing.paired_ratio_summary


def paired_ratios(samples: dict[str, list[float]]) -> dict:
    result = {}
    pairs = [
        ("remnant", "baseline"),
        ("packed192", "baseline"),
        ("packed256", "baseline"),
        ("packed192", "packed256"),
    ]
    pairs += [
        (key, "baseline")
        for key in samples
        if key.startswith(("packed", "rotation")) and (key, "baseline") not in pairs
    ]
    pairs += [(key, "packed256") for key in samples if key.startswith("rotation")]
    for numerator, denominator in pairs:
        if numerator in samples and denominator in samples:
            result[f"{numerator}_over_{denominator}"] = paired_ratio_summary(
                samples[numerator], samples[denominator]
            )
    return result


def profile_matrix() -> list[tuple[str, str]]:
    decode = [
        DecodeCase(h, b, 512).name for h in (64, 128) for b in DEFAULT_DECODE_BATCHES
    ]
    return [
        (suite, name)
        for suite, names in (
            ("decode", decode),
            ("store", ["decode-r25-all_valid", "prefill-r8192-all_valid"]),
        )
        for name in names
    ]


def matrix_digest(cases: list) -> str:
    return hashlib.sha256(
        json.dumps([asdict(c) for c in cases], sort_keys=True).encode()
    ).hexdigest()


def write_results(payload: dict, base: Path) -> None:
    base.parent.mkdir(parents=True, exist_ok=True)
    base.with_suffix(".json").write_text(json.dumps(payload, indent=2) + "\n")
    with base.with_suffix(".csv").open("w", newline="") as f:
        fields = [
            "protocol",
            "suite",
            "case",
            "mode",
            "implementation",
            "packed_keep_count",
            "record_bytes",
            "execution",
            "prefill_backend",
            "mean_ms",
            "median_ms",
            "p95_ms",
            "valid",
            "samples_ms",
            "paired_ratios",
            "case_definition",
            "input_sha256",
            "source",
            "environment",
        ]
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for case in payload["cases"]:
            for mode, values in case.get("paths", {}).items():
                layout = case.get("path_layouts", {}).get(mode, {})
                writer.writerow(
                    dict(
                        suite=case["suite"],
                        case=case["name"],
                        mode=mode,
                        implementation=layout.get("implementation", mode),
                        packed_keep_count=layout.get(
                            "packed_keep_count", case.get("packed_keep_count", 256)
                        ),
                        record_bytes=(
                            layout.get(
                                "record_bytes",
                                (
                                    584
                                    if mode == "baseline"
                                    else case.get("packed_record_bytes", 328)
                                ),
                            )
                        ),
                        execution=case["execution"],
                        prefill_backend=(
                            case["prefill_backend"]
                            if case["suite"] == "prefill-read"
                            else ""
                        ),
                        mean_ms=values["mean"],
                        median_ms=values["median"],
                        p95_ms=values["p95"],
                        valid=case["valid"],
                        protocol=payload["protocol"],
                        samples_ms=json.dumps(values["samples"]),
                        paired_ratios=json.dumps(case["paired_ratios"], sort_keys=True),
                        case_definition=json.dumps(case["case"], sort_keys=True),
                        input_sha256=case["common_inputs_sha256"],
                        source=json.dumps(payload.get("source", {}), sort_keys=True),
                        environment=json.dumps(payload["environment"], sort_keys=True),
                    )
                )


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-family", choices=("dsv4",), default="dsv4")
    p.add_argument(
        "--suite",
        choices=(
            "all",
            "decode",
            "store",
            "prefill-read",
            "v41-fp4-decode",
            "rotation-store",
        ),
        default="all",
    )
    p.add_argument("--modes", help="Default: baseline,remnant")
    p.add_argument(
        "--keep-count",
        type=int,
        choices=KEEP_COUNTS,
        default=256,
        help="Retained coordinates per C4 record; independent of --topk-lengths",
    )
    p.add_argument("--heads", help="Default: 64 for V4.1 FP4, 64,128 otherwise")
    p.add_argument("--batches", default=",".join(map(str, DEFAULT_DECODE_BATCHES)))
    p.add_argument("--topk-lengths", default="512")
    p.add_argument("--histories", default="143360")
    p.add_argument(
        "--query-chunks",
        default=",".join(map(str, DEFAULT_PREFILL_QUERY_CHUNKS)),
        help="Per-request uncached query tokens, not the server's chunked-prefill ceiling",
    )
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--warmup", type=int, default=10)
    p.add_argument("--rounds", type=int, default=30)
    p.add_argument("--repeats", type=int, default=100)
    p.add_argument("--prefill-repeats", type=int, default=20)
    p.add_argument("--output")
    p.add_argument("--profile-mode", choices=MODES)
    p.add_argument("--profile-path", choices=prefill_variants(KEEP_COUNTS))
    p.add_argument(
        "--prefill-keep-counts",
        default=",".join(map(str, PREFILL_KEEP_COUNTS)),
        help="Packed prefill-read variants timed beside the baseline",
    )
    p.add_argument(
        "--prefill-reader",
        choices=PREFILL_READERS,
        default="scalar",
        help="How the packed prefill-read variants read their rows",
    )
    p.add_argument(
        "--decode-reader",
        choices=DECODE_READERS,
        default="scalar",
        help="How the decode suite's remnant mode reads packed rows",
    )
    p.add_argument(
        "--decode-keep-counts",
        help="Time the decode suite's remnant mode once per count, as packed<count>",
    )
    p.add_argument(
        "--decode-row-formats",
        default="packed",
        help="packed, or packed,native to also time the tensor reader over the stock rows",
    )
    p.add_argument(
        "--decode-policies",
        default="warm",
        help="Decode buffers: warm, or rotating copies that leave the rows out of L2",
    )
    p.add_argument(
        "--round-order",
        choices=ROUND_ORDERS,
        default="shuffled",
        help="balanced gives each path each position equally often",
    )
    p.add_argument(
        "--profile-replay-id",
        help="Owning profiler identity for deterministic application replay",
    )
    p.add_argument("--case", help="Select one case, required for profiling")
    p.add_argument("--check-imports", action="store_true")
    p.add_argument(
        "--baseline-store-library",
        default=os.environ.get("REMNANT_BASELINE_STORE_LIBRARY"),
    )
    p.add_argument(
        "--packed-rows-library",
        help="CPU-built packed-row reader library, for --prefill-reader expand and --decode-reader tensor",
    )
    return p


def selected_cases(args) -> list:
    if args.suite == "prefill-read":
        if args.modes is not None or args.keep_count != 256 or args.profile_mode:
            raise ValueError(
                "prefill-read compares baseline/packed192/packed256 together; use --profile-path"
            )
        variants = prefill_variants(parse_prefill_keep_counts(args.prefill_keep_counts))
        if args.profile_path and args.profile_path not in variants:
            raise ValueError("--profile-path must be one of the timed prefill variants")
    elif args.profile_path:
        raise ValueError("--profile-path requires --suite prefill-read")
    elif parse_prefill_keep_counts(args.prefill_keep_counts) != PREFILL_KEEP_COUNTS:
        raise ValueError("--prefill-keep-counts requires --suite prefill-read")
    elif args.prefill_reader != "scalar":
        raise ValueError("--prefill-reader requires --suite prefill-read")
    if args.prefill_reader == "expand" and args.profile_path:
        raise ValueError("--prefill-reader expand has no profile mode")
    if args.profile_replay_id and not args.profile_path:
        raise ValueError("--profile-replay-id requires a prefill --profile-path")
    modes = (
        FP4_DECODE_MODES
        if args.suite == "v41-fp4-decode"
        else benchmark_modes(args.keep_count, args.modes)
    )
    if args.profile_mode and args.profile_mode not in modes:
        raise ValueError("--profile-mode must be included in the supported --modes")
    h = positive_ints(
        args.heads or ("64" if args.suite == "v41-fp4-decode" else "64,128"), "--heads"
    )
    b = positive_ints(args.batches, "--batches")
    k = positive_ints(args.topk_lengths, "--topk-lengths", 512)
    if args.decode_reader == "tensor":
        if args.suite not in ("all", "decode"):
            raise ValueError("--decode-reader requires --suite all or decode")
        if any(head > DECODE_TENSOR_MAX_HEADS and head % DECODE_TENSOR_MAX_HEADS for head in h):
            raise ValueError(
                f"--decode-reader tensor takes at most {DECODE_TENSOR_MAX_HEADS} heads, "
                f"or a multiple of {DECODE_TENSOR_MAX_HEADS}"
            )
    row_formats = parse_decode_row_formats(args.decode_row_formats)
    if row_formats != ("packed",) and args.decode_reader != "tensor":
        raise ValueError("--decode-row-formats native needs --decode-reader tensor")
    if args.suite == "decode" and args.round_order == "balanced":
        counts = args.decode_keep_counts.split(",") if args.decode_keep_counts else [""]
        paths = len(modes) - 1 + len(counts) + len(row_formats) - 1
        if args.rounds % paths:
            raise ValueError(f"--round-order balanced: {args.rounds} rounds do not divide among {paths} paths")
    policies = parse_decode_policies(args.decode_policies)
    if args.decode_keep_counts or policies != ("warm",):
        if args.suite not in ("all", "decode"):
            raise ValueError(
                "--decode-keep-counts and --decode-policies require --suite all or decode"
            )
        if args.profile_mode:
            raise ValueError("profiling takes one warm decode path")
    if args.decode_keep_counts:
        parse_keep_counts(args.decode_keep_counts, "--decode-keep-counts")
        if "remnant" not in modes:
            raise ValueError("--decode-keep-counts times the remnant mode")
    cases = []
    if args.suite in ("all", "decode"):
        cases += [
            DecodeCase(head, batch, length, cache_policy=policy)
            for head in h
            for batch in b
            for length in k
            for policy in policies
        ]
    if args.suite in ("all", "store"):
        cases += store_cases()
    if args.suite == "prefill-read":
        cases = prefill_read_cases(
            tuple(h),
            tuple(positive_ints(args.histories, "--histories")),
            tuple(positive_ints(args.query_chunks, "--query-chunks")),
        )
    if args.suite == "rotation-store":
        if args.modes is not None or args.keep_count != 256 or args.profile_mode:
            raise ValueError(
                "rotation-store times fixed paths; it takes no --modes, --keep-count "
                "or --profile-mode"
            )
        cases = rotation_store_cases()
    if args.suite == "v41-fp4-decode":
        if (
            args.modes not in (None, ",".join(FP4_DECODE_MODES))
            or args.keep_count not in KEEP_COUNTS
        ):
            raise ValueError(
                "V4.1 compares the upstream baseline and Remnant FP4"
            )
        if args.profile_mode or args.profile_path:
            raise ValueError("V4.1 FP4 profiling is deferred")
        if h != [64] or tuple(b) != DEFAULT_DECODE_BATCHES or k != [512]:
            raise ValueError(
                "V4.1 FP4 requires --heads 64, --batches 8,16,24,28,32 and --topk-lengths 512; "
                "use --case to select a subset"
            )
        cases = fp4_decode_cases()
    if args.case:
        requested = args.case.split(",")
        if len(set(requested)) != len(requested) or set(requested) - {
            c.name for c in cases
        }:
            raise ValueError(f"unknown or ambiguous case: {args.case}")
        cases = [c for c in cases if c.name in requested]
    if args.profile_mode and (not args.case or len(cases) != 1):
        raise ValueError("profiling requires one --case")
    if (
        args.rounds < 2
        or min(args.repeats, args.prefill_repeats) < 1
        or args.warmup < 0
    ):
        raise ValueError(
            "rounds >= 2, positive repeats and nonnegative warmup required"
        )
    return cases


def verify_profile_replay(payload: dict, config: dict) -> None:
    """Permit only the owning deterministic NCU application replay to reuse output."""
    if (
        not config.get("profile_replay_id")
        or not config.get("profile_path")
        or config.get("suite") != "prefill-read"
        or payload.get("schema_version") != RESULT_SCHEMA_VERSION
        or payload.get("protocol") != PREFILL_PROTOCOL
        or payload.get("config") != config
        or payload.get("status") != "passed"
        or not payload.get("cases")
        or len({item.get("name") for item in payload["cases"]}) != len(payload["cases"])
        or any(
            not item.get("valid") or item.get("path") != config["profile_path"]
            for item in payload["cases"]
        )
    ):
        raise FileExistsError(
            "Existing output is not the same validated profiler application replay"
        )


def validate_timing(
    payload: dict,
    *,
    keep_count: int = 256,
    modes: str | None = None,
    suite: str = "all",
) -> None:
    """Require the full default matrix and all measured rounds before promotion."""
    if suite == "v41-fp4-decode":
        definitions = {c.name: asdict(c) for c in fp4_decode_cases()}
        records = payload.get("cases", [])
        if (
            payload.get("status") != "passed"
            or payload.get("schema_version") != RESULT_SCHEMA_VERSION
            or payload.get("protocol") != FP4_DECODE_PROTOCOL
            or len(records) != len(definitions)
            or {r["name"] for r in records} != set(definitions)
            or payload.get("config", {}).get("warmup") != 10
            or payload["config"].get("rounds") != 30
            or payload["config"].get("repeats") != 100
        ):
            raise RuntimeError("Incomplete V4.1 FP4 timing matrix/protocol")
        for record in records:
            if (
                not record.get("valid")
                or record.get("case") != definitions[record["name"]]
                or record.get("execution") != "cuda_graph"
                or record.get("repeats") != 100
                or set(record.get("paths", {})) != set(FP4_DECODE_MODES)
                or record.get("baseline") != "upstream H100 auto FP8/BF16"
                or record.get("baseline_scheduler")
                != "first use per ratio; regenerated inside graph"
                or record.get("baseline_control", {}).get("source_commit")
                != UPSTREAM_FLASHMLA_SHA
                or record.get("baseline_control", {}).get("architectures") != ["sm_90a"]
                or any(
                    not re.fullmatch(
                        r"[a-f0-9]{64}", record.get("baseline_control", {}).get(key, "")
                    )
                    for key in ("source_sha256", "binary_sha256", "python_sha256")
                )
                or record.get("baseline_control") != records[0].get("baseline_control")
                or not re.fullmatch(
                    r"[a-f0-9]{64}", record.get("common_inputs_sha256", "")
                )
                or record.get("path_layouts")
                != {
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
                }
            ):
                raise RuntimeError(f"Invalid V4.1 FP4 case: {record['name']}")
            for path in record["paths"].values():
                if len(path.get("samples", [])) != 30:
                    raise RuntimeError(f"Missing FP4 rounds: {record['name']}")
                summary(path["samples"])
        return
    if suite not in ("all", "prefill-read"):
        raise ValueError(f"unsupported timing judge suite: {suite}")
    args = parser().parse_args([])
    args.suite = suite
    requested_modes = (
        PREFILL_VARIANTS
        if suite == "prefill-read"
        else benchmark_modes(keep_count, modes)
    )
    definitions = {c.name: c for c in selected_cases(args)}
    expected = {(case_suite(c), c.name) for c in definitions.values()}
    cases = payload.get("cases", [])
    actual = {(c["suite"], c["name"]) for c in cases}
    if (
        payload.get("status") != "passed"
        or actual != expected
        or len(cases) != len(expected)
        or payload.get("protocol")
        != (PREFILL_PROTOCOL if suite == "prefill-read" else PROTOCOL)
        or payload.get("schema_version") != RESULT_SCHEMA_VERSION
        or payload.get("config", {}).get("keep_count", 256) != keep_count
        or (
            suite == "prefill-read"
            and payload.get("config", {}).get("prefill_backend") != PREFILL_BACKEND
        )
    ):
        raise RuntimeError(
            "Incomplete default decode/store matrix or protocol mismatch"
        )
    fixture_hashes = {}
    for case in cases:
        if (
            not case["valid"]
            or set(case.get("paths", {})) != set(requested_modes)
            or (
                suite != "prefill-read"
                and (
                    case.get("packed_keep_count", 256) != keep_count
                    or case.get("packed_record_bytes", 328) != keep_count + 72
                )
            )
        ):
            raise RuntimeError(f"Missing valid mode/count timing: {case['name']}")
        if (
            suite == "prefill-read"
            and case.get("path_layouts") != prefill_path_layouts()
        ):
            raise RuntimeError(f"Wrong prefill variant layouts: {case['name']}")
        if suite == "prefill-read":
            if case.get("prefill_backend") != PREFILL_BACKEND:
                raise RuntimeError(f"Prefill backend mismatch: {case['name']}")
            definition = definitions[case["name"]]
            digest = case.get("common_inputs_sha256", "")
            if (
                case.get("case") != asdict(definition)
                or not re.fullmatch(r"[a-f0-9]{64}", digest)
                or fixture_hashes.setdefault(definition.fixture_name, digest) != digest
            ):
                raise RuntimeError(
                    f"Prefill case or shared-input identity mismatch: {case['name']}"
                )
        for path in case["paths"].values():
            samples = path.get("samples", [])
            if len(samples) != args.rounds or any(
                not isinstance(x, (int, float))
                or isinstance(x, bool)
                or not math.isfinite(x)
                or x <= 0
                for x in samples
            ):
                raise RuntimeError(f"Missing or invalid timing rounds: {case['name']}")


def case_suite(case: DecodeCase | StoreCase | PrefillReadCase) -> str:
    if isinstance(case, PrefillReadCase):
        return "prefill-read"
    return "decode" if isinstance(case, DecodeCase) else "store"


def prefill_path_layouts(
    keep_counts: tuple[int, ...] = PREFILL_KEEP_COUNTS, reader: str = "scalar"
) -> dict:
    layouts = {
        "baseline": {
            "implementation": "baseline",
            "packed_keep_count": None,
            "record_bytes": 584,
        }
    }
    for keep_count in keep_counts:
        layouts[f"packed{keep_count}"] = {
            "implementation": "remnant",
            "packed_keep_count": keep_count,
            "record_bytes": keep_count + 72,
            **({} if reader == "scalar" else {"reader": reader}),
        }
    return layouts


def selected_profile_matrix(
    case_names: str = "",
    keep_count: int = 256,
    modes: str | None = None,
    suite: str = "all",
) -> list[tuple[str, str, str]]:
    """Select documented profile cases without changing the timing judge."""
    if suite not in ("all", "prefill-read"):
        raise ValueError(f"unsupported profile suite: {suite}")
    requested_modes = (
        PREFILL_VARIANTS
        if suite == "prefill-read"
        else benchmark_modes(keep_count, modes)
    )
    if suite == "prefill-read":
        # The new suite profiles every timed shape/stage/cache policy.
        catalog = {c.name: "prefill-read" for c in prefill_read_cases()}
        selected = [("prefill-read", c.name) for c in prefill_read_cases()]
    else:
        selected = profile_matrix()
        catalog = {name: kind for kind, name in selected}
        catalog.update((case.name, "store") for case in store_cases())
    if case_names:
        requested = case_names.split(",")
        if len(set(requested)) != len(requested) or any(
            name not in catalog for name in requested
        ):
            raise ValueError(f"unknown or duplicate profile cases: {case_names}")
        selected = [(catalog[name], name) for name in requested]
    return [(suite, name, mode) for suite, name in selected for mode in requested_modes]


def profile_summary(
    raw_csv: str,
    required: list[str],
    *,
    traffic_only: bool = False,
    minimum_launches: dict[str, int] | None = None,
    forbidden_launches: list[str] | None = None,
) -> dict:
    import io

    rows = list(csv.reader(io.StringIO(raw_csv)))
    start = next(
        (i for i, row in enumerate(rows) if "Kernel Name" in row),
        None,
    )
    if start is None:
        raise RuntimeError("Nsight Compute export has no kernel metric table")
    fields = rows[start]
    if "Metric Name" in fields:
        metrics = [
            dict(zip(fields, row))
            for row in rows[start + 1 :]
            if len(row) == len(fields)
        ]
    else:
        # Raw-page exports use a units row followed by one wide row per launch.
        units = rows[start + 1]
        if len(units) != len(fields):
            raise RuntimeError("Nsight Compute wide export has no metric units row")
        metrics = []
        for row in rows[start + 2 :]:
            if len(row) != len(fields) or not row[fields.index("Kernel Name")]:
                continue
            launch = dict(zip(fields, row))
            for index, name in enumerate(fields):
                if "__" in name:
                    metrics.append(
                        {
                            "ID": launch.get("ID"),
                            "Kernel Name": launch["Kernel Name"],
                            "Metric Name": name,
                            "Metric Unit": units[index],
                            "Metric Value": row[index],
                        }
                    )
    kernels = sorted({r["Kernel Name"] for r in metrics})
    missing = [
        pattern
        for pattern in required
        if not any(re.search(pattern, k, re.I) for k in kernels)
    ]
    if missing:
        raise RuntimeError(
            f"Nsight Compute kernel coverage missing {missing}; observed {kernels}"
        )
    unexpected = [
        kernel
        for kernel in kernels
        if any(re.search(pattern, kernel, re.I) for pattern in forbidden_launches or ())
    ]
    if unexpected:
        raise RuntimeError(f"Nsight Compute unexpected kernels: {unexpected}")
    for pattern, minimum in (minimum_launches or {}).items():
        launches = {
            r.get("ID") for r in metrics if re.search(pattern, r["Kernel Name"], re.I)
        }
        if None in launches or len(launches) < minimum:
            raise RuntimeError(
                f"Nsight Compute launch coverage missing {pattern}: {len(launches)} < {minimum}"
            )
    names = {r["Metric Name"] for r in metrics}
    categories = {
        "duration": r"gpu__time_duration",
        "dram": r"dram__",
        "l2": r"lts__",
        "occupancy": r"(warps_active|occupancy)",
        "registers": r"launch__registers",
        "spills": r"(local_op|local.*sector|local.*load|local.*store)",
        "stalls": r"warps?_issue_stalled",
    }
    if traffic_only:
        categories = {
            "duration": r"^gpu__time_duration.sum$",
            "dram_read": r"^dram__bytes_read.sum$",
            "dram_write": r"^dram__bytes_write.sum$",
            "l2_read": r"^lts__t_sectors_op_read.sum$",
            "l2_write": r"^lts__t_sectors_op_write.sum$",
            "l2_hit": r"^lts__t_sector_hit_rate.pct$",
        }
    for category, pattern in categories.items():
        if not any(re.search(pattern, n, re.I) for n in names):
            raise RuntimeError(f"Nsight Compute metric coverage missing {category}")
    if traffic_only:
        launches = {(r.get("ID"), r["Kernel Name"]) for r in metrics}
        for identity in launches:
            launch_metrics = {
                r["Metric Name"]
                for r in metrics
                if (r.get("ID"), r["Kernel Name"]) == identity
            }
            missing = [
                category
                for category, pattern in categories.items()
                if not any(re.search(pattern, n, re.I) for n in launch_metrics)
            ]
            if missing:
                raise RuntimeError(
                    f"Nsight Compute per-launch metric coverage missing {missing}: {identity}"
                )
    selected = []
    for row in metrics:
        if any(re.search(p, row["Metric Name"], re.I) for p in categories.values()):
            try:
                value = float(row["Metric Value"].replace(",", ""))
            except (ValueError, KeyError) as error:
                raise RuntimeError(f"Non-numeric required metric: {row}") from error
            if not math.isfinite(value):
                raise RuntimeError(f"Non-finite required metric: {row}")
            if row["Metric Name"] == "gpu__time_duration.sum" and value <= 0:
                raise RuntimeError(f"Non-positive GPU duration: {row}")
            selected.append(
                {
                    "kernel": row["Kernel Name"],
                    "metric": row["Metric Name"],
                    "unit": row.get("Metric Unit"),
                    "value": value,
                    "id": row.get("ID"),
                }
            )
    return {"kernels": kernels, "metrics": selected, "acceptance_timing": False}
