"""Baseline and Remnant benchmark contracts and independent GPU validity checks.

Author: Winston Cai. CPU checks import no CUDA modules; GPU skips are explicit.
"""

from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path

import pytest


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


ROOT = Path(__file__).resolve().parents[2]
cases = load_module(
    "_benchmark_case_contract", ROOT / "python/sglang/benchmark/remnant/cases.py"
)


def test_established_matrix_and_profile_coverage():
    matrix = cases.profile_matrix()
    assert len(matrix) == 12
    assert len(set(matrix)) == 12
    assert len([x for x in matrix if x[0] == "decode"]) == 10
    assert {x[1] for x in matrix if x[0] == "decode"} == {
        f"h{h}_b{b}_k512" for h in (64, 128) for b in (8, 16, 24, 28, 32)
    }
    defaults = cases.parser().parse_args(["--suite", "decode"])
    assert [("decode", c.name) for c in cases.selected_cases(defaults)] == [
        row for row in matrix if row[0] == "decode"
    ]
    assert cases.MODES == ("baseline", "remnant")


def test_prefill_fixture_matches_combine_keyword_contract():
    """Catch upstream required-argument additions before paying for GPU setup."""
    import ast

    tree = ast.parse((ROOT / "benchmark/remnant/microbench.py").read_text())
    call = next(
        n
        for n in ast.walk(tree)
        if isinstance(n, ast.Call)
        and isinstance(n.func, ast.Name)
        and n.func.id == "combine_topk_swa_indices"
    )
    api = ast.parse(
        (
            ROOT / "python/sglang/srt/layers/attention/dsv4/sparse_prefill_utils.py"
        ).read_text()
    )
    function = next(
        n
        for n in api.body
        if isinstance(n, ast.FunctionDef) and n.name == "combine_topk_swa_indices"
    )
    required = function.args.args[
        : len(function.args.args) - len(function.args.defaults)
    ]
    assert {arg.arg for arg in required} <= {keyword.arg for keyword in call.keywords}


def test_prefill_passes_causal_compressed_lengths_to_flashmla():
    import ast
    from types import SimpleNamespace
    from unittest.mock import Mock

    import torch

    tree = ast.parse((ROOT / "benchmark/remnant/microbench.py").read_text())
    functions = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)}
    selection = functions["prefill_compressed_selection"]
    factory = functions["prefill_read_operations"]
    call = next(
        n for n in ast.walk(factory) if isinstance(n, ast.FunctionDef) and n.name == "call"
    )
    available_expr = next(
        n.value
        for n in factory.body
        if isinstance(n, ast.Assign)
        and any(isinstance(target, ast.Name) and target.id == "available" for target in n.targets)
    )
    # 2,048-token history with a 512-token query chunk, then a longer history.
    positions = torch.tensor([1536, 2047, 4095], dtype=torch.int32)
    available = eval(
        compile(ast.Expression(available_expr), "microbench.py", "eval"),
        {"positions": positions, "rows": 1024},
    )
    selected = torch.full((3, 512), 5, dtype=torch.int32)
    selected[0, 1] = -1
    selected[0, 384:] = 23
    physical = torch.arange(1023, -1, -1, dtype=torch.int32)
    namespace = {"torch": torch}
    exec(
        compile(ast.Module(body=[selection], type_ignores=[]), "microbench.py", "exec"),
        namespace,
    )
    raw, compressed, lengths = namespace["prefill_compressed_selection"](
        selected, physical, available
    )
    flashmla = Mock()
    namespace.update(
        mode="remnant",
        q=torch.empty(3, 1, 512),
        local_views=["swa"],
        swa_sources=[],
        workspaces=[],
        stock=False,
        keep_count=192,
        sources=[("values", "bitmaps", "scales")],
        cursor=[0],
        banks=1,
        local_ids="swa ids",
        compressed_ids=compressed,
        compressed_lengths=lengths,
        raw_ids=raw,
        freqs=torch.empty(1, dtype=torch.complex64),
        sink=None,
        flash_mla=SimpleNamespace(remnant_attention=flashmla),
    )
    exec(
        compile(ast.Module(body=[call], type_ignores=[]), "microbench.py", "exec"),
        namespace,
    )
    namespace["call"]()
    actual = flashmla.call_args.args
    assert actual[2] == "swa ids" and actual[3] is None
    assert actual[4][0, 0, :3].tolist() == [1018, -1, 1018]
    assert actual[4][0, 0, 384:].tolist() == [1000] * 128
    assert actual[5].dtype == torch.int32 and actual[5].tolist() == [384, 512, 512]
    assert actual[9][0, 0, :3].tolist() == [5, -1, 5]
    assert actual[9][0, 0, 384:].tolist() == [23] * 128


def test_store_matrix_layouts_are_valid_and_reproducible():
    specs = cases.store_cases()
    assert len(specs) == 25 and len({c.name for c in specs}) == 25
    for case in specs:
        seq, ragged, loc = cases.store_layout(case, cases.SEED)
        assert sorted(ragged) == list(range(case.rows))
        assert (seq, ragged, loc) == cases.store_layout(case, cases.SEED)
        writes = [
            loc[i if case.phase == "decode" else ragged[i]]
            for i, s in enumerate(seq)
            if s >= 0 and (case.phase == "prefill" or s % 4 == 0)
        ]
        writes = [x for x in writes if x >= 0]
        assert len(set(writes)) == len(writes)
        assert all(x < case.rows + 7 for x in writes)
    assert (
        cases.store_layout(cases.StoreCase("decode", 32, "no_boundary"), cases.SEED)[0]
        == [5] * 32
    )


def test_rotation_store_matrix_reuses_store_layouts_and_fixes_its_paths():
    """Its row validation assumes all_valid layouts that the store matrix already defines."""
    suite = ["--suite", "rotation-store"]
    specs = cases.selected_cases(cases.parser().parse_args(suite))
    assert len({c.name for c in specs}) == len(specs)
    assert {c.layout for c in specs} == {"all_valid", "window"}
    assert {c for c in specs if c.layout != "window"} <= set(cases.store_cases())
    for option in (["--modes", "baseline"], ["--keep-count", "128"]):
        with pytest.raises(ValueError, match="rotation-store"):
            cases.selected_cases(cases.parser().parse_args(suite + option))
    paths = ("baseline", "packed256", "rotation128")
    assert set(cases.paired_ratios({key: [1.0, 2.0] for key in paths})) == {
        "packed256_over_baseline",
        "rotation128_over_baseline",
        "rotation128_over_packed256",
    }


@pytest.mark.parametrize("value", ["", "0", "-1", "8,8", "x", "8,"])
def test_invalid_matrix_values(value):
    with pytest.raises(ValueError):
        cases.positive_ints(value, "batch")


@pytest.mark.parametrize("value", ["", "packed", "adapter", "baseline,baseline", "native,direct"])
def test_invalid_modes(value):
    with pytest.raises(ValueError):
        cases.parse_modes(value)


@pytest.mark.parametrize("keep_count", range(64, 512, 64))
def test_survivor_counts_select_only_supported_paths(keep_count):
    args = cases.parser().parse_args(["--keep-count", str(keep_count)])
    assert len(cases.selected_cases(args)) == 35
    expected = cases.MODES if keep_count == 256 else ("baseline", "remnant")
    assert cases.benchmark_modes(args.keep_count, args.modes) == expected
    matrix = cases.selected_profile_matrix(keep_count=keep_count)
    assert len(matrix) == 12 * len(expected)
    assert {mode for _, _, mode in matrix} == set(expected)
    assert cases.benchmark_modes(keep_count, "baseline") == ("baseline",)
    # Survivor count never changes the raw-fixture seed or geometric matrix.
    baseline = cases.selected_cases(cases.parser().parse_args([]))
    assert cases.selected_cases(args) == baseline
    assert cases.matrix_digest(cases.selected_cases(args)) == cases.matrix_digest(
        baseline
    )


@pytest.mark.parametrize("keep_count", [0, 1, 63, 65, 511, 512, 576, -64, True, 192.0])
def test_invalid_survivor_counts(keep_count):
    with pytest.raises(ValueError, match="keep-count"):
        cases.benchmark_modes(keep_count)


@pytest.mark.parametrize("mode", ["native", "direct", "triton", "kernel", "adapter"])
def test_removed_cache_paths_fail_before_fixture_setup(mode):
    with pytest.raises(ValueError, match="modes"):
        cases.selected_cases(cases.parser().parse_args(["--modes", mode]))


def test_paired_ratios_and_round_percentile():
    result = cases.paired_ratios({"baseline": [1.0, 2.0], "remnant": [2.0, 4.0]})
    assert result["remnant_over_baseline"]["samples"] == [2.0, 2.0]
    assert cases.summary([1.0, 2.0, 3.0])["p95"] == pytest.approx(2.9)
    with pytest.raises(ValueError):
        cases.paired_ratios({"baseline": [1.0, 2.0], "remnant": [1.0]})


def test_prefill_read_matrix_shared_seeds_and_explicit_selection():
    args = cases.parser().parse_args(["--suite", "prefill-read"])
    matrix = cases.selected_cases(args)
    assert len(matrix) == 20
    assert {c.history_length for c in matrix} == {143360}
    assert {c.query_length for c in matrix} == {128, 512, 1536, 4096, 8192}
    assert {c.heads for c in matrix} == {64, 128}
    assert {c.stage for c in matrix} == set(cases.PREFILL_STAGES)
    assert {c.cache_policy for c in matrix} == {"warm", "rotating"}
    fixtures = {}
    for case in matrix:
        seed = cases.case_seed(case, cases.SEED)
        assert fixtures.setdefault(case.fixture_name, seed) == seed
        assert cases.case_suite(case) == "prefill-read"
    assert len(fixtures) == 10
    assert len(cases.selected_profile_matrix(suite="prefill-read")) == 60
    # Keep original cases/names/seeds and explicit historical reproduction.
    legacy = cases.parser().parse_args(
        ["--suite", "prefill-read", "--query-chunks", "512,1536,8192"]
    )
    original = cases.selected_cases(legacy)
    assert len(original) == 12
    assert original == [c for c in matrix if c.query_length in (512, 1536, 8192)]
    selected = cases.parser().parse_args(
        ["--suite", "prefill-read", "--case", "prefill_h64_s143360_q128_warm_complete"]
    )
    assert [c.name for c in cases.selected_cases(selected)] == [selected.case]
    for argv in (
        ["--suite", "prefill-read", "--modes", "baseline,triton"],
        ["--suite", "prefill-read", "--keep-count", "192"],
        ["--profile-path", "packed192"],
        ["--suite", "prefill-read", "--histories", "1024"],
        ["--prefill-reader", "direct"],
        ["--prefill-reader", "fused"],
        ["--native-library", "/tmp/retired.so"],
        ["--suite", "decode", "--prefill-reader", "fused"],
    ):
        with pytest.raises((ValueError, SystemExit)):
            cases.selected_cases(cases.parser().parse_args(argv))


def test_prefill_three_way_ratios_and_timing_coverage():
    import copy
    import hashlib
    from dataclasses import asdict

    samples = {"baseline": [2.0, 4.0], "packed192": [1.0, 2.0], "packed256": [1.5, 3.0]}
    ratios = cases.paired_ratios(samples)
    assert ratios["packed192_over_baseline"]["samples"] == [0.5, 0.5]
    assert ratios["packed192_over_packed256"]["mean"] == pytest.approx(2 / 3)
    payload = {
        "protocol": cases.PREFILL_PROTOCOL,
        "schema_version": cases.RESULT_SCHEMA_VERSION,
        "config": {"prefill_backend": cases.PREFILL_BACKEND},
        "status": "passed",
        "cases": [
            {
                "suite": "prefill-read",
                "name": c.name,
                "valid": True,
                "case": asdict(c),
                "common_inputs_sha256": hashlib.sha256(
                    c.fixture_name.encode()
                ).hexdigest(),
                "path_layouts": cases.prefill_path_layouts(),
                "prefill_backend": cases.PREFILL_BACKEND,
                "paths": {m: {"samples": [1.0] * 30} for m in cases.PREFILL_VARIANTS},
            }
            for c in cases.prefill_read_cases()
        ],
    }
    cases.validate_timing(payload, suite="prefill-read")
    with pytest.raises(RuntimeError, match="protocol"):
        cases.validate_timing({**payload, "protocol": "remnant-packed-prefill-v2"}, suite="prefill-read")
    candidate = copy.deepcopy(payload)
    candidate["cases"][0]["prefill_backend"] = "split"
    with pytest.raises(RuntimeError, match="backend mismatch"):
        cases.validate_timing(candidate, suite="prefill-read")
    for change in (
        lambda p: p["cases"].pop(),
        lambda p: p.update(
            cases=[
                c for c in p["cases"] if c["case"]["query_length"] in (512, 1536, 8192)
            ]
        ),
        lambda p: p["cases"][0]["paths"].pop("packed256"),
        lambda p: p["cases"][0]["path_layouts"]["packed192"].update(record_bytes=328),
        lambda p: p.update(protocol=cases.PROTOCOL),
        lambda p: p["cases"][0].update(common_inputs_sha256="a" * 64),
    ):
        bad = copy.deepcopy(payload)
        change(bad)
        with pytest.raises(RuntimeError):
            cases.validate_timing(bad, suite="prefill-read")


def test_profile_application_replay_cannot_overwrite_another_result():
    import copy

    config = {
        "suite": "prefill-read",
        "profile_path": "packed192",
        "profile_replay_id": "owner:case",
    }
    payload = {
        "config": config.copy(),
        "schema_version": cases.RESULT_SCHEMA_VERSION,
        "protocol": cases.PREFILL_PROTOCOL,
        "status": "passed",
        "cases": [{"valid": True, "path": "packed192"}],
    }
    cases.verify_profile_replay(payload, config)
    with pytest.raises(FileExistsError):
        cases.verify_profile_replay({**payload, "protocol": "remnant-packed-prefill-v2"}, config)
    for change in (
        lambda p: p["config"].update(profile_replay_id="other"),
        lambda p: p.update(status="failed"),
        lambda p: p["cases"][0].update(path="baseline"),
    ):
        bad = copy.deepcopy(payload)
        change(bad)
        with pytest.raises(FileExistsError):
            cases.verify_profile_replay(bad, config)


def test_prefill_profile_batches_preserve_case_selection_and_replay_identity():
    import copy

    catalog = cases.prefill_read_cases()
    names = [c.name for c in catalog[:2]]
    args = cases.parser().parse_args(
        ["--suite", "prefill-read", "--profile-path", "packed192"]
    )
    assert cases.selected_cases(args) == catalog
    args.case = ",".join(reversed(names))
    assert cases.selected_cases(args) == catalog[:2]
    for invalid in (names[0] + ",", names[0] + "," + names[0], "missing"):
        args.case = invalid
        with pytest.raises(ValueError, match="unknown or ambiguous"):
            cases.selected_cases(args)
    config = {
        "suite": "prefill-read",
        "profile_path": "packed192",
        "profile_replay_id": "owner:batch",
    }
    payload = {
        "config": config.copy(),
        "schema_version": cases.RESULT_SCHEMA_VERSION,
        "protocol": cases.PREFILL_PROTOCOL,
        "status": "passed",
        "cases": [{"name": n, "valid": True, "path": "packed192"} for n in names],
    }
    cases.verify_profile_replay(payload, config)
    for change in (
        lambda p: p["cases"][1].update(name=names[0]),
        lambda p: p["cases"][1].update(valid=False),
        lambda p: p["cases"].clear(),
    ):
        bad = copy.deepcopy(payload)
        change(bad)
        with pytest.raises(FileExistsError):
            cases.verify_profile_replay(bad, config)


@pytest.mark.parametrize("mode", ["baseline", "remnant"])
@pytest.mark.parametrize("fail", [False, True])
def test_prefill_profile_nvtx_wraps_only_warmed_operation_and_cleans_up(fail, mode):
    import ast
    from contextlib import contextmanager, nullcontext
    from types import SimpleNamespace

    function = next(
        n
        for n in ast.parse((ROOT / "benchmark/remnant/microbench.py").read_text()).body
        if isinstance(n, ast.FunctionDef) and n.name == "profile_case"
    )
    state = {"profiler": False, "nvtx": None}
    observations = []

    def start():
        state["profiler"] = True
        return (0,)

    def stop():
        state["profiler"] = False
        return (0,)

    @contextmanager
    def nvtx(name):
        state["nvtx"] = name
        try:
            yield
        finally:
            state["nvtx"] = None

    def call():
        observations.append(state.copy())
        if fail and state["profiler"]:
            raise RuntimeError("operation failed")

    cuda = SimpleNamespace(
        cudart=lambda: SimpleNamespace(cudaProfilerStart=start, cudaProfilerStop=stop),
        synchronize=lambda: None,
        nvtx=SimpleNamespace(range=nvtx),
    )
    namespace = {
        "torch": SimpleNamespace(cuda=cuda),
        "Operation": object,
        "PrefillReadCase": cases.PrefillReadCase,
        "configure": lambda *a: None,
        "nullcontext": nullcontext,
    }
    exec(
        compile(ast.Module(body=[function], type_ignores=[]), "microbench.py", "exec"),
        namespace,
    )
    case = cases.PrefillReadCase(64, 4100, 8, "complete")
    path = "baseline" if mode == "baseline" else "packed192"
    op = SimpleNamespace(
        mode=mode,
        key=path,
        keep_count=192,
        validate=lambda: None,
        call=call,
        expected_kernels=(),
    )
    if fail:
        with pytest.raises(RuntimeError, match="operation failed"):
            namespace["profile_case"](case, op, SimpleNamespace(warmup=10))
    else:
        result = namespace["profile_case"](case, op, SimpleNamespace(warmup=10))
        assert result["capture_range"] == f"remnant_{case.name}_{path}"
        verify_prefill_profile_launches(mode, result)
    assert observations[:10] == [{"profiler": False, "nvtx": None}] * 10
    assert observations[10:] == [
        {"profiler": True, "nvtx": f"remnant_{case.name}_{path}"}
    ]
    assert state == {"profiler": False, "nvtx": None}


def verify_prefill_profile_launches(mode, profile):
    import csv
    import io

    def export(names):
        output = io.StringIO()
        writer = csv.writer(output)
        writer.writerow(["ID", "Kernel Name", "Metric Name", "Metric Unit", "Metric Value"])
        for launch, kernel in enumerate(names):
            for metric in (
                "gpu__time_duration.sum",
                "dram__bytes_read.sum",
                "dram__bytes_write.sum",
                "lts__t_sectors_op_read.sum",
                "lts__t_sectors_op_write.sum",
                "lts__t_sector_hit_rate.pct",
            ):
                writer.writerow([str(launch), kernel, metric, "unit", "1"])
        return cases.profile_summary(
            output.getvalue(),
            profile["expected_kernels"],
            traffic_only=True,
            minimum_launches=profile["minimum_launches"],
            forbidden_launches=profile["forbidden_launches"],
        )

    baseline_launches = [
        "dequantize_k_cache_paged",
        "dequantize_k_cache_paged",
        "sparse_attn_fwd_kernel",
        "elementwise_kernel<MulFunctor>",
        "elementwise_kernel<MulFunctor>",
    ]
    remnant_launches = ["attention_kernel"]
    expected = baseline_launches if mode == "baseline" else remnant_launches
    assert len(export(expected)["kernels"]) == len(set(expected))
    if mode == "baseline":
        for i in (0, 2, 3):
            with pytest.raises(RuntimeError, match="launch coverage"):
                export(baseline_launches[:i] + baseline_launches[i + 1 :])
    else:
        with pytest.raises(RuntimeError, match="unexpected kernels"):
            export(baseline_launches + remnant_launches)
        with pytest.raises(RuntimeError, match="unexpected kernels"):
            export(remnant_launches + ["unpack_cache_kernel"])


@pytest.mark.parametrize("inner_calls", [1, 4])
@pytest.mark.parametrize("round_order,rounds", [("shuffled", 2), ("balanced", 3)])
def test_prefill_timing_preserves_variant_configuration_and_pairing(
    inner_calls, round_order, rounds
):
    import ast
    import random
    from types import SimpleNamespace
    from unittest.mock import Mock

    function = next(
        n
        for n in ast.parse((ROOT / "benchmark/remnant/microbench.py").read_text()).body
        if isinstance(n, ast.FunctionDef) and n.name == "time_case"
    )
    configure = Mock()
    ops = [
        SimpleNamespace(
            key=key,
            mode=mode,
            keep_count=count,
            call=lambda v=v: v,
            validate=Mock(),
            inner_calls=inner_calls,
        )
        for key, mode, count, v in (
            ("baseline", "baseline", 256, 1.0),
            ("packed192", "remnant", 192, 2.0),
            ("packed256", "remnant", 256, 3.0),
        )
    ]
    for op in ops:

        def checked_call(op=op):
            assert configure.call_args.args == (op.mode, op.keep_count)
            return {"baseline": 1.0, "packed192": 2.0, "packed256": 3.0}[op.key]

        op.call = checked_call
    namespace = {
        "Operation": object,
        "DecodeCase": cases.DecodeCase,
        "configure": configure,
        "measure": lambda call, repeats: call(),
        "paired_samples": shared_timing.paired_samples,
        "case_seed": cases.case_seed,
        "random": random,
        "summary": cases.summary,
        "paired_ratios": cases.paired_ratios,
    }
    exec(
        compile(ast.Module(body=[function], type_ignores=[]), "microbench.py", "exec"),
        namespace,
    )
    args = SimpleNamespace(
        repeats=100, prefill_repeats=20, warmup=0, rounds=rounds, seed=cases.SEED,
        round_order=round_order,
    )
    result = namespace["time_case"](cases.PrefillReadCase(64, 4096, 8), ops, args)
    # A call that makes several kernel calls is timed as one of them, over as many.
    assert result["paths"]["packed192"]["samples"] == [2.0 / inner_calls] * rounds
    assert result["repeats"] == 20 // inner_calls
    assert result.get("inner_calls", 1) == inner_calls
    assert result["paired_ratios"]["packed192_over_baseline"]["mean"] == 2.0
    timed = [c.args for c in configure.call_args_list][-3 * rounds :]
    assert ("remnant", 192) in timed
    if round_order == "balanced":
        # Each path leads one round, takes the middle of one and closes one.
        assert all(len(set(timed[position::3])) == 3 for position in range(3))
    assert all(op.validate.call_count == 2 for op in ops)
    ops[0].inner_calls += 1
    with pytest.raises(ValueError, match="equally many inner calls"):
        namespace["time_case"](cases.PrefillReadCase(64, 4096, 8), ops, args)


def test_prefill_traffic_requires_reads_writes_hits_and_launch_coverage():
    import csv
    import io

    metrics = (
        "gpu__time_duration.sum",
        "dram__bytes_read.sum",
        "dram__bytes_write.sum",
        "lts__t_sectors_op_read.sum",
        "lts__t_sectors_op_write.sum",
        "lts__t_sector_hit_rate.pct",
    )

    def export(omit=None, launches=2, omit_launch=None):
        output = io.StringIO()
        writer = csv.writer(output)
        writer.writerow(
            ["ID", "Kernel Name", "Metric Name", "Metric Unit", "Metric Value"]
        )
        for launch in range(launches):
            for metric in metrics:
                if metric != omit or (
                    omit_launch is not None and launch != omit_launch
                ):
                    writer.writerow(
                        [str(launch), "dequantize_k_cache_paged", metric, "unit", "1"]
                    )
        return output.getvalue()

    result = cases.profile_summary(
        export(), ["dequantize"], traffic_only=True, minimum_launches={"dequantize": 2}
    )
    assert len(result["metrics"]) == 12
    for metric in metrics:
        with pytest.raises(RuntimeError, match="coverage"):
            cases.profile_summary(
                export(omit=metric), ["dequantize"], traffic_only=True
            )
        with pytest.raises(RuntimeError, match="per-launch metric coverage"):
            cases.profile_summary(
                export(omit=metric, omit_launch=1), ["dequantize"], traffic_only=True
            )
    with pytest.raises(RuntimeError, match="launch coverage"):
        cases.profile_summary(
            export(launches=1),
            ["dequantize"],
            traffic_only=True,
            minimum_launches={"dequantize": 2},
        )


def test_baseline_repage_preserves_values_scales_and_zero_padding():
    import ast

    import torch

    tree = ast.parse((ROOT / "benchmark/remnant/microbench.py").read_text())
    function = next(
        n
        for n in tree.body
        if isinstance(n, ast.FunctionDef) and n.name == "repage_baseline"
    )
    namespace = {"torch": torch, "PAGE_SIZE": 64}
    exec(
        compile(ast.Module(body=[function], type_ignores=[]), "microbench.py", "exec"),
        namespace,
    )
    source = torch.randint(0, 256, (3, 37632), dtype=torch.uint8)
    for page_size in (128, 256):
        target = namespace["repage_baseline"](source, 130, page_size)
        for row in range(130):
            sp, sr = divmod(row, 64)
            tp, tr = divmod(row, page_size)
            assert torch.equal(
                source[sp, sr * 576 : (sr + 1) * 576],
                target[tp, tr * 576 : (tr + 1) * 576],
            )
            assert torch.equal(
                source[sp, 64 * 576 + sr * 8 : 64 * 576 + (sr + 1) * 8],
                target[tp, page_size * 576 + tr * 8 : page_size * 576 + (tr + 1) * 8],
            )
        for row in range(130, len(target) * page_size):
            page, offset = divmod(row, page_size)
            assert not bool(target[page, offset * 576 : (offset + 1) * 576].any())


@pytest.mark.parametrize("heads", [64, 128])
@pytest.mark.parametrize("policy", cases.PREFILL_POLICIES)
def test_gpu_prefill_read_complete_fixture(heads, policy, benchmark):
    import torch

    with torch.inference_mode():
        ops, record = benchmark.prefill_read_operations(
            benchmark.PrefillReadCase(heads, 4100, 8, cache_policy=policy), cases.SEED
        )
        assert [op.key for op in ops] == list(cases.PREFILL_VARIANTS)
        assert record["workspace_bytes"]["remnant"] == 0
        assert record["workspace_bytes"]["baseline"] > 0
        for op in ops:
            op.validate()


def test_prefill_workspace_dtype_and_independent_constant_attention_on_cpu():
    import ast
    import math
    from types import SimpleNamespace
    from unittest.mock import patch

    import torch

    tree = ast.parse((ROOT / "benchmark/remnant/microbench.py").read_text())
    factory = next(
        n for n in tree.body if getattr(n, "name", None) == "prefill_read_operations"
    )
    validate = next(
        n
        for n in ast.walk(factory)
        if isinstance(n, ast.FunctionDef) and n.name == "validate"
    )
    # Two all-one KV rows, queries producing unit scores, and a zero sink:
    # SGL's public max/LSE outputs are log2(e) and log2(2e), while output
    # coordinates are 2e/(2e+1). Nonzero logits expose a log-base mismatch.
    # The reference stays FP32; the production workspace/output are BF16.
    workspaces = [torch.ones((2, 1, 512), dtype=torch.bfloat16)]
    q = torch.zeros((1, 2, 512))
    q[..., 0] = math.sqrt(512)
    cursor = [7]
    namespace = dict(
        torch=torch,
        math=math,
        ATOL=2e-2,
        RTOL=2e-2,
        call=lambda: (
            torch.full(
                (1, 2, 512), 2 * math.e / (2 * math.e + 1), dtype=torch.bfloat16
            ),
            torch.full((1, 2), 1 / math.log(2)),
            torch.full((1, 2), (1 + math.log(2)) / math.log(2)),
        ),
        configure=lambda *args: None,
        mode="baseline",
        keep_count=256,
        expected_workspace=torch.ones((2, 512), dtype=torch.float32),
        workspaces=workspaces,
        stock=True,
        split_workspace=None,
        sources=[],
        cursor=cursor,
        label="baseline",
        banks=1,
        case=SimpleNamespace(name="constant-prefill"),
        q=q,
        indices=torch.tensor([[[0, 1]]]),
        lengths=torch.tensor([2]),
        sample_ids=torch.tensor([0]),
        sink=torch.zeros(2),
    )
    original_arange = torch.arange
    def cpu_arange(*args, **kwargs):
        kwargs.pop("device", None)
        return original_arange(*args, **kwargs)
    exec(compile(ast.Module(body=[validate], type_ignores=[]), "microbench.py", "exec"), namespace)
    with patch.object(torch, "arange", side_effect=cpu_arange):
        namespace["validate"]()
    assert cursor[0] == 0


@pytest.fixture
def benchmark(monkeypatch):
    import torch

    if not torch.cuda.is_available():
        pytest.skip("H100 numerical/graph validation requires CUDA")
    library = os.environ.get("REMNANT_BASELINE_STORE_LIBRARY")
    if not library:
        pytest.fail("CPU-built baseline library required; no automatic GPU build")
    module = load_module(
        "_cache_benchmark", ROOT / "benchmark/remnant/microbench.py"
    )
    from tvm_ffi import load_module as load_baseline

    monkeypatch.setattr(module, "BASELINE_STORE_MODULE", load_baseline(library))
    return module


@pytest.mark.parametrize("fail", [False, True])
def test_benchmark_fixture_restores_loaded_module(fail, monkeypatch):
    from types import SimpleNamespace

    import torch

    original, shared_library = object(), object()
    module = SimpleNamespace(BASELINE_STORE_MODULE=original)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setenv("REMNANT_BASELINE_STORE_LIBRARY", "fixture.so")
    monkeypatch.setitem(
        benchmark.__wrapped__.__globals__, "load_module", lambda *_: module
    )

    def load_library(path):
        assert path == "fixture.so"
        return shared_library

    monkeypatch.setitem(sys.modules, "tvm_ffi", SimpleNamespace(load_module=load_library))
    try:
        with monkeypatch.context() as patch:
            assert benchmark.__wrapped__(patch).BASELINE_STORE_MODULE is shared_library
            if fail:
                raise RuntimeError("fixture body")
    except RuntimeError as exc:
        assert fail and str(exc) == "fixture body"
    assert module.BASELINE_STORE_MODULE is original


@pytest.mark.parametrize("keep_count", [192, 256])
@pytest.mark.parametrize(
    "heads,batch,length",
    [
        (case.heads, case.batch, case.topk_length)
        for case in cases.selected_cases(
            cases.parser().parse_args(["--suite", "decode"])
        )
    ],
)
def test_gpu_decode_outputs(heads, batch, length, keep_count, benchmark):
    import torch

    with torch.inference_mode():
        ops, identity = benchmark.decode_operations(
            benchmark.DecodeCase(heads, batch, length), cases.SEED, keep_count
        )
        assert identity["baseline_layout"] == "unpruned upstream layout"
        for op in ops:
            op.validate()


@pytest.mark.parametrize("keep_count", [192, 256])
@pytest.mark.parametrize("case", cases.store_cases(), ids=lambda c: c.name)
def test_gpu_store_contract(case, keep_count, benchmark):
    import torch

    with torch.inference_mode():
        ops, _ = benchmark.store_operations(
            benchmark.StoreCase(case.phase, case.rows, case.layout),
            cases.SEED,
            keep_count,
        )
        for op in ops:
            op.validate()


def test_gpu_all_survivor_counts_preserve_baseline_and_raw_inputs(benchmark):
    import torch

    identity = baseline_hash = None
    with torch.inference_mode():
        for keep_count in cases.KEEP_COUNTS:
            ops, record = benchmark.decode_operations(
                benchmark.DecodeCase(64, 8, 512),
                cases.SEED,
                keep_count,
                ("baseline", "remnant"),
            )
            assert [op.mode for op in ops] == ["baseline", "remnant"]
            assert record["packed_keep_count"] == keep_count
            assert record["packed_record_bytes"] == keep_count + 72
            assert ops[1].owned[2]["remnant"][0].shape[-1] == keep_count
            current_baseline = benchmark.tensor_hash(dict(cache=ops[0].owned[3]))
            if identity is not None:
                assert record["common_inputs_sha256"] == identity
                assert current_baseline == baseline_hash
            identity, baseline_hash = record["common_inputs_sha256"], current_baseline
            for op in ops:
                op.validate()


@pytest.mark.parametrize("keep_count", [64, 192, 256, 448])
def test_gpu_graph_replay_changes_queries_lengths_and_selections(keep_count, benchmark):
    import torch

    with torch.inference_mode():
        ops, _ = benchmark.decode_operations(
            benchmark.DecodeCase(64, 8, 512), cases.SEED, keep_count
        )
        captured = [benchmark.capture(op, 3) for op in ops]
        # Shared tensors retain their addresses. Duplicate selections, invalid
        # entries and partial lengths exercise reconstruction and direct reads.
        _, q, _, _, _, _, _, physical, raw, lengths, _ = ops[0].owned
        q.mul_(0.75)
        physical[:, :, 1] = physical[:, :, 0]
        raw[:, :, 1] = raw[:, :, 0]
        physical[:, :, 2] = -1
        raw[:, :, 2] = -1
        lengths.fill_(317)
        for op, (graph, output) in zip(ops, captured):
            benchmark.configure(op.mode, op.keep_count)
            graph.replay()
            torch.cuda.synchronize()
            # Validate actual captured outputs against fresh independent
            # references, rather than letting an eager call hide graph errors.
            _, swa_storage = op.owned[3:5]
            swa = benchmark.decode_baseline(swa_storage).reshape(8, 64, 512)
            rows = benchmark.decode_baseline(op.owned[3])[:4096]
            if op.mode != "baseline":
                cache = op.owned[2][op.mode]
                decoded = benchmark.unpack_rows_ref(
                    *(t.flatten(0, 1)[:4096] for t in cache)
                )
                positions = (torch.arange(4096, device="cuda") * 3 + 17) * 4
                rows = benchmark.rotate_tail(decoded, positions, op.owned[6])
            expected = benchmark.attention_reference(q, swa, rows, physical, lengths)
            benchmark.check_output(output, expected, f"graph/{op.mode}")


def test_cli_defaults_and_supplemental_matrix():
    args = cases.parser().parse_args([])
    assert (
        args.seed,
        args.warmup,
        args.rounds,
        args.repeats,
        args.prefill_repeats,
    ) == (20260919, 10, 30, 100, 20)
    assert args.batches == "8,16,24,28,32"
    assert args.topk_lengths == "512"
    assert len(cases.selected_cases(args)) == 35
    args = cases.parser().parse_args(["--suite", "decode", "--batches", "64"])
    assert len(cases.selected_cases(args)) == 2
    assert all(c.batch == 64 for c in cases.selected_cases(args))
    for argv in (
        ["--case", "missing"],
        ["--profile-mode", "remnant"],
        ["--rounds", "1"],
        ["--repeats", "0"],
    ):
        with pytest.raises(ValueError):
            cases.selected_cases(cases.parser().parse_args(argv))


def test_case_seed_independent_of_enumeration_and_matrix_identity():
    a, b = cases.store_cases()[:2]
    assert cases.case_seed(a, cases.SEED) != cases.case_seed(b, cases.SEED)
    assert cases.case_seed(a, cases.SEED) != cases.case_seed(a, cases.SEED + 1)
    assert cases.matrix_digest([a, b]) != cases.matrix_digest([b, a])


def test_json_and_flat_csv_schema(tmp_path):
    import csv
    import json

    result = {
        "protocol": cases.PROTOCOL,
        "schema_version": cases.RESULT_SCHEMA_VERSION,
        "environment": {"device": "fixture"},
        "source": {"binaries": {"test.so": "hash"}},
        "cases": [
            {
                "suite": "decode",
                "name": "example",
                "case": {"batch": 8},
                "packed_keep_count": 192,
                "packed_record_bytes": 264,
                "common_inputs_sha256": "inputs",
                "execution": "cuda_graph",
                "valid": True,
                "paths": {m: cases.summary([1.0, 2.0]) for m in ("baseline", "remnant")},
                "paired_ratios": {},
            }
        ],
    }
    base = tmp_path / "timing"
    cases.write_results(result, base)
    assert json.loads(base.with_suffix(".json").read_text()) == result
    rows = list(csv.DictReader(base.with_suffix(".csv").open()))
    row = rows[0]
    assert json.loads(row["samples_ms"]) == [1.0, 2.0]
    assert json.loads(row["source"]) == result["source"]
    assert row["protocol"] == cases.PROTOCOL and row["input_sha256"] == "inputs"
    assert [r["packed_keep_count"] for r in rows] == ["192", "192"]
    assert [r["record_bytes"] for r in rows] == ["584", "264"]


@pytest.mark.parametrize("keep_count", cases.KEEP_COUNTS)
def test_timing_validation_matches_requested_modes_and_survivor_identity(keep_count):
    import copy

    modes = cases.benchmark_modes(keep_count)
    payload = {
        "protocol": cases.PROTOCOL,
        "schema_version": cases.RESULT_SCHEMA_VERSION,
        "status": "passed",
        "config": {"keep_count": keep_count},
        "cases": [
            {
                "suite": "decode" if isinstance(case, cases.DecodeCase) else "store",
                "name": case.name,
                "valid": True,
                "packed_keep_count": keep_count,
                "packed_record_bytes": keep_count + 72,
                "paths": {m: {"samples": [1.0] * 30} for m in modes},
            }
            for case in cases.selected_cases(cases.parser().parse_args([]))
        ],
    }
    cases.validate_timing(payload, keep_count=keep_count)
    with pytest.raises(RuntimeError, match="protocol"):
        cases.validate_timing({**payload, "protocol": "remnant-shared-cache-v2"}, keep_count=keep_count)
    for field, value in (("packed_keep_count", 512), ("packed_record_bytes", 584)):
        bad = copy.deepcopy(payload)
        bad["cases"][0][field] = value
        with pytest.raises(RuntimeError):
            cases.validate_timing(bad, keep_count=keep_count)
    bad = copy.deepcopy(payload)
    bad["cases"][0]["paths"].pop("remnant")
    with pytest.raises(RuntimeError):
        cases.validate_timing(bad, keep_count=keep_count)
    bad = copy.deepcopy(payload)
    bad["config"]["keep_count"] = 512
    with pytest.raises(RuntimeError):
        cases.validate_timing(bad, keep_count=keep_count)


@pytest.mark.parametrize("keep_count", [64, 192, 256, 448])
def test_gpu_store_graph_replay_changes_inputs_and_destinations(keep_count, benchmark):
    import torch

    with torch.inference_mode():
        ops, _ = benchmark.store_operations(
            benchmark.StoreCase("decode", 25), cases.SEED, keep_count
        )
        captured = [benchmark.capture(op, 3) for op in ops]
        (
            x,
            weight,
            metadata,
            baseline_plan,
            baseline_cache,
            caches_,
            freqs,
            loc,
            baseline_loc,
        ) = ops[0].owned
        x.mul_(0.37).add_(0.013)
        weight.mul_(1.2)
        loc.copy_(loc.roll(3))
        baseline_loc.copy_(loc)
        for op, (graph, output) in zip(ops, captured):
            benchmark.configure(op.mode, op.keep_count)
            graph.replay()
        torch.cuda.synchronize()
        ids = loc.long()
        expected = benchmark.pack_rows_ref(
            x,
            benchmark.topmag_keep_mask(x, keep_count / 512),
            weight,
            benchmark.EPS,
            keep_count=keep_count,
        )
        for mode in caches_:
            actual = tuple(
                benchmark.indexed_rows(t.flatten(0, 1), ids) for t in caches_[mode]
            )
            assert torch.equal(actual[1], expected[1])
            torch.testing.assert_close(
                benchmark.unpack_rows_ref(*actual),
                benchmark.unpack_rows_ref(*expected),
                atol=benchmark.ATOL,
                rtol=benchmark.RTOL,
            )
        if "remnant" in caches_:
            for a, b in zip(caches_["remnant"], caches_["remnant"]):
                assert torch.equal(a, b)
        expected_baseline = benchmark.baseline_reference(
            x, weight, torch.zeros(25, device="cuda", dtype=torch.long), freqs
        )
        torch.testing.assert_close(
            benchmark.decode_baseline(baseline_cache)[ids],
            expected_baseline,
            atol=benchmark.ATOL,
            rtol=benchmark.RTOL,
        )


def test_quantization_reference_accepts_rounding_and_rejects_wrong_codes():
    import torch

    reference = load_module(
        "_quantization_contract",
        ROOT / "python/sglang/benchmark/remnant/quantization.py",
    )
    x, weight = torch.ones(1, 512), torch.ones(512)
    values, codes = torch.ones(1, 512), torch.full((1, 8), 119, dtype=torch.uint8)
    reference.check_fp8_storage(values, codes, x, weight, 1e-6, "cpu")
    for field in ("value", "scale"):
        bad_values, bad_codes = values.clone(), codes.clone()
        if field == "value":
            bad_values[0, 0] = 1.125
        else:
            bad_codes[0, 0] = 120
        with pytest.raises(AssertionError):
            reference.check_fp8_storage(bad_values, bad_codes, x, weight, 1e-6, "cpu")


@pytest.mark.parametrize("count", cases.KEEP_COUNTS)
def test_portable_packed_codec_and_profile_contract(count):
    """Real Torch numerics without importing SGLang's CUDA-only package startup."""
    import importlib

    import torch

    runtime = load_module(
        "_portable_remnant", ROOT / "python/sglang/srt/remnant/__init__.py"
    )
    reference = importlib.import_module("_portable_remnant.reference")
    x = torch.arange(512, dtype=torch.float32).repeat(3, 1) / 127
    x[1].zero_()
    mask = reference.topmag_keep_mask(x, count / 512)
    assert torch.equal(mask.sum(-1), torch.full((3,), count))
    assert mask[0, : 512 - count].sum() == 0
    values, bitmap, scales = reference.pack_rows_ref(
        x, mask, torch.ones(512), 1e-6, keep_count=count
    )
    assert values.numel() + bitmap.nbytes + scales.numel() == 3 * (count + 72)
    decoded = reference.unpack_rows_ref(values, bitmap, scales)
    assert decoded.dtype == torch.bfloat16
    assert torch.isfinite(decoded).all() and (decoded[~mask] == 0).all()
    assert (decoded[1] == 0).all()
    masked = x.masked_fill(~mask, 0)
    normalized = (
        masked * torch.rsqrt(masked.square().mean(-1, keepdim=True) + 1e-6)
    ).bfloat16()
    # E4M3 nearest rounding has <= 1/16 relative error (plus BF16 rounding).
    torch.testing.assert_close(
        decoded.float(), normalized.float(), atol=0.001, rtol=0.065
    )


# GLM owns a separate protocol; importing it must not load torch/FlashMLA.
glm = load_module(
    "_glm_attention_contract", ROOT / "python/sglang/benchmark/remnant/glm_attention.py"
)
shared_timing = load_module(
    "_remnant_shared_timing", ROOT / "python/sglang/benchmark/remnant/timing.py"
)


def test_cache_benchmark_seed_is_independent_of_result_protocol_version():
    assert cases.case_seed(cases.DecodeCase(64, 8, 512), cases.SEED) == 3427004522
    prefill = cases.PrefillReadCase(64, 4096, 8)
    assert cases.case_seed(prefill, cases.SEED) == 3101805229
    case = glm.cases("decode")[0]
    assert glm.case_seed(case) == 1242256696
    assert glm.case_seed(case, 2) == 1031089781


def test_glm_matrix_order_and_baseline_identity():
    matrix = glm.cases()
    assert len(matrix) == len({c.name for c in matrix}) == 128
    assert sum(c.phase == "decode" for c in matrix) == 48
    assert sum(c.phase == "prefill" for c in matrix) == 80
    assert all(c.heads == 16 for c in matrix[:64])
    assert all(c.heads == 8 for c in matrix[64:])
    for heads in (16, 8):
        subset = [c for c in matrix if c.heads == heads]
        assert [c.phase for c in subset[:24]] == ["decode"] * 24
    assert glm.MODES == ("baseline", "remnant")


def test_glm_grouped_causal_prefill_and_shared_prefix():
    import numpy as np

    for phase in (0, 3):
        for locality in ("independent", "shared"):
            case = glm.Case("prefill", 16, 8, phase, locality, "warm")
            ids = glm.logical_selection(case)
            assert np.array_equal(ids, glm.logical_selection(case))
            first = glm.HISTORY + (4 if phase == 0 else 3)
            for q, row in enumerate(ids):
                groups = row[:2048].reshape(512, 4)
                assert len(np.unique(groups[:, 0])) == 512
                assert np.all(groups[:, 0] % 4 == 0)
                assert np.array_equal(
                    groups - groups[:, :1], np.tile(np.arange(4), (512, 1))
                )
                length = first + q
                assert np.all(row[row >= 0] < length)
                tail = length % 4
                assert np.array_equal(
                    row[2048 : 2048 + tail], np.arange(length - tail, length)
                )
                assert np.all(row[2048 + tail :] == -1)
            if locality == "shared":
                assert np.all(ids[:, :2048] == ids[0, :2048])
            else:
                assert not np.array_equal(ids[0, :2048], ids[1, :2048])


def test_glm_separate_decode_requests_and_page_mapping():
    import numpy as np

    case = glm.Case("decode", 8, 8, 3, "independent", "warm")
    logical, physical = glm.logical_selection(case), glm.physical_selection(case)
    valid = logical >= 0
    assert np.array_equal(logical[valid] % 256, physical[valid] % 256)
    assert np.all(physical[valid] >= 256)
    for q in range(case.queries):
        selected = physical[q][physical[q] >= 0]
        assert np.all((selected - 256) // case.request_slots == q)
    assert np.array_equal(physical, glm.physical_selection(case))
    assert not np.array_equal(physical, glm.physical_selection(case, 1))


def test_glm_rotation_and_call_normalization():
    assert glm.rotation_count(2048, 50 * 1024**2) == 161
    assert (161 - 1) * 2048 * 320 <= 2 * 50 * 1024**2 < 161 * 2048 * 320
    assert glm.cycles_per_sample(1) == 100
    assert glm.cycles_per_sample(3) == 34
    assert glm.cycles_per_sample(161) == 1
    for value in (0, -1):
        with pytest.raises(ValueError):
            glm.cycles_per_sample(value)
        with pytest.raises(ValueError):
            glm.rotation_count(value, 1024)


def test_glm_shared_round_schedule_and_preconditioning():
    calls, before = [], []
    values, order = shared_timing.paired_samples(
        {m: lambda m=m: calls.append(m) for m in glm.MODES},
        30,
        123,
        34,
        balanced=True,
        before=before.append,
        sample=lambda call, repeat: (call(), float(repeat))[1],
    )
    assert order.count(["baseline", "remnant"]) == order.count(["remnant", "baseline"]) == 15
    assert before == calls == [m for row in order for m in row]
    assert values == {m: [34.0] * 30 for m in glm.MODES}
    assert shared_timing.round_orders(glm.MODES, 30, 123, balanced=True) == order
    with pytest.raises(ValueError):
        shared_timing.round_orders(glm.MODES, 3, 1, balanced=True)


def test_glm_cli_rejects_adapter_and_deepseek_options():
    for argv in (
        ["--modes", "baseline,adapter"],
        ["--modes", "native,direct"],
        ["--modes", "upstream,direct"],
        ["--keep-count", "256"],
        ["--baseline-store-library", "/tmp/baseline.so"],
        ["--suite", "store"],
        ["--profile-mode", "baseline"],
    ):
        with pytest.raises(SystemExit):
            glm.parser().parse_args(argv)
    args = glm.parser().parse_args(
        ["--model-family", "glm53", "--suite", "glm-attention"]
    )
    assert args.modes is None
    assert glm.experiment(args.suite, args.phase)[1] == ("baseline", "remnant")


def test_glm_entrypoint_dispatches_before_deepseek_imports():
    source = (ROOT / "benchmark/remnant/microbench.py").read_text()
    assert source.index("glm_main()") < source.index("from sgl_kernel import flash_mla")


def test_glm_rejects_incomplete_timing():
    with pytest.raises(RuntimeError, match="incomplete"):
        glm.validate_timing({"protocol": glm.PROTOCOL, "status": "incomplete"})
    with pytest.raises(RuntimeError, match="128-case"):
        glm.validate_timing({"protocol": glm.PROTOCOL, "status": "passed", "cases": []})


def _glm_complete_timing_payload():
    from dataclasses import asdict

    records = []
    for definition in glm.cases():
        banks = 1 if definition.policy == "warm" else 2
        records.append(
            dict(
                name=definition.name,
                case=asdict(definition),
                valid=True,
                fixture=dict(
                    banks=banks,
                    selected_rows_per_bank=[1] * banks,
                    l2_bytes=200,
                    projected_bytes=1,
                    memory_limit_bytes=2,
                    common_inputs_sha256="0" * 64,
                ),
                paths={m: cases.summary([1.0] * 30) for m in glm.MODES},
                round_orders=[["baseline", "remnant"], ["remnant", "baseline"]] * 15,
                execution="cuda_graph",
                cycles_per_sample=100 // banks,
                calls_per_sample=100,
                paired_ratios={"remnant_over_baseline": cases.summary([1.0] * 30)},
            )
        )
    return dict(protocol=glm.PROTOCOL, status="passed", cases=records)


def test_glm_full_timing_coverage_rejects_sample_and_cache_corruption():
    import copy

    payload = _glm_complete_timing_payload()
    glm.validate_timing(payload)
    for field, value in [
        ("calls_per_sample", 99),
        ("round_orders", [["baseline", "remnant"]] * 30),
    ]:
        changed = copy.deepcopy(payload)
        changed["cases"][0][field] = value
        with pytest.raises(RuntimeError):
            glm.validate_timing(changed)
    changed = copy.deepcopy(payload)
    changed["cases"][1]["fixture"]["l2_bytes"] = 10000
    with pytest.raises(RuntimeError, match="cache policy"):
        glm.validate_timing(changed)
    changed = copy.deepcopy(payload)
    changed["cases"][0]["paths"]["remnant"]["samples"] = [1.0] * 29
    with pytest.raises(RuntimeError, match="rounds"):
        glm.validate_timing(changed)


def test_glm_graph_pool_accounting_ignores_global_cache_changes():
    from types import SimpleNamespace

    pool = (7, 3)
    graph = SimpleNamespace(pool=lambda: pool)
    calls = []

    def snapshot(pool_id):
        calls.append(pool_id)
        # total_size includes inactive bytes, which also belong to this graph.
        return [
            dict(address=4096, total_size=8192, active_size=1024),
            dict(address=16384, total_size=4096, active_size=0),
        ]

    # No global memory_reserved query is available: its delta can be negative.
    cuda = SimpleNamespace(memory_snapshot=snapshot)
    assert glm.graph_reserved_bytes(cuda, graph) == 12288
    assert calls == [pool]
    for segments in (
        [],
        [dict(address=1, total_size=0)],
        [dict(address=1, total_size=2)] * 2,
    ):
        cuda.memory_snapshot = lambda pool_id: segments
        with pytest.raises(RuntimeError, match="Graph pool snapshot"):
            glm.graph_reserved_bytes(cuda, graph)


def test_glm_selected_initialization_covers_real_backing_locations():
    import numpy as np

    case = glm.Case("prefill", 16, 128, 3, "independent", "warm")
    ids = glm.physical_selection(case)
    locations = glm.selected_physical_rows(ids)
    assert len(locations) == len(set(ids[ids >= 0].tolist()))
    assert np.all(locations >= glm.PAGE)
    # Independent expected gather/scatter on shuffled pages and duplicated,
    # invalid, tail and request-offset positions. Unselected storage stays zero.
    baseline = np.zeros((locations.max() + 1, 2), dtype=np.int64)
    dense = np.arange(len(baseline) * 2, dtype=np.int64).reshape(-1, 2)
    baseline[locations] = dense[locations]
    np.testing.assert_array_equal(baseline[ids[ids >= 0]], dense[ids[ids >= 0]])
    assert not baseline[0].any()
    np.testing.assert_array_equal(
        glm.selected_physical_rows(np.array([-1, 257, 256, 257, -1, 1024])),
        [256, 257, 1024],
    )


def _glm_source_with_artifacts(tmp_path):
    import hashlib

    binary = tmp_path / "runtime.so"
    cubin = tmp_path / "partial.cubin"
    source = tmp_path / "device_kernel.cu"
    binary.write_bytes(b"runtime artifact")
    cubin.write_bytes(b"TileLang artifact")
    source.write_bytes(b"TileLang generated source")

    def digest(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()

    geometries = [
        (heads, inner, 32)
        for heads in (8, 16, 32, 64)
        for inner in (1, 2, 33, 66)
    ] + [(8, 17, 64), (16, 17, 64), (16, 9, 128)]
    widths = (64, 128, 192, 256, 320, 384, 448)
    variants = []
    combines = []
    for heads, inner, block_i in geometries:
        geometry = dict(
            heads=heads, inner=inner, block_i=block_i, source_sha256=digest(source)
        )
        combines.append(geometry)
        for width in (*widths, None) if block_i == 32 else (256,):
            variant = dict(
                geometry,
                packed=width is not None,
                cubin_path=str(cubin),
                cubin_sha256=digest(cubin),
            )
            if width is not None:
                variant["keep_count"] = width
            variants.append(variant)

    versions = dict(torch="torch", cuda="cuda", tilelang="tilelang")
    return dict(
        sources=glm.benchmark_source_hashes(ROOT / "python/sglang"),
        compiled_build=dict(
            model_family="glm53",
            sources={"sglang": "source-tree"},
            source_identities={"sglang": {"commit": "source-commit"}},
            binaries={str(binary): digest(binary)},
            glm_compile=dict(
                schema_version=2,
                attention_scale=glm.SCALE,
                tilelang_producers={str(c): digest(source) for c in widths},
                tilelang=variants,
                tilelang_combines=combines,
                cache_files={str(path): digest(path) for path in (cubin, source)},
            ),
            **versions,
        ),
        **versions,
    )


@pytest.mark.parametrize("fault", ["missing", "duplicate", "wrong width"])
def test_glm_resume_requires_each_keep_count_specialization(fault, tmp_path):
    source = _glm_source_with_artifacts(tmp_path)
    variants = source["compiled_build"]["glm_compile"]["tilelang"]
    index = next(
        i
        for i, v in enumerate(variants)
        if (v["heads"], v["inner"], v["block_i"], v.get("keep_count"))
        == (16, 33, 32, 448)
    )
    if fault == "missing":
        variants.pop(index)
    elif fault == "duplicate":
        variants.append(variants[index].copy())
    else:
        variants[index]["keep_count"] = 512
    with pytest.raises(RuntimeError, match="partial variants"):
        glm.verify_resume_artifacts(source)


def test_glm_resume_requires_identical_valid_ordered_prefix(tmp_path):
    import copy

    source = _glm_source_with_artifacts(tmp_path)
    previous = _glm_complete_timing_payload()
    previous.update(
        source=source, seed=glm.SEED, rounds=glm.ROUNDS, status="incomplete"
    )
    previous["cases"] = previous["cases"][:3] + [dict(valid=False)]
    accepted = glm.resume_prefix(previous, source)
    assert len(accepted) == 3
    retired = {**previous, "protocol": "remnant-glm-attention-v1"}
    with pytest.raises(RuntimeError, match="protocol"):
        glm.resume_prefix(retired, source)
    assert previous["cases"][-1] == dict(valid=False)  # input retained as evidence
    for key, value in [("source", {}), ("seed", 0), ("rounds", 29)]:
        changed = copy.deepcopy(previous)
        changed[key] = value
        with pytest.raises(RuntimeError, match="identity"):
            glm.resume_prefix(changed, source)
    changed = copy.deepcopy(previous)
    changed["cases"][1]["valid"] = False
    with pytest.raises(RuntimeError, match="Incomplete GLM case"):
        glm.resume_prefix(changed, source)
    changed = copy.deepcopy(previous)
    changed["cases"][:2] = changed["cases"][1::-1]
    with pytest.raises(RuntimeError, match="128-case"):
        glm.resume_prefix(changed, source)
    changed = copy.deepcopy(previous)
    changed["cases"][0]["paths"]["baseline"]["samples"] = [1.0] * 29
    with pytest.raises(RuntimeError, match="rounds"):
        glm.resume_prefix(changed, source)


@pytest.mark.parametrize(
    "dependency",
    [
        "srt/remnant/reference.py",
        "srt/layers/layernorm.py",
        "benchmark/remnant/cases.py",
        "srt/remnant/config.py",
        "srt/remnant/glm_config.py",
        "srt/remnant/bitmap.py",
    ],
)
def test_glm_resume_rejects_changed_fixture_dependencies(
    dependency, tmp_path, monkeypatch
):
    import copy

    source = _glm_source_with_artifacts(tmp_path)
    previous = _glm_complete_timing_payload()
    previous.update(source=source, seed=glm.SEED, rounds=glm.ROUNDS)
    root = ROOT / "python/sglang"
    changed_path = root / dependency
    original_read = Path.read_bytes
    monkeypatch.setattr(
        Path,
        "read_bytes",
        lambda path: (
            b"changed fixture dependency"
            if path == changed_path
            else original_read(path)
        ),
    )
    changed_source = copy.deepcopy(source)
    changed_source["sources"] = glm.benchmark_source_hashes(root)
    assert {
        name
        for name, digest in changed_source["sources"].items()
        if digest != source["sources"][name]
    } == {dependency}
    with pytest.raises(RuntimeError, match="identity mismatch"):
        glm.resume_prefix(previous, changed_source)


def test_glm_fresh_diagnostic_identity_needs_no_build_manifest(monkeypatch):
    import torch

    monkeypatch.delenv("REMNANT_BUILD_MANIFEST_PATH", raising=False)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda: "H100")
    monkeypatch.setattr(glm.importlib.metadata, "version", lambda name: name)
    source = glm.source_manifest()
    assert source["compiled_build"] == {}
    assert source["sources"] == glm.benchmark_source_hashes(ROOT / "python/sglang")
    previous = _glm_complete_timing_payload()
    previous.update(source=source, seed=glm.SEED, rounds=glm.ROUNDS)
    with pytest.raises(RuntimeError, match="REMNANT_BUILD_MANIFEST_PATH"):
        glm.resume_prefix(previous, source)


@pytest.mark.parametrize(
    "missing", ["sources", "source_identities", "binaries", "glm_compile"]
)
def test_glm_resume_rejects_incomplete_build_manifest(missing, tmp_path):
    source = _glm_source_with_artifacts(tmp_path)
    source["compiled_build"].pop(missing)
    previous = _glm_complete_timing_payload()
    previous.update(source=source, seed=glm.SEED, rounds=glm.ROUNDS)
    with pytest.raises(RuntimeError, match="complete GLM build manifest"):
        glm.resume_prefix(previous, source)


def test_glm_resume_rejects_other_model_manifest(tmp_path):
    source = _glm_source_with_artifacts(tmp_path)
    source["compiled_build"].update(model_family="dsv4", glm_compile=None)
    with pytest.raises(RuntimeError, match="complete GLM build manifest"):
        glm.verify_resume_artifacts(source)


@pytest.mark.parametrize("artifact", ["runtime.so", "partial.cubin"])
@pytest.mark.parametrize("change", ["missing", "modified"])
def test_glm_resume_verifies_current_artifact_bytes(artifact, change, tmp_path):
    source = _glm_source_with_artifacts(tmp_path)
    previous = _glm_complete_timing_payload()
    previous.update(source=source, seed=glm.SEED, rounds=glm.ROUNDS)
    path = tmp_path / artifact
    if change == "missing":
        path.unlink()
    else:
        path.write_bytes(b"different build")
    with pytest.raises(
        RuntimeError, match=f"artifact missing or changed: .*{artifact}"
    ):
        glm.resume_prefix(previous, source)


@pytest.mark.parametrize("mode", ["baseline", "remnant", "remnant_over_baseline"])
@pytest.mark.parametrize("statistic", ["mean", "median", "p95", "stdev"])
def test_glm_validation_and_resume_reject_inconsistent_statistics(
    mode, statistic, tmp_path
):
    source = _glm_source_with_artifacts(tmp_path)
    previous = _glm_complete_timing_payload()
    previous.update(source=source, seed=glm.SEED, rounds=glm.ROUNDS)
    record = previous["cases"][0]
    stats = record["paired_ratios"] if mode == "remnant_over_baseline" else record["paths"]
    stats[mode][statistic] = 1234.0
    with pytest.raises(RuntimeError, match="derived"):
        glm.validate_timing(previous)
    with pytest.raises(RuntimeError, match="derived"):
        glm.resume_prefix(previous, source)


def test_glm_twofold_gate_uses_raw_ratios():
    records = _glm_complete_timing_payload()["cases"][:2]
    records[0]["paired_ratios"]["remnant_over_baseline"]["mean"] = 3.0
    records[1]["paired_ratios"]["remnant_over_baseline"].update(
        samples=[2.1] * glm.ROUNDS, mean=1.0
    )
    assert glm.weighted_overhead(records)["unacceptable_2x_cases"] == [
        records[1]["name"]
    ]


def test_glm_measured_capture_preserves_ten_warmups():
    import inspect

    assert (
        inspect.signature(glm.Fixture.capture).parameters["warmup_calls"].default == 10
    )


def test_glm_cpu_oracle_preserves_fp8_rounding_and_empty_rows():
    import torch

    q = torch.zeros(2, 1, 512, dtype=torch.bfloat16)
    q[0, 0, 0] = 1.0625  # midpoint: E4M3 RNE rounds to 1.0
    rows = torch.zeros(2, 512)
    rows[:, 0] = torch.tensor([1.0, -1.0])
    codes = rows.to(torch.float8_e4m3fn).view(torch.uint8)
    ids = torch.tensor([[0, 1], [-1, -1]], dtype=torch.int32)
    expected = torch.zeros(1, 2, 1, 512, dtype=torch.bfloat16)
    expected[0, 0, 0, 0] = torch.tanh(torch.tensor(glm.SCALE))
    actual = glm.attention_reference(q, codes, ids, device="cpu")
    assert actual.device.type == "cpu"
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


def test_glm_decode_scope_and_weighting():
    assert len(glm.cases("decode")) == 48
    assert glm.cases("decode") == [c for c in glm.cases() if c.phase == "decode"]
    assert glm.parser().parse_args(["--phase", "decode"]).phase == "decode"
    payload = _glm_complete_timing_payload()
    payload.update(
        protocol=glm.DECODE_PROTOCOL,
        phase="decode",
        cases=[c for c in payload["cases"] if c["case"]["phase"] == "decode"],
    )
    payload["summary"] = glm.weighted_overhead(payload["cases"])
    glm.validate_timing(payload)
    with pytest.raises(RuntimeError):
        glm.validate_timing({**payload, "protocol": glm.PROTOCOL})
    for c in payload["cases"]:
        ratio = 1.01 if c["case"]["queries"] == 1 else 1.2
        c["paired_ratios"]["remnant_over_baseline"].update(
            samples=[ratio] * 30, mean=ratio
        )
    score = glm.weighted_overhead(payload["cases"])
    assert score["completed_cases"] == 48
    assert score["batch_weighted_overhead_percent"] == pytest.approx(
        (0.01 + 144 * 0.2) / 145 * 100
    )
    with pytest.raises(RuntimeError, match="identity"):
        glm.resume_prefix(
            {**payload, "source": {}, "seed": glm.SEED, "rounds": 30}, {}, "all"
        )


def test_glm_full_prefill_scope_and_resume(tmp_path):
    import numpy as np

    matrix = glm.cases("prefill")
    assert len(matrix) == 80
    assert matrix == [case for case in glm.cases() if case.phase == "prefill"]
    assert glm.parser().parse_args(["--phase", "prefill"]).phase == "prefill"
    for case in (matrix[2], matrix[-1]):
        indices = glm.physical_selection(case, bank=1)
        np.testing.assert_array_equal(
            glm.selected_physical_rows(indices, shared_history=True),
            glm.selected_physical_rows(indices),
        )

    source = _glm_source_with_artifacts(tmp_path)
    payload = _glm_complete_timing_payload()
    payload.update(
        protocol=glm.PREFILL_PROTOCOL,
        phase="prefill",
        packed_prefill_tile=64,
        cases=[c for c in payload["cases"] if c["case"]["phase"] == "prefill"],
        source=source,
        seed=glm.SEED,
        rounds=glm.ROUNDS,
    )
    for case in payload["cases"]:
        case["fixture"].update(
            inner_iter=66,
            path_geometry={
                "baseline": dict(tile_rows=32, inner_iter=66, partial_groups=1),
                "remnant": dict(tile_rows=64, inner_iter=17, partial_groups=2),
            },
        )
    glm.validate_timing(payload)
    checkpoint = {**payload, "cases": payload["cases"][:3]}
    assert (
        glm.resume_prefix(checkpoint, source, "prefill", packed_prefill_tile=64)
        == checkpoint["cases"]
    )
    with pytest.raises(RuntimeError, match="identity"):
        glm.resume_prefix(checkpoint, source, "prefill")
    with pytest.raises(RuntimeError, match="80-case"):
        glm.validate_timing(checkpoint)


def test_glm_decode_summary_must_match_raw_samples(tmp_path):
    source = _glm_source_with_artifacts(tmp_path)
    payload = _glm_complete_timing_payload()
    payload.update(
        protocol=glm.DECODE_PROTOCOL,
        phase="decode",
        cases=[c for c in payload["cases"] if c["case"]["phase"] == "decode"],
        source=source,
        seed=glm.SEED,
        rounds=glm.ROUNDS,
    )
    payload["summary"] = glm.weighted_overhead(payload["cases"])
    payload["summary"]["batch_weighted_overhead_percent"] = 999.0
    with pytest.raises(RuntimeError, match="derived decode summary"):
        glm.validate_timing(payload)
    with pytest.raises(RuntimeError, match="derived decode summary"):
        glm.resume_prefix(payload, source, "decode")


def test_glm_completed_resume_retains_derived_decode_summary(tmp_path, monkeypatch):
    import json

    source = _glm_source_with_artifacts(tmp_path)
    payload = _glm_complete_timing_payload()
    payload.update(
        protocol=glm.DECODE_PROTOCOL,
        phase="decode",
        cases=[c for c in payload["cases"] if c["case"]["phase"] == "decode"],
        source=source,
        seed=glm.SEED,
        rounds=glm.ROUNDS,
    )
    payload["summary"] = glm.weighted_overhead(payload["cases"])
    checkpoint = tmp_path / "checkpoint.json"
    checkpoint.write_text(json.dumps(payload))
    base = tmp_path / "resumed"
    monkeypatch.setattr(glm, "source_manifest", lambda: source)
    monkeypatch.setattr(
        glm,
        "Fixture",
        lambda *args: pytest.fail("A complete checkpoint must not rerun GPU cases"),
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "microbench",
            "--phase",
            "decode",
            "--resume",
            str(checkpoint),
            "--output",
            str(base),
        ],
    )
    glm.main()
    result = json.loads(base.with_suffix(".json").read_text())
    assert result["status"] == "passed"
    assert result["summary"] == payload["summary"]
    assert result["resumed_from"]["accepted_cases"] == 48


def test_glm_selected_packed_reference_preserves_bytes_and_duplicates():
    torch = pytest.importorskip("torch")
    values = torch.arange(256, dtype=torch.uint8).repeat(2, 1)
    words = torch.tensor(
        [[2**64 - 1] * 4 + [0] * 4, [0] * 4 + [2**64 - 1] * 4], dtype=torch.uint64
    )
    ids = torch.tensor([[1, -1, 0, 1]], dtype=torch.int32)
    dense, local = glm.selected_packed_reference(values, words, ids)
    assert local.tolist() == [[1, -1, 0, 1]]
    assert torch.equal(dense[0, :256], values[0]) and not dense[0, 256:].any()
    assert torch.equal(dense[1, 256:], values[1]) and not dense[1, :256].any()


@pytest.mark.parametrize("mode", ["baseline", "remnant"])
def test_single_mode_benchmark_timing(mode):
    """Exercise the shared loop through the existing benchmark entry point."""
    import ast
    from types import SimpleNamespace
    from unittest.mock import Mock

    args = cases.parser().parse_args(["--suite", "decode", "--modes", mode])
    assert cases.benchmark_modes(args.keep_count, args.modes) == (mode,)
    args.rounds, args.warmup, args.repeats = 2, 0, 1
    function = next(
        node
        for node in ast.parse(
            (ROOT / "benchmark/remnant/microbench.py").read_text()
        ).body
        if isinstance(node, ast.FunctionDef) and node.name == "time_case"
    )
    operation = SimpleNamespace(
        key=mode,
        mode=mode,
        keep_count=256,
        call=lambda: 3.0,
        validate=Mock(),
        validate_output=None,
        inner_calls=1,
    )
    namespace = dict(
        Operation=object,
        DecodeCase=cases.DecodeCase,
        configure=Mock(),
        capture=lambda op, warmup: (SimpleNamespace(replay=op.call), None),
        paired_samples=shared_timing.paired_samples,
        measure=lambda call, repeats: call(),
        case_seed=cases.case_seed,
        summary=cases.summary,
        paired_ratios=cases.paired_ratios,
    )
    exec(
        compile(ast.Module(body=[function], type_ignores=[]), "microbench.py", "exec"),
        namespace,
    )
    result = namespace["time_case"](cases.selected_cases(args)[0], [operation], args)
    assert result["paths"][mode]["samples"] == [3.0, 3.0]
    assert operation.validate.call_count == 2


def test_balanced_timing_still_requires_two_paths():
    with pytest.raises(ValueError, match="Balanced"):
        shared_timing.round_orders(("baseline",), 30, 1, balanced=True)
    paths = ("baseline", "packed64", "packed128", "packed192", "packed256")
    with pytest.raises(ValueError, match="Balanced"):
        shared_timing.round_orders(paths, 99, 1, balanced=True)
    orders = shared_timing.round_orders(paths, 100, 1, balanced=True)
    assert all(sorted(order) == sorted(paths) for order in orders)
    assert all(
        [order[position] for order in orders].count(path) == 20
        for path in paths
        for position in range(5)
    )


def test_glm_artifact_metadata_binds_verified_source_binary_and_abi(
    tmp_path, monkeypatch
):
    import hashlib
    from types import ModuleType

    artifacts = load_module(
        "_glm_artifact_contract",
        ROOT / "python/sglang/benchmark/remnant/glm_artifacts.py",
    )
    generated = tmp_path / "device_kernel.cu"
    generated.write_text(
        "void glm_packed_partial_kernel(uint64_t* bitmap, int* indices, "
        "uint8_t* kv_fp8, float* partial_lse, float* partial_o, "
        "uint8_t* q_fp8, int num_pages, int seq_len) {}"
    )
    (tmp_path / "host_kernel.cu").write_text("v_int64) = ((int64_t)37248);")
    cubin = tmp_path / "test.cubin"
    cubin.write_bytes(b"verified cubin")
    cache = {
        str(p): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in (generated, cubin, tmp_path / "host_kernel.cu")
    }
    tilelang = ModuleType("tilelang")
    tilelang.__file__ = str(tmp_path / "tilelang/__init__.py")
    cuda_cache = ModuleType("tilelang.cache.cuda_binary_cache")

    class Cache:
        @staticmethod
        def make_key(**kwargs):
            assert (
                kwargs["target_arch"] == "90a" and kwargs["compile_format"] == "cubin"
            )
            return "verified-key"

        @staticmethod
        def get_path(key, suffix):
            assert (key, suffix) == ("verified-key", "cubin")
            return str(cubin)

    cuda_cache.CUDABinaryCache = Cache
    monkeypatch.setitem(sys.modules, "tilelang", tilelang)
    monkeypatch.setitem(sys.modules, "tilelang.cache.cuda_binary_cache", cuda_cache)
    variant = dict(heads=8, inner=2, packed=True, source_sha256=cache[str(generated)])
    manifest = dict(tilelang=[variant], cache_files=cache)
    artifacts.bind_partial_launch_metadata(manifest)
    assert variant["cubin_sha256"] == cache[str(cubin)]
    assert variant["dynamic_shared"] == 37248
    assert variant["symbol"] == "glm_packed_partial_kernel"
    assert [p["name"] for p in variant["parameters"]][-2:] == ["num_pages", "seq_len"]
    cubin.write_bytes(b"tampered cubin")
    with pytest.raises(RuntimeError, match="Unverified production GLM cubin"):
        artifacts.bind_partial_launch_metadata(manifest)
    cubin.write_bytes(b"verified cubin")
    generated.write_text(generated.read_text().replace("num_pages", "wrong_abi"))
    variant["source_sha256"] = hashlib.sha256(generated.read_bytes()).hexdigest()
    cache[str(generated)] = variant["source_sha256"]
    with pytest.raises(RuntimeError, match="ABI changed"):
        artifacts.bind_partial_launch_metadata(manifest)


def test_glm_cpu_preparation_requires_explicit_cache_paths(monkeypatch):
    artifacts = load_module(
        "_glm_artifact_paths", ROOT / "python/sglang/benchmark/remnant/glm_artifacts.py"
    )
    for name in (
        "TRITON_CACHE_DIR",
        "TILELANG_CACHE_DIR",
        "REMNANT_GLM_COMPILE_MANIFEST",
    ):
        monkeypatch.delenv(name, raising=False)
    with pytest.raises(RuntimeError, match="requires explicit paths"):
        artifacts.precompile_sm90()

def test_v41_baseline_reference_preserves_tail_and_rounds_fp8_ties():
    import torch

    reference = load_module(
        "_v41_baseline_quantization",
        ROOT / "python/sglang/benchmark/remnant/quantization.py",
    ).v41_baseline_fp8_reference
    values = torch.zeros((2, 512), dtype=torch.bfloat16)
    values[0, :3] = torch.tensor([1.0, 1.0625, 1.1875])
    values[:, 448:] = torch.arange(64).bfloat16() / 7
    decoded = reference(values)
    assert decoded.dtype == torch.bfloat16
    assert decoded[0, :3].tolist() == [1.0, 1.0, 1.25]
    assert torch.equal(decoded[1, :448], values[1, :448])
    assert torch.equal(decoded[:, 448:], values[:, 448:])
    for invalid in (values.float(), values[:, :448], values.reshape(1, 2, 512)):
        with pytest.raises(ValueError, match="baseline reference requires"):
            reference(invalid)


@pytest.mark.parametrize("count", [64, 128, 192, 256, 320, 384, 448])
def test_v41_tied_magnitudes_prefer_lower_ids(count):
    import torch

    keep = load_module(
        "_v41_keep_quantization",
        ROOT / "python/sglang/benchmark/remnant/quantization.py",
    ).v41_keep_indices
    latent = torch.ones(2, 512, dtype=torch.bfloat16)
    latent[:, 1::2] = -1
    # Place two larger magnitudes beyond the tied cutoff. The equal-magnitude
    # block crosses the bitmap word boundary at count-64, count, and count+64.
    latent[1, count] = -2
    latent[1, count + 63] = 3
    ids = keep(latent, count)
    assert ids[0].tolist() == list(range(count))
    assert ids[1].tolist() == [count + 63, count, *range(count - 2)]


def test_v41_shared_cache_ratios():
    result = cases.paired_ratios({"baseline": [2., 4.], "remnant": [1., 2.]})
    assert result["remnant_over_baseline"]["samples"] == [0.5, 0.5]


def test_v41_baseline_call_does_not_reuse_warmup_metadata():
    """Exercise the actual callback without CUDA; fresh schedules must reach the API."""
    import ast
    from types import SimpleNamespace

    tree = ast.parse((ROOT / "benchmark/remnant/microbench.py").read_text())
    factory = next(
        n
        for n in tree.body
        if isinstance(n, ast.FunctionDef) and n.name == "fp4_decode_operations"
    )
    callback = next(
        n
        for n in ast.walk(factory)
        if isinstance(n, ast.FunctionDef) and n.name == "call"
    )
    received = []

    def decode(*args, **kwargs):
        received.append(args[5])
        return "output", "lse"

    namespace = {
        name: object()
        for name in (
            "q",
            "swa_view",
            "swa_indices",
            "swa_lengths",
            "cache_view",
            "physical",
            "lengths",
            "sink",
        )
    }
    namespace.update(
        packed=False,
        mode="baseline",
        upstream_flash_mla=SimpleNamespace(
            get_mla_metadata=lambda: (object(), None), flash_mla_with_kvcache=decode
        ),
    )
    exec(
        compile(ast.Module(body=[callback], type_ignores=[]), "microbench.py", "exec"),
        namespace,
    )
    assert namespace["call"]() == namespace["call"]() == ("output", "lse")
    assert len(received) == 2 and received[0] is not received[1]


@pytest.mark.parametrize("global_page_size", [128, 256])
def test_gpu_v41_upstream_baseline_comparison(global_page_size, benchmark):
    """Both production page sizes; original control, graphs and a nondefault stream."""
    import torch

    case = next(
        c
        for c in cases.fp4_decode_cases()
        if c.batch == 8 and c.global_page_size == global_page_size
    )
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.inference_mode(), torch.cuda.stream(stream):
        operations, identity = benchmark.fp4_decode_operations(case, cases.SEED)
        assert tuple(op.key for op in operations) == cases.FP4_DECODE_MODES
        assert (
            identity["baseline_control"]["source_commit"] == cases.UPSTREAM_FLASHMLA_SHA
        )
        for operation in operations:
            operation.validate()
            graph, output = benchmark.capture(operation, 3)
            # Selection order changes in place, while the selected set and
            # lengths stay fixed. Upstream permits reusing this same schedule.
            indices = operation.owned[2]
            indices.copy_(indices.flip(-1))
            graph.replay()
            operation.validate_output(output)
    torch.cuda.current_stream().wait_stream(stream)


def test_v41_fp4_matrix_and_timing_gate():
    """Production V4.1 geometry only; stale or incomplete timing cannot qualify."""
    import copy
    from dataclasses import asdict

    args = cases.parser().parse_args(["--suite", "v41-fp4-decode"])
    assert cases.FP4_DECODE_MODES == ("baseline", "remnant")
    for modes in ("baseline,kernel", "dense_fp4", "baseline,triton,kernel"):
        args.modes = modes
        with pytest.raises(ValueError, match="V4.1 compares"):
            cases.selected_cases(args)
    args.modes = ",".join(cases.FP4_DECODE_MODES)
    for flag, value in (
        ("--heads", "128"),
        ("--batches", "1"),
        ("--topk-lengths", "317"),
    ):
        with pytest.raises(ValueError, match="V4.1 FP4 requires"):
            cases.selected_cases(
                cases.parser().parse_args(["--suite", "v41-fp4-decode", flag, value])
            )
    matrix = cases.selected_cases(args)
    assert len(matrix) == len({c.name for c in matrix}) == 10
    assert {(c.heads, c.batch, c.topk_length) for c in matrix} == {
        (64, b, 512) for b in (8, 16, 24, 28, 32)
    }
    assert {(c.swa_length, c.swa_page_size, c.global_page_size) for c in matrix} == {
        (128, 256, 256),
        (128, 256, 128),
    }
    payload = {
        "status": "passed",
        "protocol": cases.FP4_DECODE_PROTOCOL,
        "schema_version": cases.RESULT_SCHEMA_VERSION,
        "config": vars(args),
        "cases": [],
    }
    for c in matrix:
        payload["cases"].append(
            {
                "name": c.name,
                "case": asdict(c),
                "valid": True,
                "execution": "cuda_graph",
                "repeats": 100,
                "baseline": "upstream H100 auto FP8/BF16",
                "baseline_scheduler": "first use per ratio; regenerated inside graph",
                "baseline_control": {
                    "source_commit": cases.UPSTREAM_FLASHMLA_SHA,
                    "source_sha256": "b" * 64,
                    "binary_sha256": "c" * 64,
                    "python_sha256": "d" * 64,
                    "architectures": ["sm_90a"],
                },
                "common_inputs_sha256": "a" * 64,
                "paths": {
                    mode: {"samples": [1.0] * 30}
                    for mode in ("baseline", "remnant")
                },
                "path_layouts": {
                    "baseline": {
                        "implementation": "Upstream H100 auto FP8/BF16",
                        "record_bytes": 584,
                        "packed_keep_count": 512,
                    },
                    "remnant": {
                        "implementation": "Remnant FP4",
                        "record_bytes": 224,
                        "packed_keep_count": 256,
                    },
                },
            }
        )
    cases.validate_timing(payload, suite="v41-fp4-decode")
    with pytest.raises(RuntimeError, match="protocol"):
        cases.validate_timing({**payload, "protocol": "remnant-v41-shared-cache-v2"}, suite="v41-fp4-decode")
    for fault in (
        "missing-case",
        "missing-mode",
        "bad-sample",
        "wrong-layout",
        "wrong-geometry",
        "nonproduction-swa",
        "window-as-page",
        "nonproduction-heads",
        "old-protocol",
        "custom-baseline",
        "fork-control",
        "missing-control",
        "warmed-scheduler",
    ):
        broken = copy.deepcopy(payload)
        if fault == "missing-case":
            broken["cases"].pop()
        elif fault == "missing-mode":
            broken["cases"][0]["paths"].pop("remnant")
        elif fault == "bad-sample":
            broken["cases"][0]["paths"]["baseline"]["samples"][0] = float("nan")
        elif fault == "wrong-layout":
            broken["cases"][0]["path_layouts"]["baseline"]["record_bytes"] = 288
        elif fault == "missing-diagnostic":
            broken["cases"][0]["paths"].pop("dense_fp4")
        elif fault == "custom-baseline":
            broken["cases"][0]["baseline"] = "unpruned dense baseline FP4"
        elif fault == "fork-control":
            broken["cases"][0]["baseline_control"]["source_commit"] = "3eb8594"
        elif fault == "missing-control":
            broken["cases"][0].pop("baseline_control")
        elif fault == "warmed-scheduler":
            broken["cases"][0]["baseline_scheduler"] = "cached before capture"
        elif fault == "wrong-geometry":
            broken["cases"][0]["case"]["swa_page_size"] = 64 + 128
        elif fault == "nonproduction-swa":
            broken["cases"][0]["case"]["swa_length"] = 64
        elif fault == "window-as-page":
            broken["cases"][0]["case"]["swa_page_size"] = 128
        elif fault == "nonproduction-heads":
            broken["cases"][0]["case"]["heads"] = 128
        else:
            broken["protocol"] = "remnant-v41-fp4-decode-v3"
        with pytest.raises((RuntimeError, ValueError)):
            cases.validate_timing(broken, suite="v41-fp4-decode")


def test_shared_statistics_preserve_exact_summary_and_paired_rounds():
    import statistics

    samples = [4.0, 1.0, 3.0, 2.0]
    expected = dict(
        samples=samples,
        mean=2.5,
        median=2.5,
        stdev=statistics.stdev(samples),
        p95=3.8499999999999996,
    )
    assert shared_timing.summary(samples) == cases.summary(samples) == expected
    assert shared_timing.paired_ratio_summary(
        [2.0, 3.0], [1.0, 2.0]
    ) == shared_timing.summary([2.0, 1.5])
    for left, right in (
        ([1.0, 2.0], [1.0]),
        ([1.0, float("nan")], [1.0, 2.0]),
        ([1.0, 2.0], [0.0, 2.0]),
    ):
        with pytest.raises(ValueError):
            shared_timing.paired_ratio_summary(left, right)


upstream = load_module(
    "_glm_upstream_contract", ROOT / "python/sglang/benchmark/remnant/glm_upstream.py"
)


def test_glm_upstream_decode_matrix_and_labels():
    protocol, modes, matrix = glm.experiment(glm.UPSTREAM_SUITE, "decode")
    assert protocol == "remnant-glm-upstream-decode-v2"
    assert modes == ("baseline", "remnant")
    assert len(matrix) == len({c.name for c in matrix}) == 24
    assert {c.heads for c in matrix} == {16}
    assert {c.queries for c in matrix} == {1, 8, 16, 24, 32, 64}
    assert {c.tail for c in matrix} == {0, 3}
    assert {c.policy for c in matrix} == {"warm", "rotating"}
    assert matrix == [c for c in glm.cases("decode") if c.heads == 16]
    for phase in ("all", "prefill", "prefill-small"):
        with pytest.raises(ValueError, match="phase decode"):
            glm.experiment(glm.UPSTREAM_SUITE, phase)
    fixture = glm.Fixture.__new__(glm.Fixture)
    assert fixture.modes == ("baseline", "remnant")
    fixture.upstream = True
    assert fixture.modes == modes


def test_glm_upstream_source_and_helper_provenance(tmp_path):
    import hashlib
    import json
    import subprocess

    directory = tmp_path / "upstream"
    package = tmp_path / "package"
    directory.mkdir()
    for name in upstream.FILES:
        path = (
            directory / "tilelang_kernel.py"
            if name == upstream.MODULE
            else package / name
        )
        path.parent.mkdir(parents=True, exist_ok=True)
        if name == upstream.MODULE:
            prepared = os.environ.get(upstream.SOURCE_ENV)
            data = (
                (Path(prepared) / "tilelang_kernel.py").read_bytes()
                if prepared
                else subprocess.check_output(
                    [
                        "git",
                        "-C",
                        str(ROOT),
                        "show",
                        f"{upstream.COMMIT}:python/sglang/{name}",
                    ],
                    timeout=30,
                )
            )
        else:
            data = (ROOT / "python/sglang" / name).read_bytes()
        path.write_bytes(data)
        assert hashlib.sha256(data).hexdigest() == upstream.FILES[name]
    (directory / "source.json").write_text(json.dumps(upstream.identity()))
    assert upstream.verify_source(directory, package) == upstream.identity()
    for name in upstream.FILES:
        path = (
            directory / "tilelang_kernel.py"
            if name == upstream.MODULE
            else package / name
        )
        original = path.read_bytes()
        path.write_bytes(original + b"\n# changed\n")
        with pytest.raises(RuntimeError, match="changed"):
            upstream.verify_source(directory, package)
        path.write_bytes(original)
    (directory / "source.json").write_text(json.dumps({"commit": "wrong"}))
    with pytest.raises(RuntimeError, match="receipt"):
        upstream.verify_source(directory, package)


def test_glm_upstream_compile_artifacts_are_bound(tmp_path):
    import copy
    import hashlib

    cubin = tmp_path / "kernel.cubin"
    cubin.write_bytes(b"independent CPU fixture")
    digest = hashlib.sha256(cubin.read_bytes()).hexdigest()
    compiled = dict(
        schema_version=upstream.COMPILE_SCHEMA_VERSION,
        source=upstream.identity(),
        cache_files={str(cubin): digest},
        tilelang=[
            dict(
                heads=16,
                inner=i,
                packed=False,
                block_i=32,
                cubin_path=str(cubin),
                cubin_sha256=digest,
            )
            for i in (1, 2)
        ],
    )
    upstream.verify_compilation(compiled)
    for change in ("missing", "source", "binary", "missing_binding"):
        candidate = copy.deepcopy(compiled)
        if change == "missing":
            candidate["tilelang"].pop()
        elif change == "source":
            candidate["source"]["commit"] = "wrong"
        elif change == "missing_binding":
            candidate["tilelang"][0].pop("cubin_path")
            candidate["tilelang"][0].pop("cubin_sha256")
        else:
            candidate["tilelang"][0]["cubin_sha256"] = "wrong"
        with pytest.raises(RuntimeError):
            upstream.verify_compilation(candidate)
    cubin.write_bytes(b"changed")
    with pytest.raises(RuntimeError, match="changed"):
        upstream.verify_compilation(compiled)


@pytest.mark.parametrize("phase", ["all", "decode"])
def test_glm_c24_matrix_and_timing_contract(phase):
    protocol, modes, matrix = glm.experiment("glm-c24", phase)
    original_matrix = [
        ("prefill", 2048, 0, "warm"),
        ("prefill", 2048, 0, "rotating"),
        ("decode", 24, 0, "warm"),
        ("decode", 24, 0, "rotating"),
        ("decode", 24, 3, "warm"),
        ("decode", 24, 3, "rotating"),
        ("prefill", 8192, 0, "warm"),
        ("prefill", 8192, 0, "rotating"),
    ]
    exact_decode_matrix = [
        ("decode", 22, 0, "warm"),
        ("decode", 22, 0, "rotating"),
        ("decode", 22, 3, "warm"),
        ("decode", 22, 3, "rotating"),
        ("decode", 23, 0, "warm"),
        ("decode", 23, 0, "rotating"),
        ("decode", 23, 3, "warm"),
        ("decode", 23, 3, "rotating"),
    ]
    assert protocol == (
        "remnant-glm-c24-v2" if phase == "all" else "remnant-glm-c24-exact-decode-v1"
    )
    assert modes == ("baseline", "remnant")
    assert [(c.phase, c.queries, c.tail, c.policy) for c in matrix] == (
        original_matrix if phase == "all" else exact_decode_matrix
    )
    assert all(c.heads == 16 and c.locality == "independent" for c in matrix)
    with pytest.raises(ValueError, match="requires --phase all or decode"):
        glm.experiment("glm-c24", "prefill")
    payload = _glm_upstream_payload()
    payload.pop("summary")
    template = payload["cases"][0]
    payload.update(suite="glm-c24", phase=phase, protocol=protocol, cases=[])
    for case in matrix:
        banks = 1 if case.policy == "warm" else 2
        payload["cases"].append({
            **template,
            "name": case.name,
            "case": glm.asdict(case),
            "calls_per_sample": template["cycles_per_sample"] * banks,
            "fixture": {
                **template["fixture"],
                "banks": banks,
                "selected_rows_per_bank": [1] * banks,
                "l2_bytes": 200,
                "path_geometry": glm.c24_geometry(case.phase),
                "initialization": glm.C24_INITIALIZATION,
            },
        })
    if phase == "decode":
        payload["summary"] = glm.weighted_overhead(payload["cases"])
        with pytest.raises(RuntimeError, match="protocol incomplete"):
            glm.validate_timing({**payload, "protocol": glm.C24_PROTOCOL})
    glm.validate_timing(payload)
    assert payload["cases"][2]["fixture"]["path_geometry"]["remnant"] == {
        "tile_rows": 64, "inner_iter": 3, "partial_groups": 11, "combine_columns": 512
    }
    payload["cases"][2]["fixture"]["path_geometry"]["remnant"]["partial_groups"] = 33
    with pytest.raises(RuntimeError, match="C24 graph/device geometry"):
        glm.validate_timing(payload)


def test_glm_c24_artifact_hashes(tmp_path):
    import hashlib

    assets = [tmp_path / name for name in (
        "device_kernel.cu", "host_kernel.cu", "executable.so", "test.cubin"
    )]
    for file in assets:
        file.write_text(file.name)
    files = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in assets}
    compiled = dict(
        schema_version=1,
        target="sm_90a",
        source=upstream.identity(),
        kernels={
            name: dict(entry=str(tmp_path), files=files)
            for name in upstream.C24_KERNELS
        },
    )
    upstream.verify_c24_files(compiled)
    assets[2].write_text("different library")
    with pytest.raises(RuntimeError, match="C24 artifact changed"):
        upstream.verify_c24_files(compiled)
    del compiled["kernels"]["packed_decode_combine"]
    with pytest.raises(RuntimeError, match="Missing C24"):
        upstream.verify_c24_files(compiled)


def _glm_upstream_payload():
    payload = _glm_complete_timing_payload()
    payload.update(
        suite=glm.UPSTREAM_SUITE,
        protocol=glm.UPSTREAM_PROTOCOL,
        phase="decode",
        source={"upstream": upstream.identity(), "device": "NVIDIA H200"},
        cases=[
            c
            for c in payload["cases"]
            if c["case"]["phase"] == "decode" and c["case"]["heads"] == 16
        ],
    )
    for case in payload["cases"]:
        inner = 1 if case["case"]["queries"] == 1 else 2
        case["fixture"].update(
            changing_input_replay="passed",
            path_geometry={
                mode: dict(tile_rows=32, inner_iter=inner, partial_groups=66 // inner)
                for mode in glm.MODES
            },
        )
    payload["summary"] = glm.weighted_overhead(payload["cases"])
    return payload


def test_glm_upstream_result_identity_and_csv(tmp_path):
    import copy

    payload = _glm_upstream_payload()
    glm.validate_timing(payload)
    glm.write_results(payload, tmp_path / "timing")
    csv = (tmp_path / "timing.csv").read_text()
    assert "remnant_over_baseline" in csv and "direct_over_upstream" not in csv
    for change in ("scope", "source", "label", "rounds", "ratio"):
        bad = copy.deepcopy(payload)
        if change == "scope":
            bad["cases"].pop()
        elif change == "source":
            bad["source"]["upstream"]["commit"] = "wrong"
        elif change == "label":
            bad["cases"][0]["paths"]["upstream"] = bad["cases"][0]["paths"].pop(
                "baseline"
            )
        elif change == "rounds":
            bad["cases"][0]["round_orders"][0] = ["remnant", "baseline"]
        else:
            bad["cases"][0]["paired_ratios"]["remnant_over_baseline"]["samples"][0] = 2
        with pytest.raises(RuntimeError):
            glm.validate_timing(bad)
    with pytest.raises(RuntimeError, match="identity"):
        glm.resume_prefix(payload, payload["source"], "decode")


@pytest.mark.parametrize("count", [64, 128, 192, 256, 320, 384, 448])
def test_v4_and_glm_cutoff_ties_count_and_bitmap(count):
    import torch

    import importlib

    load_module("_portable_remnant", ROOT / "python/sglang/srt/remnant/__init__.py")
    bitmap = importlib.import_module("_portable_remnant.bitmap")
    reference = importlib.import_module("_portable_remnant.reference")
    cut = 512 - count
    equal = torch.ones(512, dtype=torch.bfloat16)
    mixed = torch.where(torch.arange(512) % 2 == 0, 1, -1).bfloat16()
    mixed[0] = 2
    rows = torch.stack((equal, mixed))
    mask = reference.topmag_keep_mask(rows, count / 512)
    assert mask[0].nonzero().flatten().tolist() == list(range(cut, 512))
    assert mask[1].nonzero().flatten().tolist() == [0, *range(cut + 1, 512)]
    words = [0] * (cut // 64) + [0xFFFFFFFFFFFFFFFF] * (count // 64)
    crossing = words.copy()
    crossing[0] = 0x8000000000000000
    crossing[cut // 64] = 0x7FFFFFFFFFFFFFFF
    assert bitmap.mask_to_bitmap(mask).view(torch.uint64).tolist() == [words, crossing]


@pytest.mark.parametrize("queries", [1, 17], ids=["decode", "prefill"])
@pytest.mark.parametrize(
    "family,cache_format,layer_id,ratio,local_heads,rank,expected_heads,remnant",
    [
        ("dsv4", "remnant", 0, 4, 8, 3, 8, True),
        ("dsv4", "remnant", 1, 0, 8, 3, 64, False),
        ("dsv41", "remnant", 1, 2, 16, 1, 16, True),
        ("dsv41", "remnant", 3, 2, 8, 5, 8, True),
        ("dsv41", "baseline", 3, 2, 8, 5, 64, False),
        ("dsv4", "remnant", 0, 4, 64, 0, 64, True),
    ],
)
def test_deepseek_head_width_reaches_attention(
    queries, family, cache_format, layer_id, ratio, local_heads, rank, expected_heads,
    remnant, monkeypatch,
):
    import ast
    from types import SimpleNamespace
    from unittest.mock import Mock

    import torch

    cache = load_module(
        "_deepseek_width_cache", ROOT / "python/sglang/srt/remnant/config.py"
    )
    config = (
        SimpleNamespace(model_type="deepseek_v4", compress_ratios=[4, 0])
        if family == "dsv4"
        else SimpleNamespace(
            model_type="deepseek_v41", compress_ratios=[1, 2, 1, 2],
            kv_source_layer_ids=[0, 1],
        )
    )
    profile = cache.resolve_cache_profile(
        SimpleNamespace(kv_cache_format=cache_format), config
    )
    model = SimpleNamespace(remnant_profile=profile, kv_cache_reader="reference")
    platform = SimpleNamespace(is_sm90=True, is_sm100=False, is_sm120=False)
    core = Mock()
    core.c4_sparse_raw_indices = torch.zeros((queries, 64), dtype=torch.int32)
    core.swa_page_indices = core.c4_sparse_raw_indices
    core.swa_topk_lengths = torch.full((queries,), 64, dtype=torch.int32)
    core.sparse_page_indices.return_value = core.swa_page_indices
    core.sparse_topk_lengths.return_value = core.swa_topk_lengths
    pool = Mock()
    pool.get_swa_key_buffer_radix.return_value = torch.zeros((1, 584), dtype=torch.uint8)
    pool.get_swa_key_page_size.return_value = 1
    pool.get_swa_key_bytes_per_token.return_value = 584
    pool.get_extra_key_buffer.return_value = pool.get_swa_key_buffer_radix.return_value
    pool.get_extra_key_page_size.return_value = 1
    pool.get_extra_key_bytes_per_token.return_value = 584
    pool.get_packed_buffers.return_value = (None, None, None)
    pool.get_packed_freqs.return_value = torch.zeros(1, dtype=torch.complex64)
    pool.request_window = None
    backend = SimpleNamespace(
        token_to_kv_pool=pool,
        forward_metadata=SimpleNamespace(core_attn_metadata=core, late_layer_tail=None),
        mtp_enabled=False,
        trtllm_attn=False,
        is_dsv41=family == "dsv41",
        packed_tensor_reader=False,
        takes_sparse_prefill=lambda *a, **k: queries > 1,
        _q8kv8_sparse_prefill=False,
        _forward_prefill_sparse=Mock(),
        head_dim_v=512,
        softmax_scale=512**-0.5,
    )
    env = {
        "get_platform": lambda: platform,
        "get_model": lambda: model,
        "deepseek_profile_for_layer": cache.deepseek_profile_for_layer,
        "_is_xpu": False,
        "_maybe_precompute_flashmla_sched_meta": Mock(),
        "DSV4AttnMetadata": type(core),
        "DeepSeekV4TokenToKVPool": type(pool),
        "torch": torch,
        "_sg_lr": SimpleNamespace(
            packed_enabled=lambda: family == "dsv4" and remnant,
            deepseek_profile_for_layer=cache.deepseek_profile_for_layer,
        ),
    }
    for path, cls, functions in [
        ("models/deepseek_v4.py", "MqaAttentionBase", ("_kernel_num_heads", "_local_attn_sink")),
        ("layers/attention/deepseek_v4_backend.py", "DeepseekV4AttnBackend", ("_forward_attention",)),
    ]:
        tree = ast.parse((ROOT / "python/sglang/srt" / path).read_text())
        cls_node = next(node for node in tree.body if getattr(node, "name", None) == cls)
        for node in cls_node.body:
            if isinstance(node, ast.FunctionDef) and node.name in functions:
                exec("from __future__ import annotations\n" + ast.unparse(node), env)
    layer = SimpleNamespace(
        layer_id=layer_id,
        n_heads=64,
        n_local_heads=local_heads,
        attn_tp_size=64 // local_heads,
        attn_tp_rank=rank,
        attn_sink=torch.arange(64, dtype=torch.float32),
        _attn_sink_local=None,
    )
    heads = env["_kernel_num_heads"](layer, queries, SimpleNamespace(), backend)
    assert heads == expected_heads
    sink = env["_local_attn_sink"](layer, heads)
    expected = list(range(rank * local_heads, (rank + 1) * local_heads))
    assert sink.tolist() == expected + [0] * (heads - local_heads)
    q = torch.zeros((queries, heads, 512), dtype=torch.bfloat16)
    run_remnant = Mock(return_value=(q[:, None], None))
    run_baseline = Mock(return_value=(q[:, None], None))
    monkeypatch.setitem(
        sys.modules, "sgl_kernel.flash_mla",
        SimpleNamespace(remnant_attention=run_remnant, flash_mla_with_kvcache=run_baseline),
    )
    monkeypatch.setitem(
        sys.modules, "sglang.srt.remnant",
        SimpleNamespace(capture=SimpleNamespace(enabled=lambda: False)),
    )
    env["_forward_attention"](
        backend, q, q, q, layer, SimpleNamespace(), ratio,
        save_kv_cache=False, attn_sink=sink,
    )
    if remnant:
        run_remnant.assert_called_once()
        assert run_remnant.call_args.args[0].shape == (queries, 1, heads, 512)
        assert run_remnant.call_args.args[11] is sink
    else:
        run_remnant.assert_not_called()
        call = (backend._forward_prefill_sparse if queries > 1 else run_baseline).call_args
        assert call.kwargs["q"].shape == (queries, 1, heads, 512)
        assert call.kwargs["attn_sink"] is sink


def test_v41_fp4_oracle_nonfinite_and_signed_zero_codes():
    import torch

    oracle = load_module(
        "_v41_fp4_reference",
        ROOT / "python/sglang/test/kernels/deepseek_v4/dsv41_kv_quant_reference.py",
    )
    positive_nan, negative_nan = float("nan"), -float("nan")
    values = torch.tensor(
        [positive_nan, negative_nan, 0.0, -0.0, 0.125, -0.125, float("inf"), -float("inf")]
    )
    assert torch.signbit(values[:2]).tolist() == [False, True]
    assert oracle.quantize_to_e2m1_codes(values).tolist() == [0, 0, 0, 8, 0, 8, 7, 15]

    row = torch.ones((1, 1, 512), dtype=torch.bfloat16)
    groups = row.view(-1, 16)
    groups[0, :2] = torch.tensor([positive_nan, -1.0])
    groups[1, :2] = torch.tensor([negative_nan, 1.0])
    groups[2, :2] = torch.tensor([float("inf"), 448.0])
    groups[3, :2] = torch.tensor([-float("inf"), 448.0])
    groups[4, :4] = torch.tensor([0.0, -0.0, 0.001, -0.001])
    raw = oracle.quantize_k_cache_v41_fp4(row)
    payloads = raw[0, :256].view(32, 8)
    assert raw[0, 256:260].tolist() == [0x7F, 0x7F, 0x7E, 0x7E]
    assert payloads[:2].eq(0).all()
    assert payloads[2:4, 0].tolist() == [0x27, 0x2F]
    assert payloads[4, :2].tolist() == [0x80, 0x80]


def test_prefill_keep_counts_select_the_timed_variants():
    """The 64-step mask profile needs K64 and K128 rows beside the defaults."""
    assert cases.prefill_path_layouts() == {
        "baseline": {"implementation": "baseline", "packed_keep_count": None, "record_bytes": 584},
        "packed192": {"implementation": "remnant", "packed_keep_count": 192, "record_bytes": 264},
        "packed256": {"implementation": "remnant", "packed_keep_count": 256, "record_bytes": 328},
    }
    counts = cases.parse_prefill_keep_counts("64,128,192,256")
    assert cases.prefill_variants(counts) == ("baseline", "packed64", "packed128", "packed192", "packed256")
    assert cases.prefill_path_layouts(counts)["packed64"] == {
        "implementation": "remnant", "packed_keep_count": 64, "record_bytes": 136}
    args = cases.parser().parse_args(
        ["--suite", "prefill-read", "--heads", "16", "--prefill-keep-counts", "64,128",
         "--query-chunks", "512", "--profile-path", "packed128", "--case",
         "prefill_h16_s143360_q512_warm_complete"])
    assert [c.heads for c in cases.selected_cases(args)] == [16]
    # Serving pads a TP rank's heads to the stock kernels' 64-head block.
    assert [cases.padded_native_heads(h) for h in (16, 64, 65, 128)] == [64, 64, 128, 128]
    with pytest.raises(ValueError):
        cases.padded_native_heads(129)
    ratios = cases.paired_ratios({"baseline": [2.0, 2.0], "packed64": [1.0, 1.0]})
    assert ratios["packed64_over_baseline"]["mean"] == 0.5
    for bad in (["--suite", "prefill-read", "--prefill-keep-counts", "128,64"],
                ["--suite", "prefill-read", "--prefill-keep-counts", "100"],
                ["--suite", "prefill-read", "--prefill-keep-counts", "64", "--profile-path", "packed192"],
                ["--suite", "decode", "--prefill-keep-counts", "64"]):
        with pytest.raises(ValueError):
            cases.selected_cases(cases.parser().parse_args(bad))


def test_prefill_reader_selects_how_packed_variants_read_rows():
    # The default layouts stay as the timing judge records them.
    assert cases.prefill_path_layouts((128,))["packed128"] == {
        "implementation": "remnant", "packed_keep_count": 128, "record_bytes": 200}
    expanded = cases.prefill_path_layouts((128,), "expand")
    assert expanded["packed128"]["reader"] == "expand"
    assert expanded["baseline"] == cases.prefill_path_layouts()["baseline"]
    args = cases.parser().parse_args(["--suite", "prefill-read", "--prefill-reader", "expand"])
    assert cases.selected_cases(args)
    for bad in (["--suite", "decode", "--prefill-reader", "expand"],
                ["--suite", "prefill-read", "--prefill-reader", "expand", "--profile-path", "packed192",
                 "--case", "prefill_h64_s143360_q512_warm_complete"]):
        with pytest.raises(ValueError):
            cases.selected_cases(cases.parser().parse_args(bad))


def test_tensor_decode_reader_needs_decode_cases_in_groups_of_sixteen_heads():
    args = cases.parser().parse_args(["--suite", "decode", "--heads", "16", "--decode-reader", "tensor"])
    assert {case.heads for case in cases.selected_cases(args)} == {16}
    assert cases.parser().parse_args([]).decode_reader == "scalar"
    # 64 heads run unpadded on both sides in one launch; 128 in two groups of 64.
    args = cases.parser().parse_args(["--suite", "decode", "--heads", "16,64,128", "--decode-reader", "tensor",
                                      "--decode-row-formats", "packed,native"])
    assert {case.heads for case in cases.selected_cases(args)} == {16, 64, 128}
    assert [cases.tensor_head_groups(h) for h in (8, 16, 64, 128)] == [1, 1, 1, 2]
    for bad in (["--suite", "decode", "--heads", "96", "--decode-reader", "tensor"],
                ["--suite", "prefill-read", "--heads", "16", "--decode-reader", "tensor"],
                ["--suite", "decode", "--heads", "16", "--decode-row-formats", "packed,native"],
                ["--suite", "decode", "--heads", "16", "--decode-reader", "tensor",
                 "--decode-row-formats", "native"],
                # Six paths cannot share 100 balanced rounds; refuse before a GPU starts.
                ["--suite", "decode", "--heads", "16", "--decode-reader", "tensor", "--rounds", "100",
                 "--round-order", "balanced", "--decode-keep-counts", "64,128,192,256",
                 "--decode-row-formats", "packed,native"]):
        with pytest.raises(ValueError):
            cases.selected_cases(cases.parser().parse_args(bad))


def test_head_groups_fold_into_queries_and_back():
    torch = pytest.importorskip("torch")
    q = torch.randn(3, 1, 64, 8)
    folded = cases.fold_head_groups(q, 4)
    assert folded.shape == (12, 1, 16, 8)
    # Group g of query b is heads 16g..16g+15 of that query.
    assert torch.equal(folded[1 * 4 + 2, 0], q[1, 0, 32:48])
    ids = torch.arange(6).reshape(3, 1, 2)
    assert torch.equal(cases.fold_head_groups(ids, 4)[5], ids[1])
    lse = folded[..., :1].reshape(12, 16, 1)
    out, restored = cases.unfold_head_groups(folded, lse, 4)
    assert torch.equal(out, q) and torch.equal(restored, q[:, 0, :, :1])


def test_decode_keep_counts_and_rotating_buffers_select_decode_cases():
    args = cases.parser().parse_args(
        ["--suite", "decode", "--heads", "16", "--batches", "1,64", "--decode-reader", "tensor",
         "--decode-keep-counts", "64,128,192", "--decode-policies", "warm,rotating"])
    selected = cases.selected_cases(args)
    assert [c.name for c in selected] == [
        "h16_b1_k512", "h16_b1_k512_rotating", "h16_b64_k512", "h16_b64_k512_rotating"]
    # A policy changes the buffers a case reads, never its inputs.
    assert cases.case_seed(selected[0], cases.SEED) == cases.case_seed(selected[1], cases.SEED)
    assert cases.case_seed(selected[0], cases.SEED) != cases.case_seed(selected[2], cases.SEED)
    defaults = cases.selected_cases(cases.parser().parse_args(["--suite", "decode"]))
    assert {c.cache_policy for c in defaults} == {"warm"}
    for case in selected:
        banks = cases.decode_banks(case, 64 + 72)
        if case.cache_policy == "warm":
            assert banks == 1
            continue
        walked = banks * case.batch * (512 * (64 + 72) + 64 * 584)
        # The smallest variant's copies exceed an H100's 50 MB L2 four times over.
        assert walked >= 4 * 50 * 2**20 and 4 <= banks <= cases.DECODE_MAX_BANKS
    for bad in (["--suite", "prefill-read", "--decode-keep-counts", "64"],
                ["--suite", "prefill-read", "--decode-policies", "rotating"],
                ["--suite", "decode", "--decode-keep-counts", "128,64"],
                ["--suite", "decode", "--decode-keep-counts", "64", "--modes", "baseline"],
                ["--suite", "decode", "--decode-policies", "cold"],
                ["--suite", "decode", "--decode-policies", "rotating", "--profile-mode", "remnant",
                 "--case", "h64_b8_k512_rotating"]):
        with pytest.raises(ValueError):
            cases.selected_cases(cases.parser().parse_args(bad))


def test_decode_splits_follow_shapes_and_fill_the_device():
    pytest.importorskip("torch")
    pytest.importorskip("tvm_ffi")
    from sglang.kernels.ops.attention.dsv4.packed_rows import decode_splits

    for queries, expected in ((8, 9), (32, 8), (512, 1)):
        assert decode_splits(queries=queries, heads=16, window_width=64, width=512, sm_count=132) == expected
    # A 64-head block fills its SM alone: 32 queries take 4 splits, one wave on 132 SMs.
    assert decode_splits(queries=32, heads=64, window_width=64, width=512, sm_count=132) == 4


def test_the_sanitizer_driver_reaches_every_rotation_mask_kernel():
    """A new packed-row entry point needs a launch in the sanitizer driver, or no sanitizer sees it."""
    import ast

    source = ast.parse((ROOT / "python/sglang/kernels/ops/attention/dsv4/packed_rows.py").read_text())
    launchers = {
        node.name for node in source.body
        if isinstance(node, ast.FunctionDef) and not node.name.startswith("_")
        and any(isinstance(call, ast.Call) and isinstance(call.func, ast.Name)
                and call.func.id.startswith("_jit_") for call in ast.walk(node))
    }
    driver = ast.parse((Path(__file__).parent / "sanitize_rotation_kernels.py").read_text())
    table = next(node.value for node in driver.body
                 if isinstance(node, ast.Assign) and node.targets[0].id == "CASES")
    assert launchers and {key.value for key in table.keys} == launchers
