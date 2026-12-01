"""Full SGLang parser and worker publication for the shared Remnant profile.

Author: Winston Cai.
"""

import argparse
import pickle
from types import SimpleNamespace

import pytest

from sglang.srt import remnant
from sglang.srt.remnant.config import resolve_cache_profile
from sglang.srt.runtime_context import create_context, get_model, use_context
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def record(flags):
    parser = argparse.ArgumentParser()
    ServerArgs.add_cli_args(parser)
    result = ServerArgs.from_cli_args(parser.parse_args(["--model", "dummy", *flags]))
    result.resolve_once()
    return result


def test_full_parser_rejects_retired_options():
    for flag in (
        "--dsv4-c4-cache-format",
        "--dsv4-c4-cache-implementation",
        "--dsv4-c4-cache-store-implementation",
        "--dsv41-main-kv-cache-format",
        "--glm5-mla-cache-format",
        "--glm5-mla-cache-implementation",
    ):
        with pytest.raises(SystemExit):
            record([flag, "native"])


def test_serialized_context_owns_its_profile():
    args = record(
        ["--kv-cache-format", "remnant", "--kv-cache-layer-keep-counts", '{"2":128}']
    )
    metadata = SimpleNamespace(model_type="deepseek_v4", compress_ratios=(4, 0, 4))
    args._kv_cache_model_family = "dsv4"
    args._remnant_cache_profile = resolve_cache_profile(args, metadata)
    packed = create_context(pickle.loads(pickle.dumps(args)), role="test")
    baseline = create_context(record([]), role="test")
    with use_context(packed):
        assert remnant.packed_enabled()
        assert get_model().remnant_profile.count_for(2) == 128
        with use_context(baseline):
            assert get_model().kv_cache_format == "baseline"
            assert not remnant.packed_enabled()
        assert (
            remnant.packed_layouts(metadata.compress_ratios, 2, 3)[0].record_bytes
            == 200
        )
