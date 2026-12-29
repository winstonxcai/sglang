"""Launch checks of ``--kv-cache-format mustafar``.

Author: Winston Cai.
"""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

from sglang.srt.remnant import config
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

QWEN4 = dict(
    indexer_n_heads=8,
    indexer_kv_heads=1,
    indexer_head_dim=128,
    indexer_budget=2048,
    indexer_compress_ratio=4,
)
LAUNCH = dict(model_path="dummy", kv_cache_format="mustafar", kv_cache_dtype="fp8_e4m3")


class TestKVCacheFormat(CustomTestCase):
    def validate(self, *, is_sm90=True, head_dim=256, model=QWEN4, **changes):
        # Real arguments, so a flag that is renamed upstream fails here.
        args = ServerArgs(**(LAUNCH | changes))
        model_config = SimpleNamespace(
            hf_config=SimpleNamespace(**model), head_dim=head_dim
        )
        platform = SimpleNamespace(is_sm90=is_sm90)
        with patch.object(config, "get_platform", return_value=platform):
            config.validate(args, model_config)

    def test_supported_launches(self):
        for survivors in (64, 256, 448):
            self.validate(kv_cache_survivors=survivors)

    def test_paths_that_would_misread_a_row_are_rejected(self):
        for changes, message in (
            (dict(kv_cache_survivors=100), "kv-cache-survivors"),
            (dict(kv_cache_survivors=512), "kv-cache-survivors"),
            (dict(is_sm90=False), "SM90"),
            (dict(model={}), "no QSA indexer"),
            (dict(head_dim=128), "256 values"),
            (dict(kv_cache_dtype="auto"), "fp8_e4m3"),
            (dict(speculative_algorithm="EAGLE"), "speculative"),
            (dict(disaggregation_mode="prefill"), "disaggregation"),
            (dict(dcp_size=2), "dcp-size"),
            (dict(enable_hierarchical_cache=True), "enable-hierarchical-cache"),
            (dict(enable_kv_cache_sharding=True), "enable-kv-cache-sharding"),
        ):
            with (
                self.subTest(changes=changes),
                self.assertRaisesRegex(ValueError, message),
            ):
                self.validate(**changes)


if __name__ == "__main__":
    unittest.main()
