"""Launch checks of ``--kv-cache-format mustafar`` and ``attune``.

Author: Winston Cai.
"""

import hashlib
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.remnant import config
from sglang.srt.remnant.rotation import FORMAT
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
INKLING2 = dict(architectures=["Inkling2LoopForConditionalGeneration"])
INKLING2_LAUNCH = dict(model=INKLING2, head_dim=128, kv_cache_dtype="mxfp8")
HICACHE = dict(enable_hierarchical_cache=True)
KV_HEADS, FULL_LAYERS = 2, [5, 11, 29]
BUDGET = '{"5": 384, "11": 256, "29": 128}'


def _write_profile(
    path, *, layers=FULL_LAYERS, keep_count=128, heads=KV_HEADS, stretch=1.0, dim=128
):
    """A profile of identity rotations; returns the launch arguments that name it."""
    basis = torch.eye(dim).expand(2, heads, dim, dim).clone()
    mask = dict(
        keep_count=keep_count,
        encoder=basis,
        decoder=basis * stretch,
        bias=torch.zeros(2, heads, dim),
    )
    masks = {layer: mask for layer in layers}
    if keep_count == "mixed":
        masks = {n: mask | dict(keep_count=64 * (i + 1)) for i, n in enumerate(layers)}
    torch.save(dict(format=FORMAT, layers=masks), path)
    return dict(
        kv_cache_format="attune",
        kv_cache_mask_profile=str(path),
        kv_cache_mask_profile_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
    )


class TestKVCacheFormat(CustomTestCase):
    def validate(
        self, *, is_sm90=True, head_dim=256, model=QWEN4, is_hybrid_swa=True, **changes
    ):
        # Real arguments, so a flag that is renamed upstream fails here.
        args = ServerArgs(**(LAUNCH | changes))
        model_config = SimpleNamespace(
            hf_config=SimpleNamespace(**model),
            hf_text_config=SimpleNamespace(full_attention_layer_ids=FULL_LAYERS),
            head_dim=head_dim,
            is_hybrid_swa=is_hybrid_swa,
            full_attention_layer_ids=FULL_LAYERS,
            get_total_num_kv_heads=lambda: KV_HEADS,
        )
        platform = SimpleNamespace(is_sm90=is_sm90)
        with patch.object(config, "get_platform", return_value=platform):
            config.validate(args, model_config)

    def test_supported_launches(self):
        for survivors in (64, 256, 448):
            self.validate(kv_cache_survivors=survivors)
            self.validate(kv_cache_survivors=survivors, **INKLING2_LAUNCH)
        self.validate(kv_cache_layer_survivors=BUDGET, **HICACHE)
        self.validate(kv_cache_layer_survivors=BUDGET, **INKLING2_LAUNCH)
        self.validate(**HICACHE, hicache_size=100)
        self.validate(**INKLING2_LAUNCH, **HICACHE)
        with tempfile.TemporaryDirectory() as folder:
            profile = _write_profile(Path(folder) / "profile.pt")
            self.validate(**INKLING2_LAUNCH, **profile)
            # Layers can keep different counts.
            mixed = dict(keep_count="mixed")
            profile = _write_profile(Path(folder) / "mixed.pt", **mixed)
            self.validate(**INKLING2_LAUNCH, **profile)
            profile = _write_profile(Path(folder) / "qwen4.pt", dim=256, **mixed)
            self.validate(**profile)

    def test_paths_that_would_misread_a_row_are_rejected(self):
        for changes, message in (
            (dict(kv_cache_survivors=100), "kv-cache-survivors"),
            (dict(kv_cache_survivors=512), "kv-cache-survivors"),
            (dict(is_sm90=False), "SM90"),
            (dict(model={}), "no QSA indexer"),
            (dict(head_dim=128), "256 values"),
            (dict(kv_cache_dtype="auto"), "fp8_e4m3"),
            (dict(kv_cache_format="attune"), "kv-cache-mask-profile"),
            (INKLING2_LAUNCH | dict(kv_cache_dtype="auto"), "mxfp8"),
            (INKLING2_LAUNCH | dict(head_dim=64), "128 values"),
            (INKLING2_LAUNCH | dict(is_hybrid_swa=False), "own pool"),
            (INKLING2_LAUNCH | dict(kv_cache_format="attune"), "kv-cache-mask-profile"),
            (dict(speculative_algorithm="EAGLE"), "speculative"),
            (dict(disaggregation_mode="prefill"), "disaggregation"),
            (dict(dcp_size=2), "dcp-size"),
            (HICACHE | dict(hicache_storage_backend="file"), "storage-backend"),
            (HICACHE | dict(hicache_mem_layout="layer_first"), "page_first"),
            (HICACHE | dict(hicache_io_backend="direct"), "io-backend"),
            (dict(enable_kv_cache_sharding=True), "enable-kv-cache-sharding"),
        ):
            with (
                self.subTest(changes=changes),
                self.assertRaisesRegex(ValueError, message),
            ):
                self.validate(**changes)

    def test_unusable_global_budgets_are_rejected(self):
        for budget, message in (
            ('{"5": 384, "11": 256}', "names cache layers"),
            ('{"5": 384, "11": 256, "29": 128, "30": 64}', "names cache layers"),
            ('{"5": 384, "11": 256, "11": 128}', "twice"),
            ("{}", "empty"),
            ('{"5": 384, "11": 256, "29": 100}', "every count"),
            ('{"5": 384, "11": 256, "29": 512}', "every count"),
            ('{"5": 384, "11": 256, "29": 128.0}', "every count"),
            ('{"a": 256}', "JSON object"),
            ("[256, 256, 128]", "JSON object"),
            ("256", "JSON object"),
            ("5:384", "JSON object"),
        ):
            for launch in ({}, INKLING2_LAUNCH):
                with (
                    self.subTest(budget=budget, launch=launch),
                    self.assertRaisesRegex(ValueError, message),
                ):
                    self.validate(kv_cache_layer_survivors=budget, **launch)
        with self.assertRaisesRegex(ValueError, "needs --kv-cache-format mustafar"):
            self.validate(kv_cache_format="baseline", kv_cache_layer_survivors=BUDGET)

    def test_unusable_mask_profiles_are_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "profile.pt"
            for profile, changes, message in (
                (
                    {},
                    dict(kv_cache_format="mustafar"),
                    "needs --kv-cache-format attune",
                ),
                ({}, dict(kv_cache_mask_profile_sha256=None), "profile-sha256"),
                ({}, dict(kv_cache_mask_profile_sha256="0" * 64), "hash"),
                ({}, dict(kv_cache_mask_profile="/missing"), "No such file"),
                (dict(layers=[5, 11]), {}, "covers cache layers"),
                (dict(keep_count=100), {}, "count outside"),
                (dict(heads=1), {}, "encoder is not FP32"),
                (dict(stretch=1.01), {}, "not orthogonal"),
            ):
                launch = INKLING2_LAUNCH | _write_profile(path, **profile) | changes
                with (
                    self.subTest(profile=profile, changes=changes),
                    self.assertRaisesRegex(ValueError, message),
                ):
                    self.validate(**launch)
            for profile, message in (
                (dict(layers=[5, 11]), "covers cache layers"),
                (dict(dim=128), "encoder is not FP32"),
            ):
                launch = _write_profile(path, **(dict(dim=256) | profile))
                with (
                    self.subTest(profile=profile),
                    self.assertRaisesRegex(ValueError, message),
                ):
                    self.validate(**launch)


if __name__ == "__main__":
    unittest.main()
