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
from sglang.srt.remnant import means as kv_means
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
KV_HEADS, FULL_LAYERS = 2, [5, 11, 29]


def _write_profile(
    path, *, layers=FULL_LAYERS, keep_count=128, heads=KV_HEADS, stretch=1.0
):
    """A profile of identity rotations; returns the launch arguments that name it."""
    basis = torch.eye(128).expand(2, heads, 128, 128).clone()
    mask = dict(
        keep_count=keep_count,
        encoder=basis,
        decoder=basis * stretch,
        bias=torch.zeros(2, heads, 128),
    )
    torch.save(dict(format=FORMAT, layers={layer: mask for layer in layers}), path)
    return dict(
        kv_cache_format="attune",
        kv_cache_mask_profile=str(path),
        kv_cache_mask_profile_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
    )


def _write_means(path, *, heads=KV_HEADS, value=0.0):
    """Equal means for two layers; returns the launch arguments that name the file."""
    layers = {layer: torch.full((2, heads, 256), value) for layer in (3, 7)}
    torch.save(dict(format=kv_means.FORMAT, layers=layers), path)
    return dict(
        kv_cache_mean_profile=str(path),
        kv_cache_mean_profile_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
    )


class TestKVCacheFormat(CustomTestCase):
    def validate(
        self, *, is_sm90=True, head_dim=256, model=QWEN4, is_hybrid_swa=True, **changes
    ):
        # Real arguments, so a flag that is renamed upstream fails here.
        args = ServerArgs(**(LAUNCH | changes))
        model_config = SimpleNamespace(
            hf_config=SimpleNamespace(**model),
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
        with tempfile.TemporaryDirectory() as folder:
            profile = _write_profile(Path(folder) / "profile.pt")
            self.validate(**INKLING2_LAUNCH, **profile)
            self.validate(**_write_means(Path(folder) / "means.pt"))

    def test_paths_that_would_misread_a_row_are_rejected(self):
        for changes, message in (
            (dict(kv_cache_survivors=100), "kv-cache-survivors"),
            (dict(kv_cache_survivors=512), "kv-cache-survivors"),
            (dict(is_sm90=False), "SM90"),
            (dict(model={}), "no QSA indexer"),
            (dict(head_dim=128), "256 values"),
            (dict(kv_cache_dtype="auto"), "fp8_e4m3"),
            (dict(kv_cache_format="attune"), "only Inkling 2"),
            (INKLING2_LAUNCH | dict(kv_cache_dtype="auto"), "mxfp8"),
            (INKLING2_LAUNCH | dict(head_dim=64), "128 values"),
            (INKLING2_LAUNCH | dict(is_hybrid_swa=False), "own pool"),
            (INKLING2_LAUNCH | dict(kv_cache_format="attune"), "kv-cache-mask-profile"),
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

    def test_unusable_mean_profiles_are_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "means.pt"
            for profile, changes, message in (
                (
                    {},
                    dict(kv_cache_format="attune"),
                    "needs --kv-cache-format mustafar",
                ),
                ({}, INKLING2_LAUNCH, "only Qwen4"),
                ({}, dict(tp_size=2), "tp-size"),
                ({}, dict(kv_cache_mean_profile_sha256=None), "profile-sha256"),
                ({}, dict(kv_cache_mean_profile_sha256="0" * 64), "hash"),
                (dict(heads=1), {}, "not FP32"),
                (dict(value=float("nan")), {}, "not finite"),
            ):
                launch = _write_means(path, **profile) | changes
                with (
                    self.subTest(profile=profile, changes=changes),
                    self.assertRaisesRegex(ValueError, message),
                ):
                    self.validate(**launch)

    def test_means_are_stacked_in_the_order_of_the_cache_layers(self):
        means = {layer: torch.full((2, 1, 4), float(layer)) for layer in (7, 3)}
        stacked = kv_means.stack_layers(means, [3, 7])
        self.assertEqual(stacked[:, 0, 0, 0].tolist(), [3, 7])
        with self.assertRaisesRegex(ValueError, "covers layers"):
            kv_means.stack_layers(means, [3, 7, 11])


if __name__ == "__main__":
    unittest.main()
