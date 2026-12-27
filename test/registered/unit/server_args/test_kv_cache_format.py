"""Launch checks of ``--kv-cache-format mustafar`` and ``attune``.

Author: Winston Cai.
"""

import hashlib
import sys
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from sglang.srt.remnant import config
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

MODEL_CONFIG = SimpleNamespace(
    hf_config=SimpleNamespace(model_type="hy_v4_flash"),
    hf_text_config=SimpleNamespace(num_hidden_layers=2),
)
LAUNCH = dict(
    model_path="dummy",
    kv_cache_format="mustafar",
    kv_cache_dtype="bfloat16",
    dsa_prefill_backend="flashmla_sparse",
    dsa_decode_backend="flashmla_sparse",
)


def _profile(directory, keep_counts):
    """A mask profile as run-barry's exporter writes it, and its launch arguments."""
    layers = {}
    for layer, keep_count in keep_counts.items():
        decoder = torch.linalg.qr(torch.randn(512, 512).double())[0].float()
        layers[layer] = dict(
            keep_count=keep_count,
            encoder=decoder.T.contiguous(),
            decoder=decoder.contiguous(),
            bias=torch.randn(512),
        )
    path = directory / "profile.pt"
    torch.save({"format": "remnant-rotation-mask-v1", "layers": layers}, path)
    return layers, dict(
        kv_cache_format="attune",
        kv_cache_mask_profile=str(path),
        kv_cache_mask_profile_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
    )


def _validate(
    *, is_sm90=True, model_config=MODEL_CONFIG, prefill="disabled", **changes
):
    # Real arguments, so a flag that is renamed upstream fails here.
    args = ServerArgs(**(LAUNCH | changes))
    args.cuda_graph_config = SimpleNamespace(prefill=SimpleNamespace(backend=prefill))
    platform = SimpleNamespace(is_sm90=is_sm90)
    with patch.object(config, "get_platform", return_value=platform):
        config.validate(args, model_config)


def test_supported_launches(tmp_path):
    for survivors in (64, 256, 448):
        _validate(kv_cache_survivors=survivors)
    _validate(**_profile(tmp_path, {0: 64, 1: 192})[1])


OTHER_MODEL = SimpleNamespace(hf_config=SimpleNamespace(model_type="deepseek_v32"))


@pytest.mark.parametrize(
    "changes, message",
    [
        (dict(kv_cache_survivors=100), "kv-cache-survivors"),
        (dict(kv_cache_survivors=512), "kv-cache-survivors"),
        (dict(is_sm90=False), "SM90"),
        (dict(model_config=OTHER_MODEL), "deepseek_v32"),
        (dict(kv_cache_dtype="fp8_e4m3"), "bfloat16"),
        (dict(dsa_decode_backend="trtllm"), "flashmla_sparse"),
        (dict(prefill="breakable"), "cuda-graph-backend-prefill"),
        (dict(speculative_algorithm="DFLY"), "speculative"),
        (dict(disaggregation_mode="prefill"), "disaggregation"),
        (dict(dcp_size=2), "dcp-size"),
        (dict(enable_hierarchical_cache=True), "enable-hierarchical-cache"),
        (dict(enable_hisparse=True), "enable-hisparse"),
        (dict(enable_unified_memory=True), "enable-unified-memory"),
        (dict(kv_cache_format="attune"), "needs --kv-cache-mask-profile"),
    ],
)
def test_paths_that_would_misread_a_row_are_rejected(changes, message):
    with pytest.raises(ValueError, match=message):
        _validate(**changes)


def test_a_mask_profile_must_match_the_launch(tmp_path):
    _, profile = _profile(tmp_path, {0: 64, 1: 192})
    for changes, message in (
        (dict(kv_cache_format="mustafar"), "needs --kv-cache-format attune"),
        (dict(kv_cache_mask_profile_sha256=None), "sha256"),
        (dict(kv_cache_mask_profile_sha256="0" * 64), "hash is"),
        (dict(kv_cache_mask_profile=str(tmp_path / "missing")), "No such file"),
        (dict(enable_lora=True), "LoRA"),
    ):
        with pytest.raises(ValueError, match=message):
            _validate(**(profile | changes))
    for keep_counts, message in (
        ({0: 64}, "covers layers"),
        ({0: 64, 1: 100}, "keeps a count"),
    ):
        with pytest.raises(ValueError, match=message):
            _validate(**_profile(tmp_path, keep_counts)[1])


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
