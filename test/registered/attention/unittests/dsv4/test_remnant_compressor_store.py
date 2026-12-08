"""Exercise the actual compressor hook without model weights.

Author: Winston Cai.
"""

import sys
from types import SimpleNamespace
from unittest import mock

import pytest
import torch

from sglang.kernels.ops.attention.dsv4.compress import (
    CompressorDecodePlan,
    CompressorPrefillPlan,
)
from sglang.srt import remnant
from sglang.srt.layers.attention.dsv4 import compressor_v2 as module
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


@pytest.mark.parametrize("keep_count", [64, 128, 192, 256, 320, 384, 448])
@pytest.mark.parametrize("phase", ["decode", "prefill"])
@pytest.mark.parametrize("mode", ["packed", "rotation", "native", "c128", "indexer"])
def test_compressor_routes_store(phase, mode, keep_count):
    ratio = 128 if mode == "c128" else 4
    dim = 128 if mode == "indexer" else 512
    latent = torch.randn((2, dim), dtype=torch.float32)
    original_latent = latent.clone()
    plan_blob = torch.tensor([[4, 0, 0, 0], [8, 1, 0, 0]], dtype=torch.int32).view(
        torch.uint8
    )
    plan = (
        CompressorDecodePlan(ratio, plan_blob)
        if phase == "decode"
        else CompressorPrefillPlan(
            ratio, plan_blob, torch.zeros((1, 8), dtype=torch.uint8)
        )
    )
    backend = SimpleNamespace(_get_paged_compress_metadata=lambda unused: plan)
    pool = mock.Mock()
    pool.get_packed_buffers.return_value = (
        torch.empty((1, 64, keep_count), dtype=torch.uint8),
        torch.empty((1, 64, 8), dtype=torch.uint64),
        torch.empty((1, 64, 8), dtype=torch.uint8),
    )
    fused = mock.Mock()
    encoder = torch.eye(dim) * 2.0 if mode == "rotation" else None
    with (
        mock.patch.object(module, "encode_store_rotation_rows") as encode,
        mock.patch.object(module, "store_rotation_rows") as rotation,
        mock.patch.object(remnant, "packed_enabled", return_value=mode != "native"),
        mock.patch.object(module, "compress_forward", return_value=latent),
        mock.patch.object(module, "is_overlap_compress", return_value=False),
        mock.patch.object(module, "_use_online_compress", return_value=False),
        mock.patch.object(module, "compress_norm_rope_store") as native,
        mock.patch.dict(
            sys.modules,
            {"sgl_kernel.flash_mla": SimpleNamespace(remnant_store_c4=fused)},
        ),
    ):
        module.CompressorBackendMixin._forward_compress_all_in_one(
            backend,
            kv_score_buffer=torch.zeros((1, ratio * 2, dim * 2)),
            kv_score_input=latent,
            ape=latent,
            head_dim=dim,
            norm=SimpleNamespace(weight=torch.ones(dim), variance_epsilon=1e-5),
            freqs_cis_cache=torch.ones((16, 32), dtype=torch.complex64),
            kv_cache=torch.empty(1),
            is_indexer=mode == "indexer",
            rotate=mode == "indexer",
            compress_ratio=ratio,
            page_size=64,
            out_loc=torch.arange(2, dtype=torch.int32),
            packed_pool=pool,
            packed_layer_id=0,
            mask_encoder=encoder,
            mask_selection=None if encoder is None else torch.ones(dim),
        )
        if mode == "rotation":
            # Decode computes and stores in one launch; prefill uses a GEMM first.
            if phase == "decode":
                rotation.assert_not_called()
                call = encode.call_args.kwargs
                encode.assert_called_once()
                assert call["rows"] is latent
                assert call["encoder"] is encoder
                assert call["locations"] is not None
            else:
                encode.assert_not_called()
                call = rotation.call_args.kwargs
                rotation.assert_called_once()
                assert call["decode"] is False
                rms = latent.square().mean(-1, keepdim=True).add(1e-5).sqrt()
                torch.testing.assert_close(call["features"], 2.0 * latent / rms)
            assert torch.equal(call["plan"], plan[1].view(torch.int32))
            fused.assert_not_called()
            native.assert_not_called()
            pool.set_rope_freqs.assert_called_once()
        elif mode == "packed":
            rotation.assert_not_called()
            fused.assert_called_once()
            assert fused.call_args.args[0] is latent
            assert torch.equal(fused.call_args.args[3], plan[1].view(torch.int32))
            assert fused.call_args.args[5] == (phase == "decode")
            pool.set_rope_freqs.assert_called_once()
            native.assert_not_called()
        else:
            native.assert_called_once()
            fused.assert_not_called()
            pool.set_rope_freqs.assert_not_called()
        torch.testing.assert_close(latent, original_latent, atol=0, rtol=0)
