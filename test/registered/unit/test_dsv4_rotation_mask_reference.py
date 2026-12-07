"""Rotation-mask row reference and profile loader on CPU.

Author: Winston Cai.
"""

import hashlib
from types import SimpleNamespace

import pytest
import torch

from sglang.srt.remnant import config
from sglang.srt.remnant.bitmap import bitmap_to_mask
from sglang.srt.remnant.mask_profile import (
    FORMAT,
    build_mask_profile,
    load_mask_profile,
)
from sglang.srt.remnant.reference import (
    rotate_window_rows_ref,
    rotation_decode_rows_ref,
    rotation_features,
    rotation_keep_mask,
    rotation_pack_rows_ref,
    unpack_rows_ref,
)
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

EPS = 1.0e-6
NOPE = config.NOPE_DIM


def orthogonal(seed):
    generator = torch.Generator().manual_seed(seed)
    return torch.linalg.qr(torch.randn(NOPE, NOPE, generator=generator))[0]


def fixture(rows=32, seed=0):
    generator = torch.Generator().manual_seed(seed)
    latent = torch.randn(rows, config.HEAD_DIM, generator=generator) * 3.0
    weight = 0.5 + torch.rand(config.HEAD_DIM, generator=generator)
    decoder = orthogonal(seed + 1)
    encoder = decoder.T + 0.05 * torch.randn(NOPE, NOPE, generator=generator)
    bias = 0.3 * torch.randn(config.HEAD_DIM, generator=generator)
    return latent, weight, encoder, decoder, bias


def simulated_rows(latent, weight, encoder, bias, keep_count):
    """The training forward pass up to the stored row, written independently."""
    u = latent * torch.rsqrt(latent.square().mean(-1, keepdim=True) + EPS) * weight
    features = torch.cat((u[:, :NOPE] @ encoder.T, u[:, NOPE:]), -1)
    score = features.abs().clamp_min(1e-30).log() + bias
    mask = torch.zeros_like(score, dtype=torch.bool)
    mask.scatter_(-1, score.topk(keep_count, -1).indices, True)
    kept = features * mask
    kept = kept * torch.sqrt(
        (features.square().sum(-1, keepdim=True) + 1e-12)
        / (kept.square().sum(-1, keepdim=True) + 1e-12)
    )
    tiles = kept.to(torch.bfloat16).float().reshape(-1, 8, 64)
    scale = torch.exp2(
        torch.ceil(
            torch.log2(tiles.abs().amax(-1, keepdim=True).clamp_min(1e-4) / 448.0)
        )
    )
    codes = torch.clamp(tiles / scale, -448.0, 448.0).to(torch.float8_e4m3fn).float()
    stored = (codes * scale).reshape(kept.shape).to(torch.bfloat16).float() * mask
    return stored, mask


@pytest.mark.parametrize("keep_count", [64, 128, 192])
def test_packed_rows_match_the_simulation(keep_count):
    latent, weight, encoder, _, bias = fixture()
    codes, bitmaps, scales = rotation_pack_rows_ref(
        latent, weight, EPS, encoder, bias, keep_count=keep_count
    )
    stored, mask = simulated_rows(latent, weight, encoder, bias, keep_count)
    assert codes.shape == (latent.shape[0], keep_count)
    assert torch.equal(bitmap_to_mask(bitmaps), mask)
    assert torch.equal(unpack_rows_ref(codes, bitmaps, scales).float(), stored)


def test_identity_encoder_selects_by_normalized_magnitude():
    latent, weight, _, _, _ = fixture()
    features = rotation_features(latent, weight, EPS, torch.eye(NOPE))
    u = latent * torch.rsqrt(latent.square().mean(-1, keepdim=True) + EPS) * weight
    assert torch.allclose(features, u, rtol=0, atol=1e-5)
    mask = rotation_keep_mask(features, torch.zeros(config.HEAD_DIM), 128)
    expected = torch.zeros_like(mask)
    expected.scatter_(-1, features.abs().topk(128, -1).indices, True)
    assert torch.equal(mask, expected)


def test_ties_keep_the_lower_coordinate():
    features = torch.ones(1, config.HEAD_DIM)
    mask = rotation_keep_mask(features, torch.zeros(config.HEAD_DIM), 64)
    assert mask[0, :64].all() and not mask[0, 64:].any()


def test_bias_moves_the_selection():
    features = torch.ones(1, config.HEAD_DIM)
    bias = torch.zeros(config.HEAD_DIM)
    bias[448:] = 1.0
    mask = rotation_keep_mask(features, bias, 64)
    assert mask[0, 448:].all() and not mask[0, :448].any()


def test_folded_read_equals_decoded_read():
    latent, weight, encoder, decoder, bias = fixture(rows=16, seed=3)
    codes, bitmaps, scales = rotation_pack_rows_ref(
        latent, weight, EPS, encoder, bias, keep_count=128
    )
    stored = unpack_rows_ref(codes, bitmaps, scales).double()
    generator = torch.Generator().manual_seed(9)
    query = torch.randn(4, config.HEAD_DIM, generator=generator, dtype=torch.float64)
    d = decoder.double()
    keys = torch.cat((stored[:, :NOPE] @ d.T, stored[:, NOPE:]), -1)
    folded_query = torch.cat((query[:, :NOPE] @ d, query[:, NOPE:]), -1)
    assert torch.allclose(query @ keys.T, folded_query @ stored.T, atol=1e-9)
    decoded = rotation_decode_rows_ref(codes, bitmaps, scales, decoder).double()
    assert torch.allclose(decoded, keys, rtol=0.01, atol=0.02)


def test_window_rotation_is_undone_by_the_decoder():
    _, _, _, decoder, _ = fixture()
    generator = torch.Generator().manual_seed(5)
    keys = torch.randn(8, config.HEAD_DIM, generator=generator)
    rotated = rotate_window_rows_ref(keys, decoder)
    assert torch.equal(rotated[:, NOPE:], keys[:, NOPE:])
    assert torch.allclose(rotated[:, :NOPE] @ decoder.T, keys[:, :NOPE], atol=1e-4)


def payload(keep_count=128, **overrides):
    _, _, encoder, decoder, bias = fixture()
    record = {
        "keep_count": keep_count,
        "encoder": encoder,
        "decoder": decoder,
        "bias": bias,
    }
    record.update(overrides)
    return {"format": FORMAT, "layers": {2: record}}


def test_profile_round_trip_and_hash(tmp_path):
    path = tmp_path / "profile.pt"
    torch.save(payload(192), path)
    profile = load_mask_profile(str(path))
    assert profile.keep_counts() == {2: 192}
    assert load_mask_profile(str(path), profile.sha256).sha256 == profile.sha256
    with pytest.raises(ValueError, match="hash"):
        load_mask_profile(str(path), "0" * 64)


@pytest.mark.parametrize(
    "bad, message",
    [
        (payload(100), "keep count"),
        (payload(decoder=2.0 * orthogonal(1)), "orthogonal"),
        (payload(bias=torch.zeros(448)), "shape"),
        (payload(encoder=torch.eye(NOPE, dtype=torch.float64)), "FP32"),
        (payload(bias=torch.full((config.HEAD_DIM,), float("nan"))), "finite"),
        ({"format": "other", "layers": {}}, "format"),
        ({"format": FORMAT, "layers": {"2": payload()["layers"][2]}}, "layer ID"),
    ],
)
def test_profile_rejections(bad, message):
    with pytest.raises(ValueError, match=message):
        build_mask_profile(bad, "0" * 64)


# Layers 0 and 2 own a compressed cache; the profile must cover exactly those.
MODEL = SimpleNamespace(model_type="deepseek_v4", compress_ratios=[4, 0, 4, 128])


def served_profile(tmp_path, layers=(0, 2)):
    record = payload(192)["layers"][2]
    path = tmp_path / "profile.pt"
    torch.save({"format": FORMAT, "layers": {layer: record for layer in layers}}, path)
    return str(path), hashlib.sha256(path.read_bytes()).hexdigest()


def serving_args(path, digest, **changes):
    options = dict(
        kv_cache_format="remnant",
        kv_cache_mask_profile=path,
        kv_cache_mask_profile_sha256=digest,
    )
    options.update(changes)
    return SimpleNamespace(**options)


def test_a_mask_profile_sets_the_keep_counts_and_the_cache_identity(tmp_path):
    path, digest = served_profile(tmp_path)
    profile = config.resolve_cache_profile(serving_args(path, digest), MODEL)
    assert profile.count_for(0) == profile.count_for(2) == 192
    assert profile.mask_profile == (path, digest)
    # Rows written under another profile must not compare as the same cache.
    plain = config.resolve_cache_profile(
        SimpleNamespace(
            kv_cache_format="remnant", kv_cache_layer_keep_counts={0: 192, 2: 192}
        ),
        MODEL,
    )
    assert plain.counts == profile.counts and plain != profile


@pytest.mark.parametrize(
    "changes, message",
    [
        ({"kv_cache_keep_count": 128}, "keep-count"),
        ({"kv_cache_layer_keep_counts": {0: 64}}, "keep-count"),
        ({"kv_cache_mask_profile_sha256": None}, "go together"),
        ({"kv_cache_mask_profile_sha256": "0" * 64}, "hash"),
        ({"kv_cache_format": "baseline"}, "require --kv-cache-format remnant"),
        ({"disaggregation_mode": "decode"}, "--disaggregation-mode"),
        (
            {"disaggregation_decode_enable_offload_kvcache": True},
            "--disaggregation-decode-enable-offload-kvcache",
        ),
        ({"enable_prefill_cp": True}, "--enable-prefill-cp"),
        ({"speculative_algorithm": "EAGLE"}, "--speculative-algorithm"),
        ({"enable_hierarchical_cache": True}, "HiCache"),
    ],
)
def test_serving_modes_a_mask_profile_rejects(tmp_path, changes, message):
    path, digest = served_profile(tmp_path)
    with pytest.raises(ValueError, match=message):
        config.resolve_cache_profile(serving_args(path, digest, **changes), MODEL)


def test_a_mask_profile_must_cover_exactly_the_compressed_layers(tmp_path):
    path, digest = served_profile(tmp_path, layers=(0,))
    with pytest.raises(ValueError, match="compressed layers are \\[0, 2\\]"):
        config.resolve_cache_profile(serving_args(path, digest), MODEL)
    glm = SimpleNamespace(
        model_type="glm5_next_text", num_hidden_layers=4, full_attention_layer_ids=[0, 2]
    )
    path, digest = served_profile(tmp_path)
    with pytest.raises(ValueError, match="DeepSeek V4 only"):
        config.resolve_cache_profile(serving_args(path, digest), glm)


def test_the_tensor_reader_is_opt_in_and_for_deepseek_v4_remnant_only():
    remnant = SimpleNamespace(kv_cache_format="remnant", kv_cache_reader="tensor")
    assert config.resolve_cache_profile(remnant, MODEL).mask_profile is None
    glm = SimpleNamespace(
        model_type="glm5_next_text", num_hidden_layers=4, full_attention_layer_ids=[0, 2]
    )
    with pytest.raises(ValueError, match="DeepSeek V4 only"):
        config.resolve_cache_profile(remnant, glm)
    with pytest.raises(ValueError, match="require --kv-cache-format remnant"):
        config.validate_serving_options(
            SimpleNamespace(kv_cache_format="baseline", kv_cache_reader="tensor")
        )
    with pytest.raises(ValueError, match="kv_cache_reader"):
        config.validate_serving_options(
            SimpleNamespace(kv_cache_format="remnant", kv_cache_reader="fast")
        )
