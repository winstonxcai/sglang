"""Load-time fold of a rotation mask's decoder into wq_b and wo_a, on CPU.

Author: Winston Cai.
"""

import torch

from sglang.srt.remnant import config, fold, reference
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

NOPE = config.NOPE_DIM
HEADS, RANK, GROUPS, OUT_RANK = 4, 256, 2, 128


def orthogonal(seed):
    generator = torch.Generator().manual_seed(seed)
    return torch.linalg.qr(
        torch.randn(NOPE, NOPE, generator=generator, dtype=torch.float64)
    )[0]


def block_fp8(weight):
    """A checkpoint-style block-FP8 weight: E4M3 codes and FP32 block scales."""
    return fold.quantize_blocks(weight)


def weights(seed=0):
    generator = torch.Generator().manual_seed(seed)
    wq = block_fp8(torch.randn(HEADS * config.HEAD_DIM, RANK, generator=generator))
    wo = block_fp8(
        torch.randn(
            GROUPS * OUT_RANK,
            HEADS // GROUPS * config.HEAD_DIM,
            generator=generator,
        )
    )
    return wq, wo


def to_stored(rows, decoder):
    return torch.cat((rows[..., :NOPE] @ decoder, rows[..., NOPE:]), -1)


def test_folded_weights_read_stored_rows_as_the_model_reads_its_own():
    """Scores and wo_a's output are unchanged when keys move to the stored basis."""
    (wq_codes, wq_scales), (wo_codes, wo_scales) = weights()
    decoder = orthogonal(1)
    wq = fold.dequantize_blocks(wq_codes, wq_scales)
    wo = fold.dequantize_blocks(wo_codes, wo_scales)
    generator = torch.Generator().manual_seed(2)
    x = torch.randn(RANK, generator=generator).double()
    keys = torch.randn(7, config.HEAD_DIM, generator=generator).double()
    stored = to_stored(keys, decoder)

    q = (wq @ x).reshape(HEADS, config.HEAD_DIM)
    q_folded = (fold.fold_query_weight(wq, decoder) @ x).reshape(HEADS, -1)
    torch.testing.assert_close(q_folded @ stored.T, q @ keys.T, atol=1e-9, rtol=1e-9)

    # One attention output per head: a convex mix of the rows.
    mix = torch.softmax(torch.randn(HEADS, 7, generator=generator).double(), -1)
    out, out_stored = mix @ keys, mix @ stored
    torch.testing.assert_close(
        fold.fold_output_weight(wo, decoder) @ out_stored.reshape(GROUPS, -1).T,
        wo @ out.reshape(GROUPS, -1).T,
        atol=1e-9,
        rtol=1e-9,
    )


def test_both_writes_store_rows_in_the_basis_the_folded_query_reads():
    """Compressed rows go through E with the norm weight folded in, window rows through D."""
    generator = torch.Generator().manual_seed(8)
    decoder = orthogonal(8).float()
    encoder = decoder.T + 0.05 * torch.randn(NOPE, NOPE, generator=generator)
    norm_weight = torch.rand(config.HEAD_DIM, generator=generator) + 0.5
    latent = torch.randn(5, config.HEAD_DIM, generator=generator)
    normalized = latent * torch.rsqrt(latent.square().mean(-1, keepdim=True) + 1e-6)
    torch.testing.assert_close(
        normalized @ fold.write_encoder(encoder=encoder, norm_weight=norm_weight),
        reference.rotation_features(latent, norm_weight, 1e-6, encoder),
        atol=1e-5,
        rtol=1e-5,
    )

    wq = torch.randn(HEADS * config.HEAD_DIM, 32, generator=generator)
    x = torch.randn(32, generator=generator)
    keys = torch.randn(7, config.HEAD_DIM, generator=generator)
    q = (wq @ x).reshape(HEADS, config.HEAD_DIM)
    q_folded = (fold.fold_query_weight(wq, decoder) @ x.double()).reshape(HEADS, -1)
    torch.testing.assert_close(
        q_folded.float() @ fold.rotate_window_rows(keys, decoder).T,
        q @ keys.T,
        atol=1e-3,
        rtol=1e-3,
    )


def test_fold_leaves_the_rope_coordinates_of_both_weights_alone():
    (wq_codes, wq_scales), (wo_codes, wo_scales) = weights()
    decoder = orthogonal(3)
    wq = fold.dequantize_blocks(wq_codes, wq_scales)
    wo = fold.dequantize_blocks(wo_codes, wo_scales)
    folded_q = fold.fold_query_weight(wq, decoder).reshape(HEADS, config.HEAD_DIM, -1)
    folded_o = fold.fold_output_weight(wo, decoder).reshape(wo.shape[0], -1, 512)
    assert torch.equal(folded_q[:, NOPE:], wq.reshape(HEADS, 512, -1)[:, NOPE:])
    assert torch.equal(folded_o[..., NOPE:], wo.reshape(wo.shape[0], -1, 512)[..., NOPE:])
    assert not torch.equal(folded_q[:, :NOPE], wq.reshape(HEADS, 512, -1)[:, :NOPE])


def test_requantized_query_weight_stays_within_block_fp8_rounding():
    """The served wq_b is the exact fold rounded once: E4M3 with power-of-two scales."""
    (codes, scales), _ = weights()
    decoder = orthogonal(4)
    exact = fold.fold_query_weight(fold.dequantize_blocks(codes, scales), decoder)
    served_codes, served_scales = fold.folded_query_weight(
        codes=codes, scales=scales, decoder=decoder
    )
    assert served_codes.dtype == torch.float8_e4m3fn
    assert torch.equal(torch.frexp(served_scales)[0], torch.full_like(served_scales, 0.5))
    served = fold.dequantize_blocks(served_codes, served_scales)
    # E4M3 keeps 3 mantissa bits: half a step is at most 1/16 of the value,
    # or half the smallest step of the block for values near zero.
    step = served_scales.double().repeat_interleave(128, 0).repeat_interleave(128, 1)
    bound = torch.maximum(exact.abs() / 16, step * 2.0**-10)
    assert bool(((served - exact).abs() <= bound * 1.0001).all())
    # Rounding a weight that is already on the grid changes no value. A block
    # whose peak rounded down to a power of two may take a finer scale.
    assert torch.equal(fold.dequantize_blocks(*fold.quantize_blocks(served)), served)


def test_folded_output_weight_is_the_bf16_fold_of_the_dequantized_weight():
    _, (codes, scales) = weights()
    decoder = orthogonal(5)
    exact = fold.fold_output_weight(fold.dequantize_blocks(codes, scales), decoder)
    served = fold.folded_output_weight(codes=codes, scales=scales, decoder=decoder)
    assert served.dtype == torch.bfloat16 and served.shape == codes.shape
    assert torch.equal(served, exact.to(torch.bfloat16))


def test_weight_digest_tells_folded_weights_apart():
    (codes, scales), _ = weights()
    one = fold.folded_query_weight(codes=codes, scales=scales, decoder=orthogonal(6))
    other = fold.folded_query_weight(codes=codes, scales=scales, decoder=orthogonal(7))
    assert fold.weight_digest(*one) == fold.weight_digest(*one)
    assert fold.weight_digest(*one) != fold.weight_digest(*other)
