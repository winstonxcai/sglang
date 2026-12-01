"""Independent reference tests for the persistent packed row format.

Author: Winston Cai.
"""

import unittest

import torch

from sglang.srt import remnant
from sglang.srt.remnant import config
from sglang.srt.remnant.reference import (
    pack_rows_ref,
    topmag_keep_mask,
    unpack_rows_ref,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


class TestRemnantPack(CustomTestCase):
    def test_explicit_count_references_across_all_budgets(self):
        # Strictly ordered magnitudes give an independent expected mask; other
        # rows exercise natural zeros, ties and FP32 values straddling BF16.
        x = torch.arange(512, dtype=torch.float32).repeat(4, 1)
        x[1].zero_()
        x[2].fill_(1)
        x[3] = 1 + torch.arange(512).float() / 65536
        for count in config.VALID_KEEP_COUNTS:
            mask = topmag_keep_mask(x, count / 512)
            self.assertTrue(torch.all(mask.sum(-1) == count))
            self.assertTrue(torch.equal(mask[0], torch.arange(512) >= 512 - count))
            values, bitmap, scales = pack_rows_ref(
                x, mask, torch.ones(512), 1e-6, keep_count=count
            )
            self.assertEqual(values.shape, (4, count))
            self.assertEqual(
                values.numel() + bitmap.numel() * 8 + scales.numel(), 4 * (count + 72)
            )
            decoded = unpack_rows_ref(values, bitmap, scales)
            self.assertTrue(torch.isfinite(decoded).all())
            self.assertTrue(torch.all(decoded[~mask] == 0))
            self.assertTrue(torch.all(decoded[1] == 0))
            with self.assertRaises(ValueError):
                pack_rows_ref(
                    x,
                    ~mask,
                    torch.ones(512),
                    1e-6,
                    keep_count=count if count != 256 else 192,
                )

    def test_topmag_keeps_exactly_256_coordinates_per_row(self):
        latent = torch.arange(2 * remnant.HEAD_DIM, dtype=torch.float32).reshape(
            2, remnant.HEAD_DIM
        )
        mask = topmag_keep_mask(latent, 0.5)
        self.assertEqual(tuple(mask.shape), tuple(latent.shape))
        self.assertTrue(torch.all(mask.sum(dim=-1) == 256))
        self.assertTrue(
            torch.equal(
                mask[0], latent[0].abs() >= latent[0].abs().kthvalue(257).values
            )
        )

    def test_reference_pack_round_trip_preserves_kept_values(self):
        torch.manual_seed(7)
        latent = torch.randn(3, remnant.HEAD_DIM, dtype=torch.float32)
        mask = topmag_keep_mask(latent, 0.5)
        norm_weight = torch.ones(remnant.HEAD_DIM, dtype=torch.float32)

        values, bitmaps, scales = pack_rows_ref(
            latent, mask, norm_weight, norm_eps=1e-6
        )
        restored = unpack_rows_ref(values, bitmaps, scales)
        expected = latent.masked_fill(~mask, 0).to(torch.bfloat16)
        expected = expected * torch.rsqrt(
            expected.float().square().mean(-1, keepdim=True) + 1e-6
        ).to(torch.bfloat16)

        self.assertEqual(tuple(values.shape), (3, 256))
        self.assertEqual(tuple(bitmaps.shape), (3, 8))
        self.assertEqual(tuple(scales.shape), (3, 8))
        self.assertTrue(torch.allclose(restored, expected, atol=0.25, rtol=0.05))


if __name__ == "__main__":
    unittest.main()
