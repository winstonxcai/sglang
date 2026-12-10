"""Packed page dispatch for DeepSeek V4 prefill and decode.

Author: Winston Cai.
"""

import sys
import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.srt import remnant
from sglang.srt.layers.attention import deepseek_v4_backend as module
from sglang.srt.layers.attention.deepseek_v4_backend import DSV4AttnMetadata
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


class TestRemnantBackend(CustomTestCase):
    def test_packed_prefill_and_decode_read_pages(self):
        for extend in (False, True):
            with self.subTest(extend=extend):
                self._check_attention_dispatch(extend, tensor=False)

    def test_the_tensor_reader_takes_packed_decode_and_sparse_prefill(self):
        for extend in (False, True):
            with self.subTest(extend=extend):
                self._check_attention_dispatch(extend, tensor=True)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_the_reader_kernel_takes_what_a_served_pool_holds(self):
        """A served pool types its window bytes as FP8, which the reader refused at the first decode."""
        self._check_attention_dispatch(False, tensor=True, served=True)

    def _check_attention_dispatch(self, extend, *, tensor, served=False):
        device = "cuda" if served else "cpu"
        core = mock.Mock(spec=DSV4AttnMetadata)
        core.c4_sparse_page_indices = torch.zeros((1, 64), dtype=torch.int32, device=device)
        core.c4_sparse_raw_indices = torch.ones((1, 64), dtype=torch.int32, device=device)
        core.c4_sparse_topk_lengths = torch.tensor([32], dtype=torch.int32, device=device)
        core.sparse_page_indices.return_value = core.c4_sparse_page_indices
        core.sparse_topk_lengths.return_value = core.c4_sparse_topk_lengths
        core.swa_page_indices = torch.zeros((1, 64), dtype=torch.int32, device=device)
        core.swa_topk_lengths = torch.tensor([64], dtype=torch.int32, device=device)
        pool = mock.Mock(spec=module.DeepSeekV4TokenToKVPool)
        pool.page_size = 256
        pool.swa_window_size = 64
        pool.swa_kv_pool = SimpleNamespace(kv_cache_total_dim=584)
        pool.get_swa_key_buffer_radix.return_value = (
            torch.zeros((1, 64 * 584), dtype=torch.uint8, device=device).view(torch.float8_e4m3fn)
            if served
            else torch.zeros((1, 64 * 584))
        )
        # Two full words mark the 128 kept features of every row.
        bitmap = torch.zeros((1, 64, 8), dtype=torch.int64, device=device)
        bitmap[..., :2] = -1
        pool.get_packed_buffers.return_value = (
            torch.zeros((1, 64, 128), dtype=torch.uint8, device=device),
            bitmap.view(torch.uint64),
            torch.zeros((1, 64, 8), dtype=torch.uint8, device=device),
        )
        pool.get_swa_key_page_size.return_value = 64
        pool.get_swa_key_bytes_per_token.return_value = 584
        pool.get_extra_key_page_size.return_value = 64
        pool.get_extra_key_bytes_per_token.return_value = 584
        pool.request_window = None
        pool.get_packed_freqs.return_value = torch.ones((16, 32), dtype=torch.complex64, device=device)
        backend = SimpleNamespace(
            mtp_enabled=False,
            trtllm_attn=False,
            is_dsv41=False,
            _use_sparse_prefill=lambda *args, **kwargs: extend,
            packed_tensor_reader=tensor,
            takes_sparse_prefill=lambda *args, **kwargs: extend,
            forward_metadata=SimpleNamespace(
                core_attn_metadata=core, late_layer_tail=None
            ),
            token_to_kv_pool=pool,
            head_dim_v=512,
            softmax_scale=512**-0.5,
        )
        batch = SimpleNamespace(forward_mode=mock.Mock())
        batch.forward_mode.is_extend_without_speculative.return_value = extend
        q = torch.ones((1, 64, 512), dtype=torch.bfloat16, device=device)
        flashmla = mock.Mock(return_value=(q.unsqueeze(1), torch.zeros((1, 64))))
        decode = mock.Mock(return_value=(q.unsqueeze(1), torch.zeros((1, 64, 1))))
        if served:
            decode = module.decode_packed_rows
        backend._forward_prefill_sparse = mock.Mock(return_value=q)
        with (
            mock.patch.object(module, "decode_packed_rows", decode),
            mock.patch.object(
                module,
                "get_platform",
                return_value=SimpleNamespace(
                    is_sm90=True, is_sm120=False, is_sm100=False
                ),
            ),
            mock.patch.object(remnant, "packed_enabled", return_value=True),
            mock.patch.object(
                module,
                "get_model",
                return_value=SimpleNamespace(
                    remnant_profile=SimpleNamespace(
                        family="dsv4", owners=(0,), count_for=lambda layer: 128
                    )
                ),
            ),
            mock.patch.dict(
                sys.modules,
                {"sgl_kernel.flash_mla": SimpleNamespace(remnant_attention=flashmla)},
            ),
        ):
            output = module.DeepseekV4AttnBackend._forward_attention(
                backend,
                q,
                q,
                q,
                SimpleNamespace(layer_id=0),
                batch,
                compress_ratio=4,
                save_kv_cache=False,
                attn_sink=torch.zeros(64, device=device),
            )
        if served:
            # Every stored row is zero, so the read is too.
            self.assertEqual(output.shape, q.shape)
            self.assertFalse(output.any().item())
            return
        self.assertTrue(torch.equal(output, q))
        pool.get_extra_key_buffer.assert_not_called()
        if not tensor:
            call = flashmla.call_args.args
            self.assertEqual(call[-1], 128)
            self.assertIs(call[6], pool.get_packed_buffers.return_value[0])
            self.assertTrue(
                torch.equal(call[9].squeeze(1), core.c4_sparse_raw_indices)
            )
            decode.assert_not_called()
            return
        flashmla.assert_not_called()
        if extend:
            # The stock sparse prefill reads the rows after they are expanded.
            self.assertEqual(
                backend._forward_prefill_sparse.call_args.kwargs["compress_ratio"], 4
            )
            decode.assert_not_called()
            return
        backend._forward_prefill_sparse.assert_not_called()
        call = decode.call_args.kwargs
        self.assertIs(call["values"], pool.get_packed_buffers.return_value[0])
        self.assertTrue(
            torch.equal(call["raw_ids"].squeeze(1), core.c4_sparse_raw_indices)
        )
        self.assertEqual(tuple(call["freqs"].shape), (16, 32, 2))
