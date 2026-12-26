"""Launch checks, row sizes and pool dispatch of ``--kv-cache-format remnant``.

Author: Winston Cai.
"""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.kernels.ops.attention.dsv4.kv_layout import KVLayout
from sglang.srt.mem_cache.deepseek_v4_memory_pool import (
    DeepSeekV4SingleKVPool,
    DeepSeekV4TokenToKVPool,
)
from sglang.srt.mem_cache.kv_cache_configurator import calculate_mla_kv_cache_dim
from sglang.srt.model_executor.pool_configurator import DSV4PoolConfigurator
from sglang.srt.remnant import config, dsv41
from sglang.srt.runtime_context import get_context
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

GLM = SimpleNamespace(text_config=SimpleNamespace(model_type="glm5_next_text"))
DSV41 = SimpleNamespace(model_type="deepseek_v41")
FORMATS = [("baseline", 584, 512), ("remnant", 328, 320)]


def launch_args(**changes):
    values = dict(
        kv_cache_keep_count=256,
        speculative_algorithm=None,
        disaggregation_mode="null",
        dcp_size=1,
        enable_hierarchical_cache=False,
        enable_hisparse=False,
        enable_prefill_cp=False,
        enable_unified_memory=False,
        enable_encoder_swa_bounded_replay=False,
        enable_decoder_swa_bounded_replay=False,
        dsv4_attn_backend="auto",
        dsv4_prefill_backend="auto",
        kv_cache_dtype="fp8_e4m3",
        dsa_prefill_backend="tilelang",
        dsa_decode_backend="tilelang",
    )
    return SimpleNamespace(**(values | changes))


class TestRemnantLaunchChecks(CustomTestCase):
    def validate(self, hf_config, *, is_sm90=True, **changes):
        with patch.object(
            config, "get_platform", return_value=SimpleNamespace(is_sm90=is_sm90)
        ):
            config.validate(
                launch_args(**changes), SimpleNamespace(hf_config=hf_config)
            )

    def test_supported_launches(self):
        for hf_config in (GLM, DSV41):
            for keep in (64, 256, 384):
                self.validate(hf_config, kv_cache_keep_count=keep)

    def test_rejects_paths_that_cannot_read_pruned_rows(self):
        for hf_config, changes in (
            (GLM, dict(kv_cache_keep_count=448)),
            (GLM, dict(kv_cache_keep_count=100)),
            (GLM, dict(is_sm90=False)),
            (GLM, dict(kv_cache_dtype="bfloat16")),
            (GLM, dict(dsa_decode_backend="flashmla_kv")),
            (GLM, dict(enable_hisparse=True)),
            (DSV41, dict(speculative_algorithm="DSPARK")),
            (DSV41, dict(dsv4_attn_backend="trtllm")),
            (DSV41, dict(dsv4_prefill_backend="flashmla_sparse_q8")),
            (DSV41, dict(enable_encoder_swa_bounded_replay=True)),
            (SimpleNamespace(model_type="deepseek_v4"), {}),
        ):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                self.validate(hf_config, **changes)


class TestRemnantPools(CustomTestCase):
    def publish(self, kv_cache_format):
        override = get_context().override_server_args(
            page_size=256,
            kv_cache_format=kv_cache_format,
            dsa_prefill_backend="tilelang",
            dsa_decode_backend="tilelang",
        )
        override.install()
        self.addCleanup(override.restore)

    def make_v41_pool(self):
        return DeepSeekV4TokenToKVPool(
            max_num_reqs=16,
            swa_size=1024,
            c4_size=0,
            c128_size=0,
            c4_state_pool_size=0,
            c128_state_pool_size=0,
            page_size=256,
            swa_page_size=256,
            dtype=torch.float8_e4m3fn,
            c4_state_dtype=torch.float32,
            c128_state_dtype=torch.float32,
            qk_nope_head_dim=448,
            qk_rope_head_dim=64,
            indexer_head_dim=128,
            layer_num=5,
            device="cpu",
            enable_memory_saver=False,
            compression_ratios=[0, 0, 2, 1, 1],
            kv_source_layers=[2, 3],
            full_size=1024,
            kv_layout=KVLayout.V4,
        )

    def test_v41_pool_and_budget_agree(self):
        for kv_cache_format, row_bytes, _ in FORMATS:
            with self.subTest(kv_cache_format=kv_cache_format):
                self.publish(kv_cache_format)
                pool = self.make_v41_pool()
                is_pruned = kv_cache_format == "remnant"
                self.assertIs(type(pool.swa_kv_pool), DeepSeekV4SingleKVPool)
                for layer_id, page_size in ((2, 128), (3, 256), (4, 256)):
                    _, _, kv_pool = pool.layer_mapping[layer_id]
                    self.assertIs(type(kv_pool) is dsv41.RemnantKVPool, is_pruned)
                    self.assertEqual(
                        pool.get_extra_key_bytes_per_token(layer_id), row_bytes
                    )
                    self.assertEqual(pool.get_extra_key_page_size(layer_id), page_size)
                    if is_pruned:
                        buffer = pool.get_extra_key_buffer(layer_id)
                        self.assertEqual(buffer.shape[1], page_size * row_bytes)

                planner = object.__new__(DSV4PoolConfigurator)
                planner.kv_bytes, planner.low_ratio_index_bytes = 584, 68
                for ratio in (1, 2):
                    self.assertEqual(
                        planner._compressed_bytes_per_full_token(ratio),
                        (row_bytes + 68) / ratio,
                    )

    def test_v41_writes_go_to_the_pruned_store(self):
        self.publish("remnant")
        pool = self.make_v41_pool()
        rows, slots = torch.zeros(1, 512, dtype=torch.bfloat16), torch.tensor([300])
        with patch.object(dsv41, "store_remnant_rows") as store:
            pool.set_extra_key_buffer_fused(3, slots, rows)
        store.assert_called_once()
        self.assertIs(store.call_args.args[0], rows)
        self.assertIs(store.call_args.args[1], pool.kv_pools[1].kv_buffer[0])
        self.assertEqual(store.call_args.kwargs, dict(page_size=256, keep_count=256))

    def test_glm_row_width(self):
        model_config = SimpleNamespace(
            hf_config=SimpleNamespace(), kv_lora_rank=512, qk_rope_head_dim=0
        )
        for kv_cache_format, _, row_bytes in FORMATS:
            self.publish(kv_cache_format)
            with patch(
                "sglang.srt.mem_cache.kv_cache_configurator.is_deepseek_dsa",
                return_value=True,
            ):
                self.assertEqual(
                    calculate_mla_kv_cache_dim(
                        model_config=model_config, kv_cache_dtype=torch.float8_e4m3fn
                    ),
                    row_bytes,
                )


if __name__ == "__main__":
    unittest.main()
