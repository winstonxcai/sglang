"""Launch checks, row sizes and pool dispatch of ``--kv-cache-format mustafar`` and ``attune``.

Author: Winston Cai.
"""

import hashlib
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.kernels.ops.attention.dsv4.kv_layout import KVLayout
from sglang.srt.layers.attention.dsv4 import compressor_v2
from sglang.srt.layers.layernorm import RMSNorm
from sglang.srt.mem_cache.deepseek_v4_memory_pool import (
    DeepSeekV4SingleKVPool,
    DeepSeekV4TokenToKVPool,
)
from sglang.srt.model_executor.forward_batch_info import ForwardMode
from sglang.srt.model_executor.model_runner_components.weight_updater import (
    _unsupported_derived_weight_cache_error,
)
from sglang.srt.model_executor.pool_configurator import (
    DefaultPoolConfigurator,
    DSV4PoolConfigurator,
)
from sglang.srt.remnant import config, dsv4, rotation
from sglang.srt.remnant.glm import RemnantDSATokenToKVPool, row_widths
from sglang.srt.runtime_context import get_context
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

GLM_LAYER_TYPES = ["linear_attention", "deepseek_sparse_attention"] * 2
GLM = SimpleNamespace(
    text_config=SimpleNamespace(
        model_type="glm5_next_text", layer_types=GLM_LAYER_TYPES
    )
)
DSV4 = SimpleNamespace(
    model_type="deepseek_v4", compress_ratios=[0, 4, 128, 4], num_hidden_layers=4
)
# Layer 5 is a draft layer: it has a ratio, but `num_hidden_layers` does not count it.
DSV41 = SimpleNamespace(
    model_type="deepseek_v41",
    compress_ratios=[0, 0, 2, 1, 1, 0],
    kv_source_layer_ids=[2, 3],
    num_hidden_layers=5,
)
FORMATS = [("baseline", 584, 512), ("mustafar", 328, 320)]


def orthogonal(n=448):
    return torch.linalg.qr(torch.randn(n, n, dtype=torch.float64))[0]


def write_profile(directory, keep_counts, dim=448):
    """A mask profile file as run-barry's exporter writes it, and its launch arguments."""
    layers = {}
    for layer, keep_count in keep_counts.items():
        decoder = orthogonal(dim).float().contiguous()
        layers[layer] = dict(
            keep_count=keep_count,
            encoder=decoder.T.contiguous(),
            decoder=decoder,
            bias=torch.randn(512),
        )
    path = Path(directory) / "profile.pt"
    torch.save({"format": "remnant-rotation-mask-v1", "layers": layers}, path)
    return dict(
        kv_cache_format="attune",
        kv_cache_mask_profile=str(path),
        kv_cache_mask_profile_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
    )


def launch_args(**changes):
    values = dict(
        kv_cache_format="mustafar",
        kv_cache_mask_profile=None,
        kv_cache_mask_profile_sha256=None,
        enable_unified_cache_external_linker=False,
        enable_lora=None,
        lora_paths=None,
        kv_cache_survivors=256,
        kv_cache_layer_survivors=None,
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
        for hf_config in (GLM, DSV4, DSV41):
            for keep in (64, 256, 448):
                self.validate(hf_config, kv_cache_survivors=keep)

    def test_layers_can_keep_their_own_counts(self):
        for hf_config, pairs in (
            (DSV41, "2=192,3=320"),
            (GLM, "3=64"),
            (DSV4, "1=448"),
        ):
            self.validate(hf_config, kv_cache_layer_survivors=pairs)
        for changes in (
            dict(kv_cache_layer_survivors="4=128"),  # layer 4 reads the rows of layer 3
            dict(kv_cache_layer_survivors="2=100"),
            dict(kv_cache_layer_survivors="2"),
            dict(kv_cache_layer_survivors="2=64,2=128"),
            dict(kv_cache_layer_survivors="2=64", kv_cache_format="attune"),
        ):
            with (
                self.subTest(changes=changes),
                self.assertRaisesRegex(ValueError, "--kv-cache-layer-survivors"),
            ):
                self.validate(DSV41, **changes)

    def test_rejects_paths_that_cannot_read_pruned_rows(self):
        for hf_config, changes in (
            (GLM, dict(kv_cache_survivors=512)),
            (DSV4, dict(kv_cache_format="attune")),  # needs a mask profile
            (GLM, dict(kv_cache_survivors=100)),
            (GLM, dict(is_sm90=False)),
            (GLM, dict(kv_cache_dtype="bfloat16")),
            (GLM, dict(dsa_decode_backend="flashmla_kv")),
            (GLM, dict(enable_hisparse=True)),
            (DSV4, dict(enable_hisparse=True)),
            (DSV4, dict(enable_unified_cache_external_linker=True)),
            (DSV4, dict(dsv4_prefill_backend="flashmla_sparse_q8")),
            (DSV41, dict(speculative_algorithm="DSPARK")),
            (DSV41, dict(dsv4_attn_backend="trtllm")),
            (DSV41, dict(dsv4_prefill_backend="flashmla_sparse_q8")),
            (DSV41, dict(enable_encoder_swa_bounded_replay=True)),
            (SimpleNamespace(model_type="deepseek_v3"), {}),
        ):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                self.validate(hf_config, **changes)

    def test_mask_profile_must_match_the_launch(self):
        with tempfile.TemporaryDirectory() as directory:
            profile = write_profile(directory, {1: 64, 3: 192})
            self.validate(DSV4, **profile)
            sha256 = "kv_cache_mask_profile_sha256"
            for hf_config, changes in (
                (DSV4, dict(kv_cache_format="baseline")),
                (DSV4, {sha256: None}),
                (DSV4, {sha256: "0" * 64}),
                (DSV4, dict(kv_cache_mask_profile=directory + "/missing.pt")),
                (DSV41, {}),  # the profile lacks owner 2
                (GLM, {}),  # its rotations must cover all 512 values
                (DSV4, dict(enable_lora=True)),
            ):
                with self.subTest(changes=changes), self.assertRaises(ValueError):
                    self.validate(hf_config, **(profile | changes))
            for keep_counts in ({1: 64}, {1: 64, 3: 128, 5: 128}, {1: 64, 3: 100}):
                with self.subTest(keep_counts=keep_counts):
                    profile = write_profile(directory, keep_counts)
                    with self.assertRaises(ValueError):
                        self.validate(DSV4, **profile)
            profile = write_profile(directory, {1: 64, 3: 192}, dim=512)
            with self.assertRaisesRegex(ValueError, "rotate 448 values"):
                self.validate(DSV4, **profile)
            self.validate(DSV41, **write_profile(directory, {2: 64, 3: 192}))
            self.validate(GLM, **write_profile(directory, {1: 64, 3: 192}, dim=512))


class TestRotationFold(CustomTestCase):
    def test_v41_layers_use_the_rotation_of_the_rows_they_read(self):
        ratios = [0, 0, *[2] * 18, *[1] * 20, 0, 0, 0]
        config = SimpleNamespace(
            model_type="deepseek_v41",
            compress_ratios=ratios,
            kv_source_layer_ids=[2, 8, 14, 20],
            num_hidden_layers=40,
        )
        owners = rotation.mask_owners(config)
        self.assertEqual(sorted(owners), list(range(2, 40)))
        for layer, owner in {2: 2, 7: 2, 8: 8, 19: 14, 20: 20, 39: 20}.items():
            self.assertEqual(owners[layer], owner)
        self.assertEqual(rotation.mask_owners(DSV4), {1: 1, 3: 3})

        masks = {i: object() for i in (2, 8, 14, 20)}
        model = SimpleNamespace(
            start_layer=6,
            end_layer=10,
            layers=[
                SimpleNamespace(self_attn=SimpleNamespace(id=i)) for i in range(40)
            ],
        )
        with (
            patch.object(rotation, "layer_masks", return_value=masks),
            patch.object(rotation, "fold_attention") as fold,
        ):
            rotation.fold_model(model, config)
        self.assertEqual(
            [(call.args[0].id, call.args[1]) for call in fold.call_args_list],
            [(6, masks[2]), (7, masks[2]), (8, masks[8]), (9, masks[8])],
        )

    def test_folded_glm_attention_reads_rotated_rows_as_the_model_reads_its_own(self):
        torch.manual_seed(0)
        heads, qk_dim, v_dim, rows = 3, 32, 48, 5
        weight = torch.randn(heads * (qk_dim + v_dim), 512).bfloat16()
        attn = torch.nn.Module()
        attn.qk_nope_head_dim, attn.v_head_dim = qk_dim, v_dim
        attn.kv_b_proj, attn.kv_a_layernorm = torch.nn.Module(), torch.nn.Module()
        attn.kv_b_proj.weight = torch.nn.Parameter(weight, requires_grad=False)
        decoder = orthogonal(512).float().contiguous()
        mask = rotation.LayerMask(
            128, decoder.T.contiguous(), decoder, torch.randn(512)
        )
        model = SimpleNamespace(
            start_layer=1, end_layer=2, layers={1: SimpleNamespace(self_attn=attn)}
        )
        for _ in range(2):  # the loader may derive the weights more than once
            with patch.object(rotation, "layer_masks", return_value={1: mask, 3: mask}):
                rotation.fold_model(model, GLM.text_config)

        latents, q = torch.randn(rows, 512).double(), torch.randn(heads, 7, qk_dim)
        writer = attn.kv_a_layernorm.rotation
        stored = latents @ writer.encoder.double()
        torch.testing.assert_close(writer.selection, mask.bias.exp())
        native = weight.double().unflatten(0, (heads, qk_dim + v_dim))
        native_kc, native_vc = native[:, :qk_dim], native[:, qk_dim:].mT
        # Linear in both weights, because a softmax of random scores hides an error in w_kc.
        out = q.double() @ attn.w_kc.double() @ stored.T @ stored @ attn.w_vc.double()
        expected = q.double() @ native_kc @ latents.T @ latents @ native_vc
        self.assertLess((out - expected).norm(), 0.01 * expected.norm())
        self.assertIsNotNone(_unsupported_derived_weight_cache_error(attn))

    def test_folded_attention_reads_rotated_rows_as_the_model_reads_its_own(self):
        """A whole layer: folded weights on rotated rows give native's `wo_a` output."""
        for is_v41 in (False, True):
            with self.subTest(is_v41=is_v41):
                self.check_fold(is_v41)

    def check_fold(self, is_v41):
        block = 32 if is_v41 else 128
        torch.manual_seed(0)
        heads, groups, rank = 4, 2, 128

        def linear(rows, columns):
            codes, scales = rotation.quantize_blocks(torch.randn(rows, columns), block)
            layer = torch.nn.Module()
            layer.weight = torch.nn.Parameter(codes, requires_grad=False)
            layer.weight_scale_inv = torch.nn.Parameter(scales, requires_grad=False)
            layer.quant_method = object()
            return layer

        def served(layer):
            return rotation.dequantize_blocks(layer.weight, layer.weight_scale_inv)

        attn = torch.nn.Module()
        attn.layer_id, attn.wo_a_fp8 = 1, True
        attn.wq_b = linear(heads * 512, 256)
        attn.wo_a = linear(groups * rank, heads // groups * 512)
        norm_weight = torch.linspace(0.5, 1.5, 512)
        if is_v41:  # a reader: another layer owns the rows, and `wo_a` loads as BF16
            attn.compress_ratio, attn.compressor, attn.wo_a_fp8 = 1, None, False
            weight = served(attn.wo_a).bfloat16()
            attn.wo_a = torch.nn.Module()
            attn.wo_a.weight = torch.nn.Parameter(weight, requires_grad=False)
        else:
            attn.compress_ratio = 4
            attn.compressor = torch.nn.Module()
            attn.compressor.norm = RMSNorm(512)
            attn.compressor.norm.weight.data = norm_weight
        decoder = orthogonal()
        mask = rotation.LayerMask(
            128, decoder.T.float(), decoder.float(), torch.randn(512)
        )

        def forward(keys):
            x = torch.ones(256, dtype=torch.float64)
            q = (served(attn.wq_b) @ x).view(heads, 512)
            out = (q @ keys.T / 512**0.5).softmax(-1) @ keys
            wo_a = attn.wo_a.weight.double()
            if attn.wo_a_fp8:
                wo_a = served(attn.wo_a)
            wo_a = wo_a.view(groups, rank, -1)
            return torch.einsum("gd,grd->gr", out.view(groups, -1), wo_a)

        latents = torch.randn(7, 512, dtype=torch.float64)
        keys = latents * norm_weight
        expected = forward(keys)
        rotation.fold_attention(attn, mask)
        # With E = D.T the encoder moves a row exactly into the basis D reads.
        if is_v41:
            writer = rotation.finished_row_writer(mask, torch.device("cpu"))
            stored = keys @ writer.encoder.double()
        else:
            writer = attn.compressor.rotation
            stored = latents @ writer.encoder.double()
        actual = forward(stored)
        # Only the weights' rounding is left, a few percent for E4M3.
        self.assertLess((actual - expected).norm(), 0.1 * expected.norm())
        self.assertGreater((forward(keys) - expected).norm(), 0.5 * expected.norm())
        torch.testing.assert_close(writer.selection, mask.bias.exp())
        # Native's BF16 path takes over `wo_a`, and its FP8 loader steps skip it.
        self.assertFalse(attn.wo_a_fp8)
        self.assertIs(attn.wo_a.weight.dtype, torch.bfloat16)
        self.assertIsNone(getattr(attn.wo_a, "quant_method", None))
        with self.assertRaises(RuntimeError):  # folding twice would corrupt the weights
            rotation.fold_attention(attn, mask)


class TestRemnantPools(CustomTestCase):
    def publish(self, kv_cache_format, **changes):
        override = get_context().override_server_args(
            page_size=256,
            kv_cache_format=kv_cache_format,
            **changes,
            dsa_prefill_backend="tilelang",
            dsa_decode_backend="tilelang",
        )
        override.install()
        self.addCleanup(override.restore)

    def make_v41_pool(self):
        return self.make_pool(
            compression_ratios=[0, 0, 2, 1, 1],
            kv_source_layers=[2, 3],
            full_size=1024,
        )

    def make_v4_pool(self):
        return self.make_pool(
            compression_ratios=[0, 4, 128, 4],
            c4_size=256,
            c128_size=8,
            c4_state_pool_size=64,
            c128_state_pool_size=64,
        )

    def make_pool(self, *, compression_ratios, **changes):
        sizes = dict.fromkeys(
            ("c4_size", "c128_size", "c4_state_pool_size", "c128_state_pool_size"), 0
        )
        return DeepSeekV4TokenToKVPool(
            max_num_reqs=16,
            swa_size=1024,
            page_size=256,
            swa_page_size=256,
            dtype=torch.float8_e4m3fn,
            c4_state_dtype=torch.float32,
            c128_state_dtype=torch.float32,
            qk_nope_head_dim=448,
            qk_rope_head_dim=64,
            indexer_head_dim=128,
            layer_num=len(compression_ratios),
            device="cpu",
            enable_memory_saver=False,
            compression_ratios=compression_ratios,
            kv_layout=KVLayout.V4,
            **(sizes | changes),
        )

    def test_v41_pool_and_budget_agree(self):
        for kv_cache_format, row_bytes, _ in FORMATS:
            with self.subTest(kv_cache_format=kv_cache_format):
                self.publish(kv_cache_format)
                pool = self.make_v41_pool()
                is_pruned = kv_cache_format == "mustafar"
                self.assertIs(type(pool.swa_kv_pool), DeepSeekV4SingleKVPool)
                for layer_id, page_size in ((2, 128), (3, 256), (4, 256)):
                    _, _, kv_pool = pool.layer_mapping[layer_id]
                    self.assertIs(type(kv_pool) is dsv4.RemnantKVPool, is_pruned)
                    self.assertEqual(
                        pool.get_extra_key_bytes_per_token(layer_id), row_bytes
                    )
                    self.assertEqual(pool.get_extra_key_page_size(layer_id), page_size)
                    if is_pruned:
                        buffer = pool.get_extra_key_buffer(layer_id)
                        self.assertEqual(buffer.shape[1], page_size * row_bytes)

                planner = object.__new__(DSV4PoolConfigurator)
                planner.kv_bytes, planner.low_ratio_index_bytes = 584, 68
                planner.stage_owner_layers = pool.sources_by_ratio
                for ratio in (1, 2):
                    self.assertEqual(
                        planner._compressed_bytes_per_full_token(ratio),
                        (row_bytes + 68) / ratio,
                    )

    def test_v41_writes_go_to_the_pruned_store(self):
        self.publish("mustafar")
        pool = self.make_v41_pool()
        rows, slots = torch.zeros(1, 512, dtype=torch.bfloat16), torch.tensor([300])
        with patch.object(dsv4, "store_remnant_rows") as store:
            pool.set_extra_key_buffer_fused(3, slots, rows)
        store.assert_called_once()
        self.assertIs(store.call_args.args[0], rows)
        self.assertIs(store.call_args.args[1], pool.kv_pools[1].kv_buffer[0])
        self.assertEqual(store.call_args.kwargs, dict(page_size=256, keep_count=256))

    def test_v41_rows_and_windows_use_the_owner_rotation(self):
        masks = self.publish_masks({2: 64, 3: 192})
        pool = self.make_v41_pool()
        self.assertEqual(sorted(pool.window_decoders), [2, 3, 4])
        for layer_id, owner, ratio in ((2, 2, 2), (3, 3, 1), (4, 3, 1)):
            decoder = pool.window_decoders[layer_id]
            self.assertTrue(torch.equal(decoder, masks[owner].decoder))
            row_bytes = masks[owner].keep_count + 72
            self.assertEqual(pool.get_extra_key_bytes_per_token(layer_id), row_bytes)
        rows, slots = torch.zeros(1, 512, dtype=torch.bfloat16), torch.tensor([300])
        for owner, ratio in ((2, 2), (3, 1)):
            with patch.object(dsv4, "store_rotated_finished_rows") as store:
                pool.set_extra_key_buffer_fused(owner, slots, rows)
            self.assertIs(store.call_args.args[1], pool.kv_pools[ratio].kv_buffer[0])
            kwargs = store.call_args.kwargs
            self.assertEqual(kwargs["keep_count"], masks[owner].keep_count)
            self.assertEqual(kwargs["page_size"], 256 // ratio)
            encoder = kwargs["encoder"][:448, :448]
            self.assertTrue(torch.equal(encoder, masks[owner].encoder.T))
            torch.testing.assert_close(kwargs["selection"], masks[owner].bias.exp())

    def test_v4_prunes_only_ratio_4(self):
        for kv_cache_format, row_bytes, _ in FORMATS:
            with self.subTest(kv_cache_format=kv_cache_format):
                self.publish(kv_cache_format)
                pool = self.make_v4_pool()
                is_pruned = kv_cache_format == "mustafar"
                c4 = pool.layer_mapping[3].compress_kv_pool
                self.assertIs(type(c4) is dsv4.RemnantC4KVPool, is_pruned)
                self.assertEqual(pool.get_extra_key_bytes_per_token(3), row_bytes)
                self.assertEqual(pool.get_extra_key_page_size(3), 64)
                self.assertIs(type(pool.swa_kv_pool), DeepSeekV4SingleKVPool)
                c128 = pool.layer_mapping[2].compress_kv_pool
                self.assertIs(type(c128), DeepSeekV4SingleKVPool)

                planner = object.__new__(DSV4PoolConfigurator)
                planner.c4_shrink_factor, planner.indexer_bytes_per_token = 1, 68
                planner._unified, planner.kv_bytes = False, 584
                planner.stage_owner_layers = pool.sources_by_ratio
                planner.page_size = 256
                page_bytes = pool.get_extra_key_buffer(3).shape[1]
                if is_pruned:
                    self.assertEqual(page_bytes, 64 * row_bytes)
                self.assertEqual(
                    planner._compressed_bytes_per_full_token(4),
                    (page_bytes / 64 + 68) / 4,
                )

    def publish_masks(self, keep_counts={1: 64, 3: 192}, **changes):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        profile = write_profile(directory.name, keep_counts, **changes)
        self.publish(**profile)
        return rotation.layer_masks()

    def test_each_masked_layer_has_its_own_row_width(self):
        self.publish_masks()
        pool = self.make_v4_pool()
        total = 0
        for layer_id, keep_count in ((1, 64), (3, 192)):
            row_bytes = pool.get_extra_key_bytes_per_token(layer_id)
            self.assertEqual(row_bytes, keep_count + 72)
            page_bytes = pool.get_extra_key_buffer(layer_id).shape[1]
            self.assertEqual(page_bytes, 64 * row_bytes)
            _, source, c4 = pool.layer_mapping[layer_id]
            with patch.object(dsv4, "expand_remnant_rows") as expand:
                c4.expand_rows(source, torch.tensor([70]), torch.empty(1, 1, 512))
            self.assertEqual(expand.call_args.kwargs["keep_count"], keep_count)
            total += (row_bytes + 68) / 4
        planner = object.__new__(DSV4PoolConfigurator)
        planner.c4_shrink_factor, planner.indexer_bytes_per_token = 1, 68
        planner.stage_owner_layers = pool.sources_by_ratio
        self.assertEqual(2 * planner._compressed_bytes_per_full_token(4), total)

    def test_each_v41_owner_can_keep_its_own_count(self):
        self.publish("mustafar", kv_cache_layer_survivors="2=128,3=320")
        pool = self.make_v41_pool()
        planner = object.__new__(DSV4PoolConfigurator)
        planner.kv_bytes, planner.low_ratio_index_bytes = 584, 68
        planner.stage_owner_layers = pool.sources_by_ratio
        for layer_id, ratio, keep_count in ((2, 2, 128), (3, 1, 320), (4, 1, 320)):
            row_bytes = keep_count + 72
            self.assertEqual(pool.get_extra_key_bytes_per_token(layer_id), row_bytes)
            page_bytes = pool.get_extra_key_buffer(layer_id).shape[1]
            self.assertEqual(page_bytes, 256 // ratio * row_bytes)
            planned = planner._compressed_bytes_per_full_token(ratio)
            self.assertEqual(planned, (row_bytes + 68) / ratio)
        self.publish("mustafar", kv_cache_layer_survivors="3=128")
        self.assertEqual(row_widths([1, 3], 256), [320, 192])

    def test_layers_with_one_selection_share_one_unpack(self):
        """V4.1 Flash unpacks once at each index source, V4 at every layer."""
        sources = [2, 8, 14, 20, 24, 28, 32, 36]
        config = SimpleNamespace(index_source_layer_ids=sources, num_hidden_layers=40)
        shared, pool, slots = dsv4.SharedPages(config), Mock(), object()
        for _ in range(2):  # two steps
            pool.expand_pages.side_effect = lambda source, _: (source, object())
            pool.expand_pages.reset_mock()
            seen = {}
            for layer_id in range(2, 40):
                owner = max(i for i in (2, 8, 14, 20) if i <= layer_id)
                pages = shared.expand(layer_id, pool, owner, slots)
                self.assertEqual(pages[0], owner)
                selection = max(i for i in sources if i <= layer_id)
                self.assertIs(seen.setdefault(selection, pages), pages)
            self.assertEqual(pool.expand_pages.call_count, len(sources))
            self.assertIsNone(shared.pages)

        config = SimpleNamespace(index_source_layer_ids=[], num_hidden_layers=4)
        shared = dsv4.SharedPages(config)
        pool.expand_pages.reset_mock()
        for layer_id in (1, 3):
            shared.expand(layer_id, pool, layer_id, slots)
        self.assertEqual(pool.expand_pages.call_count, 2)

    def test_only_masked_layers_rotate_their_window_rows(self):
        masks = self.publish_masks()
        pool = self.make_v4_pool()
        args = dict(
            swa_loc=torch.tensor([5]),
            kv=torch.zeros(1, 512, dtype=torch.bfloat16),
            kv_weight=torch.ones(512, dtype=torch.bfloat16),
            eps=1e-6,
            freqs_cis=torch.ones(8, 32, dtype=torch.complex64),
            positions=torch.tensor([3]),
        )
        module = "sglang.srt.mem_cache.deepseek_v4_memory_pool."
        for layer_id in range(4):
            with (
                patch(module + "store_rotated_window") as rotated,
                patch(module + "fused_k_norm_rope_flashmla") as native,
            ):
                pool.set_swa_key_buffer_radix_fused_norm_rope(layer_id, **args)
            is_masked = layer_id in masks
            self.assertEqual(rotated.call_count, is_masked)
            self.assertEqual(native.call_count, not is_masked)
            if is_masked:
                decoder = rotated.call_args.kwargs["decoder"]
                self.assertTrue(torch.equal(decoder, masks[layer_id].decoder))

    def test_v4_compressor_stores_latents_before_norm_and_rope(self):
        self.publish("mustafar")
        self.check_compressor_store(None, "norm_store_remnant_rows")

    def test_v4_compressor_stores_masked_latents_in_the_trained_basis(self):
        self.publish_masks()
        writer = rotation.RowWriter(torch.eye(512), torch.ones(512))
        kwargs = self.check_compressor_store(writer, "store_rotated_rows")
        self.assertIs(kwargs["encoder"], writer.encoder)
        self.assertIs(kwargs["selection"], writer.selection)
        self.assertEqual(kwargs["keep_count"], 192)

    def check_compressor_store(self, rotation_writer, store_name):
        pool = self.make_v4_pool()
        latents, plan, out_loc = torch.zeros(1, 512), object(), torch.tensor([70])
        freqs = torch.polar(torch.ones(16, 32), torch.rand(16, 32))
        norm = RMSNorm(512)
        compressor = SimpleNamespace(
            ratio=4,
            is_in_indexer=False,
            head_dim=512,
            rotate=False,
            ape=torch.zeros(4, 1024),
            freqs_cis=freqs,
            norm=norm,
            rotation=rotation_writer,
            compute_kv_score=lambda x, batch: x,
            get_state_pool=lambda backend: SimpleNamespace(
                kv_score_buffer=SimpleNamespace(kv_score=torch.zeros(2, 4, 2048))
            ),
        )
        backend = compressor_v2.CompressorBackendMixin()
        backend.token_to_kv_pool = pool
        backend.enable_deepseek_v4_fp4_indexer = True
        backend.forward_metadata = SimpleNamespace(
            c4_compress_metadata=plan,
            core_metadata=SimpleNamespace(c4_out_loc=out_loc),
        )
        batch = SimpleNamespace(forward_mode=ForwardMode.DECODE)
        with (
            patch.object(compressor_v2, "compress_forward", return_value=latents),
            patch.object(compressor_v2, "compress_norm_rope_store") as native_store,
            patch.object(dsv4, store_name) as store,
        ):
            backend.forward_unified(latents, batch, 3, compressor)
        native_store.assert_not_called()
        c4 = pool.layer_mapping[3].compress_kv_pool
        args, kwargs = store.call_args
        self.assertIs(args[0], latents)
        self.assertIs(args[1], plan)
        self.assertIs(args[2], c4.kv_buffer[1])
        self.assertIs(args[3], c4.positions)
        self.assertEqual(c4.positions.shape[0], c4.kv_buffer[1].shape[0] * 64)
        if rotation_writer is None:
            self.assertIs(kwargs["norm_weight"], norm.weight)
        self.assertIs(kwargs["out_loc"], out_loc)
        self.assertTrue(torch.equal(c4.rope[0], torch.view_as_real(freqs).flatten(-2)))
        self.assertIs(c4.rope[1], c4.positions)
        return kwargs

    def test_glm_row_width(self):
        model_config = SimpleNamespace(
            hf_config=SimpleNamespace(), kv_lora_rank=512, qk_rope_head_dim=0
        )
        kvc = SimpleNamespace(
            model_config=model_config,
            kv_cache_dtype=torch.float8_e4m3fn,
            use_mla_backend=True,
            is_draft_worker=False,
            server_args=SimpleNamespace(enable_hisparse=True),
            mambaish_config=SimpleNamespace(full_attention_layer_ids=[1, 3, 5]),
            layer_info=SimpleNamespace(start_layer=0, end_layer=4),
        )
        planner = object.__new__(DefaultPoolConfigurator)
        planner._compute_dsa_indexer_cell_size = lambda **kwargs: 33
        modules = (
            "mem_cache.kv_cache_configurator",
            "model_executor.pool_configurator",
        )
        for module in modules:
            patcher = patch(f"sglang.srt.{module}.is_deepseek_dsa", return_value=True)
            patcher.start()
            self.addCleanup(patcher.stop)
        for kv_cache_format, _, row_bytes in FORMATS:
            self.publish(kv_cache_format)
            self.assertEqual(planner._compute_cell_size(kvc, 2), 2 * row_bytes + 33)
        self.publish_masks({1: 64, 3: 192}, dim=512)
        self.assertEqual(planner._compute_cell_size(kvc, 2), 128 + 256 + 33)

        pool = RemnantDSATokenToKVPool(
            64,
            page_size=64,
            kv_lora_rank=512,
            dtype=torch.float8_e4m3fn,
            qk_rope_head_dim=0,
            layer_num=2,
            device="cpu",
            index_head_dim=128,
            enable_memory_saver=False,
            kv_cache_dim=512,
            row_widths=row_widths([1, 3], 256),
        )
        self.assertEqual([b.shape[-1] for b in pool.kv_buffer], [128, 256])
        self.assertIs(pool.get_key_buffer(1).dtype, torch.float8_e4m3fn)

    def test_glm_reader_is_told_the_rows_are_pruned(self):
        """At 448 survivors a pruned row is as wide as a native one, so its width says nothing."""
        from sglang.srt.layers.attention.dsa_backend import DeepseekSparseAttnBackend

        kv, indices = torch.zeros(4, 1, 512), torch.zeros(1, 64, dtype=torch.int32)
        module = "sglang.kernels.ops.attention.dsa.tilelang_kernel"
        for kv_cache_format, pruned in (("baseline", False), ("mustafar", True)):
            self.publish(kv_cache_format, kv_cache_survivors=448)
            kernel = SimpleNamespace(tilelang_sparse_fwd=Mock())
            with patch.dict("sys.modules", {module: kernel}):
                DeepseekSparseAttnBackend._forward_tilelang(
                    None, torch.zeros(1, 64, 512), kv, 512, indices, 1.0
                )
            call = kernel.tilelang_sparse_fwd.call_args
            self.assertIs(call.kwargs["pruned"], pruned)


if __name__ == "__main__":
    unittest.main()
