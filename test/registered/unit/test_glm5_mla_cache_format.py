"""CPU-only serving, dispatch, and storage contracts for the three Remnant models.

Author: Winston Cai.
"""

import argparse
import ast
import importlib.util
import os
import pickle
import runpy
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Optional

import msgspec

import pytest

ROOT = Path(__file__).resolve().parents[3]


def load_cpu_module(name, relative):
    # Both contracts are stdlib-only; avoid importing SGLang's serving package.
    spec = importlib.util.spec_from_file_location(name, ROOT / relative)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


config = load_cpu_module(
    "glm_config_contract", "python/sglang/srt/remnant/glm_config.py"
)
register_cpu_ci = load_cpu_module(
    "glm_ci_contract", "python/sglang/test/ci/ci_register.py"
).register_cpu_ci
register_cpu_ci(est_time=1, suite="base-a-test-cpu")


def args(**changes):
    values = dict(
        kv_cache_format="remnant",
        attention_backend="dsa",
        kv_cache_dtype="fp8_e4m3",
        dsa_prefill_backend="tilelang",
        dsa_decode_backend="tilelang",
    )
    values.update(changes)
    return SimpleNamespace(**values)


MODEL = SimpleNamespace(
    model_type="glm5_next_text",
    kv_lora_rank=512,
    qk_rope_head_dim=0,
    qk_nope_head_dim=256,
    v_head_dim=256,
    index_topk=2048,
    index_kpool=4,
    index_head_dim=128,
    num_hidden_layers=45,
    num_attention_heads=64,
    index_kpool_compress=True,
    index_kpool_always_select_tail=True,
)


@pytest.mark.parametrize("model_dtype", [None, "float16", "float32", "bfloat16"])
def test_baseline_default_is_unrestricted(model_dtype):
    config.validate(
        args(kv_cache_format="baseline"), SimpleNamespace(), model_dtype=model_dtype
    )


def test_raw_fp8_tilelang_is_supported():
    config.validate(args(), SimpleNamespace(text_config=MODEL), model_dtype="bfloat16")
    assert config.ROW_BYTES == 256 + 8 * 8
    assert 11 * (512 + 33) / (11 * (config.ROW_BYTES + 33)) == 545 / 353


@pytest.mark.parametrize("requested_dtype", ["auto", "bfloat16"])
def test_resolved_bfloat16_activations_are_supported(requested_dtype):
    config.validate(args(dtype=requested_dtype), MODEL, model_dtype="torch.bfloat16")


@pytest.mark.parametrize(
    "requested_dtype,model_dtype",
    [
        ("auto", "torch.float16"),
        ("auto", "torch.float32"),
        ("half", "torch.float16"),
        ("float16", "torch.float16"),
        ("float", "torch.float32"),
        ("float32", "torch.float32"),
    ],
)
def test_rejects_resolved_non_bfloat16_activations(requested_dtype, model_dtype):
    with pytest.raises(ValueError, match="model activation dtype must be bfloat16"):
        config.validate(args(dtype=requested_dtype), MODEL, model_dtype=model_dtype)


@pytest.mark.parametrize(
    "name,value",
    [
        ("enable_hisparse", True),
        ("enable_hierarchical_cache", True),
        ("enable_unified_memory", True),
        ("enable_multimodal", True),
        ("enable_prefill_cp", True),
        ("enable_cp_decode_attn_tp", True),
        ("speculative_algorithm", "EAGLE"),
        ("disaggregation_mode", "prefill"),
        ("cpu_offload_gb", 1),
        ("attn_dcp_size", 2),
        ("attn_cp_size", 2),
        ("kv_cache_dtype", "bfloat16"),
        ("device", "cpu"),
        ("dsa_prefill_backend", "flashmla_sparse"),
        ("dsa_decode_backend", "flashmla_kv"),
    ],
)
def test_rejects_unqualified_combinations(name, value):
    with pytest.raises(ValueError, match="unsupported"):
        config.validate(args(**{name: value}), MODEL, model_dtype="bfloat16")


def test_rejects_other_models():
    with pytest.raises(ValueError, match="GLM-5.3"):
        config.validate(
            args(), SimpleNamespace(model_type="deepseek_v4"), model_dtype="bfloat16"
        )


def test_glm_text_only_checkpoint_without_vision_tower():
    config.validate(
        args(),
        SimpleNamespace(text_config=MODEL, vision_config=None),
        model_dtype="bfloat16",
    )


def test_multimodal_checkpoint_requires_text_only_launch():
    multimodal = SimpleNamespace(text_config=MODEL, vision_config=object())
    with pytest.raises(ValueError, match="language-model-only"):
        config.validate(args(), multimodal, model_dtype="bfloat16")
    config.validate(args(language_model_only=True), multimodal, model_dtype="bfloat16")


@pytest.mark.parametrize(
    "name,value",
    [
        ("qk_nope_head_dim", 128),
        ("index_topk", 1024),
        ("index_kpool", 1),
        ("num_hidden_layers", 44),
        ("num_attention_heads", 128),
    ],
)
def test_rejects_unqualified_geometry(name, value):
    fields = vars(MODEL).copy()
    fields[name] = value
    with pytest.raises(ValueError, match="unqualified geometry"):
        config.validate(args(), SimpleNamespace(**fields), model_dtype="bfloat16")


@pytest.mark.parametrize("phase", ["prefill", "decode"])
@pytest.mark.parametrize("backend", ["fa3", "triton", "flashinfer"])
def test_rejects_effective_outer_backend_overrides(phase, backend):
    with pytest.raises(ValueError, match=f"{phase} attention backend must be dsa"):
        config.validate(
            args(**{f"{phase}_attention_backend": backend}),
            MODEL,
            model_dtype="bfloat16",
        )


def test_split_dsa_overrides_take_precedence_over_base_backend():
    config.validate(
        args(
            attention_backend="fa3",
            prefill_attention_backend="dsa",
            decode_attention_backend="dsa",
        ),
        MODEL,
        model_dtype="bfloat16",
    )
    with pytest.raises(ValueError, match="attention backend must be dsa"):
        config.validate(args(attention_backend="fa3"), MODEL, model_dtype="bfloat16")


@pytest.mark.parametrize("fp4", [False, True])
def test_fused_store_frequency_guard_preserves_raw_arguments(fp4):
    import ast

    source = ROOT / "python/sglang/srt/mem_cache/deepseek_v4_memory_pool.py"
    cls = next(
        n
        for n in ast.parse(source.read_text()).body
        if isinstance(n, ast.ClassDef) and n.name == "DeepSeekV4TokenToKVPool"
    )
    method = next(
        n
        for n in cls.body
        if isinstance(n, ast.FunctionDef) and n.name == "set_extra_key_buffer_fused"
    )
    namespace = {}
    exec("from __future__ import annotations\n" + ast.unparse(method), namespace)
    seen = []
    subpool = SimpleNamespace(
        kv_layout=SimpleNamespace(is_fp4=fp4),
        set_key_buffer_fused=lambda *args: seen.append(args),
    )
    pool = SimpleNamespace(layer_mapping={3: (2, 7, subpool)})
    loc, latent, freq = object(), object(), object()
    if fp4:
        namespace[method.name](pool, 3, loc, latent, freq)
        assert seen == [(7, loc, latent, freq)]
    else:
        with pytest.raises(AssertionError, match="fp4 cache"):
            namespace[method.name](pool, 3, loc, latent, freq)
        assert not seen


cache = load_cpu_module("remnant_cache_contract", "python/sglang/srt/remnant/config.py")
cli = load_cpu_module("remnant_arg_utils", "python/sglang/srt/arg_groups/arg_utils.py")
yaml_config = load_cpu_module(
    "remnant_yaml", "python/sglang/srt/utils/server_args_config_parser.py"
)
MODELS = {
    "dsv4": SimpleNamespace(model_type="deepseek_v4", compress_ratios=[4, 0, 4, 128]),
    "dsv41": SimpleNamespace(
        model_type="deepseek_v41",
        compress_ratios=[1, 2, 1, 2],
        kv_source_layer_ids=[0, 1],
    ),
    "glm53": SimpleNamespace(
        model_type="glm5_next_text",
        num_hidden_layers=4,
        full_attention_layer_ids=[0, 2],
    ),
}
ROWS = {
    "dsv4": [136, 200, 264, 328, 392, 456, 520],
    "dsv41": [128, 160, 192, 224, 256, 288, 320],
    "glm53": [128, 192, 256, 320, 384, 448, 512],
}


def production_node(path, kind, name, parent=None):
    nodes = ast.parse((ROOT / "python/sglang/srt" / path).read_text()).body
    if parent:
        nodes = next(
            node.body
            for node in nodes
            if isinstance(node, ast.ClassDef) and node.name == parent
        )
    return next(node for node in nodes if isinstance(node, kind) and node.name == name)


# Use real declarations, registration, worker reduction and rebuild methods.
# Isolate the fields under test from unrelated serving dependencies.
model_fields = production_node("arg_groups/fields/model.py", ast.ClassDef, "Model")
model_fields.body = [
    field
    for field in model_fields.body
    if isinstance(field, ast.AnnAssign)
    and (
        field.target.id.startswith("dsv4_c4_cache_")
        or field.target.id
        in {
            "kv_cache_format",
            "kv_cache_keep_count",
            "kv_cache_layer_keep_counts",
            "kv_cache_mask_profile",
            "kv_cache_mask_profile_sha256",
            "kv_cache_reader",
        }
    )
]
model_fields.keywords.append(ast.keyword(arg="dict", value=ast.Constant(True)))
model_fields.body.append(
    production_node("server_args.py", ast.FunctionDef, "__reduce__", "ServerArgs")
)
worker_module = ModuleType("remnant_worker_contract")
sys.modules[worker_module.__name__] = worker_module
worker_module.__dict__.update(msgspec=msgspec, A=cli.A, Arg=cli.Arg, Optional=Optional)
worker_builder = production_node(
    "server_args.py", ast.FunctionDef, "_rebuild_server_args"
)
exec(
    compile(
        ast.fix_missing_locations(ast.Module([model_fields, worker_builder], [])),
        "<serving declarations>",
        "exec",
    ),
    worker_module.__dict__,
)
Model = worker_module.Model


@pytest.fixture(scope="module")
def parser():
    result = argparse.ArgumentParser(allow_abbrev=False)
    cli.add_cli_args_from_dataclass(result, Model)
    return result


@pytest.mark.parametrize("family", MODELS)
def test_public_defaults_and_yaml(family, parser, tmp_path):
    model = MODELS[family]
    implicit = parser.parse_args([])
    explicit = parser.parse_args(["--kv-cache-format", "baseline"])
    assert implicit == explicit
    assert cache.resolve_cache_profile(explicit, model) is None
    yaml_file = tmp_path / "serve.yaml"
    yaml_file.write_text(
        "kv-cache-format: remnant\nkv-cache-layer-keep-counts:\n  0: 448\n"
    )
    merger = yaml_config.ConfigArgumentMerger(parser)
    yaml_args = parser.parse_args(
        merger.merge_config_with_args(["--config", str(yaml_file)])
    )
    cli_args = parser.parse_args(
        ["--kv-cache-format", "remnant", "--kv-cache-layer-keep-counts", '{"0":448}']
    )
    profile = cache.resolve_cache_profile(cli_args, model)
    assert profile == cache.resolve_cache_profile(yaml_args, model)
    owner = 1 if family == "dsv41" else 2
    assert profile.count_for(0) == 448 and profile.count_for(owner) == 256
    worker = Model(**vars(cli_args))
    worker._remnant_cache_profile = profile
    copy = pickle.loads(pickle.dumps(worker))
    assert cache.profile_of(copy) == profile and copy.kv_cache_format == "remnant"


def test_yaml_duplicate_owners(parser, tmp_path):
    file = tmp_path / "serve.yml"
    file.write_text("kv-cache-layer-keep-counts:\n  0: 64\n  0: 448\n")
    with pytest.raises(ValueError, match="duplicate"):
        yaml_config.ConfigArgumentMerger(parser).merge_config_with_args(
            ["--config", str(file)]
        )


@pytest.mark.parametrize(
    "option,value",
    [
        ("--kv-cache-format", "native"),
        ("--kv-cache-format", "direct"),
        ("--dsv4-c4-cache-format", "remnant"),
        ("--dsv4-c4-cache-keep-count", "64"),
        ("--dsv4-c4-cache-layer-keep-counts", "{}"),
        ("--dsv4-c4-cache-store-implementation", "kernel"),
    ],
)
def test_retired_cli(parser, option, value):
    with pytest.raises(SystemExit):
        parser.parse_args([option, value])


@pytest.mark.parametrize("family", MODELS)
@pytest.mark.parametrize("count", [64, 128, 192, 256, 320, 384, 448])
def test_layer_row_geometry(family, count):
    profile = cache.resolve_cache_profile(
        args(kv_cache_keep_count=count), MODELS[family]
    )
    assert profile.count_for(0) == count
    assert profile.row_bytes(0) == ROWS[family][count // 64 - 1]


@pytest.mark.parametrize(
    "family,owner,expected",
    [
        ("dsv4", 2, 1968),
        ("dsv41", 1, 1536),
        ("glm53", 2, 1920),
    ],
)
def test_mixed_layer_pages(family, owner, expected):
    # Three rows per physical page exposes V4.1's separate 256-byte padding.
    profile = cache.resolve_cache_profile(
        args(kv_cache_layer_keep_counts={0: 64, owner: 448}), MODELS[family]
    )
    assert profile.page_bytes(0, 3) + profile.page_bytes(owner, 3) == expected
    if family == "dsv41":
        assert profile.page_bytes(0, 3) == 512
        assert profile.count_for(2) == 64
        assert profile.count_for(3) == 448


@pytest.mark.parametrize("family,reader", [("dsv4", 1), ("dsv41", 2), ("glm53", 1)])
def test_non_owner_and_runtime_conflicts(family, reader):
    model = MODELS[family]
    with pytest.raises(ValueError, match="does not own"):
        cache.resolve_cache_profile(
            args(kv_cache_layer_keep_counts={reader: 256}), model
        )
    with pytest.raises(ValueError, match="HiCache"):
        cache.resolve_cache_profile(args(enable_hierarchical_cache=True), model)
    assert (
        cache.resolve_cache_profile(
            args(kv_cache_format="baseline", enable_hierarchical_cache=True), model
        )
        is None
    )
    profile = cache.resolve_cache_profile(args(), model)
    cache.validate_remnant_dispatch(args(), profile, is_sm90=True)
    with pytest.raises(ValueError, match="SM90"):
        cache.validate_remnant_dispatch(args(), profile, is_sm90=False)
    if family != "glm53":
        with pytest.raises(ValueError, match="flashmla"):
            cache.validate_remnant_dispatch(
                args(dsv4_attn_backend="trtllm"), profile, is_sm90=True
            )


@pytest.mark.parametrize(
    "options",
    [
        {"kv_cache_keep_count": 0},
        {"kv_cache_keep_count": 65},
        {"kv_cache_keep_count": 512},
        {"kv_cache_layer_keep_counts": '{"0":64,"0":256}'},
        {"kv_cache_layer_keep_counts": {"0": 64, "00": 256}},
        {"kv_cache_layer_keep_counts": {0: 65}},
        {"kv_cache_layer_keep_counts": {-1: 64}},
        {"kv_cache_keep_count": 256, "kv_cache_format": "baseline"},
        {"kv_cache_layer_keep_counts": "{}", "kv_cache_format": "baseline"},
    ],
)
def test_invalid_keep_settings(options):
    with pytest.raises(ValueError):
        cache.resolve_cache_profile(args(**options), MODELS["dsv4"])


def test_glm_inferred_tilelang_and_dtype():
    inputs = args(
        kv_cache_dtype="auto", dsa_prefill_backend=None, dsa_decode_backend=None
    )
    assert config.remnant_defaults(inputs, MODEL) == {
        "kv_cache_dtype": "fp8_e4m3",
        "dsa_prefill_backend": "tilelang",
        "dsa_decode_backend": "tilelang",
    }
    for key, value in [
        ("kv_cache_dtype", "bf16"),
        ("dsa_prefill_backend", "triton"),
        ("dsa_decode_backend", "flashmla_kv"),
    ]:
        with pytest.raises(ValueError):
            config.remnant_defaults(args(**{key: value}), MODEL)


@pytest.mark.parametrize(
    "mode,expected", [("baseline", None), ("remnant", "sm90_remnant")]
)
def test_hopper_global_cache_layout(mode, expected):
    function = production_node(
        "mem_cache/deepseek_v4_memory_pool.py", ast.FunctionDef, "select_dsv4_kv_layout"
    )
    namespace = {
        "get_model": lambda: SimpleNamespace(
            cache_model_family="dsv41", kv_cache_format=mode
        ),
        "get_platform": lambda: SimpleNamespace(is_sm90=True),
        "get_exec": lambda: SimpleNamespace(
            kernel=SimpleNamespace(dsv4_attn_backend="auto")
        ),
        "KVLayout": SimpleNamespace(V4="584-byte FP8/BF16"),
        "envs": SimpleNamespace(
            SGLANG_DSV4_KV_LAYOUT=SimpleNamespace(get=lambda: "v4"),
            SGLANG_DSV4_COMPRESSED_KV_LAYOUT=SimpleNamespace(get=lambda: "auto"),
        ),
    }
    exec("from __future__ import annotations\n" + ast.unparse(function), namespace)
    assert namespace[function.name]() == ("584-byte FP8/BF16", expected)


def test_parent_launchers():
    prepared = os.environ.get("REMNANT_PARENT_LAUNCHER_TEST")
    launcher = Path(prepared) if prepared else ROOT.parents[1] / "scripts/local/test_cache_launcher.py"
    if not prepared and not launcher.exists():
        pytest.skip("launcher belongs to the flash-optimizations parent checkout")
    runpy.run_path(str(launcher))["test_cache_launcher"]()


@pytest.mark.parametrize(
    "mode,ratio,expected",
    [
        ("baseline", 1, 716),
        ("baseline", 2, 358),
        ("remnant", 1, 260),
        ("remnant", 2, 226),
    ],
)
def test_v41_pool_sizing_preserves_upstream_baseline(mode, ratio, expected):
    # Upstream budgets 584 logical bytes per global row on SM90. The owner
    # geometry for Remnant is 128 or 320 plus the unchanged index allocation.
    function = production_node(
        "model_executor/pool_configurator.py",
        ast.FunctionDef,
        "_compressed_bytes_per_full_token",
        "DSV4PoolConfigurator",
    )
    ns = {"get_model": lambda: SimpleNamespace(kv_cache_format=mode)}
    exec("from __future__ import annotations\n" + ast.unparse(function), ns)
    pool = SimpleNamespace(
        kv_bytes=584,
        low_ratio_index_bytes=132,
        _get_paged_kv_bytes_per_token=lambda r: {1: 128, 2: 320}[r],
    )
    assert ns[function.name](pool, ratio) == expected


@pytest.mark.parametrize("family", MODELS)
@pytest.mark.parametrize(
    "field",
    ["attention_backend", "prefill_attention_backend", "decode_attention_backend"],
)
def test_rejects_conflicting_user_backend_before_model_overrides(family, field):
    profile = cache.resolve_cache_profile(args(), MODELS[family])
    with pytest.raises(ValueError, match=field.replace("_", "-")):
        cache.validate_requested_backends(SimpleNamespace(**{field: "triton"}), profile)


@pytest.mark.parametrize(
    "mapping",
    [
        "kv-cache-layer-keep-counts: {0: 64, '00': 448}\n",
        "<<: {kv-cache-layer-keep-counts: {0: 64, 0: 448}}\n",
        "kv-cache-layer-keep-counts: {<<: {0: 64}, 0: 448}\n",
        "kv-cache-layer-keep-counts: {<<: [{0: 64}, {'00': 448}]}\n",
    ],
)
def test_yaml_rejects_hidden_duplicate_owners(parser, tmp_path, mapping):
    file = tmp_path / "serve.yml"
    file.write_text(mapping)
    with pytest.raises(ValueError, match="duplicate Remnant layer ID"):
        yaml_config.ConfigArgumentMerger(parser).merge_config_with_args(
            ["--config", str(file)]
        )


def test_yaml_resolves_distinct_merged_owners(parser, tmp_path):
    file = tmp_path / "serve.yml"
    file.write_text(
        "<<: [{kv-cache-format: remnant}, "
        "{kv-cache-layer-keep-counts: {<<: &defaults {0: 64}, 1: 448}}]\n"
        "kv-cache-keep-count: 128\n"
    )
    merger = yaml_config.ConfigArgumentMerger(parser)
    from_yaml = parser.parse_args(
        merger.merge_config_with_args(
            ["--config", str(file), "--kv-cache-keep-count", "192"]
        )
    )
    from_cli = parser.parse_args(
        [
            "--kv-cache-format", "remnant", "--kv-cache-keep-count", "192",
            "--kv-cache-layer-keep-counts", '{"0":64,"1":448}',
        ]
    )
    model = MODELS["dsv41"]
    assert cache.resolve_cache_profile(from_yaml, model) == cache.resolve_cache_profile(
        from_cli, model
    )
    # An explicit top-level setting replaces the entire inherited mapping.
    file.write_text(
        "<<: {kv-cache-layer-keep-counts: {0: 64, 0: 128}}\n"
        "kv-cache-layer-keep-counts: {1: 448}\n"
    )
    assert parser.parse_args(
        merger.merge_config_with_args(["--config", str(file)])
    ).kv_cache_layer_keep_counts == '{"1": 448}'


@pytest.mark.parametrize(
    "cache_format,has_vision,explicit,disaggregated,text_only,mrope",
    [
        ("remnant", False, False, False, True, False),
        ("remnant", False, True, False, True, False),
        ("remnant", True, True, False, True, False),
        ("remnant", True, False, False, None, None),
        ("baseline", True, False, False, False, True),
        ("baseline", True, False, True, True, True),
    ],
)
def test_glm_model_constructor_selects_vision_and_positions(
    cache_format, has_vision, explicit, disaggregated, text_only, mrope
):
    # Load the real constructor and weight filtering with only the model
    # building blocks replaced. No checkpoint, CUDA, Triton, or TileLang.
    class Module:
        def determine_num_fused_shared_experts(self):
            pass

        def named_parameters(self):
            return ()

    calls = []
    text = SimpleNamespace(
        **vars(MODEL),
        tie_word_embeddings=True,
        rope_scaling={"mrope_section": [16, 24, 24]},
        mhc=False,
        n_routed_experts=0,
    )
    hf = SimpleNamespace(
        text_config=text,
        vision_config=object() if has_vision else None,
        language_only=disaggregated,
        language_model_only=explicit,
    )
    settings = args(kv_cache_format=cache_format, language_model_only=explicit)
    if text_only is None:
        with pytest.raises(ValueError, match="language-model-only"):
            config.validate(settings, hf, model_dtype="bfloat16")
        return
    config.validate(settings, hf, model_dtype="bfloat16")

    def vision_constructor(vision, **kwargs):
        calls.append(("vision", vision))
        return object()

    module = ast.ClassDef(
        name="Glm",
        bases=[ast.Name(id="Module", ctx=ast.Load())],
        keywords=[],
        body=[
            production_node(
                "models/glm5_next.py",
                ast.FunctionDef,
                name,
                "Glm5NextForConditionalGeneration",
            )
            for name in ("__init__", "load_weights")
        ],
        decorator_list=[],
    )
    namespace = dict(
        Module=Module,
        vision_utils=SimpleNamespace(
            update_vit_attn_dummy_heads_config=lambda item: calls.append(("heads", item)),
            pad_vit_attn_dummy_heads=lambda *a: calls.append(("pad", a[1])),
        ),
        get_parallel=lambda: SimpleNamespace(
            pp_group=SimpleNamespace(is_last_rank=True, world_size=1)
        ),
        is_deepseek_dsa=lambda _: True,
        Glm5NextModel=lambda *a, **kw: SimpleNamespace(embed_tokens=object()),
        add_prefix=lambda name, prefix: name,
        LogitsProcessor=lambda _: object(),
        LazyValue=lambda factory: factory,
        get_attn_tp_context=lambda: SimpleNamespace(init_context=lambda *a: None),
        get_mm=lambda: SimpleNamespace(mm_enable_dp_encoder=False),
        Glm5NextVisionModel=vision_constructor,
        FusedMoE=SimpleNamespace(make_expert_params_mapping=lambda **kw: ()),
        DeepseekV2WeightLoaderMixin=SimpleNamespace(post_load_weights=lambda *a, **kw: None),
    )
    exec("from __future__ import annotations\n" + ast.unparse(module), namespace)
    model = namespace["Glm"](hf)
    assert model.language_only is text_only
    assert model.is_mrope_enabled is mrope
    assert (model.visual is None) is text_only
    model.load_weights([("visual.test.weight", object())])
    assert calls == (
        []
        if text_only
        else [("heads", hf), ("vision", hf.vision_config), ("pad", "visual.test.weight")]
    )


def _load_function(relative, name, namespace):
    tree = ast.parse((ROOT / relative).read_text())
    node = next(
        node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == name
    )
    exec("from __future__ import annotations\n" + ast.unparse(node), namespace)
    return namespace[name]


@pytest.mark.parametrize("inner", [1, 2, 33, 66])
def test_glm_bank_probe_observes_both_production_dispatchers(inner):
    from contextlib import contextmanager
    from unittest.mock import patch

    class Tensor:
        device = "cuda"
        dtype = "fp8"

        def __init__(self, *shape):
            self.shape = shape

        def dim(self):
            return len(self.shape)

        def to(self, *args):
            return self

        view = reshape = unsqueeze = to

    torch = SimpleNamespace(
        float8_e4m3fn="fp8",
        float8_e4m3fnuz="fnuz",
        cuda=SimpleNamespace(
            get_device_properties=lambda _: SimpleNamespace(multi_processor_count=132)
        ),
    )

    def partial(*args, **kwargs):
        return lambda *inputs: ("output", "lse")

    def combine(*args, **kwargs):
        return lambda output, lse: output

    baseline = ModuleType("baseline")
    vars(baseline).update(
        torch=torch,
        _is_hip=False,
        _pick_inner_iter=lambda *args: 1,
        sparse_mla_fwd_decode_partial_fp8=partial,
        sparse_mla_fwd_decode_combine=combine,
    )
    remnant = ModuleType("remnant")
    vars(remnant).update(
        torch=torch,
        tilelang_kernel=baseline,
        remnant_partial=partial,
        sparse_mla_fwd_decode_combine=combine,
    )
    root = "python/sglang/kernels/ops/attention/dsa"
    baseline_dispatch = _load_function(
        f"{root}/tilelang_kernel.py", "tilelang_sparse_fwd", vars(baseline)
    )
    remnant_dispatch = _load_function(
        f"{root}/remnant.py", "remnant_attention", vars(remnant)
    )
    observe_dispatch = _load_function(
        "test/registered/attention/unittests/test_glm5_remnant.py",
        "_observe_attention_geometry",
        dict(contextmanager=contextmanager, patch=patch),
    )
    q = Tensor(2, 8, 512)
    indices = Tensor(2, 1, 2112)
    with (
        patch.object(baseline, "_pick_inner_iter", return_value=inner) as pick,
        observe_dispatch(baseline, remnant) as observed,
    ):
        assert baseline_dispatch(q, Tensor(513, 1, 512), indices, 0.0625) == "output"
        assert remnant_dispatch(q, Tensor(513, 256), object(), indices, 0.0625) == "output"
    assert pick.call_count == 2
    expected = dict(heads=8, tile_rows=32, inner_iter=inner, partial_groups=66 // inner)
    assert observed == {"baseline": expected, "remnant": expected}


def test_glm_precompile_covers_all_production_widths(monkeypatch):
    from collections import Counter

    artifacts = load_cpu_module(
        "glm_artifacts_matrix_contract",
        "python/sglang/benchmark/remnant/glm_artifacts.py",
    )
    calls = []

    def kernel(name, args):
        calls.append((name, *args))
        return SimpleNamespace(get_kernel_source=lambda: repr((name, *args)))

    tilelang = ModuleType("sglang.kernels.ops.attention.dsa.tilelang_kernel")
    remnant = ModuleType("sglang.kernels.ops.attention.dsa.remnant")

    def baseline_partial(heads, dim, tail, topk, *, block_I, inner_iter, **kwargs):
        assert (dim, tail, topk) == (512, 0, 2112)
        return kernel("partial", (heads, inner_iter, block_I, None))

    def remnant_partial(heads, topk, *, block_I, inner_iter, keep_count, **kwargs):
        assert topk == 2112
        return kernel("partial", (heads, inner_iter, block_I, keep_count))

    def combine(heads, dim, columns, *, block_I, **kwargs):
        assert dim == 512
        return kernel("combine", (heads, block_I, columns))

    tilelang.sparse_mla_fwd_decode_partial_fp8 = baseline_partial
    tilelang.sparse_mla_fwd_decode_combine = combine
    remnant.remnant_partial = remnant_partial
    monkeypatch.setitem(sys.modules, tilelang.__name__, tilelang)
    monkeypatch.setitem(sys.modules, remnant.__name__, remnant)
    keys, combines = [], []
    for case in artifacts.SM90_GEOMETRIES:
        partials, combination = artifacts.compile_sm90_variant(case)
        keys.extend(artifacts.partial_variant_key(v) for v in partials)
        combines.append(combination)

    expected = {
        (heads, split, 32, width)
        for heads in (8, 16, 32, 64)
        for split in (1, 2, 33, 66)
        for width in (None, 64, 128, 192, 256, 320, 384, 448)
    } | {(8, 17, 64, 256), (16, 17, 64, 256), (16, 9, 128, 256)}
    assert len(keys) == len(expected) == 131
    assert set(keys) == expected
    assert Counter(calls) == Counter(
        [("partial", *item) for item in expected]
        + [("combine", h, 32, 2112 // i) for h in (8, 16, 32, 64) for i in (1, 2, 33, 66)]
        + [("combine", 8, 64, 128), ("combine", 16, 64, 128), ("combine", 16, 128, 256)]
    )
    assert len(combines) == 19


def test_glm_upstream_precompile_hashes_tilelang_only(monkeypatch, tmp_path):
    import hashlib

    upstream = load_cpu_module(
        "glm_upstream_compile_contract", "python/sglang/benchmark/remnant/glm_upstream.py"
    )
    cache = tmp_path / "tilelang"
    cache.mkdir()
    cubin = cache / "kernel.cubin"
    cubin.write_bytes(b"CPU fixture")
    digest = hashlib.sha256(cubin.read_bytes()).hexdigest()

    def bind(receipt):
        for variant in receipt["tilelang"]:
            variant.update(cubin_path=str(cubin), cubin_sha256=digest)

    binder = ModuleType("sglang.benchmark.remnant.glm_artifacts")
    binder.bind_partial_launch_metadata = bind
    monkeypatch.setitem(sys.modules, binder.__name__, binder)
    monkeypatch.delenv("TRITON_CACHE_DIR", raising=False)
    monkeypatch.setenv("TILELANG_CACHE_DIR", str(cache))
    monkeypatch.setenv(upstream.SOURCE_ENV, str(tmp_path / "upstream"))
    monkeypatch.setenv("TILELANG_DEFAULT_TARGET", '{"kind":"cuda","arch":"sm_90a"}')
    monkeypatch.setattr(
        upstream,
        "load_baseline",
        lambda: SimpleNamespace(
            sparse_mla_fwd_decode_partial_fp8=lambda *a, **kw: SimpleNamespace(
                get_kernel_source=lambda: "CPU fixture"
            ),
            sparse_mla_fwd_decode_combine=lambda *a, **kw: None,
        ),
    )
    compiled = upstream.precompile()
    assert compiled["cache_files"] == {str(cubin): digest}
    upstream.verify_compilation(compiled)
    with pytest.raises(RuntimeError, match="source identity"):
        upstream.verify_compilation({**compiled, "source": {}})
    cubin.write_bytes(b"changed")
    with pytest.raises(RuntimeError, match="artifact changed"):
        upstream.verify_compilation(compiled)


def test_flashmla_wrappers_dispatch_to_serving_extension():
    from unittest.mock import Mock, sentinel

    serving_ops = Mock()
    torch = SimpleNamespace(ops=SimpleNamespace(sgl_kernel=serving_ops), uint8="uint8")
    namespace = dict(torch=torch, _flashmla_import_error=None)
    binding = "python/sglang/kernels/aot/python/sgl_kernel/flash_mla.py"
    store_c4 = _load_function(binding, "remnant_store_c4", namespace)
    store_fp4 = _load_function(binding, "remnant_store_fp4", namespace)
    attention = _load_function(binding, "remnant_attention", namespace)

    planes = (sentinel.values, sentinel.bitmap, sentinel.scales)
    store_c4(sentinel.x, sentinel.weight, 1e-6, sentinel.plan, sentinel.ids, True, planes)
    serving_ops.remnant_store_c4.assert_called_once_with(
        sentinel.x, sentinel.weight, 1e-6, sentinel.plan, sentinel.ids, True, *planes
    )
    store_fp4(sentinel.x, sentinel.ids, sentinel.pages, 32, 64)
    serving_ops.remnant_store_fp4.assert_called_once_with(
        sentinel.x, sentinel.ids, sentinel.pages, 32, 64, None
    )
    swa, extra = Mock(), Mock()
    attention(sentinel.q, swa, sentinel.ids, None, sentinel.ids, None, extra,
              None, None, None, None, None, 0.125, 64)
    serving_ops.remnant_attention.assert_called_once_with(
        sentinel.q, swa.view.return_value, sentinel.ids, None, sentinel.ids, None,
        extra.view.return_value, None, None, None, None, None, 0.125, 64
    )


@pytest.mark.parametrize(
    "missing",
    [
        None,
        ("remnant_store_c4", "CUDA"),
        ("remnant_store_fp4", "CUDA"),
        ("remnant_attention", "CUDA"),
        ("remnant_attention", "Meta"),
    ],
)
def test_flashmla_kernel_verification(missing):
    required = {
        ("sgl_kernel::remnant_store_c4", "CUDA"),
        ("sgl_kernel::remnant_store_fp4", "CUDA"),
        ("sgl_kernel::remnant_attention", "CUDA"),
        ("sgl_kernel::remnant_attention", "Meta"),
    }
    available = required.copy()
    if missing:
        name, key = missing
        available.remove((f"sgl_kernel::{name}", key))
    seen = []

    def has_kernel(name, key):
        seen.append((name, key))
        return (name, key) in available

    schemas = SimpleNamespace(remnant_store_c4=1, remnant_store_fp4=1, remnant_attention=1)
    torch = SimpleNamespace(
        ops=SimpleNamespace(sgl_kernel=schemas),
        _C=SimpleNamespace(_dispatch_has_kernel_for_dispatch_key=has_kernel),
    )
    verify = _load_function(
        "python/sglang/kernels/aot/python/sgl_kernel/flash_mla.py",
        "verify_remnant_kernels",
        dict(torch=torch, _flashmla_import_error=None),
    )
    if missing:
        with pytest.raises(RuntimeError, match=f"sgl_kernel::{name} is missing its {key} kernel"):
            verify()
    else:
        verify()
        assert set(seen) == required
        del schemas.remnant_attention
        with pytest.raises(RuntimeError, match="missing sgl_kernel::remnant_attention"):
            verify()
