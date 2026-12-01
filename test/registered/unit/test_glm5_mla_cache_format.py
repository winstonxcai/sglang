"""CPU-only serving, dispatch, and storage contracts for the three Remnant models.

Author: Winston Cai.
"""

import argparse
import ast
import importlib.util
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
def test_native_default_is_unrestricted(model_dtype):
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
    launcher = ROOT.parents[1] / "scripts/local/test_cache_launcher.py"
    if not launcher.exists():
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
