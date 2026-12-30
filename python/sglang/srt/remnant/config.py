"""Startup checks for ``--kv-cache-format mustafar`` and ``attune``.

Author: Winston Cai. Only paths that would misread or bypass a pruned row are rejected.
"""

from typing import Any

from sglang.srt.environ import envs
from sglang.srt.layers.attention.dsv4.sparse_prefill_utils import (
    use_dsv4_q8kv8_sparse_prefill,
)
from sglang.srt.remnant.rotation import (
    layer_survivors,
    load_masks,
    mask_owners,
    rotated_dim,
)
from sglang.srt.runtime_context import get_platform

KEEP_COUNTS = range(64, 449, 64)
MODEL_TYPES = ("deepseek_v4", "deepseek_v41", "glm5_next_text")


def mask_profile_problems(args: Any, config: Any) -> list[str]:
    """Why the trained rotations cannot serve this model; reads the profile."""
    if args.kv_cache_format != "attune":
        return ["--kv-cache-mask-profile needs --kv-cache-format attune"]
    if config.model_type not in MODEL_TYPES:
        return []  # `validate` refuses the model
    if args.enable_lora or args.lora_paths:
        return ["LoRA adapters are trained in the basis that the mask profile replaces"]
    if args.kv_cache_mask_profile_sha256 is None:
        return ["--kv-cache-mask-profile needs --kv-cache-mask-profile-sha256"]
    if envs.SGLANG_DSV4_USE_BF16_KV_QUANT_SOURCE.get():
        return [
            "SGLANG_DSV4_USE_BF16_KV_QUANT_SOURCE bypasses the rotated window store"
        ]
    try:
        masks = load_masks(
            args.kv_cache_mask_profile, args.kv_cache_mask_profile_sha256
        )
    except (OSError, ValueError) as error:
        return [str(error)]
    problems = []
    layers = sorted(set(mask_owners(config).values()))
    if sorted(masks) != layers:
        problems.append(f"the mask profile covers layers {sorted(masks)}, not {layers}")
    dim = rotated_dim(config)
    if any(mask.decoder.shape[0] != dim for mask in masks.values()):
        problems.append(f"the mask profile must rotate {dim} values on this model")
    if any(mask.keep_count not in KEEP_COUNTS for mask in masks.values()):
        problems.append(f"the mask profile keeps a count outside {list(KEEP_COUNTS)}")
    return problems


def layer_survivors_problems(args: Any, config: Any) -> list[str]:
    """Why the per-layer counts cannot be used."""
    name = "--kv-cache-layer-survivors"
    if args.kv_cache_format != "mustafar":
        return [f"{name} needs --kv-cache-format mustafar"]
    if config.model_type not in MODEL_TYPES:
        return []  # `validate` refuses the model
    try:
        counts = layer_survivors(args.kv_cache_layer_survivors)
    except ValueError as error:
        return [f"{name} must be LAYER=COUNT pairs, such as 2=192,20=320: {error}"]
    problems = []
    layers = sorted(set(mask_owners(config).values()))
    if not counts.keys() <= set(layers):
        problems.append(f"{name} may only name layers that own pruned rows: {layers}")
    if any(count not in KEEP_COUNTS for count in counts.values()):
        problems.append(f"{name} counts must be among {list(KEEP_COUNTS)}")
    return problems


def validate(args: Any, model_config: Any) -> None:
    """Check the resolved arguments; `args` is the resolving view."""
    config = model_config.hf_config
    config = getattr(config, "text_config", None) or config
    problems = []
    if args.kv_cache_survivors not in KEEP_COUNTS:
        problems.append(f"--kv-cache-survivors must be one of {list(KEEP_COUNTS)}")
    if not get_platform().is_sm90:
        problems.append("it needs an SM90 GPU")
    if args.speculative_algorithm is not None:
        problems.append("speculative decoding is not supported")
    if args.disaggregation_mode != "null":
        problems.append("disaggregation is not supported")
    if args.dcp_size != 1:
        problems.append("--dcp-size is not supported")
    flags = [
        "enable_hierarchical_cache",
        "enable_hisparse",
        "enable_prefill_cp",
        "enable_unified_memory",
    ]
    if config.model_type in ("deepseek_v4", "deepseek_v41"):
        flags += [
            "enable_encoder_swa_bounded_replay",
            "enable_decoder_swa_bounded_replay",
        ]
        if args.dsv4_attn_backend not in ("auto", "flashmla"):
            problems.append("--dsv4-attn-backend must be flashmla")
        if use_dsv4_q8kv8_sparse_prefill(args.dsv4_prefill_backend):
            problems.append("the Q8KV8 prefill kernel is not supported")
        if config.model_type == "deepseek_v4":
            flags.append("enable_unified_cache_external_linker")
    elif config.model_type == "glm5_next_text":
        if args.kv_cache_dtype != "fp8_e4m3":
            problems.append("--kv-cache-dtype must be fp8_e4m3")
        if (args.dsa_prefill_backend, args.dsa_decode_backend) != ("tilelang",) * 2:
            problems.append("both DSA backends must be tilelang")
    else:
        problems.append(f"model type {config.model_type} is not supported")
    if args.kv_cache_layer_survivors is not None:
        problems += layer_survivors_problems(args, config)
    if args.kv_cache_format == "attune" and args.kv_cache_mask_profile is None:
        problems.append("it needs --kv-cache-mask-profile")
    if args.kv_cache_mask_profile is not None:
        problems += mask_profile_problems(args, config)
    problems += [
        f"--{name.replace('_', '-')} is not supported"
        for name in flags
        if getattr(args, name)
    ]
    if problems:
        raise ValueError(
            f"--kv-cache-format {args.kv_cache_format}: " + "; ".join(problems)
        )
