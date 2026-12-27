"""Startup checks for ``--kv-cache-format mustafar`` and ``attune``.

Author: Winston Cai. Only paths that would misread or bypass a pruned row are rejected.
"""

from typing import Any

from sglang.srt.remnant.rotation import load_masks
from sglang.srt.runtime_context import get_platform

KEEP_COUNTS = range(64, 449, 64)
MODEL_TYPE = "hy_v4_flash"  # Hy4-Flash and Hy4.1-Flash


def mask_profile_problems(args: Any, num_layers: int) -> list[str]:
    """Why the trained rotations cannot serve this model; reads the profile."""
    if args.kv_cache_format != "attune":
        return ["--kv-cache-mask-profile needs --kv-cache-format attune"]
    if args.enable_lora or args.lora_paths:
        return ["LoRA adapters are trained in the basis that the mask profile replaces"]
    if args.kv_cache_mask_profile_sha256 is None:
        return ["--kv-cache-mask-profile needs --kv-cache-mask-profile-sha256"]
    try:
        masks = load_masks(
            args.kv_cache_mask_profile, args.kv_cache_mask_profile_sha256
        )
    except (OSError, ValueError) as error:
        return [str(error)]
    problems = []
    if sorted(masks) != list(range(num_layers)):
        problems.append(
            f"the mask profile covers layers {sorted(masks)}, not all {num_layers}"
        )
    if any(mask.keep_count not in KEEP_COUNTS for mask in masks.values()):
        problems.append(f"the mask profile keeps a count outside {list(KEEP_COUNTS)}")
    return problems


def validate(args: Any, model_config: Any) -> None:
    """Check the resolved arguments; `args` is the resolving view."""
    problems = []
    if args.kv_cache_survivors not in KEEP_COUNTS:
        problems.append(f"--kv-cache-survivors must be one of {list(KEEP_COUNTS)}")
    if not get_platform().is_sm90:
        problems.append("it needs an SM90 GPU")
    if model_config.hf_config.model_type != MODEL_TYPE:
        problems.append(
            f"model type {model_config.hf_config.model_type} is not supported"
        )
    if args.kv_cache_dtype != "bfloat16":
        problems.append("--kv-cache-dtype must be bfloat16")
    if (args.dsa_prefill_backend, args.dsa_decode_backend) != ("flashmla_sparse",) * 2:
        problems.append("both DSA backends must be flashmla_sparse")
    if args.cuda_graph_config.prefill.backend != "disabled":
        problems.append("--cuda-graph-backend-prefill must be disabled")
    if args.speculative_algorithm is not None:
        problems.append("speculative decoding is not supported")
    if args.disaggregation_mode != "null":
        problems.append("disaggregation is not supported")
    if args.dcp_size != 1:
        problems.append("--dcp-size is not supported")
    if args.kv_cache_format == "attune" and args.kv_cache_mask_profile is None:
        problems.append("it needs --kv-cache-mask-profile")
    if args.kv_cache_mask_profile is not None:
        num_layers = model_config.hf_text_config.num_hidden_layers
        problems += mask_profile_problems(args, num_layers)
    problems += [
        f"--{name.replace('_', '-')} is not supported"
        for name in (
            "enable_flexkv",
            "enable_hierarchical_cache",
            "enable_hisparse",
            "enable_kv_cache_sharding",
            "enable_lmcache",
            "enable_megakernel",
            "enable_prefill_cp",
            "enable_unified_cache_external_linker",
            "enable_unified_memory",
        )
        if getattr(args, name)
    ]
    if problems:
        raise ValueError(
            f"--kv-cache-format {args.kv_cache_format}: " + "; ".join(problems)
        )
