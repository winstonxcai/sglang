"""Startup checks for ``--kv-cache-format mustafar`` and ``attune``.

Author: Winston Cai. Only paths that would misread or bypass a pruned row are rejected.
"""

from typing import Any

from sglang.srt.configs.inkling2 import INKLING2_ARCHS
from sglang.srt.layers.attention.qsa.config import parse_qsa_profile
from sglang.srt.remnant.inkling2 import mask_shape
from sglang.srt.remnant.means import load_means
from sglang.srt.remnant.qwen4 import mean_shape
from sglang.srt.remnant.rotation import load_masks
from sglang.srt.runtime_context import get_platform

SURVIVORS = range(64, 449, 64)


def _qwen4_problems(args: Any, model_config: Any) -> list[str]:
    problems = []
    if parse_qsa_profile(model_config.hf_config) is None:
        problems.append("the model has no QSA indexer (Qwen4) and is not Inkling 2")
    elif model_config.head_dim != 256:
        problems.append(f"QSA heads must have 256 values, not {model_config.head_dim}")
    if args.kv_cache_dtype != "fp8_e4m3":
        problems.append("--kv-cache-dtype must be fp8_e4m3")
    if args.kv_cache_format == "attune":
        problems.append("only Inkling 2 is supported")
    if args.kv_cache_mean_profile is not None:
        problems += _mean_profile_problems(args, model_config)
    return problems


def _mean_profile_problems(args: Any, model_config: Any) -> list[str]:
    """Why the fixed means cannot serve this model; reads the profile."""
    if args.kv_cache_format != "mustafar":
        return ["--kv-cache-mean-profile needs --kv-cache-format mustafar"]
    if args.kv_cache_mean_profile_sha256 is None:
        return ["--kv-cache-mean-profile needs --kv-cache-mean-profile-sha256"]
    if args.tp_size != 1:
        return ["--kv-cache-mean-profile needs --tp-size 1"]
    try:
        load_means(
            args.kv_cache_mean_profile,
            args.kv_cache_mean_profile_sha256,
            mean_shape(model_config),
        )
    except (OSError, ValueError) as error:
        return [str(error)]
    return []


def _inkling2_problems(args: Any, model_config: Any) -> list[str]:
    problems = []
    if model_config.head_dim != 128:
        problems.append(f"heads must have 128 values, not {model_config.head_dim}")
    if not model_config.is_hybrid_swa:
        problems.append("the sliding-window layers need their own pool")
    # The window layers keep native's cache, which this format shares its kernels with.
    if args.kv_cache_dtype != "mxfp8":
        problems.append("--kv-cache-dtype must be mxfp8")
    if args.kv_cache_format == "attune" and args.kv_cache_mask_profile is None:
        problems.append("it needs --kv-cache-mask-profile")
    if args.kv_cache_mask_profile is not None:
        problems += _mask_profile_problems(args, model_config)
    if args.kv_cache_mean_profile is not None:
        problems.append("--kv-cache-mean-profile supports only Qwen4")
    return problems


def _mask_profile_problems(args: Any, model_config: Any) -> list[str]:
    """Why the trained rotations cannot serve this model; reads the profile."""
    if args.kv_cache_format != "attune":
        return ["--kv-cache-mask-profile needs --kv-cache-format attune"]
    if args.kv_cache_mask_profile_sha256 is None:
        return ["--kv-cache-mask-profile needs --kv-cache-mask-profile-sha256"]
    try:
        masks = load_masks(
            args.kv_cache_mask_profile,
            args.kv_cache_mask_profile_sha256,
            mask_shape(model_config.get_total_num_kv_heads()),
        )
    except (OSError, ValueError) as error:
        return [str(error)]
    problems = []
    layers = sorted(model_config.full_attention_layer_ids or ())
    if sorted(masks) != layers:
        problems.append(
            f"the mask profile covers cache layers {sorted(masks)}, not {layers}"
        )
    if any(mask.keep_count not in SURVIVORS for mask in masks.values()):
        problems.append(f"the mask profile keeps a count outside {list(SURVIVORS)}")
    return problems


def validate(args: Any, model_config: Any) -> None:
    """Check the resolved arguments; `args` is the resolving view."""
    problems = []
    if args.kv_cache_survivors not in SURVIVORS:
        problems.append(f"--kv-cache-survivors must be one of {list(SURVIVORS)}")
    if not get_platform().is_sm90:
        problems.append("it needs an SM90 GPU")
    architectures = getattr(model_config.hf_config, "architectures", None) or ()
    if any(arch in INKLING2_ARCHS for arch in architectures):
        problems += _inkling2_problems(args, model_config)
    else:
        problems += _qwen4_problems(args, model_config)
    if args.speculative_algorithm is not None:
        problems.append("speculative decoding is not supported")
    if args.disaggregation_mode != "null":
        problems.append("disaggregation is not supported")
    if args.dcp_size != 1:
        problems.append("--dcp-size is not supported")
    problems += [
        f"--{name.replace('_', '-')} is not supported"
        for name in (
            "enable_flexkv",
            "enable_hierarchical_cache",
            "enable_hisparse",
            "enable_kv_cache_sharding",
            "enable_lmcache",
            "enable_nvidia_megakernel",
            "enable_prefill_cp",
            "enable_unified_cache_external_linker",
            "enable_unified_memory",
            "prefill_only_disable_kv_cache",
        )
        if getattr(args, name)
    ]
    if problems:
        raise ValueError(
            f"--kv-cache-format {args.kv_cache_format}: " + "; ".join(problems)
        )
