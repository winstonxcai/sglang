"""Startup checks for ``--kv-cache-format mustafar`` and ``attune``.

Author: Winston Cai. Only paths that would misread or bypass a pruned row are rejected.
"""

from typing import Any, Sequence

from sglang.srt.configs.inkling2 import INKLING2_ARCHS
from sglang.srt.layers.attention.qsa.config import parse_qsa_profile
from sglang.srt.remnant import inkling2, qwen4
from sglang.srt.remnant.rotation import load_masks
from sglang.srt.remnant.survivors import SURVIVORS, parse_layer_survivors
from sglang.srt.runtime_context import get_platform


def _qwen4_problems(args: Any, model_config: Any) -> list[str]:
    problems = []
    if parse_qsa_profile(model_config.hf_config) is None:
        problems.append("the model has no QSA indexer (Qwen4) and is not Inkling 2")
    elif model_config.head_dim != 256:
        problems.append(f"QSA heads must have 256 values, not {model_config.head_dim}")
    if args.kv_cache_dtype != "fp8_e4m3":
        problems.append("--kv-cache-dtype must be fp8_e4m3")
    if not problems:
        layers = model_config.hf_text_config.full_attention_layer_ids
        problems += _mask_profile_problems(
            args, qwen4.mask_shape(model_config.get_total_num_kv_heads()), layers
        )
        problems += _layer_survivors_problems(args, layers)
    return problems


def _inkling2_problems(args: Any, model_config: Any) -> list[str]:
    problems = []
    if model_config.head_dim != 128:
        problems.append(f"heads must have 128 values, not {model_config.head_dim}")
    if not model_config.is_hybrid_swa:
        problems.append("the sliding-window layers need their own pool")
    # The window layers keep native's cache, which this format shares its kernels with.
    if args.kv_cache_dtype != "mxfp8":
        problems.append("--kv-cache-dtype must be mxfp8")
    layers = model_config.full_attention_layer_ids or ()
    problems += _mask_profile_problems(
        args, inkling2.mask_shape(model_config.get_total_num_kv_heads()), layers
    )
    return problems + _layer_survivors_problems(args, layers)


def _layer_survivors_problems(args: Any, layers: Sequence[int]) -> list[str]:
    """Why the global budget does not fit; it must name every pruned layer and no other."""
    if args.kv_cache_layer_survivors is None:
        return []
    if args.kv_cache_format != "mustafar":
        return ["--kv-cache-layer-survivors needs --kv-cache-format mustafar"]
    try:
        counts = parse_layer_survivors(args.kv_cache_layer_survivors)
    except ValueError as error:
        return [str(error)]
    if list(counts) != sorted(layers):
        return [
            f"--kv-cache-layer-survivors names cache layers {list(counts)}, "
            f"not {sorted(layers)}"
        ]
    return []


def _mask_profile_problems(
    args: Any, shape: tuple[int, int, int], layers: Sequence[int]
) -> list[str]:
    """Why the trained rotations cannot serve this model; reads the profile."""
    if args.kv_cache_mask_profile is None:
        if args.kv_cache_format == "attune":
            return ["it needs --kv-cache-mask-profile"]
        return []
    if args.kv_cache_format != "attune":
        return ["--kv-cache-mask-profile needs --kv-cache-format attune"]
    if args.kv_cache_mask_profile_sha256 is None:
        return ["--kv-cache-mask-profile needs --kv-cache-mask-profile-sha256"]
    try:
        masks = load_masks(
            args.kv_cache_mask_profile, args.kv_cache_mask_profile_sha256, shape
        )
    except (OSError, ValueError) as error:
        return [str(error)]
    problems = []
    if sorted(masks) != sorted(layers):
        problems.append(
            f"the mask profile covers cache layers {sorted(masks)}, not {sorted(layers)}"
        )
    counts = {mask.keep_count for mask in masks.values()}
    if not counts <= set(SURVIVORS):
        problems.append(f"the mask profile keeps a count outside {list(SURVIVORS)}")
    return problems


def _hicache_problems(args: Any) -> list[str]:
    """Host memory holds the pruned rows as they are, in the one layout that is tested."""
    problems = []
    if args.hicache_storage_backend is not None:
        problems.append("--hicache-storage-backend is not supported")
    if args.hicache_mem_layout != "page_first":
        problems.append("--hicache-mem-layout must be page_first")
    if args.hicache_io_backend != "kernel":
        problems.append("--hicache-io-backend must be kernel")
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
    if args.enable_hierarchical_cache:
        problems += _hicache_problems(args)
    problems += [
        f"--{name.replace('_', '-')} is not supported"
        for name in (
            "enable_flexkv",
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
