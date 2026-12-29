"""Startup checks for ``--kv-cache-format mustafar``.

Author: Winston Cai. Only paths that would misread or bypass a pruned row are rejected.
"""

from typing import Any

from sglang.srt.layers.attention.qsa.config import parse_qsa_profile
from sglang.srt.runtime_context import get_platform

SURVIVORS = range(64, 449, 64)


def validate(args: Any, model_config: Any) -> None:
    """Check the resolved arguments; `args` is the resolving view."""
    problems = []
    if args.kv_cache_survivors not in SURVIVORS:
        problems.append(f"--kv-cache-survivors must be one of {list(SURVIVORS)}")
    if not get_platform().is_sm90:
        problems.append("it needs an SM90 GPU")
    if parse_qsa_profile(model_config.hf_config) is None:
        problems.append("the model has no QSA indexer (Qwen4)")
    elif model_config.head_dim != 256:
        problems.append(f"QSA heads must have 256 values, not {model_config.head_dim}")
    if args.kv_cache_dtype != "fp8_e4m3":
        problems.append("--kv-cache-dtype must be fp8_e4m3")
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
