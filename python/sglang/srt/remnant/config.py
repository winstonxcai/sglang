"""Startup checks for ``--kv-cache-format remnant``.

Author: Winston Cai. Only paths that would misread or bypass a pruned row are rejected.
"""

from typing import Any

from sglang.srt.layers.attention.dsv4.sparse_prefill_utils import (
    use_dsv4_q8kv8_sparse_prefill,
)
from sglang.srt.runtime_context import get_platform

KEEP_COUNTS = range(64, 385, 64)


def validate(args: Any, model_config: Any) -> None:
    """Check the resolved arguments; `args` is the resolving view."""
    config = model_config.hf_config
    config = getattr(config, "text_config", None) or config
    problems = []
    if args.kv_cache_keep_count not in KEEP_COUNTS:
        problems.append(f"--kv-cache-keep-count must be one of {list(KEEP_COUNTS)}")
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
    elif config.model_type == "glm5_next_text":
        if args.kv_cache_dtype != "fp8_e4m3":
            problems.append("--kv-cache-dtype must be fp8_e4m3")
        if (args.dsa_prefill_backend, args.dsa_decode_backend) != ("tilelang",) * 2:
            problems.append("both DSA backends must be tilelang")
    else:
        problems.append(f"model type {config.model_type} is not supported")
    problems += [
        f"--{name.replace('_', '-')} is not supported"
        for name in flags
        if getattr(args, name)
    ]
    if problems:
        raise ValueError("--kv-cache-format remnant: " + "; ".join(problems))
