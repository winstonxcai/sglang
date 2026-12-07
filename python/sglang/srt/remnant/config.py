"""Startup cache profiles and storage geometry for Remnant.

Author: Winston Cai.
"""

import json
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

CACHE_FORMATS = ("baseline", "remnant")
# reference is FlashMLA's remnant_attention; tensor is the tensor-core reader.
CACHE_READERS = ("reference", "tensor")


def model_family_of(args: Any) -> str:
    """Read the resolved family carried with ServerArgs into child workers."""
    return getattr(args, "_kv_cache_model_family", "unknown")


def resolve_model_family(config: Any) -> str:
    text = getattr(config, "text_config", config)
    model_type = getattr(text, "model_type", None)
    if model_type == "glm5_next_text":
        return "glm53"
    if model_type == "deepseek_v41":
        return "dsv41"
    if model_type == "deepseek_v4" or "DeepseekV4ForCausalLM" in (
        getattr(text, "architectures", None) or ()
    ):
        return "dsv4"
    return "unknown"


def validate_cache_format(value: str) -> None:
    if value not in CACHE_FORMATS:
        raise ValueError(f"kv_cache_format must be baseline or remnant, got {value!r}")


# --- compressed-latent geometry (fixed by DeepSeek-V4) ----------------------
HEAD_DIM = 512  # full compressed-latent dimension
ROPE_DIM = 64  # rotary tail dims
NOPE_DIM = HEAD_DIM - ROPE_DIM  # 448
TILE_SIZE = 64  # stock FP8 store scale tile
BITMAP_WORDS = HEAD_DIM // 64  # 8  (uint64 words per packed row)
# Default C4 geometry. Each layer can select its own value-plane width.
PACKED_KEPT_VALUES = HEAD_DIM // 2
PACKED_VALUE_BYTES = PACKED_KEPT_VALUES  # raw FP8 E4M3 codes
PACKED_BITMAP_BYTES = BITMAP_WORDS * 8
PACKED_SCALE_BYTES = HEAD_DIM // TILE_SIZE
PACKED_RECORD_BYTES = (
    PACKED_VALUE_BYTES + PACKED_BITMAP_BYTES + PACKED_SCALE_BYTES
)  # 328 B
BASELINE_RECORD_BYTES = 584
FP8_E4M3_MAX = 448.0

VALID_KEEP_COUNTS = (64, 128, 192, 256, 320, 384, 448)


def validate_keep_count(value: int) -> int:
    if type(value) is not int or value not in VALID_KEEP_COUNTS:
        raise ValueError(
            f"Packed keep count must be one of {VALID_KEEP_COUNTS}, got {value!r}"
        )
    return value


def parse_layer_keep_counts(
    value: str | Mapping[str | int, int] | None,
) -> tuple[tuple[int, int], ...]:
    """Normalize JSON/model-layer overrides without silently accepting duplicate IDs."""
    if value is None:
        return ()
    if isinstance(value, str):

        def pairs(items):
            result = {}
            for key, item in items:
                if key in result:
                    raise ValueError(f"duplicate Packed layer ID {key!r}")
                result[key] = item
            return result

        try:
            value = json.loads(value, object_pairs_hook=pairs)
        except json.JSONDecodeError as exc:
            raise ValueError(f"invalid Packed layer-count JSON: {exc}") from exc
    if not isinstance(value, Mapping):
        raise ValueError(
            "Packed layer counts must be a JSON object keyed by model layer ID"
        )
    result = {}
    for key, count in value.items():
        if type(key) is int:
            layer = key
        elif isinstance(key, str) and key.isascii() and key.isdigit():
            layer = int(key)
        else:
            raise ValueError(f"invalid Packed model layer ID {key!r}")
        if layer < 0 or layer in result:
            raise ValueError(f"invalid or duplicate Packed model layer ID {key!r}")
        result[layer] = validate_keep_count(count)
    return tuple(sorted(result.items()))


@dataclass(frozen=True)
class CacheProfile:
    """Absolute layer index to its storage owner (-1 for an unaffected layer)."""

    family: str
    owners: tuple[int, ...]
    counts: tuple[int, ...]
    # (path, sha256) of the rotation-mask profile every row is written under.
    mask_profile: tuple[str, str] | None = None

    def count_for(self, layer_id: int) -> int:
        if not 0 <= layer_id < len(self.owners) or self.owners[layer_id] < 0:
            raise ValueError(f"Layer {layer_id} has no Remnant cache in {self.family}")
        return self.counts[self.owners[layer_id]]

    def row_bytes(self, layer_id: int) -> int:
        count = self.count_for(layer_id)
        if self.family == "dsv41":
            return count // 2 + 64 + 32
        return count + 64 + (8 if self.family == "dsv4" else 0)

    def page_bytes(self, layer_id: int, page_size: int) -> int:
        if page_size <= 0:
            raise ValueError(f"Invalid Remnant page size {page_size}")
        size = self.row_bytes(layer_id) * page_size
        return (size + 255) // 256 * 256 if self.family == "dsv41" else size


def validate_requested_backends(args: Any, profile: CacheProfile) -> None:
    expected = "dsa" if profile.family == "glm53" else "dsv4"
    for name in (
        "attention_backend",
        "prefill_attention_backend",
        "decode_attention_backend",
    ):
        selected = getattr(args, name, None)
        if selected not in (None, expected):
            flag = name.replace("_", "-")
            raise ValueError(
                f"Remnant on {profile.family} requires --{flag} {expected}, got {selected!r}"
            )


def validate_remnant_dispatch(
    args: Any, profile: CacheProfile, *, is_sm90: bool
) -> None:
    """Validate the available kernel before allocating any cache pages."""
    if not is_sm90:
        raise ValueError("Remnant requires H100/SM90 kernels")
    if profile.family in ("dsv4", "dsv41"):
        if getattr(args, "dsv4_attn_backend", "auto") not in ("auto", "flashmla"):
            raise ValueError("DeepSeek Remnant requires --dsv4-attn-backend flashmla")
        if (
            resolve_dsv4_prefill_backend(getattr(args, "dsv4_prefill_backend", "auto"))
            != "flashmla_sparse"
        ):
            raise ValueError("DeepSeek Remnant requires FlashMLA BF16 sparse prefill")


def profile_of(args: Any) -> CacheProfile | None:
    return getattr(args, "_remnant_cache_profile", None)


def _mask_profile_conflicts(args: Any) -> list[str]:
    """Serving modes that move rows between processes or are untested with a mask profile."""
    conflicts = []
    if getattr(args, "disaggregation_mode", "null") not in (None, "null"):
        conflicts.append("--disaggregation-mode")
    if getattr(args, "disaggregation_decode_enable_offload_kvcache", False):
        conflicts.append("--disaggregation-decode-enable-offload-kvcache")
    if getattr(args, "enable_prefill_cp", False):
        conflicts.append("--enable-prefill-cp")
    if getattr(args, "speculative_algorithm", None) is not None:
        conflicts.append("--speculative-algorithm")
    return conflicts


def _validate_mask_options(args: Any, mode: str, keep_options: bool) -> None:
    path = getattr(args, "kv_cache_mask_profile", None)
    digest = getattr(args, "kv_cache_mask_profile_sha256", None)
    reader = getattr(args, "kv_cache_reader", "reference")
    if reader not in CACHE_READERS:
        raise ValueError(f"kv_cache_reader must be one of {CACHE_READERS}")
    if mode == "baseline" and (path is not None or reader != "reference"):
        raise ValueError(
            "Mask-profile and reader options require --kv-cache-format remnant"
        )
    if (path is None) != (digest is None):
        raise ValueError(
            "--kv-cache-mask-profile and --kv-cache-mask-profile-sha256 go together"
        )
    if path is None:
        return
    if keep_options:
        raise ValueError(
            "A mask profile carries each layer's keep count; drop the keep-count options"
        )
    conflicts = _mask_profile_conflicts(args)
    if conflicts:
        raise ValueError(
            "--kv-cache-mask-profile does not support " + ", ".join(conflicts)
        )


def validate_serving_options(args: Any) -> None:
    mode = getattr(args, "kv_cache_format", "baseline")
    validate_cache_format(mode)
    count = getattr(args, "kv_cache_keep_count", None)
    overrides = getattr(args, "kv_cache_layer_keep_counts", None)
    if mode == "baseline" and (count is not None or overrides is not None):
        raise ValueError("Keep-count options require --kv-cache-format remnant")
    if count is not None:
        validate_keep_count(count)
    parse_layer_keep_counts(overrides)
    _validate_mask_options(args, mode, count is not None or overrides is not None)
    if mode == "remnant" and getattr(args, "enable_hierarchical_cache", False):
        raise ValueError(
            "Remnant does not support HiCache (--enable-hierarchical-cache)"
        )


def _mask_keep_counts(args: Any, family: str, owners: list[int]) -> dict[int, int]:
    """Keep count of each cache-owning layer, read from the rotation-mask profile."""
    from sglang.srt.remnant.mask_profile import load_mask_profile

    if family != "dsv4":
        raise ValueError("--kv-cache-mask-profile supports DeepSeek V4 only")
    counts = load_mask_profile(
        args.kv_cache_mask_profile, args.kv_cache_mask_profile_sha256
    ).keep_counts()
    expected = [layer for layer, owner in enumerate(owners) if owner == layer]
    if sorted(counts) != expected:
        raise ValueError(
            f"mask profile covers layers {sorted(counts)}, the model's "
            f"compressed layers are {expected}"
        )
    return counts


def resolve_cache_profile(args: Any, hf_config: Any) -> CacheProfile | None:
    validate_serving_options(args)
    if args.kv_cache_format == "baseline":
        return None
    config = getattr(hf_config, "text_config", hf_config)
    family = resolve_model_family(hf_config)
    count = getattr(args, "kv_cache_keep_count", None) or PACKED_KEPT_VALUES
    overrides = dict(
        parse_layer_keep_counts(getattr(args, "kv_cache_layer_keep_counts", None))
    )
    mask_path = getattr(args, "kv_cache_mask_profile", None)
    if getattr(args, "kv_cache_reader", "reference") == "tensor" and family != "dsv4":
        raise ValueError("--kv-cache-reader tensor supports DeepSeek V4 only")
    if family == "glm53":
        owner_ids = set(config.full_attention_layer_ids)
        owners = [i if i in owner_ids else -1 for i in range(config.num_hidden_layers)]
    elif family in ("dsv4", "dsv41"):
        owners = []
        sources = set(getattr(config, "kv_source_layer_ids", ()))
        latest = {}
        for i, ratio in enumerate(config.compress_ratios):
            if family == "dsv4":
                owners.append(i if ratio == 4 else -1)
            elif ratio in (1, 2):
                if i in sources:
                    latest[ratio] = i
                if ratio not in latest:
                    raise ValueError(
                        f"V4.1 layer {i} has no preceding ratio-{ratio} cache owner"
                    )
                owners.append(latest[ratio])
            else:
                owners.append(-1)
    else:
        raise ValueError("--kv-cache-format remnant requires a supported model")
    for layer in overrides:
        if layer >= len(owners) or owners[layer] != layer:
            raise ValueError(f"Layer {layer} does not own a Remnant cache in {family}")
    mask_profile = None
    if mask_path is not None:
        overrides = _mask_keep_counts(args, family, owners)
        mask_profile = (mask_path, args.kv_cache_mask_profile_sha256)
    return CacheProfile(
        family,
        tuple(owners),
        tuple(overrides.get(i, count) for i in range(len(owners))),
        mask_profile,
    )


@dataclass(frozen=True)
class PackedLayerLayout:
    """Immutable geometry for one absolute model layer (not its C4-pool index)."""

    layer_id: int
    keep_count: int = PACKED_KEPT_VALUES

    def __post_init__(self) -> None:
        if type(self.layer_id) is not int or self.layer_id < 0:
            raise ValueError(f"invalid Packed model layer ID {self.layer_id!r}")
        validate_keep_count(self.keep_count)

    @property
    def record_bytes(self) -> int:
        return self.keep_count + PACKED_BITMAP_BYTES + PACKED_SCALE_BYTES


def deepseek_profile_for_layer(
    profile: CacheProfile | None, layer_id: int
) -> CacheProfile | None:
    """Return the DeepSeek profile when this layer reads a Remnant cache."""
    if (
        profile is not None
        and profile.family in ("dsv4", "dsv41")
        and 0 <= layer_id < len(profile.owners)
        and profile.owners[layer_id] >= 0
    ):
        return profile
    return None


def packed_enabled() -> bool:
    """Whether the active model uses the three-plane V4 C4 cache."""
    from sglang.srt.runtime_context import get_model

    profile = get_model().remnant_profile
    return profile is not None and profile.family == "dsv4"


def packed_layouts(
    ratios: Sequence[int], start: int = 0, end: int | None = None
) -> tuple[PackedLayerLayout, ...]:
    from sglang.srt.runtime_context import get_model

    profile = get_model().remnant_profile
    if (
        profile is None
        or profile.family != "dsv4"
        or len(profile.owners) != len(ratios)
    ):
        raise ValueError("C4 pool requires the model's resolved Remnant profile")
    stop = len(ratios) if end is None else end
    return tuple(
        PackedLayerLayout(layer_id, profile.count_for(layer_id))
        for layer_id in range(start, stop)
        if ratios[layer_id] == 4
    )


def resolve_dsv4_prefill_backend(backend: str = "auto") -> str:
    """Resolve CLI/debug precedence once; callers retain the effective policy.

    Author: Winston Cai. Kept free of CUDA/Triton imports for startup checks.
    """
    if backend not in ("auto", "flashmla_sparse", "flashmla_sparse_q8"):
        raise ValueError(f"Unsupported DeepSeek V4 prefill backend: {backend!r}")
    override = os.getenv("SGLANG_DSV4_Q8KV8_PREFILL")
    q8 = (
        override.lower() in {"1", "true", "yes", "on"}
        if override is not None
        else backend == "flashmla_sparse_q8"
    )
    return "flashmla_sparse_q8" if q8 else "flashmla_sparse"


def validate_v41_cache_args(args: Any) -> None:
    """Validate opt-in FP4 independently of V4 C4 dispatch publication."""
    mode = getattr(args, "kv_cache_format", "baseline")
    if mode != "remnant" or model_family_of(args) != "dsv41":
        return
    conflicts = []
    for name in (
        "enable_hierarchical_cache",
        "enable_hisparse",
        "enable_prefill_cp",
        "enable_encoder_swa_bounded_replay",
        "enable_decoder_swa_bounded_replay",
        "disaggregation_decode_enable_offload_kvcache",
    ):
        if getattr(args, name, False):
            conflicts.append(name)
    if getattr(args, "disaggregation_mode", "null") not in (None, "null"):
        conflicts.append("disaggregation_mode")
    if getattr(args, "speculative_algorithm", None) is not None:
        conflicts.append("speculative_algorithm")
    if getattr(args, "cpu_offload_gb", 0) > 0:
        conflicts.append("cpu_offload_gb")
    from sglang.srt.environ import envs

    # The upstream default is v4, even when unset. Only explicit legacy
    # overrides can conflict with the new mode; auto is neutral.
    if any(
        field.is_set() and field.get().lower() != "auto"
        for field in (
            envs.SGLANG_DSV4_KV_LAYOUT,
            envs.SGLANG_DSV4_COMPRESSED_KV_LAYOUT,
        )
    ):
        conflicts.append("legacy SGLANG_DSV4_*KV_LAYOUT settings")
    from sglang.kernels.ops.attention.dsv4.unified_kv_kernels.env_gate import (
        is_unified_kv_triton,
    )

    if is_unified_kv_triton():
        conflicts.append("unified KV storage")
    if conflicts:
        raise ValueError(
            "V4.1 --kv-cache-format "
            + mode
            + " is incompatible with "
            + ", ".join(conflicts)
        )
