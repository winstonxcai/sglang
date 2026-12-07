"""Rotation-mask profile: the trained per-layer D, E, score bias and keep count.

Author: Winston Cai.

One profile serves one model for the whole life of a server process. Its hash
belongs in the cache identity, because rows written under one D cannot be read
under another.
"""

import functools
import hashlib
import io
from pathlib import Path

import msgspec
import torch

from . import config

FORMAT = "remnant-rotation-mask-v1"
ORTHOGONALITY_TOLERANCE = 1.0e-3


class LayerMask(msgspec.Struct, frozen=True, kw_only=True):
    keep_count: int
    encoder: torch.Tensor  # E, [448, 448], write side
    decoder: torch.Tensor  # D, [448, 448], orthogonal, folded into projections
    bias: torch.Tensor  # [512], added to log|f| before selection


class MaskProfile(msgspec.Struct, frozen=True, kw_only=True):
    sha256: str
    layers: dict[int, LayerMask]

    def keep_counts(self) -> dict[int, int]:
        return {layer: mask.keep_count for layer, mask in self.layers.items()}


def _layer(layer: int, record: dict) -> LayerMask:
    if set(record) != {"keep_count", "encoder", "decoder", "bias"}:
        raise ValueError(f"mask profile layer {layer} has fields {sorted(record)}")
    keep_count = config.validate_keep_count(record["keep_count"])
    square = (config.NOPE_DIM, config.NOPE_DIM)
    shapes = {"encoder": square, "decoder": square, "bias": (config.HEAD_DIM,)}
    tensors = {}
    for name, shape in shapes.items():
        value = record[name]
        if not isinstance(value, torch.Tensor) or value.dtype != torch.float32:
            raise ValueError(f"mask profile layer {layer} {name} must be FP32")
        if tuple(value.shape) != shape:
            raise ValueError(
                f"mask profile layer {layer} {name} has shape {tuple(value.shape)}, "
                f"expected {shape}"
            )
        if not bool(torch.isfinite(value).all()):
            raise ValueError(f"mask profile layer {layer} {name} is not finite")
        tensors[name] = value
    decoder = tensors["decoder"].double()
    error = (decoder.T @ decoder - torch.eye(config.NOPE_DIM, dtype=torch.float64))
    if float(error.abs().max()) > ORTHOGONALITY_TOLERANCE:
        raise ValueError(f"mask profile layer {layer} decoder is not orthogonal")
    return LayerMask(keep_count=keep_count, **tensors)


def build_mask_profile(payload: dict, sha256: str) -> MaskProfile:
    if not isinstance(payload, dict) or payload.get("format") != FORMAT:
        raise ValueError(f"mask profile format must be {FORMAT}")
    layers = payload.get("layers")
    if not isinstance(layers, dict) or not layers:
        raise ValueError("mask profile has no layers")
    result = {}
    for layer, record in layers.items():
        if type(layer) is not int or layer < 0:
            raise ValueError(f"invalid mask profile layer ID {layer!r}")
        result[layer] = _layer(layer, record)
    return MaskProfile(sha256=sha256, layers=dict(sorted(result.items())))


def load_mask_profile(path: str, expected_sha256: str | None = None) -> MaskProfile:
    data = Path(path).read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    if expected_sha256 is not None and digest != expected_sha256:
        raise ValueError(
            f"mask profile hash is {digest}, expected {expected_sha256}"
        )
    payload = torch.load(io.BytesIO(data), map_location="cpu", weights_only=True)
    return build_mask_profile(payload, digest)


@functools.lru_cache(maxsize=1)
def serving_mask_profile(path: str, sha256: str) -> MaskProfile:
    """The one profile of this server process, read from disk once."""
    return load_mask_profile(path, sha256)


def serving_layer_masks() -> dict[int, LayerMask]:
    """This server's rotation masks by absolute layer; empty without a mask profile."""
    from sglang.srt.runtime_context import get_model

    profile = get_model().remnant_profile
    if profile is None or profile.mask_profile is None:
        return {}
    path, sha256 = profile.mask_profile
    return serving_mask_profile(path, sha256).layers
