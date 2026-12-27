"""Trained rotations of cache rows, for ``--kv-cache-mask-profile``.

E encodes a vector when it is written, and D is orthogonal with ``vector ~ D @ stored``.

Author: Winston Cai.
"""

import functools
import hashlib
import io
from pathlib import Path
from typing import NamedTuple

import torch

from sglang.srt.runtime_context import get_model

FORMAT = "remnant-rotation-mask-v1"  # written by run-barry's training/methods/rotation


class LayerMask(NamedTuple):
    """One cache layer's rotations. `...` is the model's own, for example one per KV head."""

    keep_count: int  # of 512
    encoder: torch.Tensor  # E [..., dim, dim]
    decoder: torch.Tensor  # D [..., dim, dim], orthogonal
    bias: torch.Tensor  # [..., dim], added to log|feature| before the largest are kept


@functools.lru_cache(maxsize=1)
def load_masks(path: str, sha256: str, shape: tuple[int, ...]) -> dict[int, LayerMask]:
    """The profile's masks by cache layer, on the CPU, with `bias` of `shape`.

    Raises ValueError if the profile is not usable.
    """
    data = Path(path).read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    if digest != sha256:
        raise ValueError(f"mask profile hash is {digest}, expected {sha256}")
    profile = torch.load(io.BytesIO(data), map_location="cpu", weights_only=True)
    if profile.get("format") != FORMAT:
        raise ValueError(f"mask profile format must be {FORMAT}")
    masks = {layer: LayerMask(**mask) for layer, mask in profile["layers"].items()}
    dim = shape[-1]
    shapes = dict(encoder=(*shape, dim), decoder=(*shape, dim), bias=shape)
    for layer, mask in masks.items():
        for name, expected in shapes.items():
            value = getattr(mask, name)
            if value.dtype != torch.float32 or value.shape != expected:
                raise ValueError(
                    f"mask profile layer {layer}: {name} is not FP32 {expected}"
                )
            if not value.isfinite().all():
                raise ValueError(f"mask profile layer {layer}: {name} is not finite")
        gram = mask.decoder.double().mT @ mask.decoder.double()
        if (gram - torch.eye(dim, dtype=torch.float64)).abs().max() > 1e-3:
            raise ValueError(f"mask profile layer {layer}: decoder is not orthogonal")
    return masks


def layer_masks(shape: tuple[int, ...]) -> dict[int, LayerMask]:
    """This server's masks by cache layer; empty without a profile."""
    args = get_model()
    if args.kv_cache_mask_profile is None:
        return {}
    return load_masks(
        args.kv_cache_mask_profile, args.kv_cache_mask_profile_sha256, shape
    )
