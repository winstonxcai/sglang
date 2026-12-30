"""Trained rotations of cache rows, for ``--kv-cache-mask-profile``.

E encodes a vector when it is written, and D is orthogonal with ``vector ~ D @ stored``. Queries
are rotated to meet the stored keys, and attention's output is rotated back, so no key or value is.

Author: Winston Cai.
"""

import functools
import hashlib
import io
from pathlib import Path
from typing import NamedTuple, Optional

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


def _rotate(x: torch.Tensor, rotation: torch.Tensor) -> torch.Tensor:
    """``x @ rotation`` in x's dtype: x [..., query heads, dim], rotation [KV heads, dim, dim].

    Consecutive query heads share a KV head.
    """
    kv_heads, dim, _ = rotation.shape
    grouped = x.reshape(-1, kv_heads, x.shape[-2] // kv_heads, dim).transpose(0, 1)
    rotated = grouped.reshape(kv_heads, -1, dim) @ rotation
    return rotated.view(grouped.shape).transpose(0, 1).reshape(x.shape)


class KVBasis(NamedTuple):
    """One layer's trained basis on this rank, each [2 (key, value), KV heads, ...]; or None."""

    encoder: Optional[torch.Tensor] = None  # E.T: ``stored = vector @ encoder``
    selection: Optional[torch.Tensor] = None  # factor on |feature| before pruning
    decoder: Optional[torch.Tensor] = None  # D
    decoder_bf16: Optional[torch.Tensor] = None  # the same, for BF16 inputs

    @classmethod
    def from_mask(cls, mask: Optional[LayerMask], heads: slice, device) -> "KVBasis":
        if mask is None:
            return cls()
        encoder, decoder, bias = (
            x[:, heads].to(device) for x in (mask.encoder, mask.decoder, mask.bias)
        )
        return cls(
            encoder.mT.contiguous(),
            bias.exp().contiguous(),
            decoder.contiguous(),
            decoder.bfloat16().contiguous(),
        )

    def _decoder(self, dtype: torch.dtype) -> torch.Tensor:
        return self.decoder_bf16 if dtype == torch.bfloat16 else self.decoder

    def rotate_query(self, q: torch.Tensor) -> torch.Tensor:
        """Queries [..., query heads, dim] in the basis of the stored keys."""
        if self.decoder is None:
            return q
        return _rotate(q, self._decoder(q.dtype)[0])

    def restore_output(self, output: torch.Tensor) -> torch.Tensor:
        """Attention outputs [..., query heads, dim] from the basis of the stored values."""
        if self.decoder is None:
            return output
        return _rotate(output, self._decoder(output.dtype)[1].mT)
