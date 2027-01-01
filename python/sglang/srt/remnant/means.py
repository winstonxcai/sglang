"""Fixed mean key and value vectors, for ``--kv-cache-mean-profile``.

A pruned row then holds the largest differences from the mean instead of the largest values, and
a pruned coordinate reads as its mean instead of zero. A reader needs no means of its own: the key
mean adds the same to every score of a query, which the softmax cancels, and the value mean is
added to the output.

Author: Winston Cai.
"""

import functools
import hashlib
import io
from pathlib import Path

import torch

FORMAT = "remnant-kv-means-v1"  # written by run-barry's scripts/local/bits_vs_pruning


@functools.lru_cache(maxsize=1)
def load_means(
    path: str, sha256: str, shape: tuple[int, ...]
) -> dict[int, torch.Tensor]:
    """FP32 means [key and value, *shape] by layer, on the CPU; `shape` is [KV heads, dim].

    Raises ValueError if the profile is not usable.
    """
    data = Path(path).read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    if digest != sha256:
        raise ValueError(f"mean profile hash is {digest}, expected {sha256}")
    profile = torch.load(io.BytesIO(data), map_location="cpu", weights_only=True)
    if profile.get("format") != FORMAT:
        raise ValueError(f"mean profile format must be {FORMAT}")
    for layer, means in profile["layers"].items():
        if means.dtype != torch.float32 or means.shape != (2, *shape):
            raise ValueError(
                f"mean profile layer {layer}: not FP32 {(2, *shape)}, "
                f"but {means.dtype} {tuple(means.shape)}"
            )
        if not means.isfinite().all():
            raise ValueError(f"mean profile layer {layer}: not finite")
    return profile["layers"]


def stack_layers(means: dict[int, torch.Tensor], layers: list[int]) -> torch.Tensor:
    """Means [layers, key and value, KV heads, dim] of the cache's layers."""
    if sorted(means) != sorted(layers):
        raise ValueError(
            f"the mean profile covers layers {sorted(means)}, not {sorted(layers)}"
        )
    return torch.stack([means[layer] for layer in layers])
