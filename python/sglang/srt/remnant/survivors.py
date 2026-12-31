"""Survivors of each cache layer under a global budget, for ``--kv-cache-layer-survivors``.

Author: Winston Cai.
"""

import functools
import json
from types import MappingProxyType
from typing import Mapping, Optional

from sglang.srt.runtime_context import get_model

SURVIVORS = range(64, 449, 64)


@functools.lru_cache(maxsize=1)
def parse_layer_survivors(value: Optional[str]) -> Mapping[int, int]:
    """The JSON object ``{"layer": count}`` as integers, by layer; empty for None.

    Raises ValueError if it is not one, or a count is not in `SURVIVORS`.
    """
    if value is None:
        return MappingProxyType({})
    name = "--kv-cache-layer-survivors"
    try:
        # Pairs, because a dict would drop all but the last of a repeated layer.
        pairs = json.loads(value, object_pairs_hook=lambda items: items)
        counts = {int(layer): count for layer, count in pairs}
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} must be a JSON object of layer: count") from error
    if not counts or len(counts) != len(pairs):
        raise ValueError(f"{name} is empty or names a layer twice")
    if any(
        type(count) is not int or count not in SURVIVORS for count in counts.values()
    ):
        raise ValueError(f"{name}: every count must be one of {list(SURVIVORS)}")
    return MappingProxyType(dict(sorted(counts.items())))


def layer_survivors() -> Mapping[int, int]:
    """The server's count for each pruned cache layer; empty if all keep `kv_cache_survivors`."""
    return parse_layer_survivors(get_model().kv_cache_layer_survivors)
