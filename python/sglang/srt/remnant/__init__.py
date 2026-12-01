"""Model-scoped Remnant cache geometry.

Author: Winston Cai.
"""

from .config import (
    HEAD_DIM,
    PACKED_RECORD_BYTES,
    PackedLayerLayout,
    deepseek_profile_for_layer,
    packed_enabled,
    packed_layouts,
)

__all__ = [
    "HEAD_DIM",
    "PACKED_RECORD_BYTES",
    "PackedLayerLayout",
    "deepseek_profile_for_layer",
    "packed_enabled",
    "packed_layouts",
]
