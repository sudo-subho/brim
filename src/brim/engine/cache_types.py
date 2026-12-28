"""Pure-Python cache layout types and error contracts for M1a.

ZERO ``mlx``/``mlx_lm`` imports: this module (and everything under
``brim.engine`` and ``brim.telemetry`` added by M1a) must be importable
on Debian 13 aarch64 CI without MLX installed (spec §4, §6).

Error messages may include dimensions, offsets, capacities, and byte
counts. They must never include prompt text or token IDs (spec §6).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

__all__ = [
    "AttentionLayout",
    "CacheCapacityError",
    "CacheError",
    "CacheLayoutError",
    "DeltaNetLayout",
    "EngineStateError",
    "MemoryAdmissionError",
    "ModelCacheLayout",
    "SnapshotError",
    "SnapshotMismatchError",
    "SnapshotUnsupportedError",
]


# -- error hierarchy (spec §6) ------------------------------------------


class CacheError(Exception):
    """Base class for every M1a cache-domain error."""


class CacheCapacityError(CacheError):
    """A request would exceed a configured token/byte capacity."""


class CacheLayoutError(CacheError):
    """The model layout, dimensions, or dtype contract is unsupported."""


class SnapshotError(CacheError):
    """Base class for snapshot/restore failures."""


class SnapshotMismatchError(SnapshotError):
    """A snapshot does not match the target model/layout/configuration."""


class SnapshotUnsupportedError(SnapshotError):
    """The requested snapshot/restore mode is unsupported in M1a."""


class MemoryAdmissionError(CacheCapacityError):
    """A reservation would exceed the ledger hard budget."""


class EngineStateError(CacheError):
    """An operation is illegal in the engine/scheduler's current state."""


# -- layout dataclasses (spec §6) ----------------------------------------


@dataclass(frozen=True)
class AttentionLayout:
    """Per-layer paged attention storage description.

    ``storage`` selects the page format: ``"k8v4"`` for interior layers,
    ``"fp16"`` for the dynamically derived first/last attention layers.

    ``group_size`` is the quantization group size along the feature
    dimension. A value of ``0`` means "not yet assigned" — the derived
    layout carries 0 until the adapter binds the configured group size
    (``brim.engine.cache_layout.with_group_size``); validation and
    digests require a positive value.
    """

    layer_index: int
    storage: Literal["k8v4", "fp16"]
    num_query_heads: int
    num_kv_heads: int
    head_dim_k: int
    head_dim_v: int
    group_size: int = 0


@dataclass(frozen=True)
class DeltaNetLayout:
    """Per-layer Gated DeltaNet recurrent/conv state description."""

    layer_index: int
    num_value_heads: int
    head_dim_k: int
    head_dim_v: int
    conv_dim: int
    conv_kernel_size: int
    conv_dtype_bytes: int


@dataclass(frozen=True)
class ModelCacheLayout:
    """Whole-model cache layout derived from the local model config.

    Every field is derived from ``model.args``/``config.json`` at load
    time (spec §6): nothing about layer counts, head counts, or head
    dimensions is hardcoded.
    """

    model_id: str
    model_revision: str
    model_type: str
    attention_layers: tuple[AttentionLayout, ...]
    deltanet_layers: tuple[DeltaNetLayout, ...]
    vocab_size: int
    logits_dtype_bytes: int

    @property
    def num_layers(self) -> int:
        """Total decoder layers (attention + recurrent)."""
        return len(self.attention_layers) + len(self.deltanet_layers)
