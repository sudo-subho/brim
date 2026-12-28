"""One central byte ledger for M1a (spec §12). Pure Python, no MLX.

Every persistent and in-flight allocation family is charged to a named
pool. Admission is by aggregate bytes against a hard budget minus a
host reserve; a sequence reservation is worst-case for its configured
context, while live metrics separately report actual allocated bytes.

Worst-case arithmetic mirrors the actual implementation (spec §12):
K8V4 packed bits plus per-group scales/biases, FP16 edge layers, FP32
recurrent state, model-native conv state, page metadata allowance, and
a one-page-at-a-time prefill/decode workspace including logits and
log-prob buffers. If the MLX-side implementation changes, this module's
workspace formula must be updated in the same change set.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass, field
from typing import Mapping

from brim.engine.cache_layout import SCALE_BIAS_DTYPE_BYTES
from brim.engine.cache_types import (
    CacheError,
    MemoryAdmissionError,
    ModelCacheLayout,
)

__all__ = [
    "LedgerSnapshot",
    "MemoryLedger",
    "POOL_NAMES",
    "Reservation",
    "sequence_worst_case_bytes",
]

POOL_NAMES: tuple[str, ...] = (
    "weights",
    "attention",
    "deltanet",
    "conv",
    "page_metadata",
    "snapshots",
    "in_flight",
    "mlx_cache",
    "vision",
    "m2a_slots",
)

# Documented allowance per full page per attention layer: the Python page
# table entry, its valid-token int, and allocator rounding slack.
PAGE_METADATA_BYTES_PER_PAGE = 128

# Documented multiplier on transient workspace arithmetic to cover the
# smaller intermediates (norms, activations, output projection scratch).
WORKSPACE_INTERMEDIATE_FACTOR = 2


@dataclass(frozen=True)
class Reservation:
    """One ledger reservation: immutable pool->bytes plus a stable id."""

    reservation_id: int
    pools: Mapping[str, int] = field(default_factory=dict)
    kind: str = "sequence"

    @property
    def total_bytes(self) -> int:
        return sum(self.pools.values())


@dataclass(frozen=True)
class LedgerSnapshot:
    """Point-in-time ledger state (all bytes, never fabricated)."""

    pools: Mapping[str, int]
    total_bytes: int
    hard_budget_bytes: int
    host_reserve_bytes: int
    headroom_bytes: int

    @property
    def effective_budget_bytes(self) -> int:
        return self.hard_budget_bytes - self.host_reserve_bytes


def sequence_worst_case_bytes(
    layout: ModelCacheLayout,
    *,
    max_tokens: int,
    page_size: int,
    prefill_step_size: int,
) -> dict[str, int]:
    """Worst-case per-pool bytes for one BS=1 sequence (spec §12).

    Deterministic integer arithmetic over the derived layout — the same
    numbers the admission check uses. Attention/deltanet/conv/page
    metadata scale with the configured context; in_flight is the maximum
    prefill/decode workspace including logits and log-prob outputs plus
    one outstanding decode step.
    """
    if max_tokens < 1 or page_size < 1 or prefill_step_size < 1:
        raise CacheError(
            "sequence worst-case requires positive max_tokens, page_size, "
            f"and prefill_step_size (got {max_tokens}, {page_size}, "
            f"{prefill_step_size})"
        )
    attention = 0
    page_metadata = 0
    workspace_transient = 0
    n_pages = (max_tokens + page_size - 1) // page_size
    for layer in layout.attention_layers:
        if layer.storage == "k8v4":
            g = layer.group_size
            if g < 1:
                raise CacheError(
                    f"layer {layer.layer_index}: worst-case arithmetic "
                    "requires a positive group_size on k8v4 layouts"
                )
            # Per token per KV head:
            #   K8: dk bytes packed + 2*(dk/g) scale/bias values *2 bytes
            #   V4: dv/2 bytes packed + 2*(dv/g) scale/bias values *2 bytes
            per_head_per_token = (
                layer.head_dim_k
                + 2 * (layer.head_dim_k // g) * SCALE_BIAS_DTYPE_BYTES
                + layer.head_dim_v // 2
                + 2 * (layer.head_dim_v // g) * SCALE_BIAS_DTYPE_BYTES
            )
            attention += per_head_per_token * layer.num_kv_heads * max_tokens
        else:  # fp16 edge layer
            attention += (
                2 * (layer.head_dim_k + layer.head_dim_v)
                * layer.num_kv_heads
                * max_tokens
            )
        page_metadata += n_pages * PAGE_METADATA_BYTES_PER_PAGE
        # One-page-at-a-time workspace (spec §9): scores + probs are
        # [Hq, chunk, page_valid] fp32, the accumulator is
        # [Hq, chunk, dv] fp32, and one page materializes at a time in
        # 2-byte activation dtype.
        chunk = prefill_step_size
        workspace_transient += (
            layer.num_query_heads * chunk * page_size * 4  # scores
            + layer.num_query_heads * chunk * page_size * 4  # probs
            + layer.num_query_heads * chunk * layer.head_dim_v * 4  # acc
            + layer.num_kv_heads * page_size
            * (layer.head_dim_k + layer.head_dim_v) * 2  # page material
        )

    deltanet = 0
    conv = 0
    for layer in layout.deltanet_layers:
        # Fixed-size state: recurrent [1, Hv, Dv, Dk] fp32 is not
        # per-token; conv [1, kernel-1, conv_dim] likewise.
        deltanet += (
            4 * layer.num_value_heads * layer.head_dim_v * layer.head_dim_k
        )
        conv += (
            layer.conv_dtype_bytes
            * (layer.conv_kernel_size - 1)
            * layer.conv_dim
        )

    logits = layout.logits_dtype_bytes * prefill_step_size * layout.vocab_size
    logprobs = 4 * layout.vocab_size  # [1, vocab] fp32 log-probs
    decode_logits = layout.logits_dtype_bytes * layout.vocab_size  # 1-token step
    in_flight = (
        WORKSPACE_INTERMEDIATE_FACTOR * workspace_transient
        + logits
        + logprobs
        + decode_logits
    )

    return {
        "attention": attention,
        "deltanet": deltanet,
        "conv": conv,
        "page_metadata": page_metadata,
        "in_flight": in_flight,
    }


class MemoryLedger:
    """Thread-safe byte ledger over the named pools (spec §12).

    ``vision`` and ``m2a_slots`` are always zero in M1a; they exist so
    later milestones cannot spend unaccounted headroom.
    """

    def __init__(
        self,
        *,
        hard_budget_bytes: int,
        host_reserve_bytes: int,
    ) -> None:
        if hard_budget_bytes < 1:
            raise CacheError(
                f"hard_budget_bytes must be >= 1, got {hard_budget_bytes}"
            )
        if host_reserve_bytes < 0:
            raise CacheError(
                f"host_reserve_bytes must be >= 0, got {host_reserve_bytes}"
            )
        if host_reserve_bytes >= hard_budget_bytes:
            raise CacheError(
                f"host_reserve_bytes {host_reserve_bytes} leaves no budget "
                f"under hard_budget_bytes {hard_budget_bytes}"
            )
        self._hard_budget = hard_budget_bytes
        self._host_reserve = host_reserve_bytes
        self._pools: dict[str, int] = {name: 0 for name in POOL_NAMES}
        self._next_id = 1
        self._live: dict[int, Reservation] = {}
        self._admission_rejections: dict[str, int] = {
            name: 0 for name in POOL_NAMES
        }
        self._lock = threading.Lock()

    # -- properties -------------------------------------------------------

    @property
    def hard_budget_bytes(self) -> int:
        return self._hard_budget

    @property
    def host_reserve_bytes(self) -> int:
        return self._host_reserve

    @property
    def effective_budget_bytes(self) -> int:
        return self._hard_budget - self._host_reserve

    def admission_rejections(self) -> dict[str, int]:
        """Per-pool admission rejection counts (content-free)."""
        with self._lock:
            return dict(self._admission_rejections)

    # -- accounting -------------------------------------------------------

    def register_weights(self, bytes_: int) -> None:
        """Permanently charge model weight bytes to the weights pool."""
        if bytes_ < 0:
            raise CacheError(f"weight bytes must be >= 0, got {bytes_}")
        with self._lock:
            total = sum(self._pools.values()) + bytes_
            if total > self.effective_budget_bytes:
                self._admission_rejections["weights"] = (
                    self._admission_rejections.get("weights", 0) + 1
                )
                raise MemoryAdmissionError(
                    f"weights {bytes_} bytes raise the ledger to {total} "
                    f"bytes, exceeding the effective budget "
                    f"{self.effective_budget_bytes} bytes "
                    f"(hard {self._hard_budget} - host reserve "
                    f"{self._host_reserve})"
                )
            self._pools["weights"] += bytes_

    def _admit(self, pools: Mapping[str, int]) -> None:
        total = sum(self._pools.values())
        for name, bytes_ in pools.items():
            if name not in self._pools:
                raise CacheError(f"unknown ledger pool {name!r}")
            if bytes_ < 0:
                raise CacheError(
                    f"pool {name!r} reservation must be >= 0 bytes, got {bytes_}"
                )
            total += bytes_
        if total > self.effective_budget_bytes:
            for name in pools:
                self._admission_rejections[name] = (
                    self._admission_rejections.get(name, 0) + 1
                )
            raise MemoryAdmissionError(
                f"reservation of {sum(pools.values())} bytes across "
                f"{sorted(pools)} raises the ledger to {total} bytes, "
                f"exceeding the effective budget "
                f"{self.effective_budget_bytes} bytes"
            )

    def reserve_sequence(
        self,
        layout: ModelCacheLayout,
        *,
        max_tokens: int,
        page_size: int,
        prefill_step_size: int,
    ) -> Reservation:
        """Worst-case reservation for one BS=1 sequence (spec §12).

        Fails with ``MemoryAdmissionError`` before any GPU allocation
        when the reservation would exceed the hard budget.
        """
        pools = sequence_worst_case_bytes(
            layout,
            max_tokens=max_tokens,
            page_size=page_size,
            prefill_step_size=prefill_step_size,
        )
        with self._lock:
            self._admit(pools)
            reservation = Reservation(
                reservation_id=self._next_id,
                pools=dict(pools),
                kind="sequence",
            )
            self._next_id += 1
            self._live[reservation.reservation_id] = reservation
            for name, bytes_ in pools.items():
                self._pools[name] += bytes_
            return reservation

    def reserve_snapshot(self, bytes_: int) -> Reservation:
        """Reserve RAM-snapshot bytes under the snapshots pool."""
        if bytes_ < 0:
            raise CacheError(f"snapshot bytes must be >= 0, got {bytes_}")
        pools = {"snapshots": bytes_}
        with self._lock:
            self._admit(pools)
            reservation = Reservation(
                reservation_id=self._next_id,
                pools=dict(pools),
                kind="snapshot",
            )
            self._next_id += 1
            self._live[reservation.reservation_id] = reservation
            self._pools["snapshots"] += bytes_
            return reservation

    def release(self, reservation: Reservation) -> None:
        """Release a reservation exactly once.

        Double release raises ``CacheError`` so caller bugs surface
        loudly; releasing an unknown reservation likewise. Byte totals
        never go negative: the weights pool is not releasable via this
        path.
        """
        with self._lock:
            if reservation.reservation_id not in self._live:
                raise CacheError(
                    f"reservation {reservation.reservation_id} "
                    f"({reservation.kind}) is not live: double release or "
                    "unknown reservation"
                )
            del self._live[reservation.reservation_id]
            for name, bytes_ in reservation.pools.items():
                if bytes_ > self._pools.get(name, 0):
                    # Defensive: pool accounting would go negative.
                    raise CacheError(
                        f"release of {bytes_} bytes from pool {name!r} "
                        f"exceeds its committed {self._pools.get(name, 0)}"
                    )
                self._pools[name] -= bytes_

    def current(self) -> LedgerSnapshot:
        """Current committed bytes per pool and headroom (never guessed)."""
        with self._lock:
            pools = dict(self._pools)
        total = sum(pools.values())
        return LedgerSnapshot(
            pools=pools,
            total_bytes=total,
            hard_budget_bytes=self._hard_budget,
            host_reserve_bytes=self._host_reserve,
            headroom_bytes=self.effective_budget_bytes - total,
        )
