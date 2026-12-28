"""M1a cache/memory telemetry (spec §13). Pure Python, no MLX.

Counters and gauges are exported through the backend's
``memory_fields()`` merge into ``/metrics``; the app renders each key
with the ``brim_`` prefix, so keys here are unprefixed ``m1a_*`` names
that become ``brim_m1a_*`` at render time.

Rules (spec §13):

- No prompt, token, snapshot digest, request-ID, or other
  high-cardinality labels — the only label is the fixed pool name.
- ``decode_steps_in_flight`` must be 0 after every drain.
- Live cache bytes must reconcile with the cache classes' own byte
  reports; reserved and live values are distinct.
- Linux-unknown values stay absent (unknown), never fabricated zeros.
"""

from __future__ import annotations

import threading
from typing import Callable, Mapping

__all__ = ["M1aMetrics"]

# Gauges the engine/live probe may set; unknown ones stay absent rather
# than being reported as 0 (spec §13).
_GAUGES = (
    "m1a_attention_live_bytes",
    "m1a_attention_reserved_bytes",
    "m1a_deltanet_bytes",
    "m1a_conv_bytes",
    "m1a_page_metadata_bytes",
    "m1a_snapshot_bytes",
    "m1a_in_flight_reserved_bytes",
    "m1a_pages_full",
    "m1a_tail_pages",
    "m1a_cache_tokens",
    "m1a_snapshots_live",
    "m1a_decode_steps_in_flight",
)

_COUNTERS = (
    "m1a_prefill_chunks_total",
    "m1a_decode_steps_total",
    "m1a_cancellations_total",
    "m1a_drains_total",
    "m1a_drain_failures_total",
    "m1a_snapshots_total",
    "m1a_restores_total",
    "m1a_compile_recompilations_total",
    "m1a_compile_fallbacks_total",
)


class M1aMetrics:
    """Thread-safe M1a counters and gauges (spec §13).

    ``live_probe`` is invoked on every export to refresh live gauges
    from the cache classes' own byte reports (reconciliation is the
    probe's contract); the engine installs it. A probe that raises or
    omits a key leaves that gauge unknown (absent), never zero.
    """

    def __init__(
        self,
        live_probe: Callable[[], Mapping[str, float]] | None = None,
    ) -> None:
        self._lock = threading.Lock()
        self._counters: dict[str, int] = {name: 0 for name in _COUNTERS}
        self._gauges: dict[str, float] = {}
        self._rejections: dict[str, int] = {}
        self._live_probe = live_probe

    def set_live_probe(
        self, probe: Callable[[], Mapping[str, float]] | None
    ) -> None:
        with self._lock:
            self._live_probe = probe

    # -- counters -----------------------------------------------------------

    def inc(self, name: str, by: int = 1) -> None:
        if by < 0:
            raise ValueError(f"counters only increase, got by={by}")
        with self._lock:
            if name not in self._counters:
                raise KeyError(f"unknown M1a counter {name!r}")
            self._counters[name] += by

    def note_admission_rejection(self, pool: str) -> None:
        """Per-pool admission rejection counter (fixed label set)."""
        with self._lock:
            self._rejections[pool] = self._rejections.get(pool, 0) + 1

    # -- gauges -------------------------------------------------------------

    def set_gauge(self, name: str, value: float) -> None:
        if name not in _GAUGES:
            raise KeyError(f"unknown M1a gauge {name!r}")
        if value < 0:
            raise ValueError(f"gauge {name} must be >= 0, got {value}")
        with self._lock:
            self._gauges[name] = float(value)

    def drop_gauge(self, name: str) -> None:
        with self._lock:
            self._gauges.pop(name, None)

    # -- export -------------------------------------------------------------

    def export(self) -> dict[str, float]:
        """Flat ``{metric_key: value}`` for the /metrics merge.

        Keys map 1:1 onto the spec's ``brim_m1a_*`` names (the server
        adds the ``brim_`` prefix). Unknown gauges are omitted.
        """
        out: dict[str, float] = {}
        with self._lock:
            for name, value in self._counters.items():
                out[name] = float(value)
            for name, value in self._gauges.items():
                out[name] = float(value)
            rejections = dict(self._rejections)
            probe = self._live_probe
        for pool, count in sorted(rejections.items()):
            out[f'm1a_admission_rejections_total{{pool="{pool}"}}'] = float(
                count
            )
        if probe is not None:
            try:
                live = probe()
            except Exception:  # pragma: no cover - probe is best-effort
                live = {}
            for key, value in live.items():
                if key in _GAUGES:
                    out[key] = float(value)
        return out

    def decode_steps_in_flight(self) -> float:
        with self._lock:
            return self._gauges.get("m1a_decode_steps_in_flight", 0.0)
