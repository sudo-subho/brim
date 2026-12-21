"""Platform-neutral telemetry snapshot interface.

Unavailable values are ``None`` in JSON and omitted from Prometheus samples —
never fabricated zeros (spec §9).
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable


@dataclass(slots=True)
class TelemetrySnapshot:
    timestamp_unix: float = field(default_factory=time.time)
    platform: str = "unknown"

    # MLX allocator metrics (filled by the mlx backend path only).
    mx_active_bytes: float | None = None
    mx_cache_bytes: float | None = None
    mx_active_plus_cache_bytes: float | None = None
    mx_peak_bytes: float | None = None  # process-wide, active allocations only

    # Metal guidance (may be unavailable even on macOS).
    max_recommended_working_set_bytes: int | None = None

    # System metrics.
    wired_bytes: float | None = None
    swap_used_bytes: float | None = None
    available_bytes: float | None = None

    # One of: "nominal", "fair", "serious", "critical", or None.
    thermal_state: str | None = None

    def json_dict(self) -> dict:
        out: dict = {
            "timestamp": self.timestamp_unix,
            "platform": self.platform,
        }
        for name in (
            "mx_active_bytes",
            "mx_cache_bytes",
            "mx_active_plus_cache_bytes",
            "mx_peak_bytes",
            "max_recommended_working_set_bytes",
            "wired_bytes",
            "swap_used_bytes",
            "available_bytes",
            "thermal_state",
        ):
            value = getattr(self, name)
            if value is not None:
                out[name] = value
        return out


@runtime_checkable
class TelemetryProvider(Protocol):
    def snapshot(self) -> TelemetrySnapshot: ...


def provider_for_platform() -> str:
    import sys

    return "macos" if sys.platform == "darwin" else "noop"


__all__ = ["TelemetryProvider", "TelemetrySnapshot", "provider_for_platform"]
