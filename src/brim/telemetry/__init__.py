"""Telemetry provider selection by platform."""

from __future__ import annotations

import sys

from brim.telemetry.base import (
    TelemetryProvider,
    TelemetrySnapshot,
    provider_for_platform,
)
from brim.telemetry.noop import NoopTelemetry


def create_provider() -> TelemetryProvider:
    if sys.platform == "darwin":
        from brim.telemetry.macos_mem import MacosTelemetry

        return MacosTelemetry()
    return NoopTelemetry()


__all__ = [
    "TelemetryProvider",
    "TelemetrySnapshot",
    "create_provider",
    "provider_for_platform",
]
