"""Linux/no-op telemetry provider.

Reports genuinely readable /proc values (available memory, swap) and leaves
macOS/MLX-only fields explicitly None — never fabricated zeros.
"""

from __future__ import annotations

import platform as _platform
import sys

from brim.telemetry.base import TelemetrySnapshot


def _read_meminfo() -> dict[str, int]:
    values: dict[str, int] = {}
    try:
        with open("/proc/meminfo", "r", encoding="ascii") as handle:
            for line in handle:
                parts = line.split(":", 1)
                if len(parts) != 2:
                    continue
                key = parts[0].strip()
                digits = parts[1].strip().split()[0]
                if digits.isdigit():
                    values[key] = int(digits) * 1024
    except OSError:
        pass
    return values


class NoopTelemetry:
    """Linux provider: real /proc values; unavailable fields stay None."""

    def snapshot(self) -> TelemetrySnapshot:
        snap = TelemetrySnapshot(platform=sys.platform or _platform.system().lower())
        if sys.platform.startswith("linux"):
            info = _read_meminfo()
            if "MemAvailable" in info:
                snap.available_bytes = float(info["MemAvailable"])
            swap_free = info.get("SwapFree")
            swap_total = info.get("SwapTotal")
            if swap_free is not None and swap_total is not None:
                snap.swap_used_bytes = float(swap_total - swap_free)
        return snap


__all__ = ["NoopTelemetry"]
