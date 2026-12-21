"""macOS telemetry adapter — the ONLY module permitted to import PyObjC.

Best-effort, fail-safe: every probe returns None on failure; a telemetry
probe failure must never terminate generation (spec §9). All ctypes
sysctl/Mach probes are isolated here behind the snapshot interface.

Importable on Linux (all platform imports are lazy/guarded).
"""

from __future__ import annotations

import ctypes
import ctypes.util
import logging
import sys

from brim.telemetry.base import TelemetrySnapshot

logger = logging.getLogger("brim.telemetry.macos")

_THERMAL_STATES = {
    0: "nominal",
    1: "fair",
    2: "serious",
    3: "critical",
}

# sysctl("vm.swapusage") -> "total = X, used = Y, free = Z" (bytes as "M/G").
_SYSCTL_SWAPUSAGE = 0  # kern.osversion-style top-level id; constants below:
_VM_SWAPUSAGE_MIB = (2, 5)  # CTL_VM, VM_SWAPUSAGE


def _sysctl_swapusage() -> int | None:
    """Read `sysctl vm.swapusage` via ctypes (dependency-free)."""
    try:
        libc = ctypes.CDLL(ctypes.util.find_library("c"), use_errno=True)
    except OSError:
        return None
    mib = (ctypes.c_int * 2)(*_VM_SWAPUSAGE_MIB)
    class _SwapUsage(ctypes.Structure):
        _fields_ = [
            ("xsu_total", ctypes.c_uint64),
            ("xsu_avail", ctypes.c_uint64),
            ("xsu_used", ctypes.c_uint64),
            ("xsu_pagesize", ctypes.c_uint32),
            ("xsu_encrypted", ctypes.c_boolean),
        ]
    usage = _SwapUsage()
    size = ctypes.c_size_t(ctypes.sizeof(usage))
    result = libc.sysctl(
        mib, 2, ctypes.byref(usage), ctypes.byref(size), None, 0
    )
    if result != 0:
        return None
    return int(usage.xsu_used * usage.xsu_pagesize)


def _mach_vm_stats() -> tuple[int | None, int | None]:
    """host_statistics64 wired memory and pagesize via Mach ctypes."""
    try:
        libc = ctypes.CDLL(ctypes.util.find_library("c"), use_errno=True)
    except OSError:
        return None, None

    class _VmStat(ctypes.Structure):
        _fields_ = [
            ("free", ctypes.c_uint32),
            ("active", ctypes.c_uint32),
            ("inactive", ctypes.c_uint32),
            ("speculative", ctypes.c_uint32),
            ("wired", ctypes.c_uint32),
            ("purgeable", ctypes.c_uint32),
            ("faults", ctypes.c_uint32),
            ("copy", ctypes.c_uint32),
            ("zero_fill", ctypes.c_uint32),
            ("reactivate", ctypes.c_uint32),
            ("purge", ctypes.c_uint32),
        ]

    class _HostVMInfo64(ctypes.Structure):
        _fields_ = [("host_vm_info_rev1", _VmStat)]

    vm_stats = _HostVMInfo64()
    count = ctypes.c_uint32(ctypes.sizeof(vm_stats) // 4)
    host_port = libc.mach_host_self()
    # HOST_VM_INFO64 = 4
    if libc.host_statistics64(
        host_port, 4, ctypes.byref(vm_stats), ctypes.byref(count)
    ) != 0:
        return None, None
    pagesize = ctypes.c_uint32()
    if libc.host_page_size(host_port, ctypes.byref(pagesize)) != 0:
        return None, None
    wired = int(vm_stats.host_vm_info_rev1.wired) * int(pagesize.value)
    return wired, int(pagesize.value)


def _os_proc_available_memory() -> int | None:
    try:
        libc = ctypes.CDLL(ctypes.util.find_library("c"), use_errno=True)
        value = libc.os_proc_available_memory()
        return int(value) if value > 0 else None
    except (OSError, AttributeError):
        return None


def _thermal_state_pyobjc() -> str | None:
    """NSProcessInfo.thermalState via optional pyobjc-framework-Cocoa.

    PyObjC imports are permitted ONLY here (spec §3.3).
    """
    try:
        import Foundation  # noqa: PLC0415 — the sanctioned PyObjC import site

        state = int(
            Foundation.NSProcessInfo.processInfo().thermalState.rawValue
        )
        return _THERMAL_STATES.get(state)
    except Exception:
        return None


class MacosTelemetry:
    """Best-effort macOS provider; probes never raise to callers."""

    def snapshot(self) -> TelemetrySnapshot:
        snap = TelemetrySnapshot(platform="darwin")
        if sys.platform != "darwin":
            # Never fabricate values off-platform.
            return snap
        try:
            wired, _ = _mach_vm_stats()
            snap.wired_bytes = float(wired) if wired is not None else None
        except Exception:
            logger.debug("wired memory probe failed", exc_info=True)
        try:
            swap = _sysctl_swapusage()
            snap.swap_used_bytes = float(swap) if swap is not None else None
        except Exception:
            logger.debug("swap probe failed", exc_info=True)
        try:
            available = _os_proc_available_memory()
            snap.available_bytes = float(available) if available else None
        except Exception:
            logger.debug("available memory probe failed", exc_info=True)
        try:
            snap.thermal_state = _thermal_state_pyobjc()
        except Exception:
            logger.debug("thermal probe failed", exc_info=True)
        return snap


__all__ = ["MacosTelemetry"]
