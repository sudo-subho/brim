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

# sysctl("vm.swapusage") -> struct xsw_usage (CTL_VM, VM_SWAPUSAGE).
_VM_SWAPUSAGE_MIB = (2, 5)  # CTL_VM, VM_SWAPUSAGE


class _SwapUsage(ctypes.Structure):
    """``struct xsw_usage`` — swap usage in BYTES (Mode B fix 8)."""

    _fields_ = [
        ("xsu_total", ctypes.c_uint64),
        ("xsu_avail", ctypes.c_uint64),
        ("xsu_used", ctypes.c_uint64),
        ("xsu_pagesize", ctypes.c_uint32),
        ("xsu_encrypted", ctypes.c_int),
    ]


def _swap_used_bytes(usage: _SwapUsage) -> int:
    """``xsw_usage.xsu_used`` is already bytes — no pagesize multiply
    (Mode B fix 8: the old code inflated swap usage by the page size)."""
    return int(usage.xsu_used)


# Exact XNU ``vm_statistics64_data_t`` layout (Mode B fix 6), verified
# against apple-oss-distributions/xnu osfmk/mach/vm_statistics.h:
#   natural_t free/active/inactive/wire (uint32 x4),
#   uint64 x9 (zero_fill, reactivations, pageins, pageouts, faults,
#              cow_faults, lookups, hits, purges),
#   natural_t purgeable/speculative (uint32 x2),
#   uint64 x4 (decompressions, compressions, swapins, swapouts),
#   natural_t compressor_page/throttled/external/internal (uint32 x4),
#   uint64 total_uncompressed_pages_in_compressor,
#   uint64 swapped_count (rev2).
# The C struct carries __attribute__((aligned(8))); ctypes reproduces the
# same 8-byte alignment for the embedded uint64s -> sizeof == 160 bytes,
# i.e. HOST_VM_INFO64_COUNT == 40 (the count is in natural_t units).
class _VmStatistics64Data(ctypes.Structure):
    _fields_ = [
        ("free_count", ctypes.c_uint32),
        ("active_count", ctypes.c_uint32),
        ("inactive_count", ctypes.c_uint32),
        ("wire_count", ctypes.c_uint32),
        ("zero_fill_count", ctypes.c_uint64),
        ("reactivations_count", ctypes.c_uint64),
        ("pageins_count", ctypes.c_uint64),
        ("pageouts_count", ctypes.c_uint64),
        ("faults_count", ctypes.c_uint64),
        ("cow_faults_count", ctypes.c_uint64),
        ("lookups_count", ctypes.c_uint64),
        ("hits_count", ctypes.c_uint64),
        ("purges_count", ctypes.c_uint64),
        ("purgeable_count", ctypes.c_uint32),
        ("speculative_count", ctypes.c_uint32),
        ("decompressions_count", ctypes.c_uint64),
        ("compressions_count", ctypes.c_uint64),
        ("swapins_count", ctypes.c_uint64),
        ("swapouts_count", ctypes.c_uint64),
        ("compressor_page_count", ctypes.c_uint32),
        ("throttled_count", ctypes.c_uint32),
        ("external_page_count", ctypes.c_uint32),
        ("internal_page_count", ctypes.c_uint32),
        ("total_uncompressed_pages_in_compressor", ctypes.c_uint64),
        ("swapped_count", ctypes.c_uint64),
    ]


_HOST_VM_INFO64_COUNT = ctypes.sizeof(_VmStatistics64Data) // 4
_HOST_VM_INFO64 = 4  # mach host flavor for host_statistics64()


def _sysctl_swapusage() -> int | None:
    """Read `sysctl vm.swapusage` via ctypes (dependency-free)."""
    try:
        libc = ctypes.CDLL(ctypes.util.find_library("c"), use_errno=True)
    except OSError:
        return None
    mib = (ctypes.c_int * 2)(*_VM_SWAPUSAGE_MIB)
    usage = _SwapUsage()
    size = ctypes.c_size_t(ctypes.sizeof(usage))
    result = libc.sysctl(
        mib, 2, ctypes.byref(usage), ctypes.byref(size), None, 0
    )
    if result != 0:
        return None
    return _swap_used_bytes(usage)


def _host_vm_stats() -> tuple[_VmStatistics64Data | None, int | None]:
    """One host_statistics64 probe: (raw vm_statistics64 struct, pagesize).

    (None, None) on any probe failure — never fabricated values.
    """
    try:
        libc = ctypes.CDLL(ctypes.util.find_library("c"), use_errno=True)
    except OSError:
        return None, None

    vm_stats = _VmStatistics64Data()
    count = ctypes.c_uint32(_HOST_VM_INFO64_COUNT)
    host_port = libc.mach_host_self()
    try:
        libc.host_statistics64.argtypes = [
            ctypes.c_uint,  # mach_port_t host
            ctypes.c_int,  # host_flavor_t flavor
            ctypes.c_void_p,  # host_info64_t info
            ctypes.POINTER(ctypes.c_uint32),  # mach_msg_type_number_t *count
        ]
    except AttributeError:  # pragma: no cover - defensive
        pass
    if (
        libc.host_statistics64(
            host_port,
            _HOST_VM_INFO64,
            ctypes.byref(vm_stats),
            ctypes.byref(count),
        )
        != 0
    ):
        return None, None
    pagesize = ctypes.c_uint32()
    if libc.host_page_size(host_port, ctypes.byref(pagesize)) != 0:
        return None, None
    return vm_stats, int(pagesize.value)


def _mach_vm_stats() -> tuple[int | None, int | None]:
    """host_statistics64 wired memory and pagesize via Mach ctypes."""
    vm_stats, pagesize = _host_vm_stats()
    if vm_stats is None or pagesize is None:
        return None, None
    wired = int(vm_stats.wire_count) * int(pagesize)
    return wired, pagesize


def _mach_available_bytes() -> int | None:
    """Available memory from vm_statistics64 (Stage B fix 3).

    ``(free_count + inactive_count + purgeable_count) * pagesize`` —
    the Darwin fallback used when ``os_proc_available_memory()``
    reports 0 (observed on native macOS M5). None on probe failure.
    """
    vm_stats, pagesize = _host_vm_stats()
    if vm_stats is None or pagesize is None:
        return None
    available_pages = (
        int(vm_stats.free_count)
        + int(vm_stats.inactive_count)
        + int(vm_stats.purgeable_count)
    )
    return available_pages * pagesize


def _available_memory_from(libc: ctypes.CDLL) -> int | None:
    """Call ``os_proc_available_memory()`` with an explicit 64-bit return
    ABI (Mode B fix 6): the C prototype returns ``size_t``; without
    ``restype = c_size_t`` ctypes truncates the value to a C int on
    64-bit platforms."""
    probe = libc.os_proc_available_memory
    probe.argtypes = []  # explicit: takes no arguments
    probe.restype = ctypes.c_size_t
    value = probe()
    return int(value) if value > 0 else None


def _os_proc_available_memory() -> int | None:
    try:
        libc = ctypes.CDLL(ctypes.util.find_library("c"), use_errno=True)
    except OSError:
        return None
    try:
        return _available_memory_from(libc)
    except AttributeError:
        return None


def current_available_bytes() -> int | None:
    """Best-effort available memory for admission decisions (Stage B fix 1/3).

    ``os_proc_available_memory()`` first; when it reports 0/None (observed
    on native macOS), fall back to vm_statistics64
    (free + inactive + purgeable) * pagesize. None when both fail or off
    macOS — never a fabricated zero.
    """
    if sys.platform != "darwin":
        return None
    try:
        value = _os_proc_available_memory()
    except Exception:
        logger.debug("os_proc_available_memory probe failed", exc_info=True)
        value = None
    if not value:
        try:
            value = _mach_available_bytes()
        except Exception:
            logger.debug("vm_statistics64 available probe failed", exc_info=True)
            value = None
    return value or None


def _thermal_state_from(foundation) -> str | None:
    """``NSProcessInfo.processInfo().thermalState()`` — the PyObjC getter
    call form (Mode B fix 8: ``.thermalState.rawValue`` relied on the raw
    enum attribute and is not the PyObjC bridged-call convention)."""
    state = int(foundation.NSProcessInfo.processInfo().thermalState())
    return _THERMAL_STATES.get(state)


def _thermal_state_pyobjc() -> str | None:
    """NSProcessInfo.thermalState via optional pyobjc-framework-Cocoa.

    PyObjC imports are permitted ONLY here (spec §3.3).
    """
    try:
        import Foundation  # noqa: PLC0415 — the sanctioned PyObjC import site

        return _thermal_state_from(Foundation)
    except Exception:
        logger.warning("thermal state probe failed", exc_info=True)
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
            # Stage B fix 3: os_proc_available_memory() returned 0 on native
            # macOS — fall back to vm_statistics64 (free + inactive +
            # purgeable) * pagesize; None when both probes fail.
            available = _os_proc_available_memory()
            if not available:
                available = _mach_available_bytes()
            snap.available_bytes = float(available) if available else None
        except Exception:
            logger.debug("available memory probe failed", exc_info=True)
        try:
            snap.thermal_state = _thermal_state_pyobjc()
        except Exception:
            logger.debug("thermal probe failed", exc_info=True)
        return snap


__all__ = ["MacosTelemetry", "current_available_bytes"]
