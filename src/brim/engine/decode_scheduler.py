"""Pure-Python decode scheduling state machine for M1a (spec §11).

ZERO MLX imports. The engine owns the MLX calls; this class owns only
legal transitions:

- Legal snapshot: ``READY`` only.
- Legal new decode step: ``READY`` only; at most one outstanding step.
- Cancellation, disconnect, snapshot, restore, and shutdown pass
  through ``DRAINING`` when work is outstanding.

An optional observer callback receives ``(old_state, new_state,
action)`` on every transition — tests use fake observers and fake
evaluation callbacks instead of MLX.
"""

from __future__ import annotations

import threading
from enum import Enum
from typing import Callable

from brim.engine.cache_types import EngineStateError

__all__ = ["DecodeScheduler", "SchedulerState"]

Observer = Callable[[str, str, str], None]


class SchedulerState(Enum):
    IDLE = "idle"
    PREFILLING = "prefilling"
    READY = "ready"
    DECODE_STEP_PENDING = "decode_step_pending"
    DRAINING = "draining"
    CLOSED = "closed"
    FAILED = "failed"


_OUTSTANDING = (SchedulerState.PREFILLING, SchedulerState.DECODE_STEP_PENDING)


class DecodeScheduler:
    """State machine guarding one BS=1 sequence's lifecycle (spec §11)."""

    def __init__(self, observer: Observer | None = None) -> None:
        self._state = SchedulerState.IDLE
        self._lock = threading.Lock()
        self._observer = observer
        # Counters owned here so telemetry and tests can read exact
        # transition counts without MLX.
        self._decode_steps = 0
        self._prefill_chunks = 0
        self._drains = 0
        self._drain_failures = 0
        self._cancellations = 0

    # -- introspection -----------------------------------------------------

    @property
    def state(self) -> SchedulerState:
        return self._state

    @property
    def in_flight(self) -> int:
        """Outstanding decode steps: exactly 0 or 1."""
        return 1 if self._state is SchedulerState.DECODE_STEP_PENDING else 0

    @property
    def has_outstanding_work(self) -> bool:
        return self._state in _OUTSTANDING

    @property
    def decode_steps_total(self) -> int:
        return self._decode_steps

    @property
    def prefill_chunks_total(self) -> int:
        return self._prefill_chunks

    @property
    def drains_total(self) -> int:
        return self._drains

    @property
    def drain_failures_total(self) -> int:
        return self._drain_failures

    @property
    def cancellations_total(self) -> int:
        return self._cancellations

    def snapshot_legal(self) -> bool:
        """A snapshot is legal only in READY (spec §10/§11)."""
        return self._state is SchedulerState.READY

    # -- transitions --------------------------------------------------------

    def _transition(
        self,
        expected: tuple[SchedulerState, ...],
        new: SchedulerState,
        action: str,
    ) -> None:
        with self._lock:
            old = self._state
            if old not in expected:
                raise EngineStateError(
                    f"illegal {action}: scheduler is {old.value}, expected "
                    f"one of {tuple(s.value for s in expected)}"
                )
            self._state = new
            observer = self._observer
        if observer is not None:
            observer(old.value, new.value, action)

    def begin_prefill(self) -> None:
        self._transition((SchedulerState.IDLE,), SchedulerState.PREFILLING,
                         "begin_prefill")

    def finish_prefill_chunk(self) -> None:
        """One 512-token chunk completed; prefill continues or ends next."""
        with self._lock:
            if self._state is not SchedulerState.PREFILLING:
                raise EngineStateError(
                    "illegal finish_prefill_chunk: scheduler is "
                    f"{self._state.value}"
                )
            self._prefill_chunks += 1

    def finish_prefill(self) -> None:
        self._transition((SchedulerState.PREFILLING,), SchedulerState.READY,
                         "finish_prefill")

    def begin_decode_step(self) -> None:
        """READY -> DECODE_STEP_PENDING; a second outstanding step fails."""
        with self._lock:
            old = self._state
            if old is SchedulerState.DECODE_STEP_PENDING:
                raise EngineStateError(
                    "illegal begin_decode_step: a decode step is already "
                    "outstanding (maximum is exactly one)"
                )
            if old is not SchedulerState.READY:
                raise EngineStateError(
                    "illegal begin_decode_step: scheduler is "
                    f"{old.value}, expected ready"
                )
            self._state = SchedulerState.DECODE_STEP_PENDING
            self._decode_steps += 1
            observer = self._observer
        if observer is not None:
            observer(old.value, self._state.value, "begin_decode_step")

    def finish_decode_step(self) -> None:
        self._transition(
            (SchedulerState.DECODE_STEP_PENDING,),
            SchedulerState.READY,
            "finish_decode_step",
        )

    def begin_drain(self) -> bool:
        """Enter DRAINING when work is outstanding; no-op otherwise.

        Returns True when a transition to DRAINING actually happened.
        Cancellation, disconnect, snapshot, restore, and shutdown all
        route through here (spec §11).
        """
        with self._lock:
            if self._state in _OUTSTANDING:
                old = self._state
                self._state = SchedulerState.DRAINING
                self._drains += 1
                observer = self._observer
                transitioned = True
            else:
                observer = None
                transitioned = False
        if observer is not None:
            observer(
                old.value if transitioned else self._state.value,
                SchedulerState.DRAINING.value if transitioned
                else self._state.value,
                "begin_drain",
            )
        return transitioned

    def finish_drain(self, *, cancelled: bool = False) -> None:
        """Leave DRAINING back to READY (sequence continues) or IDLE.

        A cancelled/done sequence releases its slot and returns to IDLE;
        a snapshot/restore drain returns to READY so the sequence (or
        its restored replacement) may continue.
        """
        self._transition(
            (SchedulerState.DRAINING,),
            SchedulerState.IDLE if cancelled else SchedulerState.READY,
            "finish_drain",
        )
        if cancelled:
            with self._lock:
                self._cancellations += 1

    def mark_drain_failure(self) -> None:
        """A drain failed: engine marks itself FAILED and stops reuse."""
        with self._lock:
            self._drain_failures += 1
            self._state = SchedulerState.FAILED
            observer = self._observer
        if observer is not None:
            observer("draining", "failed", "mark_drain_failure")

    def fail(self) -> None:
        """Hard failure from any non-terminal state (except CLOSED)."""
        with self._lock:
            old = self._state
            if old is SchedulerState.CLOSED:
                raise EngineStateError(
                    "cannot fail a closed scheduler"
                )
            self._state = SchedulerState.FAILED
            observer = self._observer
        if observer is not None:
            observer(old.value, "failed", "fail")

    def close(self) -> None:
        """Idempotent close: CLOSED stays CLOSED, FAILED becomes CLOSED."""
        with self._lock:
            old = self._state
            if old is SchedulerState.DECODE_STEP_PENDING:
                raise EngineStateError(
                    "close() must not run while a decode step is still "
                    "outstanding: drain first (spec §11)"
                )
            self._state = SchedulerState.CLOSED
            observer = self._observer
        if observer is not None and old is not SchedulerState.CLOSED:
            observer(old.value, "closed", "close")

    def reset(self) -> None:
        """Return to IDLE after a completed/released sequence.

        Legal only when no work is outstanding. FAILED never resets:
        drain failures prevent cache reuse (spec §11).
        """
        self._transition(
            (SchedulerState.READY, SchedulerState.IDLE),
            SchedulerState.IDLE,
            "reset",
        )

    def restore_ready(self) -> None:
        """Mark a restored sequence quiescent-and-continuable (READY).

        Legal from IDLE (fresh engine) or READY (replacing a retained
        sequence); never with outstanding work, and never from FAILED
        or CLOSED. A restored sequence is continuable exactly like a
        normally-completed one, so it sits in the same READY state the
        snapshot rule reads.
        """
        self._transition(
            (SchedulerState.IDLE, SchedulerState.READY),
            SchedulerState.READY,
            "restore_ready",
        )
