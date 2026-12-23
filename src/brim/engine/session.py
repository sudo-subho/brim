"""Session state, cancellation, queue bookkeeping, and cleanup accounting.

All state transitions are idempotent; cleanup executes exactly once via
``Session.finalize`` regardless of disconnect, backend error, normal
completion, or shutdown races.
"""

from __future__ import annotations

import asyncio
import itertools
import threading
import time
import uuid
from dataclasses import dataclass, field
from enum import Enum

from brim.backends.base import (
    ChatMessages,
    Completion,
    GenerationStats,
)


class SessionState(str, Enum):
    RECEIVED = "received"
    ADMITTED = "admitted"
    PREPARING = "preparing"
    QUEUED = "queued"
    RUNNING = "running"
    COMPLETING = "completing"
    DONE = "done"
    REJECTED = "rejected"
    CANCELLED = "cancelled"
    FAILED = "failed"


_TERMINAL = {
    SessionState.DONE,
    SessionState.REJECTED,
    SessionState.CANCELLED,
    SessionState.FAILED,
}

# Session id generator (correlation ids in SSE error events).
_ids = itertools.count(1)


@dataclass(slots=True)
class EngineErrorEvent:
    """Terminal engine-level error delivered through the outbound queue."""

    message: str
    error_type: str = "server_error"
    code: str = "engine_error"
    session_id: str = ""


@dataclass(slots=True)
class ShutdownMarker:
    """Resolves a pending preflight future during shutdown (route -> 503)."""


@dataclass(slots=True)
class BackendFailureInfo:
    """Resolves a pending preflight future when the backend fails pre-SSE."""

    message: str
    code: str = "backend_error"


@dataclass(slots=True)
class CancelledMarker:
    """Resolves a pending preflight future when the session is cancelled."""


@dataclass
class Session:
    id: str
    request: ChatMessages
    stream: bool
    state: SessionState = SessionState.RECEIVED

    # Cancellation is a thread-safe flag (route/watcher set; worker checks).
    cancel_event: threading.Event = field(default_factory=threading.Event)

    # Outbound, bounded event queue (created on the event loop thread).
    # The bound comes from config.session_buffer_events via the engine's
    # production factory (Mode B re-check fix 3): required and positive —
    # a Session can never exist with an unbounded or invalid queue.
    outbound_maxsize: int = field(kw_only=True)
    outbound: asyncio.Queue = field(init=False)
    # Event-loop-owned (Mode B re-check fix 2): set inside
    # Engine._emit_terminal's _put() ONLY when the terminal event could
    # not be enqueued after the displacement retries. The consumer route
    # ends the stream on (terminal_delivery_failed and empty queue) —
    # checking ``finalized`` instead raced the pending delivery callback
    # and could drop the sole error event.
    terminal_delivery_failed: bool = False
    # Worker-side backpressure gate (Addendum A3): the route sets it after
    # each successful get(); the worker waits on it with short timeouts.
    space_available: threading.Event = field(default_factory=threading.Event)

    # Preflight result future (created on the loop thread by the route).
    preflight_future: asyncio.Future | None = None

    created_at: float = field(default_factory=time.monotonic)
    started_at: float | None = None
    first_token_at: float | None = None
    finished_at: float | None = None

    finish_reason: str | None = None
    stats: GenerationStats | None = None
    prompt_tokens: int | None = None

    _finalize_lock: threading.Lock = field(default_factory=threading.Lock)
    _finalized: bool = False
    cleanups: int = 0

    def __post_init__(self) -> None:
        # Mode B re-check fix 3: reject invalid bounds at construction —
        # never an unbounded (None) or nonpositive queue.
        if self.outbound_maxsize <= 0:
            raise ValueError(
                "outbound_maxsize must be a positive int, got "
                f"{self.outbound_maxsize!r}"
            )
        self.outbound = asyncio.Queue(maxsize=self.outbound_maxsize)
        self.space_available.set()

    # -- state ------------------------------------------------------------

    @property
    def cancelled(self) -> bool:
        return self.cancel_event.is_set()

    @property
    def started(self) -> bool:
        """True once the worker has picked this session up."""
        return self.started_at is not None

    def cancel(self) -> None:
        """Thread-safe cancellation request (route or shutdown)."""
        self.cancel_event.set()

    def mark(self, state: SessionState) -> None:
        """Idempotent state transition (observability only)."""
        if self._finalized:
            return
        self.state = state

    def is_terminal(self) -> bool:
        return self.state in _TERMINAL

    def finalize(self, state: SessionState) -> bool:
        """Record terminal state and cleanup accounting exactly once.

        Returns True for the first (only) successful finalize call.
        """
        with self._finalize_lock:
            if self._finalized:
                return False
            self._finalized = True
            self.state = state
            self.finished_at = time.monotonic()
            self.cleanups += 1
            return True

    @property
    def finalized(self) -> bool:
        with self._finalize_lock:
            return self._finalized

    def ttft_seconds(self) -> float | None:
        if self.first_token_at is None:
            return None
        return self.first_token_at - self.created_at


def new_session_id() -> str:
    return f"sess_{next(_ids):06d}_{uuid.uuid4().hex[:8]}"


def record_completion(session: Session, completion: Completion) -> None:
    session.finish_reason = completion.finish_reason
    session.stats = completion.stats


__all__ = [
    "EngineErrorEvent",
    "Session",
    "SessionState",
    "ShutdownMarker",
    "new_session_id",
    "record_completion",
]
