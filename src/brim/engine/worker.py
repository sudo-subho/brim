"""The single inference worker thread — sole backend owner (M0).

Contract highlights (docs/specs/M0-spine-profiler.md §7):

- FIFO admission through a bounded ``queue.Queue`` ingress.
- Tokenization/preflight on the worker; result returned to the event loop
  through a thread-safe future resolved via ``loop.call_soon_threadsafe()``.
- Backpressure (Addendum A3): the worker attempts non-blocking
  ``put_nowait`` scheduled on the loop; when the session queue is full it
  waits on a ``space_available`` ``threading.Event`` with a 50 ms timeout,
  checking cancellation/shutdown — never an uncancellable async
  ``queue.put()``.
- Cancellation is checked between generated tokens, before starting queued
  work, and during backpressure waits.
- Cleanup executes exactly once per session on every terminal path.
"""

from __future__ import annotations

import asyncio
import logging
import queue
import threading
import time
from typing import Callable

from brim.backends.base import (
    BackendFailure,
    ChatMessages,
    Completion,
    ContentDelta,
    InferenceBackend,
)
from brim.config import BrimConfig
from brim.engine.session import (
    BackendFailureInfo,
    CancelledMarker,
    EngineErrorEvent,
    Session,
    SessionState,
    ShutdownMarker,
    new_session_id,
    record_completion,
)

logger = logging.getLogger("brim.engine")

_BACKPRESSURE_POLL_SECONDS = 0.05  # spec Addendum A3: short timeout
_WORKER_POLL_SECONDS = 0.05


class Metrics:
    """Thread-safe engine counters for /health and /metrics."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.counters: dict[str, int] = {}
        self.ttfts: list[float] = []
        self.cleanup_failures = 0
        self.fatal_failures = 0

    def inc(self, name: str, by: int = 1) -> None:
        with self._lock:
            self.counters[name] = self.counters.get(name, 0) + by

    def get(self, name: str) -> int:
        with self._lock:
            return self.counters.get(name, 0)

    def observe_ttft(self, seconds: float) -> None:
        with self._lock:
            self.ttfts.append(seconds)
            if len(self.ttfts) > 4096:
                del self.ttfts[:2048]

    def snapshot(self) -> dict[str, int]:
        with self._lock:
            return dict(self.counters)

    def note_cleanup_failure(self) -> None:
        with self._lock:
            self.cleanup_failures += 1


class _OfferOutcome:
    """Completion signal for one scheduled put_nowait handoff."""

    __slots__ = ("done", "ok")

    def __init__(self) -> None:
        self.done = threading.Event()
        self.ok = False


class Engine:
    """Owns the backend and the dedicated worker thread."""

    def __init__(
        self,
        config: BrimConfig,
        backend: InferenceBackend,
        *,
        metrics: Metrics | None = None,
    ) -> None:
        self.config = config
        self.backend = backend
        self.metrics = metrics or Metrics()
        self._loop: asyncio.AbstractEventLoop | None = None

        self._ingress: queue.Queue[Session] = queue.Queue(
            maxsize=config.max_queued_sessions
        )
        self._accepting = True
        self._state_lock = threading.Lock()

        self._stop_requested = threading.Event()
        self._worker: threading.Thread | None = None
        self._worker_exited = threading.Event()
        self._current: Session | None = None
        self._current_done = threading.Event()
        self._current_done.set()

        # Last MLX/memory fields published by the worker (worker thread only
        # writes; loop thread reads for /metrics).
        self.backend_memory: dict[str, float] = {}

        # Backend load runs on the worker thread (spec §6): startup waits on
        # load_done; load failures surface loudly instead of silently
        # falling back.
        self.load_done = threading.Event()
        self.load_error: Exception | None = None
        self.model_info = None  # cached ModelInfo from the worker

    # -- lifecycle ---------------------------------------------------------

    def start(self, loop: asyncio.AbstractEventLoop) -> None:
        self._loop = loop
        self._worker = threading.Thread(
            target=self._run, name="brim-inference-worker", daemon=False
        )
        self._worker.start()

    @property
    def current_session(self) -> Session | None:
        with self._state_lock:
            return self._current

    @property
    def queued_sessions(self) -> int:
        return self._ingress.qsize()

    @property
    def accepting(self) -> bool:
        with self._state_lock:
            return self._accepting

    def can_admit(self) -> bool:
        """Ingress capacity check (called on the loop thread only)."""
        return self._ingress.qsize() < self.config.max_queued_sessions

    def create_session(self, request: ChatMessages, stream: bool) -> Session:
        session = Session(id=new_session_id(), request=request, stream=stream)
        session.mark(SessionState.ADMITTED)
        self.metrics.inc("sessions_admitted_total")
        return session

    def submit(self, session: Session) -> asyncio.Future:
        """Enqueue an admitted session; returns its preflight future.

        Called on the loop thread. Raises ``queue.Full`` only if admission
        raced past ``can_admit`` (callers pre-check and return 429).
        """
        assert self._loop is not None
        session.preflight_future = self._loop.create_future()
        session.mark(SessionState.QUEUED)
        self._ingress.put_nowait(session)
        return session.preflight_future

    def stop(self) -> None:
        """Shutdown sequence (spec §7.6). Called on the loop thread."""
        with self._state_lock:
            self._accepting = False
        self._stop_requested.set()

        # Cancel queued sessions: tombstone + resolve pending preflights 503.
        while True:
            try:
                session = self._ingress.get_nowait()
            except queue.Empty:
                break
            self._skip_queued(session, "server shutting down")

        # Grace period for the active session, then cancel.
        if not self._current_done.wait(timeout=self.config.shutdown_grace_seconds):
            with self._state_lock:
                current = self._current
            if current is not None:
                current.cancel()
                self._current_done.wait(timeout=2.0)

        # Worker closes the backend on its own thread, then exits.
        self._worker_exited.wait(timeout=self.config.shutdown_grace_seconds + 5.0)
        worker = self._worker
        if worker is not None and worker.is_alive():
            worker.join(timeout=2.0)

    # -- worker-side internals ---------------------------------------------

    def _skip_queued(self, session: Session, reason: str) -> None:
        """Tombstone a queued session (shutdown or pre-admission cancel)."""
        if session.finalize(SessionState.CANCELLED):
            self.metrics.inc("sessions_cancelled_total")
        session.cancel()
        self._resolve_preflight(session, ShutdownMarker())
        self._emit_nowait(
            session,
            EngineErrorEvent(
                message=reason, error_type="shutdown", code="shutting_down",
                session_id=session.id,
            ),
        )

    def _resolve_preflight(self, session: Session, result: object) -> None:
        loop = self._loop
        future = session.preflight_future
        if loop is None or future is None or future.done():
            return

        def _set() -> None:
            if future.done():
                return
            try:
                future.set_result(result)
            except asyncio.InvalidStateError:
                pass

        try:
            loop.call_soon_threadsafe(_set)
        except RuntimeError:
            # Loop already closed (brutal teardown): nothing to wake.
            pass

    def _emit_nowait(self, session: Session, event: object) -> None:
        """Best-effort, non-blocking delivery for terminal error events."""
        loop = self._loop
        if loop is None:
            return

        def _put() -> None:
            try:
                session.outbound.put_nowait(event)
            except asyncio.QueueFull:
                pass  # route is going away; never block cleanup on delivery

        try:
            loop.call_soon_threadsafe(_put)
        except RuntimeError:
            pass

    def _emit(self, session: Session, event: object) -> bool:
        """Backpressured delivery of one event (Addendum A3).

        Returns True when delivered, False when cancelled/shutdown forced an
        abandon. Deadlock-free: bounded waits only, cancellation-checked.
        """
        loop = self._loop
        assert loop is not None
        while True:
            if session.cancelled:
                return False
            if not session.space_available.is_set():
                # Queue full: short wait, re-checking cancellation/shutdown.
                session.space_available.wait(_BACKPRESSURE_POLL_SECONDS)
                continue
            outcome = _OfferOutcome()

            def _put() -> None:
                try:
                    session.outbound.put_nowait(event)
                    outcome.ok = True
                except asyncio.QueueFull:
                    session.space_available.clear()
                finally:
                    outcome.done.set()

            try:
                loop.call_soon_threadsafe(_put)
            except RuntimeError:
                return False
            while not outcome.done.wait(_BACKPRESSURE_POLL_SECONDS):
                if session.cancelled:
                    return False
            if outcome.ok:
                return True
            # Full: space_available is now cleared; the route sets it again
            # after its next get(). Loop and re-check cancellation.

    def _run(self) -> None:
        try:
            try:
                self.backend.load()
                self.model_info = self.backend.model_info()
            except Exception as exc:
                self.load_error = exc
                logger.exception("backend load failed")
                self.metrics.inc("fatal_failures_total")
                with self._state_lock:
                    self._accepting = False
                return
            finally:
                self.load_done.set()
            while True:
                stopping = self._stop_requested.is_set()
                try:
                    session = self._ingress.get(timeout=_WORKER_POLL_SECONDS)
                except queue.Empty:
                    if stopping and self._ingress.empty():
                        return
                    continue
                if stopping and not session.finalized and not session.started:
                    # Shutdown skips queued-before-preflight sessions.
                    self._skip_queued(session, "server shutting down")
                    continue
                self._process(session)
                self._current_done.set()
                if self._stop_requested.is_set() and self._ingress.empty():
                    return
        finally:
            try:
                self.backend.close()
            except Exception:
                logger.exception("backend close failed during shutdown")
                self.metrics.note_cleanup_failure()
            self._worker_exited.set()

    # -- session processing (worker thread) --------------------------------

    def _process(self, session: Session) -> None:
        with self._state_lock:
            self._current = session
        self._current_done.clear()
        try:
            if session.cancelled or session.finalized:
                self._finalize_cancelled(session)
                return

            session.mark(SessionState.PREPARING)
            session.started_at = time.monotonic()
            try:
                pre = self.backend.preflight(session.request)
            except BackendFailure as exc:
                self._finalize_failed(session, exc)
                return
            except Exception as exc:  # defensive: backend contract violation
                self._finalize_failed(
                    session,
                    BackendFailure(f"backend preflight error: {exc}", fatal=False),
                )
                return

            session.prompt_tokens = pre.prompt_tokens
            self._resolve_preflight(session, pre)

            if session.cancelled:
                self._finalize_cancelled(session)
                return
            if not pre.ok:
                # Context limit or documented preflight rejection: no SSE
                # stream has started; the route maps this to 400/413.
                if session.finalize(SessionState.REJECTED):
                    self.metrics.inc("sessions_rejected_total")
                return

            self._generate(session)
        finally:
            with self._state_lock:
                if self._current is session:
                    self._current = None
            self._current_done.set()

    def _generate(self, session: Session) -> None:
        session.mark(SessionState.RUNNING)
        gen = self.backend.stream(session.request)
        completed = False
        failed: BackendFailure | None = None
        try:
            for event in gen:
                # Cancellation between generated tokens.
                if session.cancelled:
                    break
                if isinstance(event, ContentDelta):
                    if not self._emit(session, event):
                        break
                elif isinstance(event, Completion):
                    record_completion(session, event)
                    completed = True
                    session.mark(SessionState.COMPLETING)
                    self._emit(session, event)
                    self.metrics.inc(
                        "tokens_generated_total", by=event.stats.generation_tokens
                        if event.stats and event.stats.generation_tokens
                        else 0
                    )
                    break
                else:  # pragma: no cover - defensive
                    failed = BackendFailure(
                        f"backend emitted unknown event {event!r}"
                    )
                    break
        except BackendFailure as exc:
            failed = exc
        except Exception as exc:  # noqa: BLE001 — worker must never die
            failed = BackendFailure(f"backend stream error: {exc}")
        finally:
            # Deterministic generator cleanup on every path.
            try:
                gen.close()
            except Exception:
                logger.exception("generator close failed")
                self.metrics.note_cleanup_failure()
            self._post_generate(session, completed=completed, failure=failed)

    def _post_generate(
        self, session: Session, *, completed: bool, failure: BackendFailure | None
    ) -> None:
        try:
            self.backend_memory = self.backend.memory_fields()  # type: ignore[attr-defined]
        except Exception:
            self.backend_memory = {}
        if failure is not None:
            self._finalize_failed(session, failure)
            return
        if completed and not session.cancelled:
            if session.finalize(SessionState.DONE):
                self.metrics.inc("sessions_done_total")
            return
        self._finalize_cancelled(session)

    def _finalize_cancelled(self, session: Session) -> None:
        if session.finalize(SessionState.CANCELLED):
            self.metrics.inc("sessions_cancelled_total")
        # Wake a route still waiting on preflight (disconnect while queued).
        if session.preflight_future is not None and not session.preflight_future.done():
            self._resolve_preflight(session, CancelledMarker())
        self._emit_nowait(
            session,
            EngineErrorEvent(
                message="session cancelled",
                error_type="cancelled",
                code="cancelled",
                session_id=session.id,
            ),
        )

    def _finalize_failed(self, session: Session, failure: BackendFailure) -> None:
        if failure.fatal:
            self.metrics.inc("fatal_failures_total")
            with self._state_lock:
                self._accepting = False
        if session.finalize(SessionState.FAILED):
            self.metrics.inc("sessions_failed_total")
        # Wake a route still waiting on preflight with a sanitized marker;
        # routes already streaming receive the SSE error event instead.
        if session.preflight_future is not None and not session.preflight_future.done():
            self._resolve_preflight(
                session, BackendFailureInfo(failure.message, failure.code)
            )
        # Sanitized message only; details stay in server-side logs.
        self._emit_nowait(
            session,
            EngineErrorEvent(
                message=failure.message or "backend failure",
                error_type="backend_error",
                code=failure.code,
                session_id=session.id,
            ),
        )
        logger.error("session %s failed: %s", session.id, failure.message)
