"""Engine-level lifecycle tests (spec §7, checklist items 4, 10–13, 16, 17).

These drive the Engine directly against MockBackend on a background event
loop, so cancellation, backpressure, and cleanup can be observed without
HTTP-client disconnect limitations.
"""

from __future__ import annotations

import asyncio
import time

import pytest

from brim.backends.base import ChatMessages, Completion, ContentDelta
from brim.backends.mock import MockBackend
from brim.config import BrimConfig
from brim.engine.session import (
    CancelledMarker,
    EngineErrorEvent,
    SessionState,
    ShutdownMarker,
)
from brim.engine.worker import Engine

from tests.conftest import make_config, wait_until


def _request(max_tokens: int = 8, content: str = "hello brim") -> ChatMessages:
    return ChatMessages(
        messages=(("user", content),),
        max_tokens=max_tokens,
        temperature=None,
        top_p=None,
    )


@pytest.fixture
def make_engine(loop_thread):
    created: list[Engine] = []

    def _make(backend: MockBackend | None = None, **overrides) -> tuple[Engine, MockBackend]:
        config = make_config(**overrides)
        if backend is None:
            backend = MockBackend(context_limit=config.max_context_tokens)
        engine = Engine(config, backend)
        engine.start(loop_thread.loop)
        assert wait_until(engine.load_done.is_set), "backend load timed out"
        assert engine.load_error is None
        created.append(engine)
        return engine, backend

    yield _make
    for engine in created:
        if engine._worker is not None and engine._worker.is_alive():
            engine.stop()


def submit(engine: Engine, max_tokens: int = 8) -> tuple[object, asyncio.Future]:
    session = engine.create_session(_request(max_tokens=max_tokens), stream=False)
    future = engine.submit(session)
    return session, future


async def _consume(session, timeout: float = 10.0, slow: float = 0.0):
    events = []
    while True:
        try:
            event = await asyncio.wait_for(session.outbound.get(), timeout=timeout)
        except asyncio.TimeoutError:
            events.append(TimeoutError())
            break
        session.space_available.set()
        events.append(event)
        if isinstance(event, (Completion, EngineErrorEvent)):
            break
        if slow:
            await asyncio.sleep(slow)
    return events


def consume(loop_thread, session, **kwargs):
    return loop_thread.run(_consume(session, **kwargs))


# -- item 4: dedicated worker thread ---------------------------------------

def test_all_backend_calls_on_one_worker_thread(loop_thread, make_engine):
    engine, backend = make_engine()
    for _ in range(3):
        session, _future = submit(engine, max_tokens=4)
        events = consume(loop_thread, session)
        assert any(isinstance(e, Completion) for e in events)
    assert len(backend.thread_ids) == 1
    worker_id = engine._worker.ident
    assert worker_id in backend.thread_ids
    engine.stop()


# -- item 12: running cancellation ------------------------------------------

async def _get_one(session, timeout: float = 5.0):
    event = await asyncio.wait_for(session.outbound.get(), timeout=timeout)
    session.space_available.set()
    return event


def test_cancel_running_closes_stream_once_and_worker_recovers(
    loop_thread, make_engine
):
    backend = MockBackend(token_delay=0.03)
    engine, _ = make_engine(backend=backend)
    session, _future = submit(engine, max_tokens=100)
    first = loop_thread.run(_get_one(session))
    assert isinstance(first, ContentDelta)
    # Session is running; cancel mid-generation.
    assert wait_until(lambda: engine.current_session is session)
    session.cancel()
    rest = consume(loop_thread, session, timeout=5.0)
    terminal = [e for e in rest if isinstance(e, EngineErrorEvent)]
    assert terminal and terminal[0].code == "cancelled"
    assert backend.streams_cancelled == 1
    assert session.cleanups == 1
    assert session.state == SessionState.CANCELLED
    # Worker not poisoned: next session runs normally.
    next_session, _ = submit(engine, max_tokens=4)
    events = consume(loop_thread, next_session)
    assert any(isinstance(e, Completion) for e in events)
    assert wait_until(lambda: next_session.finalized)
    assert next_session.cleanups == 1


# -- item 11: queued cancellation (tombstone skip) --------------------------

def test_cancel_queued_skips_generation_and_frees_capacity(loop_thread, make_engine):
    backend = MockBackend(token_delay=0.02)
    engine, _ = make_engine(backend=backend)
    active, _future = submit(engine, max_tokens=60)
    assert wait_until(lambda: engine.current_session is active)
    queued, queued_future = submit(engine, max_tokens=8)
    queued.cancel()
    # Drain the active session; the queued one must never generate.
    events = consume(loop_thread, active, timeout=10.0)
    assert any(isinstance(e, Completion) for e in events)
    assert wait_until(lambda: queued.finalized, timeout=5.0)
    assert queued.state == SessionState.CANCELLED
    assert queued.cleanups == 1
    assert backend.streams_started == 1  # only the active session
    # Its pending preflight future resolved with a cancellation marker.
    assert queued_future.done()
    marker = loop_thread.run(asyncio.wait_for(queued_future, timeout=1.0))
    assert isinstance(marker, CancelledMarker)
    # Admission capacity is free again and the worker serves a new session.
    assert engine.can_admit()
    followup, _ = submit(engine, max_tokens=4)
    assert any(isinstance(e, Completion) for e in consume(loop_thread, followup))


# -- item 10: backpressure, no token loss -----------------------------------

def test_backpressure_pauses_without_token_loss(loop_thread, make_engine):
    backend = MockBackend(token_delay=0.01)
    engine, _ = make_engine(
        backend=backend, session_buffer_events=4, max_queued_sessions=2
    )
    session, _future = submit(engine, max_tokens=30)
    # Slow consumer: queue (4 slots) fills; worker must pause, not drop.
    events = consume(loop_thread, session, timeout=10.0, slow=0.05)
    deltas = [e for e in events if isinstance(e, ContentDelta)]
    completions = [e for e in events if isinstance(e, Completion)]
    assert len(deltas) == 30, "token loss under backpressure"
    assert len(completions) == 1
    assert wait_until(lambda: session.finalized)
    assert session.cleanups == 1
    assert session.state == SessionState.DONE


# -- item 13: cancellation while backpressured, no deadlock -------------------

def test_cancel_while_backpressured_no_deadlock(loop_thread, make_engine):
    backend = MockBackend(token_delay=0.01)
    engine, _ = make_engine(
        backend=backend, session_buffer_events=2, max_queued_sessions=2
    )
    session, _future = submit(engine, max_tokens=500)
    assert wait_until(lambda: engine.current_session is session)
    # Let the bounded queue fill; the worker is paused in _emit.
    time.sleep(0.2)
    session.cancel()
    # No consumer ever drains promptly; the worker must still finalize.
    assert wait_until(lambda: session.finalized, timeout=5.0), "worker deadlocked"
    assert session.cleanups == 1
    assert session.state == SessionState.CANCELLED
    assert backend.streams_cancelled == 1
    # The worker is free for the next session.
    followup, _ = submit(engine, max_tokens=4)
    assert any(isinstance(e, Completion) for e in consume(loop_thread, followup))


# -- item 16: cleanup exactly once on every terminal path ---------------------

def test_cleanup_exactly_once_all_paths(loop_thread, make_engine):
    engine, backend = make_engine()

    # Normal completion.
    done, _ = submit(engine, max_tokens=4)
    assert any(isinstance(e, Completion) for e in consume(loop_thread, done))
    assert wait_until(lambda: done.finalized)
    assert done.cleanups == 1 and done.state == SessionState.DONE

    # Cancellation while running.
    running, _ = submit(engine, max_tokens=500)
    first = loop_thread.run(_get_one(running))
    assert isinstance(first, ContentDelta)
    assert wait_until(lambda: engine.current_session is running)
    running.cancel()
    consume(loop_thread, running, timeout=5.0)
    assert wait_until(lambda: running.finalized, timeout=5.0)
    assert running.cleanups == 1 and running.state == SessionState.CANCELLED

    # Backend failure mid-generation.
    failing_backend = MockBackend(fail_at_deltas=(1,))
    engine2, _ = make_engine(backend=failing_backend)
    failed, _ = submit(engine2, max_tokens=8)
    events = consume(loop_thread, failed, timeout=5.0)
    assert any(isinstance(e, EngineErrorEvent) for e in events)
    assert failed.cleanups == 1 and failed.state == SessionState.FAILED

    # Disconnect-style cancellation before the worker starts.
    engine3, _ = make_engine()
    blocked, _ = submit(engine3, max_tokens=500)  # occupies the worker
    early, _ = submit(engine3, max_tokens=8)
    early.cancel()  # "client vanished while waiting"
    consume(loop_thread, blocked, timeout=5.0)
    assert wait_until(lambda: early.finalized, timeout=5.0)
    assert early.cleanups == 1 and early.state == SessionState.CANCELLED


# -- item 17: worker recovery after nonfatal failures ------------------------

def test_worker_recovery_after_injected_failures(loop_thread, make_engine):
    backend = MockBackend(fail_at_deltas=(1,))
    engine, _ = make_engine(backend=backend)
    for _ in range(2):
        failed, _ = submit(engine, max_tokens=8)
        events = consume(loop_thread, failed, timeout=5.0)
        assert any(isinstance(e, EngineErrorEvent) for e in events)
        assert failed.state == SessionState.FAILED
        # Heal the backend; the same worker must serve the next request.
        backend.fail_at_deltas = ()
        good, _ = submit(engine, max_tokens=4)
        assert any(isinstance(e, Completion) for e in consume(loop_thread, good))
        backend.fail_at_deltas = (1,)  # re-arm for the next iteration


# -- item 9 (engine level): queue saturation math -----------------------------

def test_queue_saturation_engine_level(loop_thread, make_engine):
    backend = MockBackend(token_delay=0.01)
    engine, _ = make_engine(
        backend=backend, max_queued_sessions=1, session_buffer_events=2
    )
    active, _ = submit(engine, max_tokens=500)
    assert wait_until(lambda: engine.current_session is active)
    queued, _ = submit(engine, max_tokens=4)
    time.sleep(0.1)
    assert engine.can_admit() is False
    import queue as _queue

    with pytest.raises(_queue.Full):
        engine.submit(engine.create_session(_request(4), stream=False))
    # Cleanup: cancel everything so the fixture stop is fast.
    active.cancel()
    queued.cancel()
    assert wait_until(lambda: active.finalized, timeout=5.0)


# -- item 18: shutdown states --------------------------------------------------

def test_shutdown_idle(loop_thread, make_engine):
    engine, backend = make_engine()
    engine.stop()
    assert engine._worker_exited.is_set()
    assert engine.accepting is False
    assert backend.closes == 1


def test_shutdown_while_running_cancels_active(loop_thread, make_engine):
    backend = MockBackend(token_delay=0.02)
    engine, _ = make_engine(
        backend=backend, shutdown_grace_seconds=0.3, session_buffer_events=2
    )
    session, _future = submit(engine, max_tokens=5000)
    assert wait_until(lambda: engine.current_session is session)
    started = time.monotonic()
    engine.stop()
    elapsed = time.monotonic() - started
    assert elapsed < 10.0, "shutdown deadlocked on the active session"
    assert session.state == SessionState.CANCELLED
    assert session.cleanups == 1
    assert backend.closes == 1


def test_shutdown_while_queued_resolves_pending_preflight(loop_thread, make_engine):
    backend = MockBackend(token_delay=0.02)
    engine, _ = make_engine(
        backend=backend, shutdown_grace_seconds=0.3, session_buffer_events=2
    )
    active, _ = submit(engine, max_tokens=5000)
    queued, queued_future = submit(engine, max_tokens=4)
    assert wait_until(lambda: engine.current_session is active)
    engine.stop()
    assert queued.state == SessionState.CANCELLED
    marker = loop_thread.run(asyncio.wait_for(queued_future, timeout=1.0))
    assert isinstance(marker, ShutdownMarker)
    assert active.state == SessionState.CANCELLED
    assert backend.closes == 1


def test_shutdown_while_backpressured_no_deadlock(loop_thread, make_engine):
    backend = MockBackend(token_delay=0.01)
    engine, _ = make_engine(
        backend=backend, shutdown_grace_seconds=0.3, session_buffer_events=2
    )
    session, _future = submit(engine, max_tokens=5000)
    assert wait_until(lambda: engine.current_session is session)
    time.sleep(0.2)  # bounded queue fills; worker paused in _emit
    started = time.monotonic()
    engine.stop()
    assert time.monotonic() - started < 10.0, "shutdown deadlocked under backpressure"
    assert session.state == SessionState.CANCELLED
    assert backend.closes == 1
