"""Targeted regression tests for Archie's Mode B review findings (PR #2).

One focused test (or group) per confirmed finding, 1–8:

1.  worker.py: production session outbound queue is bounded by
    ``config.session_buffer_events`` and the worker pauses (no loss)
    when a consumer is absent.
2.  mlx_backend.py + m0_bench.py: the terminal GenerationResponse's final
    text segment is emitted BEFORE the Completion / captured before break.
3.  worker.py: terminal SSE errors are delivered even when the outbound
    queue is full, and error messages are sanitized (stable strings +
    session id only; raw exception text never reaches clients).
4.  worker.py: session activation and shutdown synchronize under one lock;
    a session dequeued after the stop flag is never run.
5.  mlx_backend.py: ``make_sampler`` imports from ``mlx_lm.sample_utils``
    and sampler failures surface explicitly (no silent greedy fallback).
6.  macos_mem.py: exact XNU ``vm_statistics64`` layout, count 40, and an
    explicit ``c_size_t`` restype on ``os_proc_available_memory``.
7.  mlx_backend.py: peak_memory stored in bytes, working set exported,
    ``mx.synchronize()`` after ``gen.close()``, abnormal-cache-clear hook
    invoked by the worker.
8.  macos_mem.py: ``xsu_used`` returned directly (bytes) and the PyObjC
    ``thermalState()`` getter call form.

All mlx/mlx_lm/Foundation dependencies are faked via ``sys.modules`` so
these run on Debian Linux aarch64 CI.
"""

from __future__ import annotations

import asyncio
import ctypes
import importlib.util
import sys
import time
import types
from pathlib import Path
from types import SimpleNamespace

import pytest

from brim.backends.base import (
    BackendFailure,
    ChatMessages,
    Completion,
    ContentDelta,
)
from brim.backends.mock import MockBackend
from brim.engine.session import (
    BackendFailureInfo,
    EngineErrorEvent,
    SessionState,
    ShutdownMarker,
)
from brim.engine.worker import Engine
from brim.telemetry import macos_mem

from tests.conftest import make_config, wait_until


def _request(
    max_tokens: int = 8,
    content: str = "hello brim",
    temperature: float | None = None,
    top_p: float | None = None,
) -> ChatMessages:
    return ChatMessages(
        messages=(("user", content),),
        max_tokens=max_tokens,
        temperature=temperature,
        top_p=top_p,
    )


@pytest.fixture
def make_engine(loop_thread):
    created: list[Engine] = []

    def _make(backend=None, **overrides) -> tuple[Engine, MockBackend]:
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


async def _get_one(session, timeout: float = 5.0):
    event = await asyncio.wait_for(session.outbound.get(), timeout=timeout)
    session.space_available.set()
    return event


def _drain_nowait(loop_thread, session):
    async def _drain():
        events = []
        while not session.outbound.empty():
            events.append(session.outbound.get_nowait())
        return events

    return loop_thread.run(_drain())


def _future_result(loop_thread, future):
    async def _read():
        return future.result()

    return loop_thread.run(_read())


# -- fix 1: bounded production outbound queue --------------------------------


def test_production_session_queue_is_bounded(loop_thread, make_engine):
    engine, _ = make_engine(session_buffer_events=7)
    session = engine.create_session(_request(max_tokens=4), stream=False)
    assert session.outbound.maxsize == 7
    # Default config bound applies too — never an unbounded queue.
    engine2, _ = make_engine()
    session2 = engine2.create_session(_request(max_tokens=4), stream=False)
    assert session2.outbound.maxsize == engine2.config.session_buffer_events


def test_worker_pauses_when_queue_full_no_consumer(loop_thread, make_engine):
    """Backpressure through the production factory: with no consumer the
    worker pauses at the bound, loses nothing, and completes once drained."""
    backend = MockBackend(token_delay=0.01)
    engine, _ = make_engine(backend=backend, session_buffer_events=4)
    session, _future = submit(engine, max_tokens=30)
    assert session.outbound.maxsize == 4
    assert wait_until(lambda: session.outbound.qsize() == 4), "queue never filled"
    assert not session.finalized  # worker paused, not failed
    time.sleep(0.2)
    assert session.outbound.qsize() == 4  # stays capped
    assert not session.finalized
    events = consume(loop_thread, session, timeout=10.0)
    deltas = [e for e in events if isinstance(e, ContentDelta)]
    completions = [e for e in events if isinstance(e, Completion)]
    assert len(deltas) == 30  # no token loss
    assert len(completions) == 1
    assert wait_until(lambda: session.state == SessionState.DONE)
    assert session.cleanups == 1


# -- fixes 2, 5, 7: mocked MlxBackend (fake mlx / mlx_lm modules) ------------


class _FakeTokenizer:
    chat_template = "chatml"

    def apply_chat_template(
        self, messages, add_generation_prompt=True, tokenize=False
    ):
        return "RENDERED:" + "|".join(m["role"] for m in messages)

    def encode(self, text):
        return [1, 2, 3]


class _FakeSampler:
    """Sentinel sampler object."""


class _Resp:
    """Stand-in for mlx_lm GenerationResponse."""

    def __init__(
        self,
        text="",
        finish_reason=None,
        prompt_tokens=3,
        generation_tokens=0,
        prompt_tps=100.0,
        generation_tps=50.0,
        peak_memory=None,
    ):
        self.text = text
        self.finish_reason = finish_reason
        self.prompt_tokens = prompt_tokens
        self.generation_tokens = generation_tokens
        self.prompt_tps = prompt_tps
        self.generation_tps = generation_tps
        self.peak_memory = peak_memory


def _install_fake_mlx(
    monkeypatch,
    *,
    with_sample_utils=True,
    responses=(),
    device_info=None,
    sampler_factory=None,
):
    """Install fake mlx / mlx.core / mlx_lm ( / mlx_lm.sample_utils) modules.

    Returns (record, gen): ``record`` collects calls; ``gen`` is the fake
    generator returned by stream_generate (with a ``closed`` counter).
    """
    record: dict = {
        "calls": [],
        "sampler_args": None,
        "stream_kwargs": None,
        "memory_limit": 0,
    }
    mx = types.ModuleType("mlx")
    core = types.ModuleType("mlx.core")
    info = dict(device_info or {})

    def set_cache_limit(n):
        record["calls"].append(("set_cache_limit", n))

    def set_memory_limit(n):  # Stage B fix 2
        record["calls"].append(("set_memory_limit", n))
        record["memory_limit"] = n

    def get_memory_limit():  # Stage B fix 2
        return record["memory_limit"]

    def device_info():
        return dict(info)

    def get_active_memory():
        return 1_000

    def get_cache_memory():
        return 2_000

    def get_peak_memory():
        return 3_000

    def synchronize():
        record["calls"].append(("synchronize",))

    def clear_cache():
        record["calls"].append(("clear_cache",))

    for fn in (
        set_cache_limit,
        set_memory_limit,
        get_memory_limit,
        device_info,
        get_active_memory,
        get_cache_memory,
        get_peak_memory,
        synchronize,
        clear_cache,
    ):
        setattr(core, fn.__name__, fn)
    mx.core = core

    mlx_lm = types.ModuleType("mlx_lm")

    def load(model):
        record["calls"].append(("load", model))
        return object(), _FakeTokenizer()

    class _Gen:
        def __init__(self, responses):
            self.responses = list(responses)
            self.closed = 0

        def __iter__(self):
            return self

        def __next__(self):
            if not self.responses:
                raise StopIteration
            return self.responses.pop(0)

        def close(self):
            self.closed += 1
            record["calls"].append(("gen_close",))

    gen = _Gen(responses)

    def stream_generate(model, tokenizer, prompt, **kwargs):
        record["stream_kwargs"] = {"prompt": prompt, **kwargs}
        return gen

    mlx_lm.load = load
    mlx_lm.stream_generate = stream_generate

    if with_sample_utils:
        su = types.ModuleType("mlx_lm.sample_utils")

        def make_sampler(temp, top_p):
            record["sampler_args"] = (temp, top_p)
            if sampler_factory is not None:
                return sampler_factory(temp, top_p)
            return _FakeSampler()

        su.make_sampler = make_sampler
        mlx_lm.sample_utils = su
        monkeypatch.setitem(sys.modules, "mlx_lm.sample_utils", su)

    monkeypatch.setitem(sys.modules, "mlx", mx)
    monkeypatch.setitem(sys.modules, "mlx.core", core)
    monkeypatch.setitem(sys.modules, "mlx_lm", mlx_lm)
    if not with_sample_utils:
        monkeypatch.delitem(sys.modules, "mlx_lm.sample_utils", raising=False)
    return record, gen


def _make_mlx_backend(monkeypatch, **kwargs):
    from brim.backends.mlx_backend import MlxBackend

    record, gen = _install_fake_mlx(monkeypatch, **kwargs)
    config = make_config()
    backend = MlxBackend(config)
    backend.load()
    return backend, record, gen


def _call_index(calls, name):
    for i, call in enumerate(calls):
        if call[0] == name:
            return i
    raise AssertionError(f"call {name!r} not found in {calls}")


def test_mlx_backend_emits_final_text_and_reports_bytes(monkeypatch):
    """Fix 2 + 5 + 7 on MlxBackend: final text before Completion, sampler
    from sample_utils, peak_memory converted to bytes, gen.close() before
    mx.synchronize(), working set exported."""
    responses = [
        _Resp(text="mid "),
        _Resp(
            text=" tail",
            finish_reason="stop",
            generation_tokens=8,
            peak_memory=1.5,  # GB, process-wide
        ),
    ]
    backend, record, gen = _make_mlx_backend(
        monkeypatch,
        responses=responses,
        device_info={"max_recommended_working_set_size": 24 * 1024**3},
    )
    # Cache limit set BEFORE load (spec §6.2).
    assert ("load", backend._config.model) in record["calls"]
    assert ("set_cache_limit", backend._config.mlx_cache_limit_mb * 1024 * 1024) in (
        record["calls"]
    )
    assert _call_index(record["calls"], "set_cache_limit") < _call_index(
        record["calls"], "load"
    )

    events = list(
        backend.stream(_request(max_tokens=8, temperature=0.7, top_p=0.9))
    )
    deltas = [e for e in events if isinstance(e, ContentDelta)]
    completion = events[-1]
    assert isinstance(completion, Completion)
    # Fix 2: the terminal response's text segment is emitted BEFORE the
    # Completion — nothing silently truncated.
    assert [d.text for d in deltas] == ["mid ", " tail"]
    assert completion.finish_reason == "stop"
    # Fix 5: sampler came from mlx_lm.sample_utils with the request params.
    assert record["sampler_args"] == (0.7, 0.9)
    assert record["stream_kwargs"]["sampler"] is not None
    assert record["stream_kwargs"]["prompt"].startswith("RENDERED:")
    # Fix 7: peak_memory (GB) converted to bytes.
    assert completion.stats.peak_memory_bytes == int(1.5 * 1e9)
    assert completion.stats.generation_tokens == 8
    # Fix 7: gen.close() happened, and mx.synchronize() ran after it.
    assert gen.closed == 1
    assert _call_index(record["calls"], "gen_close") < _call_index(
        record["calls"], "synchronize"
    )
    # Fix 7: working set exported through memory_fields.
    fields = backend.memory_fields()
    assert fields["mx_max_recommended_working_set_bytes"] == float(24 * 1024**3)
    assert fields["mx_peak_bytes"] == 3000.0
    # Fix 7: abnormal-cleanup hook clears the cache.
    backend.clear_cache_after_abnormal_cleanup()
    assert ("clear_cache",) in record["calls"]


def test_mlx_sampler_import_failure_is_fatal(monkeypatch):
    """Fix 5: a pinned mlx-lm without ``mlx_lm.sample_utils`` must surface
    as a fatal BackendFailure — never a silent greedy fallback."""
    backend, _record, _gen = _make_mlx_backend(
        monkeypatch, with_sample_utils=False
    )
    with pytest.raises(BackendFailure) as excinfo:
        list(backend.stream(_request(max_tokens=4, temperature=0.7)))
    assert excinfo.value.code == "sampler_unavailable"
    assert excinfo.value.fatal is True


def test_mlx_sampler_creation_failure_surfaces(monkeypatch):
    """Fix 5: a rejected parameter combination is a request-level failure
    with a stable code, not a silent fallback."""

    def _boom(temp, top_p):
        raise ValueError("invalid temperature")

    backend, _record, _gen = _make_mlx_backend(
        monkeypatch, sampler_factory=_boom
    )
    with pytest.raises(BackendFailure) as excinfo:
        list(backend.stream(_request(max_tokens=4, temperature=3.0)))
    assert excinfo.value.code == "sampler_error"
    assert excinfo.value.fatal is False


# -- fix 3: guaranteed + sanitized terminal error delivery -------------------


def test_terminal_error_displaces_content_when_queue_full(loop_thread, make_engine):
    """Deterministic core of fix 3: with the outbound queue at its bound,
    ``_emit_terminal`` makes room by discarding a queued content delta —
    the terminal event itself is never the one dropped."""
    engine, _ = make_engine(session_buffer_events=2)
    session = engine.create_session(_request(max_tokens=4), stream=False)

    async def _fill():
        session.outbound.put_nowait(ContentDelta(text="d0"))
        session.outbound.put_nowait(ContentDelta(text="d1"))

    loop_thread.run(_fill())
    assert session.outbound.qsize() == 2
    engine._emit_terminal(
        session,
        EngineErrorEvent(
            message="boom", error_type="backend_error",
            code="mock_midthread", session_id=session.id,
        ),
    )
    assert wait_until(lambda: not session.outbound.empty())
    events = _drain_nowait(loop_thread, session)
    errors = [e for e in events if isinstance(e, EngineErrorEvent)]
    assert len(errors) == 1
    assert errors[0].code == "mock_midthread"
    assert errors[0].session_id == session.id
    # A queued delta was displaced to make room — never the terminal.
    assert len(events) == 2
    assert isinstance(events[0], ContentDelta)
    assert isinstance(events[1], EngineErrorEvent)


def test_terminal_error_delivered_with_stalled_consumer(loop_thread, make_engine):
    """Integration side of fix 3: a slow/stalled consumer keeps the queue
    at its bound while the backend fails mid-stream — the terminal error
    still reaches the client instead of being silently dropped."""
    backend = MockBackend(token_delay=0.01, fail_at_deltas=(6,))
    engine, _ = make_engine(backend=backend, session_buffer_events=2)
    session, _future = submit(engine, max_tokens=30)
    events = consume(loop_thread, session, timeout=10.0, slow=0.03)
    errors = [e for e in events if isinstance(e, EngineErrorEvent)]
    assert len(errors) == 1
    assert errors[0].code == "mock_midthread"
    assert errors[0].session_id == session.id
    assert wait_until(lambda: session.finalized)
    assert session.state == SessionState.FAILED
    assert session.cleanups == 1


class _LeakyStreamBackend(MockBackend):
    """Raises a raw exception whose text contains sensitive path data."""

    def stream(self, request):
        yield ContentDelta(text="ok ")
        raise RuntimeError("/secret/model/path exploded mid-stream")


class _LeakyPreflightBackend(MockBackend):
    def preflight(self, request):
        raise RuntimeError("/secret/model/path exploded in preflight")


def test_stream_error_message_sanitized(loop_thread, make_engine):
    engine, _ = make_engine(backend=_LeakyStreamBackend())
    session, future = submit(engine, max_tokens=8)
    events = consume(loop_thread, session, timeout=10.0)
    errors = [e for e in events if isinstance(e, EngineErrorEvent)]
    assert len(errors) == 1
    assert errors[0].message == "backend stream error"
    assert errors[0].code == "backend_stream_error"
    assert errors[0].session_id == session.id
    assert "/secret" not in errors[0].message
    assert session.state == SessionState.FAILED
    assert session.cleanups == 1


def test_preflight_error_message_sanitized(loop_thread, make_engine):
    engine, _ = make_engine(backend=_LeakyPreflightBackend())
    session, future = submit(engine, max_tokens=8)
    assert wait_until(lambda: future.done())
    info = _future_result(loop_thread, future)
    assert isinstance(info, BackendFailureInfo)
    assert info.message == "backend preflight error"
    assert info.code == "backend_preflight_error"
    assert "/secret" not in info.message
    assert wait_until(lambda: session.finalized)
    events = _drain_nowait(loop_thread, session)
    errors = [e for e in events if isinstance(e, EngineErrorEvent)]
    assert len(errors) == 1
    assert errors[0].message == "backend preflight error"
    assert errors[0].code == "backend_preflight_error"
    assert session.state == SessionState.FAILED


# -- fix 4: shutdown / activation race ---------------------------------------


def test_stop_flag_skips_session_dequeued_after_shutdown(loop_thread, make_engine):
    """A session sitting in ingress while the worker is busy must never run
    once the stop flag is set — even though stop()'s ingress drain has not
    (yet) reached it: the worker re-checks after every dequeue."""
    backend = MockBackend(token_delay=0.02)
    engine, _ = make_engine(backend=backend)
    active, _active_future = submit(engine, max_tokens=60)
    assert wait_until(lambda: engine.current_session is active)
    queued, queued_future = submit(engine, max_tokens=8)
    # Shutdown begins while the worker is busy: flag set under the same
    # lock _process uses, but WITHOUT stop()'s ingress drain, so the worker
    # itself dequeues the queued session after the flag is set.
    with engine._state_lock:
        engine._stop_requested.set()
    events = consume(loop_thread, active, timeout=10.0)
    assert any(isinstance(e, Completion) for e in events)
    assert wait_until(lambda: queued.finalized, timeout=5.0)
    assert queued.state == SessionState.CANCELLED
    assert queued.cleanups == 1
    assert backend.streams_started == 1  # the queued session never ran
    assert wait_until(lambda: queued_future.done())
    assert isinstance(_future_result(loop_thread, queued_future), ShutdownMarker)
    assert wait_until(lambda: not queued.outbound.empty())
    queued_events = _drain_nowait(loop_thread, queued)
    shutdown_errors = [
        e for e in queued_events if isinstance(e, EngineErrorEvent)
    ]
    assert len(shutdown_errors) == 1
    assert shutdown_errors[0].code == "shutting_down"


def test_process_activation_is_atomic_with_shutdown_flag(loop_thread, make_engine):
    """_process must decide skip-vs-activate under the same lock the stop
    flag is set under: with the flag set, it skips without activating."""
    engine, backend = make_engine()

    async def _make_queued():
        session = engine.create_session(_request(max_tokens=4), stream=False)
        session.preflight_future = asyncio.get_running_loop().create_future()
        session.mark(SessionState.QUEUED)
        return session

    session = loop_thread.run(_make_queued())
    with engine._state_lock:
        engine._stop_requested.set()
    engine._process(session)  # must NOT activate or touch the backend
    assert session.finalized
    assert session.state == SessionState.CANCELLED
    assert backend.streams_started == 0
    assert backend.preflights == 0
    assert engine.current_session is None
    assert wait_until(lambda: session.preflight_future.done())
    assert isinstance(
        _future_result(loop_thread, session.preflight_future), ShutdownMarker
    )


# -- fix 7 (worker side): abnormal-cache-clear hook --------------------------


class _CleanupHookBackend(MockBackend):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.abnormal_cleanups = 0

    def clear_cache_after_abnormal_cleanup(self):
        self.abnormal_cleanups += 1


def test_worker_invokes_abnormal_cleanup_hook_on_cancel_and_error(
    loop_thread, make_engine
):
    backend = _CleanupHookBackend(token_delay=0.02, fail_at_deltas=(10,))
    engine, _ = make_engine(backend=backend)

    # Cancelled running session -> hook invoked.
    session, _future = submit(engine, max_tokens=100)
    first = loop_thread.run(_get_one(session))
    assert isinstance(first, ContentDelta)
    assert wait_until(lambda: engine.current_session is session)
    session.cancel()
    assert wait_until(lambda: session.finalized, timeout=5.0)
    assert session.state == SessionState.CANCELLED
    assert backend.abnormal_cleanups == 1

    # Failed session -> hook invoked.
    failing, _failing_future = submit(engine, max_tokens=30)
    events = consume(loop_thread, failing, timeout=10.0)
    assert any(isinstance(e, EngineErrorEvent) for e in events)
    assert wait_until(lambda: failing.finalized)
    assert backend.abnormal_cleanups == 2

    # Normal completion -> hook NOT invoked.
    normal, _normal_future = submit(engine, max_tokens=4)
    events = consume(loop_thread, normal, timeout=10.0)
    assert any(isinstance(e, Completion) for e in events)
    assert wait_until(lambda: normal.finalized)
    assert normal.state == SessionState.DONE
    assert backend.abnormal_cleanups == 2


# -- fixes 6, 8: macos_mem mocked ABI probes ---------------------------------


def test_vm_statistics64_layout_matches_xnu():
    """Fix 6: exact 25-field XNU layout -> sizeof 160, count 40."""
    fields = macos_mem._VmStatistics64Data._fields_
    names = [name for name, _ in fields]
    types = dict(fields)
    assert len(fields) == 25
    # First four counters are natural_t (uint32).
    assert names[:4] == [
        "free_count",
        "active_count",
        "inactive_count",
        "wire_count",
    ]
    for name in names[:4]:
        assert types[name] is ctypes.c_uint32
    # purgeable/speculative are natural_t (uint32), NOT uint64.
    assert types["purgeable_count"] is ctypes.c_uint32
    assert types["speculative_count"] is ctypes.c_uint32
    # rev2 tail fields present.
    assert types["total_uncompressed_pages_in_compressor"] is ctypes.c_uint64
    assert types["swapped_count"] is ctypes.c_uint64
    assert names[-1] == "swapped_count"
    # aligned(8) layout: 160 bytes => HOST_VM_INFO64_COUNT == 40.
    assert ctypes.sizeof(macos_mem._VmStatistics64Data) == 160
    assert macos_mem._HOST_VM_INFO64_COUNT == 40


def test_swap_used_is_bytes_not_pages():
    """Fix 8: xsw_usage.xsu_used is already bytes — no pagesize multiply."""
    usage = macos_mem._SwapUsage(xsu_used=3_000_000_000, xsu_pagesize=16384)
    assert macos_mem._swap_used_bytes(usage) == 3_000_000_000


def test_os_proc_available_memory_size_t_restype():
    """Fix 6: explicit c_size_t restype — no 64-bit truncation to C int."""

    class _FakeCFunc:
        def __init__(self, value):
            self.restype = None
            self._value = value

        def __call__(self):
            return self._value

    class _FakeLib:
        def __init__(self, value):
            self.os_proc_available_memory = _FakeCFunc(value)

    lib = _FakeLib(5 * 1024**3)  # > 4 GiB: would truncate under a C int ABI
    assert macos_mem._available_memory_from(lib) == 5368709120
    assert lib.os_proc_available_memory.restype is ctypes.c_size_t
    assert macos_mem._available_memory_from(_FakeLib(0)) is None


def test_thermal_state_pyobjc_call_form(monkeypatch):
    """Fix 8: the PyObjC getter call form is thermalState() (a bridged
    method call), not .thermalState.rawValue attribute access."""

    class _Info:
        def thermalState(self):
            return 2  # kOSThermalPressurePointSerious

    class _NSProcessInfo:
        @staticmethod
        def processInfo():
            return _Info()

    foundation = types.ModuleType("Foundation")
    foundation.NSProcessInfo = _NSProcessInfo
    monkeypatch.setitem(sys.modules, "Foundation", foundation)
    assert macos_mem._thermal_state_pyobjc() == "serious"
    # Direct helper form too.
    assert macos_mem._thermal_state_from(foundation) == "serious"


def test_thermal_state_failure_returns_none(monkeypatch):
    class _Boom:
        @staticmethod
        def processInfo():
            raise RuntimeError("pyobjc unavailable")

    foundation = types.ModuleType("Foundation")
    foundation.NSProcessInfo = _Boom
    monkeypatch.setitem(sys.modules, "Foundation", foundation)
    assert macos_mem._thermal_state_pyobjc() is None


# -- fix 2 (benchmark side): stock target final text --------------------------


def _load_m0_bench():
    path = Path(__file__).resolve().parent.parent / "benchmarks" / "m0_bench.py"
    spec = importlib.util.spec_from_file_location("m0_bench_under_test", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_run_stock_captures_final_text_segment(monkeypatch):
    """The stock benchmark loop must capture the terminal response's text
    before breaking — matching MlxBackend.stream() (no output loss)."""
    m0 = _load_m0_bench()
    mlx_lm = types.ModuleType("mlx_lm")
    mlx_lm.load = lambda model: (object(), _FakeTokenizer())

    def stream_generate(model, tokenizer, prompt, max_tokens=8):
        yield _Resp(text="mid ")
        yield _Resp(text="FINAL", finish_reason="stop", generation_tokens=8)

    mlx_lm.stream_generate = stream_generate
    monkeypatch.setitem(sys.modules, "mlx_lm", mlx_lm)
    # run_stock also snapshots mlx.core allocator memory (Stage B fix 4).
    mlx = types.ModuleType("mlx")
    core = types.ModuleType("mlx.core")
    core.get_active_memory = lambda: 1_000
    core.get_cache_memory = lambda: 2_000
    core.get_peak_memory = lambda: 3_000
    mlx.core = core
    monkeypatch.setitem(sys.modules, "mlx", mlx)
    monkeypatch.setitem(sys.modules, "mlx.core", core)

    args = SimpleNamespace(model="fake-model", warmup=0, runs=1, max_tokens=8)
    samples = m0.run_stock(args, {"short~128": "prompt text"})
    assert len(samples) == 1
    assert samples[0]["output_text"] == "mid FINAL"
    assert samples[0]["output_text"].endswith("FINAL")
    assert samples[0]["generation_tokens"] == 8


# -- re-check fix 1 (top_p), fix 2 (terminal race), fix 3 (required bound) ----


def test_mlx_sampler_omitted_top_p_normalized_to_one(monkeypatch):
    """Re-check fix 5: ``temperature > 0`` with omitted ``top_p`` must call
    ``make_sampler(0.7, 1.0)`` — never raise TypeError/sampler_error."""
    backend, record, _gen = _make_mlx_backend(
        monkeypatch,
        responses=[
            _Resp(text="hi", finish_reason="stop", generation_tokens=1)
        ],
    )
    events = list(backend.stream(_request(max_tokens=4, temperature=0.7)))
    assert record["sampler_args"] == (0.7, 1.0)  # omitted top_p -> 1.0
    assert record["stream_kwargs"]["sampler"] is not None
    assert isinstance(events[-1], Completion)


def test_session_requires_positive_outbound_maxsize():
    """Re-check fix 3: the queue bound is a required, positive int — a
    Session can never exist unbounded or with a nonpositive maxsize."""
    from brim.engine.session import Session

    with pytest.raises(ValueError):
        Session(
            id="s-zero", request=_request(), stream=False, outbound_maxsize=0
        )
    with pytest.raises(ValueError):
        Session(
            id="s-neg", request=_request(), stream=False, outbound_maxsize=-3
        )
    # Required: constructing without it fails.
    with pytest.raises(TypeError):
        Session(id="s-missing", request=_request(), stream=False)
    # And a valid bound still works.
    ok = Session(
        id="s-ok", request=_request(), stream=False, outbound_maxsize=4
    )
    assert ok.outbound.maxsize == 4


def test_heartbeat_before_pending_terminal_still_delivers_error(
    loop_thread, make_engine
):
    """Re-check fix 2 (the race): a session is finalized while the terminal
    error callback is still pending on the loop, and a heartbeat fires
    first — the real consumption loop must still deliver the error. The
    old ``finalized and outbound.empty()`` check ended the stream right
    at the first heartbeat and dropped the sole error event."""
    from brim.engine.worker import Metrics
    from brim.server.app import _consume_events

    engine, _ = make_engine(
        session_buffer_events=4, heartbeat_seconds=0.05
    )
    session = engine.create_session(_request(max_tokens=4), stream=False)
    # Worker side has finalized (e.g. _finalize_failed ran) but the
    # terminal callback has not been scheduled yet — the exact window the
    # old check raced.
    session.finalize(SessionState.FAILED)
    error = EngineErrorEvent(
        message="boom",
        error_type="backend_error",
        code="mock_midthread",
        session_id=session.id,
    )

    async def scenario():
        gen = _consume_events(session, engine.config, Metrics())
        # 1. Heartbeat fires first: finalized + empty queue + no flag —
        #    the stream must NOT end here.
        first = await gen.__anext__()
        assert first is None  # heartbeat tick
        # 2. Only now is the terminal callback scheduled (the pending
        #    delivery the old check never waited for).
        engine._emit_terminal(session, error)
        return await gen.__anext__()

    delivered = loop_thread.run(scenario(), timeout=10.0)
    assert isinstance(delivered, EngineErrorEvent)
    assert delivered.code == "mock_midthread"
    assert delivered.session_id == session.id


def test_consume_ends_after_definitive_terminal_delivery_failure(
    loop_thread, make_engine
):
    """Re-check fix 2 (the flag): when enqueue fails even after the
    displacement retries, the event-loop-owned terminal_delivery_failed
    flag is set and the consumption loop ends the stream instead of
    heartbeating forever."""
    from brim.engine.worker import Metrics
    from brim.server.app import _consume_events

    engine, _ = make_engine(
        session_buffer_events=4, heartbeat_seconds=0.05
    )
    session = engine.create_session(_request(max_tokens=4), stream=False)
    # Make enqueue fail after all retries. Unreachable single-threaded
    # otherwise (a displacement always frees room), so this exercises the
    # documented failure branch directly.
    def _never(_event):
        raise asyncio.QueueFull

    session.outbound.put_nowait = _never  # type: ignore[method-assign]

    engine._emit_terminal(
        session,
        EngineErrorEvent(
            message="boom",
            error_type="backend_error",
            code="mock_midthread",
            session_id=session.id,
        ),
    )
    assert wait_until(lambda: session.terminal_delivery_failed)

    async def scenario():
        gen = _consume_events(session, engine.config, Metrics())
        with pytest.raises(StopAsyncIteration):
            await gen.__anext__()

    loop_thread.run(scenario(), timeout=10.0)
