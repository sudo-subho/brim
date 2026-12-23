"""Targeted regression tests for the Stage B (M5) hardening fixes.

Fix 1: serve lock (flock), TCP pre-bind, pre-load memory admission.
Fix 2: mlx 0.33.0 memory controls (cache/memory limits, idle clear,
       prefill step) + brim_mx_memory_limit_bytes in /metrics.
Fix 3: macOS available_bytes via vm_statistics64 fallback.
Fix 4: m0_bench target-prefixed artifacts, incremental flush, stock
       ttft/mx fields, partial results surviving a mid-run failure.

mlx/mlx_lm are faked via sys.modules (pattern from test_mode_b_regression)
so everything runs on Debian Linux aarch64 CI.
"""

from __future__ import annotations

import importlib.util
import json
import os
import signal
import socket
import subprocess
import sys
import time
import types
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from brim.backends.base import BackendFailure, ChatMessages, Completion
from brim.backends.mock import MockBackend
from brim.backends.mlx_backend import (
    MlxBackend,
    estimate_model_bytes,
    pre_load_admission,
)
from brim.cli import acquire_serve_lock, bind_tcp_socket, build_parser
from brim.config import BrimConfig, ConfigError
from brim.engine.session import SessionState
from brim.engine.worker import Engine
from brim.server.app import create_app
from brim.telemetry import macos_mem

from tests.conftest import make_config, wait_until
from tests.test_cli_smoke import BRIM, REPO, _free_port, _wait_health
from tests.test_mode_b_regression import (
    _FakeTokenizer,
    _Resp,
    _consume,
    _install_fake_mlx,
    _request,
    submit,
)

GIB = 1024**3


# -- fix 1: serve lock --------------------------------------------------------


def test_serve_lock_is_exclusive_and_readable(tmp_path):
    lock = tmp_path / "serve.lock"
    fd, error = acquire_serve_lock(lock, host="127.0.0.1", port=8000)
    assert error is None and fd is not None
    try:
        # A second acquisition (separate file description, same process)
        # must fail non-blockingly with a readable reason naming the holder.
        fd2, error2 = acquire_serve_lock(lock, host="127.0.0.1", port=8001)
        assert fd2 is None
        assert "another brim serve holds the lock" in error2
        assert str(os.getpid()) in error2
        assert "127.0.0.1:8000" in error2
        assert str(lock) in error2
    finally:
        os.close(fd)
    # Released once the holder closes the fd: re-acquisition succeeds.
    fd3, error3 = acquire_serve_lock(lock, host="127.0.0.1", port=8002)
    assert error3 is None and fd3 is not None
    # The lockfile records the NEW holder's PID + bind address.
    content = lock.read_text()
    assert str(os.getpid()) in content
    assert "127.0.0.1:8002" in content
    os.close(fd3)


def test_serve_lock_allow_multiple_bypasses(tmp_path):
    lock = tmp_path / "serve.lock"
    fd, error = acquire_serve_lock(lock, host="127.0.0.1", port=8000)
    assert error is None
    try:
        fd2, error2 = acquire_serve_lock(
            lock, host="127.0.0.1", port=8001, allow_multiple=True
        )
        assert fd2 is None and error2 is None  # bypassed, no error
    finally:
        os.close(fd)


def test_serve_lock_unwritable_path_fails_closed(tmp_path):
    bad = tmp_path / "not-a-dir" / "serve.lock"
    bad.parent.write_text("occupied")  # parent exists as a FILE
    fd, error = acquire_serve_lock(bad, host="127.0.0.1", port=8000)
    assert fd is None
    assert "cannot create serve lock" in error


def test_bind_tcp_socket_prebinds_port():
    # The pre-bind's real guarantee: a port already served by a LIVE
    # (listening) server fails fast, BEFORE any model weights load.
    listener = socket.socket(family=socket.AF_INET, type=socket.SOCK_STREAM)
    listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    listener.bind(("127.0.0.1", 0))
    listener.listen(1)
    occupied = listener.getsockname()[1]
    try:
        with pytest.raises(OSError):
            bind_tcp_socket("127.0.0.1", occupied)
    finally:
        listener.close()

    sock = bind_tcp_socket("127.0.0.1", 0)
    try:
        port = sock.getsockname()[1]
        assert port > 0
        # Bound but NOT listening: connects are refused until uvicorn
        # (sockets=[sock]) performs the listen() itself.
        probe = socket.socket(family=socket.AF_INET, type=socket.SOCK_STREAM)
        try:
            with pytest.raises(OSError):
                probe.connect(("127.0.0.1", port))
        finally:
            probe.close()
    finally:
        sock.close()
    # Released on close: the port is bindable again (fast restart story).
    bind_tcp_socket("127.0.0.1", port).close()


# -- fix 1: pre-load admission ------------------------------------------------


def test_estimate_model_bytes_sums_safetensors_shards(tmp_path):
    model = tmp_path / "qwen"
    model.mkdir()
    (model / "model-00001-of-00002.safetensors").write_bytes(b"")
    (model / "model-00002-of-00002.safetensors").write_bytes(b"")
    (model / "config.json").write_text("{}")
    # Sparse shards: st_size says GiBs without spending disk.
    os.truncate(model / "model-00001-of-00002.safetensors", 5 * GIB)
    os.truncate(model / "model-00002-of-00002.safetensors", 3 * GIB)
    assert estimate_model_bytes(str(model)) == 8 * GIB
    # Non-local / missing / shard-less paths are not estimable.
    assert estimate_model_bytes(None) is None
    assert estimate_model_bytes("/nonexistent/model") is None
    empty = tmp_path / "empty"
    empty.mkdir()
    assert estimate_model_bytes(str(empty)) is None


def test_pre_load_admission_decisions():
    headroom = 2 * GIB
    # Shards + headroom exceed the Metal working set -> refuse, readable.
    ok, reason = pre_load_admission(
        8 * GIB, 9 * GIB, None, headroom_bytes=headroom
    )
    assert not ok
    assert "exceed the Metal recommended working set" in reason
    # Readable components: shards, headroom, and the limit it exceeded.
    assert "8.0 GiB" in reason and "2.0 GiB" in reason and "9.0 GiB" in reason
    # Exceeds current available memory -> refuse.
    ok, reason = pre_load_admission(
        8 * GIB, 32 * GIB, 9 * GIB, headroom_bytes=headroom
    )
    assert not ok
    assert "exceed current available memory" in reason
    # Within both -> allow.
    ok, reason = pre_load_admission(
        8 * GIB, 24 * GIB, 16 * GIB, headroom_bytes=headroom
    )
    assert ok and reason is None
    # Unknown measurements never fabricate a refusal.
    ok, _ = pre_load_admission(8 * GIB, None, None, headroom_bytes=headroom)
    assert ok
    # Non-local model (None bytes) -> allow; load handles it.
    ok, _ = pre_load_admission(None, 4 * GIB, 1 * GIB, headroom_bytes=headroom)
    assert ok


def test_mlx_load_admission_fails_before_any_weights(monkeypatch, tmp_path):
    """The core guarantee of fix 1: when shards + headroom cannot fit, the
    backend refuses BEFORE mlx_lm.load() (no Metal allocation) and before
    the memory limits are applied."""
    model = tmp_path / "model"
    model.mkdir()
    shard = model / "model.safetensors"
    shard.write_bytes(b"")
    os.truncate(shard, 20 * GIB)  # 20 GiB shards vs a 4 GiB working set

    record, _gen = _install_fake_mlx(
        monkeypatch,
        device_info={"max_recommended_working_set_size": 4 * GIB},
    )
    config = make_config(backend="mlx", model=str(model))
    backend = MlxBackend(config)
    with pytest.raises(BackendFailure) as excinfo:
        backend.load()
    assert excinfo.value.code == "memory_admission"
    assert excinfo.value.fatal is True
    assert "exceed the Metal recommended working set" in excinfo.value.message
    # Weights were never requested; no limits were applied.
    assert ("load", str(model)) not in record["calls"]
    assert not any(c[0] == "set_memory_limit" for c in record["calls"])
    assert not any(c[0] == "set_cache_limit" for c in record["calls"])


def test_cli_serve_lock_blocks_second_instance_and_allow_multiple_bypasses():
    """End-to-end: a second `brim serve` is refused by the lock with a
    readable error + the --allow-multiple hint; with --allow-multiple it
    serves alongside the first."""
    port1 = _free_port()
    port2 = _free_port()
    first = subprocess.Popen(
        [str(BRIM), "serve", "--backend", "mock", "--port", str(port1),
         "--heartbeat-seconds", "1"],
        cwd=REPO, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
    )
    third = None
    try:
        assert _wait_health(port1)["status"] == "ready"

        second = subprocess.run(
            [str(BRIM), "serve", "--backend", "mock", "--port", str(port2)],
            cwd=REPO, capture_output=True, text=True, timeout=30,
        )
        assert second.returncode == 2
        assert "another brim serve holds the lock" in second.stderr
        assert "--allow-multiple" in second.stderr

        third = subprocess.Popen(
            [str(BRIM), "serve", "--backend", "mock", "--port", str(port2),
             "--allow-multiple", "--heartbeat-seconds", "1"],
            cwd=REPO, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True,
        )
        assert _wait_health(port2)["status"] == "ready"
    finally:
        for process in (third, first):
            if process is not None:
                process.send_signal(signal.SIGTERM)
                try:
                    process.wait(timeout=15)
                except subprocess.TimeoutExpired:  # pragma: no cover
                    process.kill()
                    process.wait(timeout=5)


# -- fix 2: mlx memory controls -----------------------------------------------


def test_stage_b_config_defaults_and_validation():
    config = BrimConfig()
    assert config.mlx_cache_limit_mb == 1536  # Stage B default
    assert config.mlx_memory_limit_gb == 20.0
    assert config.mlx_idle_clear_cache_seconds is None
    assert config.mlx_prefill_step_size == 512
    assert config.allow_multiple is False
    config.validate()
    with pytest.raises(ConfigError):
        BrimConfig(mlx_memory_limit_gb=0).validate()
    with pytest.raises(ConfigError):
        BrimConfig(mlx_memory_limit_gb=-1.0).validate()
    with pytest.raises(ConfigError):
        BrimConfig(mlx_prefill_step_size=0).validate()
    with pytest.raises(ConfigError):
        BrimConfig(mlx_idle_clear_cache_seconds=0).validate()
    BrimConfig(mlx_idle_clear_cache_seconds=30.0).validate()


def test_stage_b_cli_flags_parse():
    parser = build_parser()
    args = parser.parse_args(
        ["serve", "--cache-limit-mb", "2048", "--memory-limit-gb", "18",
         "--idle-clear-cache-s", "30", "--prefill-step-size", "256",
         "--allow-multiple"]
    )
    assert args.mlx_cache_limit_mb == 2048
    assert args.mlx_memory_limit_gb == 18.0
    assert args.mlx_idle_clear_cache_seconds == 30.0
    assert args.mlx_prefill_step_size == 256
    assert args.allow_multiple is True
    # The original cache-limit flag stays as an alias.
    legacy = parser.parse_args(["serve", "--mlx-cache-limit-mb", "512"])
    assert legacy.mlx_cache_limit_mb == 512


def test_stage_b_env_overrides_apply_to_optional_fields():
    config = BrimConfig()
    config.apply_env({"BRIM_MLX_IDLE_CLEAR_CACHE_SECONDS": "30"})
    # Coerced to float (never the raw string) for the None-defaulted field.
    assert config.mlx_idle_clear_cache_seconds == 30.0
    config.apply_env({"BRIM_ALLOW_MULTIPLE": "true"})
    assert config.allow_multiple is True


def test_mlx_load_applies_memory_controls_before_weights(monkeypatch):
    """Stage B fix 2: device probe -> admission -> cache limit + memory
    limit (clamped below the working set) -> mlx_lm.load()."""
    record, _gen = _install_fake_mlx(
        monkeypatch,
        device_info={"max_recommended_working_set_size": 24 * GIB},
    )
    config = make_config(
        backend="mlx", model="fake-model",
        mlx_cache_limit_mb=1536, mlx_memory_limit_gb=20.0,
    )
    backend = MlxBackend(config)
    backend.load()
    calls = record["calls"]
    load_idx = next(i for i, c in enumerate(calls) if c[0] == "load")
    cache_idx = next(i for i, c in enumerate(calls) if c[0] == "set_cache_limit")
    limit_idx = next(i for i, c in enumerate(calls) if c[0] == "set_memory_limit")
    assert cache_idx < load_idx and limit_idx < load_idx
    assert ("set_cache_limit", 1536 * 1024 * 1024) in calls
    # 20 GiB < 24 GiB working set: no clamp.
    assert ("set_memory_limit", 20 * GIB) in calls


def test_mlx_memory_limit_clamped_below_working_set(monkeypatch):
    record, _gen = _install_fake_mlx(
        monkeypatch,
        device_info={"max_recommended_working_set_size": 15 * GIB},
    )
    config = make_config(
        backend="mlx", model="fake-model", mlx_memory_limit_gb=20.0
    )
    backend = MlxBackend(config)
    backend.load()
    # 20 GiB requested, clamped to the 15 GiB recommended working set.
    assert ("set_memory_limit", 15 * GIB) in record["calls"]
    # The applied limit is exported through memory_fields (-> /metrics).
    fields = backend.memory_fields()
    assert fields["mx_memory_limit_bytes"] == float(15 * GIB)


def test_mlx_stream_passes_prefill_step_size(monkeypatch):
    record, _gen = _install_fake_mlx(
        monkeypatch,
        responses=[_Resp(text="hi", finish_reason="stop", generation_tokens=1)],
    )
    config = make_config(backend="mlx", model="fake-model")
    backend = MlxBackend(config)
    backend.load()
    events = list(backend.stream(_request(max_tokens=4)))
    assert isinstance(events[-1], Completion)
    # Default 512 (Stage B), and an explicit override flows through.
    assert record["stream_kwargs"]["prefill_step_size"] == 512

    record2, _gen2 = _install_fake_mlx(
        monkeypatch,
        responses=[_Resp(text="hi", finish_reason="stop", generation_tokens=1)],
    )
    config2 = make_config(
        backend="mlx", model="fake-model", mlx_prefill_step_size=1024
    )
    backend2 = MlxBackend(config2)
    backend2.load()
    list(backend2.stream(_request(max_tokens=4)))
    assert record2["stream_kwargs"]["prefill_step_size"] == 1024


def test_metrics_endpoint_exports_mx_memory_limit(monkeypatch):
    """Fix 2, end-to-end: after a real request through the app, /metrics
    carries brim_mx_memory_limit_bytes read back via mx.get_memory_limit()."""
    _install_fake_mlx(
        monkeypatch,
        device_info={"max_recommended_working_set_size": 24 * GIB},
        responses=[_Resp(text="hi", finish_reason="stop", generation_tokens=2)],
    )
    config = make_config(
        backend="mlx", model="fake-model", heartbeat_seconds=0.2
    )
    backend = MlxBackend(config)
    app = create_app(config, backend=backend)
    with TestClient(app) as client:
        response = client.post(
            "/v1/chat/completions",
            json={"model": "m", "messages": [{"role": "user", "content": "hi"}],
                  "max_tokens": 4},
        )
        assert response.status_code == 200
        metrics_text = client.get("/metrics").text
    assert "brim_mx_memory_limit_bytes 21474836480.0" in metrics_text


# -- fix 2: worker idle cache clear -------------------------------------------


class _IdleHookBackend(MockBackend):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.idle_clears = 0

    def clear_cache_if_idle(self):
        self.idle_clears += 1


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


def test_worker_idle_cache_clear_fires_once_per_idle_window(
    loop_thread, make_engine
):
    backend = _IdleHookBackend(token_delay=0.01)
    engine, backend = make_engine(
        backend=backend, mlx_idle_clear_cache_seconds=0.05
    )
    session, _future = submit(engine, max_tokens=4)
    events = loop_thread.run(_consume(session))
    assert any(isinstance(e, Completion) for e in events)
    assert wait_until(lambda: session.state == SessionState.DONE)
    # After the idle window with no session, the hook fires exactly once.
    assert wait_until(lambda: backend.idle_clears == 1, timeout=3.0)
    time.sleep(0.3)
    assert backend.idle_clears == 1  # one-shot, not a retry loop

    # New activity resets the window; a second idle period fires again.
    second, _second_future = submit(engine, max_tokens=4)
    events = loop_thread.run(_consume(second))
    assert any(isinstance(e, Completion) for e in events)
    assert backend.idle_clears == 1  # never during an active session
    assert wait_until(lambda: backend.idle_clears == 2, timeout=3.0)


def test_worker_idle_cache_clear_disabled_by_default(loop_thread, make_engine):
    backend = _IdleHookBackend()
    engine, backend = make_engine(backend=backend)
    session, _future = submit(engine, max_tokens=4)
    loop_thread.run(_consume(session))
    time.sleep(0.3)
    assert backend.idle_clears == 0  # None default: never fires


# -- fix 3: macOS available_bytes fallback ------------------------------------


def _vm_stats_struct(free=100, active=50, inactive=30, purgeable=10, wire=40):
    return macos_mem._VmStatistics64Data(
        free_count=free, active_count=active, inactive_count=inactive,
        purgeable_count=purgeable, wire_count=wire,
    )


def test_mach_available_bytes_formula(monkeypatch):
    """Stage B fix 3: available = (free + inactive + purgeable) * pagesize."""
    struct = _vm_stats_struct(free=100, inactive=30, purgeable=10)
    monkeypatch.setattr(
        macos_mem, "_host_vm_stats", lambda: (struct, 16384)
    )
    assert macos_mem._mach_available_bytes() == (100 + 30 + 10) * 16384


def test_mach_available_bytes_none_on_probe_failure(monkeypatch):
    monkeypatch.setattr(macos_mem, "_host_vm_stats", lambda: (None, None))
    assert macos_mem._mach_available_bytes() is None


def test_mach_wired_still_uses_shared_probe(monkeypatch):
    struct = _vm_stats_struct(wire=40)
    monkeypatch.setattr(
        macos_mem, "_host_vm_stats", lambda: (struct, 16384)
    )
    wired, pagesize = macos_mem._mach_vm_stats()
    assert wired == 40 * 16384
    assert pagesize == 16384


def test_current_available_bytes_falls_back_to_vm_stats(monkeypatch):
    monkeypatch.setattr(macos_mem.sys, "platform", "darwin")
    # os_proc_available_memory returned 0 on native macOS -> fallback.
    monkeypatch.setattr(
        macos_mem, "_os_proc_available_memory", lambda: 0
    )
    struct = _vm_stats_struct(free=200, inactive=64, purgeable=16)
    monkeypatch.setattr(
        macos_mem, "_host_vm_stats", lambda: (struct, 16384)
    )
    assert macos_mem.current_available_bytes() == (200 + 64 + 16) * 16384
    # A positive os_proc value wins (no fallback needed).
    monkeypatch.setattr(
        macos_mem, "_os_proc_available_memory", lambda: 5 * GIB
    )
    assert macos_mem.current_available_bytes() == 5 * GIB
    # Both probes fail -> None, never a fabricated zero.
    monkeypatch.setattr(
        macos_mem, "_os_proc_available_memory", lambda: None
    )
    monkeypatch.setattr(macos_mem, "_host_vm_stats", lambda: (None, None))
    assert macos_mem.current_available_bytes() is None


def test_current_available_bytes_none_off_macos():
    if sys.platform == "darwin":  # pragma: no cover - runs on macOS dev
        pytest.skip("off-macOS behavior")
    assert macos_mem.current_available_bytes() is None


def test_snapshot_available_falls_back_to_vm_statistics(monkeypatch):
    monkeypatch.setattr(macos_mem.sys, "platform", "darwin")
    monkeypatch.setattr(
        macos_mem, "_os_proc_available_memory", lambda: 0
    )
    struct = _vm_stats_struct(free=100, inactive=30, purgeable=10)
    monkeypatch.setattr(
        macos_mem, "_host_vm_stats", lambda: (struct, 16384)
    )
    snap = macos_mem.MacosTelemetry().snapshot()
    assert snap.available_bytes == float((100 + 30 + 10) * 16384)


# -- fix 4: m0_bench hardening ------------------------------------------------


def _load_m0_bench():
    path = Path(__file__).resolve().parent.parent / "benchmarks" / "m0_bench.py"
    spec = importlib.util.spec_from_file_location(
        "m0_bench_stage_b_under_test", path
    )
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _install_fake_mlx_for_bench(monkeypatch, stream_generate):
    mlx_lm = types.ModuleType("mlx_lm")
    mlx_lm.load = lambda model: (object(), _FakeTokenizer())
    mlx_lm.stream_generate = stream_generate
    monkeypatch.setitem(sys.modules, "mlx_lm", mlx_lm)
    mlx = types.ModuleType("mlx")
    core = types.ModuleType("mlx.core")
    core.get_active_memory = lambda: 1_000
    core.get_cache_memory = lambda: 2_000
    core.get_peak_memory = lambda: 3_000
    mlx.core = core
    monkeypatch.setitem(sys.modules, "mlx", mlx)
    monkeypatch.setitem(sys.modules, "mlx.core", core)


def test_bench_outputs_are_target_prefixed(monkeypatch, tmp_path, capsys):
    m0 = _load_m0_bench()

    def stream_generate(model, tokenizer, prompt, max_tokens=8):
        yield _Resp(text="mid ")
        yield _Resp(text="FINAL", finish_reason="stop", generation_tokens=8)

    _install_fake_mlx_for_bench(monkeypatch, stream_generate)

    exit_code = m0.main(
        ["--target", "stock", "--model", "fake-model",
         "--output-dir", str(tmp_path), "--runs", "1", "--warmup", "0",
         "--prompt-classes", "128"]
    )
    assert exit_code == 0
    # Target-prefixed artifacts; no bare samples.json / report.md anymore.
    assert (tmp_path / "stock_samples.json").exists()
    assert (tmp_path / "stock_report.md").exists()
    assert not (tmp_path / "samples.json").exists()
    assert not (tmp_path / "report.md").exists()
    # A second target into the same directory never overwrites the first.
    m0.flush_samples(tmp_path, "brim", {"meta": 1}, [])
    assert (tmp_path / "brim_samples.json").exists()
    assert (tmp_path / "stock_samples.json").exists()
    # Per-run progress was printed and flushed.
    assert "[stock] short~128 run 1/1 done" in capsys.readouterr().out


def test_bench_partial_samples_survive_midrun_failure(
    monkeypatch, tmp_path, capsys
):
    """A Metal OOM on `long` must not discard short/medium: partial samples
    are flushed incrementally and the run exits nonzero with the error
    recorded in the report."""
    m0 = _load_m0_bench()
    calls = {"n": 0}

    def stream_generate(model, tokenizer, prompt, max_tokens=8):
        calls["n"] += 1
        if calls["n"] > 1:
            raise RuntimeError("Metal OOM")
        yield _Resp(text="ok", finish_reason="stop", generation_tokens=8)

    _install_fake_mlx_for_bench(monkeypatch, stream_generate)

    exit_code = m0.main(
        ["--target", "stock", "--model", "fake-model",
         "--output-dir", str(tmp_path), "--runs", "1", "--warmup", "0",
         "--prompt-classes", "128,2048"]
    )
    assert exit_code == 1
    samples_file = tmp_path / "stock_samples.json"
    assert samples_file.exists()
    payload = json.loads(samples_file.read_text())
    # The short-class sample completed and was flushed BEFORE the failure.
    assert len(payload["samples"]) == 1
    assert payload["samples"][0]["prompt_class"] == "short~128"
    report = (tmp_path / "stock_report.md").read_text()
    assert "Run error (partial results): RuntimeError: Metal OOM" in report
    err = capsys.readouterr().err
    assert "partial results kept" in err


def test_bench_stock_captures_ttft_and_mx_fields(monkeypatch):
    m0 = _load_m0_bench()

    def stream_generate(model, tokenizer, prompt, max_tokens=8):
        yield _Resp(text="mid ")
        yield _Resp(text="FINAL", finish_reason="stop", generation_tokens=8)

    _install_fake_mlx_for_bench(monkeypatch, stream_generate)
    args = SimpleNamespace(model="fake-model", warmup=0, runs=1, max_tokens=8)
    samples = m0.run_stock(args, {"short~128": "prompt text"})
    assert len(samples) == 1
    # Stage B fix 4: ttft_ms and the MLX allocator fields are captured for
    # the stock target too (previously all None).
    assert samples[0]["ttft_ms"] is not None
    assert samples[0]["ttft_ms"] >= 0
    assert samples[0]["mx_active_bytes"] == 1000.0
    assert samples[0]["mx_cache_bytes"] == 2000.0
    assert samples[0]["mx_peak_bytes"] == 3000.0


def test_bench_mx_fields_from_metrics_parser():
    m0 = _load_m0_bench()
    text = (
        "brim_sessions_total{metric=\"done\"} 1\n"
        "brim_mx_active_bytes 111.0\n"
        "brim_mx_cache_bytes 222.0\n"
        "brim_mx_peak_bytes 333.0\n"
        "brim_mx_memory_limit_bytes 2.147e10\n"
        "brim_queued_sessions 0\n"
    )
    fields = m0._mx_fields_from_metrics(text)
    assert fields == {
        "mx_active_bytes": 111.0,
        "mx_cache_bytes": 222.0,
        "mx_peak_bytes": 333.0,
    }
    # Absent fields stay None — never fabricated zeros.
    empty = m0._mx_fields_from_metrics("brim_queued_sessions 0\n")
    assert empty == {
        "mx_active_bytes": None,
        "mx_cache_bytes": None,
        "mx_peak_bytes": None,
    }
