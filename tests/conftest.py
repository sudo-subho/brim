"""Shared fixtures: app factory, engine loop runner, SSE helpers."""

from __future__ import annotations

import asyncio
import json
import threading
import time

import pytest
from fastapi.testclient import TestClient

from brim.backends.mock import MockBackend
from brim.config import BrimConfig
from brim.server.app import create_app


def make_config(**overrides) -> BrimConfig:
    """Test-friendly config: fast heartbeats by default.

    Keeps the validation invariants consistent when tests shrink limits.
    """
    overrides.setdefault("heartbeat_seconds", 0.2)
    config = BrimConfig(**overrides)
    if config.max_output_tokens > config.max_context_tokens:
        config.max_output_tokens = config.max_context_tokens
    if config.default_max_tokens > config.max_output_tokens:
        config.default_max_tokens = config.max_output_tokens
    config.validate()
    return config


class LoopThread:
    """A background event loop for engine-level (non-HTTP) tests."""

    def __init__(self) -> None:
        self.loop = asyncio.new_event_loop()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        asyncio.set_event_loop(self.loop)
        self.loop.run_forever()

    def run(self, coro, timeout: float = 10.0):
        future = asyncio.run_coroutine_threadsafe(coro, self.loop)
        return future.result(timeout=timeout)

    def stop(self) -> None:
        self.loop.call_soon_threadsafe(self.loop.stop)
        self._thread.join(timeout=2.0)
        self.loop.close()


@pytest.fixture
def loop_thread():
    runner = LoopThread()
    yield runner
    runner.stop()


class AppHarness:
    """Created app + backend + engine, with TestClient helpers."""

    def __init__(self, app, backend, engine, config):
        self.app = app
        self.backend = backend
        self.engine = engine
        self.config = config

    def client(self) -> TestClient:
        return TestClient(self.app)


@pytest.fixture
def make_harness():
    created: list[AppHarness] = []

    def _make(backend: MockBackend | None = None, **overrides) -> AppHarness:
        config = make_config(**overrides)
        if backend is None:
            backend = MockBackend(context_limit=config.max_context_tokens)
        app = create_app(config, backend=backend)
        harness = AppHarness(app, backend, app.state.engine, config)
        created.append(harness)
        return harness

    yield _make
    # Ensure every engine created by a test is fully stopped even if the
    # test forgot (TestClient __exit__ normally handles it).
    for harness in created:
        engine = harness.engine
        if engine._worker is not None and engine._worker.is_alive():
            engine.stop()


def chat_payload(max_tokens: int = 8, stream: bool = False, **extra) -> dict:
    payload = {
        "model": "brim-mock-prose",
        "messages": [{"role": "user", "content": "hello brim"}],
        "max_tokens": max_tokens,
        "stream": stream,
    }
    payload.update(extra)
    return payload


def read_sse(client, payload: dict) -> list[str]:
    """Collect all SSE lines from a streaming request (blank separators dropped)."""
    lines: list[str] = []
    with client.stream(
        "POST", "/v1/chat/completions", json=payload
    ) as response:
        response.raise_for_status()
        for chunk in response.iter_lines():
            if chunk != "":
                lines.append(chunk)
    return lines


def sse_data_payloads(lines: list[str]) -> list[dict]:
    return [
        json.loads(line[len("data: "):])
        for line in lines
        if line.startswith("data: ") and line != "data: [DONE]"
    ]


def wait_until(predicate, timeout: float = 5.0, interval: float = 0.02) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(interval)
    return predicate()
