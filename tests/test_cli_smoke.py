"""CLI smoke tests (checklist items 21–24) via the installed `brim` script."""

from __future__ import annotations

import json
import shutil
import signal
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
BRIM = Path(sys.executable).parent / "brim"


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def _wait_health(port: int, timeout: float = 20.0) -> dict:
    deadline = time.monotonic() + timeout
    last_error = None
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(
                f"http://127.0.0.1:{port}/health", timeout=1
            ) as response:
                return json.loads(response.read())
        except Exception as exc:  # noqa: BLE001
            last_error = exc
            time.sleep(0.1)
    raise AssertionError(f"server never became healthy: {last_error}")


def test_brim_cli_installed():
    assert BRIM.exists(), f"brim CLI missing at {BRIM}"


def test_serve_mock_streams_and_terminates_cleanly():
    port = _free_port()
    process = subprocess.Popen(
        [
            str(BRIM), "serve", "--backend", "mock",
            "--port", str(port), "--heartbeat-seconds", "1",
        ],
        cwd=REPO, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
    )
    try:
        health = _wait_health(port)
        assert health["status"] == "ready"
        assert health["backend"] == "mock"

        body = json.dumps(
            {
                "model": "brim-mock-prose",
                "messages": [{"role": "user", "content": "hello"}],
                "max_tokens": 8,
            }
        ).encode()
        request = urllib.request.Request(
            f"http://127.0.0.1:{port}/v1/chat/completions",
            data=body, headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(request, timeout=10) as response:
            completion = json.loads(response.read())
        assert completion["choices"][0]["finish_reason"] == "stop"

        stream_body = json.dumps(
            {
                "model": "brim-mock-prose",
                "messages": [{"role": "user", "content": "hello"}],
                "max_tokens": 8,
                "stream": True,
            }
        ).encode()
        stream_request = urllib.request.Request(
            f"http://127.0.0.1:{port}/v1/chat/completions",
            data=stream_body, headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(stream_request, timeout=10) as response:
            sse_text = response.read().decode()
        assert "data: [DONE]" in sse_text
        assert '"role":"assistant"' in sse_text
    finally:
        process.send_signal(signal.SIGTERM)
        try:
            process.wait(timeout=15)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=5)
            raise
    output = process.stdout.read() if process.stdout else ""
    # Uvicorn 0.58 shuts down gracefully, then re-raises SIGTERM to itself:
    # a clean stop is proven by the lifespan log, not by exit code 0.
    assert process.returncode in (0, -int(signal.SIGTERM)), output
    assert "Application shutdown complete" in output, output
    assert "Finished server process" in output, output


def test_invalid_queue_capacity_fails_configuration():
    process = subprocess.run(
        [str(BRIM), "serve", "--backend", "mock", "--max-queued-sessions", "0"],
        cwd=REPO, capture_output=True, text=True, timeout=30,
    )
    assert process.returncode == 2
    assert "configuration error" in process.stderr


def test_mlx_without_model_fails_explicitly():
    process = subprocess.run(
        [str(BRIM), "serve", "--backend", "mlx"],
        cwd=REPO, capture_output=True, text=True, timeout=30,
    )
    assert process.returncode == 2
    assert "--model is required" in process.stderr


def test_mlx_with_unloadable_model_fails_startup_not_fallback():
    """On Debian (no MLX) an mlx backend must fail loudly, never fall back
    to mock (checklist item 23)."""
    port = _free_port()
    process = subprocess.Popen(
        [
            str(BRIM), "serve", "--backend", "mlx",
            "--model", "/nonexistent/qwen3.8-27b-4bit",
            "--port", str(port),
        ],
        cwd=REPO, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
    )
    try:
        stdout, _ = process.communicate(timeout=60)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait(timeout=5)
        raise AssertionError("mlx startup neither failed nor exited")
    assert process.returncode != 0
    assert "backend load failed" in (stdout or "")
    # No silent fallback: the process exited instead of serving.
