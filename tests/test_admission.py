"""HTTP-level admission test (checklist item 9): 429 under saturation."""

from __future__ import annotations

import threading
import time

from tests.conftest import chat_payload, wait_until


def test_queue_saturation_returns_429_without_changing_active(make_harness):
    from brim.backends.mock import MockBackend

    backend = MockBackend(token_delay=0.02)
    harness = make_harness(
        backend=backend,
        max_queued_sessions=1,
        session_buffer_events=4,
        heartbeat_seconds=0.1,
    )
    engine = harness.engine

    with harness.client() as client:
        # A: long streaming request, never consumed -> worker backpressured
        # and the session stays active.
        stream_a = client.stream(
            "POST", "/v1/chat/completions",
            json=chat_payload(max_tokens=4000, stream=True),
        )
        stream_a.__enter__()
        assert wait_until(lambda: engine.current_session is not None), "A never started"

        # B: fills the single queued slot (its route waits for the worker).
        result_b: dict = {}

        def send_b():
            response = client.post(
                "/v1/chat/completions", json=chat_payload(max_tokens=4)
            )
            result_b["status"] = response.status_code

        thread_b = threading.Thread(target=send_b)
        thread_b.start()
        assert wait_until(lambda: engine.queued_sessions == 1), "B never queued"

        # C: ingress full -> immediate 429 with Retry-After.
        result_c: dict = {}

        def send_c():
            response = client.post(
                "/v1/chat/completions", json=chat_payload(max_tokens=4)
            )
            result_c["status"] = response.status_code
            result_c["retry_after"] = response.headers.get("Retry-After")

        thread_c = threading.Thread(target=send_c)
        thread_c.start()
        thread_c.join(timeout=10.0)
        assert result_c["status"] == 429
        assert result_c["retry_after"] == "1"
        # Active-session count unchanged by the 429.
        health = client.get("/health").json()
        assert health["active_sessions"] == 1

        # Release the active session so B completes and everything tears down.
        current = engine.current_session
        if current is not None:
            current.cancel()
        thread_b.join(timeout=10.0)
        assert result_b.get("status") in (200, 499), result_b
        stream_a.__exit__(None, None, None)
