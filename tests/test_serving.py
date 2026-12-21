"""Serving contract tests: /v1/models, /health, completions, SSE (items 5–7)."""

from tests.conftest import chat_payload, read_sse, sse_data_payloads


def test_models_contract(make_harness):
    harness = make_harness()
    with harness.client() as client:
        response = client.get("/v1/models")
        assert response.status_code == 200
        body = response.json()
        assert body["object"] == "list"
        assert len(body["data"]) == 1
        assert body["data"][0]["object"] == "model"
        assert body["data"][0]["id"].startswith("brim-mock-")


def test_health_contract(make_harness):
    harness = make_harness()
    with harness.client() as client:
        response = client.get("/health")
        assert response.status_code == 200
        body = response.json()
        assert body["status"] == "ready"
        assert body["backend"] == "mock"
        assert body["accepting"] is True
        assert body["active_sessions"] == 0
        assert body["queued_sessions"] == 0
        assert body["cleanup_failures"] == 0
        assert body["load_error"] is None


def test_nonstreaming_completion_deterministic(make_harness):
    harness = make_harness()
    with harness.client() as client:
        first = client.post("/v1/chat/completions", json=chat_payload(max_tokens=8))
        second = client.post("/v1/chat/completions", json=chat_payload(max_tokens=8))
    assert first.status_code == 200
    body = first.json()
    assert body["object"] == "chat.completion"
    choice = body["choices"][0]
    assert choice["message"]["role"] == "assistant"
    assert choice["finish_reason"] == "stop"
    assert body["usage"]["prompt_tokens"] > 0
    assert body["usage"]["completion_tokens"] == 8
    assert body["usage"]["total_tokens"] == (
        body["usage"]["prompt_tokens"] + body["usage"]["completion_tokens"]
    )
    # Determinism: identical request -> identical completion content.
    assert second.json()["choices"][0]["message"]["content"] == (
        choice["message"]["content"]
    )


def test_finish_reason_length_when_tokens_exhausted(make_harness):
    harness = make_harness()
    with harness.client() as client:
        response = client.post(
            "/v1/chat/completions", json=chat_payload(max_tokens=200)
        )
    body = response.json()
    assert body["choices"][0]["finish_reason"] == "length"


def test_sse_framing_role_content_finish_done(make_harness):
    harness = make_harness()
    with harness.client() as client:
        lines = read_sse(client, chat_payload(max_tokens=8, stream=True))
    payloads = sse_data_payloads(lines)
    assert lines[0].startswith("data: ")
    # Initial chunk carries the assistant role.
    assert payloads[0]["choices"][0]["delta"]["role"] == "assistant"
    # Content deltas join to the non-streaming content.
    content = "".join(
        p["choices"][0]["delta"].get("content", "")
        for p in payloads[1:-1]
    )
    assert content.strip() != ""
    # Final chunk: finish_reason with an empty delta, then [DONE] terminal.
    final = payloads[-1]
    assert final["choices"][0]["finish_reason"] == "stop"
    assert final["choices"][0]["delta"] == {}
    assert lines[-1] == "data: [DONE]"
    assert lines.count("data: [DONE]") == 1


def test_sse_matches_nonstreaming_content(make_harness):
    harness = make_harness()
    with harness.client() as client:
        nonstream = client.post(
            "/v1/chat/completions", json=chat_payload(max_tokens=8)
        ).json()["choices"][0]["message"]["content"]
        lines = read_sse(client, chat_payload(max_tokens=8, stream=True))
    payloads = sse_data_payloads(lines)
    streamed = "".join(
        p["choices"][0]["delta"].get("content", "")
        for p in payloads[1:-1]
    )
    assert streamed == nonstream


def test_sse_heartbeat_comments_when_generation_slow(make_harness):
    from brim.backends.mock import MockBackend

    backend = MockBackend(token_delay=0.15)
    harness = make_harness(backend=backend, heartbeat_seconds=0.05)
    with harness.client() as client:
        lines = read_sse(client, chat_payload(max_tokens=3, stream=True))
    heartbeats = [line for line in lines if line.startswith(": keep-alive")]
    assert heartbeats, "expected heartbeat comments between slow tokens"
    # Heartbeats are comments, never OpenAI chunks.
    assert not any(line.startswith("data: :") for line in lines)
    assert lines[-1] == "data: [DONE]"
