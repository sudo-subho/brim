"""Error contract tests: pre-SSE failures and SSE error events (items 8, 14, 15)."""

import json

from tests.conftest import chat_payload, read_sse, sse_data_payloads


def test_invalid_json_returns_400(make_harness):
    harness = make_harness()
    with harness.client() as client:
        response = client.post(
            "/v1/chat/completions",
            content=b"{not json",
            headers={"Content-Type": "application/json"},
        )
    assert response.status_code == 400
    assert response.json()["error"]["type"] == "invalid_request_error"


def test_unsupported_fields_rejected_422(make_harness):
    harness = make_harness()
    with harness.client() as client:
        for extra in (
            {"tools": []},
            {"tool_choice": "auto"},
            {"response_format": {"type": "json_object"}},
            {"logprobs": True},
            {"n": 2},
            {"seed": 42},
            {"frequency_penalty": 0.5},
        ):
            response = client.post(
                "/v1/chat/completions", json=chat_payload(**extra)
            )
            assert response.status_code == 422, extra
            assert response.json()["error"]["type"] == "invalid_request_error"


def test_multimodal_content_parts_rejected_422(make_harness):
    harness = make_harness()
    with harness.client() as client:
        response = client.post(
            "/v1/chat/completions",
            json={
                "model": "m",
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": "image?"}
                        ],
                    }
                ],
            },
        )
    assert response.status_code == 422


def test_unsupported_role_rejected_422(make_harness):
    harness = make_harness()
    with harness.client() as client:
        response = client.post(
            "/v1/chat/completions",
            json={
                "model": "m",
                "messages": [{"role": "tool", "content": "x"}],
            },
        )
    assert response.status_code == 422


def test_oversized_body_rejected_413(make_harness):
    harness = make_harness(max_request_bytes=512)
    with harness.client() as client:
        big = chat_payload()
        big["messages"][0]["content"] = "x" * 2048
        response = client.post("/v1/chat/completions", json=big)
    assert response.status_code == 413
    assert response.json()["error"]["code"] == "body_too_large"


def test_context_limit_rejected_before_streaming(make_harness):
    harness = make_harness(max_context_tokens=12)
    with harness.client() as client:
        response = client.post(
            "/v1/chat/completions",
            json={
                "model": "m",
                "messages": [
                    {"role": "user", "content": "one two three four five six"}
                ],
                "max_tokens": 8,
            },
        )
    assert response.status_code == 400
    body = response.json()
    assert body["error"]["code"] == "context_length"
    assert "exceeds context limit" in body["error"]["message"]


def test_max_tokens_over_config_limit_400(make_harness):
    harness = make_harness(max_output_tokens=16)
    with harness.client() as client:
        response = client.post(
            "/v1/chat/completions", json=chat_payload(max_tokens=32)
        )
    assert response.status_code == 400
    assert response.json()["error"]["code"] == "max_tokens_exceeded"


def test_pretoken_backend_failure_maps_to_500_before_sse(make_harness):
    """Backend failure before any token, non-streaming: sanitized 500."""
    from brim.backends.mock import MockBackend

    backend = MockBackend(fail_before_first_token=True)
    harness = make_harness(backend=backend)
    with harness.client() as client:
        response = client.post(
            "/v1/chat/completions", json=chat_payload(max_tokens=4)
        )
    assert response.status_code == 500
    assert response.json()["error"]["code"] == "mock_prefirst"


def test_pretoken_backend_failure_streaming_uses_sse_error_contract(make_harness):
    """Streaming variant: preflight passes, so SSE has already begun when the
    backend fails before the first token -> one error event, no [DONE]."""
    from brim.backends.mock import MockBackend

    backend = MockBackend(fail_before_first_token=True)
    harness = make_harness(backend=backend)
    with harness.client() as client:
        lines = read_sse(client, chat_payload(max_tokens=4, stream=True))
    payloads = sse_data_payloads(lines)
    assert payloads[0]["choices"][0]["delta"]["role"] == "assistant"
    error_payloads = [p for p in payloads if "error" in p]
    assert len(error_payloads) == 1
    assert error_payloads[0]["error"]["code"] == "mock_prefirst"
    assert "data: [DONE]" not in lines


def test_midthread_backend_failure_emits_sse_error_no_done(make_harness):
    from brim.backends.mock import MockBackend

    backend = MockBackend(fail_at_deltas=(2,))
    harness = make_harness(backend=backend)
    with harness.client() as client:
        lines = read_sse(client, chat_payload(max_tokens=8, stream=True))
    payloads = sse_data_payloads(lines)
    chunk_payloads = [p for p in payloads if "choices" in p]
    assert len(chunk_payloads) == 3  # role + 2 content deltas
    error_lines = [
        json.loads(line[len("data: "):])
        for line in lines
        if line.startswith("data: ") and line != "data: [DONE]"
        and json.loads(line[len("data: "):]).get("error")
    ]
    assert len(error_lines) == 1
    error = error_lines[0]["error"]
    assert error["code"] == "mock_midthread"
    assert error["session_id"]
    # The error frame is a named SSE event.
    assert "event: error" in lines
    # Item 15: no [DONE] and no normal final chunk after an SSE error.
    assert "data: [DONE]" not in lines
    assert chunk_payloads[-1]["choices"][0].get("finish_reason") is None


def test_error_bodies_never_leak_prompts(make_harness):
    harness = make_harness(max_context_tokens=4)
    with harness.client() as client:
        response = client.post(
            "/v1/chat/completions",
            json={
                "model": "m",
                "messages": [
                    {"role": "user", "content": "SECRET-PROMPT-CONTENT-XYZ"}
                ],
                "max_tokens": 8,
            },
        )
    assert "SECRET-PROMPT-CONTENT-XYZ" not in response.text
