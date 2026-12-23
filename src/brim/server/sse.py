"""SSE framing and terminal-event rules.

Every data frame is exactly one JSON payload followed by a blank line.
Heartbeats are SSE comments, never OpenAI chunks. ``[DONE]`` is emitted
only after normal completion — never after an error (spec §8.3).
"""

from __future__ import annotations

import json
import time
import uuid

HEARTBEAT_COMMENT = ": keep-alive\n\n"


def sse_data(payload: dict) -> str:
    return f"data: {json.dumps(payload, separators=(',', ':'))}\n\n"


def sse_done() -> str:
    return "data: [DONE]\n\n"


def _chunk_base(chunk_id: str, model: str) -> dict:
    return {
        "id": chunk_id,
        "object": "chat.completion.chunk",
        "created": int(time.time()),
        "model": model,
    }


def role_chunk(chunk_id: str, model: str) -> str:
    """Initial chunk carrying the assistant role."""
    payload = _chunk_base(chunk_id, model)
    payload["choices"] = [
        {"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": None}
    ]
    return sse_data(payload)


def content_chunk(chunk_id: str, model: str, text: str) -> str:
    payload = _chunk_base(chunk_id, model)
    payload["choices"] = [
        {"index": 0, "delta": {"content": text}, "finish_reason": None}
    ]
    return sse_data(payload)


def finish_chunk(chunk_id: str, model: str, finish_reason: str) -> str:
    """Final chunk with finish_reason and an empty delta."""
    payload = _chunk_base(chunk_id, model)
    payload["choices"] = [
        {"index": 0, "delta": {}, "finish_reason": finish_reason}
    ]
    return sse_data(payload)


def error_event(message: str, error_type: str, code: str, session_id: str) -> str:
    """One SSE error event; no normal final chunk and no [DONE] may follow."""
    payload = {
        "error": {
            "message": message,
            "type": error_type,
            "code": code,
            "session_id": session_id,
        }
    }
    return f"event: error\n{sse_data(payload)}"


def new_chunk_id() -> str:
    return f"chatcmpl-{uuid.uuid4().hex[:24]}"
