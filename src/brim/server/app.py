"""FastAPI application: lifespan, admission, disconnect observation, routes.

Route-side contract (docs/specs/M0-spine-profiler.md §7–§8):

- Admission on the loop thread; the worker owns the backend exclusively.
- Preflight resolves through a thread-safe future before any streaming 200.
- Streaming responses observe disconnects explicitly (watcher task) and
  consume the bounded outbound queue, releasing the worker's backpressure
  gate after every get().
- Pre-SSE failures return OpenAI-style errors; post-SSE failures emit one
  SSE error event and never a `[DONE]`.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse

from brim.backends.base import (
    ChatMessages,
    Completion,
    ContentDelta,
    PreflightResult,
    stats_dict,
)
from brim.backends.mock import MockBackend
from brim.config import BrimConfig, ConfigError
from brim.engine.session import (
    BackendFailureInfo,
    CancelledMarker,
    EngineErrorEvent,
    Session,
    SessionState,
    ShutdownMarker,
)
from brim.engine.worker import Engine, Metrics
from brim.server import sse
from brim.server.schemas import ChatRequest, error_json
from brim.telemetry import create_provider

logger = logging.getLogger("brim.server")

_DISCONNECT_POLL_SECONDS = 0.1
_CLIENT_CLOSED_STATUS = 499  # conventional "client closed request"


class SessionConsumed(Exception):
    """Non-streaming consumption ended in a terminal engine error."""

    def __init__(self, event: EngineErrorEvent) -> None:
        super().__init__(event.message)
        self.event = event


async def _consume_events(session: Session, config: BrimConfig, metrics):
    """Shared consumption loop: yields outbound events.

    Sets the worker's space-available gate after every get; stops on
    terminal events; records TTFT once. Module-level (not a create_app
    closure) so the terminal-delivery contract is deterministically
    testable (Mode B re-check fix 2).
    """
    while True:
        try:
            event = await asyncio.wait_for(
                session.outbound.get(), timeout=config.heartbeat_seconds
            )
        except asyncio.TimeoutError:
            if session.cancelled:
                # Cancelled with a full queue (no terminal event could be
                # delivered): end the stream instead of heartbeating
                # forever.
                return
            if session.terminal_delivery_failed and session.outbound.empty():
                # Mode B re-check fix 2: the event-loop-owned flag is set
                # only when _emit_terminal definitively failed to enqueue
                # after its retries — no race with a pending delivery
                # callback. (The previous ``finalized and empty`` check
                # fired while the callback was still pending and dropped
                # the sole error event.)
                break
            yield None  # heartbeat tick
            continue
        session.space_available.set()
        if session.first_token_at is None and isinstance(event, ContentDelta):
            session.first_token_at = time.monotonic()
            ttft = session.ttft_seconds()
            if ttft is not None:
                metrics.observe_ttft(ttft)
        yield event
        if isinstance(event, (Completion, EngineErrorEvent)):
            return


def _build_backend(config: BrimConfig):
    if config.backend == "mock":
        return MockBackend(context_limit=config.max_context_tokens)
    from brim.backends.mlx_backend import MlxBackend  # local import; no mlx yet

    return MlxBackend(config)


def create_app(
    config: BrimConfig | None = None,
    backend=None,
    telemetry=None,
) -> FastAPI:
    config = config or BrimConfig()
    config.validate()
    if backend is None:
        backend = _build_backend(config)
    telemetry = telemetry or create_provider()

    metrics = Metrics()
    engine = Engine(config, backend, metrics=metrics)
    app = FastAPI(title="brim", version="0.1.0", lifespan=_lifespan_for(engine))
    app.state.config = config
    app.state.engine = engine
    app.state.telemetry = telemetry

    # -- helpers -----------------------------------------------------------

    async def _watch_disconnect(request, session: Session) -> None:
        """Explicit disconnect observation (never GC-only)."""
        try:
            while True:
                if await request.is_disconnected():
                    session.cancel()
                    metrics.inc("client_disconnects_total")
                    return
                await asyncio.sleep(_DISCONNECT_POLL_SECONDS)
        except asyncio.CancelledError:
            raise
        except Exception:
            # Fail safe: cancel rather than leave unbounded work.
            session.cancel()

    def _model_id() -> str:
        return engine.model_info.id if engine.model_info else config.model or "brim-mock"

    async def _await_preflight(request, session: Session):
        """Await the worker's preflight result while watching disconnects."""
        watcher = asyncio.create_task(_watch_disconnect(request, session))
        try:
            result = await session.preflight_future
        finally:
            watcher.cancel()
        return result

    async def _consume_all(session: Session) -> tuple[str, str, Completion]:
        """Non-streaming consumption; raises SessionConsumed on error."""
        text_parts: list[str] = []
        async for event in _consume_events(session, config, metrics):
            if event is None:
                continue
            if isinstance(event, ContentDelta):
                text_parts.append(event.text)
            elif isinstance(event, Completion):
                return "".join(text_parts), event.finish_reason, event
            elif isinstance(event, EngineErrorEvent):
                raise SessionConsumed(event)
        if session.cancelled or session.state == SessionState.CANCELLED:
            raise SessionConsumed(
                EngineErrorEvent(
                    message="session cancelled",
                    error_type="cancelled",
                    code="cancelled",
                    session_id=session.id,
                )
            )
        raise SessionConsumed(
            EngineErrorEvent(
                message="stream ended without completion",
                code="incomplete",
                session_id=session.id,
            )
        )

    # -- routes ------------------------------------------------------------

    @app.post("/v1/chat/completions")
    async def chat_completions(request: Request):
        if not engine.accepting:
            return JSONResponse(
                status_code=503,
                content=error_json(
                    "server is shutting down", "server_error", "shutting_down"
                ),
            )

        # Body size limit (413) before parsing.
        length_header = request.headers.get("content-length")
        if length_header is not None:
            try:
                if int(length_header) > config.max_request_bytes:
                    return JSONResponse(
                        status_code=413,
                        content=error_json(
                            "request body too large", "invalid_request_error", "body_too_large"
                        ),
                    )
            except ValueError:
                pass
        body = await request.body()
        if len(body) > config.max_request_bytes:
            return JSONResponse(
                status_code=413,
                content=error_json(
                    "request body too large", "invalid_request_error", "body_too_large"
                ),
            )
        try:
            payload = json.loads(body)
        except json.JSONDecodeError:
            return JSONResponse(
                status_code=400,
                content=error_json("invalid JSON body", "invalid_request_error", "bad_json"),
            )
        try:
            chat = ChatRequest.model_validate(payload)
        except Exception as exc:
            # Schema failures and unsupported features (tools, multimodal
            # parts, logprobs, n, seed, ...) -> explicit 422.
            return JSONResponse(
                status_code=422,
                content=error_json(
                    f"request validation failed: {exc.errors()[0]['msg']}"
                    if getattr(exc, "errors", None)
                    else "request validation failed",
                    "invalid_request_error",
                    "schema",
                ),
            )

        max_tokens = chat.max_tokens or config.default_max_tokens
        if max_tokens > config.max_output_tokens:
            return JSONResponse(
                status_code=400,
                content=error_json(
                    f"max_tokens exceeds limit {config.max_output_tokens}",
                    "invalid_request_error",
                    "max_tokens_exceeded",
                ),
            )

        # Admission (FIFO capacity) before SSE.
        if not engine.can_admit():
            metrics.inc("sessions_rejected_429_total")
            return JSONResponse(
                status_code=429,
                content=error_json(
                    "server at capacity; retry shortly",
                    "rate_limit_error",
                    "queue_full",
                ),
                headers={"Retry-After": "1"},
            )

        backend_request = ChatMessages(
            messages=tuple((m.role, m.content) for m in chat.messages),
            max_tokens=max_tokens,
            temperature=chat.temperature,
            top_p=chat.top_p,
        )
        session = engine.create_session(backend_request, stream=chat.stream)
        try:
            future = engine.submit(session)
        except Exception:
            # Admission raced past the capacity check (route + worker only).
            return JSONResponse(
                status_code=429,
                content=error_json(
                    "server at capacity; retry shortly",
                    "rate_limit_error",
                    "queue_full",
                ),
                headers={"Retry-After": "1"},
            )
        result = await _await_preflight(request, session)

        if isinstance(result, ShutdownMarker):
            return JSONResponse(
                status_code=503,
                content=error_json(
                    "server is shutting down", "server_error", "shutting_down"
                ),
            )
        if isinstance(result, BackendFailureInfo):
            return JSONResponse(
                status_code=500,
                content=error_json(result.message, "server_error", result.code),
            )
        if isinstance(result, CancelledMarker):
            return Response(status_code=_CLIENT_CLOSED_STATUS)
        if isinstance(result, PreflightResult) and not result.ok:
            # Documented pre-SSE rejection: context limits -> 400.
            return JSONResponse(
                status_code=400,
                content=error_json(
                    result.reason or "request rejected",
                    "invalid_request_error",
                    result.error_code,
                ),
            )
        if session.cancelled:
            return Response(status_code=_CLIENT_CLOSED_STATUS)

        model_name = _model_id()
        chunk_id = sse.new_chunk_id()

        if chat.stream:
            return StreamingResponse(
                _sse_stream(request, session, chunk_id, model_name),
                media_type="text/event-stream",
                headers={
                    "Cache-Control": "no-cache",
                    "X-Accel-Buffering": "no",
                    "Connection": "keep-alive",
                },
            )

        # Non-streaming: consume on the loop, then build one completion.
        try:
            text, finish, completion = await _consume_all(session)
        except SessionConsumed as exc:
            event = exc.event
            if event.code == "cancelled":
                return Response(status_code=_CLIENT_CLOSED_STATUS)
            return JSONResponse(
                status_code=500,
                content=error_json(event.message, "server_error", event.code),
            )
        created = int(time.time())
        return {
            "id": chunk_id,
            "object": "chat.completion",
            "created": created,
            "model": model_name,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": text},
                    "finish_reason": finish,
                }
            ],
            "usage": stats_dict(completion.stats),
        }

    async def _sse_stream(request, session: Session, chunk_id: str, model: str):
        """OpenAI-compatible SSE stream with explicit lifecycle rules."""
        yield sse.role_chunk(chunk_id, model)
        watcher = asyncio.create_task(_watch_disconnect(request, session))
        try:
            async for event in _consume_events(session, config, metrics):
                if event is None:
                    if await request.is_disconnected():
                        session.cancel()
                        return
                    yield sse.HEARTBEAT_COMMENT
                    continue
                if session.cancelled and isinstance(event, ContentDelta):
                    return  # no further SSE data after local cancellation
                if isinstance(event, ContentDelta):
                    yield sse.content_chunk(chunk_id, model, event.text)
                elif isinstance(event, Completion):
                    yield sse.finish_chunk(chunk_id, model, event.finish_reason)
                    yield sse.sse_done()
                    return
                elif isinstance(event, EngineErrorEvent):
                    if event.code == "cancelled" and session.cancelled:
                        return
                    yield sse.error_event(
                        event.message, event.error_type, event.code, session.id
                    )
                    return
        finally:
            watcher.cancel()
            if not session.finalized:
                session.cancel()

    @app.get("/v1/models")
    async def models() -> dict:
        info = engine.model_info
        return {
            "object": "list",
            "data": [
                {
                    "id": info.id if info else _model_id(),
                    "object": "model",
                    "created": 0,
                    "owned_by": info.owned_by if info else "brim",
                }
            ],
        }

    @app.get("/health")
    async def health() -> dict:
        load_error = (
            str(engine.load_error) if engine.load_error is not None else None
        )
        return {
            "status": "ready" if engine.load_error is None else "unavailable",
            "accepting": engine.accepting,
            "backend": config.backend,
            "model": _model_id(),
            "active_sessions": 1 if engine.current_session is not None else 0,
            "queued_sessions": engine.queued_sessions,
            "cleanup_failures": engine.metrics.cleanup_failures,
            "load_error": load_error,
        }

    @app.get("/metrics")
    async def prometheus_metrics() -> Response:
        lines: list[str] = []
        counters = metrics.snapshot()
        lines.append("# TYPE brim_sessions_total counter")
        for name in sorted(counters):
            state = name.replace("brim_", "").replace("_total", "")
            lines.append(f'brim_sessions_total{{metric="{state}"}} {counters[name]}')
        lines.append(
            f"brim_active_sessions {1 if engine.current_session is not None else 0}"
        )
        lines.append(f"brim_queued_sessions {engine.queued_sessions}")
        lines.append(f"brim_cleanup_failures_total {metrics.cleanup_failures}")
        # TTFT summary (median/p95 over the retained window).
        with metrics._lock:  # noqa: SLF001 - same-process aggregate
            ttfts = sorted(metrics.ttfts)
        if ttfts:
            median = ttfts[len(ttfts) // 2]
            p95 = ttfts[min(len(ttfts) - 1, int(len(ttfts) * 0.95))]
            lines.append(f"brim_ttft_median_seconds {median:.6f}")
            lines.append(f"brim_ttft_p95_seconds {p95:.6f}")
        # Telemetry: only genuinely available values are exposed.
        snap = telemetry.snapshot()
        for key, value in snap.json_dict().items():
            if key in ("timestamp", "platform"):
                continue
            lines.append(f"brim_{key} {value}")
        for key, value in engine.backend_memory.items():
            # mx_peak_bytes is process-wide active-allocation peak.
            lines.append(f"brim_{key} {value}")
        return Response(
            media_type="text/plain; version=0.0.4; charset=utf-8",
            content="\n".join(lines) + "\n",
        )

    return app


def _lifespan_for(engine: Engine):
    """Canonical async-generator lifespan (Starlette wraps and calls it)."""

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        engine.start(asyncio.get_running_loop())
        # Backend load runs on the worker; wait so startup fails loudly.
        while not engine.load_done.is_set():
            await asyncio.sleep(0.02)
        if engine.load_error is not None:
            raise RuntimeError(f"backend load failed: {engine.load_error}")
        try:
            yield
        finally:
            # Bounded shutdown; to_thread keeps the loop alive for final SSE
            # error-event delivery while stop() drains queues and cancels.
            await asyncio.to_thread(engine.stop)

    return lifespan


__all__ = ["create_app", "SessionConsumed"]
