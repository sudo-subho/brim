"""Linux-safe backend protocol and generation event types.

This module must remain importable without MLX on Debian 13 aarch64.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator, Protocol, runtime_checkable


@dataclass(slots=True, frozen=True)
class ModelInfo:
    """Static model/capability information exposed by a backend."""

    id: str
    owned_by: str = "brim"
    backend: str = "mock"
    context_limit: int | None = None


@dataclass(slots=True, frozen=True)
class PreflightResult:
    """Outcome of tokenize/preflight without running prefill."""

    ok: bool
    prompt_tokens: int = 0
    max_tokens: int = 0
    reason: str | None = None
    error_code: str | None = None  # "context_length" -> HTTP 400/413 before SSE


@dataclass(slots=True, frozen=True)
class GenerationStats:
    """Available generation statistics."""

    prompt_tokens: int = 0
    generation_tokens: int = 0
    prompt_tps: float | None = None
    generation_tps: float | None = None
    peak_memory_bytes: float | None = None  # process-wide, MLX semantics


@dataclass(slots=True, frozen=True)
class ContentDelta:
    """One emitted piece of generated text."""

    text: str


@dataclass(slots=True, frozen=True)
class Completion:
    """Normal completion of a generation."""

    finish_reason: str  # "stop" or "length"
    stats: GenerationStats | None = None


@dataclass(slots=True, frozen=True)
class BackendFailure(Exception):
    """Backend failure during preflight or generation.

    `fatal=True` classifies failures the worker should not recover from.
    """

    message: str
    code: str = "backend_error"
    fatal: bool = False

    def __str__(self) -> str:  # pragma: no cover - trivial
        return self.message


GenerationEvent = ContentDelta | Completion


@dataclass(slots=True, frozen=True)
class ChatMessages:
    """Text-only chat request payload handed to the backend."""

    messages: tuple[tuple[str, str], ...]  # (role, content)
    max_tokens: int
    temperature: float | None
    top_p: float | None


@runtime_checkable
class InferenceBackend(Protocol):
    """Every operation runs on the inference worker thread."""

    def load(self) -> None: ...

    def model_info(self) -> ModelInfo: ...

    def preflight(self, request: ChatMessages) -> PreflightResult: ...

    def stream(self, request: ChatMessages) -> Iterator[ContentDelta | Completion]: ...

    def close(self) -> None: ...


def stats_dict(stats: GenerationStats | None) -> dict[str, int | float | None]:
    """Usage counters for OpenAI-style responses (never fabricated)."""
    if stats is None:
        return {
            "prompt_tokens": None,
            "completion_tokens": None,
            "total_tokens": None,
        }
    return {
        "prompt_tokens": stats.prompt_tokens,
        "completion_tokens": stats.generation_tokens,
        "total_tokens": stats.prompt_tokens + stats.generation_tokens,
    }


__all__ = [
    "BackendFailure",
    "ChatMessages",
    "Completion",
    "ContentDelta",
    "GenerationEvent",
    "GenerationStats",
    "InferenceBackend",
    "ModelInfo",
    "PreflightResult",
    "stats_dict",
]
