"""Deterministic mock backend for Debian 13 ARM64 CI.

Behaviour is controlled by tests through constructor arguments and the
request payload: token sequences derive from a *named fixture* plus a
deterministic hash of the prompt — never wall-clock randomness.
"""

from __future__ import annotations

import hashlib
import threading
import time
from typing import Iterator

from brim.backends.base import (
    BackendFailure,
    ChatMessages,
    Completion,
    ContentDelta,
    GenerationStats,
    ModelInfo,
    PreflightResult,
)

_VOCAB = [
    "alpha", "beta", "gamma", "delta", "epsilon", "zeta", "eta", "theta",
    "iota", "kappa", "lambda", "mu", "nu", "xi", "omicron", "pi",
]

# Named fixtures: fixed token sequences (tests select by name).
FIXTURES: dict[str, tuple[str, ...]] = {
    "abc": ("a", "b", "c", "d", "e", "f", "g", "h"),
    "counting": tuple(str(i) for i in range(16)),
    "prose": (
        "the", "spine", "streams", "tokens", "through", "a", "single",
        "worker", "thread", "with", "bounded", "queues", "and", "clean",
        "cancellation", "paths",
    ),
}


class MockBackend:
    """Deterministic scripted streamer. Runs entirely on the worker thread."""

    def __init__(
        self,
        *,
        context_limit: int = 8192,
        fixture: str = "prose",
        token_delay: float = 0.0,
        prefill_delay: float = 0.0,
        fail_before_first_token: bool = False,
        fail_at_deltas: tuple[int, ...] = (),
    ) -> None:
        if fixture not in FIXTURES:
            raise ValueError(f"unknown mock fixture {fixture!r}")
        self.context_limit = context_limit
        self.fixture = fixture
        self.token_delay = token_delay
        self.prefill_delay = prefill_delay
        self.fail_before_first_token = fail_before_first_token
        self.fail_at_deltas = tuple(fail_at_deltas)

        # Counters and recording (read by tests; written only on worker).
        self.loads = 0
        self.streams_started = 0
        self.streams_completed = 0
        self.streams_cancelled = 0
        self.closes = 0
        self.preflights = 0
        self.thread_ids: set[int] = set()
        self.last_stream_thread: int | None = None
        self._lock = threading.Lock()

    # -- backend protocol -------------------------------------------------

    def load(self) -> None:
        with self._lock:
            self.loads += 1

    def model_info(self) -> ModelInfo:
        return ModelInfo(
            id=f"brim-mock-{self.fixture}",
            owned_by="brim",
            backend="mock",
            context_limit=self.context_limit,
        )

    def tokenize(self, text: str) -> list[str]:
        """Deterministic prompt token counting (whitespace tokens)."""
        return text.split()

    def _render(self, request: ChatMessages) -> str:
        return "\n".join(f"{role}: {content}" for role, content in request.messages)

    def preflight(self, request: ChatMessages) -> PreflightResult:
        with self._lock:
            self.preflights += 1
            self.thread_ids.add(threading.get_ident())
        if self.prefill_delay:
            time.sleep(self.prefill_delay)
        prompt_tokens = len(self.tokenize(self._render(request)))
        if prompt_tokens + request.max_tokens > self.context_limit:
            return PreflightResult(
                ok=False,
                prompt_tokens=prompt_tokens,
                max_tokens=request.max_tokens,
                reason=(
                    f"prompt {prompt_tokens} + max_tokens {request.max_tokens} "
                    f"exceeds context limit {self.context_limit}"
                ),
                error_code="context_length",
            )
        return PreflightResult(ok=True, prompt_tokens=prompt_tokens, max_tokens=request.max_tokens)

    def stream(self, request: ChatMessages) -> Iterator[ContentDelta | Completion]:
        with self._lock:
            self.streams_started += 1
            self.last_stream_thread = threading.get_ident()
            self.thread_ids.add(threading.get_ident())
        base = FIXTURES[self.fixture]
        seed = int.from_bytes(
            hashlib.sha256(self._render(request).encode()).digest()[:8], "big"
        )
        # Deterministic sequence: fixture tokens permuted by the prompt hash.
        tokens: list[str] = []
        i = 0
        while len(tokens) < request.max_tokens:
            tokens.append(base[(seed + i) % len(base)])
            i += 1

        emitted = 0
        completed = False
        try:
            if self.fail_before_first_token:
                raise BackendFailure(
                    "mock failure before first token", code="mock_prefirst"
                )
            for idx in range(request.max_tokens):
                if self.token_delay:
                    time.sleep(self.token_delay)
                if idx in self.fail_at_deltas:
                    raise BackendFailure(
                        f"mock failure after delta {idx}", code="mock_midthread"
                    )
                yield ContentDelta(text=" " + tokens[idx] if idx else tokens[idx])
                emitted += 1
            # Natural length exhaustion is a length finish; a fixture that
            # reaches its end under max_tokens finishes with stop.
            finish = "length" if request.max_tokens >= len(base) * 4 else "stop"
            completed = True
            yield Completion(
                finish_reason=finish,
                stats=GenerationStats(
                    prompt_tokens=len(self.tokenize(self._render(request))),
                    generation_tokens=emitted,
                ),
            )
        finally:
            if completed:
                with self._lock:
                    self.streams_completed += 1
            else:
                with self._lock:
                    self.streams_cancelled += 1

    def close(self) -> None:
        with self._lock:
            self.closes += 1

    def memory_fields(self) -> dict[str, float]:
        """Mock has no MLX allocator; empty dict (never fabricated zeros)."""
        return {}
