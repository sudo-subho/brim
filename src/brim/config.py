"""Validated configuration and safety limits for brim serve.

Guardrails, not auto-tuning: M0 never raises context or cache limits based on
detected free RAM. Every setting has a CLI flag and a BRIM_* environment
variable equivalent.
"""

from __future__ import annotations

import dataclasses
import os
from dataclasses import dataclass

_ENV_PREFIX = "BRIM_"


class ConfigError(Exception):
    """Raised for invalid configuration combinations at startup."""


@dataclass(slots=True)
class BrimConfig:
    backend: str = "mock"
    host: str = "127.0.0.1"
    port: int = 8000
    model: str | None = None
    max_active_sessions: int = 1
    max_queued_sessions: int = 8
    session_buffer_events: int = 64
    max_request_bytes: int = 1_048_576
    max_context_tokens: int = 8192
    default_max_tokens: int = 512
    max_output_tokens: int = 4096
    # Stage B fix 2: mlx 0.33.0 memory controls. The cache limit caps the
    # MLX buffer cache; the memory limit caps Metal allocations and is
    # clamped below max_recommended_working_set_size at load time.
    mlx_cache_limit_mb: int = 1536
    mlx_memory_limit_gb: float = 20.0
    # Optional idle cache clear (Stage B fix 2): after this many idle
    # seconds the worker runs mx.synchronize() + mx.clear_cache() once;
    # None disables the behavior.
    mlx_idle_clear_cache_seconds: float | None = None
    # Stage B fix 2: chunked-prefill step passed to mlx_lm.stream_generate
    # (Decode-Priority 512-tok Chunked Prefill, locked pillar).
    mlx_prefill_step_size: int = 512
    # Stage B fix 1: bypass the exclusive serve lockfile (opt-in).
    allow_multiple: bool = False
    heartbeat_seconds: float = 15.0
    shutdown_grace_seconds: float = 5.0

    def validate(self) -> None:
        if self.backend not in ("mock", "mlx"):
            raise ConfigError(f"backend must be 'mock' or 'mlx', got {self.backend!r}")
        if self.backend == "mlx" and not self.model:
            raise ConfigError("--model is required when --backend mlx")
        # M0 supports exactly one active session.
        if self.max_active_sessions != 1:
            raise ConfigError(
                "M0 requires --max-active-sessions == 1 "
                f"(got {self.max_active_sessions})"
            )
        if self.max_queued_sessions < 1:
            raise ConfigError("max_queued_sessions must be >= 1")
        if self.session_buffer_events < 1:
            raise ConfigError("session_buffer_events must be >= 1")
        if self.max_request_bytes < 1:
            raise ConfigError("max_request_bytes must be >= 1")
        if self.max_context_tokens < 1:
            raise ConfigError("max_context_tokens must be >= 1")
        if not (1 <= self.default_max_tokens <= self.max_output_tokens):
            raise ConfigError("default_max_tokens must be in [1, max_output_tokens]")
        if self.max_output_tokens > self.max_context_tokens:
            raise ConfigError("max_output_tokens must not exceed max_context_tokens")
        if self.mlx_cache_limit_mb < 1:
            raise ConfigError("mlx_cache_limit_mb must be >= 1")
        if self.mlx_memory_limit_gb <= 0:
            raise ConfigError("mlx_memory_limit_gb must be > 0")
        if (
            self.mlx_idle_clear_cache_seconds is not None
            and self.mlx_idle_clear_cache_seconds <= 0
        ):
            raise ConfigError(
                "mlx_idle_clear_cache_seconds must be > 0 or unset"
            )
        if self.mlx_prefill_step_size < 1:
            raise ConfigError("mlx_prefill_step_size must be >= 1")
        if self.heartbeat_seconds <= 0:
            raise ConfigError("heartbeat_seconds must be > 0")
        if self.shutdown_grace_seconds < 0:
            raise ConfigError("shutdown_grace_seconds must be >= 0")

    def apply_env(self, env: dict[str, str] | None = None) -> None:
        """Override fields from BRIM_* environment variables."""
        source = os.environ if env is None else env
        for field in dataclasses.fields(self):
            key = _ENV_PREFIX + field.name.upper()
            if key not in source:
                continue
            raw = source[key]
            current = getattr(self, field.name)
            try:
                if isinstance(current, bool):
                    setattr(self, field.name, raw.lower() in ("1", "true", "yes"))
                elif isinstance(current, int):
                    setattr(self, field.name, int(raw))
                elif isinstance(current, float):
                    setattr(self, field.name, float(raw))
                elif current is None:
                    # Optional field (e.g. mlx_idle_clear_cache_seconds):
                    # coerce by the declared annotation, never store the
                    # raw string.
                    annotation = str(field.type)
                    if "float" in annotation:
                        setattr(self, field.name, float(raw))
                    elif "int" in annotation:
                        setattr(self, field.name, int(raw))
                    else:
                        setattr(self, field.name, raw)
                else:
                    setattr(self, field.name, raw)
            except ValueError as exc:
                raise ConfigError(f"invalid value for {key}: {raw!r}") from exc


# CLI flag names for brim serve (argparse wiring lives in cli.py).
SERVE_FLAGS: dict[str, str] = {
    "backend": "--backend",
    "host": "--host",
    "port": "--port",
    "model": "--model",
    "max_active_sessions": "--max-active-sessions",
    "max_queued_sessions": "--max-queued-sessions",
    "session_buffer_events": "--session-buffer-events",
    "max_request_bytes": "--max-request-bytes",
    "max_context_tokens": "--max-context-tokens",
    "default_max_tokens": "--default-max-tokens",
    "max_output_tokens": "--max-output-tokens",
    # Stage B fix 2: canonical flag name --cache-limit-mb; the original
    # --mlx-cache-limit-mb stays as an alias in cli.py.
    "mlx_cache_limit_mb": "--cache-limit-mb",
    "mlx_memory_limit_gb": "--memory-limit-gb",
    "mlx_idle_clear_cache_seconds": "--idle-clear-cache-s",
    "mlx_prefill_step_size": "--prefill-step-size",
    "allow_multiple": "--allow-multiple",
    "heartbeat_seconds": "--heartbeat-seconds",
    "shutdown_grace_seconds": "--shutdown-grace-seconds",
}
