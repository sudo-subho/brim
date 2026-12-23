"""Darwin-isolated MLX backend — the ONLY module permitted to import mlx/mlx_lm.

All mlx imports happen lazily inside methods (never at module import time),
so this file itself stays importable on Debian Linux aarch64 for CI checks.
M0 uses stock ``mlx_lm.stream_generate``; ``BatchGenerator`` is bypassed
entirely (see docs/specs/M0-spine-profiler.md §6.2).
"""

from __future__ import annotations

import logging
import threading
from pathlib import Path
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
from brim.config import BrimConfig

logger = logging.getLogger("brim.mlx")

# Stage B fix 1: safety headroom on top of raw weight bytes for the
# pre-load admission check (KV/activation scratch above the shards).
_ADMISSION_HEADROOM_BYTES = 2 * 1024**3  # 2 GiB


def _fmt_gb(num_bytes: float) -> str:
    return f"{num_bytes / 1024**3:.1f} GiB"


def estimate_model_bytes(model_path: str | None) -> int | None:
    """Total ``.safetensors`` shard bytes under a local model directory.

    Returns None when the path is not a local directory with shards —
    a hub revision id or a missing dir is not estimable; load handles it.
    """
    if not model_path:
        return None
    path = Path(model_path)
    if not path.is_dir():
        return None
    total = 0
    try:
        for shard in sorted(path.glob("*.safetensors")):
            total += shard.stat().st_size
    except OSError:
        return None
    return total or None


def pre_load_admission(
    model_bytes: int | None,
    max_working_set_bytes: int | None,
    available_bytes: int | None,
    headroom_bytes: int = _ADMISSION_HEADROOM_BYTES,
) -> tuple[bool, str | None]:
    """Stage B fix 1, pure decision: may these weights be allocated?

    Compares shard bytes + safety headroom against the Metal recommended
    working set and current available memory. Unknown inputs skip their
    check (guardrails, not fabrication); only a measured violation fails.
    """
    if model_bytes is None:
        return True, None
    needed = model_bytes + headroom_bytes
    if (
        max_working_set_bytes is not None
        and needed > max_working_set_bytes
    ):
        return False, (
            f"refusing to load: model shards {_fmt_gb(model_bytes)} + "
            f"headroom {_fmt_gb(headroom_bytes)} exceed the Metal "
            f"recommended working set {_fmt_gb(max_working_set_bytes)}"
        )
    if available_bytes is not None and needed > available_bytes:
        return False, (
            f"refusing to load: model shards {_fmt_gb(model_bytes)} + "
            f"headroom {_fmt_gb(headroom_bytes)} exceed current available "
            f"memory {_fmt_gb(available_bytes)}"
        )
    return True, None


def _render_chat(messages: tuple[tuple[str, str], ...]) -> list[dict[str, str]]:
    """Canonical text-only message rendering shared with the stock benchmark
    target (benchmarks/m0_bench.py) to guarantee identical prompt rendering
    and tokenization — no double-BOS drift (spec Addendum A4).
    """
    return [{"role": role, "content": content} for role, content in messages]


class MlxBackend:
    """Real macOS Metal/MLX backend. Exclusive property of the worker thread."""

    def __init__(self, config: BrimConfig) -> None:
        self._config = config
        self._mx = None
        self._mlx_lm = None
        self._model = None
        self._tokenizer = None
        self._device_info: dict | None = None
        self._max_working_set: int | None = None
        # Stage B fix 2: the clamped limit actually applied at load time.
        self._memory_limit_bytes: int | None = None
        self._model_id: str = str(config.model)
        self._lock = threading.Lock()

    # -- helpers ----------------------------------------------------------

    def _memory_snapshot_fields(self) -> dict[str, float]:
        """MLX allocator metrics: active, cache, active+cache, peak (bytes).

        ``get_peak_memory`` tracks active allocations only and is
        process-wide — never per-request, never summed with cache.
        """
        mx = self._mx
        if mx is None:
            return {}
        out: dict[str, float] = {}
        try:
            out["mx_active_bytes"] = float(mx.get_active_memory())
        except Exception:
            pass
        try:
            out["mx_cache_bytes"] = float(mx.get_cache_memory())
        except Exception:
            pass
        if "mx_active_bytes" in out and "mx_cache_bytes" in out:
            out["mx_active_plus_cache_bytes"] = (
                out["mx_active_bytes"] + out["mx_cache_bytes"]
            )
        try:
            out["mx_peak_bytes"] = float(mx.get_peak_memory())
        except Exception:
            pass
        try:
            # Stage B fix 2: the effective Metal memory limit as applied
            # by mx.set_memory_limit() (read back, never assumed).
            out["mx_memory_limit_bytes"] = float(mx.get_memory_limit())
        except Exception:
            pass
        return out

    def memory_fields(self) -> dict[str, float]:
        """Worker-thread-side snapshot (never fabricated).

        Includes the Metal maximum recommended working-set size when the
        device exposes it (Mode B fix 7: the probe result is exported, not
        silently kept private).
        """
        out = self._memory_snapshot_fields()
        if self._max_working_set is not None:
            out["mx_max_recommended_working_set_bytes"] = float(
                self._max_working_set
            )
        return out

    def _probe_device_info(self) -> None:
        mx = self._mx
        assert mx is not None
        try:
            self._device_info = dict(mx.device_info())
        except Exception:
            self._device_info = None
        if self._device_info is not None:
            value = self._device_info.get("max_recommended_working_set_size")
            if isinstance(value, (int, float)) and value > 0:
                self._max_working_set = int(value)
            else:
                # Graceful fallback: explicit warning, continue.
                logger.warning(
                    "mx.device_info() did not expose "
                    "'max_recommended_working_set_size'; reporting unavailable"
                )

    # -- backend protocol (worker thread only) ----------------------------

    def load(self) -> None:
        # Import MLX only inside this module, only when actually loading.
        import mlx.core as mx  # noqa: PLC0415 — the sanctioned import site
        import mlx_lm  # noqa: PLC0415

        self._mx = mx
        self._mlx_lm = mlx_lm
        # Device info first (Stage B fix 2): the working-set ceiling is
        # needed by the admission check and the memory-limit clamp below.
        self._probe_device_info()
        # Stage B fix 1: pre-load admission BEFORE any Metal allocation —
        # shard bytes + headroom vs the Metal working set and available
        # memory. Fail fast with a readable error, never a swap spike.
        from brim.telemetry.macos_mem import current_available_bytes  # noqa: PLC0415

        ok, reason = pre_load_admission(
            estimate_model_bytes(self._config.model),
            self._max_working_set,
            current_available_bytes(),
        )
        if not ok:
            raise BackendFailure(
                reason or "memory admission failed",
                code="memory_admission",
                fatal=True,
            )
        # Explicit MLX buffer-cache cap BEFORE model loading (spec §6.2).
        mx.set_cache_limit(self._config.mlx_cache_limit_mb * 1024 * 1024)
        # Stage B fix 2: Metal memory limit, clamped below the device's
        # recommended working set, applied before weights load.
        limit_bytes = int(self._config.mlx_memory_limit_gb * 1024**3)
        if (
            self._max_working_set is not None
            and limit_bytes > self._max_working_set
        ):
            logger.warning(
                "memory limit %s clamped to Metal recommended working set %s",
                _fmt_gb(limit_bytes),
                _fmt_gb(self._max_working_set),
            )
            limit_bytes = self._max_working_set
        self._memory_limit_bytes = limit_bytes
        mx.set_memory_limit(limit_bytes)
        self._model, self._tokenizer = mlx_lm.load(self._config.model)
        if hasattr(self._tokenizer, "chat_template") is False and not (
            getattr(self._tokenizer, "chat_template", None)
        ):
            raise BackendFailure(
                "tokenizer has no chat template; M0 requires chat rendering",
                code="tokenizer_incompatible",
                fatal=True,
            )

    def model_info(self) -> ModelInfo:
        return ModelInfo(
            id=self._model_id,
            owned_by="brim",
            backend="mlx",
            context_limit=self._config.max_context_tokens,
        )

    def _render_prompt(self, request: ChatMessages) -> str:
        """Render with the model tokenizer's chat template.

        Identical to the stock benchmark path: apply_chat_template(...,
        add_generation_prompt=True) exactly once — the tokenizer handles BOS
        insertion, so the caller must never prepend one (no double-BOS drift).
        """
        return self._tokenizer.apply_chat_template(
            _render_chat(request.messages),
            add_generation_prompt=True,
            tokenize=False,
        )

    def preflight(self, request: ChatMessages) -> PreflightResult:
        if self._tokenizer is None:
            raise BackendFailure("backend not loaded", code="not_loaded", fatal=True)
        prompt = self._render_prompt(request)
        prompt_tokens = len(self._tokenizer.encode(prompt))
        if prompt_tokens + request.max_tokens > self._config.max_context_tokens:
            return PreflightResult(
                ok=False,
                prompt_tokens=prompt_tokens,
                max_tokens=request.max_tokens,
                reason=(
                    f"prompt {prompt_tokens} + max_tokens {request.max_tokens} "
                    f"exceeds context limit {self._config.max_context_tokens}"
                ),
                error_code="context_length",
            )
        return PreflightResult(
            ok=True, prompt_tokens=prompt_tokens, max_tokens=request.max_tokens
        )

    def _make_sampler(self, request: ChatMessages):
        """Map sampling through the pinned MLX-LM API (0.32.2).

        ``make_sampler`` lives in ``mlx_lm.sample_utils`` (Mode B fix 5).
        Sampler failures surface explicitly — never a silent greedy
        fallback that would ignore ``temperature``/``top_p``: a missing
        module is a fatal pinned-dependency mismatch; a rejected parameter
        combination is a request-level failure.
        """
        try:
            from mlx_lm.sample_utils import make_sampler  # noqa: PLC0415
        except ImportError as exc:
            raise BackendFailure(
                "sampler API unavailable in pinned mlx-lm",
                code="sampler_unavailable",
                fatal=True,
            ) from exc
        temp = request.temperature if request.temperature is not None else 0.0
        # Mode B re-check fix 5: pinned make_sampler() returns greedy only
        # for temp == 0; with temp > 0 it evaluates 0 < top_p < 1.0, so an
        # omitted top_p must mean "no nucleus filtering" (1.0) — passing
        # None raises TypeError, surfaced as a spurious sampler_error.
        top_p = 1.0 if request.top_p is None else request.top_p
        try:
            return make_sampler(temp, top_p)
        except Exception as exc:
            raise BackendFailure(
                "sampler creation failed", code="sampler_error"
            ) from exc

    def stream(
        self, request: ChatMessages
    ) -> Iterator[ContentDelta | Completion]:
        if self._model is None or self._tokenizer is None:
            raise BackendFailure("backend not loaded", code="not_loaded", fatal=True)
        mlx_lm = self._mlx_lm
        prompt = self._render_prompt(request)
        sampler = self._make_sampler(request)
        kwargs: dict = {
            "max_tokens": request.max_tokens,
            # Stage B fix 2: chunked prefill step (Decode-Priority 512-tok
            # Chunked Prefill); flows to generate_step via stream_generate
            # kwargs in the pinned mlx-lm 0.32.2.
            "prefill_step_size": self._config.mlx_prefill_step_size,
        }
        if sampler is not None:
            kwargs["sampler"] = sampler
        gen = mlx_lm.stream_generate(self._model, self._tokenizer, prompt, **kwargs)
        try:
            for response in gen:
                text = getattr(response, "text", "") or ""
                finish = getattr(response, "finish_reason", None)
                # Mode B fix 2: the terminal GenerationResponse can carry a
                # final text segment — emit it BEFORE the Completion, never
                # silently truncate.
                if text:
                    yield ContentDelta(text=text)
                if finish in ("stop", "length"):
                    peak_gb = getattr(response, "peak_memory", None)
                    yield Completion(
                        finish_reason=finish,
                        stats=GenerationStats(
                            prompt_tokens=getattr(response, "prompt_tokens", 0) or 0,
                            generation_tokens=(
                                getattr(response, "generation_tokens", 0) or 0
                            ),
                            prompt_tps=getattr(response, "prompt_tps", None),
                            generation_tps=getattr(response, "generation_tps", None),
                            # GenerationResponse.peak_memory is process-wide
                            # and in GB: convert to bytes (Mode B fix 7),
                            # never summed with cache or reported per-request.
                            peak_memory_bytes=(
                                int(peak_gb * 1e9) if peak_gb is not None else None
                            ),
                        ),
                    )
                    break
        finally:
            # Deterministic cleanup (spec §6.2): close the live generator so
            # mlx-lm unwinds its wired-limit context and synchronizes its
            # stream, then run a public mx.synchronize() so pending GPU work
            # is complete before request-local references are released
            # (Mode B fix 7). The buffer cache is NOT cleared here — only on
            # close()/abnormal cleanup via the worker's hook.
            gen.close()
            try:
                self._mx.synchronize()  # type: ignore[union-attr]
            except Exception:  # pragma: no cover - defensive
                logger.debug("mx.synchronize() after stream close failed",
                             exc_info=True)

    def close(self) -> None:
        """Shutdown / abnormal-cleanup path: clear MLX buffer cache."""
        mx = self._mx
        try:
            if mx is not None:
                mx.synchronize()
                mx.clear_cache()
        except Exception:
            pass
        self._model = None
        self._tokenizer = None
        self._mx = None
        self._mlx_lm = None

    def clear_cache_after_abnormal_cleanup(self) -> None:
        """Invoked by the worker after cancellation/error cleanup."""
        mx = self._mx
        try:
            if mx is not None:
                mx.synchronize()
                mx.clear_cache()
        except Exception:
            pass

    def clear_cache_if_idle(self) -> None:
        """Idle path (Stage B fix 2): the worker invokes this once after
        ``mlx_idle_clear_cache_seconds`` of no active session — releases
        the buffer cache so idle pages return to the OS."""
        mx = self._mx
        try:
            if mx is not None:
                mx.synchronize()
                mx.clear_cache()
        except Exception:
            pass
