"""Darwin-isolated MLX backend — one of the ONLY MLX import sites.

All mlx imports happen lazily inside methods (never at module import time),
so this file itself stays importable on Debian Linux aarch64 for CI checks.
M0 uses stock ``mlx_lm.stream_generate``; ``BatchGenerator`` is bypassed
entirely (see docs/specs/M0-spine-profiler.md §6.2).

M1a (spec §4): with ``--custom-cache`` this backend additionally builds the
BrimQwenAdapter + BrimMlxEngine + MemoryLedger + M1aMetrics stack after
``mlx_lm.load`` and routes ``stream()`` through the engine's token stream
with the same detokenizer semantics as pinned ``mlx_lm.stream_generate``
(clarification 3). With ``custom_cache=False`` the stock M0 path is
bit-for-bit untouched.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import logging
import threading
import time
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

# M1a ledger host reserve (spec §12): the Metal memory limit is already
# clamped below the recommended working set at load time; this reserve
# additionally covers non-MLX host allocations (Python, tokenizer,
# HTTP buffers) inside the ledger's hard budget.
_M1A_HOST_RESERVE_BYTES = 1 * 1024**3  # 1 GiB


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


def resolve_model_revision(model_path: str | None) -> str | None:
    """Stable content identity for a local model checkout (Mode B fix 8).

    SHA-256 over a domain tag, the canonical (key-sorted, whitespace-
    free) serialization of ``config.json``, and every ``.safetensors``
    shard filename + byte size in sorted order. Two different content
    states can never collide; two checkouts of the same snapshot hash
    identically regardless of where they live on disk. Local paths
    never appear in the identity.

    Returns None when the path is not a local directory (a hub id or
    a missing dir): there is no content to hash.
    """
    if not model_path:
        return None
    path = Path(model_path)
    if not path.is_dir():
        return None
    digest = hashlib.sha256(b"brim-model-revision-v1")
    config_file = path / "config.json"
    try:
        raw = config_file.read_bytes()
        # Canonical form: sorted keys, no incidental whitespace, so
        # tooling-level key reordering cannot change the identity.
        digest.update(
            json.dumps(
                json.loads(raw), sort_keys=True, separators=(",", ":")
            ).encode("utf-8")
        )
    except (OSError, ValueError):
        # Missing/unparsable config.json contributes nothing; shard
        # identity still makes the digest content-sensitive.
        pass
    try:
        for shard in sorted(path.glob("*.safetensors")):
            digest.update(shard.name.encode("utf-8"))
            digest.update(str(shard.stat().st_size).encode("ascii"))
    except OSError:
        return None
    return digest.hexdigest()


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
        # M1a custom-cache stack (built in load() only when enabled).
        self._m1a_adapter = None
        self._m1a_engine = None
        self._m1a_ledger = None
        self._m1a_metrics = None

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

        M1a: with the custom cache active, the engine's ``m1a_*`` metrics
        (unprefixed keys with one fixed ``pool`` label) merge here; the
        server renders them with the ``brim_`` prefix, so they surface as
        the spec's ``brim_m1a_*`` names with zero server changes.
        """
        out = self._memory_snapshot_fields()
        if self._max_working_set is not None:
            out["mx_max_recommended_working_set_bytes"] = float(
                self._max_working_set
            )
        if self._m1a_metrics is not None:
            out.update(self._m1a_metrics.export())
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
        if self._config.custom_cache:
            self._build_custom_cache_stack()

    def _build_custom_cache_stack(self) -> None:
        """M1a: adapter + engine + ledger + metrics after mlx_lm.load.

        Subtle assumptions recorded for Mode B review:

        1. The raw model config for layout derivation is reconstructed
           with ``dataclasses.asdict(model.args)`` (outer ModelArgs nests
           ``text_config`` exactly like config.json; the flattening path
           is the same one the pure layout module exercises in Tier 1).
        2. ``model_revision`` for snapshot manifests is a stable content
           identity (Mode B fix 8): SHA-256 over the canonical
           ``config.json`` plus sorted shard filenames/sizes of the
           local checkout, or a digest of the configured model id when
           no local directory exists. No filesystem paths leak into
           manifests, errors, or reports.
        3. The ledger hard budget is the clamped Metal memory limit; the
           host reserve is 1 GiB on top (see _M1A_HOST_RESERVE_BYTES).
        """
        # M1a seam modules import mlx at module level: import here, at
        # load time, so the module itself stays importable on Debian.
        from brim.backends.mlx_engine import BrimMlxEngine  # noqa: PLC0415
        from brim.backends.qwen_adapter import BrimQwenAdapter  # noqa: PLC0415
        from brim.engine.cache_types import MemoryAdmissionError  # noqa: PLC0415
        from brim.engine.memory_ledger import MemoryLedger  # noqa: PLC0415
        from brim.telemetry.m1a_metrics import M1aMetrics  # noqa: PLC0415
        from mlx.utils import tree_flatten  # noqa: PLC0415

        raw_config = self._model_config_dict()
        # Mode B fix 8: a stable content identity (SHA-256 over the
        # canonical config.json + sorted shard names/sizes), never a
        # filesystem path. Hub ids without a local checkout fall back
        # to a digest of the configured id string — still stable, and
        # still free of local paths in manifests/errors/reports.
        resolved_revision = resolve_model_revision(self._config.model)
        if resolved_revision is None:
            resolved_revision = "modelid:" + hashlib.sha256(
                str(self._config.model).encode("utf-8")
            ).hexdigest()
        try:
            adapter = BrimQwenAdapter(
                self._model,
                raw_config=raw_config,
                model_id=self._model_id,
                resolved_revision=str(resolved_revision),
                group_size=self._config.kv_group_size,
                kv_attention_path=self._config.kv_attention_path,
                experimental_compile_decode=(
                    self._config.experimental_compile_decode
                ),
            )
        except MemoryAdmissionError as exc:
            raise BackendFailure(str(exc), code="memory_admission", fatal=True)
        except Exception as exc:
            raise BackendFailure(
                f"custom-cache layout rejected the loaded model: {exc}",
                code="cache_layout",
                fatal=True,
            ) from exc
        budget = self._memory_limit_bytes or self._max_working_set
        if budget is None:
            raise BackendFailure(
                "custom-cache requires a known memory budget (device info "
                "unavailable)",
                code="memory_admission",
                fatal=True,
            )
        ledger = MemoryLedger(
            hard_budget_bytes=int(budget),
            host_reserve_bytes=_M1A_HOST_RESERVE_BYTES,
        )
        try:
            weight_bytes = int(
                sum(arr.nbytes for _, arr in tree_flatten(self._model.parameters()))
            )
            ledger.register_weights(weight_bytes)
        except MemoryAdmissionError as exc:
            raise BackendFailure(str(exc), code="memory_admission", fatal=True)
        metrics = M1aMetrics()
        try:
            engine = BrimMlxEngine(
                adapter,
                max_tokens=self._config.custom_cache_max_tokens,
                page_size=self._config.kv_page_size_tokens,
                prefill_step_size=self._config.mlx_prefill_step_size,
                ledger=ledger,
                metrics=metrics,
            )
        except MemoryAdmissionError as exc:
            # Worst-case 64K sequence reservation exceeded the ledger:
            # fail at startup, never silently shrink or swap (spec §12).
            raise BackendFailure(
                f"insufficient ledger capacity for a {self._config.custom_cache_max_tokens}-token "
                f"custom cache: {exc}",
                code="memory_admission",
                fatal=True,
            )
        except Exception as exc:
            raise BackendFailure(
                f"custom-cache engine init failed: {exc}",
                code="cache_layout",
                fatal=True,
            ) from exc
        self._m1a_adapter = adapter
        self._m1a_ledger = ledger
        self._m1a_metrics = metrics
        self._m1a_engine = engine
        logger.info(
            "M1a custom cache active: max_tokens=%d page_size=%d group=%d path=%s "
            "compile=%s",
            self._config.custom_cache_max_tokens,
            self._config.kv_page_size_tokens,
            self._config.kv_group_size,
            self._config.kv_attention_path,
            self._config.experimental_compile_decode,
        )

    def _model_config_dict(self) -> dict:
        """Raw config mapping from the loaded model's parsed args."""
        args = getattr(self._model, "args", None)
        if args is None or not dataclasses.is_dataclass(args):
            lm = getattr(self._model, "language_model", None)
            args = getattr(lm, "args", None)
        if args is None or not dataclasses.is_dataclass(args):
            raise BackendFailure(
                "custom-cache requires a dataclass model args object for "
                "layout derivation (qwen3_5 family)",
                code="cache_layout",
                fatal=True,
            )
        return dataclasses.asdict(args)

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
        if self._m1a_engine is not None:
            yield from self._stream_custom_cache(request)
            return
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

    def _stream_custom_cache(
        self, request: ChatMessages
    ) -> Iterator[ContentDelta | Completion]:
        """M1a custom-cache stream (spec §11 + clarification 3).

        Mirrors pinned ``mlx_lm.stream_generate`` semantics exactly:
        ``detokenizer.reset()`` once, ``add_token`` before reading
        ``last_segment``, EOS break BEFORE ``add_token``,
        ``finalize()`` + any final ``last_segment`` text BEFORE the
        Completion, and ``generation_tokens`` counts the EOS token
        (n+1 at the EOS iteration). Zero trailing truncation.
        """
        engine = self._m1a_engine
        assert engine is not None
        tokenizer = self._tokenizer
        mx = self._mx
        prompt = self._render_prompt(request)
        sampler = self._make_sampler(request)
        token_ids = tokenizer.encode(prompt)
        prompt_tokens = len(token_ids)
        detokenizer = tokenizer.detokenizer
        detokenizer.reset()
        eos_ids = tokenizer.eos_token_ids
        finish = "length"
        generation_tokens = 0
        t_start = time.perf_counter()
        t_first: float | None = None
        gen = engine.generate(
            token_ids,
            max_new_tokens=request.max_tokens,
            sampler=sampler,
        )
        try:
            for token, _logprobs in gen:
                if t_first is None:
                    # Mode B fix 9: t_first is the time to the FIRST
                    # TOKEN, recorded the moment it arrives — BEFORE
                    # the EOS check and before any detokenization, so
                    # a first-token EOS or a slow multi-byte text
                    # prefix can no longer fake prompt throughput.
                    t_first = time.perf_counter()
                if token in eos_ids:
                    # EOS counts toward generation_tokens (stock n+1).
                    generation_tokens += 1
                    finish = "stop"
                    break
                detokenizer.add_token(token)
                last_segment = detokenizer.last_segment
                if last_segment:
                    yield ContentDelta(text=last_segment)
                generation_tokens += 1
            else:
                t_first = t_first or time.perf_counter()
            # Final flush: any trailing bytes land BEFORE Completion.
            detokenizer.finalize()
            last_segment = detokenizer.last_segment
            if last_segment:
                yield ContentDelta(text=last_segment)
        finally:
            # Deterministic cleanup: closing the generator drains any
            # outstanding decode step and discards the sequence (EOS
            # stop, client disconnect, cancellation), then a public
            # synchronize so request-local references release safely.
            gen.close()
            try:
                mx.synchronize()  # type: ignore[union-attr]
            except Exception:  # pragma: no cover - defensive
                logger.debug("mx.synchronize() after custom stream failed",
                             exc_info=True)
        now = time.perf_counter()
        prompt_tps = (
            prompt_tokens / (t_first - t_start)
            if t_first is not None and t_first > t_start
            else None
        )
        generation_tps = (
            generation_tokens / (now - t_first)
            if t_first is not None and generation_tokens > 0 and now > t_first
            else None
        )
        peak_memory_bytes: int | None = None
        try:
            peak_memory_bytes = int(mx.get_peak_memory())  # type: ignore[union-attr]
        except Exception:  # pragma: no cover - defensive
            logger.debug("mx.get_peak_memory() unavailable", exc_info=True)
        yield Completion(
            finish_reason=finish,
            stats=GenerationStats(
                prompt_tokens=prompt_tokens,
                generation_tokens=generation_tokens,
                prompt_tps=prompt_tps,
                generation_tps=generation_tps,
                peak_memory_bytes=peak_memory_bytes,
            ),
        )

    def close(self) -> None:
        """Shutdown / abnormal-cleanup path: clear MLX buffer cache."""
        if self._m1a_engine is not None:
            try:
                self._m1a_engine.close()
            except Exception:  # pragma: no cover - defensive
                logger.warning("custom-cache engine close failed", exc_info=True)
            self._m1a_engine = None
            self._m1a_adapter = None
            self._m1a_ledger = None
            self._m1a_metrics = None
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
