"""M1a engine: chunked prefill, 1-step overlapped decode, snapshots.

One of the ONLY four modules permitted to import ``mlx``/``mlx_lm``
(spec §4). This module imports ``mlx.core`` only; the adapter and
caches own all model interaction.

Seam 3 (Architecture v1.1 §1): this engine owns the generation loop —
512-token chunked prefill, the one-step overlapped decode schedule,
cooperative cancellation with drain, RAM snapshots/forks, and the
per-sequence admission that talks to the byte ledger.

Loop shape (spec §11, clarifications 1-3 baked in):

- Prefill runs in ``prefill_step_size`` chunks; after EVERY chunk the
  engine synchronously evaluates the chunk's logits AND every cache
  state array, then asserts all layer offsets advanced by exactly the
  chunk length (upstream bug #1644 defense + clarification 1).
- Decode schedules exactly one step ahead:
  ``mx.async_eval(next_y, next_logprobs, *cache_state_arrays(caches))``
  is queued BEFORE the current token is yielded, so the consumer's
  detokenization overlaps the next step's compute. No second step may
  be scheduled while one is outstanding (DecodeScheduler enforces it).
- The FINAL yielded token schedules no successor: at any quiescent
  retained state, the next decode input is exactly the last yielded
  token, unprocessed. ``snapshot()``/``restore()``/``resume=True``
  build on that invariant.

Subtle assumptions recorded for Mode B review:

1. A sequence is RETAINED after a normally-completed generate
   (scheduler stays READY) and is reused by ``generate(resume=True)``
   to continue decoding without re-prefill. A cancelled/closed
   generator DISCARDS retained state (caches reset) — snapshots are
   legal only across normal completion boundaries, matching the
   scheduler's READY-only snapshot rule.
2. ``resume=True`` is a keyword EXTENSION of the spec's generate
   signature (the fork/continue flow needs it); it never re-yields the
   retained pending token. Deviation is additive only.
3. ``max_new_tokens == 0`` skips prefill entirely and yields nothing.
4. Cancellation between prefill chunks completes the current
   synchronous chunk (its cache updates are already evaluated), then
   exits; mid-decode cancellation drains the one outstanding step and
   discards, so the cache is never reused with half-applied updates.
   An ordinary exception on the decode path ALSO drains the one
   outstanding step (so no async update lands in a discarded cache),
   discards the sequence, and re-raises the ORIGINAL exception; a
   drain-machinery failure during that cleanup marks the engine FAILED
   but never masks the original error (Mode B fix 2).
5. ``drain()`` failures mark the engine FAILED permanently (no cache
   reuse); ``close()`` is idempotent and refuses to run with an
   outstanding decode step (drain first).
6. Restore is ATOMIC (Mode B fix 3): every layer is restored into a
   freshly constructed staging cache list, deep-copied, synchronously
   evaluated, and offset-validated there; only then are the caches,
   token history, pending token, and determinism metadata swapped
   under the state lock. Any failure discards staging, releases the
   overlap reservation, and leaves the previous live sequence
   untouched. The overlap window (old + new state coexisting) is
   covered by a snapshot-pool reservation released afterwards; the
   restored steady state stays covered by the engine's worst-case
   sequence reservation plus the snapshot's own reservation.
   6b. Snapshots and ``resume=True`` are legal only for deterministic
   GREEDY sequences: ``generate`` declares this via
   ``deterministic_greedy=True`` and snapshot/restore/resume reject
   everything else with ``SnapshotUnsupportedError`` BEFORE touching
   live state (Mode B fix 4).
7. The reference (dense) attention path is rejected above 16384
   configured tokens unless ``BRIM_M1A_REFERENCE_PATH_UNCAPPED=1`` is
   set (test-only override against dense-KV exhaustion at 64K).
8. ``experimental_compile_decode`` is rejected at startup when the
   adapter runs the reference path (incompatible).
"""

from __future__ import annotations

import os
import threading
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Mapping, Sequence

import mlx.core as mx

from brim.backends.mlx_cache import (
    BrimDeltaNetCache,
    BrimPagedKVCache,
    DeltaNetLayerSnapshot,
    PagedLayerSnapshot,
    cache_nbytes,
    cache_state_arrays,
    validate_cache_offsets,
)
from brim.backends.qwen_adapter import BrimQwenAdapter
from brim.engine.cache_types import (
    CacheCapacityError,
    CacheError,
    EngineStateError,
    SnapshotMismatchError,
    SnapshotUnsupportedError,
)
from brim.engine.decode_scheduler import DecodeScheduler, SchedulerState
from brim.engine.memory_ledger import MemoryLedger, Reservation
from brim.engine.snapshot import (
    SnapshotManifest,
    make_manifest,
    verify_manifest,
)
from brim.telemetry.m1a_metrics import M1aMetrics

__all__ = ["BrimMlxEngine", "SequenceSnapshot"]

# Reference (dense concat) attention above this configured capacity is
# rejected unless the test-only override env var is set.
_REFERENCE_PATH_MAX_TOKENS = 16384
_REFERENCE_PATH_OVERRIDE_ENV = "BRIM_M1A_REFERENCE_PATH_UNCAPPED"

Sampler = Callable[[mx.array], mx.array]
LogitsProcessor = Callable[[mx.array], mx.array]
CancelEvent = Any  # object with .is_set() -> bool (threading.Event)


@dataclass(frozen=True)
class SequenceSnapshot:
    """One RAM fork of a quiescent sequence (spec §10).

    Holds the manifest (identity), the exact processed token ids, the
    next decode input token (unprocessed), per-layer deep-copied state,
    per-pool byte counts, and the ledger reservation id. ``release()``
    returns the snapshot's bytes to the ledger (idempotent); it is
    also released by engine close.
    """

    manifest: SnapshotManifest
    token_ids: tuple[int, ...]
    next_token: int | None
    layers: tuple[Any, ...]
    pool_bytes: Mapping[str, int]
    reservation_id: int
    _release_fn: Callable[[], None] = field(repr=False, compare=False)
    # Mode B fix 4: snapshots exist only for deterministic greedy
    # sequences; restore reinstates the same contract.
    deterministic: bool = True

    def release(self) -> None:
        """Return this snapshot's ledger reservation (idempotent)."""
        self._release_fn()


class BrimMlxEngine:
    """BS=1 generation engine over the custom caches (spec §11)."""

    def __init__(
        self,
        adapter: BrimQwenAdapter,
        *,
        max_tokens: int,
        page_size: int,
        prefill_step_size: int = 512,
        ledger: MemoryLedger,
        metrics: M1aMetrics | None = None,
    ) -> None:
        if max_tokens < 1:
            raise CacheCapacityError(f"max_tokens must be >= 1, got {max_tokens}")
        if page_size < 1:
            raise CacheCapacityError(f"page_size must be >= 1, got {page_size}")
        if prefill_step_size < 1:
            raise CacheCapacityError(
                f"prefill_step_size must be >= 1, got {prefill_step_size}"
            )
        if (
            adapter.attention_path == "reference"
            and max_tokens > _REFERENCE_PATH_MAX_TOKENS
            and os.environ.get(_REFERENCE_PATH_OVERRIDE_ENV) != "1"
        ):
            raise CacheCapacityError(
                f"reference (dense) attention path is capped at "
                f"{_REFERENCE_PATH_MAX_TOKENS} configured tokens "
                f"(got {max_tokens}); set {_REFERENCE_PATH_OVERRIDE_ENV}=1 "
                "for the test-only override"
            )
        if adapter.attention_path == "reference" and adapter.compile_decode_enabled:
            raise CacheCapacityError(
                "experimental_compile_decode=True is incompatible with the "
                "reference attention path (spec §11 startup validation)"
            )
        self._adapter = adapter
        self._max_tokens = max_tokens
        self._page_size = page_size
        self._prefill_step = prefill_step_size
        self._ledger = ledger
        self._metrics = metrics
        self._scheduler = DecodeScheduler()
        # Worst-case reservation for the engine's whole lifetime
        # capacity; admission happens here, before caches allocate.
        self._sequence_reservation = ledger.reserve_sequence(
            adapter.layout,
            max_tokens=max_tokens,
            page_size=page_size,
            prefill_step_size=prefill_step_size,
        )
        self._caches = adapter.make_cache(max_tokens=max_tokens, page_size=page_size)
        # Sequence bookkeeping (all plain Python ints).
        self._token_ids: list[int] = []
        self._pending_token: int | None = None
        self._pending_logprobs: mx.array | None = None
        # Mode B fix 4: determinism contract of the retained sequence.
        # Only deterministic greedy sequences may be snapshotted,
        # restored, or resumed; ordinary non-greedy generation is fine
        # but never forks.
        self._sequence_deterministic = False
        # Lifecycle.
        self._active = False
        self._closed = False
        self._failed = False
        self._gen_lock = threading.Lock()
        self._state_lock = threading.Lock()
        # Snapshot registry for gauges and close-time release.
        self._live_snapshots: dict[int, SequenceSnapshot] = {}
        self._released_snapshots: set[int] = set()
        self._snapshot_reservations: dict[int, Reservation] = {}
        # Compile counter sync points.
        self._compile_seen = (0, 0)
        if metrics is not None:
            metrics.set_live_probe(self._live_probe)

    # -- introspection -------------------------------------------------------

    @property
    def max_tokens(self) -> int:
        return self._max_tokens

    @property
    def page_size(self) -> int:
        return self._page_size

    @property
    def scheduler_state(self) -> str:
        return self._scheduler.state.value

    @property
    def cache_tokens(self) -> int:
        if not self._caches:
            return 0
        return self._caches[0].offset

    def _check_usable(self) -> None:
        if self._closed:
            raise EngineStateError("engine is closed")
        if self._failed:
            raise EngineStateError(
                "engine is FAILED after a drain failure; cache reuse is "
                "prohibited (spec §11)"
            )

    # -- live metrics probe ----------------------------------------------------

    def _live_probe(self) -> dict[str, float]:
        nb = cache_nbytes(self._caches)
        ledger_now = self._ledger.current().pools
        pages_full = 0
        tail_pages = 0
        for cache in self._caches:
            if isinstance(cache, BrimPagedKVCache):
                pages_full += cache.pages_full
                tail_pages += 1 if cache.tail_tokens > 0 else 0
        gauges: dict[str, float] = {
            "m1a_attention_live_bytes": float(nb["attention"]),
            "m1a_attention_reserved_bytes": float(ledger_now.get("attention", 0)),
            "m1a_deltanet_bytes": float(nb["deltanet"]),
            "m1a_conv_bytes": float(nb["conv"]),
            "m1a_page_metadata_bytes": float(nb["page_metadata"]),
            "m1a_snapshot_bytes": float(ledger_now.get("snapshots", 0)),
            "m1a_in_flight_reserved_bytes": float(ledger_now.get("in_flight", 0)),
            "m1a_pages_full": float(pages_full),
            "m1a_tail_pages": float(tail_pages),
            "m1a_cache_tokens": float(self.cache_tokens),
            "m1a_snapshots_live": float(len(self._live_snapshots)),
            "m1a_decode_steps_in_flight": float(self._scheduler.in_flight),
        }
        return gauges

    def _note_rejection(self, pool: str) -> None:
        if self._metrics is not None:
            self._metrics.note_admission_rejection(pool)

    def _sync_compile_counters(self) -> None:
        if self._metrics is None:
            return
        recomp = sum(
            c.compile_recompilations
            for c in self._caches
            if isinstance(c, BrimPagedKVCache)
        )
        fallbacks = sum(
            c.compile_fallbacks
            for c in self._caches
            if isinstance(c, BrimPagedKVCache)
        )
        seen_recomp, seen_fallbacks = self._compile_seen
        if recomp > seen_recomp:
            self._metrics.inc(
                "m1a_compile_recompilations_total", recomp - seen_recomp
            )
        if fallbacks > seen_fallbacks:
            self._metrics.inc(
                "m1a_compile_fallbacks_total", fallbacks - seen_fallbacks
            )
        self._compile_seen = (recomp, fallbacks)

    # -- prefill -----------------------------------------------------------------

    def _prefill(
        self,
        token_ids: Sequence[int],
        *,
        cancel: CancelEvent | None,
    ) -> tuple[mx.array | None, bool]:
        """Chunked prefill; returns (final_logits, cancelled).

        Each chunk is synchronously evaluated (logits + all cache
        state) and offset-validated before the next chunk starts.
        """
        prompt = list(token_ids)
        self._scheduler.begin_prefill()
        logits: mx.array | None = None
        expected_offset = 0
        for start in range(0, len(prompt), self._prefill_step):
            if cancel is not None and cancel.is_set():
                # Between chunks: the previous chunk completed; exit
                # without starting another (spec §11).
                return None, True
            chunk = prompt[start : start + self._prefill_step]
            logits = self._adapter.forward(mx.array(chunk), self._caches)
            # Upstream #1644 defense: sync logits AND all cache state
            # after every chunk, before anything reads them.
            mx.eval(logits, *cache_state_arrays(self._caches))
            expected_offset += len(chunk)
            actual = validate_cache_offsets(self._caches)
            if actual != expected_offset:
                raise EngineStateError(
                    f"offset drift after prefill chunk: caches at {actual}, "
                    f"expected {expected_offset} (exactly one advance(N) "
                    "per layer per forward is required)"
                )
            self._scheduler.finish_prefill_chunk()
            if self._metrics is not None:
                self._metrics.inc("m1a_prefill_chunks_total")
        assert logits is not None
        return logits, False

    # -- generation ---------------------------------------------------------------

    def generate(
        self,
        token_ids: Sequence[int],
        *,
        max_new_tokens: int,
        sampler: Sampler,
        logits_processors: Iterable[LogitsProcessor] = (),
        cancel: CancelEvent | None = None,
        resume: bool = False,
        deterministic_greedy: bool = False,
    ):
        """Yield ``(token_id, logprobs)`` pairs (spec §11).

        ``token_ids`` is the prompt (ignored when ``resume=True``).
        The next decode step is always scheduled before the current
        token is yielded; at most one step is outstanding.

        ``deterministic_greedy`` (Mode B fix 4) declares the sampler
        deterministic greedy. Only deterministic greedy sequences may be
        snapshotted, restored, or resumed; a non-greedy ``resume`` is
        rejected before any live state is touched.
        """
        processors = tuple(logits_processors)
        # -- validation before any model execution ---------------------------
        self._check_usable()
        if max_new_tokens < 0:
            raise CacheCapacityError(
                f"max_new_tokens must be >= 0, got {max_new_tokens}"
            )
        with self._state_lock:
            if self._active:
                raise EngineStateError(
                    "generate is not reentrant: a sequence is already active"
                )
            # Mode B fix 1: EVERY preflight check runs BEFORE
            # ``_active`` is set, so a rejected request can never leave
            # the engine permanently busy.
            if not resume:
                prompt = list(token_ids)
                if not prompt:
                    raise CacheCapacityError("empty prompt rejected")
                if len(prompt) + max_new_tokens > self._max_tokens:
                    self._note_rejection("attention")
                    raise CacheCapacityError(
                        f"prompt {len(prompt)} + max_new_tokens "
                        f"{max_new_tokens} exceeds cache capacity "
                        f"{self._max_tokens}"
                    )
            else:
                if (
                    self._scheduler.state is not SchedulerState.READY
                    or self._pending_token is None
                ):
                    raise EngineStateError(
                        "resume requires a retained READY sequence (take a "
                        "normal-completion pause first; cancelled sequences "
                        "are discarded)"
                    )
                # Mode B fix 7: resume preflight capacity check, before
                # any forward or allocation. The retained history plus
                # the unprocessed pending token plus the new budget
                # must fit the configured capacity.
                retained = len(self._token_ids) + (
                    1 if self._pending_token is not None else 0
                )
                if retained + max_new_tokens > self._max_tokens:
                    self._note_rejection("attention")
                    raise CacheCapacityError(
                        f"resume needs {retained} retained + "
                        f"{max_new_tokens} new tokens, exceeding cache "
                        f"capacity {self._max_tokens}"
                    )
                # Mode B fix 4: resume is a branch of the retained
                # sequence; non-greedy continuation is rejected before
                # live state is touched (RNG state is not checkpointed
                # in M1a, so it must not be silently reused).
                if not deterministic_greedy:
                    raise SnapshotUnsupportedError(
                        "resume requires deterministic greedy sampling "
                        "(M1a checkpoints no sampler/RNG state; pass "
                        "deterministic_greedy=True for a greedy branch)"
                    )
                prompt = []
            # All checks passed: only now mark the engine active and
            # record the sequence's determinism contract.
            self._active = True
            self._sequence_deterministic = deterministic_greedy
        try:
            yield from self._generate_inner(
                prompt,
                max_new_tokens=max_new_tokens,
                sampler=sampler,
                processors=processors,
                cancel=cancel,
                resume=resume,
            )
        finally:
            with self._state_lock:
                self._active = False

    def _generate_inner(
        self,
        prompt: list[int],
        *,
        max_new_tokens: int,
        sampler: Sampler,
        processors: tuple[LogitsProcessor, ...],
        cancel: CancelEvent | None,
        resume: bool,
    ):
        # -- reset / resume bookkeeping ----------------------------------------
        if not resume:
            if self._scheduler.state is SchedulerState.READY:
                # Retained previous sequence: release before reuse.
                self._scheduler.reset()
            self._reset_caches()
            if max_new_tokens == 0:
                # Nothing to generate; engine stays IDLE (documented).
                return
        else:
            if max_new_tokens == 0:
                return

        cancelled = False
        # Outstanding-step bookkeeping lives OUTSIDE the try so the
        # exception drain below can always see what is in flight
        # (Mode B fix 2), even when the failure precedes the loop.
        pending = False
        next_y: mx.array | None = None
        next_lp: mx.array | None = None
        try:
            if not resume:
                logits, cancelled = self._prefill(prompt, cancel=cancel)
                if cancelled:
                    # Cancelled between chunks: quiesce PREFILLING and
                    # discard (the completed chunk's updates go with it).
                    self._drain_and_discard()
                    return
                self._scheduler.finish_prefill()  # -> READY
                self._token_ids = list(prompt)
                final = logits[:, -1, :]  # [1, vocab] last position
                final = self._apply_processors(final, processors)
                current_lp = self._logprobs(final)
                # First token: prefill is the synchronous section.
                y0 = sampler(final)
                mx.eval(y0, current_lp)
                current = int(y0.item())
                self._pending_token = current
                self._pending_logprobs = current_lp
            else:
                current = self._pending_token
                assert current is not None
                current_lp = self._pending_logprobs

            # -- overlapped decode loop ----------------------------------------
            generated = 0
            first_pass = True
            while True:
                if pending and next_y is not None and next_lp is not None:
                    # Materializing the queued outputs completes the
                    # outstanding step (its cache updates land).
                    current = int(next_y.item())
                    current_lp = next_lp
                    self._scheduler.finish_decode_step()
                    pending = False
                    self._token_ids.append(self._pending_token)
                    self._pending_token = current
                    self._pending_logprobs = current_lp
                    self._sync_compile_counters()
                if (cancel is not None and cancel.is_set()) or (
                    generated >= max_new_tokens
                ):
                    break
                will_yield = not (first_pass and resume)
                need_step = (
                    True
                    if not will_yield
                    else generated + 1 < max_new_tokens
                )
                if need_step:
                    # Exactly one outstanding step (scheduler enforces).
                    self._scheduler.begin_decode_step()
                    if self._metrics is not None:
                        self._metrics.inc("m1a_decode_steps_total")
                    step_logits = self._adapter.forward(
                        mx.array([current]), self._caches
                    )[:, -1, :]
                    step_logits = self._apply_processors(step_logits, processors)
                    next_lp = self._logprobs(step_logits)
                    next_y = sampler(step_logits)
                    # Schedule the successor BEFORE yielding current.
                    mx.async_eval(
                        next_y,
                        next_lp,
                        *cache_state_arrays(self._caches),
                    )
                    pending = True
                if will_yield:
                    yield current, current_lp
                    generated += 1
                first_pass = False
            # Normal end: scheduler READY, sequence retained.
        except GeneratorExit:
            # Consumer closed the stream (EOS stop, disconnect, or
            # cancellation): drain the outstanding step, then discard.
            self._drain_and_discard(
                *(  # outstanding outputs, if a step is in flight
                    (next_y, next_lp) if pending else ()
                )
            )
            raise
        except Exception:
            # Mode B fix 2: an ordinary failure (adapter forward,
            # sampling, evaluation) must not strand the scheduler in
            # PREFILLING/DECODE_STEP_PENDING with pending work over
            # caches a later request could reset. Drain the outstanding
            # token/log-probs and complete state synchronously, discard
            # the sequence, then re-raise the ORIGINAL exception; a
            # drain failure marks the engine FAILED (no cache reuse)
            # without masking it.
            try:
                self._drain_and_discard(
                    reason="error",
                    *(
                        (next_y, next_lp) if pending else ()
                    ),
                )
            except Exception:
                # Drain machinery already recorded FAILED where
                # applicable; never mask the original exception.
                pass
            raise
        if cancel is not None and cancel.is_set():
            # Loop exited via the cancel check: discard retained state.
            self._drain_and_discard()

    # -- sampling helpers -----------------------------------------------------------

    @staticmethod
    def _apply_processors(
        logits: mx.array, processors: tuple[LogitsProcessor, ...]
    ) -> mx.array:
        for processor in processors:
            logits = processor(logits)
        return logits

    @staticmethod
    def _logprobs(logits: mx.array) -> mx.array:
        logits32 = logits.astype(mx.float32)
        return logits32 - mx.logsumexp(logits32, axis=-1, keepdims=True)

    # -- discard / drain ---------------------------------------------------------------

    def _reset_caches(self) -> None:
        for cache in self._caches:
            cache.reset()
        self._token_ids = []
        self._pending_token = None
        self._pending_logprobs = None

    def _drain_and_discard(
        self, *extra_outputs: mx.array, reason: str = "cancel"
    ) -> None:
        """Drain outstanding work, then discard the whole sequence.

        ``extra_outputs`` (Mode B fix 2) are the outstanding step's
        token/log-prob arrays; they are evaluated together with the
        complete cache state so nothing half-applied survives.
        ``reason="error"`` skips the cancellation counter (the drain is
        a failure cleanup, not a client cancellation).
        Drain failures mark the engine FAILED (no cache reuse); the
        sequence's retained state is dropped either way.
        """
        if self._metrics is not None and reason == "cancel":
            self._metrics.inc("m1a_cancellations_total")
        drained = self._scheduler.begin_drain()
        if drained:
            try:
                arrays = list(extra_outputs) + list(
                    cache_state_arrays(self._caches)
                )
                if arrays:
                    mx.eval(*arrays)
                mx.synchronize()
            except Exception:
                self._scheduler.mark_drain_failure()
                self._failed = True
                return
            self._scheduler.finish_drain(cancelled=True)  # -> IDLE
        elif self._scheduler.state is SchedulerState.READY:
            self._scheduler.reset()  # READY -> IDLE
        self._reset_caches()
        self._sync_compile_counters()

    def drain(self) -> None:
        """Idempotent public drain; refuses during an active generate."""
        self._check_usable()
        with self._state_lock:
            if self._active:
                raise EngineStateError(
                    "drain during an active generate: close the generator "
                    "first (it drains on exit)"
                )
        if self._scheduler.begin_drain():
            try:
                mx.eval(*cache_state_arrays(self._caches))
                mx.synchronize()
            except Exception:
                self._scheduler.mark_drain_failure()
                self._failed = True
                raise
            self._scheduler.finish_drain(cancelled=False)  # -> READY

    # -- snapshot / restore (spec §10) ----------------------------------------------------

    def snapshot(self) -> SequenceSnapshot:
        """Fork the retained READY sequence into RAM (spec §10)."""
        self._check_usable()
        with self._state_lock:
            if self._active:
                raise EngineStateError(
                    "concurrent generate/snapshot rejected (spec §10): no "
                    "data races"
                )
            if not self._scheduler.snapshot_legal():
                raise EngineStateError(
                    f"snapshot is legal only in READY (scheduler is "
                    f"{self._scheduler.state.value}); drain or finish the "
                    "sequence first"
                )
            # Mode B fix 4: only deterministic greedy sequences fork.
            # A stateful/non-greedy sampler's RNG is not checkpointed in
            # M1a, so a restored branch must never silently continue it.
            if not self._sequence_deterministic:
                raise SnapshotUnsupportedError(
                    "snapshot requires a deterministic greedy sequence "
                    "(generate with deterministic_greedy=True; M1a "
                    "checkpoints no sampler/RNG state)"
                )
            token_ids = tuple(self._token_ids)
            offset = validate_cache_offsets(self._caches)
            if offset != len(token_ids):
                raise EngineStateError(
                    f"internal inconsistency: caches at {offset} tokens but "
                    f"history holds {len(token_ids)}"
                )
            if self._pending_token is None:
                raise EngineStateError(
                    "no pending decode token to snapshot (sequence not "
                    "started?)"
                )
            manifest = make_manifest(
                model_id=self._adapter.model_id,
                model_revision=self._adapter.model_revision,
                layout_digest=self._adapter.layout_digest,
                token_ids=token_ids,
                page_size=self._page_size,
                group_size=self._adapter.layout.attention_layers[
                    0
                ].group_size
                if self._adapter.layout.attention_layers
                else 0,
            )
            pools = cache_nbytes(self._caches)
            total = int(
                pools["attention"]
                + pools["deltanet"]
                + pools["conv"]
                + pools["page_metadata"]
            )
            reservation = self._ledger.reserve_snapshot(total)
            try:
                layers = tuple(
                    cache.snapshot() for cache in self._caches
                )
            except Exception:
                self._ledger.release(reservation)
                raise
        snap = SequenceSnapshot(
            manifest=manifest,
            token_ids=token_ids,
            next_token=self._pending_token,
            layers=layers,
            pool_bytes=dict(pools),
            reservation_id=reservation.reservation_id,
            deterministic=True,
            _release_fn=self._make_snapshot_release(reservation),
        )
        with self._state_lock:
            self._live_snapshots[reservation.reservation_id] = snap
            self._snapshot_reservations[reservation.reservation_id] = reservation
        if self._metrics is not None:
            self._metrics.inc("m1a_snapshots_total")
        return snap

    def _make_snapshot_release(
        self, reservation: Reservation
    ) -> Callable[[], None]:
        def release() -> None:
            with self._state_lock:
                if reservation.reservation_id in self._released_snapshots:
                    return
                self._released_snapshots.add(reservation.reservation_id)
                self._live_snapshots.pop(reservation.reservation_id, None)
                self._snapshot_reservations.pop(
                    reservation.reservation_id, None
                )
            try:
                self._ledger.release(reservation)
            except CacheError:
                # Already released (e.g. via engine close): idempotent.
                pass

        return release

    def restore(self, snapshot: SequenceSnapshot) -> None:
        """Install a snapshot as this engine's retained sequence.

        Mode B fix 3: the restore is ATOMIC. Every layer is restored
        into a freshly constructed STAGING cache list — deep-copied,
        synchronously evaluated, and offset-validated there. Only after
        every layer verifies are the staging caches swapped in under
        the state lock. Any failure discards the staging list (and its
        overlap reservation) and leaves the previous live sequence
        untouched, byte for byte.
        """
        self._check_usable()
        if not isinstance(snapshot, SequenceSnapshot):
            raise CacheError("restore expects a SequenceSnapshot")
        # The state lock is held for the WHOLE install: nothing can
        # interleave between verification and the atomic swap.
        with self._state_lock:
            if self._active:
                raise EngineStateError(
                    "concurrent generate/restore rejected (spec §10)"
                )
            if self._scheduler.has_outstanding_work:
                raise EngineStateError(
                    "restore requires a drained engine "
                    f"(scheduler is {self._scheduler.state.value})"
                )
            # Identity verification BEFORE any live state is touched.
            group = (
                self._adapter.layout.attention_layers[0].group_size
                if self._adapter.layout.attention_layers
                else 0
            )
            verify_manifest(
                snapshot.manifest,
                model_id=self._adapter.model_id,
                model_revision=self._adapter.model_revision,
                layout_digest=self._adapter.layout_digest,
                page_size=self._page_size,
                group_size=group,
            )
            if snapshot.next_token is None:
                raise SnapshotMismatchError(
                    "snapshot carries no next decode token"
                )
            # Mode B fix 3/4: a snapshot claiming non-greedy determinism
            # is rejected before staging (only snapshot() output, always
            # deterministic, may install).
            if not snapshot.deterministic:
                raise SnapshotUnsupportedError(
                    "restore requires a deterministic greedy snapshot "
                    "(M1a checkpoints no sampler/RNG state)"
                )
            # Layer structure is verified against the LIVE caches; the
            # staging list below is built by the same adapter, so its
            # layer types are identical by construction.
            if len(snapshot.layers) != len(self._caches):
                raise SnapshotMismatchError(
                    f"snapshot has {len(snapshot.layers)} layers but the "
                    f"engine holds {len(self._caches)}"
                )
            for layer_snap, cache in zip(snapshot.layers, self._caches):
                if isinstance(layer_snap, PagedLayerSnapshot) and not isinstance(
                    cache, BrimPagedKVCache
                ):
                    raise SnapshotMismatchError(
                        f"layer {layer_snap.layer_index}: snapshot layer is "
                        "paged attention but the engine cache is not"
                    )
                if isinstance(layer_snap, DeltaNetLayerSnapshot) and not (
                    isinstance(cache, BrimDeltaNetCache)
                ):
                    raise SnapshotMismatchError(
                        f"layer {layer_snap.layer_index}: snapshot layer is "
                        "deltanet but the engine cache is not"
                    )
            pools = snapshot.pool_bytes
            total = int(
                pools.get("attention", 0)
                + pools.get("deltanet", 0)
                + pools.get("conv", 0)
                + pools.get("page_metadata", 0)
            )
            # Cover the old+new overlap window during the staged install.
            overlap = self._ledger.reserve_snapshot(total)
            try:
                # -- staged install (Mode B fix 3): live caches untouched
                # until every staging layer has validated.
                staging = self._adapter.make_cache(
                    max_tokens=self._max_tokens,
                    page_size=self._page_size,
                )
                if len(staging) != len(snapshot.layers):
                    raise SnapshotMismatchError(
                        f"staging holds {len(staging)} layers but the "
                        f"snapshot has {len(snapshot.layers)}"
                    )
                for layer_snap, cache in zip(snapshot.layers, staging):
                    cache.restore(layer_snap)  # deep-copies again (spec §10)
                mx.eval(*cache_state_arrays(staging))
                offset = validate_cache_offsets(staging)
                if offset != snapshot.manifest.token_count:
                    raise SnapshotMismatchError(
                        f"restored caches sit at {offset} tokens but the "
                        f"manifest says {snapshot.manifest.token_count}"
                    )
                # Everything validated: the ONE atomic swap. On any
                # error above this line, staging is discarded and the
                # live sequence below survives untouched.
                self._caches = staging
                self._token_ids = list(snapshot.token_ids)
                self._pending_token = snapshot.next_token
                self._pending_logprobs = None
                self._sequence_deterministic = snapshot.deterministic
            finally:
                try:
                    self._ledger.release(overlap)
                except CacheError:
                    pass
        # Restored sequence is quiescent and continuable: READY.
        self._scheduler.restore_ready()
        if self._metrics is not None:
            self._metrics.inc("m1a_restores_total")

    # -- close -----------------------------------------------------------------------

    def close(self) -> None:
        """Idempotent shutdown; releases every ledger reservation."""
        if self._closed:
            return
        with self._state_lock:
            if self._active:
                raise EngineStateError(
                    "close during an active generate: close the generator "
                    "first (it drains on exit)"
                )
        if self._scheduler.has_outstanding_work:
            # Defensive: quiesce before refusing/leaving pending work.
            self._drain_and_discard()
        # Release every live snapshot reservation, exactly once.
        for snap in list(self._live_snapshots.values()):
            snap.release()
        try:
            self._ledger.release(self._sequence_reservation)
        except CacheError:
            pass
        self._reset_caches()
        self._scheduler.close()
        self._closed = True
        self._sync_compile_counters()
        if self._metrics is not None:
            self._metrics.set_live_probe(None)
