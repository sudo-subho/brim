"""Targeted regression tests for Archie's M1a Mode B findings (follow-up).

One focused test (or group) per finding, all runnable on Debian CI:

- fix 1: rejected generate() never leaves the engine busy (preflight
  before ``_active = True``), and a valid request + close() afterwards
  succeed.
- fix 2: an ordinary exception mid-generate drains the outstanding
  step, discards the sequence, re-raises the ORIGINAL error, and the
  engine still shuts down cleanly.
- fix 3: restore() is atomic — a mid-restore failure leaves the live
  sequence untouched and the overlap reservation released.
- fix 4: snapshot/resume are rejected for non-greedy sequences before
  any live state is touched.
- fix 7: ``resume=True`` capacity is checked in preflight, before any
  forward or allocation.
- fix 8: ``resolve_model_revision`` is a stable, path-free content
  identity.
- fix 9: ``t_first`` is recorded on the first TOKEN, before the EOS
  check.
- fix 10: ``--kv-page-size`` is the canonical CLI flag, with
  ``--kv-page-size-tokens`` as a legacy alias.

The engine-contract tests (fixes 1/2/3/4/7) install a minimal fake
``mlx`` module so ``brim.backends.mlx_engine`` imports and runs its
state machine on Debian; no MLX math is exercised there (the numerics
of the real paths are covered by the macOS Tier 2 suites).
"""

from __future__ import annotations

import sys
import time
import types
from pathlib import Path
from types import SimpleNamespace

import pytest


# =============================================================================
# Fakes: mlx module / arrays / adapter / caches / ledger
# =============================================================================


class _FakeArray:
    """Opaque stand-in for an mx.array the engine only passes around.

    Supports the exact surface ``mlxx_engine`` touches: slicing,
    ``.astype``/``.item``, and the log-probs subtraction.
    """

    def __init__(self, item: int | None = 0, n: int = 1):
        self._item = item
        self.n = n

    def __getitem__(self, _idx):
        return self

    def astype(self, _dtype):
        return self

    def item(self):
        if isinstance(self._item, Exception):
            raise self._item
        return self._item

    def __sub__(self, _other):
        return _FakeArray()


class _FailItemArray(_FakeArray):
    """Array whose .item() raises (fault injection mid-materialization)."""

    def __init__(self, exc: Exception):
        super().__init__(item=None)
        self._exc = exc

    def item(self):
        raise self._exc


class _FakeLayerSnapshot:
    """Stand-in per-layer snapshot (neither paged nor deltanet)."""

    def __init__(self, offset: int):
        self.offset = offset


class _PoisonLayerSnapshot:
    """Layer whose .offset access raises mid-restore (fix 3 injection)."""

    @property
    def offset(self):
        raise RuntimeError("poison snapshot layer")


class _FakeCache:
    """Minimal cache satisfying the engine's cache protocol checks."""

    def __init__(self, layer_index: int):
        self.layout = SimpleNamespace(layer_index=layer_index)
        self.offset = 0
        self._recurrent = None
        self._conv = None
        self.resets = 0
        self.restored: list = []

    def reset(self):
        self.resets += 1
        self.offset = 0

    def state_arrays(self):
        return (_FakeArray(),)

    def snapshot(self):
        return _FakeLayerSnapshot(self.offset)

    def restore(self, layer_snapshot):
        self.restored.append(layer_snapshot)
        self.offset = layer_snapshot.offset

    def nbytes(self):
        return 0


class _FakeAdapter:
    """Adapter surface the engine touches, minus every MLX detail."""

    attention_path = "paged"
    compile_decode_enabled = False
    model_id = "fake/model-under-test"
    model_revision = "r" * 40
    layout_digest = "d" * 64

    def __init__(self, *, n_layers: int = 2):
        self.layout = SimpleNamespace(
            attention_layers=[SimpleNamespace(group_size=64)],
        )
        self._n_layers = n_layers
        self.forwards = 0
        self.fail_at_forward: int | None = None
        self.caches_made = 0

    def make_cache(self, *, max_tokens: int, page_size: int):
        self.caches_made += 1
        return [_FakeCache(i) for i in range(self._n_layers)]

    def forward(self, tokens, caches):
        self.forwards += 1
        if self.fail_at_forward is not None and (
            self.forwards >= self.fail_at_forward
        ):
            raise RuntimeError(
                f"injected forward failure #{self.forwards}"
            )
        n = getattr(tokens, "n", 1)
        for cache in caches:
            cache.offset += n
        return _FakeArray()


class _FakeLedger:
    """Ledger duck-type recording reservations and releases."""

    def __init__(self):
        self._next_id = 0
        self.snapshot_reservations = 0
        self.releases = 0

    def _reservation(self):
        self._next_id += 1
        return SimpleNamespace(reservation_id=self._next_id)

    def reserve_sequence(self, layout, **kwargs):
        return self._reservation()

    def reserve_snapshot(self, total):
        self.snapshot_reservations += 1
        return self._reservation()

    def release(self, reservation):
        self.releases += 1

    def current(self):
        return SimpleNamespace(pools={})


def _install_fake_mlx(monkeypatch):
    """Install a minimal fake mlx so the engine module imports on Debian."""
    mx = types.ModuleType("mlx")
    core = types.ModuleType("mlx.core")
    core.array = lambda x: _FakeArray(
        n=len(x) if isinstance(x, (list, tuple)) else 1
    )
    core.asarray = lambda x, copy=False: _FakeArray()
    core.eval = lambda *args: None
    core.async_eval = lambda *args: None
    core.synchronize = lambda: None
    core.float32 = "float32"
    core.logsumexp = lambda x, **kwargs: _FakeArray()
    mx.core = core
    nn = types.ModuleType("mlx.nn")
    # qwen_adapter subclasses nn.Module at module level.
    nn.Module = object
    mx.nn = nn
    monkeypatch.setitem(sys.modules, "mlx", mx)
    monkeypatch.setitem(sys.modules, "mlx.core", core)
    monkeypatch.setitem(sys.modules, "mlx.nn", nn)
    # The seam modules must (re)import against this fake.
    for name in (
        "brim.backends.mlx_cache",
        "brim.backends.qwen_adapter",
        "brim.backends.mlx_engine",
    ):
        monkeypatch.delitem(sys.modules, name, raising=False)
    return mx


def _build_engine(monkeypatch, **engine_kwargs):
    _install_fake_mlx(monkeypatch)
    from brim.backends.mlx_engine import BrimMlxEngine

    ledger = _FakeLedger()
    adapter = _FakeAdapter()
    kwargs = dict(max_tokens=64, page_size=8, prefill_step_size=4,
                  ledger=ledger)
    kwargs.update(engine_kwargs)
    engine = BrimMlxEngine(adapter, **kwargs)
    return engine, adapter, ledger


def _counting_sampler(sequence):
    """Sampler handing out `sequence` tokens in order (then 0s)."""
    tokens = list(sequence)
    state = {"i": 0}

    def sampler(_logits):
        i = state["i"]
        state["i"] += 1
        value = tokens[i] if i < len(tokens) else 0
        if isinstance(value, Exception):
            return _FailItemArray(value)
        return _FakeArray(item=value)

    return sampler


# -- fix 1: rejected requests never leave the engine busy --------------------


def test_empty_prompt_rejection_leaves_engine_usable(monkeypatch):
    engine, _adapter, _ledger = _build_engine(monkeypatch)
    try:
        with pytest.raises(Exception, match="empty prompt"):
            list(
                engine.generate([], max_new_tokens=4,
                                sampler=_counting_sampler([9, 9]))
            )
        assert engine._active is False
        assert engine.scheduler_state == "idle"
        # Regression: a VALID request right after the rejection succeeds
        # (the old code set _active=True before validating and then
        # crashed out of the lock window, wedging the engine).
        got = list(
            engine.generate([1, 2, 3], max_new_tokens=1,
                            sampler=_counting_sampler([5, 6]))
        )
        assert [t for t, _lp in got] == [5]
        assert engine.scheduler_state == "ready"
    finally:
        engine.close()  # clean shutdown, no "active sequence" refusal


def test_prompt_overflow_rejection_leaves_engine_usable(monkeypatch):
    engine, _adapter, _ledger = _build_engine(monkeypatch, max_tokens=8)
    try:
        with pytest.raises(Exception, match="exceeds cache capacity"):
            list(
                engine.generate([1] * 8, max_new_tokens=1,
                                sampler=_counting_sampler([5]))
            )
        assert engine._active is False
        got = list(
            engine.generate([1, 2], max_new_tokens=2,
                            sampler=_counting_sampler([5, 6, 7]))
        )
        assert [t for t, _lp in got] == [5, 6]
    finally:
        engine.close()


def test_invalid_resume_rejection_leaves_engine_usable(monkeypatch):
    engine, _adapter, _ledger = _build_engine(monkeypatch)
    try:
        with pytest.raises(Exception, match="retained READY sequence"):
            list(
                engine.generate([], max_new_tokens=4, resume=True,
                                sampler=_counting_sampler([5]),
                                deterministic_greedy=True)
            )
        assert engine._active is False
        got = list(
            engine.generate([1, 2, 3], max_new_tokens=1,
                            sampler=_counting_sampler([5, 6]))
        )
        assert [t for t, _lp in got] == [5]
    finally:
        engine.close()


# -- fix 2: ordinary exceptions drain + discard + re-raise ---------------------


def test_forward_failure_drains_and_discards_then_clean_shutdown(monkeypatch):
    engine, adapter, _ledger = _build_engine(monkeypatch)
    try:
        adapter.fail_at_forward = 2  # fails on the first decode step
        with pytest.raises(RuntimeError, match="injected forward failure"):
            list(
                engine.generate([1, 2, 3], max_new_tokens=8,
                                sampler=_counting_sampler([5, 6, 7]))
            )
        # The original error propagated AND the sequence was discarded:
        # scheduler quiescent, caches reset, engine inactive. (resets is
        # 2: the pre-prefill reset + the failure drain's discard.)
        assert engine._active is False
        assert engine.scheduler_state == "idle"
        for cache in engine._caches:
            assert cache.resets == 2
            assert cache.offset == 0
        # Clean subsequent shutdown and reuse.
        adapter.fail_at_forward = None
        got = list(
            engine.generate([1, 2, 3], max_new_tokens=1,
                            sampler=_counting_sampler([5, 6]))
        )
        assert [t for t, _lp in got] == [5]
    finally:
        engine.close()


def test_materialization_failure_drains_outstanding_step(monkeypatch):
    """An exception raised while a decode step is OUTSTANDING (pending)
    must still drain: the queued token/log-probs and the full cache
    state are evaluated, then the sequence is discarded, then the
    ORIGINAL error re-raises."""
    engine, adapter, _ledger = _build_engine(monkeypatch)
    try:
        boom = ValueError("injected item() failure")
        # prefill logits -> token 5; step-1 sampler returns a broken
        # array whose .item() raises during the next materialization.
        sampler = _counting_sampler(
            [5, boom, 7]
        )
        with pytest.raises(ValueError, match="injected item"):
            list(
                engine.generate([1, 2, 3], max_new_tokens=8, sampler=sampler)
            )
        assert engine._active is False
        assert engine.scheduler_state == "idle"
        for cache in engine._caches:
            assert cache.resets == 2  # pre-prefill reset + drain discard
            assert cache.offset == 0
        # Rejected-then-cleaned engine closes without complaint.
    finally:
        engine.close()


# -- fix 3: atomic restore ------------------------------------------------------


def _run_to_ready(engine, *, prompt, new_tokens, tokens):
    got = list(
        engine.generate(prompt, max_new_tokens=new_tokens,
                        sampler=_counting_sampler(tokens),
                        deterministic_greedy=True)
    )
    assert [t for t, _lp in got] == tokens[:new_tokens]
    assert engine.scheduler_state == "ready"


def test_restore_swaps_in_staged_caches(monkeypatch):
    import dataclasses

    engine, adapter, _ledger = _build_engine(monkeypatch)
    try:
        _run_to_ready(engine, prompt=[1, 2, 3, 4], new_tokens=2,
                      tokens=[5, 6, 7])
        snap = engine.snapshot()
        old_caches = engine._caches
        engine.restore(snap)
        # The live caches were REPLACED by the staged list, not mutated
        # in place.
        assert engine._caches is not old_caches
        assert engine.cache_tokens == snap.manifest.token_count
        assert list(engine._token_ids) == list(snap.token_ids)
        assert engine._pending_token == snap.next_token
        assert engine.scheduler_state == "ready"
        # Each staging cache was restored exactly once.
        for cache, layer in zip(engine._caches, snap.layers):
            assert cache.restored == [layer]
        # Resuming the restored sequence works.
        got = list(
            engine.generate([], max_new_tokens=1, resume=True,
                            sampler=_counting_sampler([9, 9]),
                            deterministic_greedy=True)
        )
        assert [t for t, _lp in got] == [9]
        snap.release()
    finally:
        engine.close()


def test_failed_restore_preserves_live_sequence(monkeypatch):
    import dataclasses

    engine, adapter, ledger = _build_engine(monkeypatch)
    try:
        _run_to_ready(engine, prompt=[1, 2, 3, 4], new_tokens=2,
                      tokens=[5, 6, 7])
        snap = engine.snapshot()
        live_caches = engine._caches
        live_history = list(engine._token_ids)
        live_pending = engine._pending_token
        live_offsets = [c.offset for c in engine._caches]

        # Poison the SECOND layer: staging restore raises mid-install.
        poisoned = dataclasses.replace(
            snap, layers=(snap.layers[0], _PoisonLayerSnapshot())
        )
        reserved_before = ledger.snapshot_reservations
        released_before = ledger.releases
        with pytest.raises(RuntimeError, match="poison snapshot layer"):
            engine.restore(poisoned)

        # The live sequence survived byte for byte: same cache objects,
        # same offsets, same history, same pending token, still READY.
        assert engine._caches is live_caches
        assert [c.offset for c in engine._caches] == live_offsets
        assert list(engine._token_ids) == live_history
        assert engine._pending_token == live_pending
        assert engine.scheduler_state == "ready"
        # Overlap reservation was taken AND released; no leak.
        assert ledger.snapshot_reservations == reserved_before + 1
        assert ledger.releases == released_before + 1
        # The staged (discarded) caches never became live: the live set
        # was never restored into.
        for cache in engine._caches:
            assert cache.restored == []
        # The retained live sequence still resumes cleanly.
        got = list(
            engine.generate([], max_new_tokens=1, resume=True,
                            sampler=_counting_sampler([9, 9]),
                            deterministic_greedy=True)
        )
        assert [t for t, _lp in got] == [9]
        snap.release()
    finally:
        engine.close()


def test_offset_mismatch_in_staging_preserves_live_sequence(monkeypatch):
    import dataclasses

    engine, _adapter, _ledger = _build_engine(monkeypatch)
    try:
        _run_to_ready(engine, prompt=[1, 2, 3, 4], new_tokens=2,
                      tokens=[5, 6, 7])
        snap = engine.snapshot()
        live_caches = engine._caches
        # A snapshot whose manifest token count disagrees with the
        # staged offsets must fail validation, not half-install:
        # hand-modify the layer offsets the staging caches will report.
        bad_layers = (
            _FakeLayerSnapshot(offset=1),
            _FakeLayerSnapshot(offset=1),
        )
        mismatched = dataclasses.replace(snap, layers=bad_layers)
        with pytest.raises(Exception, match="manifest says"):
            engine.restore(mismatched)
        assert engine._caches is live_caches
        assert engine.scheduler_state == "ready"
        snap.release()
    finally:
        engine.close()


# -- fix 4: greedy-only snapshot / restore / resume -----------------------------


def test_non_greedy_sequence_rejects_snapshot_and_resume(monkeypatch):
    from brim.engine.cache_types import SnapshotUnsupportedError

    engine, adapter, _ledger = _build_engine(monkeypatch)
    try:
        # Generate WITHOUT deterministic_greedy (ordinary sampling run).
        got = list(
            engine.generate([1, 2, 3], max_new_tokens=2,
                            sampler=_counting_sampler([5, 6, 7]))
        )
        assert [t for t, _lp in got] == [5, 6]
        assert engine.scheduler_state == "ready"
        # Snapshot BEFORE touching live state.
        with pytest.raises(SnapshotUnsupportedError, match="deterministic"):
            engine.snapshot()
        # Non-greedy resume is rejected BEFORE any forward.
        forwards_before = adapter.forwards
        with pytest.raises(SnapshotUnsupportedError, match="deterministic"):
            list(
                engine.generate([], max_new_tokens=2, resume=True,
                                sampler=_counting_sampler([7, 8]))
            )
        assert adapter.forwards == forwards_before  # no forward ran
        assert engine.scheduler_state == "ready"  # sequence retained
        # A deterministic greedy re-run makes snapshot/resume legal again.
        got = list(
            engine.generate([1, 2, 3], max_new_tokens=2,
                            sampler=_counting_sampler([5, 6, 7]),
                            deterministic_greedy=True)
        )
        assert [t for t, _lp in got] == [5, 6]
        snap = engine.snapshot()  # legal now
        got = list(
            engine.generate([], max_new_tokens=1, resume=True,
                            sampler=_counting_sampler([8, 9]),
                            deterministic_greedy=True)
        )
        assert [t for t, _lp in got] == [8]
        # A non-deterministic snapshot is refused at restore too.
        import dataclasses

        bad = dataclasses.replace(snap, deterministic=False)
        with pytest.raises(SnapshotUnsupportedError, match="deterministic"):
            engine.restore(bad)
        snap.release()
    finally:
        engine.close()


# -- fix 7: resume preflight capacity -------------------------------------------


def test_resume_capacity_checked_in_preflight(monkeypatch):
    from brim.engine.cache_types import CacheCapacityError

    engine, adapter, _ledger = _build_engine(monkeypatch, max_tokens=16)
    try:
        got = list(
            engine.generate([1] * 8, max_new_tokens=4,
                            sampler=_counting_sampler([5, 6, 7, 8, 9]),
                            deterministic_greedy=True)
        )
        assert len(got) == 4
        assert engine.scheduler_state == "ready"
        # Retained: 8 prompt + 3 appended = 11 history, plus the 1
        # unprocessed pending token = 12; + 5 new = 17 > 16 must be
        # rejected in preflight (before any forward or allocation).
        forwards_before = adapter.forwards
        with pytest.raises(CacheCapacityError, match="retained"):
            list(
                engine.generate([], max_new_tokens=5, resume=True,
                                sampler=_counting_sampler([9]),
                                deterministic_greedy=True)
            )
        # Rejected BEFORE any forward/allocation, sequence retained.
        assert adapter.forwards == forwards_before
        assert engine.scheduler_state == "ready"
        assert engine._active is False
        # A fitting budget (12 + 4 = 16 <= 16) still resumes.
        got = list(
            engine.generate([], max_new_tokens=4, resume=True,
                            sampler=_counting_sampler([9, 10, 11, 12, 13]),
                            deterministic_greedy=True)
        )
        assert [t for t, _lp in got] == [9, 10, 11, 12]
    finally:
        engine.close()


# -- fix 8: stable, path-free model revision identity ---------------------------


def _write_model_dir(
    base: Path, name: str, *, config: dict, shards: dict[str, int]
) -> Path:
    import json

    d = base / name
    d.mkdir(parents=True)
    (d / "config.json").write_text(json.dumps(config))
    for shard, size in shards.items():
        (d / shard).write_bytes(b"\0" * size)
    return d


def test_resolve_model_revision_is_content_stable_and_path_free(tmp_path):
    from brim.backends.mlx_backend import resolve_model_revision

    kwargs = dict(
        config={"model_type": "qwen3_next", "hidden_size": 2048},
        shards={"model-00001-of-00002.safetensors": 100,
                "model-00002-of-00002.safetensors": 200},
    )
    a = _write_model_dir(tmp_path, "checkout_a", **kwargs)
    b = _write_model_dir(tmp_path, "checkout_b_nested", **kwargs)  # copy
    # Same content at two different paths -> identical identity.
    ra = resolve_model_revision(str(a))
    rb = resolve_model_revision(str(b / ".." / "checkout_b_nested"))
    assert ra == rb
    assert ra is not None and len(ra) == 64  # hex sha-256
    # The identity never contains a filesystem path.
    assert str(tmp_path) not in ra and "checkout" not in ra

    # Change one shard's SIZE -> new identity.
    _write_model_dir(
        tmp_path / "m", "sized",
        config=kwargs["config"],
        shards={"model-00001-of-00002.safetensors": 101,
                "model-00002-of-00002.safetensors": 200},
    )
    assert resolve_model_revision(str(tmp_path / "m" / "sized")) != ra

    # Change config.json content (same bytes count, different order in
    # the file — canonicalization must make key order irrelevant but a
    # real value change must matter).
    import json

    d = tmp_path / "m" / "reordered"
    d.mkdir()
    (d / "config.json").write_text(
        json.dumps(dict(reversed(list(kwargs["config"].items()))),
                   indent=4)
    )
    for shard, size in kwargs["shards"].items():
        (d / shard).write_bytes(b"\0" * size)
    assert resolve_model_revision(str(d)) == ra  # key order irrelevant
    (d / "config.json").write_text(
        json.dumps({**kwargs["config"], "hidden_size": 4096})
    )
    assert resolve_model_revision(str(d)) != ra  # value change matters


def test_resolve_model_revision_fallbacks(tmp_path):
    from brim.backends.mlx_backend import resolve_model_revision

    assert resolve_model_revision(None) is None
    assert resolve_model_revision("") is None
    assert resolve_model_revision("/nonexistent/path") is None
    # A directory with no shards and no config still yields a stable
    # digest (not a path).
    empty = tmp_path / "empty"
    empty.mkdir()
    assert resolve_model_revision(str(empty)) is not None
    assert str(tmp_path) not in resolve_model_revision(str(empty))


# -- fix 9: t_first on the first TOKEN, before the EOS check --------------------


class _TokenizerForTFirst:
    """The tiny tokenizer surface _stream_custom_cache touches."""

    class _Detokenizer:
        def __init__(self):
            self.last_segment = ""
            self.tokens: list[int] = []

        def reset(self):
            self.last_segment = ""
            self.tokens = []

        def add_token(self, token):
            self.tokens.append(token)
            if self.tokens == [7]:
                self.last_segment = "hi"  # token 7 -> text
            else:
                self.last_segment = ""

        def finalize(self):
            if self.tokens and self.tokens != [7]:
                self.last_segment = "TAIL"

    chat_template = "chatml"

    def apply_chat_template(self, messages, add_generation_prompt=True,
                            tokenize=False):
        return "RENDERED"

    def encode(self, text):
        return [1, 2, 3, 4]

    eos_token_ids = {99}

    def __init__(self):
        self.detokenizer = self._Detokenizer()


class _EngineYieldingEOSFirst:
    """Engine whose very first generated token is the EOS id."""

    def __init__(self, tokens):
        self._tokens = tokens
        self.generate_calls = []

    def generate(self, token_ids, *, max_new_tokens, sampler):
        self.generate_calls.append((list(token_ids), max_new_tokens))
        for token in self._tokens[:max_new_tokens]:
            time.sleep(0.005)  # make t_first measurably after t_start
            yield token, object()


def test_t_first_recorded_on_first_token_even_when_it_is_eos(monkeypatch):
    """Discriminating case: the FIRST token is EOS, so no text is ever
    emitted. With the fix, t_first is set at that first token and the
    Completion carries prompt_tps/generation_tps; the old code only set
    t_first on the first non-empty text segment, so both were None."""
    from brim.backends.base import ChatMessages, Completion
    from brim.backends.mlx_backend import MlxBackend

    fake_mx = types.ModuleType("mlx")
    fake_core = types.ModuleType("mlx.core")
    fake_core.synchronize = lambda: None
    fake_core.get_peak_memory = lambda: 12345
    fake_mx.core = fake_core
    # The backend calls mx.get_peak_memory() on the module it holds.
    fake_mx.get_peak_memory = lambda: 12345
    fake_mlx_lm = types.ModuleType("mlx_lm")
    fake_su = types.ModuleType("mlx_lm.sample_utils")
    fake_su.make_sampler = lambda temp, top_p: object()
    fake_mlx_lm.sample_utils = fake_su
    monkeypatch.setitem(sys.modules, "mlx", fake_mx)
    monkeypatch.setitem(sys.modules, "mlx.core", fake_core)
    monkeypatch.setitem(sys.modules, "mlx_lm", fake_mlx_lm)
    monkeypatch.setitem(sys.modules, "mlx_lm.sample_utils", fake_su)

    backend = MlxBackend.__new__(MlxBackend)  # bypass load()
    backend._m1a_engine = _EngineYieldingEOSFirst(tokens=[99, 5])
    backend._tokenizer = _TokenizerForTFirst()
    backend._mx = fake_mx
    request = ChatMessages(
        messages=(("user", "hello"),),
        max_tokens=4,
        temperature=None,
        top_p=None,
    )
    events = list(backend._stream_custom_cache(request))
    completion = events[-1]
    assert isinstance(completion, Completion)
    assert completion.finish_reason == "stop"
    stats = completion.stats
    assert stats.prompt_tokens == 4
    assert stats.generation_tokens == 1  # EOS counted (stock n+1)
    # THE regression: t_first is the first-token instant even though no
    # text segment was ever emitted -> both rates are populated.
    assert stats.prompt_tps is not None and stats.prompt_tps > 0
    assert stats.generation_tps is not None and stats.generation_tps > 0
    assert stats.peak_memory_bytes == 12345


# -- fix 10: canonical --kv-page-size flag --------------------------------------


def test_cli_kv_page_size_flag_canonical_with_alias():
    from brim.cli import build_parser
    from brim.config import SERVE_FLAGS

    assert SERVE_FLAGS["kv_page_size_tokens"] == "--kv-page-size"
    parser = build_parser()
    canonical = parser.parse_args(
        ["serve", "--kv-page-size", "128"]
    )
    assert canonical.kv_page_size_tokens == 128
    legacy = parser.parse_args(
        ["serve", "--kv-page-size-tokens", "256"]
    )
    assert legacy.kv_page_size_tokens == 256
    # The two spellings share the dest (same option), so the last one
    # wins when both are given — standard argparse alias behavior.
    both = parser.parse_args(
        ["serve", "--kv-page-size", "64", "--kv-page-size-tokens", "32"]
    )
    assert both.kv_page_size_tokens == 32
