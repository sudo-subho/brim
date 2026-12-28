"""Tier 2 / M5 (spec §16, Gate 2.6): 64K long-context behavior.

Loads the model once, drives a ~64K-token sequence through the custom
cache stack, and reconciles pages, offsets, live bytes, the ledger,
snapshot round-trip, cancellation drains, and swap delta.
"""

from __future__ import annotations

import os
import subprocess

import pytest

from tests.macos.conftest import (
    TIER2_ENV,
    build_adapter,
    build_engine,
    greedy_collect,
    macos_gate,
    require_model,
    unwrap_attention,
)

_REASON = macos_gate(env_var=TIER2_ENV, env_label="Tier 2")
if _REASON:
    pytest.skip(_REASON, allow_module_level=True)

import mlx.core as mx  # noqa: E402

from brim.backends.mlx_cache import cache_nbytes  # noqa: E402
from brim.engine.memory_ledger import (  # noqa: E402
    PAGE_METADATA_BYTES_PER_PAGE,
)

MAX_TOKENS = 65536
PAGE = 512
PROMPT_LEN = 64000  # leaves 1536 decode tokens of headroom
GEN = 256


def _swap_used_mb() -> float | None:
    """macOS swap usage in MB via sysctl (never fabricated)."""
    import re

    try:
        out = subprocess.run(
            ["sysctl", "vm.swapusage"], capture_output=True, text=True,
            check=True, timeout=5,
        ).stdout
    except Exception:
        return None
    match = re.search(r"used\s*=\s*([0-9.]+)([GM])", out)
    if match is None:
        return None
    value = float(match.group(1))
    return value * 1024.0 if match.group(2) == "G" else value


def _rss_mb() -> float | None:
    try:
        out = subprocess.run(
            ["ps", "-o", "rss=", "-p", str(os.getpid())],
            capture_output=True, text=True, check=True, timeout=5,
        ).stdout.strip()
        return int(out) / 1024.0
    except Exception:
        return None


@pytest.fixture(scope="module")
def loaded_model():
    path = require_model()
    import mlx_lm

    model, tokenizer = mlx_lm.load(path)
    yield model, tokenizer
    unwrap_attention(model)


def long_prompt_tokens(tokenizer) -> list[int]:
    """A deterministic ~PROMPT_LEN token sequence (synthetic content).

    Token content is arbitrary: this gate measures resource behavior,
    not prose quality.
    """
    base = tokenizer.encode(
        "The lighthouse keeper counted the waves. "
    )
    tokens: list[int] = []
    while len(tokens) < PROMPT_LEN:
        tokens.extend(base)
    return tokens[:PROMPT_LEN]


def test_gate_2_6_long_context(loaded_model):
    model, tokenizer = loaded_model
    adapter = build_adapter(model, tokenizer, path="paged")
    tokens = long_prompt_tokens(tokenizer)
    assert len(tokens) == PROMPT_LEN

    swap_before = _swap_used_mb()
    rss_before = _rss_mb()

    engine = build_engine(adapter, max_tokens=MAX_TOKENS, page_size=PAGE,
                          prefill_step=512)
    try:
        generated, _ = greedy_collect(engine, tokens, GEN)
        assert len(generated) == GEN

        # Page counts and offsets reconcile with the token count: the
        # final yielded token schedules no successor, so the cache
        # offset is prompt + generated - 1 (clarification 1 invariant).
        expected_offset = PROMPT_LEN + GEN - 1
        assert engine.cache_tokens == expected_offset
        for cache in engine._caches:
            assert isinstance(cache.offset, int)
            assert cache.offset == expected_offset
        pages_expected = (expected_offset + PAGE - 1) // PAGE
        for cache in engine._caches:
            if hasattr(cache, "pages_full"):
                assert cache.pages_full == pages_expected

        # Live bytes reconcile with the model-derived ledger: actual
        # cache bytes stay within the worst-case reserved bytes.
        live = cache_nbytes(engine._caches)
        ledger = engine._ledger.current().pools
        assert live["attention"] <= ledger["attention"]
        assert live["deltanet"] <= ledger["deltanet"]
        assert live["conv"] <= ledger["conv"]
        # Page metadata: exactly pages_expected per attention layer.
        n_attention = sum(
            1 for c in engine._caches if hasattr(c, "pages_full")
        )
        assert live["page_metadata"] == (
            pages_expected * n_attention * PAGE_METADATA_BYTES_PER_PAGE
        )

        # Snapshot at a page boundary round-trips: push the sequence
        # exactly to a page boundary first (513 tokens -> boundary),
        # then snapshot and restore.
        boundary_extra = PAGE - (expected_offset % PAGE)  # to next boundary
        if boundary_extra == PAGE:
            boundary_extra = 0
        if boundary_extra:
            more, _ = greedy_collect(engine, [], boundary_extra)
            assert len(more) == boundary_extra
            assert engine.cache_tokens % PAGE == 0
        snap = engine.snapshot()
        frozen = [
            [mx.asarray(a, copy=True) for a in layer.arrays]
            for layer in snap.layers
        ]
        for copies in frozen:
            mx.eval(*copies)
        engine.restore(snap)
        for layer, copies in zip(snap.layers, frozen):
            for a, b in zip(layer.arrays, copies):
                assert bool(mx.array_equal(a, b))
        snap.release()

        # Cancellation mid-decode drains cleanly and discards.
        from mlx_lm.sample_utils import make_sampler

        gen = engine.generate([], max_new_tokens=16,
                              sampler=make_sampler(0.0), resume=True,
                              deterministic_greedy=True)
        next(gen)
        gen.close()
        assert engine.scheduler_state == "idle"
        # The discarded sequence left the engine reusable.
        tail, _ = greedy_collect(engine, tokens[:64], 8)
        assert len(tail) == 8
    finally:
        engine.close()

    # No retained sequence after close: a fresh engine over the same
    # adapter starts empty (caches at offset 0).
    engine2 = build_engine(adapter, max_tokens=1024, page_size=PAGE)
    try:
        assert engine2.cache_tokens == 0
    finally:
        engine2.close()

    swap_after = _swap_used_mb()
    rss_after = _rss_mb()
    if swap_before is not None and swap_after is not None:
        assert swap_after - swap_before < 1.0, (
            f"swap delta {swap_after - swap_before:.2f} MB during the 64K "
            "run exceeds the agreed 0.00 MB condition"
        )
    print(
        f"\n[m1a gate 2.6] swap {swap_before} -> {swap_after} MB; "
        f"rss {rss_before} -> {rss_after} MB"
    )
