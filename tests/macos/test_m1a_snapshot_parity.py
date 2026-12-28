"""Tier 2 / M5 (spec §16, Gates 2.2 and 2.3): snapshot bit fidelity and
restored-vs-uninterrupted generation parity.

All snapshots are same-process RAM objects over ONE adapter wrap; the
uninterrupted branch, the snapshot source, and the restored branches
are separate engines sharing that adapter, each with its own caches and
ledger reservation.
"""

from __future__ import annotations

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

PROMPT = "Write a short story about a lighthouse keeper who discovers a map."
PAGE = 16  # small pages so fork points hit boundaries cheaply


@pytest.fixture(scope="module")
def loaded_model():
    path = require_model()
    import mlx_lm

    model, tokenizer = mlx_lm.load(path)
    yield model, tokenizer
    unwrap_attention(model)


@pytest.fixture(scope="module")
def adapter(loaded_model):
    model, tokenizer = loaded_model
    return build_adapter(model, tokenizer, path="paged")


PROMPT_TOKENS = 32  # deterministic fork-point arithmetic with PAGE=16


def prompt_tokens(tokenizer) -> list[int]:
    tokens = tokenizer.encode(PROMPT)
    while len(tokens) < PROMPT_TOKENS:
        tokens = tokens + tokens
    return tokens[:PROMPT_TOKENS]


# -- Gate 2.2: bit fidelity ---------------------------------------------------


@pytest.mark.parametrize(
    "gen_tokens,label",
    [
        (1, "prompt_end"),     # 32 + 1 -> just past the prompt
        (5, "mid_page"),       # 32 + 5 -> page 2 + 5 tail tokens
        (16, "page_boundary"),  # 32 + 16 -> 48 = 3 full pages, no tail
        (18, "after_cross"),   # 32 + 18 -> 3 pages + 2 (crossed 48)
    ],
)
def test_gate_2_2_snapshot_bit_fidelity(adapter, loaded_model, gen_tokens,
                                        label):
    _, tokenizer = loaded_model
    tokens = prompt_tokens(tokenizer)
    engine = build_engine(adapter, max_tokens=512, page_size=PAGE)
    try:
        greedy_collect(engine, tokens, gen_tokens)
        snap = engine.snapshot()

        # Shape/dtype/bit equality against the live source state.
        for cache, layer_snap in zip(engine._caches, snap.layers):
            live = cache.state_arrays()
            assert len(live) == len(layer_snap.arrays)
            for a, b in zip(live, layer_snap.arrays):
                assert a.shape == b.shape
                assert a.dtype == b.dtype
                assert bool(mx.array_equal(a, b))
        assert snap.manifest.token_count == len(snap.token_ids)
        assert snap.next_token is not None
        # Packed K/V values, scales, biases, FP32 recurrent state, and
        # conv state are all covered by the flat per-layer array lists
        # (state_arrays enumerates every persistent tensor).

        # No source-page mutation changes an existing snapshot: continue
        # the SOURCE sequence (mutating its caches), then re-compare the
        # snapshot's arrays against independent deep copies.
        frozen_copies = [
            [mx.asarray(a, copy=True) for a in layer.arrays]
            for layer in snap.layers
        ]
        for copies in frozen_copies:
            mx.eval(*copies)
        greedy_collect(engine, [], 4, resume=True)
        for layer, copies in zip(snap.layers, frozen_copies):
            for a, b in zip(layer.arrays, copies):
                assert bool(mx.array_equal(a, b))

        # Repeated restores produce identical restored state.
        restored_states = []
        for _ in range(2):
            engine.restore(snap)
            state = tuple(
                tuple(int(x) for x in a.shape) + (str(a.dtype),)
                for cache in engine._caches
                for a in cache.state_arrays()
            )
            restored_states.append(state)
            arrays = [
                a for cache in engine._caches for a in cache.state_arrays()
            ]
            mx.eval(*arrays)
            # Compare content: the two restores must be identical AND
            # bit-equal to the snapshot's own arrays.
            flat_snap = [a for layer in snap.layers for a in layer.arrays]
            assert len(arrays) == len(flat_snap)
            for a, b in zip(arrays, flat_snap):
                assert bool(mx.array_equal(a, b))
        assert restored_states[0] == restored_states[1]
        snap.release()
    finally:
        engine.close()


# -- Gate 2.3: restored vs uninterrupted ----------------------------------------


def test_gate_2_3_restored_matches_uninterrupted(adapter, loaded_model):
    _, tokenizer = loaded_model
    tokens = prompt_tokens(tokenizer)
    total = 128
    split = 64

    # Uninterrupted branch.
    engine_full = build_engine(adapter, max_tokens=512, page_size=PAGE)
    try:
        full_tokens, full_lps = greedy_collect(engine_full, tokens, total)
        assert len(full_tokens) == total
    finally:
        engine_full.close()

    # Snapshot source branch (separate engine, same weights/wrap).
    engine_src = build_engine(adapter, max_tokens=512, page_size=PAGE)
    try:
        src_tokens, src_lps = greedy_collect(engine_src, tokens, split)
        snap = engine_src.snapshot()
        # The snapshot holds the full history; the split tokens must
        # match the uninterrupted prefix.
        assert src_tokens == full_tokens[:split]

        # Restored branch continues from the snapshot.
        engine_dst = build_engine(adapter, max_tokens=512, page_size=PAGE)
        try:
            engine_dst.restore(snap)
            dst_tokens, dst_lps = greedy_collect(engine_dst, [], total - split,
                                                 resume=True)
            assert dst_tokens == full_tokens[split:]
            # Log-probs bit-identical on the deterministic path.
            assert len(dst_lps) == len(full_lps[split:])
            for got, want in zip(dst_lps, full_lps[split:]):
                assert bool(mx.array_equal(got, want))

            # A second restored branch from the same snapshot produces
            # identical output.
            engine_dst2 = build_engine(adapter, max_tokens=512, page_size=PAGE)
            try:
                engine_dst2.restore(snap)
                dst2_tokens, _ = greedy_collect(
                    engine_dst2, [], total - split, resume=True
                )
                assert dst2_tokens == dst_tokens
            finally:
                engine_dst2.close()
        finally:
            engine_dst.close()

        # No source-page mutation changed the snapshot while the
        # restored branches ran.
        for cache, layer in zip(engine_src._caches, snap.layers):
            for a, b in zip(cache.state_arrays(), layer.arrays):
                assert bool(mx.array_equal(a, b))

        snap.release()
        # Idempotent release.
        snap.release()
    finally:
        engine_src.close()


def test_snapshot_rejects_active_generate(adapter, loaded_model):
    from brim.engine.cache_types import EngineStateError

    _, tokenizer = loaded_model
    tokens = prompt_tokens(tokenizer)
    engine = build_engine(adapter, max_tokens=256, page_size=PAGE)
    try:
        from mlx_lm.sample_utils import make_sampler

        gen = engine.generate(tokens, max_new_tokens=8,
                              sampler=make_sampler(0.0))
        next(gen)
        with pytest.raises(EngineStateError):
            engine.snapshot()
        gen.close()  # discard the cancelled generator
        # After a closed (cancelled) generator the sequence is discarded;
        # a fresh run is required before snapshotting again.
        greedy_collect(engine, tokens, 4)
        snap = engine.snapshot()
        snap.release()
    finally:
        engine.close()
