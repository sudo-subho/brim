"""Tier 1 (spec §12): the pure-Python byte ledger and worst-case math.

All numbers are hand-computed from the documented formulas on a toy
layout, so any drift in the admission arithmetic — the numbers the
startup admission gate actually uses — fails here on Debian.
"""

from __future__ import annotations

import pytest

from brim.engine.cache_types import (
    AttentionLayout,
    CacheError,
    DeltaNetLayout,
    MemoryAdmissionError,
    ModelCacheLayout,
)
from brim.engine.memory_ledger import (
    PAGE_METADATA_BYTES_PER_PAGE,
    MemoryLedger,
    sequence_worst_case_bytes,
)

MODEL_ID = "test/model"
REVISION = "r" * 40

# Toy layout: one k8v4 attention layer, one fp16 attention layer, one
# Gated DeltaNet layer. Dimensions chosen for hand-checkable arithmetic.
LAYOUT = ModelCacheLayout(
    model_id=MODEL_ID,
    model_revision=REVISION,
    model_type="qwen3_5",
    attention_layers=(
        AttentionLayout(
            layer_index=0,
            storage="k8v4",
            num_query_heads=4,
            num_kv_heads=2,
            head_dim_k=8,
            head_dim_v=8,
            group_size=4,
        ),
        AttentionLayout(
            layer_index=1,
            storage="fp16",
            num_query_heads=4,
            num_kv_heads=2,
            head_dim_k=8,
            head_dim_v=8,
            group_size=4,
        ),
    ),
    deltanet_layers=(
        DeltaNetLayout(
            layer_index=2,
            num_value_heads=3,
            head_dim_k=4,
            head_dim_v=8,
            conv_dim=24,
            conv_kernel_size=4,
            conv_dtype_bytes=2,
        ),
    ),
    vocab_size=100,
    logits_dtype_bytes=2,
)

MAX_TOKENS = 128
PAGE_SIZE = 16
PREFILL_STEP = 16
N_PAGES = (MAX_TOKENS + PAGE_SIZE - 1) // PAGE_SIZE  # 8


def test_sequence_worst_case_hand_computed():
    pools = sequence_worst_case_bytes(
        LAYOUT,
        max_tokens=MAX_TOKENS,
        page_size=PAGE_SIZE,
        prefill_step_size=PREFILL_STEP,
    )

    # k8v4 layer 0: per head per token =
    #   K8: 8 bytes packed + 2*(8//4) scale/bias values * 2 bytes = 8+8
    #   V4: 8//2 bytes packed + 2*(8//4) * 2 = 4+8
    #   -> 28 bytes; x 2 kv heads x 128 tokens = 7168.
    # fp16 layer 1: 2*(8+8) * 2 * 128 = 8192.
    assert pools["attention"] == 7168 + 8192

    # Page metadata: 8 pages x 128 B x 2 attention layers.
    assert pools["page_metadata"] == N_PAGES * PAGE_METADATA_BYTES_PER_PAGE * 2

    # Deltanet: recurrent [Hv=3, Dv=8, Dk=4] fp32 = 3*8*4*4 = 384.
    assert pools["deltanet"] == 384
    # Conv: 2 B x (4-1) kernel tail x conv_dim 24 = 144.
    assert pools["conv"] == 144

    # Workspace per attention layer:
    #   scores+probs: 2 * (4 heads * 16 chunk * 16 page * 4 B) = 2*4096
    #   accumulator: 4 * 16 * 8 * 4 = 2048
    #   page material: 2 * 16 * (8+8) * 2 = 1024
    #   -> 11264 per layer, 22528 for two layers.
    per_layer = 4096 + 4096 + 2048 + 1024
    assert per_layer == 11264
    # in_flight = 2x workspace factor + prefill logits [16,100]x2B
    #   + [1,100] fp32 log-probs + [1,100]x2B decode logits.
    expected_in_flight = 2 * (2 * per_layer) + 2 * 16 * 100 + 4 * 100 + 2 * 100
    assert pools["in_flight"] == expected_in_flight
    assert pools["in_flight"] == 48856

    # Every pool family is accounted for.
    assert set(pools) == {
        "attention", "deltanet", "conv", "page_metadata", "in_flight",
    }


def test_sequence_worst_case_scales_with_context():
    small = sequence_worst_case_bytes(
        LAYOUT, max_tokens=64, page_size=PAGE_SIZE, prefill_step_size=PREFILL_STEP
    )
    big = sequence_worst_case_bytes(
        LAYOUT, max_tokens=128, page_size=PAGE_SIZE, prefill_step_size=PREFILL_STEP
    )
    # Attention and page metadata scale linearly; recurrent state does not.
    assert big["attention"] == 2 * small["attention"]
    assert big["page_metadata"] == 2 * small["page_metadata"]
    assert big["deltanet"] == small["deltanet"]
    assert big["conv"] == small["conv"]


def test_sequence_worst_case_rejects_bad_inputs():
    for kwargs in (
        {"max_tokens": 0}, {"page_size": 0}, {"prefill_step_size": 0},
    ):
        with pytest.raises(CacheError):
            sequence_worst_case_bytes(
                LAYOUT,
                max_tokens=kwargs.get("max_tokens", MAX_TOKENS),
                page_size=kwargs.get("page_size", PAGE_SIZE),
                prefill_step_size=kwargs.get("prefill_step_size", PREFILL_STEP),
            )


def test_sequence_worst_case_requires_positive_group():
    unbound = ModelCacheLayout(
        model_id=MODEL_ID,
        model_revision=REVISION,
        model_type="qwen3_5",
        attention_layers=(
            AttentionLayout(
                layer_index=0,
                storage="k8v4",
                num_query_heads=4,
                num_kv_heads=2,
                head_dim_k=8,
                head_dim_v=8,
                group_size=0,  # unbound
            ),
            LAYOUT.attention_layers[1],
        ),
        deltanet_layers=LAYOUT.deltanet_layers,
        vocab_size=100,
        logits_dtype_bytes=2,
    )
    with pytest.raises(CacheError, match="positive group_size"):
        sequence_worst_case_bytes(
            unbound,
            max_tokens=MAX_TOKENS,
            page_size=PAGE_SIZE,
            prefill_step_size=PREFILL_STEP,
        )


# -- ledger mechanics -------------------------------------------------------


def make_ledger(hard: int, reserve: int = 0) -> MemoryLedger:
    return MemoryLedger(hard_budget_bytes=hard, host_reserve_bytes=reserve)


def test_ledger_constructor_validation():
    with pytest.raises(CacheError):
        make_ledger(0)
    with pytest.raises(CacheError):
        make_ledger(100, -1)
    with pytest.raises(CacheError):
        make_ledger(100, 100)  # no budget left under reserve
    ledger = make_ledger(100, 99)
    assert ledger.effective_budget_bytes == 1


def test_ledger_pools_start_empty():
    ledger = make_ledger(10**6)
    snap = ledger.current()
    assert snap.total_bytes == 0
    assert snap.headroom_bytes == ledger.effective_budget_bytes
    assert set(snap.pools) == set(ledger.current().pools)
    # vision and m2a_slots exist and stay zero in M1a.
    assert snap.pools["vision"] == 0
    assert snap.pools["m2a_slots"] == 0


def test_reserve_sequence_commits_and_releases():
    ledger = make_ledger(10**9)
    reservation = ledger.reserve_sequence(
        LAYOUT,
        max_tokens=MAX_TOKENS,
        page_size=PAGE_SIZE,
        prefill_step_size=PREFILL_STEP,
    )
    assert reservation.kind == "sequence"
    assert reservation.total_bytes == sum(reservation.pools.values())
    committed = ledger.current()
    for pool, bytes_ in reservation.pools.items():
        assert committed.pools[pool] == bytes_
    assert committed.headroom_bytes == (
        ledger.effective_budget_bytes - committed.total_bytes
    )
    ledger.release(reservation)
    assert ledger.current().total_bytes == 0


def test_reservation_ids_are_distinct():
    ledger = make_ledger(10**9)
    first = ledger.reserve_sequence(
        LAYOUT, max_tokens=8, page_size=4, prefill_step_size=4
    )
    second = ledger.reserve_snapshot(16)
    assert first.reservation_id != second.reservation_id


def test_double_release_rejected():
    ledger = make_ledger(10**9)
    reservation = ledger.reserve_snapshot(16)
    ledger.release(reservation)
    with pytest.raises(CacheError, match="double release"):
        ledger.release(reservation)


def test_register_weights_charged_and_non_releasable():
    ledger = make_ledger(10**6)
    ledger.register_weights(1000)
    assert ledger.current().pools["weights"] == 1000
    # Weights have no reservation object; only the pools grew.
    assert ledger.current().total_bytes == 1000


def test_register_weights_rejects_oversize():
    ledger = make_ledger(1000)
    with pytest.raises(MemoryAdmissionError, match="weights"):
        ledger.register_weights(2000)
    assert ledger.current().pools["weights"] == 0
    assert ledger.admission_rejections()["weights"] == 1


def test_reserve_rejects_negative_snapshot_bytes():
    ledger = make_ledger(10**6)
    with pytest.raises(CacheError):
        ledger.reserve_snapshot(-1)


def test_admission_rejects_oversized_reservation():
    ledger = make_ledger(10**6)
    # 64 KiB-context toy layout still needs a large budget; compute the
    # exact requirement and deny all but a sliver of it.
    big = sequence_worst_case_bytes(
        LAYOUT, max_tokens=65536, page_size=512, prefill_step_size=512
    )
    need = sum(big.values())
    starved = MemoryLedger(
        hard_budget_bytes=need + 1, host_reserve_bytes=need
    )  # effective budget 1 < need
    with pytest.raises(MemoryAdmissionError):
        starved.reserve_sequence(
            LAYOUT, max_tokens=65536, page_size=512, prefill_step_size=512
        )
    assert starved.current().total_bytes == 0
    rejected = starved.admission_rejections()
    assert sum(rejected.values()) >= 1
    assert need > 10**6  # the toy math really does exceed the first ledger
    with pytest.raises(MemoryAdmissionError):
        ledger.reserve_sequence(
            LAYOUT, max_tokens=65536, page_size=512, prefill_step_size=512
        )


def test_two_sequences_cannot_both_fit_when_budget_is_one():
    need = sum(
        sequence_worst_case_bytes(
            LAYOUT,
            max_tokens=MAX_TOKENS,
            page_size=PAGE_SIZE,
            prefill_step_size=PREFILL_STEP,
        ).values()
    )
    ledger = make_ledger(need)  # exactly one sequence fits
    first = ledger.reserve_sequence(
        LAYOUT, max_tokens=MAX_TOKENS, page_size=PAGE_SIZE,
        prefill_step_size=PREFILL_STEP,
    )
    with pytest.raises(MemoryAdmissionError):
        ledger.reserve_sequence(
            LAYOUT, max_tokens=MAX_TOKENS, page_size=PAGE_SIZE,
            prefill_step_size=PREFILL_STEP,
        )
    # Releasing the first makes room again (snapshot-restore overlap
    # window in the engine relies on release-then-reserve).
    ledger.release(first)
    ledger.reserve_sequence(
        LAYOUT, max_tokens=MAX_TOKENS, page_size=PAGE_SIZE,
        prefill_step_size=PREFILL_STEP,
    )
    assert ledger.current().total_bytes == need


def test_snapshot_pool_reservation():
    ledger = make_ledger(10**6)
    reservation = ledger.reserve_snapshot(4096)
    assert ledger.current().pools["snapshots"] == 4096
    ledger.release(reservation)
    assert ledger.current().pools["snapshots"] == 0
