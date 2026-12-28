"""Tier 1 (spec §11): the pure-Python decode scheduler state machine.

Fake observers and direct transition calls replace MLX: every legal and
illegal transition is exercised, including the one-outstanding-decode
invariant, drain routing, FAILED-is-terminal, and restore_ready.
"""

from __future__ import annotations

import pytest

from brim.engine.cache_types import EngineStateError
from brim.engine.decode_scheduler import DecodeScheduler, SchedulerState


@pytest.fixture
def scheduler() -> DecodeScheduler:
    return DecodeScheduler()


def bring_to_ready(s: DecodeScheduler) -> None:
    s.begin_prefill()
    s.finish_prefill_chunk()
    s.finish_prefill()


# -- basic lifecycle ------------------------------------------------------


def test_initial_state_is_idle(scheduler):
    assert scheduler.state is SchedulerState.IDLE
    assert scheduler.in_flight == 0
    assert not scheduler.has_outstanding_work
    assert not scheduler.snapshot_legal()


def test_prefill_lifecycle(scheduler):
    scheduler.begin_prefill()
    assert scheduler.state is SchedulerState.PREFILLING
    assert scheduler.has_outstanding_work
    assert not scheduler.snapshot_legal()
    scheduler.finish_prefill_chunk()
    scheduler.finish_prefill_chunk()
    # Chunks accumulate without leaving PREFILLING; only finish_prefill
    # moves to READY.
    assert scheduler.prefill_chunks_total == 2
    assert scheduler.state is SchedulerState.PREFILLING
    scheduler.finish_prefill()
    assert scheduler.state is SchedulerState.READY


def test_prefill_transitions_are_gated(scheduler):
    # begin_prefill is legal only from IDLE.
    scheduler.begin_prefill()
    with pytest.raises(EngineStateError, match="begin_prefill"):
        scheduler.begin_prefill()  # PREFILLING -> not IDLE
    scheduler.finish_prefill()
    with pytest.raises(EngineStateError, match="begin_prefill"):
        scheduler.begin_prefill()  # READY -> not IDLE


def test_finish_prefill_chunk_only_during_prefill(scheduler):
    with pytest.raises(EngineStateError, match="finish_prefill_chunk"):
        scheduler.finish_prefill_chunk()


def test_decode_step_round_trip_and_single_outstanding(scheduler):
    bring_to_ready(scheduler)
    scheduler.begin_decode_step()
    assert scheduler.state is SchedulerState.DECODE_STEP_PENDING
    assert scheduler.in_flight == 1
    assert scheduler.has_outstanding_work
    assert not scheduler.snapshot_legal()
    # Exactly one outstanding step: a second begin is illegal.
    with pytest.raises(EngineStateError, match="already outstanding"):
        scheduler.begin_decode_step()
    scheduler.finish_decode_step()
    assert scheduler.state is SchedulerState.READY
    assert scheduler.in_flight == 0
    assert scheduler.decode_steps_total == 1


def test_begin_decode_step_requires_ready(scheduler):
    with pytest.raises(EngineStateError, match="expected ready"):
        scheduler.begin_decode_step()  # from IDLE


def test_snapshot_legal_only_in_ready(scheduler):
    bring_to_ready(scheduler)
    assert scheduler.snapshot_legal()
    scheduler.begin_decode_step()
    assert not scheduler.snapshot_legal()
    scheduler.finish_decode_step()
    assert scheduler.snapshot_legal()


# -- drain routing (spec §11) ---------------------------------------------


def test_begin_drain_noop_when_quiescent(scheduler):
    bring_to_ready(scheduler)
    assert scheduler.begin_drain() is False
    assert scheduler.state is SchedulerState.READY


def test_drain_from_pending_decode_then_cancel(scheduler):
    bring_to_ready(scheduler)
    scheduler.begin_decode_step()
    assert scheduler.begin_drain() is True
    assert scheduler.state is SchedulerState.DRAINING
    scheduler.finish_drain(cancelled=True)
    assert scheduler.state is SchedulerState.IDLE
    assert scheduler.cancellations_total == 1
    assert scheduler.drains_total == 1


def test_drain_from_prefill_then_continue(scheduler):
    scheduler.begin_prefill()
    assert scheduler.begin_drain() is True
    # A snapshot/restore drain returns to READY: the sequence continues.
    scheduler.finish_drain(cancelled=False)
    assert scheduler.state is SchedulerState.READY


def test_finish_drain_requires_draining(scheduler):
    with pytest.raises(EngineStateError, match="finish_drain"):
        scheduler.finish_drain(cancelled=True)


# -- reset / restore_ready -------------------------------------------------


def test_reset_from_ready_and_idle(scheduler):
    bring_to_ready(scheduler)
    scheduler.reset()
    assert scheduler.state is SchedulerState.IDLE
    scheduler.reset()  # IDLE -> IDLE is legal (idempotent release)
    assert scheduler.state is SchedulerState.IDLE


def test_reset_rejected_with_outstanding_work(scheduler):
    bring_to_ready(scheduler)
    scheduler.begin_decode_step()
    with pytest.raises(EngineStateError, match="reset"):
        scheduler.reset()


def test_restore_ready_from_idle_and_ready(scheduler):
    scheduler.restore_ready()
    assert scheduler.state is SchedulerState.READY
    # Replacing a retained sequence: READY -> READY.
    scheduler.restore_ready()
    assert scheduler.state is SchedulerState.READY


def test_restore_ready_rejected_from_terminal_states(scheduler):
    bring_to_ready(scheduler)
    scheduler.fail()
    with pytest.raises(EngineStateError, match="restore_ready"):
        scheduler.restore_ready()
    closed = DecodeScheduler()
    closed.close()
    with pytest.raises(EngineStateError, match="restore_ready"):
        closed.restore_ready()


def test_restore_ready_rejected_with_outstanding_work(scheduler):
    scheduler.begin_prefill()
    with pytest.raises(EngineStateError, match="restore_ready"):
        scheduler.restore_ready()


# -- failure paths ---------------------------------------------------------


def test_fail_from_any_non_terminal_state():
    for setup in ("idle", "ready", "pending"):
        s = DecodeScheduler()
        if setup == "ready":
            bring_to_ready(s)
        elif setup == "pending":
            bring_to_ready(s)
            s.begin_decode_step()
        s.fail()
        assert s.state is SchedulerState.FAILED


def test_failed_never_resets():
    scheduler = DecodeScheduler()
    bring_to_ready(scheduler)
    scheduler.fail()
    with pytest.raises(EngineStateError, match="reset"):
        scheduler.reset()
    assert scheduler.state is SchedulerState.FAILED


def test_mark_drain_failure_sets_failed():
    scheduler = DecodeScheduler()
    bring_to_ready(scheduler)
    scheduler.begin_decode_step()
    scheduler.begin_drain()
    scheduler.mark_drain_failure()
    assert scheduler.state is SchedulerState.FAILED
    assert scheduler.drain_failures_total == 1
    # FAILED is closed out, not reset.
    scheduler.close()
    assert scheduler.state is SchedulerState.CLOSED


def test_fail_closed_scheduler_rejected():
    scheduler = DecodeScheduler()
    scheduler.close()
    with pytest.raises(EngineStateError, match="closed"):
        scheduler.fail()


# -- close ------------------------------------------------------------------


def test_close_with_outstanding_decode_rejected():
    scheduler = DecodeScheduler()
    bring_to_ready(scheduler)
    scheduler.begin_decode_step()
    with pytest.raises(EngineStateError, match="drain first"):
        scheduler.close()


def test_close_is_idempotent():
    scheduler = DecodeScheduler()
    scheduler.close()
    scheduler.close()
    assert scheduler.state is SchedulerState.CLOSED


def test_close_from_failed():
    scheduler = DecodeScheduler()
    scheduler.fail()
    scheduler.close()
    assert scheduler.state is SchedulerState.CLOSED


def test_transitions_rejected_after_close():
    scheduler = DecodeScheduler()
    scheduler.close()
    with pytest.raises(EngineStateError):
        scheduler.begin_prefill()
    with pytest.raises(EngineStateError):
        scheduler.begin_decode_step()


# -- observer ---------------------------------------------------------------


def test_observer_receives_every_transition():
    events: list[tuple[str, str, str]] = []
    scheduler = DecodeScheduler(observer=lambda *event: events.append(event))
    bring_to_ready(scheduler)
    scheduler.begin_decode_step()
    scheduler.finish_decode_step()
    assert events == [
        ("idle", "prefilling", "begin_prefill"),
        ("prefilling", "ready", "finish_prefill"),
        ("ready", "decode_step_pending", "begin_decode_step"),
        ("decode_step_pending", "ready", "finish_decode_step"),
    ]


def test_observer_not_called_on_failed_transition():
    events: list[tuple[str, str, str]] = []
    scheduler = DecodeScheduler(observer=events.append)
    with pytest.raises(EngineStateError):
        scheduler.begin_decode_step()  # illegal from IDLE
    assert events == []


# -- full engine-shaped lifecycle -------------------------------------------


def test_generate_then_cancel_lifecycle():
    s = DecodeScheduler()
    s.begin_prefill()
    for _ in range(4):  # chunked prefill: 4x512 tokens
        s.finish_prefill_chunk()
    s.finish_prefill()
    for _ in range(10):
        s.begin_decode_step()
        s.finish_decode_step()
    # Cancellation mid-decode passes through DRAINING.
    s.begin_decode_step()
    assert s.begin_drain() is True
    s.finish_drain(cancelled=True)
    assert s.state is SchedulerState.IDLE
    assert s.decode_steps_total == 11
    assert s.prefill_chunks_total == 4
    assert s.drains_total == 1
    assert s.cancellations_total == 1


def test_retained_sequence_is_resumable():
    # After a normal completion the sequence stays READY: resumable and
    # snapshot-legal (the engine's resume path relies on this).
    s = DecodeScheduler()
    bring_to_ready(s)
    for _ in range(3):
        s.begin_decode_step()
        s.finish_decode_step()
    assert s.snapshot_legal()
    s.begin_decode_step()  # resume continues decoding
    s.finish_decode_step()
    assert s.state is SchedulerState.READY
