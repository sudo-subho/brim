"""Telemetry and metrics tests (checklist items 19, 20)."""

import sys

import pytest

from brim.telemetry.noop import NoopTelemetry


@pytest.mark.skipif(
    sys.platform == "darwin",
    reason="Linux-CI-only: NoopTelemetry reads /proc/meminfo (absent on macOS)",
)
def test_linux_telemetry_unknown_not_fabricated_zero():
    snap = NoopTelemetry().snapshot()
    data = snap.json_dict()
    # MLX/Metal/thermal fields must be absent (unknown), never zero.
    for absent in (
        "mx_active_bytes",
        "mx_cache_bytes",
        "mx_active_plus_cache_bytes",
        "mx_peak_bytes",
        "max_recommended_working_set_bytes",
        "wired_bytes",
        "thermal_state",
    ):
        assert absent not in data, f"{absent} must not be fabricated"
    # Genuinely readable /proc values are reported for real.
    assert snap.available_bytes is not None and snap.available_bytes > 0


def test_metrics_endpoint_exposes_only_available_fields(make_harness):
    harness = make_harness()
    with harness.client() as client:
        client.post(
            "/v1/chat/completions",
            json={"model": "m", "messages": [{"role": "user", "content": "hi"}]},
        )
        text = client.get("/metrics").text

    assert "brim_sessions_total" in text
    assert "brim_active_sessions" in text
    assert "brim_queued_sessions" in text
    assert "brim_ttft" in text
    # MLX allocator fields are unavailable on Linux -> omitted, not zero.
    assert "brim_mx_active_bytes" not in text
    assert "brim_mx_peak_bytes" not in text


def test_metrics_contain_no_request_content_or_session_ids(make_harness):
    harness = make_harness()
    canary = "CANARY-prompt-content-9137"
    with harness.client() as client:
        client.post(
            "/v1/chat/completions",
            json={"model": "m", "messages": [{"role": "user", "content": canary}]},
        )
        text = client.get("/metrics").text
    assert canary not in text
    assert "sess_" not in text  # no high-cardinality session labels
    for line in text.splitlines():
        if line.startswith("brim_") and "{" in line:
            # Only low-cardinality static labels are allowed: no per-session
            # ids, no content. Static metric names are fine.
            labels = line.split("{", 1)[1]
            assert "session_id" not in labels
            assert "prompt" not in labels
