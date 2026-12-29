"""Tier 3 / M5 (spec §16): model-free handle-growth proxy probe.

Uses the REAL cache classes with the actual derived number of cache
layers (from the local model's config.json when ``BRIM_M5_MODEL`` is
set, otherwise the documented 64-layer shape) but small synthetic
tensors and no model weights. Executes more than 25,000 decode-style
steps with the production ``mx.async_eval(next_y, next_logprobs,
*state_arrays)`` pattern.

Because pinned MLX exposes no live Metal handle counter, this is the
agreed no-detectable-growth PROXY (spec §16): flat byte counters alone
are not sufficient — the state-count, scheduling, failure, and RSS
assertions are all required.
"""

from __future__ import annotations

import json
import os
import subprocess

import pytest

from tests.macos.conftest import (
    TIER3_ENV,
    macos_gate,
)

_REASON = macos_gate(env_var=TIER3_ENV, env_label="Tier 3 stress")
if _REASON:
    pytest.skip(_REASON, allow_module_level=True)

import mlx.core as mx  # noqa: E402

from brim.backends.mlx_cache import (  # noqa: E402
    BrimDeltaNetCache,
    BrimPagedKVCache,
    cache_nbytes,
    cache_state_arrays,
    validate_cache_offsets,
)
from brim.engine.cache_types import (  # noqa: E402
    AttentionLayout,
    DeltaNetLayout,
    ModelCacheLayout,
)
from brim.engine.decode_scheduler import DecodeScheduler  # noqa: E402
from brim.engine.memory_ledger import MemoryLedger  # noqa: E402

STEPS = 26_000  # spec: more than 25,000 decode-style steps
PROMPT = 8
PAGE = 512
MAX_TOKENS = 32_000
WARMUP = 1_000
DRAIN_EVERY = 2_000
SAMPLE_EVERY = 500
MIB = 1024 * 1024


def toy_layout_from_config() -> ModelCacheLayout:
    """The real layer pattern with tiny tensor dimensions.

    Layer count, the hybrid attention interval pattern, and per-layer
    storage come from the model's config.json when available (pure JSON
    read; the model itself is never loaded); everything else is shrunk
    to toy sizes so the probe is about handles, not compute.
    """
    from brim.engine.cache_layout import derive_model_layout

    # Stage B fix 4: the fallback (BRIM_M5_MODEL unset) must carry every
    # field derive_model_layout requires. Shape mirrors the documented
    # 64-layer / interval-4 hybrid pattern (16 attention + 48 recurrent).
    raw: dict = {
        "model_type": "qwen3_5",
        "num_hidden_layers": 64,
        "full_attention_interval": 4,
        "num_attention_heads": 8,
        "num_key_value_heads": 4,
        "hidden_size": 64,
        "head_dim": 32,
        "linear_num_value_heads": 6,
        "linear_num_key_heads": 3,
        "linear_key_head_dim": 16,
        "linear_value_head_dim": 16,
        "linear_conv_kernel_dim": 4,
        "vocab_size": 1000,
    }
    model_env = os.environ.get("BRIM_M5_MODEL", "").strip()
    if model_env:
        config_path = os.path.join(model_env, "config.json")
        if os.path.isfile(config_path):
            with open(config_path, "r", encoding="utf-8") as fh:
                raw = json.load(fh)
    derived = derive_model_layout(
        raw, model_id="stress/toy", resolved_revision="stress-revision"
    )
    # Shrink every dimension; keep layer indices and storage exactly.
    # Stage B fix 3 (root cause): head dim 32 / group 32 so k8v4 page
    # freezes use a group size the pinned mlx 0.33.0 mx.quantize
    # actually supports on Metal (group 4 crashed).
    attention = tuple(
        AttentionLayout(
            layer_index=a.layer_index,
            storage=a.storage,
            num_query_heads=4,
            num_kv_heads=2,
            head_dim_k=32,
            head_dim_v=32,
            group_size=32,
        )
        for a in derived.attention_layers
    )
    deltanet = tuple(
        DeltaNetLayout(
            layer_index=d.layer_index,
            num_value_heads=3,
            head_dim_k=4,
            head_dim_v=8,
            conv_dim=24,
            conv_kernel_size=4,
            conv_dtype_bytes=2,
        )
        for d in derived.deltanet_layers
    )
    layout = ModelCacheLayout(
        model_id="stress/toy",
        model_revision="stress-revision",
        model_type="qwen3_5",
        attention_layers=attention,
        deltanet_layers=deltanet,
        vocab_size=64,
        logits_dtype_bytes=2,
    )
    return layout


def _rss_mb() -> float | None:
    try:
        out = subprocess.run(
            ["ps", "-o", "rss=", "-p", str(os.getpid())],
            capture_output=True, text=True, check=True, timeout=5,
        ).stdout.strip()
        return int(out) / 1024.0
    except Exception:
        return None


def test_handle_stress_probe():
    layout = toy_layout_from_config()
    n_attention = len(layout.attention_layers)
    n_recurrent = len(layout.deltanet_layers)
    assert n_attention + n_recurrent >= 16, (
        "the probe must use the actual derived layer count"
    )

    # Toy dims, real layer count: the worst-case reservation is still
    # tens of MB, so the budget is generous (probe is about handles).
    ledger = MemoryLedger(
        hard_budget_bytes=4 * 1024**3, host_reserve_bytes=0
    )
    reservation = ledger.reserve_sequence(
        layout, max_tokens=MAX_TOKENS, page_size=PAGE, prefill_step_size=PAGE
    )
    baseline_total = ledger.current().total_bytes

    caches: list = []
    for alayer in layout.attention_layers:
        caches.append(
            BrimPagedKVCache(
                alayer, page_size=PAGE, max_tokens=MAX_TOKENS,
                compile_enabled=False,
            )
        )
    for dlayer in layout.deltanet_layers:
        caches.append(BrimDeltaNetCache(dlayer))
    # Global layer order (adapter contract): sort by layer_index.
    caches.sort(key=lambda c: c.layout.layer_index)

    scheduler = DecodeScheduler()

    kv, dk, dv, hq = 2, 32, 32, 4
    vocab = 64

    def one_decode_step(step: int) -> mx.array:
        """One production-shaped decode step across every layer.

        Returns a scalar that DEPENDS on every attention output so the
        paged-attention graph is actually evaluated (dead nodes would
        never reach Metal and the probe would silently skip the work).
        """
        acc = mx.zeros((1,), dtype=mx.float32)
        for cache in caches:
            if isinstance(cache, BrimPagedKVCache):
                k = mx.random.normal((1, kv, 1, dk)).astype(mx.float16)
                v = mx.random.normal((1, kv, 1, dv)).astype(mx.float16)
                view = cache.update_and_fetch(k, v)
                q = mx.random.normal((1, hq, 1, dk)).astype(mx.float16)
                out = cache.attend(q, view, mask=None, scale=0.1)
                acc = acc + out.astype(mx.float32).sum()
            else:
                cache.advance(1)
        return acc

    # Prefill.
    scheduler.begin_prefill()
    for cache in caches:
        if isinstance(cache, BrimPagedKVCache):
            k = mx.random.normal((1, kv, PROMPT, dk)).astype(mx.float16)
            v = mx.random.normal((1, kv, PROMPT, dv)).astype(mx.float16)
            cache.update_and_fetch(k, v)
            mx.eval(*cache.state_arrays())
        else:
            cache.advance(PROMPT)
    scheduler.finish_prefill_chunk()
    scheduler.finish_prefill()

    # Init the recurrent state slots once (model-shaped).
    for cache in caches:
        if isinstance(cache, BrimDeltaNetCache):
            cache[0] = mx.zeros((1, 3, 24), dtype=mx.float16)
            cache[1] = mx.zeros((1, 3, 8, 4), dtype=mx.float32)
    init_deltanet_arrays = sum(
        len(cache.state_arrays()) for cache in caches
        if isinstance(cache, BrimDeltaNetCache)
    )
    mx.eval(*cache_state_arrays(caches))

    offsets_are_ints = True
    active_minus_persistent: list[float] = []
    rss_samples: list[float | None] = []
    pages_seen: list[int] = []
    quiescent_ok = True
    rss_start = _rss_mb()

    prev_count = None
    prev_signature = None
    for step in range(STEPS):
        scheduler.begin_decode_step()
        # Production pattern: async-eval the next token, its log-probs,
        # and EVERY cache state array, then finish the step. The tiny
        # "logits" are synthetic (no model weights: this is a handle
        # probe, not a numerics gate) but depend on the attention
        # outputs so the graph is live.
        acc = one_decode_step(step)
        next_y = mx.zeros((vocab,), dtype=mx.float32) + acc
        next_lp = next_y - mx.logsumexp(next_y)
        mx.async_eval(next_y, next_lp, *cache_state_arrays(caches))
        # Consume: the outstanding step is finished before the next
        # begins (exactly one outstanding, enforced by the scheduler).
        mx.eval(next_y, next_lp)
        scheduler.finish_decode_step()

        offset = validate_cache_offsets(caches)
        if not isinstance(offset, int):
            offsets_are_ints = False
        for cache in caches:
            if not isinstance(cache.offset, int):
                offsets_are_ints = False

        total_pages = sum(
            c.pages_full for c in caches if isinstance(c, BrimPagedKVCache)
        )
        # Stage B fix 6: a full page freeze at the page boundary
        # (tail -> full page, tails cleared) AND the lazy allocation of
        # a fresh tail on the next append are BOTH deliberate state
        # transitions that legitimately change the array count. The old
        # check keyed only on ``pages_full`` and omitted tail pages, so
        # the step right after a freeze (all 16 layers allocate fresh
        # Page-1 tails: +48 arrays, e.g. 184 -> 232) failed as a false
        # "no page allocation" growth. Track the (full, tail) pair: the
        # array count may change only when that signature changes.
        total_tail_pages = sum(
            1 for c in caches
            if isinstance(c, BrimPagedKVCache) and c.tail_tokens > 0
        )
        page_signature = (total_pages, total_tail_pages)
        count = len(cache_state_arrays(caches))
        if prev_signature is not None and page_signature == prev_signature:
            # State-array count constant between page/tail transitions.
            if prev_count is not None and count != prev_count:
                pytest.fail(
                    f"state-array count changed ({prev_count} -> {count}) "
                    f"without a page/tail allocation at step {step}"
                )
        prev_count = count
        prev_signature = page_signature
        pages_seen.append(total_pages)

        if step % SAMPLE_EVERY == 0 and step >= WARMUP:
            live = cache_nbytes(caches)
            persistent = float(
                live["attention"] + live["deltanet"] + live["conv"]
                + live["page_metadata"]
            )
            active_minus_persistent.append(
                float(mx.get_active_memory()) - persistent
            )
            rss_samples.append(_rss_mb())

        if step % DRAIN_EVERY == 0 and step > 0:
            # Drain: quiesce everything, then sample.
            assert scheduler.begin_drain() is False  # no outstanding work
            mx.eval(*cache_state_arrays(caches))
            mx.synchronize()
            if scheduler.in_flight != 0:
                quiescent_ok = False
            deltanet_arrays = sum(
                len(cache.state_arrays()) for cache in caches
                if isinstance(cache, BrimDeltaNetCache)
            )
            assert deltanet_arrays == init_deltanet_arrays

    # 1. Zero [metal::malloc] Resource limit failures: any failure
    #    above raised; reaching here is the assertion.
    # 2. All offsets and lengths remain Python integers.
    assert offsets_are_ints
    # 3. State-array count constant between page allocations: enforced
    #    per step above.
    # 4. Deltanet + conv state-array counts constant after init.
    final_deltanet = sum(
        len(cache.state_arrays()) for cache in caches
        if isinstance(cache, BrimDeltaNetCache)
    )
    assert final_deltanet == init_deltanet_arrays
    # 5. active - persistent flat within 1 MiB post-warmup.
    assert active_minus_persistent, "no post-warmup samples collected"
    spread = max(active_minus_persistent) - min(active_minus_persistent)
    assert spread < 1 * MIB, (
        f"mx.get_active_memory() - live persistent bytes spread "
        f"{spread / MIB:.3f} MiB exceeds the 1 MiB tolerance"
    )
    # 6. RSS: no unexplained monotonic growth. Account for deliberate
    #    page growth (pages x per-layer bytes) and rounding.
    rss_final = _rss_mb()
    page_growth = pages_seen[-1] - pages_seen[0]
    per_page_bytes = sum(
        2 * PAGE * (a.head_dim_k + a.head_dim_v) * a.num_kv_heads
        for a in layout.attention_layers
    )
    rss_slack_mb = 512
    if rss_start is not None and rss_final is not None:
        grown_mb = rss_final - rss_start
        allowed_mb = page_growth * per_page_bytes / MIB + rss_slack_mb
        assert grown_mb <= allowed_mb, (
            f"RSS grew {grown_mb:.1f} MB; page growth accounts for "
            f"{page_growth * per_page_bytes / MIB:.1f} MB (+{rss_slack_mb} "
            "MB slack) — unexplained growth"
        )
    # 7. Quiescent samples after each drain: zero outstanding steps.
    assert quiescent_ok
    assert scheduler.in_flight == 0
    # 8. Final close returns active reservations to the baseline.
    ledger.release(reservation)
    assert ledger.current().total_bytes == baseline_total - reservation.total_bytes
    print(
        f"\n[m1a tier 3] steps={STEPS}, layers={len(caches)} "
        f"({n_attention} attn + {n_recurrent} recurrent), "
        f"pages={pages_seen[-1]}, array-count spread stable, "
        f"active-persistent spread {spread / MIB:.3f} MiB, "
        f"rss {rss_start} -> {rss_final} MB"
    )
