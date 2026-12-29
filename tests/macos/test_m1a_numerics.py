"""Tier 2 / M5 (spec §16, Gates 2.1, 2.4, 2.5): numerics correctness.

Part A (model-free, MLX only) proves the paged-attention implementation
against dense attention over EXACTLY the same stored K/V, including
decode, chunked prefill, page-crossing, partial pages, GQA, and the
compiled decode path.

Part B (model-level, needs ``BRIM_M5_MODEL``) verifies the derived
layout against the loaded model, checks paged-vs-reference greedy
equality on the same weights, and measures the FP16-vs-K8V4
quantization impact on a fixed teacher-forced suite.

Every model-level test leaves the loaded model UNWRAPPED (the paged
attention wrappers are installed and removed symmetrically), so test
order never matters.
"""

from __future__ import annotations

import importlib
import os
import sys
from pathlib import Path

import pytest

from tests.macos.conftest import (
    MODEL_ENV,
    TIER2_ENV,
    build_adapter,
    build_engine,
    greedy_collect,
    macos_gate,
    model_config_dict,
    require_model,
    unwrap_attention,
)

_REASON = macos_gate(env_var=TIER2_ENV, env_label="Tier 2")
if _REASON:
    pytest.skip(_REASON, allow_module_level=True)

# M5 TF32 (Stage B fix 2): MLX >= 0.30 defaults float32 ``mx.matmul`` on
# the M5 Neural Accelerator (applegpu_g17g) to TF32 precision (~7e-4
# relative error; ml-explore/mlx#3534), which made the Gate 2.4
# paged-vs-reference differential drift ~2e-4 in float32 on M5 while
# ``DeviceType.cpu`` passed 100%. These differential tests assert true
# FP32 math, so TF32 is disabled for this module only, BEFORE the
# first ``mlx.core`` import (MLX reads the flag before the default
# device is created, which happens lazily at first use — after
# collection, so this holds for full-suite runs too). Do NOT set
# MLX_ENABLE_TF32=0 anywhere in ``src/brim/`` or ``benchmarks/``:
# disabling NAX TF32 slows real M5 matmuls by ~5-13x.
os.environ.setdefault("MLX_ENABLE_TF32", "0")

import mlx.core as mx  # noqa: E402

from brim.backends.mlx_cache import (  # noqa: E402
    BrimPagedKVCache,
    paged_attention,
    paged_attention_reference,
)
from brim.backends.qwen_adapter import BrimQwenAdapter  # noqa: E402
from brim.engine.cache_types import AttentionLayout  # noqa: E402

RTOL = 1e-4
ATOL = 1e-5


# -- Part A: cache-level differential (spec Gate 2.4) -----------------------


def toy_attention_layout(storage: str, *, group: int = 0) -> AttentionLayout:
    # GQA: 4 query heads over 2 kv heads. Stage B fix 3 (root cause):
    # head dims 32 so the k8v4 group size 32 is one the pinned mlx
    # 0.33.0 mx.quantize supports on Metal (group 4 crashed at the
    # first page freeze).
    return AttentionLayout(
        layer_index=7,
        storage=storage,
        num_query_heads=4,
        num_kv_heads=2,
        head_dim_k=32,
        head_dim_v=32,
        group_size=group,
    )


def dense_reference(queries, keys, values, *, scale, mask):
    """Plain dense grouped attention computed directly (independent of
    every brim code path): [1, Hq, N, dk] x [kv, T, dk] -> [1, Hq, N, dv].

    Stage B fix 5: the old elementwise form kept a spurious leading axis
    on ``q`` (``[1, kv, group, n, dk]``) against a right-aligned
    ``[kv, 1, 1, total, dk]`` key tensor — right-aligned broadcasting
    duplicated the kv axis (decode: a size-256 reshape target) and for
    N>1 the ``n`` and ``total`` axes collided outright. GQA grouping is
    expressed with explicit matmuls on clean 4-D tensors instead.
    """
    _, hq, n, dk = queries.shape
    kv, total, _ = keys.shape
    group = hq // kv
    q = queries.astype(mx.float32).reshape(kv, group, n, dk)
    k = keys.astype(mx.float32).transpose(0, 2, 1)[:, None]  # [kv,1,dk,T]
    scores = mx.matmul(q, k) * scale  # [kv, group, n, T]
    if mask is not None:
        m = mx.broadcast_to(mask.astype(mx.bool_), (1, 1, n, total))
        scores = mx.where(
            m, scores, mx.full(scores.shape, -mx.inf, dtype=mx.float32)
        )
    scores = scores - scores.max(axis=-1, keepdims=True)
    probs = mx.exp(scores)
    probs = probs / probs.sum(axis=-1, keepdims=True)
    v = values.astype(mx.float32)[:, None]  # [kv, 1, T, dv]
    out = mx.matmul(probs, v)  # [kv, group, n, dv]
    return out.reshape(1, hq, n, values.shape[-1])


def random_kv(seed: int, kv: int, n: int, dk: int, dv: int):
    k = mx.random.normal((1, kv, n, dk), key=mx.random.key(seed))
    v = mx.random.normal((1, kv, n, dv), key=mx.random.key(seed + 1))
    k = k.astype(mx.float16)
    v = v.astype(mx.float16)
    mx.eval(k, v)
    return k, v


def stored_dense_kv(pages, group_size):
    """Dense K/V materialized from EXACTLY the stored pages.

    Frozen k8v4 pages dequantize their own packed/scales/biases; tails
    are already dense. This is the "same stored K/V" the differential
    compares against.
    """
    ks, vs = [], []
    for ref in pages:
        if ref.storage == "k8v4":
            ks.append(mx.dequantize(
                ref.k_packed, ref.k_scales, ref.k_biases, group_size, 8))
            vs.append(mx.dequantize(
                ref.v_packed, ref.v_scales, ref.v_biases, group_size, 4))
        else:  # fp16 / fp16_tail / k8v4_tail: dense slice
            ks.append(ref.k[:, : ref.valid_tokens, :])
            vs.append(ref.v[:, : ref.valid_tokens, :])
    keys = mx.concatenate(ks, axis=1)
    values = mx.concatenate(vs, axis=1)
    mx.eval(keys, values)
    return keys, values


@pytest.mark.parametrize("storage,group", [("fp16", 0), ("k8v4", 32)])
def test_decode_paged_matches_dense(storage, group):
    layout = toy_attention_layout(storage, group=group)
    cache = BrimPagedKVCache(layout, page_size=8, max_tokens=4096)
    input_chunks = []
    for seed, n in enumerate((8, 8), start=100):
        input_chunks.append(
            random_kv(seed, layout.num_kv_heads, n,
                      layout.head_dim_k, layout.head_dim_v)
        )
    views = [cache.update_and_fetch(k, v) for k, v in input_chunks]
    # Stage B fix 4: differential queries/outputs in float32. The fp16
    # output cast makes a strict rtol=1e-4/atol=1e-5 check measure fp16
    # quantization (8-10 ulp swings) instead of the algorithm; fp32 keeps
    # the tolerance STRICT while testing the actual math. K/V stays fp16:
    # the storage path under test.
    queries = mx.random.normal(
        (1, layout.num_query_heads, 1, layout.head_dim_k),
        key=mx.random.key(7),
    ).astype(mx.float32)
    view = views[-1]
    out = paged_attention(
        queries, view, mask=None, scale=0.1,
        storage=storage, group_size=group,
    )
    keys, values = stored_dense_kv(view.pages, group)
    expected = dense_reference(queries, keys, values, scale=0.1, mask=None)
    mx.eval(out)
    assert out.shape == (1, layout.num_query_heads, 1, layout.head_dim_v)
    assert bool(mx.allclose(out, expected, rtol=RTOL, atol=ATOL))


@pytest.mark.parametrize("storage,group", [("fp16", 0), ("k8v4", 32)])
def test_chunked_prefill_paged_matches_dense(storage, group):
    """Chunk 2 (8 tokens) crosses a page boundary at page_size 8."""
    layout = toy_attention_layout(storage, group=group)
    cache = BrimPagedKVCache(layout, page_size=8, max_tokens=4096)
    k0, v0 = random_kv(100, layout.num_kv_heads, 5,
                       layout.head_dim_k, layout.head_dim_v)
    cache.update_and_fetch(k0, v0)
    # Mask must be built PRE-append: offset 5, N=8 -> [8, 13].
    mask = cache.make_mask(8)
    assert mask is not None and mask.shape == (8, 13)
    k1, v1 = random_kv(101, layout.num_kv_heads, 8,
                       layout.head_dim_k, layout.head_dim_v)
    view = cache.update_and_fetch(k1, v1)
    assert cache.offset == 13  # partial tail page: 13 - 8 = 5 tokens
    # Stage B fix 4: float32 differential queries (see decode test note).
    queries = mx.random.normal(
        (1, layout.num_query_heads, 8, layout.head_dim_k),
        key=mx.random.key(11),
    ).astype(mx.float32)
    out = paged_attention(
        queries, view, mask=mask, scale=0.2,
        storage=storage, group_size=group,
    )
    keys, values = stored_dense_kv(view.pages, group)
    expected = dense_reference(queries, keys, values, scale=0.2, mask=mask)
    mx.eval(out, expected)
    assert bool(mx.allclose(out, expected, rtol=RTOL, atol=ATOL))


def test_partial_page_and_page_crossing_append():
    layout = toy_attention_layout("fp16")
    cache = BrimPagedKVCache(layout, page_size=4, max_tokens=64)
    totals = [3, 4, 2, 1]
    for i, n in enumerate(totals):
        k, v = random_kv(
            300 + i, layout.num_kv_heads, n,
            layout.head_dim_k, layout.head_dim_v,
        )
        cache.update_and_fetch(k, v)
    # 3 -> partial; +4 crosses into page 2; +2 partial; +1 partial.
    assert cache.offset == 10
    assert cache.pages_full == 2
    assert cache.tail_tokens == 2


def test_make_mask_matches_causal_pattern_at_boundaries():
    layout = toy_attention_layout("fp16")
    cache = BrimPagedKVCache(layout, page_size=4, max_tokens=64)
    for i, n in enumerate((1, 3, 4, 5)):
        k, v = random_kv(
            400 + i, layout.num_kv_heads, n,
            layout.head_dim_k, layout.head_dim_v,
        )
        cache.update_and_fetch(k, v)
    offset = cache.offset
    assert offset == 13
    mask = cache.make_mask(3)
    expected = mx.zeros((3, offset + 3), dtype=mx.bool_)
    for i in range(3):
        expected[i, : offset + i + 1] = True
    mx.eval(mask, expected)
    assert mask is not None
    assert bool(mx.array_equal(mask, expected))
    # N == 1 needs no mask (a single query attends to all valid tokens).
    assert cache.make_mask(1) is None


def test_paged_vs_reference_over_same_pages():
    # The dense reference path dequantizes the very same stored pages:
    # its output must match the online-softmax path closely.
    layout = toy_attention_layout("k8v4", group=32)
    cache = BrimPagedKVCache(layout, page_size=8, max_tokens=4096)
    for seed, n in enumerate((8, 8, 5), start=200):
        k, v = random_kv(
            seed, layout.num_kv_heads, n,
            layout.head_dim_k, layout.head_dim_v,
        )
        cache.update_and_fetch(k, v)
    # Production calling convention: the mask is built PRE-append
    # ([N, offset+N]) and used with the POST-append view, whose logical
    # keys are exactly 0..offset+N-1.
    mask = cache.make_mask(5)
    # Stage B fix 4 (the flagged ~2.4e-4 fp16 failure): both paths were
    # audited and are FP32 throughout with a single final cast to the
    # queries' dtype; the observed deltas were fp16 output-rounding, not
    # algorithm divergence. Per the review direction the differential
    # now runs float32 queries/outputs WITHOUT weakening rtol=1e-4 /
    # atol=1e-5: if fp32 still diverges on M5, that unmasks a real
    # algorithmic bug worth chasing (not a tolerance to relax).
    queries = mx.random.normal(
        (1, layout.num_query_heads, 5, layout.head_dim_k),
        key=mx.random.key(13),
    ).astype(mx.float32)
    k, v = random_kv(
        210, layout.num_kv_heads, 5,
        layout.head_dim_k, layout.head_dim_v,
    )
    view = cache.update_and_fetch(k, v)
    out_paged = paged_attention(
        queries, view, mask=mask, scale=0.15, storage="k8v4", group_size=32,
    )
    out_ref = paged_attention_reference(
        queries, view, mask=mask, scale=0.15, group_size=32
    )
    mx.eval(out_paged, out_ref)
    assert bool(mx.allclose(out_paged, out_ref, rtol=RTOL, atol=ATOL))


def test_compiled_decode_matches_eager():
    layout = toy_attention_layout("k8v4", group=32)
    cache = BrimPagedKVCache(
        layout, page_size=8, max_tokens=4096, compile_enabled=True
    )
    views = []
    for seed, n in enumerate((8, 8, 3), start=500):
        k, v = random_kv(
            seed, layout.num_kv_heads, n,
            layout.head_dim_k, layout.head_dim_v,
        )
        views.append(cache.update_and_fetch(k, v))
    queries = mx.random.normal(
        (1, layout.num_query_heads, 1, layout.head_dim_k),
        key=mx.random.key(17),
    ).astype(mx.float16)
    out = cache.attend(queries, views[-1], mask=None, scale=0.1)
    eager = paged_attention(
        queries, views[-1], mask=None, scale=0.1,
        storage="k8v4", group_size=32,
    )
    mx.eval(out, eager)
    # The compiled path either ran or safely fell back (counted); in
    # both cases the result must match the eager numerics.
    assert bool(mx.allclose(out, eager, rtol=RTOL, atol=ATOL))
    assert isinstance(cache.compile_fallbacks, int)
    assert isinstance(cache.compile_recompilations, int)


def test_gqa_head_mapping_explicit():
    # 6 query heads over 3 kv heads: each kv head serves exactly 2
    # query heads; the mapping must match dense per-head attention.
    layout = AttentionLayout(
        layer_index=0, storage="fp16", num_query_heads=6,
        num_kv_heads=3, head_dim_k=8, head_dim_v=8,
    )
    cache = BrimPagedKVCache(layout, page_size=4, max_tokens=4096)
    k0, v0 = random_kv(600, layout.num_kv_heads, 4, 8, 8)
    cache.update_and_fetch(k0, v0)
    # Mask PRE-append: offset 4, N=2 -> [2, 6] over the POST-append
    # logical keys 0..5. Stage B fix 1: the old test appended FOUR
    # tokens against this mask (mask width 6 vs post-append 8), so the
    # page-1 mask slice silently clamped to width 2 against page-1
    # scores of width 4 and died in broadcast_shapes. The src GQA
    # reshape (h -> h//group) was verified correct; the test now appends
    # the 2 tokens the mask was built for, leaving a genuine partial
    # page (2 of 4) — exactly the shape the broadcast bug hid.
    mask = cache.make_mask(2)
    assert mask is not None and mask.shape == (2, 6)
    k1, v1 = random_kv(601, layout.num_kv_heads, 2, 8, 8)
    view = cache.update_and_fetch(k1, v1)
    # Stage B fix 4: float32 differential queries (see decode test note).
    queries = mx.random.normal((1, 6, 2, 8), key=mx.random.key(19))
    queries = queries.astype(mx.float32)
    out = paged_attention(
        queries, view, mask=mask, scale=0.3, storage="fp16", group_size=0,
    )
    keys, values = stored_dense_kv(view.pages, 0)
    expected = dense_reference(queries, keys, values, scale=0.3, mask=mask)
    mx.eval(out, expected)
    assert bool(mx.allclose(out, expected, rtol=RTOL, atol=ATOL))


# -- Part B: model-level (Gates 2.1, 2.4, 2.5) ------------------------------


FIXED_PROMPTS = [
    "The capital of France is",
    "Explain the difference between weather and climate in two sentences.",
    "def fibonacci(n):",
    "In 1492, Columbus",
    "A peregrine falcon can",
    "The three laws of robotics are, first,",
    "Water boils at standard pressure when",
    "Translate to English: bonjour le monde",
]

GEN_TOKENS = 32


@pytest.fixture(scope="module")
def loaded_model():
    path = require_model()
    import mlx_lm

    model, tokenizer = mlx_lm.load(path)
    return model, tokenizer


def wrap_engine(model, tokenizer, *, path, max_tokens, page_size=512):
    """Wrap the CURRENT (unwrapped) model and build one engine on it."""
    adapter = build_adapter(model, tokenizer, path=path)
    return build_engine(
        adapter, max_tokens=max_tokens, page_size=page_size
    )


def test_gate_2_1_layout_matches_loaded_model(loaded_model):
    model, tokenizer = loaded_model
    try:
        adapter = build_adapter(model, tokenizer)
        layout = adapter.layout
        assert layout.model_type == "qwen3_5"
        # Mode B fix 8: the recorded revision is a stable CONTENT
        # identity (SHA-256 over canonical config.json + sorted shard
        # names/sizes), never the tokenizer's local filesystem path.
        from brim.backends.mlx_backend import resolve_model_revision

        expected = resolve_model_revision(os.environ[MODEL_ENV])
        assert expected is not None
        assert adapter.model_revision == expected
        assert tokenizer.name_or_path not in adapter.model_revision
        assert len(adapter.model_revision) >= 64
        layers = getattr(model, "language_model", model).layers
        assert layout.num_layers == len(layers)
        for alayer in layout.attention_layers:
            layer = layers[alayer.layer_index]
            # Stage B fix 3: linear hybrid layers carry linear_attn
            # (GatedDeltaNet) and NO self_attn; the derived indices must
            # point at true full-attention layers.
            assert not getattr(layer, "is_linear", False), (
                f"derived attention index {alayer.layer_index} landed on "
                "a linear (DeltaNet) layer"
            )
            attn = getattr(layer, "self_attn", None)
            assert attn is not None
            assert attn.num_attention_heads == alayer.num_query_heads
            assert attn.num_key_value_heads == alayer.num_kv_heads
            assert attn.head_dim == alayer.head_dim_k == alayer.head_dim_v
        storages = {a.layer_index: a.storage for a in layout.attention_layers}
        indices = sorted(storages)
        assert storages[indices[0]] == "fp16"
        assert storages[indices[-1]] == "fp16"
        for idx in indices[1:-1]:
            assert storages[idx] == "k8v4"
        # No custom cache exposes quantization attributes (no hijack).
        caches = adapter.make_cache(max_tokens=512, page_size=128)
        for cache in caches:
            assert not hasattr(cache, "bits")
            assert not hasattr(cache, "kv_bits")
            assert not hasattr(cache, "to_quantized")
    finally:
        unwrap_attention(model)


def test_gate_2_4_paged_vs_reference_greedy(loaded_model):
    """Paged vs reference (dense) path over the SAME weights.

    Stored K/V (K8V4 quantization) is identical in both runs; only the
    attention arithmetic differs, so greedy token selection must match
    exactly on the fixed suite (spec Gate 2.4).
    """
    model, tokenizer = loaded_model
    unwrap_attention(model)
    engine_paged = wrap_engine(
        model, tokenizer, path="paged", max_tokens=1024, page_size=64
    )
    try:
        results = {}
        for prompt in FIXED_PROMPTS:
            tokens = tokenizer.encode(prompt)
            got, _ = greedy_collect(engine_paged, tokens, GEN_TOKENS)
            results[prompt] = got
    finally:
        engine_paged.close()
        unwrap_attention(model)

    engine_ref = wrap_engine(
        model, tokenizer, path="reference", max_tokens=1024, page_size=64
    )
    try:
        for prompt in FIXED_PROMPTS:
            tokens = tokenizer.encode(prompt)
            got, _ = greedy_collect(engine_ref, tokens, GEN_TOKENS)
            assert got == results[prompt], (
                f"paged vs reference greedy divergence on {prompt!r}: "
                f"{got[:8]} vs {results[prompt][:8]}"
            )
    finally:
        engine_ref.close()
        unwrap_attention(model)


def test_gate_2_5_fp16_vs_k8v4_impact(loaded_model):
    """Teacher-forced FP16-KV (stock caches) vs K8V4 custom caches.

    Top-1 agreement >= 95% and mean NLL increase <= 0.05 nat/token are
    the product gates (spec Gate 2.5); full metrics are printed for the
    M5 review packet. No exact-parity claim is made for K8V4.
    """
    model, tokenizer = loaded_model
    model_module = importlib.import_module(type(model).__module__)
    fixture = Path(
        os.environ.get(
            "BRIM_M5_PROMPT_FIXTURE",
            str(Path(__file__).resolve().parents[2]
                / "benchmarks" / "prompts" / "m0" / "short.txt"),
        )
    )
    lines = [line.strip() for line in fixture.read_text().splitlines()
             if line.strip()]
    prompts = (lines * 32)[:32]
    assert len(prompts) == 32

    agree = 0
    total = 0
    nll_delta_sum = 0.0
    kl_sum = 0.0
    abs_lp_sum = 0.0
    p95_pool: list[float] = []

    def log_softmax(logits):
        return logits - mx.logsumexp(logits, axis=-1, keepdims=True)

    for prompt in prompts:
        token_ids = (tokenizer.encode(prompt) or [1])[:256]
        # Custom (K8V4 + paged) logits, teacher-forced on fresh caches.
        unwrap_attention(model)
        adapter = build_adapter(model, tokenizer, path="paged")
        engine = build_engine(
            adapter, max_tokens=512, page_size=512
        )
        try:
            custom_logits = []
            for start in range(0, len(token_ids), 128):
                chunk = token_ids[start : start + 128]
                logits = adapter.forward(mx.array(chunk), cache=engine._caches)
                custom_logits.append(logits.astype(mx.float32))
        finally:
            engine.close()
            unwrap_attention(model)
        logits_custom = mx.concatenate(custom_logits, axis=1)[0]

        # Stock FP16-KV logits over the same tokens (dense SDPA).
        text_model = getattr(model, "language_model", model)
        if hasattr(text_model, "make_cache"):
            stock_caches = text_model.make_cache()
        elif hasattr(model_module, "make_cache"):
            stock_caches = model_module.make_cache(text_model)
        else:  # pragma: no cover - upstream API drift
            pytest.skip("pinned mlx_lm exposes no make_cache hook")
        stock_logits = []
        for start in range(0, len(token_ids), 128):
            chunk = mx.array(token_ids[start : start + 128])[None, :]
            out = model(chunk, cache=stock_caches)
            stock_logits.append(out.astype(mx.float32))
        logits_stock = mx.concatenate(stock_logits, axis=1)[0]
        mx.eval(logits_custom, logits_stock)

        lp_custom = log_softmax(logits_custom)
        lp_stock = log_softmax(logits_stock)
        for pos in range(len(token_ids) - 1):
            target = token_ids[pos + 1]
            total += 1
            if int(mx.argmax(logits_custom[pos])) == int(
                mx.argmax(logits_stock[pos])
            ):
                agree += 1
            delta = float(-lp_stock[pos, target] + lp_custom[pos, target])
            nll_delta_sum += delta
            abs_lp_sum += abs(delta)
            p95_pool.append(abs(delta))
            p = mx.exp(lp_stock[pos])
            kl_sum += float((p * (lp_stock[pos] - lp_custom[pos])).sum())

    assert total >= 32 * 8, "fixture yielded too few teacher-forced positions"
    top1 = agree / total
    mean_nll_delta = nll_delta_sum / total
    p95_abs = sorted(p95_pool)[int(len(p95_pool) * 0.95)]
    report = {
        "prompts": 32,
        "positions": total,
        "top1_agreement": top1,
        "mean_nll_delta_nats": mean_nll_delta,
        "mean_abs_logprob_delta": abs_lp_sum / total,
        "p95_abs_logprob_delta": p95_abs,
        "kl_divergence_sum": kl_sum,
    }
    print(f"\n[m1a gate 2.5] {report}")
    assert top1 >= 0.95, f"top-1 agreement {top1:.4f} below 0.95 gate"
    assert mean_nll_delta <= 0.05, (
        f"mean NLL increase {mean_nll_delta:.4f} above 0.05 nat/token"
    )
    unwrap_attention(model)
