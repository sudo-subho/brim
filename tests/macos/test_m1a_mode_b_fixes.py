"""Mode B follow-up fixes that need REAL MLX but no model (spec §16).

Gated exactly like the other ``tests/macos/`` modules (macOS +
``BRIM_RUN_M5_TESTS=1``): a bare ``pytest`` run on macOS must never
import ``mlx`` in-process, or the ``sys.modules`` import-isolation
tests break (Stage B fix 3).

- fix 5: the compiled one-token decode subgraph actually EXECUTES
  (zero fallbacks) and matches eager numerics.
- fix 6: the FP16 boundary tail (including its zero padding) is
  float16 from creation, across append, freeze, snapshot, and restore —
  even when incoming activations are a wider dtype (bfloat16).
"""

from __future__ import annotations

import pytest

from tests.macos.conftest import TIER2_ENV, macos_gate

_REASON = macos_gate(env_var=TIER2_ENV, env_label="Tier 2 model-free MLX")
if _REASON:
    pytest.skip(_REASON, allow_module_level=True)

import mlx.core as mx  # noqa: E402

from brim.backends.mlx_cache import BrimPagedKVCache  # noqa: E402
from brim.engine.cache_types import AttentionLayout  # noqa: E402

RTOL = 1e-4
ATOL = 1e-5


def toy_layout(storage: str, *, group: int = 0) -> AttentionLayout:
    # GQA: 4 query heads over 2 kv heads. Stage B fix 3: head dims are
    # 32 so the k8v4 group size 32 is one the pinned mlx 0.33.0
    # mx.quantize actually supports on Metal (group 4 crashed).
    return AttentionLayout(
        layer_index=3,
        storage=storage,
        num_query_heads=4,
        num_kv_heads=2,
        head_dim_k=32,
        head_dim_v=32,
        group_size=group,
    )


def random_kv(seed: int, kv: int, n: int, dk: int, dv: int, dtype):
    k = mx.random.normal((1, kv, n, dk), key=mx.random.key(seed))
    v = mx.random.normal((1, kv, n, dv), key=mx.random.key(seed + 1))
    k = k.astype(dtype)
    v = v.astype(dtype)
    mx.eval(k, v)
    return k, v


# -- fix 5: compiled decode actually executes --------------------------------


@pytest.mark.parametrize(
    "storage,group,dtype",
    [("k8v4", 32, mx.float16), ("fp16", 0, mx.bfloat16)],
)
def test_compiled_decode_executes_zero_fallback_and_matches_eager(
    storage, group, dtype
):
    """THE fix-5 regression: the pre-fix ``self._compiled()`` call
    raised a TypeError every decode step, so the compiled path ALWAYS
    fell back. Zero fallbacks + matching eager numerics proves real
    compiled execution, for both storages."""
    layout = toy_layout(storage, group=group)
    compiled = BrimPagedKVCache(
        layout, page_size=8, max_tokens=4096, compile_enabled=True
    )
    eager = BrimPagedKVCache(
        layout, page_size=8, max_tokens=4096, compile_enabled=False
    )
    # Two frozen pages + a 3-token tail, then a single-token decode
    # append (N==1) that dispatches the compiled subgraph.
    for seed, n in enumerate((8, 8, 3, 1), start=500):
        k, v = random_kv(
            seed, layout.num_kv_heads, n,
            layout.head_dim_k, layout.head_dim_v, dtype,
        )
        view_c = compiled.update_and_fetch(k, v)
        view_e = eager.update_and_fetch(k, v)
    queries = mx.random.normal(
        (1, layout.num_query_heads, 1, layout.head_dim_k),
        key=mx.random.key(17),
    ).astype(mx.float16)
    out_c = compiled.attend(queries, view_c, mask=None, scale=0.1)
    out_e = eager.attend(queries, view_e, mask=None, scale=0.1)
    mx.eval(out_c, out_e)
    assert compiled.compile_fallbacks == 0, (
        "compiled decode fell back instead of executing "
        f"({compiled.compile_fallbacks} fallbacks)"
    )
    assert out_c.shape == (1, layout.num_query_heads, 1, layout.head_dim_v)
    assert bool(mx.allclose(out_c, out_e, rtol=RTOL, atol=ATOL))

    # A second decode step re-binds values into the SAME compiled build
    # (same shapes -> no rebuild) and still executes with zero
    # fallbacks.
    k2, v2 = random_kv(
        504, layout.num_kv_heads, 1,
        layout.head_dim_k, layout.head_dim_v, dtype,
    )
    view_c2 = compiled.update_and_fetch(k2, v2)
    view_e2 = eager.update_and_fetch(k2, v2)
    out_c2 = compiled.attend(queries, view_c2, mask=None, scale=0.1)
    out_e2 = eager.attend(queries, view_e2, mask=None, scale=0.1)
    mx.eval(out_c2, out_e2)
    assert compiled.compile_fallbacks == 0
    assert compiled.compile_recompilations == 0  # same shapes: no rebuild
    assert bool(mx.allclose(out_c2, out_e2, rtol=RTOL, atol=ATOL))


# -- fix 6: fp16 boundary-tail dtype from creation -----------------------------


def test_fp16_boundary_tail_is_fp16_from_creation_on_wider_activations():
    """bfloat16 activations into an fp16-storage layer: the tail (and
    its zero padding) must be allocated float16 from creation — the
    pre-fix code zero-padded the tail in the model dtype and left a
    bf16 hole inside an fp16 layer."""
    layout = toy_layout("fp16")
    cache = BrimPagedKVCache(layout, page_size=8, max_tokens=4096)
    assert cache.state_arrays() == ()  # untouched: no tail yet
    k, v = random_kv(
        700, layout.num_kv_heads, 3,
        layout.head_dim_k, layout.head_dim_v, mx.bfloat16,
    )
    cache.update_and_fetch(k, v)
    assert cache.tail_tokens == 3
    # The whole tail, INCLUDING the 5 zero-padding slots, is fp16.
    assert cache._tail_k.dtype == mx.float16
    assert cache._tail_v.dtype == mx.float16
    assert cache._tail_k.shape == (2, 8, 32)
    assert bool(mx.all(cache._tail_k[:, 3:, :] == 0))  # padding is real

    # A non-fp16 (k8v4) layer's tail keeps the MODEL dtype until the
    # freeze quantizes it — fix 6 must not over-apply.
    layout_k8v4 = toy_layout("k8v4", group=32)
    cache_k8v4 = BrimPagedKVCache(layout_k8v4, page_size=8, max_tokens=4096)
    k48, v48 = random_kv(
        704, layout_k8v4.num_kv_heads, 3,
        layout_k8v4.head_dim_k, layout_k8v4.head_dim_v, mx.bfloat16,
    )
    cache_k8v4.update_and_fetch(k48, v48)
    assert cache_k8v4._tail_k.dtype == mx.bfloat16


def test_fp16_boundary_dtype_holds_across_freeze_snapshot_restore():
    layout = toy_layout("fp16")
    cache = BrimPagedKVCache(layout, page_size=8, max_tokens=4096)
    # Fill exactly one page (8 tokens) to force a freeze, then a tail.
    k, v = random_kv(
        701, layout.num_kv_heads, 8,
        layout.head_dim_k, layout.head_dim_v, mx.bfloat16,
    )
    cache.update_and_fetch(k, v)
    assert cache.pages_full == 1
    assert cache._pages[0].k.dtype == mx.float16  # frozen page fp16
    assert cache._pages[0].v.dtype == mx.float16

    k2, v2 = random_kv(
        702, layout.num_kv_heads, 3,
        layout.head_dim_k, layout.head_dim_v, mx.bfloat16,
    )
    cache.update_and_fetch(k2, v2)
    assert cache._tail_k.dtype == mx.float16  # tail still fp16

    # Snapshot: every boundary array in the snapshot is fp16.
    snap = cache.snapshot()
    for name, arr in zip(
        (n for n, _ in cache.named_state_arrays()), snap.arrays
    ):
        if name.endswith("_k") or name.endswith("_v"):
            assert arr.dtype == mx.float16, (
                f"snapshot boundary array {name} drifted to {arr.dtype}"
            )

    # Restore into a FRESH cache (warmed once so its incoming-dtype
    # check matches bfloat16, then reset): the restored layer keeps the
    # fp16 boundary contract on pages AND tail.
    fresh = BrimPagedKVCache(layout, page_size=8, max_tokens=4096)
    warm_k, warm_v = random_kv(
        703, layout.num_kv_heads, 1,
        layout.head_dim_k, layout.head_dim_v, mx.bfloat16,
    )
    fresh.update_and_fetch(warm_k, warm_v)
    fresh.reset()
    fresh.restore(snap)
    for ref in fresh._pages:
        assert ref.k.dtype == mx.float16
        assert ref.v.dtype == mx.float16
    assert fresh._tail_k is not None
    assert fresh._tail_k.dtype == mx.float16
    assert fresh._tail_v.dtype == mx.float16
