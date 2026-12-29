"""Targeted Tier 1 regressions for the Stage B live-M5 runtime findings.

Fix 2 (RecursionError in ``_BrimAttentionWrapper``): pinned mlx 0.33.0
``nn.Module`` subclasses ``dict``; ``Module.__setattr__`` probes
``hasattr(self, key)`` BEFORE first storing a dict-valued attribute, so
the old ``__getattr__`` fallback ``getattr(self.attention, name)``
re-entered attribute lookup infinitely at wrapper construction. The
fake ``nn.Module`` here replicates the pinned dict semantics VERBATIM
(from the published v0.33.0 source) so the recursion trigger is
exercised for real on Debian, with no mlx installed.

Fix 1/4 (mask contract): a stale/short attention mask previously died
as a cryptic ``broadcast_shapes`` ValueError deep in the page loop (or
silently clamped slices); ``paged_attention`` now fails fast with
``CacheLayoutError`` BEFORE any MLX op, so fake shape-only arrays are
enough to prove it here.

mlx is faked via ``sys.modules`` (pattern from test_mode_b_regression).
This module manages its own seam-module hygiene: the three MLX seam
modules are popped before each test (earlier Tier 1 files may have left
them bound to a different fake) and dropped again after, so no test
ever sees a seam module bound to this file's fake.

Stage B round 2 adds the snapshot ``.arrays`` contract test (the M5
snapshot-parity suite crashed on a missing ``DeltaNetLayerSnapshot
.arrays``); the same fake-mlx seam import covers it.
"""

from __future__ import annotations

import sys
import types
from types import SimpleNamespace

import pytest

SEAM_MODULES = (
    "brim.backends.mlx_cache",
    "brim.backends.qwen_adapter",
    "brim.backends.mlx_engine",
)


class _FakeMxArray:
    """Stand-in for ``mx.array`` in Module.__setattr__'s isinstance check."""


class _FakeNNModule(dict):
    """The pinned mlx 0.33.0 ``nn.Module`` dict semantics, verbatim.

    Verbatim means verbatim: child modules live as dict entries;
    ``__setattr__`` probes ``hasattr`` BEFORE the first store (the
    recursion trigger); plain values become regular attributes and are
    popped from the dict. Copying this exactly is the point — a looser
    fake would not reproduce the Stage B failure.
    """

    def __getattr__(self, key):
        if (value := self.get(key, None)) is not None:
            return value
        else:
            super(_FakeNNModule, self).__getattribute__(key)

    def __setattr__(self, key, val):
        if isinstance(val, (_FakeMxArray, dict, list, tuple)):
            if hasattr(self, key) and key not in self:
                delattr(self, key)
            self[key] = val
        else:
            super(_FakeNNModule, self).__setattr__(key, val)
            self.pop(key, None)


@pytest.fixture
def fake_mlx(monkeypatch):
    """Install the dict-semantics fake mlx; clean every seam after."""
    mx = types.ModuleType("mlx")
    core = types.ModuleType("mlx.core")
    core.float32 = "float32"
    core.float16 = "float16"
    mx.core = core
    nn = types.ModuleType("mlx.nn")
    nn.Module = _FakeNNModule
    mx.nn = nn

    saved = {
        name: sys.modules.get(name)
        for name in SEAM_MODULES + ("mlx", "mlx.core", "mlx.nn")
    }
    monkeypatch.setitem(sys.modules, "mlx", mx)
    monkeypatch.setitem(sys.modules, "mlx.core", core)
    monkeypatch.setitem(sys.modules, "mlx.nn", nn)
    # Pop the seams regardless of what earlier test files left behind:
    # they must (re)import against THIS fake.
    for name in SEAM_MODULES:
        sys.modules.pop(name, None)
    yield mx
    # Drop seam modules re-imported against this fake, then restore any
    # pre-existing originals (normally absent on Debian).
    for name in SEAM_MODULES:
        sys.modules.pop(name, None)
    for name, module in saved.items():
        if module is not None and name in SEAM_MODULES:
            sys.modules[name] = module


# -- fix 2: wrapper __getattr__ is recursion-safe ---------------------------


class _FakeQwenAttention(_FakeNNModule):
    """The parts of Qwen3NextAttention the wrapper cross-checks/probes."""

    def __init__(self):
        super().__init__()
        self.num_attention_heads = 6
        self.num_key_value_heads = 3
        self.head_dim = 8
        self.scale = 0.25


def test_attention_wrapper_getattr_is_recursion_safe(fake_mlx):
    from brim.engine.cache_types import AttentionLayout

    from brim.backends.qwen_adapter import _BrimAttentionWrapper

    layout = AttentionLayout(
        layer_index=0,
        storage="fp16",
        num_query_heads=6,
        num_kv_heads=3,
        head_dim_k=8,
        head_dim_v=8,
        group_size=0,
    )
    attention = _FakeQwenAttention()

    # Construction: the old __getattr__ recursed exactly here —
    # Module.__setattr__ probes hasattr(self, "attention") before the
    # first store, and the naive fallback re-entered lookup forever.
    wrapper = _BrimAttentionWrapper(
        attention, layout, kv_attention_path="paged"
    )

    # The child module is stored as a dict entry (pinned Module
    # semantics) and resolves through the dict-backed leaf lookup.
    assert wrapper["attention"] is attention
    assert wrapper.attention is attention

    # Delegation to the wrapped module works for plain attributes.
    assert wrapper.scale == 0.25
    assert wrapper.num_attention_heads == 6

    # Missing attributes raise AttributeError — never RecursionError,
    # never a silent None.
    with pytest.raises(AttributeError):
        wrapper.definitely_not_a_real_attribute
    assert getattr(wrapper, "definitely_not_a_real_attribute", None) is None

    # Dunder probes (copy/pickle/introspection) are never delegated.
    assert not hasattr(wrapper, "__deepcopy__")

    # Pre-storage simulation: exactly the state the hasattr probe sees
    # before "attention" is first stored. Every lookup must terminate.
    dict.__delitem__(wrapper, "attention")
    assert not hasattr(wrapper, "attention")
    assert getattr(wrapper, "num_attention_heads", None) is None
    with pytest.raises(AttributeError):
        wrapper.scale

    # Re-assignment re-enters __setattr__ mid-probe and must still work.
    wrapper.attention = attention
    assert wrapper.attention is attention
    assert wrapper.scale == 0.25


# -- fix 1 + 4: mask contract fails fast ------------------------------------


def test_paged_attention_mask_contract_fails_fast(fake_mlx):
    from brim.engine.cache_types import CacheLayoutError

    from brim.backends.mlx_cache import (
        PageRef,
        PagedKVView,
        _validate_mask_shape,
        paged_attention,
    )

    # Unit level: the contract helper accepts None and the exact shape.
    _validate_mask_shape(None, n=2, total=8, where="unit")
    _validate_mask_shape(
        SimpleNamespace(shape=(2, 8)), n=2, total=8, where="unit"
    )
    with pytest.raises(CacheLayoutError):
        _validate_mask_shape(
            SimpleNamespace(shape=(6,)), n=2, total=8, where="unit"
        )

    # Shape-only fakes: validation runs BEFORE any MLX op, so nothing
    # else has to be real. Post-append view: 4 frozen + 4 tail = 8
    # valid tokens; queries [1, 6, 2, 8] over 3 kv heads.
    def _page(storage, valid):
        return PageRef(
            storage=storage,
            valid_tokens=valid,
            k=SimpleNamespace(shape=(3, 4, 8)),
            v=SimpleNamespace(shape=(3, 4, 8)),
        )

    view = PagedKVView(
        query_offset=4,
        total_tokens=8,
        pages=(_page("fp16", 4), _page("fp16_tail", 4)),
    )
    queries = SimpleNamespace(ndim=4, shape=(1, 6, 2, 8))

    # A stale-offset mask (built for a 6-token post-append view, used
    # at 8) and a wrong-N mask both previously died as broadcast_shapes
    # ValueErrors (the exact Stage B failure); they must now fail fast
    # with CacheLayoutError naming the expected shape.
    for bad_mask in (
        SimpleNamespace(shape=(2, 6)),  # stale offset: width 6 vs 8
        SimpleNamespace(shape=(3, 8)),  # wrong N: 3 vs 2
    ):
        with pytest.raises(CacheLayoutError, match="attention mask"):
            paged_attention(
                queries,
                view,
                mask=bad_mask,
                scale=0.3,
                storage="fp16",
                group_size=0,
            )

    # Sanity: the seams imported against the fake really are the
    # production modules (no silent import of a different module).
    import brim.backends.mlx_cache as real_module

    assert real_module.paged_attention is paged_attention


# -- Stage B round 2, fix 1: snapshot .arrays contract -----------------------


def test_snapshot_arrays_contract(fake_mlx):
    """Both layer-snapshot types expose ``.arrays`` in the exact
    ``state_arrays()`` order, so snapshot consumers can iterate them
    uniformly (the M5 snapshot-parity suite was crashing with
    ``AttributeError: 'DeltaNetLayerSnapshot' object has no attribute
    'arrays'``).
    """
    from brim.backends.mlx_cache import (
        DeltaNetLayerSnapshot,
        PagedLayerSnapshot,
    )

    conv, rec = object(), object()

    # DeltaNet: conv first, recurrent second, None members skipped —
    # exactly BrimDeltaNetCache.state_arrays()'s enumeration order.
    assert (
        DeltaNetLayerSnapshot(
            layer_index=3, offset=12, conv=conv, recurrent=rec,
            conv_shape=(1,), recurrent_shape=(2,),
        ).arrays
        == (conv, rec)
    )
    assert (
        DeltaNetLayerSnapshot(
            layer_index=3, offset=12, conv=conv, recurrent=None,
            conv_shape=(1,), recurrent_shape=None,
        ).arrays
        == (conv,)
    )
    assert (
        DeltaNetLayerSnapshot(
            layer_index=3, offset=12, conv=None, recurrent=rec,
            conv_shape=None, recurrent_shape=(2,),
        ).arrays
        == (rec,)
    )
    assert (
        DeltaNetLayerSnapshot(
            layer_index=3, offset=12, conv=None, recurrent=None,
            conv_shape=None, recurrent_shape=None,
        ).arrays
        == ()
    )

    # Paged: ``arrays`` is the flattened field that snapshot() fills
    # from state_arrays() deep copies, in that same order; it stays a
    # plain tuple passthrough parallel to ``names``.
    a, b, c = object(), object(), object()
    paged = PagedLayerSnapshot(
        layer_index=0, storage="fp16", offset=8, tail_valid=3,
        page_count=2, arrays=(a, b, c),
        names=("n0", "n1", "n2"),
        shapes=((1,), (1,), (1,)),
        dtypes=("float16", "float16", "float16"),
    )
    assert paged.arrays == (a, b, c)
    assert len(paged.arrays) == len(paged.names) == len(paged.shapes)
