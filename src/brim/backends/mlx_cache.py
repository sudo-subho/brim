"""M1a custom caches: paged K8V4/FP16 attention + FP32 Gated DeltaNet.

One of the ONLY four modules permitted to import ``mlx``/``mlx_lm``
(spec §4; enforced by ``tests/test_m1a_import_isolation.py``). This
module itself imports only ``mlx.core`` — never ``mlx_lm`` — because
the cache layer needs no upstream model code.

Seam 1 (Architecture v1.1 §1): this module owns paged attention
storage, FP32 Gated DeltaNet state, model-native convolution state,
state enumeration, and RAM snapshots.

Subtle assumptions recorded for Mode B review:

1. **Tail pages are fixed-shape.** The mutable tail page is always
   ``[kv_heads, page_size, d]`` with zeros beyond ``valid_tokens``, so
   page shapes are stable across appends and the persistent array
   count grows only on deliberate page allocation. A fresh tail is
   allocated lazily on the first append that needs it (an untouched
   cache holds zero arrays).
2. **FP16 boundary storage casts incoming K/V to fp16** on the
   dynamically derived first/last attention layers; everything else
   keeps the model activation dtype until quantization at freeze.
3. **Quantization happens at page freeze**, after RoPE was applied at
   append time (spec §7.1: quantization occurs after RoPE for K).
   Packed values/scales/biases are retained exactly as the pinned
   ``mx.quantize`` produced them.
4. **All logical metadata is plain Python ``int``**: offsets, page
   counts, valid-token counts (designs out mlx-lm #1845/#1871/#2196).
   The only MLX arrays are page contents and the small boolean tail
   mask used by the compiled decode path.
5. **``make_mask`` is called pre-append** with the pre-append offset
   (the stock model builds shared masks before the layer loop), and
   never returns the string ``"causal"``.
6. **The compiled decode path (experimental) compiles only the fixed
   N==1 online-softmax subgraph** with ``shapeless=False``, captured
   array inputs owned by this cache, and eager fallback on any
   precondition miss. Python bookkeeping never runs inside the
   compiled region (pinned mx.compile semantics: traced Python does
   not re-execute).
7. **Snapshots deep-copy every persistent array** with
   ``mx.asarray(arr, copy=True)`` + synchronous ``mx.eval`` before the
   source may be reused; restore deep-copies again so one snapshot can
   seed multiple branches (spec §10).
"""

from __future__ import annotations

import threading
from dataclasses import dataclass, field
from typing import Any, Literal, Mapping, Sequence

import mlx.core as mx

from brim.engine.cache_layout import append_plan
from brim.engine.memory_ledger import PAGE_METADATA_BYTES_PER_PAGE
from brim.engine.cache_types import (
    AttentionLayout,
    CacheCapacityError,
    CacheError,
    CacheLayoutError,
    DeltaNetLayout,
    EngineStateError,
)

__all__ = [
    "BrimDeltaNetCache",
    "BrimPagedKVCache",
    "DeltaNetLayerSnapshot",
    "K8_BYTES_PER_SCALE_VALUE",
    "PagedKVView",
    "PagedLayerSnapshot",
    "PageRef",
    "cache_nbytes",
    "cache_state_arrays",
    "paged_attention",
    "paged_attention_reference",
    "validate_cache_offsets",
]

# Bytes per quantization scale/bias value as stored by mx.quantize
# (scales/biases carry the input dtype; Qwen3.8-27B-4bit is bf16=2).
K8_BYTES_PER_SCALE_VALUE = 2


# ---------------------------------------------------------------------------
# Page references and views
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PageRef:
    """One immutable full page (or the mutable tail) as seen by attention.

    Frozen k8v4 pages carry packed/scales/biases; frozen fp16 and the
    raw tail carry dense arrays. ``valid_tokens`` is a Python int.
    """

    storage: Literal["k8v4", "fp16", "k8v4_tail", "fp16_tail"]
    valid_tokens: int
    k_packed: mx.array | None = None
    k_scales: mx.array | None = None
    k_biases: mx.array | None = None
    v_packed: mx.array | None = None
    v_scales: mx.array | None = None
    v_biases: mx.array | None = None
    k: mx.array | None = None  # dense: [kv, page_size, dk]
    v: mx.array | None = None  # dense: [kv, page_size, dv]

    @property
    def is_tail(self) -> bool:
        return self.storage in ("k8v4_tail", "fp16_tail")


@dataclass(frozen=True)
class PagedKVView:
    """What attention sees after one append (spec §7.1)."""

    query_offset: int  # pre-append offset O (RoPE already used it)
    total_tokens: int  # post-append O + N
    pages: tuple[PageRef, ...]


# ---------------------------------------------------------------------------
# Paged attention (spec §9)
# ---------------------------------------------------------------------------


def _page_kv_dense(ref: PageRef, *, group_size: int) -> tuple[mx.array, mx.array]:
    """Materialize one page's K/V as dense arrays in storage dtype."""
    if ref.storage == "k8v4":
        assert ref.k_packed is not None and ref.v_packed is not None
        k = mx.dequantize(
            ref.k_packed, ref.k_scales, ref.k_biases, group_size, 8
        )
        v = mx.dequantize(
            ref.v_packed, ref.v_scales, ref.v_biases, group_size, 4
        )
        return k, v
    if ref.storage in ("fp16", "fp16_tail", "k8v4_tail"):
        assert ref.k is not None and ref.v is not None
        return ref.k, ref.v
    raise CacheLayoutError(f"unknown page storage {ref.storage!r}")


def _validate_mask_shape(
    mask: Any, *, n: int, total: int, where: str
) -> None:
    """Fail-fast mask contract check (Stage B fix 1 + 4).

    ``mask`` must be ``None`` or a 2-D boolean array shaped exactly
    ``[N, total]`` where ``total`` is the post-append total valid token
    count across the attended pages (upstream ``make_mask`` builds
    ``[N, offset + N]``). A mask shaped for a different N or a stale
    offset previously surfaced as a cryptic ``broadcast_shapes``
    ValueError (or silently clamped slices); now it fails loudly with
    the expected shape before any MLX op runs. Pure-Python shape read:
    safe to call on any object exposing ``.shape``/``ndim``.
    """
    if mask is None:
        return
    shape = tuple(getattr(mask, "shape", ()))
    if len(shape) != 2 or shape != (n, total):
        raise CacheLayoutError(
            f"{where}: attention mask must have shape [{n}, {total}] "
            f"(N x post-append total valid tokens), got {list(shape)}; "
            "the mask was built against a different N or a stale offset"
        )


def paged_attention(
    queries: mx.array,
    view: PagedKVView,
    *,
    mask: mx.array | None,
    scale: float,
    storage: Literal["k8v4", "fp16"],
    group_size: int,
) -> mx.array:
    """Online-softmax attention across pages, one page at a time (spec §9).

    ``queries``: [1, Hq, N, dk] (upstream layout after transpose).
    ``mask``: None for N==1, else boolean [N, offset + N] in LOGICAL
    key positions. Pages are processed in logical order; scores,
    softmax normalizers, and accumulators are FP32; GQA uses grouped
    matmuls so no expanded dense KV is ever materialized.
    """
    if queries.ndim != 4 or queries.shape[0] != 1:
        raise CacheLayoutError(
            f"paged_attention expects [1, Hq, N, dk], got {queries.shape}"
        )
    out = _online_softmax_attention(
        queries, view.pages, mask=mask, scale=scale, group_size=group_size
    )
    return out


def paged_attention_reference(
    queries: mx.array,
    view: PagedKVView,
    *,
    mask: mx.array | None,
    scale: float,
    group_size: int,
) -> mx.array:
    """MEMORY-INTENSIVE reference path (spec §9): dequantize + concat.

    Not the 64K production path: it materializes the whole sequence as
    dense K/V. Used only for short differential tests (the engine
    rejects it for large configured contexts).
    """
    if queries.ndim != 4 or queries.shape[0] != 1:
        raise CacheLayoutError(
            f"reference attention expects [1, Hq, N, dk], got {queries.shape}"
        )
    if not view.pages:
        raise CacheError("reference attention on an empty cache")
    ks = []
    vs = []
    for ref in view.pages:
        if ref.valid_tokens == 0:
            continue
        k, v = _page_kv_dense(ref, group_size=group_size)
        ks.append(k[:, : ref.valid_tokens, :])
        vs.append(v[:, : ref.valid_tokens, :])
    keys = mx.concatenate(ks, axis=1)  # [kv, total, dk]
    values = mx.concatenate(vs, axis=1)  # [kv, total, dv]
    return _dense_grouped_attention(
        queries, keys, values, mask=mask, scale=scale
    )


def _dense_grouped_attention(
    queries: mx.array,
    keys: mx.array,
    values: mx.array,
    *,
    mask: mx.array | None,
    scale: float,
) -> mx.array:
    """Dense grouped (GQA) attention with the same FP32 numerics."""
    _, hq, n, dk = queries.shape
    kv = keys.shape[0]
    if hq % kv != 0:
        raise CacheLayoutError(
            f"num_query_heads {hq} not divisible by num_kv_heads {kv}"
        )
    group = hq // kv
    _validate_mask_shape(mask, n=n, total=keys.shape[1], where="reference")
    out_dtype = queries.dtype
    q = queries.reshape(kv, group, n, dk).astype(mx.float32)
    k = keys.astype(mx.float32).transpose(0, 2, 1)  # [kv, dk, total]
    scores = mx.matmul(q, k[:, None, :, :]) * scale  # [kv, group, n, total]
    if mask is not None:
        # mask: [N, total] -> [1, 1, N, total]
        m = mask.astype(mx.bool_)[None, None, :, :]
        scores = mx.where(m, scores, -mx.inf)
    # Plain softmax over the full row (single-shot reference math).
    scores = scores - mx.max(scores, axis=-1, keepdims=True)
    p = mx.exp(scores)
    p = p / mx.sum(p, axis=-1, keepdims=True)
    v = values.astype(mx.float32)[:, None, :, :]  # [kv, 1, total, dv]
    out = mx.matmul(p, v)  # [kv, group, n, dv]
    return out.reshape(1, hq, n, -1).astype(out_dtype)


def _online_softmax_attention(
    queries: mx.array,
    pages: Sequence[PageRef],
    *,
    mask: mx.array | None,
    scale: float,
    group_size: int,
) -> mx.array:
    """Shared online-softmax core used by both paged and compiled paths."""
    _, hq, n, dk = queries.shape
    kv_heads = None
    for ref in pages:
        if ref.valid_tokens > 0:
            kv_heads = _page_kv_dense(ref, group_size=group_size)[0].shape[0]
            break
    if kv_heads is None:
        raise CacheError("attention over an empty cache")
    if hq % kv_heads != 0:
        raise CacheLayoutError(
            f"num_query_heads {hq} not divisible by num_kv_heads {kv_heads}"
        )
    group = hq // kv_heads
    # Stage B fix 1 + 4: fail-fast mask contract check BEFORE any MLX op,
    # so a stale/short mask raises CacheLayoutError instead of a cryptic
    # broadcast_shapes ValueError deep in the page loop.
    total_valid = sum(ref.valid_tokens for ref in pages)
    _validate_mask_shape(
        mask, n=n, total=total_valid, where="paged attention"
    )
    out_dtype = queries.dtype
    q = queries.reshape(kv_heads, group, n, dk).astype(mx.float32)

    m_run = None  # running max [kv, group, n, 1]
    l_run = None  # running normalizer
    acc = None  # running weighted value accumulator [kv, group, n, dv]
    page_start = 0
    for ref in pages:
        valid = ref.valid_tokens
        if valid == 0:
            continue
        k_page, v_page = _page_kv_dense(ref, group_size=group_size)
        k_page = k_page[:, :valid, :]
        v_page = v_page[:, :valid, :]
        k_t = k_page.astype(mx.float32).transpose(0, 2, 1)  # [kv, dk, valid]
        scores = mx.matmul(q, k_t[:, None, :, :]) * scale  # [kv,g,n,valid]
        if mask is not None:
            lo = page_start
            hi = lo + valid
            slice_mask = mask[None, None, :, lo:hi].astype(mx.bool_)
            scores = mx.where(slice_mask, scores, -mx.inf)
        page_max = mx.max(scores, axis=-1, keepdims=True)
        if m_run is None:
            m_run = page_max
            l_run = mx.zeros_like(page_max)
            acc = mx.zeros(
                (kv_heads, group, n, v_page.shape[-1]), dtype=mx.float32
            )
        else:
            m_new = mx.maximum(m_run, page_max)
            correction = mx.exp(m_run - m_new)
            l_run = l_run * correction
            acc = acc * correction
            m_run = m_new
        p = mx.exp(scores - m_run)
        l_run = l_run + mx.sum(p, axis=-1, keepdims=True)
        v32 = v_page.astype(mx.float32)[:, None, :, :]  # [kv,1,valid,dv]
        acc = acc + mx.matmul(p, v32)
        page_start += valid

    assert m_run is not None and l_run is not None and acc is not None
    # A fully-masked row cannot occur with correct masks; guard the
    # denominator anyway so a mask bug surfaces as zeros, not NaNs.
    denom = mx.where(l_run > 0, l_run, mx.ones_like(l_run))
    out = acc / denom
    return out.reshape(1, hq, n, -1).astype(out_dtype)


# ---------------------------------------------------------------------------
# Experimental compiled one-token decode (spec §11)
# ---------------------------------------------------------------------------


class _CompiledPagedDecode:
    """Opt-in compiled N==1 online-softmax subgraph (spec §11).

    Scope is deliberately narrow:

    - ONLY the fixed one-token attention computation is compiled, with
      ``shapeless=False``; Python bookkeeping (offsets, page freezing,
      valid counts, masks) always runs eagerly.
    - Inputs are array-only and captured via ``mx.compile(...,
      inputs=...)``; the cache owns the input list and replaces
      same-shaped entries between steps (the pinned mx.compile
      semantics: traced Python does not re-execute).
    - Any structure change (page count grew, shape/dtype drift) or any
      mx.compile failure rebuilds or permanently falls back to the
      eager path. Fallbacks and rebuilds are counted for telemetry.

    Deviation recorded for Mode B: the compiled build is reconstructed
    whenever page allocation changes the captured array count, so a
    64K context recompiles every ``page_size`` tokens at most. This
    matches the spec's "rebuild when the captured array count changes"
    requirement; recompilation cost is per design opt-in only.
    """

    def __init__(self, layout: AttentionLayout, page_size: int) -> None:
        self._layout = layout
        self._page_size = page_size
        self._compiled = None
        self._key: tuple[object, ...] | None = None
        self._inputs: list[mx.array] = []
        self.recompilations = 0
        self.fallbacks = 0
        self.disabled = False

    def _build_key(
        self,
        queries: mx.array,
        pages: Sequence[PageRef],
        tail_mask: mx.array | None,
    ) -> tuple[object, ...]:
        parts: list[object] = [
            tuple(int(x) for x in queries.shape),
            str(queries.dtype),
            len(pages),
        ]
        for ref in pages:
            for arr in _ref_arrays(ref):
                parts.append((tuple(int(x) for x in arr.shape), str(arr.dtype)))
        if tail_mask is not None:
            parts.append(
                (tuple(int(x) for x in tail_mask.shape), str(tail_mask.dtype))
            )
        return tuple(parts)

    def run(
        self,
        queries: mx.array,
        view: PagedKVView,
        *,
        tail_mask: mx.array | None,
        scale: float,
    ) -> mx.array | None:
        """Return attention output, or None to signal eager fallback."""
        if self.disabled:
            self.fallbacks += 1
            return None
        pages = view.pages
        if not pages or not pages[-1].is_tail or pages[-1].valid_tokens < 1:
            self.fallbacks += 1
            return None
        for ref in pages[:-1]:
            if ref.is_tail or ref.valid_tokens != self._page_size:
                self.fallbacks += 1
                return None
        if tail_mask is None:
            self.fallbacks += 1
            return None
        key = self._build_key(queries, pages, tail_mask)
        if self._compiled is None or key != self._key:
            try:
                self._rebuild(queries, pages, tail_mask, scale=scale)
            except Exception:
                # Compile is best-effort and opt-in; never take the
                # sequence down (spec §11 fallback semantics).
                self.disabled = True
                self.fallbacks += 1
                return None
            if self._compiled is None:
                self.fallbacks += 1
                return None
        # Rebind same-shaped current values into the captured inputs.
        self._inputs[0] = queries
        idx = 1
        for ref in pages[:-1]:
            for arr in _ref_arrays(ref):
                self._inputs[idx] = arr
                idx += 1
        self._inputs[idx] = pages[-1].k  # type: ignore[index]
        self._inputs[idx + 1] = pages[-1].v  # type: ignore[index]
        self._inputs[idx + 2] = tail_mask
        try:
            # Mode B fix 5: the compiled callable must be invoked with
            # its explicit positional arguments (q, *flat) — the very
            # arrays captured in ``inputs=`` — not with none. Calling
            # it bare raised a TypeError at run time (traced fn
            # requires every positional arg), so compiled attention
            # never actually executed.
            out = self._compiled(*self._inputs)
        except Exception:
            self.disabled = True
            self.fallbacks += 1
            return None
        if out is None or not isinstance(out, mx.array):
            self.fallbacks += 1
            return None
        return out

    def _rebuild(
        self,
        queries: mx.array,
        pages: Sequence[PageRef],
        tail_mask: mx.array,
        *,
        scale: float,
    ) -> None:
        page_count = len(pages) - 1  # frozen pages only
        inputs: list[mx.array] = [queries]
        for ref in pages[:-1]:
            inputs.extend(_ref_arrays(ref))
        inputs.append(pages[-1].k)  # type: ignore[arg-type]
        inputs.append(pages[-1].v)  # type: ignore[arg-type]
        inputs.append(tail_mask)
        fn = _make_compiled_decode_fn(
            self._layout, page_count=page_count, scale=scale
        )
        self._compiled = mx.compile(fn, inputs=inputs, shapeless=False)
        self._inputs = inputs
        if self._key is not None:
            self.recompilations += 1
        self._key = self._build_key(queries, pages, tail_mask)


def _make_compiled_decode_fn(
    layout: AttentionLayout, *, page_count: int, scale: float
):
    """Trace-time attention body: fixed structure, array-only ops."""
    storage = layout.storage
    kv = layout.num_kv_heads
    hq = layout.num_query_heads
    group = hq // kv
    dk = layout.head_dim_k
    dv = layout.head_dim_v
    g = layout.group_size
    per_page = 6 if storage == "k8v4" else 2

    def fn(q: mx.array, *flat: mx.array) -> mx.array:
        out_dtype = q.dtype
        q32 = q.reshape(kv, group, 1, dk).astype(mx.float32)
        m_run: mx.array | None = None
        l_run: mx.array | None = None
        acc: mx.array | None = None
        for i in range(page_count):
            base = i * per_page
            if storage == "k8v4":
                k = mx.dequantize(flat[base], flat[base + 1], flat[base + 2], g, 8)
                v = mx.dequantize(flat[base + 3], flat[base + 4], flat[base + 5], g, 4)
            else:
                k = flat[base]
                v = flat[base + 1]
            k_t = k.astype(mx.float32).transpose(0, 2, 1)
            scores = mx.matmul(q32, k_t[:, None, :, :]) * scale
            page_max = mx.max(scores, axis=-1, keepdims=True)
            if m_run is None:
                m_run = page_max
                l_run = mx.zeros_like(page_max)
                acc = mx.zeros((kv, group, 1, dv), dtype=mx.float32)
            else:
                m_new = mx.maximum(m_run, page_max)
                corr = mx.exp(m_run - m_new)
                l_run = l_run * corr
                acc = acc * corr
                m_run = m_new
            p = mx.exp(scores - m_run)
            l_run = l_run + mx.sum(p, axis=-1, keepdims=True)
            acc = acc + mx.matmul(p, v.astype(mx.float32)[:, None, :, :])
        tail_k = flat[page_count * per_page]
        tail_v = flat[page_count * per_page + 1]
        tail_mask = flat[page_count * per_page + 2]
        k_t = tail_k.astype(mx.float32).transpose(0, 2, 1)
        scores = mx.matmul(q32, k_t[:, None, :, :]) * scale
        # Fixed page_size width; the boolean mask hides invalid slots
        # (their keys are zeros, so raw scores are garbage by design).
        scores = mx.where(
            tail_mask.reshape(1, 1, 1, -1), scores, -mx.inf
        )
        page_max = mx.max(scores, axis=-1, keepdims=True)
        if m_run is None:
            m_run = page_max
            l_run = mx.zeros_like(page_max)
            acc = mx.zeros((kv, group, 1, dv), dtype=mx.float32)
        else:
            m_new = mx.maximum(m_run, page_max)
            corr = mx.exp(m_run - m_new)
            l_run = l_run * corr
            acc = acc * corr
            m_run = m_new
        p = mx.exp(scores - m_run)
        l_run = l_run + mx.sum(p, axis=-1, keepdims=True)
        acc = acc + mx.matmul(p, tail_v.astype(mx.float32)[:, None, :, :])
        assert m_run is not None and l_run is not None and acc is not None
        denom = mx.where(l_run > 0, l_run, mx.ones_like(l_run))
        out = acc / denom
        return out.reshape(1, hq, 1, dv).astype(out_dtype)

    return fn


# ---------------------------------------------------------------------------
# Layer snapshots (MLX side of spec §10)
# ---------------------------------------------------------------------------


def _deep_copy_eval(arr: mx.array) -> mx.array:
    """Spec §10: independent copy + synchronous eval before reuse."""
    out = mx.asarray(arr, copy=True)
    mx.eval(out)
    return out


@dataclass(frozen=True)
class PagedLayerSnapshot:
    """Independent per-layer copy of one paged attention cache."""

    layer_index: int
    storage: str
    offset: int
    tail_valid: int
    page_count: int
    # Flattened state in the same order as state_arrays(); shape/dtype
    # metadata parallel to the arrays.
    arrays: tuple[mx.array, ...]
    names: tuple[str, ...]
    shapes: tuple[tuple[int, ...], ...]
    dtypes: tuple[str, ...]


@dataclass(frozen=True)
class DeltaNetLayerSnapshot:
    """Independent per-layer copy of conv + recurrent state."""

    layer_index: int
    offset: int
    conv: mx.array | None
    recurrent: mx.array | None
    conv_shape: tuple[int, ...] | None
    recurrent_shape: tuple[int, ...] | None

    @property
    def arrays(self) -> tuple[mx.array, ...]:
        """Non-None state, conv first, recurrent second.

        The exact order and skip-``None`` contract of
        ``BrimDeltaNetCache.state_arrays()`` (Stage B fix: snapshot
        consumers iterate ``.arrays`` uniformly on both snapshot
        types, like ``PagedLayerSnapshot.arrays``).
        """
        out: list[mx.array] = []
        if self.conv is not None:
            out.append(self.conv)
        if self.recurrent is not None:
            out.append(self.recurrent)
        return tuple(out)


# ---------------------------------------------------------------------------
# BrimPagedKVCache
# ---------------------------------------------------------------------------


class BrimPagedKVCache:
    """Immutable full pages + one mutable tail (spec §7.1).

    Invariants (asserted throughout):

    - ``offset`` is always a Python ``int``.
    - ``.bits`` / ``.kv_bits`` / ``to_quantized()`` do NOT exist (a
      stock quantized-SDPA hijack must never trigger).
    - Full pages are never modified after completion; only the tail is
      replaced during append.
    - Adding a token within a page never changes the persistent array
      count; page allocation happens only when a new page is required.
    - All scales/biases are persistent and counted in ``nbytes()``.
    """

    def __init__(
        self,
        layout: AttentionLayout,
        *,
        page_size: int,
        max_tokens: int,
        compile_enabled: bool = False,
    ) -> None:
        if page_size < 1:
            raise CacheLayoutError(f"page_size must be >= 1, got {page_size}")
        if max_tokens < 1:
            raise CacheLayoutError(f"max_tokens must be >= 1, got {max_tokens}")
        if layout.storage not in ("k8v4", "fp16"):
            raise CacheLayoutError(f"unknown storage {layout.storage!r}")
        if layout.storage == "k8v4" and layout.group_size < 1:
            raise CacheLayoutError(
                f"layer {layout.layer_index}: k8v4 requires a positive "
                "group_size in the layout"
            )
        self._layout = layout
        self._page_size = page_size
        self._max_tokens = max_tokens
        # Frozen pages: tuple of PageRef (k8v4 or fp16), each fully valid.
        self._pages: list[PageRef] = []
        # Mutable tail: fixed-shape dense arrays + Python valid count.
        self._tail_k: mx.array | None = None
        self._tail_v: mx.array | None = None
        self._tail_valid = 0
        self._offset = 0
        self._dtype: mx.Dtype | None = None  # model activation dtype
        # Boolean tail mask for the compiled decode path (spec §11).
        self._tail_mask: mx.array | None = None
        self._compile = (
            _CompiledPagedDecode(self._layout, page_size)
            if compile_enabled
            else None
        )
        self._lock = threading.Lock()

    # -- introspection -----------------------------------------------------

    @property
    def layout(self) -> AttentionLayout:
        return self._layout

    @property
    def page_size(self) -> int:
        return self._page_size

    @property
    def offset(self) -> int:
        return self._offset

    @property
    def state(self) -> tuple[object, ...]:
        """Live compatibility view (never a snapshot)."""
        return (tuple(self._pages), (self._tail_k, self._tail_v),
                self._tail_valid, self._offset)

    def empty(self) -> bool:
        return self._offset == 0 and not self._pages and self._tail_valid == 0

    @property
    def pages_full(self) -> int:
        return len(self._pages)

    @property
    def tail_tokens(self) -> int:
        return self._tail_valid

    def nbytes(self) -> int:
        """Actual MLX buffer sizes, including all quantization metadata."""
        total = 0
        for ref in self._pages:
            total += _ref_nbytes(ref)
        if self._tail_k is not None:
            total += _arr_nbytes(self._tail_k) + _arr_nbytes(self._tail_v)
        if self._tail_mask is not None:
            total += _arr_nbytes(self._tail_mask)
        return total

    # -- state enumeration ---------------------------------------------------

    def state_arrays(self) -> tuple[mx.array, ...]:
        """Every persistent array, in stable order (spec §2/§11).

        Newly allocated pages join the enumeration immediately; the
        count is constant between deliberate page allocations.
        """
        out: list[mx.array] = []
        for ref in self._pages:
            out.extend(_ref_arrays(ref))
        if self._tail_k is not None:
            out.append(self._tail_k)
            out.append(self._tail_v)
        if self._tail_mask is not None:
            out.append(self._tail_mask)
        return tuple(out)

    def named_state_arrays(self) -> tuple[tuple[str, mx.array], ...]:
        """Layer-qualified stable names, no duplicate arrays."""
        li = self._layout.layer_index
        out: list[tuple[str, mx.array]] = []
        for p, ref in enumerate(self._pages):
            for name, arr in zip(_ref_names(ref), _ref_arrays(ref)):
                out.append((f"layer{li}_page{p}_{name}", arr))
        if self._tail_k is not None:
            out.append((f"layer{li}_tail_k", self._tail_k))
            out.append((f"layer{li}_tail_v", self._tail_v))
        if self._tail_mask is not None:
            out.append((f"layer{li}_tail_mask", self._tail_mask))
        return tuple(out)

    # -- append + fetch ------------------------------------------------------

    def _validate_incoming(
        self, keys: mx.array, values: mx.array
    ) -> tuple[mx.array, mx.array, int]:
        """Validate [1, kv, N, d] incoming K/V (spec §7.1)."""
        if keys.ndim != 4 or values.ndim != 4:
            raise CacheLayoutError(
                f"layer {self._layout.layer_index}: update_and_fetch "
                f"expects [1, kv, N, d], got K {keys.shape}, V {values.shape}"
            )
        if keys.shape[0] != 1 or values.shape[0] != 1:
            raise CacheLayoutError(
                f"layer {self._layout.layer_index}: BS=1 only, got batch "
                f"{keys.shape[0]}"
            )
        n = keys.shape[2]
        if n < 1:
            raise CacheLayoutError(
                f"layer {self._layout.layer_index}: token count must be >= 1"
            )
        if keys.shape[1] != self._layout.num_kv_heads:
            raise CacheLayoutError(
                f"layer {self._layout.layer_index}: expected "
                f"{self._layout.num_kv_heads} kv heads, got {keys.shape[1]}"
            )
        if keys.shape[3] != self._layout.head_dim_k:
            raise CacheLayoutError(
                f"layer {self._layout.layer_index}: expected head_dim_k "
                f"{self._layout.head_dim_k}, got {keys.shape[3]}"
            )
        if values.shape[3] != self._layout.head_dim_v:
            raise CacheLayoutError(
                f"layer {self._layout.layer_index}: expected head_dim_v "
                f"{self._layout.head_dim_v}, got {values.shape[3]}"
            )
        if self._dtype is None:
            if not (mx.issubdtype(keys.dtype, mx.floating)
                    and mx.issubdtype(values.dtype, mx.floating)):
                raise CacheLayoutError(
                    f"layer {self._layout.layer_index}: floating K/V dtypes "
                    f"required, got {keys.dtype}/{values.dtype}"
                )
        elif keys.dtype != self._dtype or values.dtype != self._dtype:
            raise CacheLayoutError(
                f"layer {self._layout.layer_index}: dtype drift: expected "
                f"{self._dtype}, got {keys.dtype}/{values.dtype}"
            )
        return keys[0], values[0], n  # squeeze batch: [kv, N, d]

    def _zero_tail(self, dtype: mx.Dtype) -> None:
        kv = self._layout.num_kv_heads
        self._tail_k = mx.zeros(
            (kv, self._page_size, self._layout.head_dim_k), dtype=dtype
        )
        self._tail_v = mx.zeros(
            (kv, self._page_size, self._layout.head_dim_v), dtype=dtype
        )
        self._tail_valid = 0
        self._refresh_tail_mask()

    def _refresh_tail_mask(self) -> None:
        """Eagerly update the boolean tail mask (compiled decode input).

        Pure bookkeeping outside any compiled region: the mask is a
        captured input whose CONTENT changes, never its shape.
        """
        if self._tail_k is None:
            self._tail_mask = None
            return
        mask = mx.zeros((self._page_size,), dtype=mx.bool_)
        mask[: self._tail_valid] = True
        self._tail_mask = mask

    def _freeze_tail(self) -> None:
        """The tail reached page_size: quantize/cast it into a full page."""
        assert self._tail_k is not None and self._tail_v is not None
        assert self._tail_valid == self._page_size
        if self._layout.storage == "k8v4":
            g = self._layout.group_size
            k_packed, k_scales, k_biases = mx.quantize(
                self._tail_k, group_size=g, bits=8
            )
            v_packed, v_scales, v_biases = mx.quantize(
                self._tail_v, group_size=g, bits=4
            )
            ref = PageRef(
                storage="k8v4",
                valid_tokens=self._page_size,
                k_packed=k_packed,
                k_scales=k_scales,
                k_biases=k_biases,
                v_packed=v_packed,
                v_scales=v_scales,
                v_biases=v_biases,
            )
        else:
            assert (
                self._tail_k.dtype == mx.float16
                and self._tail_v.dtype == mx.float16
            ), (
                f"layer {self._layout.layer_index}: fp16 page frozen from "
                f"a {self._tail_k.dtype}/{self._tail_v.dtype} tail"
            )
            ref = PageRef(
                storage="fp16",
                valid_tokens=self._page_size,
                k=self._tail_k,
                v=self._tail_v,
            )
        self._pages.append(ref)
        self._tail_k = None
        self._tail_v = None
        self._tail_valid = 0
        self._tail_mask = None

    def update_and_fetch(
        self, keys: mx.array, values: mx.array
    ) -> PagedKVView:
        """Append K/V at the current offset and return the attention view.

        RoPE must already have been applied to ``keys`` by the caller
        (spec §8). Capacity overflow raises ``CacheCapacityError``
        BEFORE any MLX allocation.
        """
        with self._lock:
            k_in, v_in, n = self._validate_incoming(keys, values)
            # Pure page planning + capacity rejection before allocation.
            append_plan(
                self._offset,
                n,
                page_size=self._page_size,
                max_tokens=self._max_tokens,
            )
            if self._dtype is None:
                self._dtype = k_in.dtype
            query_offset = self._offset

            pos = 0
            while pos < n:
                if self._tail_k is None:
                    if self._layout.storage == "fp16":
                        # Mode B fix 6: the FP16 boundary tail — including
                        # its zero padding — is allocated float16 from
                        # creation, never in the model activation dtype.
                        # ``_freeze_tail`` moves the tail verbatim into a
                        # full "fp16" page, so the boundary dtype must be
                        # enforced upstream of the freeze.
                        self._zero_tail(mx.float16)
                    else:
                        self._zero_tail(self._dtype)
                room = self._page_size - self._tail_valid
                take = min(room, n - pos)
                seg_k = k_in[:, pos : pos + take, :]
                seg_v = v_in[:, pos : pos + take, :]
                if self._layout.storage == "fp16":
                    seg_k = seg_k.astype(mx.float16)
                    seg_v = seg_v.astype(mx.float16)
                keep = self._tail_valid
                new_k = mx.concatenate(
                    [self._tail_k[:, :keep, :], seg_k,
                     self._tail_k[:, keep + take :, :]],
                    axis=1,
                )
                new_v = mx.concatenate(
                    [self._tail_v[:, :keep, :], seg_v,
                     self._tail_v[:, keep + take :, :]],
                    axis=1,
                )
                self._tail_k = new_k
                self._tail_v = new_v
                if self._layout.storage == "fp16":
                    assert new_k.dtype == mx.float16 and (
                        new_v.dtype == mx.float16
                    ), (
                        f"layer {self._layout.layer_index}: fp16 boundary "
                        f"tail drifted to {new_k.dtype}/{new_v.dtype}"
                    )
                self._tail_valid += take
                pos += take
                if self._tail_valid == self._page_size:
                    self._freeze_tail()
            if self._tail_k is not None:
                self._refresh_tail_mask()
            self._offset += n

            pages = tuple(self._pages)
            if self._tail_k is not None and self._tail_valid > 0:
                tail_storage = (
                    "fp16_tail"
                    if self._layout.storage == "fp16"
                    else "k8v4_tail"
                )
                pages = pages + (
                    PageRef(
                        storage=tail_storage,
                        valid_tokens=self._tail_valid,
                        k=self._tail_k,
                        v=self._tail_v,
                    ),
                )
            return PagedKVView(
                query_offset=query_offset,
                total_tokens=self._offset,
                pages=pages,
            )

    # -- masks ----------------------------------------------------------------

    def make_mask(
        self,
        N: int,
        return_array: bool = False,
        window_size: int | None = None,
    ) -> mx.array | None:
        """Explicit boolean [N, offset+N] mask, pre-append (spec §7.1).

        ``window_size`` is rejected: sliding-window attention is not an
        M1a feature. For ``N == 1`` returns None (single query attends
        to every valid token). Never returns ``"causal"``.
        """
        if window_size is not None:
            raise CacheLayoutError(
                f"layer {self._layout.layer_index}: window_size is not "
                "supported in M1a"
            )
        if N == 1:
            return None
        if N < 1:
            raise CacheLayoutError(f"N must be >= 1, got {N}")
        offset = self._offset
        rinds = mx.arange(offset + N)
        q_pos = mx.arange(N) + offset  # absolute query positions
        # Query at absolute position offset+i sees keys j <= offset+i.
        mask = rinds[None, :] <= q_pos[:, None]
        return mask

    # -- attention dispatch (adapter entry point) ------------------------------

    def attend(
        self,
        queries: mx.array,
        view: PagedKVView,
        *,
        mask: mx.array | None,
        scale: float,
    ) -> mx.array:
        """Attention over the freshly appended view (spec §7.1/§9/§11).

        N>1 (prefill) always runs the eager online-softmax path. N==1
        (decode) runs the experimental compiled one-token subgraph when
        this cache was built with ``compile_enabled`` and every
        precondition holds; any miss falls back to eager attention and
        is counted in :attr:`compile_fallbacks`.
        """
        if (
            self._compile is not None
            and mask is None
            and queries.ndim == 4
            and queries.shape[2] == 1
        ):
            out = self._compile.run(
                queries, view, tail_mask=self._tail_mask, scale=scale
            )
            if out is not None:
                return out
        return paged_attention(
            queries,
            view,
            mask=mask,
            scale=scale,
            storage=self._layout.storage,
            group_size=self._layout.group_size,
        )

    @property
    def compile_recompilations(self) -> int:
        return self._compile.recompilations if self._compile else 0

    @property
    def compile_fallbacks(self) -> int:
        return self._compile.fallbacks if self._compile else 0

    # -- snapshot / restore (spec §10) -----------------------------------------

    def snapshot(self) -> PagedLayerSnapshot:
        """Independent, synchronously evaluated copy of all state."""
        with self._lock:
            arrays = self.state_arrays()
            names = tuple(n for n, _ in self.named_state_arrays())
            copies = tuple(_deep_copy_eval(a) for a in arrays)
            if self._layout.storage == "fp16":
                # Mode B fix 6: the boundary dtype contract holds on the
                # snapshot side too (pages AND tail).
                _check_fp16_boundary(
                    names, copies, layer_index=self._layout.layer_index,
                    exc=CacheLayoutError,
                )
            shapes = tuple(tuple(int(x) for x in a.shape) for a in copies)
            dtypes = tuple(str(a.dtype) for a in copies)
            return PagedLayerSnapshot(
                layer_index=self._layout.layer_index,
                storage=self._layout.storage,
                offset=self._offset,
                tail_valid=self._tail_valid,
                page_count=len(self._pages),
                arrays=copies,
                names=names,
                shapes=shapes,
                dtypes=dtypes,
            )

    def restore(self, snapshot: PagedLayerSnapshot) -> None:
        """Install snapshot state, deep-copying again (spec §10 step 5).

        The snapshot stays untouched and reusable for other branches.
        Shape/dtype/structure mismatches raise ``CacheLayoutError``
        before any live state is replaced.
        """
        if not isinstance(snapshot, PagedLayerSnapshot):
            raise CacheError("restore expects a PagedLayerSnapshot")
        if snapshot.layer_index != self._layout.layer_index:
            raise CacheError(
                f"layer mismatch: snapshot {snapshot.layer_index} vs cache "
                f"{self._layout.layer_index}"
            )
        if snapshot.storage != self._layout.storage:
            raise CacheError(
                f"layer {self._layout.layer_index}: storage mismatch "
                f"{snapshot.storage} vs {self._layout.storage}"
            )
        with self._lock:
            # Validate everything BEFORE touching live state.
            arrays = tuple(_deep_copy_eval(a) for a in snapshot.arrays)
            for a, shape, dtype in zip(arrays, snapshot.shapes, snapshot.dtypes):
                if tuple(int(x) for x in a.shape) != shape or str(a.dtype) != dtype:
                    raise CacheError(
                        f"layer {self._layout.layer_index}: snapshot tensor "
                        f"shape/dtype mismatch ({a.shape}/{a.dtype} vs "
                        f"{shape}/{dtype})"
                    )
            if self._layout.storage == "fp16":
                # Mode B fix 6: a restored fp16 layer must carry float16
                # boundary K/V (pages AND tail) — never the model dtype.
                _check_fp16_boundary(
                    snapshot.names, arrays,
                    layer_index=self._layout.layer_index, exc=CacheError,
                )
            # Rebuild structure from the flat copy list.
            self._install_flat(arrays, snapshot.names)
            self._offset = snapshot.offset
            self._tail_valid = snapshot.tail_valid
            self._refresh_tail_mask()

    def _install_flat(self, arrays: Sequence[mx.array], names: Sequence[str]) -> None:
        """Rebuild pages + tail from named flat arrays."""
        pages: list[PageRef] = []
        tail_k: mx.array | None = None
        tail_v: mx.array | None = None
        tail_mask: mx.array | None = None
        i = 0
        li = self._layout.layer_index
        while i < len(names):
            name = names[i]
            if name.startswith(f"layer{li}_page"):
                p = int(name.split("_")[1].removeprefix("page"))
                if self._layout.storage == "k8v4":
                    pages.append(
                        PageRef(
                            storage="k8v4",
                            valid_tokens=self._page_size,
                            k_packed=arrays[i],
                            k_scales=arrays[i + 1],
                            k_biases=arrays[i + 2],
                            v_packed=arrays[i + 3],
                            v_scales=arrays[i + 4],
                            v_biases=arrays[i + 5],
                        )
                    )
                    i += 6
                else:
                    pages.append(
                        PageRef(
                            storage="fp16",
                            valid_tokens=self._page_size,
                            k=arrays[i],
                            v=arrays[i + 1],
                        )
                    )
                    i += 2
            elif name == f"layer{li}_tail_k":
                tail_k = arrays[i]
                i += 1
            elif name == f"layer{li}_tail_v":
                tail_v = arrays[i]
                i += 1
            elif name == f"layer{li}_tail_mask":
                tail_mask = arrays[i]
                i += 1
            else:
                raise CacheError(f"unexpected snapshot tensor name {name!r}")
        self._pages = pages
        self._tail_k = tail_k
        self._tail_v = tail_v
        if tail_mask is not None:
            self._tail_mask = tail_mask

    def reset(self) -> None:
        """Drop all state (between sequences); arrays are released."""
        with self._lock:
            self._pages = []
            self._tail_k = None
            self._tail_v = None
            self._tail_valid = 0
            self._tail_mask = None
            self._offset = 0


# ---------------------------------------------------------------------------
# BrimDeltaNetCache
# ---------------------------------------------------------------------------


class BrimDeltaNetCache:
    """FP32 recurrent state + model-native conv state (spec §7.2).

    Drop-in for the pinned ``ArraysCache`` protocol used by
    ``GatedDeltaNet.__call__``: index 0 = conv state, index 1 =
    recurrent state, ``advance(N)`` called once per forward,
    ``lengths``/``left_padding`` are always None (unmasked BS=1), and
    ``make_mask(N)`` satisfies the one-argument ``create_ssm_mask``
    call by returning None.

    Clarification 1 (baked in): pinned ``qwen3_5.GatedDeltaNet.__call__
    ``calls ``cache.advance(S)`` exactly once per forward on unmasked
    BS=1, so ``offset`` moves O -> O+N exactly once; drift is caught by
    :func:`validate_cache_offsets`.
    """

    # ArraysCache protocol attributes the model reads directly.
    lengths = None
    left_padding = None

    def __init__(self, layout: DeltaNetLayout) -> None:
        for name, value in (
            ("num_value_heads", layout.num_value_heads),
            ("head_dim_k", layout.head_dim_k),
            ("head_dim_v", layout.head_dim_v),
            ("conv_dim", layout.conv_dim),
            ("conv_kernel_size", layout.conv_kernel_size),
        ):
            if value < 1:
                raise CacheLayoutError(
                    f"layer {layout.layer_index}: {name} must be >= 1"
                )
        self._layout = layout
        self._conv: mx.array | None = None  # [1, kernel-1, conv_dim]
        self._recurrent: mx.array | None = None  # [1, Hv, Dv, Dk] fp32
        self._offset = 0
        self._lock = threading.Lock()

    @property
    def layout(self) -> DeltaNetLayout:
        return self._layout

    @property
    def offset(self) -> int:
        return self._offset

    @property
    def state(self) -> tuple[object, ...]:
        """Live references (never a snapshot)."""
        return (self._conv, self._recurrent)

    def empty(self) -> bool:
        return self._conv is None and self._recurrent is None

    def __getitem__(self, index: int) -> mx.array | None:
        if index == 0:
            return self._conv
        if index == 1:
            return self._recurrent
        raise CacheError(
            f"layer {self._layout.layer_index}: DeltaNet cache has exactly "
            "2 slots (0=conv, 1=recurrent)"
        )

    def __setitem__(self, index: int, value: mx.array | None) -> None:
        with self._lock:
            if index == 0:
                if value is not None and value.ndim == 3:
                    expected = (
                        1,
                        self._layout.conv_kernel_size - 1,
                        self._layout.conv_dim,
                    )
                    if tuple(int(x) for x in value.shape) != expected:
                        raise CacheLayoutError(
                            f"layer {self._layout.layer_index}: conv state "
                            f"shape {value.shape} != {expected}"
                        )
                self._conv = value
            elif index == 1:
                if value is None:
                    self._recurrent = None
                    return
                if value.dtype != mx.float32:
                    # Loud, never downcast (spec §7.2 / edge case 6).
                    raise CacheLayoutError(
                        f"layer {self._layout.layer_index}: recurrent state "
                        f"dtype {value.dtype} is not float32; refusing to "
                        "store (never silently downcast or accepted)"
                    )
                expected = (
                    1,
                    self._layout.num_value_heads,
                    self._layout.head_dim_v,
                    self._layout.head_dim_k,
                )
                if value.ndim != 4 or tuple(
                    int(x) for x in value.shape
                ) != expected:
                    raise CacheLayoutError(
                        f"layer {self._layout.layer_index}: recurrent state "
                        f"shape {value.shape} != {expected}"
                    )
                self._recurrent = value
            else:
                raise CacheError(
                    f"layer {self._layout.layer_index}: DeltaNet cache has "
                    "exactly 2 slots (0=conv, 1=recurrent)"
                )

    def advance(self, N: int) -> None:
        """Validated Python-integer addition (spec §7.2).

        The model calls this exactly once per forward; no metadata
        arrays are touched here.
        """
        if isinstance(N, bool) or not isinstance(N, int):
            raise CacheLayoutError(
                f"layer {self._layout.layer_index}: advance expects a "
                f"Python int, got {type(N).__name__}"
            )
        if N < 1:
            raise CacheLayoutError(
                f"layer {self._layout.layer_index}: advance expects N >= 1, "
                f"got {N}"
            )
        with self._lock:
            self._offset += N

    def make_mask(self, N: int) -> None:
        """One-argument create_ssm_mask call; unmasked BS=1 -> None."""
        return None

    def nbytes(self) -> int:
        """Actual buffer bytes: recurrent fp32 + conv native dtype."""
        total = 0
        if self._recurrent is not None:
            total += _arr_nbytes(self._recurrent)
        if self._conv is not None:
            total += _arr_nbytes(self._conv)
        return total

    def state_arrays(self) -> tuple[mx.array, ...]:
        out = []
        if self._conv is not None:
            out.append(self._conv)
        if self._recurrent is not None:
            out.append(self._recurrent)
        return tuple(out)

    def named_state_arrays(self) -> tuple[tuple[str, mx.array], ...]:
        li = self._layout.layer_index
        out = []
        if self._conv is not None:
            out.append((f"layer{li}_conv", self._conv))
        if self._recurrent is not None:
            out.append((f"layer{li}_recurrent", self._recurrent))
        return tuple(out)

    def snapshot(self) -> DeltaNetLayerSnapshot:
        with self._lock:
            conv = _deep_copy_eval(self._conv) if self._conv is not None else None
            rec = (
                _deep_copy_eval(self._recurrent)
                if self._recurrent is not None
                else None
            )
            return DeltaNetLayerSnapshot(
                layer_index=self._layout.layer_index,
                offset=self._offset,
                conv=conv,
                recurrent=rec,
                conv_shape=tuple(int(x) for x in conv.shape) if conv is not None else None,
                recurrent_shape=(
                    tuple(int(x) for x in rec.shape) if rec is not None else None
                ),
            )

    def restore(self, snapshot: DeltaNetLayerSnapshot) -> None:
        if not isinstance(snapshot, DeltaNetLayerSnapshot):
            raise CacheError("restore expects a DeltaNetLayerSnapshot")
        if snapshot.layer_index != self._layout.layer_index:
            raise CacheError(
                f"layer mismatch: snapshot {snapshot.layer_index} vs cache "
                f"{self._layout.layer_index}"
            )
        with self._lock:
            conv = (
                _deep_copy_eval(snapshot.conv) if snapshot.conv is not None else None
            )
            rec = (
                _deep_copy_eval(snapshot.recurrent)
                if snapshot.recurrent is not None
                else None
            )
            if conv is not None and snapshot.conv_shape is not None:
                if tuple(int(x) for x in conv.shape) != snapshot.conv_shape:
                    raise CacheError("conv snapshot shape mismatch")
            if rec is not None and snapshot.recurrent_shape is not None:
                if tuple(int(x) for x in rec.shape) != snapshot.recurrent_shape:
                    raise CacheError("recurrent snapshot shape mismatch")
                if rec.dtype != mx.float32:
                    raise CacheLayoutError(
                        "restored recurrent state is not float32; refusing"
                    )
            self._conv = conv
            self._recurrent = rec
            self._offset = snapshot.offset

    def reset(self) -> None:
        with self._lock:
            self._conv = None
            self._recurrent = None
            self._offset = 0


# ---------------------------------------------------------------------------
# Whole-sequence helpers (spec §7.3)
# ---------------------------------------------------------------------------

AnyBrimCache = BrimPagedKVCache | BrimDeltaNetCache


def validate_cache_offsets(caches: Sequence[AnyBrimCache]) -> int:
    """All layers must sit at the sequence's logical token count.

    Clarification 1 assertion: after a forward of N tokens, every
    layer's offset moved O -> O+N exactly once. A 0x or double
    ``advance()`` shows up here as inter-layer drift and fails loudly
    (dimensions/offsets only, never token contents).
    """
    if not caches:
        raise EngineStateError("no caches to validate")
    offsets = [c.offset for c in caches]
    first = offsets[0]
    for cache, off in zip(caches, offsets):
        if off != first:
            raise EngineStateError(
                f"cache offset drift: layer {c.layout.layer_index} at "
                f"{off} vs layer {caches[0].layout.layer_index} at {first} "
                "(expected exactly one advance(N) per layer per forward)"
            )
    return first


def cache_state_arrays(caches: Sequence[AnyBrimCache]) -> tuple[mx.array, ...]:
    """Every persistent array across all layers (spec §11 async_eval)."""
    out: list[mx.array] = []
    for cache in caches:
        out.extend(cache.state_arrays())
    return tuple(out)


def cache_nbytes(caches: Sequence[AnyBrimCache]) -> Mapping[str, int]:
    """Per-pool live bytes reconciling with the caches' own reports."""
    attention = 0
    deltanet = 0
    conv = 0
    page_metadata = 0
    for cache in caches:
        if isinstance(cache, BrimPagedKVCache):
            attention += cache.nbytes()
            page_metadata += (
                cache.pages_full + (1 if cache.tail_tokens > 0 else 0)
            ) * PAGE_METADATA_BYTES_PER_PAGE
        else:
            if cache._recurrent is not None:
                deltanet += _arr_nbytes(cache._recurrent)
            if cache._conv is not None:
                conv += _arr_nbytes(cache._conv)
    return {
        "attention": attention,
        "deltanet": deltanet,
        "conv": conv,
        "page_metadata": page_metadata,
    }


# ---------------------------------------------------------------------------
# Internal byte helpers
# ---------------------------------------------------------------------------


def _arr_nbytes(arr: mx.array) -> int:
    nbytes = getattr(arr, "nbytes", None)
    if isinstance(nbytes, int) and nbytes > 0:
        return nbytes
    size = 1
    for dim in arr.shape:
        size *= int(dim)
    return size * arr.itemsize


def _ref_arrays(ref: PageRef) -> list[mx.array]:
    if ref.storage == "k8v4":
        return [
            ref.k_packed,
            ref.k_scales,
            ref.k_biases,
            ref.v_packed,
            ref.v_scales,
            ref.v_biases,
        ]  # type: ignore[return-value]
    return [ref.k, ref.v]  # type: ignore[return-value]


def _ref_names(ref: PageRef) -> list[str]:
    if ref.storage == "k8v4":
        return ["k_packed", "k_scales", "k_biases",
                "v_packed", "v_scales", "v_biases"]
    return ["k", "v"]


def _ref_nbytes(ref: PageRef) -> int:
    return sum(_arr_nbytes(a) for a in _ref_arrays(ref))


def _check_fp16_boundary(
    names: Sequence[str],
    arrays: Sequence[mx.array],
    *,
    layer_index: int,
    exc: type[BaseException],
) -> None:
    """Mode B fix 6: every FP16 page/tail K/V array must be float16.

    Boundary arrays are exactly the snapshot names ending in ``_k`` or
    ``_v`` (``layer{i}_page{p}_k``, ``layer{i}_tail_v``, ...); packed
    k8v4 names end in ``_k_packed`` & co. and never match.
    """
    for name, arr in zip(names, arrays):
        if (name.endswith("_k") or name.endswith("_v")) and (
            arr.dtype != mx.float16
        ):
            raise exc(
                f"layer {layer_index}: fp16 boundary array {name!r} has "
                f"dtype {arr.dtype}, expected float16"
            )
