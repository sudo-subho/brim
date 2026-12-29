"""M1a Qwen3.8 adapter: instance-level attention seam wrap (spec §8).

One of the ONLY four modules permitted to import ``mlx``/``mlx_lm``
(spec §4). This module imports ``mlx.core``/``mlx.nn`` only; the model
instance it wraps was loaded upstream by ``mlx_lm.load`` in
``MlxBackend`` — no upstream model files are copied or re-implemented
here, and no global monkey-patching happens: the wrapper is assigned
onto the loaded model instance's ``layer.self_attn`` attributes only.

Seam 2 (Architecture v1.1 §1): this adapter owns the model instance
wrap, dynamic layout derivation, and cache construction.

The attention wrapper preserves the upstream projection/norm/RoPE
order of pinned ``mlx-lm`` v0.32.2 ``Qwen3NextAttention.__call__``
verbatim and replaces exactly two operations:

- ``cache.update_and_fetch(keys, values)`` → the BrimPagedKVCache
  paged append (upstream expects the returned tuple; the paged path
  consumes the returned :class:`PagedKVView` instead);
- ``scaled_dot_product_attention`` → ``paged_attention`` (or the
  memory-intensive reference path for differential testing).

Subtle assumptions recorded for Mode B review:

1. The wrapper delegates every parameter (q/k/v/o projections,
   q_norm/k_norm, rope, scale) to the original loaded module, so
   weights are never copied or re-initialized. The wrapper IS an
   ``nn.Module`` whose child is the original module, so
   ``model.parameters()`` remains complete.
2. ``DecoderLayer.__call__`` invokes ``self.self_attn(x, mask, cache)``
   positionally (pinned source), so the wrapper signature is
   positional-first.
3. ``create_attention_mask``/``create_ssm_mask`` call
   ``cache.make_mask`` before the layer loop (pre-append offsets) and
   short-circuit on cache truthiness; the Brim caches are always
   truthy and define no ``__len__``/``__bool__``.
4. RoPE uses ``offset=cache.offset`` read BEFORE the append, matching
   upstream; partial rotary factor and rope theta stay the loaded
   module's own.
5. A cacheless call (``cache=None``) delegates to the original module
   untouched; the engine never issues one, but the seam stays minimal.
6. ``head_dim`` is read from the loaded module and cross-checked
   against the derived layout at wrap time — config drift fails loudly
   before the first forward.
"""

from __future__ import annotations

from typing import Any, Literal, Mapping, Sequence

import mlx.core as mx
import mlx.nn as nn

from brim.backends.mlx_cache import (
    BrimDeltaNetCache,
    BrimPagedKVCache,
    paged_attention_reference,
)
from brim.engine.cache_layout import (
    SUPPORTED_QUANT_GROUP_SIZES,
    derive_model_layout,
    layout_digest,
    validate_layout,
    with_group_size,
)
from brim.engine.cache_types import (
    AttentionLayout,
    CacheLayoutError,
    ModelCacheLayout,
)

__all__ = ["BrimQwenAdapter"]


def _resolve_layers(model: Any) -> list[Any]:
    """Locate the decoder layer list on a loaded qwen3_5 model."""
    for path in ("language_model.layers", "layers"):
        obj: Any = model
        found = True
        for part in path.split("."):
            candidate = getattr(obj, part, None)
            if candidate is None:
                found = False
                break
            obj = candidate
        if found and isinstance(obj, (list, tuple)) and len(obj) > 0:
            return list(obj)
    raise CacheLayoutError(
        "could not locate the decoder layer list on the loaded model "
        "(expected a qwen3_5-style instance)"
    )


class _BrimAttentionWrapper(nn.Module):
    """Instance wrap of one ``Qwen3NextAttention`` (spec §8).

    The original module stays the sole owner of its parameters; this
    wrapper only re-routes the cache-read + attention computation.
    """

    def __init__(
        self,
        attention: nn.Module,
        layout: AttentionLayout,
        *,
        kv_attention_path: Literal["paged", "reference"],
    ) -> None:
        super().__init__()
        self.attention = attention  # child module: parameters preserved
        self._layout = layout
        self._path = kv_attention_path
        # Cross-check the loaded module against the derived layout so
        # config drift fails at wrap time, not mid-generation.
        checks = (
            ("num_attention_heads", layout.num_query_heads),
            ("num_key_value_heads", layout.num_kv_heads),
            ("head_dim", layout.head_dim_k),
        )
        for attr, expected in checks:
            actual = getattr(attention, attr, None)
            if not isinstance(actual, int) or actual != expected:
                raise CacheLayoutError(
                    f"layer {layout.layer_index}: loaded module {attr} "
                    f"{actual!r} does not match derived layout {expected}"
                )
        if layout.head_dim_k != layout.head_dim_v:
            # Qwen3NextAttention uses one head_dim for K/V; a divergent
            # derived layout is a derivation bug.
            raise CacheLayoutError(
                f"layer {layout.layer_index}: derived head_dim_k "
                f"{layout.head_dim_k} != head_dim_v {layout.head_dim_v}"
            )

    def __getattr__(self, name: str) -> Any:
        """Recursion-safe delegation (Stage B fix 2).

        Pinned mlx 0.33.0 ``nn.Module`` subclasses ``dict``: child modules
        live as dict entries and ``Module.__setattr__`` probes
        ``hasattr(self, key)`` BEFORE first storing a dict-valued
        attribute. That probe fires this ``__getattr__`` with
        ``name == "attention"`` while the attribute is not yet stored —
        the naive ``getattr(self.attention, name)`` fallback then recursed
        infinitely (RecursionError at wrapper construction on real MLX).

        Rules that make this safe:

        - never re-enter attribute lookup on ``self`` from inside
          ``__getattr__`` (the delegate is resolved via a plain dict
          read, not ``getattr``/``__getattribute__``);
        - never delegate dunder/internal names (breaks copy/pickle/ipython
          introspection contracts and can recurse via proxied protocols);
        - if the delegate is not initialised, raise ``AttributeError``
          — not RecursionError and not a silent None.
        """
        if not isinstance(name, str) or name.startswith("__"):
            raise AttributeError(name)
        try:
            return super().__getattr__(name)  # dict-backed leaf lookup
        except AttributeError:
            pass
        # Plain dict reads: no re-entry into this __getattr__ (the dict
        # lookup bypasses __getattribute__ entirely).
        delegate = self.get("attention")
        if delegate is None:
            delegate = self.__dict__.get("attention")
        if delegate is None:
            raise AttributeError(
                f"_BrimAttentionWrapper has no attribute {name!r} "
                "(attention delegate not initialised)"
            )
        # Delegate everything the upstream call body needs (projections,
        # norms, rope, scale, head counts...).
        return getattr(delegate, name)

    def __call__(  # type: ignore[override]
        self,
        x: mx.array,
        mask: mx.array | None = None,
        cache: Any = None,
        **kwargs: Any,
    ) -> mx.array:
        attn = self.attention
        if cache is None or not isinstance(cache, BrimPagedKVCache):
            # Cacheless or foreign-cache calls delegate untouched.
            return attn(x, mask=mask, cache=cache, **kwargs)
        if x.ndim != 3 or x.shape[0] != 1:
            raise CacheLayoutError(
                f"layer {self._layout.layer_index}: BS=1 seam, got batch "
                f"{x.shape[0] if x.ndim == 3 else 'non-3d input'}"
            )
        # -- pinned Qwen3NextAttention.__call__ body, verbatim order --
        B, L, _ = x.shape
        q_proj_output = attn.q_proj(x)
        queries, gate = mx.split(
            q_proj_output.reshape(B, L, attn.num_attention_heads, -1), 2, axis=-1
        )
        gate = gate.reshape(B, L, -1)

        keys, values = attn.k_proj(x), attn.v_proj(x)

        queries = attn.q_norm(queries).transpose(0, 2, 1, 3)
        keys = attn.k_norm(
            keys.reshape(B, L, attn.num_key_value_heads, -1)
        ).transpose(0, 2, 1, 3)
        values = values.reshape(
            B, L, attn.num_key_value_heads, -1
        ).transpose(0, 2, 1, 3)

        # Seam: RoPE with the PRE-append offset, then paged append.
        queries = attn.rope(queries, offset=cache.offset)
        keys = attn.rope(keys, offset=cache.offset)
        view = cache.update_and_fetch(keys, values)

        # Seam: paged attention replaces scaled_dot_product_attention.
        if self._path == "reference":
            output = paged_attention_reference(
                queries,
                view,
                mask=mask,
                scale=attn.scale,
                group_size=self._layout.group_size,
            )
        else:
            output = cache.attend(queries, view, mask=mask, scale=attn.scale)

        output = output.transpose(0, 2, 1, 3).reshape(B, L, -1)
        return attn.o_proj(output * mx.sigmoid(gate))


class BrimQwenAdapter:
    """Load-time instance wrap of one loaded qwen3_5 model (spec §8).

    Owns dynamic layout derivation (nothing about layers/heads is
    hardcoded), the attention seam wraps, and cache construction in
    global layer order (the stock TextModel zips
    ``pipeline_layers`` with the cache list and indexes
    ``cache[fa_idx]``/``cache[ssm_idx]`` directly).
    """

    def __init__(
        self,
        model: nn.Module,
        *,
        raw_config: Mapping[str, Any],
        model_id: str,
        resolved_revision: str,
        group_size: int,
        kv_attention_path: Literal["paged", "reference"] = "paged",
        experimental_compile_decode: bool = False,
    ) -> None:
        if kv_attention_path not in ("paged", "reference"):
            raise CacheLayoutError(
                f"unknown kv_attention_path {kv_attention_path!r}"
            )
        # Stage B fix 2: the pinned mlx 0.33.0 mx.quantize only accepts
        # these group sizes; reject at load time (before any cache or
        # page allocation), not at the first page freeze on Metal.
        if group_size not in SUPPORTED_QUANT_GROUP_SIZES:
            raise CacheLayoutError(
                f"group_size {group_size} is not supported by the pinned "
                "mlx 0.33.0 mx.quantize: use one of "
                f"{list(SUPPORTED_QUANT_GROUP_SIZES)}"
            )
        layout = derive_model_layout(
            raw_config,
            model_id=model_id,
            resolved_revision=resolved_revision,
        )
        layout = with_group_size(layout, group_size)
        validate_layout(layout, group_size=group_size)
        self._layout: ModelCacheLayout = layout
        self._layout_digest = layout_digest(layout)
        self._model = model
        self._group_size = group_size
        self._attention_path = kv_attention_path
        self._compile_decode = experimental_compile_decode

        layers = _resolve_layers(model)
        if len(layers) != layout.num_layers:
            raise CacheLayoutError(
                f"loaded model has {len(layers)} layers but the derived "
                f"layout has {layout.num_layers}"
            )
        attention_by_index = {
            layer.layer_index: layer for layer in layout.attention_layers
        }
        wrapped: dict[int, _BrimAttentionWrapper] = {}
        for idx, layer in enumerate(layers):
            if idx not in attention_by_index:
                continue
            if getattr(layer, "is_linear", None):
                raise CacheLayoutError(
                    f"layer {idx}: derived layout says attention but the "
                    "loaded layer is linear (is_linear=True)"
                )
            original = getattr(layer, "self_attn", None)
            if original is None:
                raise CacheLayoutError(
                    f"layer {idx}: attention layer has no self_attn module"
                )
            wrapper = _BrimAttentionWrapper(
                original,
                attention_by_index[idx],
                kv_attention_path=kv_attention_path,
            )
            # Instance-level assignment only: no class is patched.
            layer.self_attn = wrapper
            wrapped[idx] = wrapper
        if len(wrapped) != len(layout.attention_layers):
            raise CacheLayoutError(
                f"wrapped {len(wrapped)} attention layers but the derived "
                f"layout has {len(layout.attention_layers)}"
            )
        self._layers = layers
        self._wrapped = wrapped

    # -- introspection -----------------------------------------------------

    @property
    def layout(self) -> ModelCacheLayout:
        return self._layout

    @property
    def layout_digest(self) -> str:
        return self._layout_digest

    @property
    def model_id(self) -> str:
        return self._layout.model_id

    @property
    def model_revision(self) -> str:
        return self._layout.model_revision

    @property
    def attention_path(self) -> str:
        return self._attention_path

    @property
    def compile_decode_enabled(self) -> bool:
        return self._compile_decode

    @property
    def vocab_size(self) -> int:
        return self._layout.vocab_size

    # -- construction / forward ----------------------------------------------

    def make_cache(
        self,
        *,
        max_tokens: int,
        page_size: int,
    ) -> list[Any]:
        """Caches in GLOBAL layer order (spec §7/§8).

        Index ``i`` of the returned list is layer ``i``'s cache: the
        stock ``Qwen3_5TextModel.__call__`` zips ``pipeline_layers``
        with this list and reads ``cache[self.fa_idx]`` /
        ``cache[self.ssm_idx]`` directly, so ordering must be the
        global layer index.
        """
        attention_by_index = {
            layer.layer_index: layer for layer in self._layout.attention_layers
        }
        deltanet_by_index = {
            layer.layer_index: layer for layer in self._layout.deltanet_layers
        }
        caches: list[Any] = []
        for idx in range(self._layout.num_layers):
            if idx in attention_by_index:
                caches.append(
                    BrimPagedKVCache(
                        attention_by_index[idx],
                        page_size=page_size,
                        max_tokens=max_tokens,
                        compile_enabled=self._compile_decode,
                    )
                )
            else:
                caches.append(BrimDeltaNetCache(deltanet_by_index[idx]))
        return caches

    def forward(
        self, tokens: mx.array, cache: Sequence[Any]
    ) -> mx.array:
        """One model forward over a 1-D token chunk; returns [1, N, vocab].

        The stock ``Qwen3_5TextModel.__call__`` builds the shared
        masks from the representative caches BEFORE the layer loop and
        passes each layer its cache positionally — our caches satisfy
        that protocol (``make_mask``, ``update_and_fetch`` on the
        attention seam, ``__getitem__``/``advance`` on the DeltaNet
        cache).
        """
        if tokens.ndim != 1 or tokens.shape[0] < 1:
            raise CacheLayoutError(
                f"forward expects a non-empty 1-D token array, got "
                f"{tokens.shape}"
            )
        inputs = tokens[None, :]
        return self._model(inputs, cache=list(cache))
