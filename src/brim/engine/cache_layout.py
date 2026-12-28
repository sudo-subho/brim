"""Pure-Python layout derivation and page planning for M1a (spec §6).

ZERO ``mlx``/``mlx_lm`` imports.

Mirrors the pinned ``mlx_lm v0.32.2`` ``qwen3_5.ModelArgs.from_dict``
flattening: a raw config may be flat or nest the text model under
``text_config``; both forms are normalized here before any field is
read. All layer counts and dimensions are derived from the config —
64 layers / 48 recurrent / 16 attention layers are never assumed.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, replace
from typing import Mapping

from brim.engine.cache_types import (
    AttentionLayout,
    CacheCapacityError,
    CacheLayoutError,
    DeltaNetLayout,
    ModelCacheLayout,
)

__all__ = [
    "PageAddress",
    "SUPPORTED_QUANT_GROUP_SIZES",
    "append_plan",
    "attention_layer_indices",
    "derive_model_layout",
    "layout_digest",
    "locate_token",
    "validate_layout",
    "with_group_size",
]

# Bumped when any persisted cache-format field changes meaning.
CACHE_FORMAT_VERSION = 1

_SUPPORTED_MODEL_TYPE = "qwen3_5"

# The only quantization group sizes the pinned ``mlx 0.33.0``
# ``mx.quantize`` accepts on Metal. Pure-Python constant: the startup
# config check and the MLX load seam enforce it so an invalid value
# fails fast instead of crashing at the first page freeze. The layout
# geometry itself (with_group_size / validate_layout) stays
# group-agnostic: the memory-ledger byte math is a pure function of
# the group size and must work for any value.
SUPPORTED_QUANT_GROUP_SIZES = (32, 64, 128)

# Bytes per element of quantization scales/biases. The pinned
# mx.quantize returns scales/biases in the input dtype; Qwen3.8-27B-4bit
# activations are bf16 (2 bytes). Pure-Python constant: the MLX side
# asserts the real dtype at load time.
SCALE_BIAS_DTYPE_BYTES = 2

_DTYPE_BYTES = {
    "bfloat16": 2,
    "float16": 2,
    "float32": 4,
    "float64": 8,
}


def _flatten_text_config(config: Mapping[str, object]) -> dict[str, object]:
    """Flatten ``text_config`` nesting exactly like upstream ``from_dict``.

    Upstream ``ModelArgs`` keeps ``model_type`` at the top level and may
    nest every text-model field under ``text_config``; both shapes are
    accepted and merged. The TOP-LEVEL ``model_type`` always wins over
    the nested one: real ``Qwen3_5ForConditionalGeneration``
    checkpoints carry a top-level ``"qwen3_5"`` beside a nested
    ``text_config.model_type == "qwen3_5_text"`` (Stage B fix 1).
    Other text fields come from the nested dict when present.
    """
    if not isinstance(config, Mapping):
        raise CacheLayoutError("model config must be a mapping")
    text = config.get("text_config")
    if isinstance(text, Mapping):
        flat: dict[str, object] = dict(text)
        # Non-text top-level keys (model_type, torch_dtype, dtype, ...)
        # merge in; model_type OVERWRITES the nested text_config value.
        for key, value in config.items():
            if key == "text_config":
                continue
            if key == "model_type" or key not in flat:
                flat[key] = value
        return flat
    return dict(config)


def _require_int(flat: Mapping[str, object], key: str) -> int:
    if key not in flat:
        raise CacheLayoutError(
            f"missing hybrid-layer layout field {key!r} in model config"
        )
    value = flat[key]
    if isinstance(value, bool) or not isinstance(value, int):
        raise CacheLayoutError(
            f"model config field {key!r} must be an integer, got {value!r}"
        )
    return value


def attention_layer_indices(config: Mapping[str, object]) -> tuple[int, ...]:
    """Full-attention layer indices from the model's actual hybrid pattern.

    Upstream ``DecoderLayer.is_linear = (layer_idx + 1) % interval != 0``,
    so attention layers are exactly the indices where
    ``(idx + 1) % full_attention_interval == 0``.
    """
    flat = _flatten_text_config(config)
    model_type = flat.get("model_type")
    if model_type != _SUPPORTED_MODEL_TYPE:
        raise CacheLayoutError(
            "unsupported model_type "
            f"{model_type!r}: M1a targets {_SUPPORTED_MODEL_TYPE!r} only"
        )
    num_layers = _require_int(flat, "num_hidden_layers")
    interval = flat.get("full_attention_interval")
    if isinstance(interval, bool) or not isinstance(interval, int) or interval < 1:
        raise CacheLayoutError(
            "missing or invalid full_attention_interval in model config"
        )
    if num_layers < 1:
        raise CacheLayoutError(f"num_hidden_layers must be >= 1, got {num_layers}")
    return tuple(
        idx for idx in range(num_layers) if (idx + 1) % interval == 0
    )


def derive_model_layout(
    config: Mapping[str, object],
    *,
    model_id: str,
    resolved_revision: str,
) -> ModelCacheLayout:
    """Derive the full cache layout from the local model config (spec §6).

    Nothing is hardcoded: layer counts, head counts, head dimensions, the
    hybrid attention interval, conv dimensions, vocab size, and the
    logits dtype all come from ``config``. The first and last
    full-attention layers get ``"fp16"`` storage; every other attention
    layer gets ``"k8v4"``. Attention layouts carry ``group_size=0``
    until :func:`with_group_size` binds the configured value.
    """
    if not model_id:
        raise CacheLayoutError("model_id must be a non-empty string")
    if not resolved_revision:
        raise CacheLayoutError(
            "resolved_revision must be a non-empty string: the full local "
            "revision is recorded at load time"
        )
    flat = _flatten_text_config(config)
    model_type = flat.get("model_type")
    if model_type != _SUPPORTED_MODEL_TYPE:
        raise CacheLayoutError(
            "unsupported model_type "
            f"{model_type!r}: M1a targets {_SUPPORTED_MODEL_TYPE!r} only"
        )

    num_hidden_layers = _require_int(flat, "num_hidden_layers")
    num_attention_heads = _require_int(flat, "num_attention_heads")
    num_kv_heads = _require_int(flat, "num_key_value_heads")
    hidden_size = _require_int(flat, "hidden_size")
    head_dim = flat.get("head_dim")
    if isinstance(head_dim, bool) or not isinstance(head_dim, int) or head_dim < 1:
        # Upstream TextModelArgs: head_dim defaults to hidden_size // heads.
        head_dim = hidden_size // num_attention_heads
    if head_dim < 1:
        raise CacheLayoutError(f"derived head_dim must be >= 1, got {head_dim}")

    # Gated DeltaNet (linear) dimensions.
    linear_num_value_heads = _require_int(flat, "linear_num_value_heads")
    linear_num_key_heads = _require_int(flat, "linear_num_key_heads")
    linear_key_head_dim = _require_int(flat, "linear_key_head_dim")
    linear_value_head_dim = _require_int(flat, "linear_value_head_dim")
    linear_conv_kernel_dim = _require_int(flat, "linear_conv_kernel_dim")
    interval = flat.get("full_attention_interval")
    if isinstance(interval, bool) or not isinstance(interval, int) or interval < 1:
        raise CacheLayoutError(
            "missing or invalid full_attention_interval in model config"
        )

    # Upstream conv_dim = key_dim * 2 + value_dim (keys are gated, hence
    # the factor 2; values enter once).
    key_dim = linear_key_head_dim * linear_num_key_heads
    value_dim = linear_value_head_dim * linear_num_value_heads
    conv_dim = key_dim * 2 + value_dim

    vocab_size = _require_int(flat, "vocab_size")
    # Stage B fix 1: Transformers v5 configs use "dtype" ("bfloat16")
    # with no "torch_dtype"; read either key.
    torch_dtype = flat.get("torch_dtype") or flat.get("dtype")
    dtype_name = torch_dtype if isinstance(torch_dtype, str) else "bfloat16"
    logits_dtype_bytes = _DTYPE_BYTES.get(dtype_name)
    if logits_dtype_bytes is None:
        raise CacheLayoutError(
            f"unsupported logits dtype {dtype_name!r} in model config"
        )

    attn_indices = attention_layer_indices(config)
    if not attn_indices:
        raise CacheLayoutError(
            "model config yields no full-attention layers: hybrid layout "
            "information is missing or degenerate"
        )
    # First and last attention layers are FP16 (spec §6: a single
    # attention layer is both first and last, hence FP16).
    first, last = attn_indices[0], attn_indices[-1]
    attention_layers = tuple(
        AttentionLayout(
            layer_index=idx,
            storage="fp16" if idx in (first, last) else "k8v4",
            num_query_heads=num_attention_heads,
            num_kv_heads=num_kv_heads,
            head_dim_k=head_dim,
            head_dim_v=head_dim,
        )
        for idx in attn_indices
    )

    # Every non-attention layer is a Gated DeltaNet layer.
    deltanet_layers = tuple(
        DeltaNetLayout(
            layer_index=idx,
            num_value_heads=linear_num_value_heads,
            head_dim_k=linear_key_head_dim,
            head_dim_v=linear_value_head_dim,
            conv_dim=conv_dim,
            conv_kernel_size=linear_conv_kernel_dim,
            conv_dtype_bytes=logits_dtype_bytes,
        )
        for idx in range(num_hidden_layers)
        if idx not in attn_indices
    )
    if not deltanet_layers:
        raise CacheLayoutError(
            "model config yields no recurrent layers: hybrid layout "
            "information is missing or degenerate"
        )

    return ModelCacheLayout(
        model_id=model_id,
        model_revision=resolved_revision,
        model_type=str(model_type),
        attention_layers=attention_layers,
        deltanet_layers=deltanet_layers,
        vocab_size=vocab_size,
        logits_dtype_bytes=logits_dtype_bytes,
    )


def with_group_size(
    layout: ModelCacheLayout, group_size: int
) -> ModelCacheLayout:
    """Bind the configured quantization group size into attention layouts."""
    if group_size < 1:
        raise CacheLayoutError(f"group_size must be >= 1, got {group_size}")
    return replace(
        layout,
        attention_layers=tuple(
            replace(layer, group_size=group_size)
            for layer in layout.attention_layers
        ),
    )


def validate_layout(layout: ModelCacheLayout, *, group_size: int) -> None:
    """Reject layouts the quantizer/page machinery cannot serve (spec §6).

    Head dimensions are never silently padded: a ``k8v4`` layer whose
    head_dim is not divisible by the group size fails loudly, as does a
    non-positive dimension or a head mapping that is not exact GQA.
    """
    if group_size < 1:
        raise CacheLayoutError(f"group_size must be >= 1, got {group_size}")
    if layout.model_type != _SUPPORTED_MODEL_TYPE:
        raise CacheLayoutError(
            f"unsupported model_type {layout.model_type!r}: "
            f"M1a targets {_SUPPORTED_MODEL_TYPE!r} only"
        )
    if layout.vocab_size < 1:
        raise CacheLayoutError(f"vocab_size must be >= 1, got {layout.vocab_size}")
    if layout.logits_dtype_bytes < 1:
        raise CacheLayoutError("logits_dtype_bytes must be >= 1")
    if not layout.attention_layers or not layout.deltanet_layers:
        raise CacheLayoutError(
            "layout must contain both attention and recurrent layers"
        )
    seen_attn: set[int] = set()
    for layer in layout.attention_layers:
        if layer.layer_index in seen_attn:
            raise CacheLayoutError(
                f"duplicate attention layer_index {layer.layer_index}"
            )
        seen_attn.add(layer.layer_index)
        if layer.storage not in ("k8v4", "fp16"):
            raise CacheLayoutError(
                f"layer {layer.layer_index}: unknown storage {layer.storage!r}"
            )
        for name, value in (
            ("num_query_heads", layer.num_query_heads),
            ("num_kv_heads", layer.num_kv_heads),
            ("head_dim_k", layer.head_dim_k),
            ("head_dim_v", layer.head_dim_v),
        ):
            if value < 1:
                raise CacheLayoutError(
                    f"layer {layer.layer_index}: {name} must be >= 1, got {value}"
                )
        if layer.num_query_heads % layer.num_kv_heads != 0:
            raise CacheLayoutError(
                f"layer {layer.layer_index}: num_query_heads "
                f"{layer.num_query_heads} not divisible by num_kv_heads "
                f"{layer.num_kv_heads} (exact GQA required)"
            )
        if layer.storage == "k8v4":
            if layer.group_size not in (0, group_size):
                raise CacheLayoutError(
                    f"layer {layer.layer_index}: group_size {layer.group_size} "
                    f"does not match configured {group_size}"
                )
            for name, dim in (
                ("head_dim_k", layer.head_dim_k),
                ("head_dim_v", layer.head_dim_v),
            ):
                if dim % group_size != 0:
                    raise CacheLayoutError(
                        f"layer {layer.layer_index}: k8v4 {name} {dim} is not "
                        f"divisible by group size {group_size}; head "
                        "dimensions are never silently padded"
                    )
    indices = sorted(
        [l.layer_index for l in layout.attention_layers]
        + [l.layer_index for l in layout.deltanet_layers]
    )
    if indices != list(range(len(indices))):
        raise CacheLayoutError(
            "layer indices must cover 0..num_layers-1 exactly once"
        )
    for layer in layout.deltanet_layers:
        for name, value in (
            ("num_value_heads", layer.num_value_heads),
            ("head_dim_k", layer.head_dim_k),
            ("head_dim_v", layer.head_dim_v),
            ("conv_dim", layer.conv_dim),
            ("conv_kernel_size", layer.conv_kernel_size),
            ("conv_dtype_bytes", layer.conv_dtype_bytes),
        ):
            if value < 1:
                raise CacheLayoutError(
                    f"layer {layer.layer_index}: {name} must be >= 1, got {value}"
                )


def _canonical_layout_obj(layout: ModelCacheLayout) -> dict[str, object]:
    """Canonical, bit-stable JSON object covering every layout field."""
    obj = asdict(layout)
    # Tuples serialize as lists in asdict; normalize ordering explicitly.
    obj["attention_layers"] = [
        {k: v for k, v in asdict(layer).items()}
        for layer in layout.attention_layers
    ]
    obj["deltanet_layers"] = [
        {k: v for k, v in asdict(layer).items()}
        for layer in layout.deltanet_layers
    ]
    obj["cache_format_version"] = CACHE_FORMAT_VERSION
    return obj


def layout_digest(layout: ModelCacheLayout) -> str:
    """SHA-256 over canonical JSON of every layout field + format version.

    A positive group size is required so the digest reflects the exact
    quantization geometry the caches will use.
    """
    for layer in layout.attention_layers:
        if layer.group_size < 1:
            raise CacheLayoutError(
                f"layer {layer.layer_index}: layout_digest requires a "
                "positive group_size (bind it with with_group_size first)"
            )
    canonical = json.dumps(
        _canonical_layout_obj(layout),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


# -- page addressing (spec §6) -------------------------------------------


@dataclass(frozen=True)
class PageAddress:
    """Physical location of one logical token slot inside the pages."""

    page_index: int
    token_offset: int


def locate_token(logical_index: int, *, page_size: int) -> PageAddress:
    """Map a logical token index to (page_index, token_offset)."""
    if page_size < 1:
        raise CacheLayoutError(f"page_size must be >= 1, got {page_size}")
    if logical_index < 0:
        raise CacheLayoutError(
            f"logical_index must be >= 0, got {logical_index}"
        )
    return PageAddress(
        page_index=logical_index // page_size,
        token_offset=logical_index % page_size,
    )


def append_plan(
    offset: int,
    new_tokens: int,
    *,
    page_size: int,
    max_tokens: int,
) -> tuple[PageAddress, ...]:
    """Plan the physical placement of ``new_tokens`` appended at ``offset``.

    Pure validation before any MLX allocation (spec §6): negative
    inputs and capacity overflow raise ``CacheCapacityError``. Returns
    one ``PageAddress`` per new token, in logical order.
    """
    if page_size < 1:
        raise CacheLayoutError(f"page_size must be >= 1, got {page_size}")
    if max_tokens < 1:
        raise CacheLayoutError(f"max_tokens must be >= 1, got {max_tokens}")
    if new_tokens < 0:
        raise CacheCapacityError(
            f"new_tokens must be >= 0, got {new_tokens}"
        )
    if offset < 0:
        raise CacheCapacityError(f"offset must be >= 0, got {offset}")
    if offset > max_tokens:
        raise CacheCapacityError(
            f"offset {offset} exceeds max_tokens {max_tokens}"
        )
    if offset + new_tokens > max_tokens:
        raise CacheCapacityError(
            f"append of {new_tokens} tokens at offset {offset} exceeds "
            f"max_tokens {max_tokens}"
        )
    return tuple(
        PageAddress(
            page_index=(offset + i) // page_size,
            token_offset=(offset + i) % page_size,
        )
        for i in range(new_tokens)
    )
