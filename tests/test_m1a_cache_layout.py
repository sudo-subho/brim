"""Tier 1 (spec §6): pure-Python layout derivation and page planning.

Everything here runs on Debian without MLX. The synthetic configs mirror
the pinned mlx_lm v0.32.2 qwen3_5 shape (flat or ``text_config``-nested)
at toy dimensions; nothing about the real model is hardcoded.
"""

from __future__ import annotations

import pytest

from brim.engine.cache_layout import (
    append_plan,
    attention_layer_indices,
    derive_model_layout,
    layout_digest,
    locate_token,
    validate_layout,
    with_group_size,
)
from brim.engine.cache_types import (
    AttentionLayout,
    CacheCapacityError,
    CacheLayoutError,
    DeltaNetLayout,
    ModelCacheLayout,
)

MODEL_ID = "Qwen/Qwen3.8-27B-4bit-Test"
REVISION = "0123456789abcdef0123456789abcdef01234567"

# Toy qwen3_5-shaped config: 8 layers, full-attention interval 3
# -> attention layers at indices where (idx+1) % 3 == 0: 2, 5.
FLAT_CONFIG = {
    "model_type": "qwen3_5",
    "num_hidden_layers": 8,
    "full_attention_interval": 3,
    "num_attention_heads": 8,
    "num_key_value_heads": 4,
    "hidden_size": 64,
    "head_dim": 16,
    "linear_num_value_heads": 6,
    "linear_num_key_heads": 3,
    "linear_key_head_dim": 16,
    "linear_value_head_dim": 16,
    "linear_conv_kernel_dim": 4,
    "vocab_size": 1000,
    "torch_dtype": "bfloat16",
}


def nested_config() -> dict:
    """The same config with text fields nested under ``text_config``."""
    text = {
        k: v for k, v in FLAT_CONFIG.items() if k not in ("model_type",)
    }
    return {"model_type": "qwen3_5", "text_config": text}


@pytest.fixture(scope="module")
def layout():
    return derive_model_layout(
        FLAT_CONFIG, model_id=MODEL_ID, resolved_revision=REVISION
    )


# -- derivation -----------------------------------------------------------


def test_attention_indices_follow_interval_pattern():
    assert attention_layer_indices(FLAT_CONFIG) == (2, 5)


def test_attention_indices_single_attention_layer():
    # 3 layers, interval 3: only idx 2 attends — first == last.
    config = {**FLAT_CONFIG, "num_hidden_layers": 3}
    assert attention_layer_indices(config) == (2,)


def test_attention_indices_reject_bad_interval():
    for interval in (0, -1, None, "3", True):
        with pytest.raises(CacheLayoutError):
            attention_layer_indices({**FLAT_CONFIG, "full_attention_interval": interval})


def test_attention_indices_reject_zero_layers():
    with pytest.raises(CacheLayoutError):
        attention_layer_indices({**FLAT_CONFIG, "num_hidden_layers": 0})


def test_derive_rejects_wrong_model_type():
    with pytest.raises(CacheLayoutError, match="model_type"):
        derive_model_layout(
            {**FLAT_CONFIG, "model_type": "qwen3"},
            model_id=MODEL_ID,
            resolved_revision=REVISION,
        )


def test_derive_rejects_missing_field():
    config = dict(FLAT_CONFIG)
    del config["linear_num_value_heads"]
    with pytest.raises(CacheLayoutError, match="linear_num_value_heads"):
        derive_model_layout(config, model_id=MODEL_ID, resolved_revision=REVISION)


def test_derive_rejects_empty_identity():
    with pytest.raises(CacheLayoutError):
        derive_model_layout(FLAT_CONFIG, model_id="", resolved_revision=REVISION)
    with pytest.raises(CacheLayoutError):
        derive_model_layout(FLAT_CONFIG, model_id=MODEL_ID, resolved_revision="")


def test_derive_flat_and_nested_configs_agree(layout):
    nested = derive_model_layout(
        nested_config(), model_id=MODEL_ID, resolved_revision=REVISION
    )
    assert nested == layout


def test_nested_conditional_generation_top_level_model_type_wins():
    """Stage B fix 1: real Qwen3_5ForConditionalGeneration config.json
    carries a top-level model_type "qwen3_5" beside a nested
    text_config.model_type "qwen3_5_text" — the top level must win
    (the pre-fix merge kept the nested value and rejected the model).
    Also: Transformers v5 "dtype" (no "torch_dtype") is read."""
    text = {
        k: v for k, v in FLAT_CONFIG.items()
        if k not in ("model_type", "torch_dtype")
    }
    text["model_type"] = "qwen3_5_text"
    cfg = {"model_type": "qwen3_5", "dtype": "bfloat16", "text_config": text}
    layout = derive_model_layout(
        cfg, model_id=MODEL_ID, resolved_revision=REVISION
    )
    assert layout.model_type == "qwen3_5"
    assert layout.logits_dtype_bytes == 2  # from top-level "dtype"
    # The nested model_type must not leak into index derivation either.
    assert attention_layer_indices(cfg) == attention_layer_indices(FLAT_CONFIG)


def test_nested_dtype_without_torch_dtype_is_read():
    """Stage B fix 1: a Transformers v5 "dtype" inside text_config
    (with no "torch_dtype" anywhere) is honored."""
    cfg = nested_config()
    del cfg["text_config"]["torch_dtype"]
    cfg["text_config"]["dtype"] = "float32"
    layout = derive_model_layout(
        cfg, model_id=MODEL_ID, resolved_revision=REVISION
    )
    assert layout.logits_dtype_bytes == 4


def test_derive_defaults_head_dim_from_hidden_size():
    config = dict(FLAT_CONFIG)
    del config["head_dim"]
    derived = derive_model_layout(
        config, model_id=MODEL_ID, resolved_revision=REVISION
    )
    # hidden_size 64 // 8 heads = 8 (upstream TextModelArgs default).
    assert derived.attention_layers[0].head_dim_k == 8
    assert derived.attention_layers[0].head_dim_v == 8


def test_derive_layout_shape(layout):
    assert layout.model_id == MODEL_ID
    assert layout.model_revision == REVISION
    assert layout.model_type == "qwen3_5"
    assert layout.num_layers == 8
    assert layout.vocab_size == 1000
    assert layout.logits_dtype_bytes == 2
    assert tuple(l.layer_index for l in layout.attention_layers) == (2, 5)
    assert tuple(l.layer_index for l in layout.deltanet_layers) == (
        0, 1, 3, 4, 6, 7,
    )


def test_first_and_last_attention_layers_are_fp16(layout):
    storages = {l.layer_index: l.storage for l in layout.attention_layers}
    assert storages == {2: "fp16", 5: "fp16"}


def test_interior_attention_layers_would_be_k8v4():
    # 11 layers, interval 3 -> attention at 2, 5, 8: first (2) and last
    # (8) are fp16, the interior layer (5) is k8v4.
    config = {**FLAT_CONFIG, "num_hidden_layers": 11}
    derived = derive_model_layout(
        config, model_id=MODEL_ID, resolved_revision=REVISION
    )
    storages = {l.layer_index: l.storage for l in derived.attention_layers}
    assert storages == {2: "fp16", 5: "k8v4", 8: "fp16"}


@pytest.fixture(scope="module")
def k8v4_layout():
    # An 11-layer variant so an interior k8v4 attention layer exists.
    config = {**FLAT_CONFIG, "num_hidden_layers": 11}
    return derive_model_layout(
        config, model_id=MODEL_ID, resolved_revision=REVISION
    )


def test_single_attention_layer_is_fp16_both_edges():
    config = {**FLAT_CONFIG, "num_hidden_layers": 3}
    derived = derive_model_layout(
        config, model_id=MODEL_ID, resolved_revision=REVISION
    )
    (layer,) = derived.attention_layers
    assert layer.storage == "fp16"


def test_deltanet_dimensions_derived(layout):
    # conv_dim = key_dim*2 + value_dim = (16*3)*2 + (16*6) = 192.
    for layer in layout.deltanet_layers:
        assert layer.num_value_heads == 6
        assert layer.head_dim_k == 16
        assert layer.head_dim_v == 16
        assert layer.conv_dim == 192
        assert layer.conv_kernel_size == 4
        assert layer.conv_dtype_bytes == 2


def test_derived_group_size_is_zero_until_bound(layout):
    assert all(l.group_size == 0 for l in layout.attention_layers)


# -- group binding and validation ----------------------------------------


def test_with_group_size_binds_every_attention_layer(layout):
    bound = with_group_size(layout, 8)
    assert all(l.group_size == 8 for l in bound.attention_layers)
    # Deltanet layers untouched; identity fields unchanged.
    assert bound.deltanet_layers == layout.deltanet_layers
    assert bound.model_id == layout.model_id
    # Original is not mutated (frozen dataclasses).
    assert all(l.group_size == 0 for l in layout.attention_layers)


def test_with_group_size_rejects_nonpositive(layout):
    for bad in (0, -1):
        with pytest.raises(CacheLayoutError):
            with_group_size(layout, bad)


def test_validate_layout_accepts_bound_layout(layout):
    bound = with_group_size(layout, 8)  # head_dim 16 % 8 == 0
    validate_layout(bound, group_size=8)


def test_validate_layout_rejects_mismatched_group(k8v4_layout):
    bound = with_group_size(k8v4_layout, 8)  # head_dim 16 % 8 == 0
    with pytest.raises(CacheLayoutError, match="group_size"):
        validate_layout(bound, group_size=4)


def test_validate_layout_rejects_indivisible_head_dim(k8v4_layout):
    bound = with_group_size(k8v4_layout, 64)  # 16 % 64 != 0
    with pytest.raises(CacheLayoutError, match="silently padded"):
        validate_layout(bound, group_size=64)


def test_validate_layout_rejects_non_exact_gqa():
    # 8 query heads over 3 kv heads is not exact GQA.
    bad = ModelCacheLayout(
        model_id=MODEL_ID,
        model_revision=REVISION,
        model_type="qwen3_5",
        attention_layers=(
            AttentionLayout(
                layer_index=0,
                storage="fp16",
                num_query_heads=8,
                num_kv_heads=3,
                head_dim_k=16,
                head_dim_v=16,
                group_size=8,
            ),
        ),
        deltanet_layers=(
            DeltaNetLayout(
                layer_index=1,
                num_value_heads=2,
                head_dim_k=8,
                head_dim_v=8,
                conv_dim=32,
                conv_kernel_size=4,
                conv_dtype_bytes=2,
            ),
        ),
        vocab_size=100,
        logits_dtype_bytes=2,
    )
    with pytest.raises(CacheLayoutError, match="divisible"):
        validate_layout(bad, group_size=8)


def test_validate_layout_rejects_layer_index_gaps():
    bad = ModelCacheLayout(
        model_id=MODEL_ID,
        model_revision=REVISION,
        model_type="qwen3_5",
        attention_layers=(
            AttentionLayout(
                layer_index=0,
                storage="fp16",
                num_query_heads=8,
                num_kv_heads=4,
                head_dim_k=16,
                head_dim_v=16,
                group_size=8,
            ),
        ),
        deltanet_layers=(
            DeltaNetLayout(
                layer_index=2,  # gap: index 1 missing
                num_value_heads=2,
                head_dim_k=8,
                head_dim_v=8,
                conv_dim=32,
                conv_kernel_size=4,
                conv_dtype_bytes=2,
            ),
        ),
        vocab_size=100,
        logits_dtype_bytes=2,
    )
    with pytest.raises(CacheLayoutError, match="cover 0"):
        validate_layout(bad, group_size=8)


# -- layout digest --------------------------------------------------------


def test_layout_digest_requires_positive_group(layout):
    with pytest.raises(CacheLayoutError, match="positive group_size"):
        layout_digest(layout)


def test_layout_digest_is_stable(layout):
    bound = with_group_size(layout, 8)
    assert layout_digest(bound) == layout_digest(bound)


def test_layout_digest_sensitivity(layout):
    bound = with_group_size(layout, 8)
    other_group = layout_digest(with_group_size(layout, 4))
    assert other_group != layout_digest(bound)
    # A different revision is a different cache identity.
    other_revision = derive_model_layout(
        FLAT_CONFIG, model_id=MODEL_ID, resolved_revision="f" * 40
    )
    assert layout_digest(
        with_group_size(other_revision, 8)
    ) != layout_digest(bound)


# -- page addressing (spec §6) --------------------------------------------


def _coords(addresses) -> tuple[tuple[int, int], ...]:
    return tuple((a.page_index, a.token_offset) for a in addresses)


def test_locate_token_basics():
    assert _coords([locate_token(0, page_size=4)]) == ((0, 0),)
    assert _coords([locate_token(5, page_size=4)]) == ((1, 1),)
    assert _coords([locate_token(7, page_size=4)]) == ((1, 3),)
    assert _coords([locate_token(8, page_size=4)]) == ((2, 0),)


def test_locate_token_rejects_bad_inputs():
    with pytest.raises(CacheLayoutError):
        locate_token(-1, page_size=4)
    with pytest.raises(CacheLayoutError):
        locate_token(0, page_size=0)


def test_append_plan_page_math():
    plan = append_plan(0, 5, page_size=2, max_tokens=8)
    assert _coords(plan) == (
        (0, 0), (0, 1), (1, 0), (1, 1), (2, 0),
    )
    # Append crossing a page boundary mid-stream.
    plan = append_plan(1, 3, page_size=2, max_tokens=8)
    assert _coords(plan) == ((0, 1), (1, 0), (1, 1))
    # Zero-token append is legal (returns no addresses).
    assert append_plan(6, 0, page_size=2, max_tokens=8) == ()


def test_append_plan_rejects_capacity_overflow():
    with pytest.raises(CacheCapacityError):
        append_plan(6, 3, page_size=2, max_tokens=8)  # 6+3 > 8
    with pytest.raises(CacheCapacityError):
        append_plan(9, 0, page_size=2, max_tokens=8)  # offset > max
    with pytest.raises(CacheCapacityError):
        append_plan(0, -1, page_size=2, max_tokens=8)
    with pytest.raises(CacheCapacityError):
        append_plan(-1, 1, page_size=2, max_tokens=8)


def test_append_plan_rejects_bad_page_or_max():
    with pytest.raises(CacheLayoutError):
        append_plan(0, 1, page_size=0, max_tokens=8)
    with pytest.raises(CacheLayoutError):
        append_plan(0, 1, page_size=2, max_tokens=0)


def test_append_plan_agrees_with_locate_token():
    plan = append_plan(3, 7, page_size=4, max_tokens=16)
    for i, address in enumerate(plan):
        expected = locate_token(3 + i, page_size=4)
        assert (address.page_index, address.token_offset) == (
            expected.page_index, expected.token_offset,
        )
