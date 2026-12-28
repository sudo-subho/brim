"""Configuration validation tests (spec §5)."""

import pytest

from brim.config import BrimConfig, ConfigError


def test_defaults_validate():
    config = BrimConfig()
    config.validate()
    assert config.max_active_sessions == 1
    assert config.max_queued_sessions == 8
    assert config.default_max_tokens == 512


def test_kv_group_size_must_be_mx_quantize_supported():
    # Stage B fix 2: the pinned mlx 0.33.0 mx.quantize only accepts
    # group sizes 32/64/128; anything else fails fast at startup
    # instead of crashing at the first k8v4 page freeze on Metal.
    for bad in (0, 4, 8, 16, 256, -1):
        with pytest.raises(ConfigError, match="mx.quantize"):
            BrimConfig(kv_group_size=bad).validate()
    for good in (32, 64, 128):
        BrimConfig(kv_group_size=good).validate()


def test_m0_requires_single_active_session():
    config = BrimConfig(max_active_sessions=2)
    with pytest.raises(ConfigError):
        config.validate()


def test_nonpositive_queue_sizes_rejected():
    with pytest.raises(ConfigError):
        BrimConfig(max_queued_sessions=0).validate()
    with pytest.raises(ConfigError):
        BrimConfig(session_buffer_events=0).validate()


def test_output_limits_must_be_sane():
    with pytest.raises(ConfigError):
        BrimConfig(default_max_tokens=0).validate()
    with pytest.raises(ConfigError):
        BrimConfig(max_output_tokens=99999, max_context_tokens=8192).validate()
    with pytest.raises(ConfigError):
        BrimConfig(max_context_tokens=0).validate()


def test_mlx_backend_requires_model():
    config = BrimConfig(backend="mlx")
    with pytest.raises(ConfigError):
        config.validate()
    BrimConfig(backend="mlx", model="/cache/qwen3.8-27b-4bit").validate()


def test_unknown_backend_rejected():
    with pytest.raises(ConfigError):
        BrimConfig(backend="vllm").validate()


def test_env_overrides_apply():
    config = BrimConfig()
    config.apply_env({"BRIM_PORT": "9001", "BRIM_MAX_QUEUED_SESSIONS": "3"})
    assert config.port == 9001
    assert config.max_queued_sessions == 3
    with pytest.raises(ConfigError):
        config.apply_env({"BRIM_PORT": "not-a-number"})


def test_cli_flags_mapping_exist():
    from brim.config import SERVE_FLAGS

    assert SERVE_FLAGS["max_queued_sessions"] == "--max-queued-sessions"
    assert SERVE_FLAGS["shutdown_grace_seconds"] == "--shutdown-grace-seconds"
    # Stage B fix 2: mlx 0.33.0 memory controls + serve-lock bypass.
    assert SERVE_FLAGS["mlx_cache_limit_mb"] == "--cache-limit-mb"
    assert SERVE_FLAGS["mlx_memory_limit_gb"] == "--memory-limit-gb"
    assert SERVE_FLAGS["mlx_idle_clear_cache_seconds"] == "--idle-clear-cache-s"
    assert SERVE_FLAGS["mlx_prefill_step_size"] == "--prefill-step-size"
    assert SERVE_FLAGS["allow_multiple"] == "--allow-multiple"
    # M1a (spec §5): the custom-cache flag set extends the M0 map.
    assert SERVE_FLAGS["custom_cache"] == "--custom-cache"
    assert SERVE_FLAGS["custom_cache_max_tokens"] == "--custom-cache-max-tokens"
    assert SERVE_FLAGS["kv_page_size_tokens"] == "--kv-page-size"
    assert SERVE_FLAGS["kv_group_size"] == "--kv-group-size"
    assert SERVE_FLAGS["kv_attention_path"] == "--kv-attention-path"
    assert SERVE_FLAGS["experimental_compile_decode"] == "--experimental-compile-decode"
    assert len(SERVE_FLAGS) == 24
