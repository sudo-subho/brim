"""Shared Tier 2/3 (M5/macOS) fixtures for the M1a tests (spec §16).

Collection rules:

- On non-macOS platforms every module under ``tests/macos/`` skips at
  collection with an explicit reason (spec: "no failure is hidden by an
  unconditional skip").
- On macOS the Tier 2 modules still skip unless ``BRIM_RUN_M5_TESTS=1``
  is set, and the Tier 3 stress module unless ``BRIM_RUN_M5_STRESS=1``:
  they load a 27B model and take real time.
- Model-level tests need the local model path in ``BRIM_M5_MODEL``
  (offline cache path; never auto-downloaded).

This conftest itself never imports mlx at module level so that
collection on Debian stays import-clean.
"""

from __future__ import annotations

import dataclasses
import hashlib
import os
import sys

import pytest

TIER2_ENV = "BRIM_RUN_M5_TESTS"
TIER3_ENV = "BRIM_RUN_M5_STRESS"
MODEL_ENV = "BRIM_M5_MODEL"


def macos_gate(*, env_var: str, env_label: str) -> str | None:
    """Return a skip reason, or None when the gate is satisfied."""
    if sys.platform != "darwin":
        return "macOS/M5-only test (spec §16): Debian CI owns the Tier 1 suites"
    if os.environ.get(env_var) != "1":
        return (
            f"set {env_var}=1 to run this M5 {env_label} suite "
            "(it loads the local model / takes real time)"
        )
    return None


def require_model() -> str:
    path = os.environ.get(MODEL_ENV, "").strip()
    if not path:
        pytest.skip(
            f"set {MODEL_ENV}=/path/to/local/model (offline cache; never "
            "auto-downloaded) to run model-level M5 tests"
        )
    return path


def model_config_dict(model) -> dict:
    """Raw config dict from the loaded model (same path as the backend)."""
    args = getattr(model, "args", None)
    if args is None:
        args = getattr(model.language_model, "args", None)
    if args is None or not dataclasses.is_dataclass(args):
        pytest.skip("loaded model does not expose a dataclass ModelArgs")
    return dataclasses.asdict(args)


def unwrap_attention(model) -> None:
    """Undo one level of BrimQwenAdapter wrapping (layer.self_attn).

    Needed so a single model load can serve both the paged and the
    reference attention path: the outermost wrapper's path is the one
    the model executes, so the paged adapter is unwrapped before the
    reference adapter wraps the same weights.

    Stage B fix 3: the pinned mlx_lm v0.32.2 qwen3_5 ``DecoderLayer``
    sets ``self.linear_attn = GatedDeltaNet(...)`` on hybrid models and
    has ``self_attn`` ONLY on full-attention layers (``is_linear``
    False). The old ungated loop raised ``AttributeError:
    'DecoderLayer' object has no attribute 'self_attn'`` on every
    linear layer, killing gate 2.4/2.5 setup and every teardown. Linear
    layers have nothing to unwrap; skip them.
    """
    layers = getattr(model, "language_model", model).layers
    for layer in layers:
        if getattr(layer, "is_linear", False):
            continue  # linear/DeltaNet layer: no self_attn to unwrap
        current = getattr(layer, "self_attn", None)
        if current is None:
            continue
        inner = getattr(current, "attention", None)
        if inner is not None:
            layer.self_attn = inner


def greedy_collect(engine, prompt_tokens: list[int], n: int, **gen_kwargs):
    """Run greedy generation, returning (tokens, logprobs list).

    logprobs are [1, vocab] mx arrays (fp32) in yield order.
    ``gen_kwargs`` pass through to ``engine.generate`` (e.g. resume=True).
    Mode B fix 4: every greedy_collect sequence declares
    ``deterministic_greedy=True`` so snapshot/restore/resume stay legal.
    """
    import mlx.core as mx  # local: fixture-scoped macOS only
    from mlx_lm.sample_utils import make_sampler

    sampler = make_sampler(0.0)
    tokens: list[int] = []
    logprobs = []
    for token, lp in engine.generate(
        prompt_tokens, max_new_tokens=n, sampler=sampler,
        deterministic_greedy=True, **gen_kwargs
    ):
        tokens.append(int(token))
        logprobs.append(mx.array(lp))
    return tokens, logprobs


# -- adapter / engine construction (shared by the Tier 2 modules) -----------
# One adapter wraps the loaded model ONCE; several engines (uninterrupted
# branch, snapshot source, restored branch) share that single wrap, each
# owning its own caches and ledger.


def build_adapter(model, tokenizer, *, path: str = "paged", group_size: int = 64):
    from brim.backends.mlx_backend import resolve_model_revision
    from brim.backends.qwen_adapter import BrimQwenAdapter

    # Mode B fix 8 consistency: manifests carry the stable content
    # identity, never a local filesystem path.
    model_path = os.environ.get(MODEL_ENV, "")
    resolved = resolve_model_revision(model_path)
    if resolved is None:
        resolved = "modelid:" + hashlib.sha256(
            model_path.encode("utf-8")
        ).hexdigest()
    return BrimQwenAdapter(
        model,
        raw_config=model_config_dict(model),
        model_id=os.environ[MODEL_ENV],
        resolved_revision=resolved,
        group_size=group_size,
        kv_attention_path=path,
    )


def build_ledger(model) -> "object":
    from brim.engine.memory_ledger import MemoryLedger
    from mlx.utils import tree_flatten

    weights = int(
        sum(arr.size * arr.itemsize
            for _, arr in tree_flatten(model.parameters()))
    )
    ledger = MemoryLedger(
        hard_budget_bytes=max(8 * 1024**3, 2 * (weights + 8 * 1024**3)),
        host_reserve_bytes=1 * 1024**3,
    )
    ledger.register_weights(weights)
    return ledger


def build_engine(adapter, *, max_tokens: int, page_size: int = 512,
                 prefill_step: int = 256, ledger=None):
    from brim.backends.mlx_engine import BrimMlxEngine

    if ledger is None:
        ledger = _test_ledger()
    return BrimMlxEngine(
        adapter, max_tokens=max_tokens, page_size=page_size,
        prefill_step_size=prefill_step, ledger=ledger,
    )


def _test_ledger() -> "object":
    """A ledger with a generous test budget (weights unregistered)."""
    from brim.engine.memory_ledger import MemoryLedger

    return MemoryLedger(
        hard_budget_bytes=64 * 1024**3,
        host_reserve_bytes=1 * 1024**3,
    )
