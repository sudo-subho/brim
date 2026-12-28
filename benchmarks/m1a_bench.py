"""M1a benchmark (spec §15): custom-KV DeltaNet cache, 512..65536 prompts.

Usage (macOS M5; this module parses args on any platform but needs MLX
to actually run):

    uv run python benchmarks/m1a_bench.py --model ~/.cache/.../qwen3.8-27b-4bit
    uv run python benchmarks/m1a_bench.py --model <path> --compare-stock
    uv run python benchmarks/m1a_bench.py --model <path> --prompt-classes 512,8192

Drives the MlxBackend IN-PROCESS with ``custom_cache=True`` (no HTTP
layer, so TTFT excludes network/SSE): per prompt class it records TTFT,
decode tok/s, per-pool live+reserved bytes (the backend's merged
``m1a_*`` export), MLX allocator bytes, RSS/swap deltas, thermal state,
page counts, snapshot bytes, compile counters, and cancellation/drain
failures. ``--compare-stock`` adds the short-512 stock baseline
(lazy-imported ``mlx_lm.stream_generate``; a second model load, run
sequentially so peak memory never doubles).

Prompts are synthetic and deterministic: a fixed paragraph repeated to
the target token count (resource behavior is measured, not prose). The
HTTP admission ceiling (max_context_tokens) is raised to match the
cache capacity here because the bench bypasses the server's admission
layer on purpose (clarification 2: never silently auto-raised in
serving; here it is explicit on the command line and recorded in the
report meta).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import statistics
import subprocess
import sys
import time
from pathlib import Path

DEFAULT_PROMPT_CLASSES = "512,8192,32768,65536"
WARMUP_DEFAULT = 1
RUNS_DEFAULT = 3
MAX_NEW_TOKENS_DEFAULT = 128
BASE_PARAGRAPH = (
    "The lighthouse keeper counted the waves and recorded the weather "
    "in a leather notebook. Every night the beam swept the same arc of "
    "sea, and every morning the tide rearranged the shore. "
)
THERMAL_NOTE_MAX = 200


# -- host-side resource probes (macOS; None when unavailable) ----------------


def _rss_mb() -> float | None:
    import os

    try:
        out = subprocess.run(
            ["ps", "-o", "rss=", "-p", str(os.getpid())],
            capture_output=True, text=True, check=True, timeout=5,
        ).stdout.strip()
        return int(out) / 1024.0
    except Exception:
        return None


def _swap_used_mb() -> float | None:
    import re

    try:
        out = subprocess.run(
            ["sysctl", "vm.swapusage"], capture_output=True, text=True,
            check=True, timeout=5,
        ).stdout
    except Exception:
        return None
    match = re.search(r"used\s*=\s*([0-9.]+)([GM])", out)
    if match is None:
        return None
    value = float(match.group(1))
    return value * 1024.0 if match.group(2) == "G" else value


def _thermal() -> str | None:
    """`pmset -g therm` output (trimmed), None when unavailable.

    Never fabricated: the raw note is kept so the report shows exactly
    what macOS reported (or nothing).
    """
    try:
        out = subprocess.run(
            ["pmset", "-g", "therm"], capture_output=True, text=True,
            check=True, timeout=5,
        ).stdout.strip()
    except Exception:
        return None
    return out[:THERMAL_NOTE_MAX] or None


def _now_ms() -> float:
    return time.perf_counter_ns() / 1_000_000


def git_commit(repo: Path) -> str:
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=repo, capture_output=True, text=True, check=True,
        ).stdout.strip()
    except Exception:
        return "unknown"


# -- synthetic prompts --------------------------------------------------------


def build_prompt_text(tokenizer, target_tokens: int) -> tuple[str, int]:
    """Deterministic text whose encoded length is ~= target_tokens.

    Returns (text, actual_token_count). Text is built by repeating a
    fixed paragraph, then trimmed by decoding the first ``target``
    tokens; the re-encoded length is measured and reported honestly.
    """
    text = BASE_PARAGRAPH
    while True:
        ids = tokenizer.encode(text)
        if len(ids) >= target_tokens:
            break
        text = text + BASE_PARAGRAPH
    trimmed = tokenizer.decode(ids[:target_tokens])
    actual = len(tokenizer.encode(trimmed))
    return trimmed, actual


# -- custom-cache target (in-process MlxBackend) ------------------------------


def run_custom(args, on_sample=None) -> list[dict]:
    """Drive MlxBackend(custom_cache=True) directly, in-process."""
    from brim.backends.base import ChatMessages
    from brim.backends.mlx_backend import MlxBackend
    from brim.config import BrimConfig

    classes = [int(c) for c in args.prompt_classes.split(",") if c.strip()]
    config = BrimConfig(
        backend="mlx",
        model=args.model,
        # Explicit, recorded in the report: the bench bypasses the HTTP
        # admission layer, so the ceiling is the cache capacity itself.
        max_context_tokens=args.custom_cache_max_tokens,
        max_output_tokens=max(args.max_new_tokens, 512),
        custom_cache=True,
        custom_cache_max_tokens=args.custom_cache_max_tokens,
        kv_page_size_tokens=args.page_size,
        kv_group_size=args.group_size,
        kv_attention_path=args.attention_path,
        experimental_compile_decode=args.compile_decode,
        mlx_prefill_step_size=args.prefill_step_size,
        mlx_memory_limit_gb=args.memory_limit_gb,
    )
    config.validate()
    backend = MlxBackend(config)
    backend.load()
    samples: list[dict] = []
    revision = getattr(
        getattr(getattr(backend, "_m1a_adapter", None), "layout", None),
        "model_revision", None,
    )
    model_id = backend.model_info().id
    tokenizer = backend._tokenizer  # in-repo bench: private, read-only
    thermal_before = _thermal()
    rss_before, swap_before = _rss_mb(), _swap_used_mb()
    counters_before: dict[str, float] = {}
    try:
        total = args.warmup + args.runs
        for target in classes:
            text, actual_tokens = build_prompt_text(tokenizer, target)
            request = ChatMessages(
                messages=(("user", text),),
                max_tokens=args.max_new_tokens,
                temperature=0.0,
                top_p=None,
            )
            for run in range(total):
                start = _now_ms()
                ttft_ms = None
                generation_tokens = 0
                text_parts: list[str] = []
                for event in backend.stream(request):
                    kind = type(event).__name__
                    if kind == "ContentDelta":
                        if ttft_ms is None:
                            ttft_ms = _now_ms() - start
                        text_parts.append(event.text)
                    elif kind == "Completion":
                        stats = event.stats
                        generation_tokens = (
                            stats.generation_tokens or 0
                        )
                        if ttft_ms is None:
                            ttft_ms = _now_ms() - start
                end = _now_ms()
                print(
                    f"[custom] ~{target} (actual {actual_tokens}) "
                    f"run {run + 1}/{total} done", flush=True,
                )
                if run < args.warmup:
                    continue
                memory = backend.memory_fields()
                counters = {
                    k: v for k, v in memory.items()
                    if k.startswith("m1a_") and (
                        k.endswith("_total")
                        or "admission_rejections" in k
                    )
                }
                counters_delta = {
                    k: v - counters_before.get(k, 0.0)
                    for k, v in counters.items()
                }
                counters_before = counters
                decode_ms = max(0.0, end - start - (ttft_ms or 0.0))
                sample = {
                    "target": "custom",
                    "prompt_class": f"~{target}",
                    "run": run - args.warmup,
                    "prompt_tokens": actual_tokens,
                    "generation_tokens": generation_tokens
                    or len(text_parts),
                    "ttft_ms": ttft_ms,
                    "e2e_ms": end - start,
                    "decode_ms": decode_ms,
                    "gen_tps": (generation_tokens or len(text_parts))
                    / (decode_ms / 1000.0) if decode_ms > 0 else None,
                    "output_chars": len("".join(text_parts)),
                    **memory,
                    "counters_delta": counters_delta,
                }
                samples.append(sample)
                if on_sample is not None:
                    on_sample(sample)
    finally:
        backend.close()
    rss_after, swap_after = _rss_mb(), _swap_used_mb()
    tail: dict = {"thermal_before": thermal_before,
                  "thermal_after": _thermal(),
                  "rss_mb_before": rss_before, "rss_mb_after": rss_after,
                  "swap_mb_before": swap_before,
                  "swap_mb_after": swap_after,
                  "model_id": model_id, "model_revision": revision}
    for sample in samples:
        sample.update(tail)
    return samples


# -- stock short-512 comparison (lazy mlx_lm; second load) ---------------------


def run_stock_short(args, on_sample=None) -> list[dict]:
    """The M0 stock path on the ~512 class only (spec: short-512
    comparison). Lazy mlx imports; a fresh model load run after the
    custom phase so peak memory never doubles."""
    import mlx.core as mx
    import mlx_lm

    model, tokenizer = mlx_lm.load(args.model)
    text, actual_tokens = build_prompt_text(tokenizer, 512)
    samples: list[dict] = []
    total = args.warmup + args.runs
    for run in range(total):
        start = _now_ms()
        ttft_ms = None
        text_parts: list[str] = []
        generation_tokens = 0
        for response in mlx_lm.stream_generate(
            model, tokenizer, text, max_tokens=args.max_new_tokens
        ):
            chunk = getattr(response, "text", "") or ""
            if chunk:
                if ttft_ms is None:
                    ttft_ms = _now_ms() - start
                text_parts.append(chunk)
            if getattr(response, "finish_reason", None) in ("stop", "length"):
                generation_tokens = (
                    getattr(response, "generation_tokens", 0) or 0
                )
                break
        end = _now_ms()
        print(f"[stock] ~512 run {run + 1}/{total} done", flush=True)
        if run < args.warmup:
            continue
        memory: dict[str, float | None] = {}
        for key, fn in (
            ("mx_active_bytes", "get_active_memory"),
            ("mx_cache_bytes", "get_cache_memory"),
            ("mx_peak_bytes", "get_peak_memory"),
        ):
            try:
                memory[key] = float(getattr(mx, fn)())
            except Exception:
                memory[key] = None
        decode_ms = max(0.0, end - start - (ttft_ms or 0.0))
        samples.append({
            "target": "stock",
            "prompt_class": "~512",
            "run": run - args.warmup,
            "prompt_tokens": actual_tokens,
            "generation_tokens": generation_tokens or len(text_parts),
            "ttft_ms": ttft_ms,
            "e2e_ms": end - start,
            "decode_ms": decode_ms,
            "gen_tps": (generation_tokens or len(text_parts))
            / (decode_ms / 1000.0) if decode_ms > 0 else None,
            "output_chars": len("".join(text_parts)),
            **memory,
        })
        if on_sample is not None:
            on_sample(samples[-1])
    return samples


# -- summarize / report -------------------------------------------------------


def summarize(samples: list[dict]) -> dict:
    by_key: dict[tuple[str, str], list[dict]] = {}
    for sample in samples:
        by_key.setdefault(
            (sample["target"], sample["prompt_class"]), []
        ).append(sample)
    summary: dict = {}
    for (target, label), runs in sorted(by_key.items()):
        tps = [s["gen_tps"] for s in runs if s.get("gen_tps")]
        ttfts = [s["ttft_ms"] for s in runs if s.get("ttft_ms") is not None]
        entry: dict = {"runs": len(runs)}
        if tps:
            entry["gen_tps_median"] = round(statistics.median(tps), 3)
            entry["gen_tps_p95"] = round(
                sorted(tps)[min(len(tps) - 1, int(len(tps) * 0.95))], 3
            )
        if ttfts:
            entry["ttft_ms_median"] = round(statistics.median(ttfts), 3)
            entry["ttft_ms_p95"] = round(
                sorted(ttfts)[min(len(ttfts) - 1, int(len(ttfts) * 0.95))], 3
            )
        summary[f"{target}/{label}"] = entry
    return summary


def flush_samples(out_dir: Path, meta: dict, samples: list[dict]) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "m1a_samples.json").write_text(
        json.dumps({"meta": meta, "samples": samples}, indent=2)
    )


def write_report(out_dir: Path, meta: dict, samples: list[dict],
                 summary: dict, run_error: str | None) -> None:
    flush_samples(out_dir, meta, samples)
    lines = ["# brim M1a benchmark report", ""]
    lines.append(f"- Generated: {meta['timestamp']}")
    lines.append(f"- Model: {meta['model']}")
    lines.append(f"- Revision: {meta.get('model_revision') or 'unknown'}")
    lines.append(f"- Git commit: {meta['git_commit']}")
    lines.append(f"- Platform: {meta['platform']}")
    lines.append(f"- Python: {meta['python']}")
    lines.append(f"- Thermal (before): {meta.get('thermal_before')!r}")
    lines.append(f"- Thermal (after): {meta.get('thermal_after')!r}")
    lines.append(f"- RSS MB: {meta.get('rss_mb_before')} -> "
                 f"{meta.get('rss_mb_after')}")
    lines.append(f"- Swap MB: {meta.get('swap_mb_before')} -> "
                 f"{meta.get('swap_mb_after')}")
    if run_error is not None:
        lines.append(f"- Run error (partial results): {run_error}")
    lines.append("")
    lines.append("## Config")
    lines.append("```json")
    lines.append(json.dumps(meta["config"], indent=2))
    lines.append("```")
    lines.append("")
    lines.append("## Summary (median / p95)")
    lines.append("```json")
    lines.append(json.dumps(summary, indent=2))
    lines.append("```")
    # Final per-class memory snapshot from the LAST custom sample.
    custom = [s for s in samples if s["target"] == "custom"]
    if custom:
        last = custom[-1]
        pools = {
            k: v for k, v in last.items()
            if k.startswith("m1a_") and not k.endswith("_total")
            and "admission_rejections" not in k
        }
        lines.append("")
        lines.append("## Final memory snapshot (last custom sample)")
        lines.append("```json")
        lines.append(json.dumps(pools, indent=2, default=str))
        lines.append("```")
        lines.append("")
        lines.append("## Counters (last sample deltas)")
        lines.append("```json")
        lines.append(
            json.dumps(last.get("counters_delta", {}), indent=2)
        )
        lines.append("```")
    (out_dir / "m1a_report.md").write_text("\n".join(lines))


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True,
                        help="cached model path (offline, never "
                             "auto-downloaded)")
    parser.add_argument("--runs", type=int, default=RUNS_DEFAULT)
    parser.add_argument("--warmup", type=int, default=WARMUP_DEFAULT)
    parser.add_argument("--max-new-tokens", type=int,
                        default=MAX_NEW_TOKENS_DEFAULT)
    parser.add_argument("--prompt-classes", default=DEFAULT_PROMPT_CLASSES,
                        help="comma-separated target prompt token counts")
    parser.add_argument("--custom-cache-max-tokens", type=int, default=65536)
    parser.add_argument("--page-size", type=int, default=512)
    parser.add_argument("--group-size", type=int, default=64)
    parser.add_argument("--attention-path", default="paged",
                        choices=["paged", "reference"])
    parser.add_argument("--compile-decode", action="store_true",
                        help="enable experimental mx.compile decode path")
    parser.add_argument("--prefill-step-size", type=int, default=512)
    parser.add_argument("--memory-limit-gb", type=float, default=20.0)
    parser.add_argument("--compare-stock", action="store_true",
                        help="add the short-512 stock baseline (second "
                             "model load, run sequentially)")
    parser.add_argument("--output-dir", default="benchmarks/results/m1a")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    out_dir = Path(args.output_dir)
    samples: list[dict] = []
    meta: dict = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "model": args.model,
        "git_commit": git_commit(Path(__file__).parent.parent),
        "platform": f"{platform.system()} {platform.machine()}",
        "python": sys.version.split()[0],
        "config": {
            "runs": args.runs, "warmup": args.warmup,
            "max_new_tokens": args.max_new_tokens,
            "prompt_classes": args.prompt_classes,
            "custom_cache_max_tokens": args.custom_cache_max_tokens,
            "max_context_tokens": args.custom_cache_max_tokens,
            "page_size": args.page_size, "group_size": args.group_size,
            "attention_path": args.attention_path,
            "compile_decode": args.compile_decode,
            "prefill_step_size": args.prefill_step_size,
        },
    }

    def _flush(sample: dict) -> None:
        samples.append(sample)
        flush_samples(out_dir, meta, samples)

    run_error: str | None = None
    try:
        custom = run_custom(args, on_sample=_flush)
        if custom:
            meta.update({
                k: custom[-1].get(k) for k in (
                    "model_revision", "thermal_before", "thermal_after",
                    "rss_mb_before", "rss_mb_after",
                    "swap_mb_before", "swap_mb_after",
                )
            })
        if args.compare_stock:
            run_stock_short(args, on_sample=_flush)
    except Exception as exc:  # noqa: BLE001 — keep partial results
        run_error = f"{type(exc).__name__}: {exc}"
        print(
            f"m1a_bench: run failed after {len(samples)} sample(s); "
            f"partial results kept in {out_dir}: {run_error}",
            file=sys.stderr, flush=True,
        )
    summary = summarize(samples)
    write_report(out_dir, meta, samples, summary, run_error)
    print(json.dumps(summary, indent=2))
    return 1 if run_error is not None else 0


if __name__ == "__main__":
    raise SystemExit(main())
