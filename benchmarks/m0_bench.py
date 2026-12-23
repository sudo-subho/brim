"""Reproducible M5 benchmark: brim vs stock mlx-lm vs Rapid-MLX (spec §10).

Usage (macOS M5; Debian Linux may run --target brim/rapid only):

    uv run python benchmarks/m0_bench.py --target brim --model ~/.cache/.../qwen3.8-27b-4bit
    uv run python benchmarks/m0_bench.py --target stock --model <path>
    uv run python benchmarks/m0_bench.py --target rapid --model <id-exposed-by-rapid>

Defaults implement spec §10.1 (2 warm-ups, 10 measured runs per prompt
class, 256 output tokens, 20-minute soak). CLI overrides exist for fast M5
smoke runs (Addendum A4): --runs, --warmup, --max-tokens, --soak-minutes,
--prompt-classes.

The stock target lazy-imports mlx/mlx_lm only when requested (Addendum A1),
so this module stays importable on Debian Linux.

Prompt rendering/tokenization is shared with brim's MlxBackend: both use
`tokenizer.apply_chat_template(messages, add_generation_prompt=True)`
exactly once — the tokenizer owns BOS insertion, so there is no
double-BOS drift (Addendum A4).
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

FIXTURE_DIR = Path(__file__).parent / "prompts" / "m0"
DEFAULT_PROMPT_CLASSES = "128,2048,7168"
WARMUP_DEFAULT = 2
RUNS_DEFAULT = 10
MAX_TOKENS_DEFAULT = 256
SOAK_MINUTES_DEFAULT = 20


class UserMessage:
    __slots__ = ("role", "content")

    def __init__(self, content: str) -> None:
        self.role = "user"
        self.content = content


def load_fixtures(classes: list[int]) -> dict[str, str]:
    """Map approximate token-class sizes to fixture files."""
    by_class = {128: "short", 2048: "medium", 7168: "long"}
    fixtures: dict[str, str] = {}
    for size in classes:
        name = by_class.get(size)
        if name is None:
            # Approximate: pick the nearest available fixture.
            name = min(by_class.values(), key=lambda n: abs(size))
        path = FIXTURE_DIR / f"{name}.txt"
        if not path.exists():
            raise SystemExit(f"missing prompt fixture: {path}")
        fixtures[f"{name}~{size}"] = path.read_text()
    return fixtures


def sha256_of(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def git_commit(repo: Path) -> str:
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=repo, capture_output=True, text=True, check=True,
        ).stdout.strip()
    except Exception:
        return "unknown"


def _now_ms() -> float:
    return time.perf_counter_ns() / 1_000_000


# -- stock target (lazy mlx import, Addendum A1) ---------------------------

def _mx_memory_fields(mx) -> dict[str, float | None]:
    """Local MLX allocator snapshot for the stock target (Stage B fix 4).

    Never fabricated: a probe failure leaves the field None.
    """
    out: dict[str, float | None] = {
        "mx_active_bytes": None,
        "mx_cache_bytes": None,
        "mx_peak_bytes": None,
    }
    if mx is None:
        return out
    for key, fn_name in (
        ("mx_active_bytes", "get_active_memory"),
        ("mx_cache_bytes", "get_cache_memory"),
        ("mx_peak_bytes", "get_peak_memory"),
    ):
        try:
            out[key] = float(getattr(mx, fn_name)())
        except Exception:
            pass
    return out


def _mx_fields_from_metrics(text: str) -> dict[str, float | None]:
    """Server-side MLX allocator fields from brim's /metrics endpoint
    (Stage B fix 4): the bench process cannot read the server's MLX
    allocator directly, so the brim target records what the server
    exports. Absent fields stay None (never fabricated)."""
    out: dict[str, float | None] = {
        "mx_active_bytes": None,
        "mx_cache_bytes": None,
        "mx_peak_bytes": None,
    }
    for line in text.splitlines():
        parts = line.split()
        if len(parts) != 2 or not parts[0].startswith("brim_mx_"):
            continue
        key = parts[0][len("brim_"):]
        if key in out:
            try:
                out[key] = float(parts[1])
            except ValueError:
                pass
    return out


def run_stock(args, fixtures: dict[str, str], on_sample=None) -> list[dict]:
    """``on_sample(sample)`` fires after every MEASURED sample is appended,
    handing the sample to the caller so incremental flushes see it."""
    import mlx.core as mx  # lazy: only for --target stock, on macOS
    import mlx_lm  # lazy: only for --target stock, on macOS

    model, tokenizer = mlx_lm.load(args.model)
    samples: list[dict] = []
    total = args.warmup + args.runs
    for label, prompt_text in fixtures.items():
        messages = [{"role": "user", "content": prompt_text}]
        # Identical rendering to MlxBackend._render_prompt (no double BOS).
        rendered = tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=False
        )
        prompt_tokens = len(tokenizer.encode(rendered))
        for run in range(total):
            start = _now_ms()
            ttft_ms = None
            text_parts: list[str] = []
            generation_tokens = 0
            for response in mlx_lm.stream_generate(
                model, tokenizer, rendered, max_tokens=args.max_tokens
            ):
                # Mode B fix 2: the terminal GenerationResponse can carry a
                # final text segment — capture it BEFORE breaking, matching
                # MlxBackend.stream(), so no output token is lost.
                text = getattr(response, "text", "") or ""
                if text:
                    if ttft_ms is None:
                        ttft_ms = _now_ms() - start  # Stage B fix 4
                    text_parts.append(text)
                if getattr(response, "finish_reason", None) in ("stop", "length"):
                    generation_tokens = response.generation_tokens or 0
                    break
            end = _now_ms()
            # Stage B fix 4: per-run progress, flushed immediately.
            print(f"[stock] {label} run {run + 1}/{total} done", flush=True)
            if run < args.warmup:
                continue
            sample = {
                "target": "stock",
                "prompt_class": label,
                "run": run - args.warmup,
                "prompt_tokens": prompt_tokens,
                "generation_tokens": generation_tokens,
                "ttft_ms": ttft_ms,
                "e2e_ms": end - start,
                "gen_tps": generation_tokens / ((end - start) / 1000.0),
                "output_text": "".join(text_parts),
                **_mx_memory_fields(mx),
            }
            samples.append(sample)
            # Stage B fix 4: incremental flush — a later Metal OOM on
            # `long` never discards the `short`/`medium` samples.
            if on_sample is not None:
                on_sample(sample)
    return samples


# -- brim target (HTTP/SSE) --------------------------------------------------

def run_brim(args, fixtures: dict[str, str], on_sample=None) -> list[dict]:
    import httpx  # dev dependency; benchmark runs from the repo venv

    url = args.brim_url.rstrip("/")
    samples: list[dict] = []
    total = args.warmup + args.runs
    with httpx.Client(timeout=None) as client:
        models = client.get(f"{url}/v1/models").json()
        model_id = models["data"][0]["id"]
        for label, prompt_text in fixtures.items():
            payload = {
                "model": model_id,
                "messages": [{"role": "user", "content": prompt_text}],
                "max_tokens": args.max_tokens,
                "temperature": 0.0,
                "stream": True,
            }
            for run in range(total):
                ttft_ms = None
                text_parts: list[str] = []
                generation_tokens = 0
                start = _now_ms()
                with client.stream(
                    "POST", f"{url}/v1/chat/completions", json=payload
                ) as response:
                    response.raise_for_status()
                    for line in response.iter_lines():
                        if not line.startswith("data: "):
                            continue
                        data = line[len("data: "):]
                        if data == "[DONE]":
                            break
                        chunk = json.loads(data)
                        choice = chunk["choices"][0]
                        delta = choice.get("delta", {})
                        content = delta.get("content")
                        if content:
                            if ttft_ms is None:
                                ttft_ms = _now_ms() - start
                            text_parts.append(content)
                        if choice.get("finish_reason"):
                            usage = chunk.get("usage") or {}
                            generation_tokens = (
                                usage.get("completion_tokens") or 0
                            )
                end = _now_ms()
                # Stage B fix 4: per-run progress, flushed immediately.
                print(f"[brim] {label} run {run + 1}/{total} done", flush=True)
                if run < args.warmup:
                    continue
                # Stage B fix 4: server-side MLX allocator fields, read from
                # the server's own /metrics export (the bench process cannot
                # read the server's MLX allocator directly).
                mx_fields = _mx_fields_from_metrics(
                    client.get(f"{url}/metrics").text
                )
                sample = {
                    "target": "brim",
                    "prompt_class": label,
                    "run": run - args.warmup,
                    "prompt_tokens": None,
                    "generation_tokens": generation_tokens
                    or len(text_parts),
                    "ttft_ms": ttft_ms,
                    "e2e_ms": end - start,
                    "gen_tps": (generation_tokens or len(text_parts))
                    / ((end - start) / 1000.0),
                    "output_text": "".join(text_parts),
                    **mx_fields,
                }
                samples.append(sample)
                # Stage B fix 4: incremental flush.
                if on_sample is not None:
                    on_sample(sample)
    return samples


# -- rapid target (reference only, not a hard gate) --------------------------

def run_rapid(args, fixtures: dict[str, str], on_sample=None) -> list[dict]:
    import httpx

    url = args.rapid_url.rstrip("/")
    samples: list[dict] = []
    total = args.warmup + args.runs
    with httpx.Client(timeout=None) as client:
        models = client.get(f"{url}/v1/models").json()
        model_id = models["data"][0]["id"]
        for label, prompt_text in fixtures.items():
            payload = {
                "model": model_id,
                "messages": [{"role": "user", "content": prompt_text}],
                "max_tokens": args.max_tokens,
                "temperature": 0.0,
                "stream": True,
            }
            for run in range(total):
                ttft_ms = None
                text_parts: list[str] = []
                start = _now_ms()
                with client.stream(
                    "POST", f"{url}/v1/chat/completions", json=payload
                ) as response:
                    response.raise_for_status()
                    for line in response.iter_lines():
                        if not line.startswith("data: "):
                            continue
                        data = line[len("data: "):]
                        if data == "[DONE]":
                            break
                        chunk = json.loads(data)
                        choice = chunk["choices"][0]
                        content = choice.get("delta", {}).get("content")
                        if content and ttft_ms is None:
                            ttft_ms = _now_ms() - start
                        if content:
                            text_parts.append(content)
                end = _now_ms()
                # Stage B fix 4: per-run progress, flushed immediately.
                print(f"[rapid] {label} run {run + 1}/{total} done", flush=True)
                if run < args.warmup:
                    continue
                sample = {
                    "target": "rapid",
                    "prompt_class": label,
                    "run": run - args.warmup,
                    "ttft_ms": ttft_ms,
                    "e2e_ms": end - start,
                    "gen_tps": len(text_parts) / ((end - start) / 1000.0),
                    "output_text": "".join(text_parts),
                    "note": "reference only; sampler/template may differ",
                }
                samples.append(sample)
                # Stage B fix 4: incremental flush.
                if on_sample is not None:
                    on_sample(sample)
    return samples


def soak(args) -> dict:
    """Sustained decode soak with telemetry sampled every 5 seconds."""
    import httpx

    url = args.brim_url.rstrip("/")
    deadline = time.monotonic() + args.soak_minutes * 60
    telemetry: list[dict] = []
    iterations = 0
    payload = {
        "model": "soak",
        "messages": [{"role": "user", "content": "sustained decode soak"}],
        "max_tokens": args.max_tokens,
        "stream": False,
        "temperature": 0.0,
    }
    with httpx.Client(timeout=None) as client:
        while time.monotonic() < deadline:
            started = time.monotonic()
            try:
                client.post(f"{url}/v1/chat/completions", json=payload)
            except Exception as exc:
                return {"error": f"soak request failed: {exc}"}
            iterations += 1
            telemetry.append(
                {
                    "t": round(time.monotonic() - (deadline - args.soak_minutes * 60), 1),
                    "health": client.get(f"{url}/health").json(),
                    "metrics": client.get(f"{url}/metrics").text,
                }
            )
            remaining = 5.0 - (time.monotonic() - started)
            if remaining > 0:
                time.sleep(remaining)
    return {"iterations": iterations, "telemetry_samples": len(telemetry)}


def summarize(samples: list[dict]) -> dict:
    by_key: dict[tuple[str, str], list[dict]] = {}
    for sample in samples:
        by_key.setdefault((sample["target"], sample["prompt_class"]), []).append(
            sample
        )
    summary: dict = {}
    for (target, label), runs in sorted(by_key.items()):
        tps = [s["gen_tps"] for s in runs if s.get("gen_tps")]
        ttfts = [s["ttft_ms"] for s in runs if s.get("ttft_ms") is not None]
        entry: dict = {"runs": len(runs)}
        if tps:
            entry["gen_tps_median"] = statistics.median(tps)
            entry["gen_tps_p95"] = (
                sorted(tps)[min(len(tps) - 1, int(len(tps) * 0.95))]
            )
        if ttfts:
            entry["ttft_ms_median"] = statistics.median(ttfts)
            entry["ttft_ms_p95"] = sorted(ttfts)[
                min(len(ttfts) - 1, int(len(ttfts) * 0.95))
            ]
        summary[f"{target}/{label}"] = entry
    return summary


def samples_payload(meta: dict, samples: list[dict]) -> str:
    return json.dumps({"meta": meta, "samples": samples}, indent=2)


def flush_samples(out_dir: Path, target: str, meta: dict,
                  samples: list[dict]) -> None:
    """Stage B fix 4: write the partial samples file for ``target``.

    Target-prefixed (`{target}_samples.json`) so sequential targets into
    one --output-dir never overwrite each other, and rewritten after
    every completed run so a mid-benchmark crash keeps earlier results.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"{target}_samples.json").write_text(
        samples_payload(meta, samples)
    )


def write_reports(out_dir: Path, target: str, samples: list[dict],
                  summary: dict, meta: dict, soak_result: dict,
                  run_error: str | None = None) -> None:
    # Stage B fix 4: the final samples write is the same incremental
    # target-prefixed file, now complete.
    flush_samples(out_dir, target, meta, samples)
    lines = ["# brim M0 benchmark report", ""]
    lines.append(f"- Generated: {meta['timestamp']}")
    lines.append(f"- Target: {target}")
    lines.append(f"- Model: {meta['model']}")
    lines.append(f"- Git commit: {meta['git_commit']}")
    lines.append(f"- Platform: {meta['platform']}")
    lines.append(f"- Python: {meta['python']}")
    if run_error is not None:
        lines.append(f"- Run error (partial results): {run_error}")
    lines.append("")
    lines.append("## Prompt fixtures (sha256)")
    for name, digest in meta["fixtures"].items():
        lines.append(f"- `{name}`: `{digest}`")
    lines.append("")
    lines.append("## Summary (median / p95)")
    lines.append("```json")
    lines.append(json.dumps(summary, indent=2))
    lines.append("```")
    lines.append("")
    lines.append("## Soak")
    lines.append("```json")
    lines.append(json.dumps(soak_result if "error" not in soak_result
                            else soak_result, indent=2, default=str)[:4000])
    lines.append("```")
    (out_dir / f"{target}_report.md").write_text("\n".join(lines))


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", required=True,
                        choices=["brim", "stock", "rapid"],
                        help="which target to measure (run sequentially)")
    parser.add_argument("--model", default=None,
                        help="cached model path or pinned revision (required "
                             "for stock; offline, never auto-downloaded)")
    parser.add_argument("--brim-url", default="http://127.0.0.1:8000")
    parser.add_argument("--rapid-url", default="http://127.0.0.1:7659")
    parser.add_argument("--runs", type=int, default=RUNS_DEFAULT,
                        help="measured runs per prompt class (default 10)")
    parser.add_argument("--warmup", type=int, default=WARMUP_DEFAULT,
                        help="discarded warm-up runs (default 2)")
    parser.add_argument("--max-tokens", type=int, default=MAX_TOKENS_DEFAULT,
                        help="requested output tokens (default 256)")
    parser.add_argument("--soak-minutes", type=int, default=SOAK_MINUTES_DEFAULT,
                        help="sustained decode soak (brim target only)")
    parser.add_argument("--prompt-classes", default=DEFAULT_PROMPT_CLASSES,
                        help="comma-separated approximate prompt-token classes")
    parser.add_argument("--output-dir", default="benchmarks/results/m0")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    classes = [int(c) for c in args.prompt_classes.split(",") if c.strip()]
    fixtures = load_fixtures(classes)
    if args.target == "stock" and not args.model:
        raise SystemExit("--model is required for --target stock")
    meta = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "model": args.model or "(server-side)",
        "git_commit": git_commit(Path(__file__).parent.parent),
        "platform": f"{platform.system()} {platform.machine()}",
        "python": sys.version.split()[0],
        "fixtures": {
            f"{name}.txt": sha256_of(FIXTURE_DIR / f"{name}.txt")
            for name in ("short", "medium", "long")
        },
        "config": {
            "runs": args.runs, "warmup": args.warmup,
            "max_tokens": args.max_tokens, "prompt_classes": classes,
        },
    }
    out_dir = Path(args.output_dir)
    samples: list[dict] = []

    # Stage B fix 4: incremental flush after every completed run. The
    # runner hands each measured sample to this sink, so the samples file
    # on disk always contains every sample completed so far — even when
    # the run dies later (e.g. a Metal OOM on `long`).
    def _flush(sample: dict) -> None:
        samples.append(sample)
        flush_samples(out_dir, args.target, meta, samples)

    run_error: str | None = None
    try:
        if args.target == "stock":
            samples = run_stock(args, fixtures, on_sample=_flush)
        elif args.target == "brim":
            samples = run_brim(args, fixtures, on_sample=_flush)
        else:
            samples = run_rapid(args, fixtures, on_sample=_flush)
    except Exception as exc:  # noqa: BLE001 — keep partial results
        # Stage B fix 4: a Metal OOM on `long` must not discard the
        # already-flushed short/medium samples; report and exit nonzero.
        run_error = f"{type(exc).__name__}: {exc}"
        print(
            f"m0_bench: run failed after {len(samples)} sample(s); "
            f"partial results kept in {out_dir}: {run_error}",
            file=sys.stderr, flush=True,
        )
    soak_result: dict = {"skipped": "soak applies to the brim target only"}
    if args.target == "brim" and args.soak_minutes > 0 and run_error is None:
        soak_result = soak(args)
    summary = summarize(samples)
    write_reports(out_dir, args.target, samples, summary, meta, soak_result,
                  run_error=run_error)
    print(json.dumps(summary, indent=2))
    return 1 if run_error is not None else 0


if __name__ == "__main__":
    raise SystemExit(main())
