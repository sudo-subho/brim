# brim — M0 Spine & M5 Profiler Specification

**Document:** `docs/specs/M0-spine-profiler.md`
**Milestone:** M0
**Status:** Approved (sudo_subho, 2026-12-21) — includes Addenda A1–A4 below
**Implementation owner:** @coder
**Target repository:** `/srv/agent-workspaces/brim`

## 1. Purpose and Scope

Build the Linux-testable serving spine and the macOS/M5 measurement baseline for `brim`.

M0 delivers:

- A FastAPI application serving a defined OpenAI-compatible subset.
- One dedicated inference worker thread with exclusive backend, model, tokenizer, and cache ownership.
- Deterministic `MockBackend` for Debian 13 ARM64 CI.
- Darwin-isolated `MlxBackend` using stock `mlx-lm` streaming.
- Bounded admission, backpressure, cancellation, SSE error handling, and deterministic cleanup.
- Best-effort MLX and macOS memory/thermal telemetry.
- Reproducible `benchmarks/m0_bench.py` comparisons against stock `mlx-lm` and Rapid-MLX on `127.0.0.1:7659`.

M0 does **not** implement:

- Paged K8V4, DeltaNet pools, radix caching, or custom KV caches.
- Packed continuous batching, LPM scheduling, or chunked prefill.
- `BatchGenerator` wrapping or subclassing.
- Speculative decoding, PLE/MoE offload, SSD checkpoints, or Rust crates.
- Anthropic `/v1/messages`, constrained JSON, tool execution, or the Layer-3 sidecar.
- Automatic context sizing or mandatory `sysctl` changes.
- `brim doctor`; it remains an M4 deliverable.

## 2. Approved Architectural Decisions

1. **Server:** FastAPI 0.168.3 with `uvicorn[standard]` 0.58.0, exactly one Uvicorn process.
2. **Inference ownership:** one dedicated inference worker thread. No request handler, callback, or second thread may directly access the model, tokenizer, KV state, or MLX generation APIs.
3. **Queueing:** bounded ingress and per-session egress queues. Worker-to-event-loop delivery uses `loop.call_soon_threadsafe()`; no `asyncio.Queue` method is called directly from the worker thread.
4. **Telemetry:** optional `pyobjc-framework-Cocoa` for Foundation object APIs; narrow ctypes probes remain isolated for sysctl, Mach/vm_stat, and `os_proc_available_memory()`.
5. **Generation:** stock `mlx_lm.stream_generate()` in M0. Bypass `BatchGenerator`; M1a will introduce custom BS=1 caches around lower-level generation and `model.make_cache()`.
6. **Memory accounting:** record `mx.get_active_memory()`, `mx.get_cache_memory()`, their sum, and `mx.get_peak_memory()` separately. Never present `peak_memory` as total process or per-request memory.
7. **Metal limit:** read `mx.device_info()["max_recommended_working_set_size"]` when present; otherwise report it as unavailable and continue with an explicit warning.

## 3. Dependencies and Platform Boundary

### 3.1 Required dependency policy

| Dependency | Requirement | Platform | License verified by Researcher |
|---|---:|---|---|
| FastAPI | `==0.168.3` | Base | MIT |
| Uvicorn | `[standard]==0.58.0` | Base | BSD-3-Clause |
| MLX | `>=0.33.0,<0.34` | `[macos]`, Darwin marker | Previously verified |
| MLX-LM | `==0.32.2` | `[macos]`, Darwin marker | Previously verified |
| PyObjC Cocoa | `==13.1` | `[macos]`, Darwin marker | MIT |

Development dependencies may include `pytest` and HTTP test support, resolved through the committed lockfile. Do not add a Prometheus client merely for M0; the small metrics endpoint can emit its defined text format directly.

### 3.2 Packaging (Addendum A2)

`pyproject.toml` must include a `[build-system]` (hatchling) and `[project.scripts] brim = "brim.cli:main"` so plain `uv sync` installs the `brim` CLI cleanly. Commit both `pyproject.toml` and `uv.lock`.

### 3.3 Isolation rules

- Python requirement: `>=3.12`.
- Base installation must work on Debian 13 `aarch64` without MLX or PyObjC.
- The strict `mlx` / `mlx-lm` import boundary applies to `src/brim/`: `mlx` and `mlx-lm` imports are permitted only inside `src/brim/backends/mlx_backend.py` (Addendum A1).
- `benchmarks/m0_bench.py` may lazy-import `mlx` / `mlx_lm` strictly when `--target stock` is run, so the benchmark module stays importable on Debian Linux (Addendum A1).
- PyObjC imports are permitted only inside the macOS telemetry adapter.
- Darwin-specific dependencies carry `platform_system == "Darwin"` markers even inside the `[macos]` extra.
- Debian CI uses plain `uv sync`, never `uv sync --all-extras`.
- macOS setup uses `uv sync --extra macos`.
- Linux tests must assert that non-backend modules import successfully when `mlx` is absent.
- No benchmark or test may silently download a model. Benchmark execution requires an explicitly supplied cached model path or revision and offline mode.

## 4. M0 Module Responsibilities

```text
src/brim/
├── cli.py
├── config.py
├── backends/
│   ├── base.py
│   ├── mock.py
│   └── mlx_backend.py
├── engine/
│   ├── session.py
│   └── worker.py
├── server/
│   ├── app.py
│   ├── schemas.py
│   └── sse.py
└── telemetry/
    ├── base.py
    ├── macos_mem.py
    └── noop.py
```

Responsibilities:

- `config.py`: validated CLI/environment configuration and safety limits.
- `backends/base.py`: Linux-safe backend protocol and generation event types.
- `mock.py`: deterministic scripted generation, delay, failure, and cancellation behavior.
- `mlx_backend.py`: the only MLX-aware implementation.
- `engine/session.py`: session state, cancellation, queue bookkeeping, and cleanup accounting.
- `engine/worker.py`: sole backend owner and serial M0 execution loop.
- `server/schemas.py`: request validation and non-streaming response contracts.
- `server/sse.py`: SSE framing and terminal-event rules; no per-token Pydantic validation.
- `server/app.py`: FastAPI lifespan, admission, disconnect observation, and routes.
- `telemetry/`: platform-neutral snapshot interface with unavailable fields represented explicitly.

The M0 scheduler is FIFO. LPM and decode-priority scheduling must not be anticipated with M1-specific abstractions.

## 5. Configuration and Safety Limits

Provide these settings through `brim serve` flags with environment-variable equivalents:

| Setting | M0 default | Meaning |
|---|---:|---|
| `--backend` | `mock` | `mock` or `mlx` |
| `--host` | `127.0.0.1` | Bind address |
| `--port` | `8000` | brim HTTP port |
| `--model` | Required for `mlx` | Cached model path or pinned revision |
| `--max-active-sessions` | `1` | Must be `1` in M0 |
| `--max-queued-sessions` | `8` | Waiting sessions, excluding active |
| `--session-buffer-events` | `64` | Bounded outbound events per session |
| `--max-request-bytes` | `1048576` | Reject larger request bodies |
| `--max-context-tokens` | `8192` | Prompt plus requested output ceiling |
| `--default-max-tokens` | `512` | Used when omitted |
| `--max-output-tokens` | `4096` | Request-level upper bound |
| `--mlx-cache-limit-mb` | `1024` | Passed explicitly to `mx.set_cache_limit()` |
| `--heartbeat-seconds` | `15` | SSE comment heartbeat |
| `--shutdown-grace-seconds` | `5` | Grace before running sessions are cancelled |

These are guardrails, not auto-tuning. M0 must not increase context or cache limits based on detected free RAM.

Reject invalid combinations during startup, including nonpositive queue sizes, output/context limits, or an M0 active-session value other than `1`.

## 6. Backend Contract

The backend protocol must remain importable without MLX and expose operations equivalent to:

- Load/prepare backend resources.
- Return static model/capability information.
- Tokenize and preflight a request without running prefill.
- Stream generation events for one prepared session.
- Close backend resources.

Every backend operation, including tokenization and close, runs on the inference worker thread.

Generation events must distinguish:

- Content delta.
- Normal completion with `finish_reason` of `stop` or `length`.
- Available generation statistics.
- Backend failure.

The worker must check session cancellation between generated tokens and before starting queued work.

### 6.1 `MockBackend`

Provide deterministic behavior controlled by tests:

- Fixed token sequences derived from a named fixture, not wall-clock randomness.
- Configurable token and prefill delays.
- Normal `stop` and `length` completion.
- Scriptable failure before the first token and after selected deltas.
- Prompt-token counting suitable for context-limit tests.
- Cancellation and close counters.
- Recording of the executing thread identity.
- No sleeps while holding global engine locks.

Tests must be able to prove that a cancelled mock session stops promptly and that its cleanup path executes exactly once.

### 6.2 `MlxBackend`

At load:

1. Import MLX only inside this module.
2. Apply the configured `mx.set_cache_limit()` before model loading.
3. Load the pinned model/tokenizer through `mlx_lm.load()`.
4. Read `mx.device_info()` and probe `max_recommended_working_set_size`.
5. Record initial memory telemetry.

During generation:

- Render messages with the model tokenizer's chat template and generation prompt.
- Reject prompt plus requested `max_tokens` exceeding the configured context ceiling during preflight.
- Use `stream_generate()` and its `GenerationResponse` deltas and counters.
- Map sampling through the pinned MLX-LM sampler API. Benchmark parity runs use greedy decoding.
- Do not use `BatchGenerator`, private `wired_limit` imports, prompt-cache reuse, custom KV caches, or KV quantization.
- Reject unsupported request features rather than silently ignoring them.

Cleanup, in `finally` paths:

1. Call `.close()` on a live `stream_generate` generator.
2. Ensure pending GPU work has completed with public `mx.synchronize()` semantics where required.
3. Release request-local references only after synchronization.
4. Clear MLX buffer-cache resources on shutdown and after abnormal cancellation/error cleanup where appropriate; do not clear the cache after every successful request merely to make metrics look smaller.

Researcher verified that MLX-LM 0.32.2 generator close unwinds its `wired_limit` context, synchronizes its stream, and restores the previous limit. Runtime disconnect behavior remains an M5 verification item, not a proven fact.

## 7. Engine-Session Lifecycle Contract

### 7.1 States

Each session has a unique ID and follows:

`RECEIVED → ADMITTED → PREPARING → QUEUED → RUNNING → COMPLETING → DONE`

Terminal alternatives:

- `REJECTED`
- `CANCELLED`
- `FAILED`

State transitions and queue accounting must be idempotent. Cleanup executes exactly once regardless of disconnect, backend error, normal completion, or shutdown races.

### 7.2 Admission and preflight

- Admission is FIFO.
- One session may generate; at most eight wait by default.
- If ingress capacity is full, reject before SSE with HTTP `429`, an OpenAI-style error body, and `Retry-After`.
- Oversized bodies receive `413`; schema failures receive `422`; unsupported features and context-limit failures receive a documented `400` or `413` before streaming.
- Tokenization/preflight runs on the worker and returns its result through a thread-safe future before the route commits to a streaming `200`.
- A client disconnect while waiting for admission or preflight marks the session cancelled. The worker must skip it if it has not started.
- Admission counters are decremented on every terminal path.

### 7.3 Backpressure (Addendum A3 — deadlock-free rule)

- Each session has a bounded outbound event queue.
- The worker attempts a non-blocking `put_nowait()` scheduled through `loop.call_soon_threadsafe()`.
- When the queue is full, the worker waits on a `space_available` `threading.Event` with a short timeout (50 ms) while checking cancellation and shutdown; it must never block on an uncancellable async `queue.put()`.
- At most one insertion handoff per session may be outstanding, preventing unbounded event-loop callback growth.
- A full queue pauses generation; it never drops tokens, finishes a session early, or creates an unbounded secondary buffer.
- While paused, the worker periodically checks cancellation and shutdown.
- The event loop must never wait synchronously on the worker.

### 7.4 Disconnect and cancellation

- Every streaming request has explicit disconnect observation; relying only on generator garbage collection is prohibited.
- Queued cancellation removes or tombstones the session so the worker skips it.
- Running cancellation is checked before the next generation step and during outbound backpressure.
- Cancellation enters the same backend cleanup path as normal completion.
- No further SSE data is emitted after local cancellation is observed.
- A cancelled session must not poison the worker; the next queued session must run normally.
- A disconnect watcher failure must fail safe by cancelling the session rather than leaving unbounded GPU work.

### 7.5 Errors

Before response headers are committed:

- Return the appropriate non-200 HTTP status with a sanitized OpenAI-style error object.

After SSE begins:

- Emit one SSE error event containing sanitized `message`, `type`, `code`, and session/correlation ID.
- Do not emit a normal final chunk or `[DONE]` after an error.
- Close the stream and cancel backend work.
- Log stack traces server-side only; never expose model paths, environment values, prompts, or secrets in error responses.
- Recover the worker for subsequent requests unless the failure is explicitly classified as fatal.

### 7.6 Shutdown

1. Stop admitting new sessions; new requests receive `503`.
2. Cancel queued sessions.
3. Allow the active session the configured grace period, then cancel it.
4. Close the active generator and synchronize GPU work.
5. Close the backend and release cache resources.
6. Stop and join the worker within a bounded period.
7. Emit a shutdown error event to connected clients when the stream is still open and delivery remains possible.

Tests must cover shutdown while idle, queued, generating, and backpressured.

## 8. HTTP and SSE Contract

### 8.1 M0 routes

- `POST /v1/chat/completions`
- `GET /v1/models`
- `GET /health`
- `GET /metrics`

### 8.2 Supported chat request subset

Support:

- `model`
- `messages` containing text-only `system`, `user`, and `assistant` messages
- `stream`
- `max_tokens`
- `temperature`
- `top_p`

Reject tools, multimodal parts, response formats, logprobs, multiple completions, and unsupported sampling options explicitly. Do not silently accept a `seed` that cannot be applied with per-request isolation.

### 8.3 Responses

Non-streaming responses return a conventional OpenAI chat-completion object with usage counters when available.

Streaming responses use `text/event-stream` and:

1. An initial chunk containing the assistant role.
2. One content-delta chunk per emitted backend delta.
3. Heartbeat comments such as `: keep-alive` when no data is ready; heartbeats are not OpenAI chunks.
4. One final chunk with `finish_reason` and empty delta on normal completion.
5. A terminal `data: [DONE]` only after normal completion.

Each data frame is exactly one JSON payload followed by a blank line. No per-token response-model validation is allowed.

`/health` reports readiness, backend, model ID, active/queued counts, and recent cleanup failures. `/metrics` uses Prometheus text exposition for session, latency, token, error, and telemetry metrics.

## 9. Telemetry Contract

A snapshot contains:

- Timestamp and platform.
- MLX active bytes.
- MLX cache bytes.
- Active plus cache bytes.
- MLX process-wide peak bytes.
- Metal maximum recommended working-set bytes, if exposed.
- System wired bytes.
- Swap used bytes.
- Available system memory bytes.
- Thermal state, when accessible.

Rules:

- Linux-only unavailable values are `null` in JSON and omitted from Prometheus samples, never reported as zero.
- Label `mx_peak_memory` as process-wide and based on active allocations.
- Do not sum MLX peak with cache memory; peak and cache have different semantics.
- Keep system wired/swap measurements separate from MLX allocator measurements.
- Telemetry probe failure must not terminate generation.
- No prompt, message, or token content may appear in metrics labels.

## 10. Reproducible M5 Benchmark

### 10.1 Fixed configuration

`benchmarks/m0_bench.py` must accept explicit target selection for:

- `brim`: the HTTP/SSE server, normally `127.0.0.1:8000`.
- `stock`: direct pinned `mlx_lm.stream_generate()`.
- `rapid`: Rapid-MLX OpenAI endpoint at `http://127.0.0.1:7659`.

Required controls:

- Cached `qwen3.8-27b-4bit`, with full local revision/commit identifier recorded.
- Identical model and tokenizer for all targets.
- Identical message fixtures, rendered prompt where measurable, output limit, and greedy sampling.
- Fixed prompt fixtures checked into `benchmarks/prompts/m0/` with hashes in the report.
- At least three prompt classes: approximately 128, 2048, and 7168 prompt tokens.
- Exactly 256 requested output tokens for measured generation runs (default).
- Two discarded warm-up runs per target, then ten measured runs per prompt (defaults).
- Targets measured sequentially, never concurrently.
- Separate cold-start measurement from warm runs.
- A sustained decode soak of at least 20 minutes with telemetry sampled every five seconds (default).
- `time.perf_counter_ns()` or equivalent monotonic timing.
- Generation throughput based on token counts, not characters.
- `MlxBackend` and the `stock` target must use identical prompt rendering and tokenization, with no double-BOS drift (Addendum A4).
- CLI override flags `--runs`, `--warmup`, `--max-tokens`, `--soak-minutes`, `--prompt-classes` for fast M5 smoke runs; Section 10.1 counts remain the defaults (Addendum A4).

Rapid preflight must verify its exposed model identity and request behavior. If its sampler or prompt template cannot be aligned, its results remain an explicitly marked reference, not a correctness comparison.

### 10.2 Measurements

For every run record:

- Prompt tokens and generation tokens.
- TTFT.
- End-to-end latency.
- Externally calculated generation tokens/second.
- MLX-reported prompt/generation TPS when available.
- Exact greedy output text for stock and brim.
- MLX active, cache, active-plus-cache, and peak memory.
- System wired, available memory, and swap before/during/after.
- Thermal state before and after.
- Model revision, dependency versions, git commit, OS/chip/RAM, target configuration, and timestamps.

Write both raw JSON samples and a human-readable Markdown summary with median and p95 values. Do not report only averages.

### 10.3 Acceptance gates

M0 passes the M5 performance gate only when:

1. Greedy brim and stock outputs are identical for every correctness fixture with the same model, tokenizer, and configuration.
2. Warm median brim generation throughput is at least **95% of stock** for every fixed prompt class.
3. Warm median brim TTFT overhead over direct stock is no more than **50 ms or 5%, whichever is greater**.
4. No measured run increases system swap usage from its controlled pre-run baseline.
5. The controlled M5 memory run remains within the PRD's **22 GB wired peak** target, with the measurement and any background-load interference disclosed.
6. The sustained soak completes without crash, unbounded queue growth, increasing live-session counts after completion, or new swap.
7. Cancellation and disconnect smoke tests show generator close and GPU synchronization completing before the next session.

Rapid-MLX throughput and TTFT are reported as the external M5 baseline but are not a hard M0 gate; the PRD's hard performance comparison is stock MLX-LM parity.

"Zero swap" and "zero write wear" claims must remain scoped: M0 measures host swap during controlled benchmarks and does not claim control over unrelated system processes.

## 11. Numbered Verification Checklist

### Debian 13 ARM64 CI

1. Run plain `uv sync`; confirm it succeeds without Apple-only packages.
2. Assert `mlx` is absent and all Linux-safe modules import.
3. Run `uv run pytest`; require 100% pass.
4. Verify every recorded backend call executes on the same dedicated worker thread.
5. Verify `/v1/models` and `/health` contracts.
6. Verify non-streaming mock completions, usage, and deterministic output.
7. Verify SSE role, content, finish, `[DONE]`, and heartbeat framing.
8. Verify malformed requests, unsupported features, body limits, and context limits fail before SSE.
9. Verify queue saturation returns `429` without changing active-session count.
10. Verify a slow consumer fills its bounded queue and pauses generation without token loss or unbounded memory growth.
11. Verify disconnect while queued prevents generation and releases admission capacity.
12. Verify disconnect while running cancels promptly, closes the backend stream once, and permits the next session.
13. Verify cancellation while outbound-backpressured does not deadlock.
14. Verify pre-token and mid-token backend failures follow their respective HTTP/SSE error contracts.
15. Verify no `[DONE]` follows an SSE error.
16. Verify normal completion, cancellation, failure, and disconnect each execute cleanup exactly once.
17. Verify worker recovery with a successful request after each nonfatal injected failure.
18. Verify shutdown in idle, queued, running, and backpressured states.
19. Verify Linux telemetry is unknown/`null`, not fabricated zero.
20. Verify metrics contain no request content and no high-cardinality session labels.

### CLI smoke tests

21. Start with `uv run brim serve --backend mock`; exercise streaming and non-streaming requests and terminate cleanly.
22. Start with queue capacity forced to zero/small values and confirm configured validation and `429` behavior.
23. Confirm an invalid `mlx` model fails startup/readiness explicitly rather than silently falling back to mock.
24. Confirm the CLI never loads MLX when `--backend mock` is selected.

### macOS M5 verification

25. Run `uv sync --extra macos` and confirm locked versions.
26. Run the MLX smoke suite with cached `qwen3.8-27b-4bit`.
27. Confirm `mx.device_info()` probing, including graceful behavior if the working-set key is absent.
28. Confirm active/cache/peak and system telemetry are reported independently.
29. Confirm client disconnect closes `stream_generate`, synchronizes, and releases session capacity before the next request.
30. Run `uv run python benchmarks/m0_bench.py` for stock, brim, and Rapid; retain raw JSON and Markdown reports.
31. Require every hard gate in §10.3 to pass before declaring M0 complete.

Linux CI establishes functional correctness only. It must never be represented as verification of Metal cleanup, wired memory, swap, thermal behavior, or M5 performance.

## 12. M0 Deliverables and Exit Criteria

Deliverables:

- The module structure and bounded engine-session lifecycle described above.
- Mock and Darwin-isolated MLX backends.
- OpenAI-compatible M0 routes and telemetry.
- Linux pytest coverage for the lifecycle checklist.
- Fixed benchmark fixtures and reproducible raw/report outputs.
- Documentation of supported request fields, defaults, errors, and benchmark commands.

M0 exits only after:

- Debian CI passes with plain `uv sync`.
- No non-backend module imports MLX.
- No M1 cache or batching implementation has leaked into the spine.
- M5 smoke tests verify deterministic generator cleanup.
- The reproducible benchmark report satisfies all hard gates and includes the Rapid-MLX reference comparison.

## Appendix — Approved Addenda (2026-12-21)

- **A1 (import boundary):** The strict `mlx`/`mlx-lm` import boundary is scoped to `src/brim/` (`mlx_backend.py` only); `benchmarks/m0_bench.py` may lazy-import `mlx`/`mlx_lm` strictly when `--target stock` is run so it stays importable on Debian Linux.
- **A2 (packaging):** Include `[build-system]` (hatchling) and `[project.scripts] brim = "brim.cli:main"` in `pyproject.toml` so `uv sync` installs the `brim` CLI cleanly.
- **A3 (backpressure):** Worker attempts non-blocking `put_nowait` via `loop.call_soon_threadsafe()`; when full, waits on a `space_available` `threading.Event` with a short timeout (50 ms) while checking cancellation/shutdown — never blocks the worker on an uncancellable async `queue.put()`.
- **A4 (benchmark CLI):** Keep §10.1 counts as defaults and add CLI override flags (`--runs`, `--warmup`, `--max-tokens`, `--soak-minutes`, `--prompt-classes`) for fast M5 smoke runs; `MlxBackend` and `stock` must use identical prompt rendering/tokenization (no double-BOS drift).
