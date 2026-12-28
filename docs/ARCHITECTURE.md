# brim — System Architecture (v1.1)

## 1. High-Level 3-Layer Architecture

```text
┌──────────────────────────────────────────────────────────────────────────────┐
│ LAYER 3 (Optional Sidecar — Isolated Outside GPU Hot Path)                   │
│ Toggleable local tool/MCP runtime: rg, fd, web fetch, sandboxed exec         │
└──────────────────────────────────────┬───────────────────────────────────────┘
                                       │ HTTP / SSE (localhost)
┌──────────────────────────────────────▼───────────────────────────────────────┐
│ LAYER 2 (Serving, Grammar & CLI — Python 3.12+ / FastAPI + Rust llguidance)  │
│ • OpenAI (/v1/chat/completions, /v1/models) + Anthropic (/v1/messages)       │
│ • Jump-Forward Grammar Constrained JSON (llguidance / XGrammar-2)            │
│ • Prometheus /metrics + Hardware Auto-Tuner + `brim doctor` / `brim bench`   │
└──────────────────────────────────────┬───────────────────────────────────────┘
                                       │ Transactional Engine API
┌──────────────────────────────────────▼───────────────────────────────────────┐
│ LAYER 1 (Core M5 Runtime — Python MLX Spine + Rust PyO3 Hot-Path Crates)     │
│                                                                              │
│  ┌───────────────────────────┐   ┌────────────────────────────────────────┐  │
│  │ Multi-Agent Scheduler     │   │ Two-Tier Adaptive Speculator (Rust)    │  │
│  │ • LPM Queue w/ Aging      │   │ • Tier 1: Dual Suffix-Tree (~32-64 MB) │  │
│  │ • Decode-Priority Chunked │   │ • Tier 2: Native/Sidecar MTP / DFlash2 │  │
│  │   Prefill (512-tok budget)│   │ • Thermal + Batch Governor (k = 0..K)  │  │
│  │ • 1-Step Async Overlap    │   │ • Transactional Hybrid Rollback        │  │
│  └─────────────┬─────────────┘   └───────────────────┬────────────────────┘  │
│                └──────────────────┬──────────────────┘                       │
│                                   ▼                                          │
│  ┌────────────────────────────────────────────────────────────────────────┐  │
│  │ Unified Memory & Hybrid Cache Manager (Hard Wired-RAM Admission Guard) │  │
│  │ • Paged K8V4 Attention Blocks (CoW, 16-64 tok/page, FP16 boundary)     │  │
│  │ • Fixed FP32/BF16 Gated DeltaNet State Pool (Sparse Boundary Snapshots)│  │
│  │ • Hybrid Radix Prefix Tree + In-RAM System/Repo Pinning                │  │
│  │ • Native VLM Encoder + Vision Feature Cache                            │  │
│  └────────────────────────────────┬───────────────────────────────────────┘  │
│                                   │                                          │
│  ┌────────────────────────────────▼───────────────────────────────────────┐  │
│  │ brim-io (Rust PyO3 Crate — Zero-UBC Direct NVMe Engine)                │  │
│  │ • M2A (Mandatory): Read-Only F_NOCACHE 4-Thread 16 KB pread() PLE/MoE  │  │
│  │   + MFlashKV 3-Part Scheduler (Dedup, 256-512 MB Pin-Locked LRU,       │  │
│  │     Split submit()/complete() Barriers) — 0 TBW Write Wear             │  │
│  │ • M2B (Opt-In, Default OFF): Write-Once Atomic K8V4+DeltaNet Checkpts  │  │
│  │   + Idle-Window Flush + Hard Daily GB Write Cap                        │  │
│  └────────────────────────────────┬───────────────────────────────────────┘  │
│                                   ▼                                          │
│              Apple MLX (Metal 4 / Unified LPDDR5X / M5 GPU)                  │
└──────────────────────────────────────────────────────────────────────────────┘
```

---

## 2. Technology Stack & Air-Gapped VM Boundary

* **Orchestration & Serving:** Python 3.12+ managed via `uv`, using Apple `mlx` / `mlx-lm` for model graphs and Metal dispatch.
* **Compiled Hot Paths (Rust + `PyO3` / `maturin`):**
  * `brim-io`: `F_NOCACHE` / `O_DIRECT` 4-thread `pread()`, MFlashKV scheduler, and M2B atomic checkpoint writer.
  * `brim-spec`: Bounded dual-source Suffix-Tree, adaptive cost governor, and rejection-sampling planner.
  * `llguidance`: Token-level grammar masking with jump-forward span detection.
* **Strict Linux/macOS Isolation Rule (`agent-box` Debian 13 ARM64 VM $\leftrightarrow$ macOS M5):**
  * **Zero top-level `import mlx`** outside `src/brim/backends/mlx_backend.py`.
  * `pyproject.toml` keeps base dependencies 100% Linux-safe and places `mlx` / `mlx-lm` under `[project.optional-dependencies] macos`.
  * `brim-io` abstracts disk I/O behind a single trait: `fcntl(fd, F_NOCACHE, 1)` on macOS and `O_DIRECT` / mock file on Linux.

---

## 3. Memory & Hybrid KV Subsystem

### Apple Silicon Unified Memory Reality
CPU RAM and GPU RAM share the exact same 32 GB LPDDR5X pool ($\sim 153\text{ GB/s}$). There is **no** separate CPU-RAM KV offload tier on macOS; all active working sets live inside a strictly bounded Unified Memory budget ($\le 21\text{–}22\text{ GB}$ wired peak).

### Dual-Pool Hybrid Cache
1. **Attention KV Pool (10 QSA layers in `Qwen4-35B-A3B`):**
   * Sliced into fixed **Paged `K8V4` Blocks** (16–64 tokens/page) with Copy-on-Write reference counting.
   * First 2 and last 2 attention layers stay in FP16/BF16; middle layers use fused Metal `K8V4` kernels.
   * Hard RAM cap (e.g., `--cache-memory-mb 1536` on 32 GB M5).
2. **Gated DeltaNet State Pool (30 linear layers in `Qwen4-35B-A3B`):**
   * Fixed-size FP32/BF16 recurrent matrices (never quantized).
   * **Sparse Boundary Snapshots:** Attached to Radix Tree nodes only at pinned system/repo boundaries, completed turns, or every 4K–8K tokens (capped to 8–12 live snapshots in RAM) to prevent memory bloat.

---

## 4. Multi-Agent Scheduler & 1-Step Async Overlap

* **Queue Ordering:** Longest Prefix Match (LPM) against the Radix Tree with wait-time aging to prevent starvation.
* **Step Packing (Token-Budgeted):** Each GPU step has a fixed token budget (default `512`). Active decode tokens (`BS=1` fast path or 2–4 packed agents) are scheduled first; chunked prefill fills the remaining budget—preventing single-turn Metal scratchpad OOM spikes and keeping fanless thermals smooth.
* **Wired-RAM Admission Guard:** Rejects or queues new concurrent agents if projected wired memory approaches $88\text{–}90\%$ of `recommendedMaxWorkingSetSize`.
* **1-Step Async Overlap:** While the M5 GPU executes step $t+1$ via `mx.async_eval()`, the CPU runs scheduling, Suffix-Tree lookup, `llguidance` masking, and SSE chunk flush for step $t$.

---

## 5. `brim-io`: Zero-UBC Direct NVMe Engine

### M2A: Read-Only PLE / MoE Streamer (Mandatory, $0\text{ TBW}$ Wear)
* Opens static PLE/weight shards strictly `O_RDONLY` with `F_NOCACHE` to bypass macOS's APFS Unified Buffer Cache (UBC).
* **MFlashKV 3-Part Async Scheduler:**
  1. **Batch Deduplication:** Collapses duplicate n-gram row IDs across prefill/verify batches before issuing I/O.
  2. **Lifetime-Locked Bounded LRU (256–512 MB):** Pre-allocated 16 KB-aligned slots with `pin_count` reference locks. Eviction only touches `pin_count == 0` slots; locks release only after the Metal GPU command buffer completes (preventing lazy-eval use-after-free).
  3. **Split `submit()` / `complete()` Barriers:** Computes n-gram row IDs before Layer 0, dispatches 4-thread `pread()` jobs via `submit()`, and awaits `complete()` right before the consuming layer.

### M2B: Wear-Guarded Cold Prefix Checkpoints (Opt-In, Default `OFF`)
* Uses the same `F_NOCACHE` reader with a bounded 64–128 MB staging buffer.
* Writes only immutable, committed full 256-token `K8V4` + aligned DeltaNet checkpoints during GPU-idle tool/approval windows via `.tmp` $\to$ `fsync` $\to$ atomic `rename()`.
* Enforces a 64-byte `(version, model_id, tokenizer_sha256, kv_fmt, crc32)` header and hard `--max-ssd-write-gb-day` auto-readonly circuit breaker.

---

## 6. Two-Tier Adaptive Speculation & Vision

* **Transactional Cache Contract:** `begin_tx() -> verify_forward() -> commit(accepted) | abort()` unifies Radix Prefix Caching, Continuous Batching, `TreeKVCache` (2D causal mask + custom `position_ids`), and DeltaNet $S_0 \dots S_k$ trajectory rollback.
* **Cascade:** Tier-1 CPU Suffix-Tree (0 GPU watts) $\to$ Tier-2 Native/Sidecar MTP or DFlash2 with `p_min` confidence truncation and lossless rejection sampling.
* **Hardware-Calibrated Governor:**
  $$k^* = \arg\max_k \frac{1 + E[\text{accepted}(k)]}{T_{\text{draft}}(k) + T_{\text{verify}}(b, k)}$$
  Dynamically scales $k \in [0, K_{\max}]$ using rolling acceptance EMA $\alpha$, active batch size $b$, and macOS `NSProcessInfo.thermalState`.
* **Vision (VLM):** Modular vision encoder + **Vision Feature Cache** keyed by image hash inside the unified MLX graph.

---

## 7. Repository Layout (Milestone 0 $\to$ M4)

```text
brim/
├── docs/
│   ├── PRD.md                     # Product Requirements Document (v1.0)
│   ├── ARCHITECTURE.md            # System Architecture (v1.0)
│   └── specs/                     # @archie per-milestone specs (M0..M4)
├── crates/                        # Rust PyO3 crates (introduced in M2A / M3)
│   ├── brim-io/                   # F_NOCACHE/O_DIRECT + MFlashKV scheduler
│   └── brim-spec/                 # Dual Suffix-Tree + Adaptive Governor
├── src/brim/
│   ├── cli.py                     # `brim serve`, `brim bench`, `brim doctor`
│   ├── config.py                  # Strict memory/context/SSD-wear guardrails
│   ├── backends/
│   │   ├── base.py                # InferenceBackend Protocol (Linux-safe)
│   │   ├── mock.py                # Deterministic mock streamer (agent-box CI)
│   │   └── mlx_backend.py         # Real macOS Metal/MLX + mx.set_cache_limit
│   ├── server/
│   │   ├── app.py                 # OpenAI/Anthropic HTTP + SSE + /metrics
│   │   └── schemas.py             # Request/Response/SSE delta contracts
│   └── telemetry/
│       └── macos_mem.py           # Wired RAM, swap, thermalState (stubbed on Linux)
├── benchmarks/
│   └── m0_bench.py                # Automated M5 profiler (brim vs Rapid-MLX :7659)
├── tests/                         # 100% runnable inside agent-box Debian VM
└── pyproject.toml                 # uv project (`[macos]` optional extra for mlx)
```

---

# Architecture v1.1 Addendum — Cache Ownership, Memory Safety, and Runtime Governance

**Date:** 2026-12-28
**Status:** Approved (sudo_subho, 2026-12-28)
**Baseline:** M0 merged to `main`; Architecture v1.0 and the [[brim — Architecture & Decision Log]]

This addendum amends v1.0 for M1a and later milestones; all v1.0 text not modified here remains in force.

## 1. M1a ownership boundary

M1a delivers one active `BS=1` sequence using brim-owned cache and execution paths. Upstream `mlx-lm` remains the weight loader and layer library; brim does not fork it or copy its model files.

Ownership is divided into three seams under `src/brim/backends/`:

1. `mlx_cache.py` owns paged attention storage, FP32 Gated DeltaNet state, model-native convolution state, state enumeration, and RAM snapshots.
2. `qwen_adapter.py` owns load-time cache construction and per-instance attention wrappers. It reuses upstream projections, norms, RoPE, recurrent kernels, and model-forward logic.
3. `mlx_engine.py` owns chunked prefill, the one-step asynchronous decode pipeline, cancellation, draining, fork, and restore.

Full attention layers use paged `K8V4` storage except dynamically identified first and last attention layers, which use paged FP16 K/V storage. Recurrent state remains FP32; convolution state initially remains in the model-native activation dtype.

## 2. Numerics and correctness contracts

Three criteria remain separate:

- **State fidelity:** stored pages, recurrent state, convolution state, and snapshot round-trips must be bit-exact.
- **Implementation correctness:** paged attention is compared with dense attention over the same stored tensors. Restored and uninterrupted generation under identical numerics must produce identical greedy tokens.
- **Quantization impact:** `K8V4` versus full FP16 KV is an accuracy measurement, not a universal exact-parity promise.

All logical offsets, lengths, page counts, padding, and capacities are plain Python integers. Per-step lazy `mx.array` arithmetic on metadata is forbidden.

Every persistent mutable MLX array is included in cache-state enumeration. Each decode step schedules the next token, log-probs, and complete post-step state together with `mx.async_eval`. Prefill chunks and snapshot boundaries use synchronous full-state evaluation.

## 3. Paged storage and snapshot semantics

Attention storage uses immutable full pages plus one mutable tail page. Page size is independent of logical token position: RoPE always uses the pre-append Python integer offset, including when a prefill chunk crosses or partially fills pages.

"RAM snapshot" means an evaluated, independent copy of live cache tensors. "SSD persistence" is reserved for M2B and is not part of M1a.

A RAM snapshot is valid only at a quiescent token boundary. Every persistent tensor is copied with `mx.asarray(arr, copy=True)`, followed by synchronous evaluation before source storage can be reused. Snapshot aliases, shallow `state` references, and unevaluated copies are invalid.

Sparse snapshots do not imply arbitrary eviction or speculative rollback. Later milestones must explicitly choose among:

- a complete snapshot at the eviction token;
- replay from the last complete snapshot; or
- retention of live recurrent state.

## 4. One byte ledger, two controllers

Weights, attention pages, quantization metadata, recurrent state, convolution state, snapshots, page metadata, in-flight decode/prefill workspaces, vision state, and future M2A slots are charged to one byte ledger.

Admission is based on aggregate bytes, not agent count. Four agents do not imply four simultaneous 64K contexts. The 64K budget is derived from the loaded model configuration and must include quantization scales/biases, FP16 boundary layers, page metadata, snapshots, allocator rounding, and in-flight work.

Two controllers have separate responsibilities:

- **Memory controller:** hard admission, queueing or rejection, aggregate cache budgets, snapshot eviction, and safe replay. `mx.clear_cache()` is not an active-memory safety mechanism.
- **Thermal controller:** speculation depth, prefill size, batch size, and lane shedding, with hysteresis and cooldown.

The M3 speculation rung may be registered in the governor interface but remains inert until M3. Idle cache clearing is cleanup, not a substitute for admission control.

## 5. M1b and M1b+ boundaries

M1b adds cross-request Radix reuse, packed batching, priority lanes, and the production governor. Cache identity must include exact token IDs, model and tokenizer revisions, KV format, positional configuration, and adapters.

If tool-schema canonicalization is retained, it occurs before tokenization, inference uses that same canonical representation, and the canonicalization rule is versioned. Semantically equivalent but token-distinct prompts never share an entry.

Paused background requests are preferred M2B spill candidates, but SSD writes still wait for permitted idle and wear windows; otherwise the state is dropped and later recomputed.

Thinking-cap closing tokens are treated as ordinary generated tokens: they enter the model cache, client stream, and completion-token accounting. Coalesced SSE must preserve exact aggregated text, parser state, and final flush.

M1b+ Cascade/Split-Prefix Attention remains opt-in, single-token decode only, and disabled during multi-token speculative verification.

## 6. M2A and M2B constraints

Apple Silicon remains two physical tiers: unified memory and `F_NOCACHE` NVMe. No artificial RAM-versus-VRAM split is introduced.

The M2A hot LRU has a hard ceiling allocated by the shared byte ledger. The illustrative 10–18 GB range is not a valid default for the 32 GB M5 target.

"Direct-to-slot zero-copy" means no intermediate bounce buffer, not zero memory traffic. Slots remain pinned until their consuming GPU command buffers complete. Safetensors alignment must be validated; otherwise an aligned packed or slot-read format is required.

M2B remains opt-in, default OFF, and wear-capped. RAM snapshots and SSD persistence are separate subsystems with separate accounting.

## 7. M3 constraints

Suffix-tree confidence alone does not enable speculation at `B >= 2`; measured verification cost and accepted length govern activation. Rollback must not materialize full recurrent-state copies `S0…Sk` for every drafted token.

Vision cache keys include image SHA-256 plus model, encoder, and preprocessing revisions.