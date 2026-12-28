# brim — Product Requirements Document (v1.1)

**Tagline:** *Run 35B+ models to the brim of Apple unified memory. No swap. No fans.*

**Status:** Finalized Baseline (Ready for Milestone 0 Execution)

**Primary Stack:** Python 3.12+ (`uv`) + Apple MLX Spine + Rust (`PyO3` / `maturin`) Hot-Path Crates

---

## 1. Vision & Priorities

`brim` is a local-first Apple Silicon LLM & VLM inference engine engineered around two strict priorities:

1. **Priority 1 (Primary Target — 32 GB Fanless MacBook Air M5):** Deliver maximum local coding, multi-agent, and vision inference performance inside macOS's default **$\sim 24.0\text{ GB}$ dynamic Metal wired GPU ceiling** with **$\le 21\text{–}22\text{ GB}$ wired peak**, **$0.00\text{ GB}$ swap**, controlled fanless thermals, and **near-zero soldered SSD write wear**.
2. **Priority 2 (Wider Audience — 16 GB to 512 GB Macs):** Scale cleanly via a zero-config hardware auto-tuner and portable Rust C-ABI core so 16 GB Airs, 64–128 GB Mac Studios, and future Linux MLX/CUDA systems benefit without compromising the M5 fast path.

---

## 2. Target Hardware & System Invariants

### Primary Host Profile

- **Hardware:** 32 GB MacBook Air M5 (fanless, 10-core CPU/GPU, $\sim 153\text{ GB/s}$ unified LPDDR5X bandwidth, 460 GB soldered NVMe SSD).
- **OS Memory Policy:** Default `iogpu.wired_limit_mb=0` ($\sim 24.0\text{ GB}$ Metal ceiling). `brim` **must never** require `sudo sysctl` overrides to run safely.
- **Allocator Guard:** Query `MTLDevice.recommendedMaxWorkingSetSize` and `os_proc_available_memory()` at startup and enforce an explicit `mx.set_cache_limit()` cap so MLX never hoards freed Metal scratchpads.
- **No Auto-Fit OOM:** Never auto-size context windows to full native model maximums; enforce explicit context and KV byte caps.

### Target Models

- **M0 Smoke-Test & Baseline Model:** Cached `qwen3.8-27b-4bit` ($16.3\text{ GB}$ weights, existing M5 baseline vs. Rapid-MLX `:7659`).
- **Primary v1.0 Target Model:** `Qwen4-35B-A3B` (40 layers: 30 Gated DeltaNet + 10 Qwen Sparse Attention, $\sim 10.7\text{ GB}$ / 20.5B static PLE n-gram table, native MTP, vision).
- **General MLX Compatibility:** `Qwen3.6-35B-A3B`, `Devstral-Small-2-24B`, `Gemma 4`, and standard Hugging Face `mlx-community` checkpoints.

---

## 3. Functional Requirements

### Layer 1: Core M5 Runtime, Memory, Offload, Speculation & Vision

- **FR-1.1 (Dual-Mode Batching):** Provide a lock-free `BS=1` fast path for solo coding plus **Packed Continuous Batching** supporting 2–4 concurrent local agents on 32 GB M5 (auto-scaling to 32+ on 64–512 GB Macs) behind a hard wired-memory admission guard.
- **FR-1.2 (Paged `K8V4` KV & DeltaNet Pool):** Implement paged attention KV blocks (16–64 tokens/page, Copy-on-Write sharing) quantized with asymmetric **TurboQuant `K8V4`** (8-bit Keys, 4-bit Values, fused Metal kernels, FP16 protection on first/last 2 attention layers) alongside a fixed non-quantized FP32/BF16 **Gated DeltaNet** recurrent state pool.
- **FR-1.3 (Hybrid Radix Prefix Cache & Pinning):** Content-addressed Radix Tree over paged `K8V4` blocks with sparse DeltaNet snapshots at turn/branch boundaries, in-RAM system-prompt/repo-map pinning, and per-request matched-prefix logging to detect dynamic prefix poisoning.
- **FR-1.4 (LPM + Decode-Priority Chunked Prefill):** Schedule queued requests by Longest Prefix Match (with anti-starvation aging) and pack every GPU step under a fixed token budget (default 512 tokens) giving decode tokens strict priority while chunked prefill piggybacks on remaining budget.
- **FR-1.5 (1-Step Async Overlap Scheduling):** Overlap CPU scheduling, Radix/Suffix-Tree updates, grammar masking, and SSE framing with GPU execution via `mx.async_eval()`.
- **FR-1.6 (M2A — Zero-Wear `F_NOCACHE` PLE & MoE Offload):** Rust (`PyO3`) `brim-io` crate using 4-thread 16 KB-aligned `F_NOCACHE` `pread()` (macOS) / `O_DIRECT` (Linux) paired with an MFlashKV-inspired 3-part async scheduler (batch row dedup, bounded 256–512 MB hot LRU with `pin_count` lifetime locks, split `submit()`/`complete()` barriers). Drops `Qwen4-35B-A3B` resident RAM from $\sim 33\text{–}35\text{ GB}$ to $\le 21\text{–}22\text{ GB}$ with **$0\text{ TBW}$ SSD write wear**.
- **FR-1.7 (M2B — Opt-In Wear-Guarded Cold Prefix SSD Checkpoints):** Disabled by default (`--ssd-kv-mode off|readonly|selective`). When enabled, persists only committed full 256-token `K8V4` + aligned DeltaNet checkpoints via atomic `.tmp` $\to$ `rename()` with 64-byte `(model, tokenizer_sha256, kv_fmt, crc32)` headers, bounded 64–128 MB staging RAM, idle-window async flushing, $\ge 8\text{K}$ token / $\ge 4$-block threshold, `--max-cache-gb`, and a hard `--max-ssd-write-gb-day 5` auto-readonly cap.
- **FR-1.8 (Two-Tier Adaptive Speculation & Hybrid Rollback):** Rust (`PyO3`) bounded dual-source **Suffix-Tree** ($\sim 32\text{–}64\text{ MB}$, 0 GPU watts) cascading into native/sidecar **MTP** or **DFlash2** with `p_min` confidence truncation, lossless rejection sampling, `TreeKVCache` + DeltaNet $S_0 \dots S_k$ trajectory rollback (working simultaneously with Radix Prefix Caching and Continuous Batching), and a **Thermal + Batch Adaptive Governor** tied to `NSProcessInfo.thermalState` and rolling acceptance EMA $\alpha$.
- **FR-1.9 (Native Vision / VLM Pipeline):** Support multimodal image inputs with **Vision Feature Caching** inside the unified MLX graph so screenshots, UI captures, and diagrams share the same memory ceiling and prefix cache.

### Layer 2: Serving, Observability & Constrained Tool Calling

- **FR-2.1 (API Compatibility):** Local OpenAI (`/v1/chat/completions`, `/v1/models`), Anthropic (`/v1/messages`), `/health`, and Prometheus `/metrics` endpoints with streaming `<think>` and tool-call parsing.
- **FR-2.2 (Jump-Forward Grammar Constrained JSON):** Enforce strict JSON tool schemas via **`llguidance`** (Rust) or **`XGrammar-2`**, supporting grammar fast-forward over deterministic schema spans.
- **FR-2.3 (Zero-Config CLI & Auto-Tuner):** `brim serve`, `brim bench`, `brim doctor` (scans RAM/chip/SSD and recommends zero-swap models), and `brim launch pi|claude|opencode`.

### Layer 3: Optional Built-In Tool / MCP Sidecar

- **FR-3.1 (Isolated Sidecar):** Toggleable local tool runtime (`rg`, `fd`, web fetch, sandboxed execution) kept strictly outside the Metal GPU hot path (OFF by default when serving `Pi` or `agentes.chat`).

---

## 4. Non-Functional Requirements

| Category | Requirement |
| --- | --- |
| **Memory Safety** | Wired Metal peak $\le 22\text{ GB}$ on 32 GB M5; $0.00\text{ GB}$ new swap (`vm.swapusage`); $0\text{ GB}$ APFS UBC bloat during M2A PLE streaming. |
| **SSD Endurance** | M2A PLE offload: strictly `O_RDONLY` ($0\text{ TBW}$). M2B cold KV: default `off`, hard daily GB write cap enforced in code. |
| **Correctness** | Speculative decoding must pass $100\%$ bit-exact greedy parity (`greedy(spec) == greedy(base)`). |
| **Air-Gapped CI** | All non-Metal Python & Rust logic must pass `pytest` and `cargo test` inside `agent-box` (Debian 13 ARM64 VM, zero macOS host mounts). |
| **Telemetry** | `/metrics` must expose wired RAM, `vm.swapusage`, `thermalState`, prefix hit tokens, KV dtype, acceptance rate $\tau$, and daily SSD bytes written. |

---

## 5. Milestone Roadmap & Acceptance Criteria

- **M0 — Spine & M5 Profiler:** OpenAI SSE server, `MockBackend` + `MlxBackend`, `mx.set_cache_limit()`, `macos_mem.py`, and `benchmarks/m0_bench.py`. *Exit Gate:* 100% Linux `pytest` pass; matches stock `mlx-lm` tok/s on `qwen3.8-27b-4bit` with $0.00\text{ GB}$ new swap.
- **M1 — Memory, Radix & Multi-Agent Core:** Paged `K8V4`, DeltaNet state pool, Hybrid Radix Tree + pinning, Packed Continuous Batching (2–4 agents), LPM + chunked prefill, 1-step async overlap. *Exit Gate:* 64K–100K context in $\sim 1\text{–}1.5\text{ GB}$ KV RAM; $< 150\text{ ms}$ warm TTFT; 2–3 concurrent agents under $\le 22\text{ GB}$ wired.
- **M2A — Zero-Wear `F_NOCACHE` PLE & MoE Offload:** Rust `brim-io` crate + MFlashKV 3-part async scheduler + persistent 16 KB-aligned staging ring. *Exit Gate:* `Qwen4-35B-A3B` runs at $\le 21\text{–}22\text{ GB}$ wired, $0.00\text{ GB}$ swap, $0\text{ TBW}$ writes.
- **M2B (Opt-In) — Wear-Guarded Cold Prefix Checkpoints:** Atomic write-once `K8V4` + DeltaNet snapshots with idle flush and daily GB cap. *Exit Gate:* Post-restart 64K TTFT drops from 30–90s to $\sim 150\text{–}300\text{ ms}$; write cap auto-flips to read-only on limit.
- **M3 — Adaptive Speculation & Vision (VLM):** Rust Suffix-Tree $\to$ MTP/DFlash2 cascade, transactional hybrid rollback, thermal/batch governor, VLM + Vision Feature Caching. *Exit Gate:* $100\%$ greedy parity; $1.8\times\text{–}3\times$ coding/diff speedup at `BS=1`; VLM stays under 24 GB cap.
- **M4 — Constrained Tools, Sidecar & Release Polish:** Anthropic `/v1/messages`, `llguidance` jump-forward JSON, optional Layer-3 sidecar, `brim doctor`, hardware auto-tuner. *Exit Gate:* $100\%$ schema-valid tool JSON; clean single-command UX.

---

## 6. Explicit Non-Goals (Scope Guardrails)

1. **No Continuous Write-Through Raw-Slab KV Database (`kv_slab.bin`):** Defeated by APFS Copy-on-Write fragmentation and Time Machine snapshot bloat, burns soldered SSD endurance, and steals 4–8 GiB of staging RAM on 32 GB Macs.
2. **No `LoomKV` / `SplitZip` Exponent Bit-Packing on `K8V4`:** Integer `K8V4` already removes floating-point exponent skew; custom Metal codebook kernels add high complexity for minimal gain.
3. **No `Quest` / `SnapKV` Heuristic Sparse Cold Restore:** Full lossless 64K `K8V4` restore takes $\sim 120\text{ ms}$ on M5 NVMe, heuristic dropping risks missing code symbols, and DeltaNet recurrent states cannot be middle-sliced.
4. **No Mandatory `sysctl iogpu.wired_limit_mb` Hacks or Dual-Model Speculation:** Must run crash-free inside default macOS limits without secondary draft models.

---

# PRD v1.1 Delta — M1a Custom Cache Path (2026-12-28)

**Status:** Approved (sudo_subho, 2026-12-28)
**Baseline:** PRD v1.0 (Finalized Baseline, M0)

M1a does not change the OpenAI-compatible request API or expose cross-request cache reuse. It adds an opt-in custom-cache execution path, a 512-token prefill default for that path, fail-fast context and memory admission, and content-free cache/memory metrics.

`mx.compile` remains experimental and default OFF. SSD persistence remains OFF. Stock M0 behavior remains available as the rollback path.

**Clarified ceilings (M1a):** `max_context_tokens` (default `8192`) remains the HTTP admission ceiling; `custom_cache_max_tokens` (default `65536`) is the cache capacity ceiling. When `--custom-cache` is enabled, startup rejects `max_context_tokens > custom_cache_max_tokens` rather than silently auto-raising either value.