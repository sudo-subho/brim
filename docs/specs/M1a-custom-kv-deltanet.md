# M1a — Custom Paged K8V4 and FP32 Gated DeltaNet Cache

**Document:** `docs/specs/M1a-custom-kv-deltanet.md`
**Milestone:** M1a
**Status:** Approved (sudo_subho, 2026-12-28)
**Implementation owner:** @coder
**Target repository:** `/srv/agent-workspaces/brim`
**Target:** Debian 13 ARM64 CI plus Apple Silicon M5/macOS
**Model:** locally cached `rapid-mlx/Qwen3.8-27B-4bit-MTP-MLX`, full resolved revision recorded at load
**Upstream pins:** `mlx-lm v0.32.2`, `mlx v0.33.0`

## 1. Goal

Deliver a small, provably correct `BS=1` execution path with:

- paged `K8V4` interior attention storage;
- paged FP16 storage on dynamically derived first/last attention layers;
- fixed FP32 Gated DeltaNet recurrent state;
- model-native convolution state;
- 512-token chunked prefill;
- one outstanding asynchronous decode step;
- RAM-only single-sequence snapshot, branch, and restore;
- explicit byte accounting and telemetry; and
- no detectable per-token Metal-resource or RSS growth beyond deliberate cache growth.

The stock M0 path remains available and unchanged unless the custom path is explicitly enabled.

## 2. Non-goals

M1a does not implement:

- Radix trees or cross-request prefix reuse;
- automatic structural-boundary discovery;
- tool-schema canonicalization;
- packed batching, LPM, priority lanes, or arbitrary eviction;
- `trim()`, `is_trimmable()`, `merge()`, `filter()`, `extend()`, or batch-length metadata;
- Cascade/Split-Prefix Attention;
- speculative decoding or recurrent rollback;
- SSD persistence;
- vision caching;
- the production memory/thermal governor;
- thinking-token caps or role-adaptive SSE;
- an MLX or `mlx-lm` fork;
- copied upstream model files;
- a custom MLX allocator-instrumentation build; or
- production enablement of `mx.compile`.

Non-greedy generation remains supported for ordinary inference, but deterministic greedy generation is the M1a fork/restore correctness contract. Checkpointing stateful RNG/sampler implementations is outside M1a; attempting a non-greedy branch restore must fail explicitly rather than silently reuse RNG state.

## 3. Locked upstream constraints

The implementation follows the verified pinned behavior:

- Stock decode evaluates token/log-prob outputs, not every persistent cache-state array.
- Evaluating `next_y` does not guarantee evaluation of all recurrent or metadata state.
- `mx.clear_cache()` cannot release live leaked graph objects.
- `ArraysCache.state` returns references, not independent snapshots.
- Stock quantized KV uses symmetric K/V quantization and cannot implement `K8V4`.
- `mx.compile` captures array leaves only; Python integers and `None` are not mutable captured state.
- Shape, rank, dtype, or captured-array-count changes may trigger recompilation.
- `shapeless=True` is forbidden for paged masks, indexing, reshapes, and partial pages.
- Gated DeltaNet computes with FP32 local state and returns persistent state in the input state's dtype.
- Stock recurrent state is FP32; convolution state uses `inputs.dtype`.

Relevant pinned references:

- `mlx_lm/generate.py`: https://github.com/ml-explore/mlx-lm/blob/v0.32.2/mlx_lm/generate.py
- `mlx_lm/models/cache.py`: https://github.com/ml-explore/mlx-lm/blob/v0.32.2/mlx_lm/models/cache.py
- `mlx_lm/models/base.py`: https://github.com/ml-explore/mlx-lm/blob/v0.32.2/mlx_lm/models/base.py
- `mlx_lm/models/qwen3_5.py`: https://github.com/ml-explore/mlx-lm/blob/v0.32.2/mlx_lm/models/qwen3_5.py
- `mlx_lm/models/qwen3_next.py`: https://github.com/ml-explore/mlx-lm/blob/v0.32.2/mlx_lm/models/qwen3_next.py
- `mlx_lm/models/gated_delta.py`: https://github.com/ml-explore/mlx-lm/blob/v0.32.2/mlx_lm/models/gated_delta.py
- `mx.compile`: https://github.com/ml-explore/mlx/blob/v0.33.0/docs/src/usage/compile.rst
- Memory management: https://github.com/ml-explore/mlx/blob/v0.33.0/docs/src/python/memory_management.rst
- Open cache-state issues: https://github.com/ml-explore/mlx-lm/issues/1845 and https://github.com/ml-explore/mlx-lm/issues/1871

## 4. Exact file tree

### Create

```text
src/brim/
├── backends/
│   ├── mlx_cache.py
│   ├── mlx_engine.py
│   └── qwen_adapter.py
├── engine/
│   ├── cache_layout.py
│   ├── cache_types.py
│   ├── decode_scheduler.py
│   ├── memory_ledger.py
│   └── snapshot.py
└── telemetry/
    └── m1a_metrics.py

tests/
├── macos/
│   ├── test_m1a_handle_stress.py
│   ├── test_m1a_long_context.py
│   ├── test_m1a_numerics.py
│   └── test_m1a_snapshot_parity.py
├── test_m1a_cache_layout.py
├── test_m1a_decode_scheduler.py
├── test_m1a_import_isolation.py
├── test_m1a_memory_ledger.py
└── test_m1a_snapshot_manifest.py

benchmarks/
└── m1a_bench.py
```

### Modify

```text
src/brim/backends/mlx_backend.py
src/brim/config.py
src/brim/engine/worker.py
docs/ARCHITECTURE.md
docs/PRD.md
```

### Delete

None.

### Import-isolation rule

Only these source modules may import `mlx` or `mlx_lm`:

```text
src/brim/backends/mlx_backend.py
src/brim/backends/mlx_cache.py
src/brim/backends/mlx_engine.py
src/brim/backends/qwen_adapter.py
```

`src/brim/backends/__init__.py` must not eagerly import them. All new `engine/` and `telemetry/` modules are pure Python and importable on Debian without MLX installed.

An AST-based CI test must enforce this rule rather than relying on review.

## 5. Configuration

Add these configuration fields and corresponding CLI options:

| Field | CLI | Default | Constraint |
|---|---|---:|---|
| `custom_cache` | `--custom-cache` | `False` | Enables the M1a path |
| `custom_cache_max_tokens` | `--custom-cache-max-tokens` | `65536` | Positive; includes prompt and generated tokens |
| `kv_page_size_tokens` | `--kv-page-size` | `512` | Positive integer |
| `kv_group_size` | `--kv-group-size` | `64` | Must divide supported head dimensions |
| `kv_attention_path` | `--kv-attention-path` | `paged` | `paged` or `reference` |
| `experimental_compile_decode` | `--experimental-compile-decode` | `False` | Requires `shapeless=False` |

When `custom_cache=True`, the existing prefill setting defaults to `512`; an explicit existing `--prefill-step-size` still wins. Stock-path defaults are not changed.

Startup validation rejects:

- empty or unresolved model revision;
- unsupported `model_type`;
- missing hybrid-layer layout information;
- incompatible head dimensions/group size;
- page size or context values that overflow address calculations;
- `experimental_compile_decode=True` with an incompatible implementation path; and
- insufficient ledger capacity before model or sequence allocation.

No configuration writes to `sysctl`, enables SSD offload, or changes M0's memory-limit behavior.

## 6. Pure-Python layout and error contracts

### `engine/cache_types.py`

```python
@dataclass(frozen=True)
class AttentionLayout:
    layer_index: int
    storage: Literal["k8v4", "fp16"]
    num_query_heads: int
    num_kv_heads: int
    head_dim_k: int
    head_dim_v: int
    group_size: int


@dataclass(frozen=True)
class DeltaNetLayout:
    layer_index: int
    num_value_heads: int
    head_dim_k: int
    head_dim_v: int
    conv_dim: int
    conv_kernel_size: int
    conv_dtype_bytes: int


@dataclass(frozen=True)
class ModelCacheLayout:
    model_id: str
    model_revision: str
    model_type: str
    attention_layers: tuple[AttentionLayout, ...]
    deltanet_layers: tuple[DeltaNetLayout, ...]
    vocab_size: int
    logits_dtype_bytes: int
```

Errors:

```python
class CacheError(Exception): ...
class CacheCapacityError(CacheError): ...
class CacheLayoutError(CacheError): ...
class SnapshotError(CacheError): ...
class SnapshotMismatchError(SnapshotError): ...
class SnapshotUnsupportedError(SnapshotError): ...
class MemoryAdmissionError(CacheError): ...
class EngineStateError(CacheError): ...
```

Messages may include dimensions, offsets, capacities, and byte counts. They must not include prompt text or token IDs.

### `engine/cache_layout.py`

```python
def derive_model_layout(
    config: Mapping[str, object],
    *,
    model_id: str,
    resolved_revision: str,
) -> ModelCacheLayout: ...

def attention_layer_indices(config: Mapping[str, object]) -> tuple[int, ...]: ...

def validate_layout(layout: ModelCacheLayout, *, group_size: int) -> None: ...

def layout_digest(layout: ModelCacheLayout) -> str: ...
```

Requirements:

- Derive all layer counts and dimensions from local `model.args`/`config.json`.
- Do not hardcode 64 layers, 48 recurrent layers, 16 attention layers, head counts, or head dimensions.
- Verify `model_type == "qwen3_5"` for this M1a target.
- Identify full-attention layers from the model's actual hybrid pattern.
- Assign FP16 storage to `attention_indices[0]` and `attention_indices[-1]`.
- If only one attention layer exists, that layer is FP16.
- All other attention layers use `K8V4`.
- Fail if dimensions needed by the quantizer are unsupported; do not silently pad head dimensions.
- `layout_digest` is SHA-256 over canonical JSON containing every layout field and the cache-format version.

### Page addressing

Pure page-planning functions must cover:

```python
@dataclass(frozen=True)
class PageAddress:
    page_index: int
    token_offset: int


def locate_token(logical_index: int, *, page_size: int) -> PageAddress: ...

def append_plan(
    offset: int,
    new_tokens: int,
    *,
    page_size: int,
    max_tokens: int,
) -> tuple[PageAddress, ...]: ...
```

`append_plan` rejects `new_tokens < 0`, negative offsets, and `offset + new_tokens > max_tokens` before any MLX allocation.

## 7. Cache contracts

### 7.1 `BrimPagedKVCache`

```python
class BrimPagedKVCache:
    def __init__(
        self,
        layout: AttentionLayout,
        *,
        page_size: int,
        max_tokens: int,
    ) -> None: ...

    @property
    def offset(self) -> int: ...

    @property
    def state(self) -> tuple[object, ...]: ...

    def state_arrays(self) -> tuple[mx.array, ...]: ...

    def named_state_arrays(self) -> tuple[tuple[str, mx.array], ...]: ...

    def update_and_fetch(
        self,
        keys: mx.array,
        values: mx.array,
    ) -> PagedKVView: ...

    def make_mask(
        self,
        N: int,
        return_array: bool = False,
        window_size: int | None = None,
    ) -> mx.array | None: ...

    def empty(self) -> bool: ...

    def nbytes(self) -> int: ...

    def snapshot(self) -> LayerSnapshot: ...

    def restore(self, snapshot: LayerSnapshot) -> None: ...
```

Invariants:

- `offset` is always a Python `int`.
- `.bits`, `.kv_bits`, and `to_quantized()` are not defined.
- `state` is a live compatibility view, never a snapshot.
- `named_state_arrays()` has stable layer-qualified names and no duplicate arrays.
- Full pages are never modified after completion.
- Only the tail page is replaced during append.
- Adding a token within a page does not increase the number of persistent page arrays.
- Page allocation occurs only when a new page is required.
- All quantization scales and biases are persistent state and counted in `nbytes`.
- `nbytes()` uses actual MLX buffer sizes where available, not only logical element counts.
- `update_and_fetch` validates batch size 1, head dimensions, dtype, and token count.
- `window_size` other than `None` raises `CacheLayoutError` in M1a.

`PagedKVView` contains:

```python
@dataclass(frozen=True)
class PagedKVView:
    query_offset: int
    total_tokens: int
    pages: tuple[PageRef, ...]
```

Each `PageRef` contains the page's K/V arrays and a Python `valid_tokens` count. Page tables and valid lengths are not MLX arrays.

#### Quantized pages

For interior layers:

- K uses 8-bit quantization.
- V uses 4-bit quantization.
- Both use the configured group size along their feature dimension.
- Quantization occurs after RoPE for K.
- Packed values, scales, and biases are retained exactly as produced by the pinned MLX quantization operations.
- No symmetric stock `QuantizedKVCache` or stock quantized-SDPA dispatch is used.

For boundary layers:

- K and V are stored as FP16.
- No quantization metadata is fabricated.
- The same paged-attention implementation handles FP16 pages.

#### Masks

`make_mask` is called before the representative attention cache appends the current chunk.

- For `N == 1`, return `None`; the single query attends to every valid token through `total_tokens`.
- For `N > 1`, return an explicit boolean mask of logical shape `[N, offset + N]`.
- Past valid tokens are visible.
- Within the new chunk, query position `i` may attend only to new positions `<= i`.
- Padding and unused page capacity are never exposed as valid keys.
- The paged path never relies on the string `"causal"`.

### 7.2 `BrimDeltaNetCache`

```python
class BrimDeltaNetCache:
    def __init__(self, layout: DeltaNetLayout) -> None: ...

    @property
    def offset(self) -> int: ...

    @property
    def state(self) -> tuple[object, ...]: ...

    def state_arrays(self) -> tuple[mx.array, ...]: ...

    def named_state_arrays(self) -> tuple[tuple[str, mx.array], ...]: ...

    def __getitem__(self, index: int) -> mx.array | None: ...

    def __setitem__(self, index: int, value: mx.array | None) -> None: ...

    def advance(self, N: int) -> None: ...

    def make_mask(self, N: int) -> None: ...

    def empty(self) -> bool: ...

    def nbytes(self) -> int: ...

    def snapshot(self) -> LayerSnapshot: ...

    def restore(self, snapshot: LayerSnapshot) -> None: ...
```

Invariants:

- Index `0` is convolution state.
- Index `1` is recurrent state.
- Recurrent state has logical layout `[1, Hv, Dv, Dk]` and dtype `mx.float32`.
- Convolution state has logical layout `[1, conv_kernel_size - 1, conv_dim]`.
- Convolution dtype remains the model-native activation dtype.
- A non-FP32 recurrent state causes a loud `CacheLayoutError`; it is never silently downcast or accepted.
- `advance(N)` performs only validated Python-integer addition.
- No `left_padding`, `lengths`, or lazy per-step metadata arrays exist.
- `make_mask(N)` accepts the one-argument `create_ssm_mask` call and returns `None` for unpadded `BS=1`.
- `__getitem__` and `state` return live references; snapshot methods never use them as copy substitutes.

### 7.3 Whole-sequence helpers

```python
def validate_cache_offsets(
    caches: Sequence[BrimPagedKVCache | BrimDeltaNetCache],
) -> int: ...

def cache_state_arrays(
    caches: Sequence[BrimPagedKVCache | BrimDeltaNetCache],
) -> tuple[mx.array, ...]: ...

def cache_nbytes(
    caches: Sequence[BrimPagedKVCache | BrimDeltaNetCache],
) -> Mapping[str, int]: ...
```

`validate_cache_offsets` fails if any layer differs from the sequence's logical token count.

## 8. `qwen_adapter.py` contract

```python
class BrimQwenAdapter:
    def __init__(
        self,
        model: object,
        *,
        raw_config: Mapping[str, object],
        model_id: str,
        resolved_revision: str,
    ) -> None: ...

    @property
    def layout(self) -> ModelCacheLayout: ...

    def make_cache(
        self,
        *,
        max_tokens: int,
        page_size: int,
        group_size: int,
    ) -> list[BrimPagedKVCache | BrimDeltaNetCache]: ...

    def forward(
        self,
        tokens: mx.array,
        cache: Sequence[BrimPagedKVCache | BrimDeltaNetCache],
    ) -> mx.array: ...
```

Requirements:

- Weight loading stays in `mlx_backend.py`.
- The adapter wraps only full-attention modules on the loaded model instance.
- It does not globally monkey-patch upstream classes.
- It reuses the upstream model-forward path, embeddings, projections, norms, RoPE, output projection, recurrent layer, and final logits path.
- The attention wrapper preserves upstream projection/norm/RoPE order and replaces only the cache-read plus attention-computation seam.
- The custom path never calls stock `scaled_dot_product_attention` with a `BrimPagedKVCache`.
- The adapter never advances caches independently of the pinned model/cache protocol.
- Before forward, all cache offsets equal `O`.
- After forwarding `N` tokens, all cache offsets equal `O + N`.
- `forward` returns logits; sampling remains outside the adapter.

### Shared masks

The stock model builds one `fa_mask` from a representative attention cache and one `ssm_mask` from a representative recurrent cache.

This is valid in M1a because:

- there is exactly one sequence;
- all layers have the same logical offset;
- there is no left padding;
- every attention layer receives the same query and key logical positions; and
- FP16 versus `K8V4` changes storage, not mask validity.

The representative mask is constructed before any attention-layer append. The adapter verifies offset consistency so a layer-specific offset drift fails immediately.

### RoPE and partial pages

For every attention layer:

1. Read `cache.offset` as Python integer `O`.
2. Apply RoPE to Q and K with offset `O`.
3. Append transformed K and unmodified V to pages.
4. Attend using logical positions, not physical page indices.

A partial page changes only physical validity. It never resets, advances twice, or otherwise alters RoPE positions.

## 9. Paged-attention contract

```python
def paged_attention(
    queries: mx.array,
    view: PagedKVView,
    *,
    mask: mx.array | None,
    scale: float,
    storage: Literal["k8v4", "fp16"],
) -> mx.array: ...
```

The initial production implementation uses ordinary MLX operations and online softmax across pages:

1. Process pages in logical order.
2. Materialize at most one page's K/V working representation at a time.
3. Compute QK scores for valid page tokens only.
4. Apply the shared causal/valid mask.
5. Update running maximum, normalizer, and weighted-value accumulator.
6. Merge the page into the running output.
7. Return output in the model's expected layout and activation dtype.

Softmax normalization and accumulators use FP32 where needed to avoid unnecessary numerical drift. GQA head mapping must not materialize an avoidable expanded dense KV tensor.

A `reference` path may dequantize and concatenate the same stored pages for short differential tests. It is not the 64K production path and must be clearly labeled as memory-intensive.

No fused Metal kernel or full-step compilation is required for M1a approval.

## 10. Snapshot manifest and restore

### `engine/snapshot.py`

```python
@dataclass(frozen=True)
class SnapshotManifest:
    format_version: int
    model_id: str
    model_revision: str
    layout_digest: str
    token_count: int
    page_size: int
    group_size: int
    token_digest: str
```

`token_digest` is SHA-256 over the exact token-ID sequence in a defined little-endian representation. Token IDs and digests are never emitted to logs or metrics.

The MLX-side `SequenceSnapshot` contains:

- the manifest;
- exact token IDs;
- the next decode input token, when one exists;
- per-layer independent array copies;
- each tensor's shape and dtype; and
- per-pool snapshot byte counts.

### Snapshot procedure

A snapshot is legal only in scheduler state `READY`.

1. Stop scheduling new decode work.
2. Drain any outstanding token, log-probs, and complete state.
3. Validate all cache offsets against `token_count`.
4. Reserve snapshot memory in the ledger.
5. Copy every persistent tensor using `mx.asarray(arr, copy=True)`.
6. Execute synchronous `mx.eval` on every copy.
7. Validate copied shapes and dtypes.
8. Publish the immutable `SequenceSnapshot`.
9. Only then permit source-page reuse or new decode work.

If any allocation or evaluation fails, partially copied arrays are released, the reservation is rolled back, and no snapshot is published.

### Restore procedure

1. Require an idle/drained engine.
2. Verify model ID, full revision, layout digest, page size, group size, and format version.
2. Verify token count and per-layer manifest consistency.
4. Reserve restore memory.
5. Deep-copy snapshot arrays again so the snapshot remains reusable for multiple branches.
6. Synchronously evaluate restored arrays.
7. Install per-layer state and Python offsets.
8. Validate every cache offset.
9. Restore the next decode input token.
10. Atomically replace current sequence state.

Restore into a different model instance, layout, or revision raises `SnapshotMismatchError`. Restore with unsupported stateful sampler/RNG state raises `SnapshotUnsupportedError`.

Snapshots are same-process, RAM-only objects. M1a provides no disk serializer or public HTTP snapshot endpoint.

## 11. Decode scheduler and engine

### `engine/decode_scheduler.py`

Pure-Python states:

```text
IDLE
PREFILLING
READY
DECODE_STEP_PENDING
DRAINING
CLOSED
FAILED
```

Legal snapshot: `READY` only.
Legal new decode step: `READY` only.
Maximum outstanding decode steps: exactly one.

Cancellation, disconnect, snapshot, restore, and shutdown all pass through `DRAINING` when work is outstanding.

The scheduler has no MLX imports. Its tests use fake evaluation and state callbacks.

### `backends/mlx_engine.py`

```python
class BrimMlxEngine:
    def __init__(
        self,
        adapter: BrimQwenAdapter,
        *,
        max_tokens: int,
        page_size: int,
        group_size: int,
        prefill_step_size: int = 512,
        kv_attention_path: Literal["paged", "reference"] = "paged",
        experimental_compile_decode: bool = False,
        ledger: MemoryLedger,
        metrics: M1aMetrics,
    ) -> None: ...

    def generate(
        self,
        token_ids: Sequence[int],
        *,
        max_new_tokens: int,
        sampler: object,
        logits_processors: Sequence[object],
        cancel: threading.Event,
    ) -> Iterator[tuple[int, mx.array]]: ...

    def snapshot(self) -> SequenceSnapshot: ...

    def restore(self, snapshot: SequenceSnapshot) -> None: ...

    def drain(self) -> None: ...

    def close(self) -> None: ...
```

`generate` is non-reentrant. Empty prompts, invalid token counts, context overflow, and calls after close fail before model execution.

### Chunked prefill

For each prompt chunk of at most 512 tokens:

1. Check cancellation.
2. Build the shared masks through the stock model path.
3. Run adapter forward.
4. Execute:

   ```python
   mx.eval(logits, *cache_state_arrays(caches))
   ```

5. Validate offsets.
6. Release chunk-local references before proceeding.

The final prompt logits produce the first sampled token. Cancellation between chunks completes the current synchronous chunk, then exits without starting another.

### One-step decode pipeline

Conceptually:

```python
# Illustrative scheduling contract, not a standalone implementation.
next_y, next_logprobs = decode_step(y)
post_step_state = cache_state_arrays(caches)

mx.async_eval(next_y, next_logprobs, *post_step_state)

# Only now yield the preceding token for detokenization/SSE.
yield current_token, current_logprobs
```

Requirements:

- Exactly one outstanding step.
- Complete post-step persistent state is scheduled with the outputs.
- Unchanged, already evaluated pages may be reused without copying or recomputation.
- Newly allocated pages join the state enumeration immediately.
- No Python detokenization, SSE serialization, metrics update, or logging occurs before the next step has been scheduled.
- Log-prob arrays are not materialized earlier than required by the existing sampler/output path.
- No per-step Python offset is converted to `mx.array`.

### Cancellation, disconnect, and shutdown

MLX asynchronous evaluation does not provide a request-cancellation handle in this design. Cancellation is therefore cooperative:

1. Set the cancellation event.
2. Stop scheduling new work.
3. Drain the outstanding token, log-probs, and complete state synchronously.
4. Discard drained outputs for a cancelled request.
5. Release sequence references and ledger reservations.
6. Mark the request complete with the existing disconnect/cancellation semantics.

`drain()` and `close()` are idempotent. Shutdown must not return while a sequence remains in `DECODE_STEP_PENDING`. Drain failures mark the engine `FAILED`, increment telemetry, and prevent cache reuse.

### Experimental compilation

When enabled:

- Compile only the fixed one-token decode shape.
- Use explicit array-only `inputs=` and `outputs=`.
- Keep offsets, lengths, page counts, layer indices, and capacities outside capture as Python integers.
- Use `shapeless=False`.
- Keep chunked prefill eager.
- Rebuild the compiled state when page allocation changes the captured array count or when any shape/rank/dtype changes.
- Never mutate a Python integer during tracing and expect it to update at runtime.
- Record recompilations and fallbacks.
- Run the same correctness suite with compilation ON and OFF.

Compilation performance is measured, but no M1a correctness gate depends on it.

## 12. Byte ledger

### `engine/memory_ledger.py`

```python
class MemoryLedger:
    def __init__(
        self,
        *,
        hard_budget_bytes: int,
        host_reserve_bytes: int,
    ) -> None: ...

    def register_weights(self, bytes_: int) -> None: ...

    def reserve_sequence(
        self,
        layout: ModelCacheLayout,
        *,
        max_tokens: int,
        page_size: int,
        prefill_step_size: int,
    ) -> Reservation: ...

    def reserve_snapshot(self, bytes_: int) -> Reservation: ...

    def release(self, reservation: Reservation) -> None: ...

    def current(self) -> LedgerSnapshot: ...
```

A sequence reservation is worst-case for its configured context; live metrics separately report actual allocated bytes.

For each attention layer, worst-case per-token storage is derived from:

```text
K8:
  packed K bits
  + K scales and biases per quantization group

V4:
  packed V bits
  + V scales and biases per quantization group

FP16 edge layer:
  2 bytes × (head_dim_k + head_dim_v) per KV head
```

The sequence reservation includes:

```text
attention pages and quantization metadata
+ page tables and allocator-rounding allowance
+ FP32 recurrent state
+ model-native convolution state
+ maximum prefill/decode workspace
+ logits and log-prob outputs
+ one outstanding decode step
+ registered snapshots
```

Workspace estimation is based on the actual one-page-at-a-time algorithm, including score, mask, softmax, accumulator, logits, and output buffers. It must be updated if the implementation changes. Unknown workspace may not be silently treated as zero.

Admission fails before GPU allocation when the reservation would exceed the hard budget or the existing conservative available-memory check. Snapshot admission follows the same rule.

Pool names:

```text
weights
attention
deltanet
conv
page_metadata
snapshots
in_flight
mlx_cache
vision
m2a_slots
```

`vision` and `m2a_slots` are zero in M1a; their presence prevents later milestones from spending unaccounted headroom.

## 13. Metrics

### `telemetry/m1a_metrics.py`

Expose at least:

```text
brim_m1a_attention_live_bytes
brim_m1a_attention_reserved_bytes
brim_m1a_deltanet_bytes
brim_m1a_conv_bytes
brim_m1a_page_metadata_bytes
brim_m1a_snapshot_bytes
brim_m1a_in_flight_reserved_bytes
brim_m1a_pages_full
brim_m1a_tail_pages
brim_m1a_cache_tokens
brim_m1a_snapshots_live
brim_m1a_prefill_chunks_total
brim_m1a_decode_steps_total
brim_m1a_decode_steps_in_flight
brim_m1a_cancellations_total
brim_m1a_drains_total
brim_m1a_drain_failures_total
brim_m1a_snapshots_total
brim_m1a_restores_total
brim_m1a_admission_rejections_total{pool=...}
brim_m1a_compile_recompilations_total
brim_m1a_compile_fallbacks_total
```

These join the existing MLX active/cache/peak memory, process RSS, wired-memory, available-memory, and swap telemetry.

Rules:

- No prompt, token, snapshot digest, request-ID, or other high-cardinality labels.
- `decode_steps_in_flight` must be `0` after every drain.
- Live cache bytes must reconcile with the cache classes' own byte reports.
- Reserved and live values are distinct.
- Linux-unknown values remain unknown rather than fabricated zeros.

## 14. Edge cases and security risks

1. **Prompt exactly at context capacity:** generation requiring another token fails before allocation.
2. **Chunk ending at a page boundary:** the completed page becomes immutable; no empty phantom tail is exposed.
3. **Chunk crossing several pages:** every page receives the correct logical positions and causal mask.
4. **One-token decode after partial prefill page:** the existing tail is updated without changing RoPE or page validity.
5. **Single attention layer:** it is both first and last and therefore FP16.
6. **Unexpected recurrent dtype:** fail loudly; never cast snapshots down.
7. **Snapshot during outstanding decode:** drain first; snapshot never captures aliases or partial state.
8. **Restore mismatch:** reject before replacing live state.
9. **Allocation failure during snapshot/restore:** release partial copies and roll back reservations.
10. **Client disconnect during prefill:** finish the current synchronous chunk, then release.
11. **Client disconnect during decode:** schedule nothing new; drain and discard.
12. **Repeated close/drain:** no duplicate release or negative ledger accounting.
13. **Concurrent generate/snapshot calls:** reject with `EngineStateError`; no data races.
14. **Compile after page growth:** rebuild capture; never reuse an incompatible compiled state container.
15. **Error-message privacy:** dimensions and byte counts are allowed; prompts and token IDs are not.
16. **Reference path at 64K:** reject or require explicit test-only override to avoid dense-KV memory exhaustion.
17. **Unsupported artifact:** fail before wrapping layers or allocating caches.
18. **No hidden persistence:** M1a writes no snapshots, model files, or cache data to disk.

## 15. New dependencies

None.

The implementation uses the existing pinned `mlx 0.33.0`, `mlx-lm 0.32.2`, Python 3.12+, and existing test tooling. No MLX fork, Rust crate, daemon, Docker service, or additional package is introduced.

## 16. Three-tier test and exit-gate plan

All commands below are specifications for later execution; they were not run during this review.

### Tier 1 — Debian 13 ARM64 CI

Run:

```bash
uv sync
uv run pytest -q
```

Required results:

1. All pre-existing tests remain green.
2. All new pure-Python tests pass without `mlx` or `mlx_lm` installed.
3. macOS/MLX tests are explicitly skipped by platform/capability markers; no failure is hidden by an unconditional skip.

Focused checks:

```bash
uv run pytest -q tests/test_m1a_import_isolation.py
uv run pytest -q tests/test_m1a_cache_layout.py
uv run pytest -q tests/test_m1a_decode_scheduler.py
uv run pytest -q tests/test_m1a_memory_ledger.py
uv run pytest -q tests/test_m1a_snapshot_manifest.py
```

Coverage must prove:

- no forbidden MLX imports outside the four allowed backend modules;
- dynamic first/last attention-layer derivation;
- page plans at `0`, `1`, `511`, `512`, `513`, and 64K boundaries with the configured page size;
- rejection before allocation on context overflow;
- bit-stable manifest canonicalization;
- token digest changes when any token changes;
- model/layout mismatch rejection;
- snapshot legality only in `READY`;
- one outstanding decode step maximum;
- cancellation/disconnect/shutdown drain transitions;
- idempotent close and reservation release;
- per-pool reservation arithmetic;
- no negative or double-released reservations; and
- no fabricated Linux memory values.

Debian success validates architecture and state machines only. It is not evidence of Metal numerics.

### Tier 2 — M5 correctness

Run on the M5 with the local model and full resolved revision supplied through the benchmark/test environment:

```bash
BRIM_RUN_M5_TESTS=1 uv run pytest -q tests/macos/test_m1a_numerics.py
BRIM_RUN_M5_TESTS=1 uv run pytest -q tests/macos/test_m1a_snapshot_parity.py
BRIM_RUN_M5_TESTS=1 uv run pytest -q tests/macos/test_m1a_long_context.py
```

#### Gate 2.1 — Artifact and layout

- The loader resolves and records the full local revision.
- `model_type` is verified as `qwen3_5`.
- Runtime layer indices and dimensions equal the derived layout.
- Exactly the first and last full-attention layers use FP16 storage.
- All other attention layers use `K8V4`.
- No custom cache exposes `.bits` or `to_quantized()`.

#### Gate 2.2 — Snapshot bit fidelity

For every persistent tensor:

- shape and dtype match;
- `mx.array_equal` succeeds after snapshot and restore;
- packed K/V values, scales, and biases match bit-exactly;
- FP32 recurrent state matches bit-exactly;
- convolution state matches bit-exactly in its native dtype; and
- repeated restores from one snapshot produce identical restored state.

Fork cases include prompt end, mid-page, exact page boundary, and immediately after page crossing.

#### Gate 2.3 — Restored versus uninterrupted generation

Under identical custom-cache numerics and greedy decoding:

- restored and uninterrupted branches generate identical token IDs for at least 256 tokens;
- compared log-probs are bit-identical on the deterministic test path;
- no source-page mutation changes an existing snapshot; and
- two restored branches from the same snapshot produce identical output.

A tolerance must not be introduced to conceal a defective restore.

#### Gate 2.4 — Paged-attention implementation accuracy

Compare paged attention with dense attention over exactly the same stored K/V:

- FP16 pages versus dense FP16 K/V;
- `K8V4` pages versus dense dequantization of those same packed pages;
- decode and chunked prefill;
- page-crossing chunks;
- partial pages;
- GQA head mapping;
- RoPE offsets; and
- final logits and greedy token selection.

Proposed implementation tolerances are `rtol=1e-4`, `atol=1e-5` for floating outputs, plus exact greedy-token equality on the fixed suite. These are engineering acceptance thresholds, not upstream guarantees.

#### Gate 2.5 — Quantization impact, reported separately

On a fixed teacher-forced suite of at least 32 prompts and 256 positions per prompt, compare full FP16 KV with `K8V4` and record:

- top-1 agreement;
- mean and p95 absolute log-prob delta;
- KL divergence;
- negative log-likelihood delta; and
- greedy-token divergence points.

Initial product gates are:

- top-1 agreement at least 95%; and
- mean NLL increase no greater than 0.05 nat/token.

Failure triggers architecture review, not silent threshold loosening. No claim of universal exact `K8V4` parity is permitted.

#### Gate 2.6 — Long-context behavior

At 64K context:

- generation completes without Metal resource failure;
- page counts and offsets reconcile with token count;
- live bytes reconcile with the model-derived ledger;
- snapshots at a page boundary round-trip correctly;
- cancellation and shutdown drain cleanly;
- no retained sequence remains after close; and
- swap delta remains 0.00 MB under the agreed M5 test conditions.

### Tier 3 — M5 resource and performance verification

#### Handle-growth proxy probe

Run:

```bash
BRIM_RUN_M5_STRESS=1 uv run pytest -q tests/macos/test_m1a_handle_stress.py
```

The deterministic model-free probe uses the real cache classes and the actual derived number of cache layers, with small synthetic tensors and no model weights. It executes more than 25,000 decode-style steps using the production `mx.async_eval(next_y, next_logprobs, *state_arrays)` pattern.

Assertions:

1. Zero `[metal::malloc] Resource limit` failures.
2. All offsets and lengths remain Python integers.
3. State-array count remains constant between deliberate page allocations.
4. DeltaNet and convolution state-array counts remain constant after initialization.
5. `mx.get_active_memory() - ledger_live_persistent_bytes` remains flat within a 1 MiB post-warmup tolerance.
6. RSS shows no unexplained monotonic growth after deliberate page growth and allocator rounding are accounted for.
7. Quiescent samples after each drain have zero outstanding scheduler steps.
8. Final close returns active cache reservations to the pre-sequence baseline.

Because pinned MLX exposes no live Metal handle counter, this is the agreed **no-detectable-growth proxy**, not a direct assertion about `num_resources_`. Flat byte counters alone are not sufficient; the state-count, scheduling, failure, and RSS assertions are all required.

#### M5 benchmark

`benchmarks/m1a_bench.py` must support prompt lengths:

```text
512, 8192, 32768, 65536
```

and report, with warmup and repeated runs:

- median and p95 TTFT;
- median and p95 decode tok/s;
- per-pool live and reserved bytes;
- MLX active/cache/peak memory;
- process RSS and wired memory;
- swap delta;
- thermal state over time;
- page counts and snapshot bytes;
- compile recompilation counts when enabled;
- cancellation/drain failures; and
- exact model ID and full resolved revision.

The short 512-token case must include a stock-M0 comparison. The report distinguishes implementation overhead from quantization-induced output differences. M1a approval requires the measured report, not a predetermined claim that `K8V4` matches FP16 quality or exceeds M0 throughput.

## 17. Acceptance checklist

M1a is complete only when:

1. The exact file tree and import-isolation rule are implemented.
2. No upstream model file is copied and no global upstream monkey-patch exists.
3. All logical cache metadata remains Python integers.
4. Full state participates in every prefill evaluation and decode asynchronous evaluation.
5. First/last FP16 layers and interior `K8V4` layers are derived dynamically.
6. Page-crossing prefill, partial pages, RoPE, and shared masks pass M5 differential tests.
7. Snapshot and restore are bit-exact and drain-safe.
8. Same-numerics restored and uninterrupted greedy generation match exactly.
9. `K8V4` implementation accuracy and FP16-versus-quantized impact are reported separately.
10. The 64K ledger reconciles with measured bytes.
11. The 25K-step probe passes all resource-growth assertions.
12. Disconnect and shutdown leave zero outstanding work and zero sequence reservations.
13. `/metrics` exposes the new pools without content or high-cardinality labels.
14. Existing M0 tests and behavior remain green with the feature disabled.
15. The final M5 resource/TPS/TTFT report is attached to the implementation review.

## 18. Rollback

Disable `--custom-cache`. The process then uses the merged M0 stock backend without reading or writing any M1a snapshot state.

Additional rollback properties:

- `experimental_compile_decode` defaults OFF and can be disabled independently.
- No persistent cache or model format is introduced.
- No database, filesystem migration, daemon, or SSD state exists.
- Removing the feature requires reverting the M1a change set; no cleanup migration is needed.
- Existing M0 memory limits, pre-bind/flock behavior, SSE behavior, and profiler remain the supported fallback.

STATUS: approved (sudo_subho, 2026-12-28)
