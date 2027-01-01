# Changelog

All notable changes to the **Hypura** project are documented in this file.

---

## [0.3.9] - 2027-01-01

### 🐛 UTF-8 / Emoji Reassembly, Streamed `reasoning_content`, True OpenAI Penalties & Context-Growth KV Preservation
* **Streaming UTF-8 / Emoji Reassembly & Stream-Filter Char-Boundary Fix** (`src/compute/ffi.rs`, `src/compute/inference.rs`, `src/server/streaming.rs`):
  * Added `LlamaModel::token_to_bytes` + `Utf8TokenDecoder` across all inference loops so 3–4 byte UTF-8 characters and emojis split across consecutive BPE tokens (`🥇`, `🌡️`, `✅`, umlauts) reassemble cleanly instead of turning into `\u{FFFD}` (`<?>`).
  * Fixed a UTF-8 char-boundary panic in `ChatStreamFilter` (`trailing_holdback_len`, `InThought`, `StreamingProse`) when multi-byte characters landed on a holdback slice boundary.
* **Live & Non-Streaming `reasoning_content` + Unclosed `<think>` Protection** (`src/server/streaming.rs`, `src/server/chat.rs`, `src/server/openai_types.rs`, `src/server/routes.rs`):
  * Streams model thought channels (`<think>`, `<|channel>thought`, `<|channel|>analysis`, `[THINK]`, Muse `to=self<|message|>`, etc.) incrementally into `delta.reasoning_content` and populates `message.reasoning_content` on non-streaming replies.
  * Unclosed thought blocks (e.g., if `max_tokens` is hit mid-thought) now flush cleanly to `reasoning_content` and never leak unfinished thinking into `content`.
* **True OpenAI Penalties, `repeat_penalty = 1.0` Default & Per-Model Profile Sampling** (`src/compute/ffi.rs`, `src/server/openai_types.rs`, `src/server/profiles.rs`, `src/server/routes.rs`):
  * Wired real `presence_penalty` and `frequency_penalty` into `llama_sampler_init_penalties`, lowered default `repeat_penalty` from `1.1` → `1.0` (preserving HTML tables, JSON, and code formatting alongside DRY), added `top_k`, `min_p`, and `repeat_penalty` request fields, and added per-model sampling defaults in `~/.hypura/profiles.json`.
* **GGUF Metadata-Driven SWA & Hybrid Recurrent/SSM GPU Budgeting** (`src/model/metadata.rs`, `src/compute/inference.rs`):
  * Reads `full_attention_interval`, `attention.sliding_window`, and `ssm.*` / `recurrent_layers` directly from GGUF metadata so `compute_gpu_budget` computes exact compact SWA KV sizes (`swa_full=false`) and hybrid layer ratios automatically for new model families.
* **Preserve KV Cache Across Dynamic Context Growth** (`src/compute/ffi.rs`, `src/compute/inference.rs`):
  * Switched in-memory `StateCheckpoint` and context-growth handoff to context-size-independent `llama_state_seq_get_data` / `llama_state_seq_set_data` (`save_seq_state_to_memory` / `load_seq_state_from_memory`) with `32K` growth buckets above `64K`, preserving the cached prefix when multi-turn conversations grow across `n_ctx` steps.

---

## [0.3.8] - 2026-12-22

### 🧠 Active Thinking Budget Cap, Full Client Thinking-Off Support & Higher Default `max_tokens`
* **Active Thinking Budget Cap** (`src/compute/inference.rs`, `src/compute/ffi.rs`, `src/server/routes.rs`):
  * Automatically maps `reasoning_effort` to practical token ceilings (`minimal` → `512`, `low` → `1024`, `medium` → `2048`, `high` → `4096`) and supports explicit per-request budgets (`thinking_budget`, `max_thinking_tokens`, `reasoning_budget`, `thinking.budget_tokens`, `reasoning.max_tokens`) as well as the global `HYPURA_THINKING_BUDGET` ceiling (`-1` forces thinking off).
  * When an unclosed thought block reaches its budget, Hypura injects the model's exact closing control sequence (`\n</think>\n\n` for Qwen/DeepSeek, `<channel|>\n` for Gemma 4, `<|eom|><|start|>assistant to=user<|message|>` for Muse Glimmer, Harmony `<|end|>...`, Mistral `[/THINK]`, Inkling2) directly into the KV cache and SSE stream so the model transitions immediately to its final answer or tool call.
* **Complete Client Thinking-Off Detection** (`src/server/openai_types.rs`, `src/server/ollama_types.rs`): Honors `enable_thinking: false`, `chat_template_kwargs.enable_thinking`, `thinking: {type: "disabled"}`, `reasoning: {enabled: false | effort | max_tokens}`, `options.*`, and `extra_body.*` across both `/v1/chat/completions` and `/api/chat`, and logs the resolved `Reasoning config` on every request.
* **macOS Settings UI — Thinking Budget Selector** (`mac-app/HypuraMenuApp.swift`): Added a **Thinking Budget** dropdown in Settings (`⌘,`) with `Auto (Effort-based)`, `Off (Disable Thinking)`, `512`, `1024`, `2048`, and `4096` presets wired to `HYPURA_THINKING_BUDGET`.
* **Higher Default `max_tokens` (`512` → `8192`) & `max_completion_tokens` Alias** (`src/compute/ffi.rs`, `src/server/openai_types.rs`): Prevents reasoning models from being cut off mid-`<think>` when clients omit `max_tokens` or use OpenAI's `max_completion_tokens` field.

---

## [0.3.7] - 2026-12-21

### ✨ Native Muse Glimmer 1.5 Support, Faster Multi-Turn Disk KV Reuse & Live Log Clear Fix
* **Native Meta Muse Glimmer 1.5 / Muse Spark Open Support** (`src/server/chat.rs`, `src/server/streaming.rs`, `src/compute/inference.rs`, `src/cache/disk_kv.rs`):
  * Added native `format_muse_glimmer_chat_prompt` (`<|start|>system<|message|>...<|eot|>`, `<|eom|>`, `to=self` / `to=commentary` / `to=user`, ATEM `<atem:function_calls>` declarations, configurable `Reasoning strength: 8/32/256/512`).
  * Added ATEM `<atem:invoke>` / `<atem:parameter>` tool-call parser, `<|eot|>` early stop, `to=self<|message|>...<|eom|>` stream filtering, and Muse system-prefix boundary detection for Disk KV caching (eliminating duplicate answer echoes under fallback ChatML).
* **Multi-Turn Disk KV & State Checkpoint Suffix Fix** (`src/cache/disk_kv.rs`, `src/compute/inference.rs`): Added `find_turn_prefix_char_end` so multi-turn Disk KV and hybrid in-memory checkpoints are saved right *before* the trailing generation suffix (`<|im_start|>assistant\n<think>\n`, `<|turn>model\n<|channel>thought\n`, `<|start|>assistant`). Prevents Turn `N+1` from missing Turn `N`'s snapshot when clients strip `<think>` in history (cutting Qwen 4 Turn 4 re-prefills from `~68s` down to `~7s`!).
* **Wider Degenerate Loop Guard (`max_period = 192`)** (`src/compute/inference.rs`): Expanded periodic token-loop detection from 64 → 192 tokens to catch repeating full-paragraph loops in addition to short numeric cycles.
* **Live Log Window `Clear` Fix & macOS TCC Warning** (`mac-app/HypuraMenuApp.swift`, `src/server/registry.rs`): Opens `/tmp/hypura.log` with `O_APPEND` and truncates in-place (`Darwin.truncate`) so clicking **Clear** never detaches the running server's logs, and logs an explicit warning if macOS Removable Volumes permissions block reading a models folder.

---

## [0.3.6] - 2026-12-20

### ⚙️ Configurable Prefill Batch (`ubatch`) Setting in macOS UI
* **Prefill Batch Selector in Settings (`⌘,`)** (`mac-app/HypuraMenuApp.swift`, `src/compute/inference.rs`): Added a **Prefill Batch** dropdown (`Auto`, `512`, `1024`, `2048`, `4096`) backed by `UserDefaults` (`hypura_prefill_ubatch`) and wired directly to `HYPURA_PREFILL_UBATCH` across full-GPU, Hybrid ExpertStreaming, and partial-offload modes. Allows tuning between low-memory `512`, balanced `1024`, and fast NVMe `2048`/`4096` cold prefills directly from the menu bar app.

---

## [0.3.5] - 2026-12-20

### 🛡️ Anti-Loop Generation Guard (DRY N-gram Sampling + Periodic Loop Detector)
* **DRY (Don't Repeat Yourself) N-gram Repetition Sampler** (`src/compute/ffi.rs`, `src/compute/inference.rs`): Enabled `llama_sampler_init_dry` across all generation paths via `LlamaSampler::new_with_model(...)` with conservative coding/JSON/array-safe defaults (`dry_multiplier = 0.5`, `dry_base = 1.25`, `dry_allowed_length = 12`, `dry_penalty_last_n = 256`, breakers `["\n", ":", "\"", "*"]`, overridable via `HYPURA_DRY_MULTIPLIER`) to prevent runaway multi-token loops (such as infinite `0.0, 0.0, ...` in large A2UI/JSON arrays) without perturbing normal code or short numeric series.
* **256-Token Periodic Repetition-Loop Early Stop** (`src/compute/inference.rs`): Added `detect_degenerate_repetition_loop(...)` (overridable via `HYPURA_LOOP_DETECT_TOKENS`, `0` = disabled) to catch exact repeating token cycles of period `1..=64` spanning 256 trailing tokens (~4–5s) instead of burning thousands of tokens until `max_tokens`.
* **Homebrew Cask & Tap Fix** (`packaging/homebrew/Casks/hypura.rb`): Updated `depends_on macos:` to modern `:ventura` symbol syntax and documented `brew trust lschaffer/tap` for third-party Homebrew taps.

---

## [0.3.4] - 2026-12-20

### ⚡ 11.8× Faster Gemma 4 Long-Context Prefill (`swa_full=false`), `llama.cpp` Upgrade, Keep-on-Top UI & Tool-Call Parser Guard
* **Compact Sliding-Window Attention KV Cache (`params.swa_full = false`)** (`src/compute/ffi.rs`): Switched SWA context allocation from full-context to compact sliding-window buffers by default (override via `HYPURA_SWA_FULL=1`). On **`gemma4-text:26b-a4b-it-qat`** at 48K context, this shrinks the SWA KV cache from **`5,100 MiB` → `212.5 MiB`** (**~4.9 GB Metal VRAM freed**), speeding up a 36,760-token 22-tool cold prefill **11.8×** (`288.4s` → `24.4s` at 14.3K; full 36.7K prefill in `97.5s` / `377 tok/s`, peak `1,405 tok/s`, cached follow-up turns in `0.33s` at **`38.3 tok/s`** decode).
* **Upgraded Vendored `llama.cpp` (`80d05b1e6`)** (`vendor/llama.cpp`): Pulled upstream Metal BF16 operator support, Metal tiled transposed copy, Metal `TQ1_0` ternary matmul, `mtmd` direct batch embedding transfer, and KV-cache flash-attention fallback fixes.
* **"Keep on Top" Floating Windows** (`mac-app/HypuraMenuApp.swift`): Added a synced **"Keep on Top"** checkbox (`window.level = .floating`, `hidesOnDeactivate = false`, persisted in `UserDefaults`) to both **Dashboard (`⌘D`)** and **Live Activity Log (`⌘L`)** windows so they stay visible while working in other apps.
* **Malformed Tool-Call Preservation** (`src/server/chat.rs`): Guarded JSON `<tool_call>` and `[TOOL_CALLS]` extraction so unparseable blocks (e.g., JSON arguments missing `"name"`) are preserved instead of silently stripped into an empty assistant reply.

---

## [0.3.3] - 2026-12-19

### 🌐 Local LAN Binding Toggle, High-Context Hybrid Speculative Fix & Clean Live Logs
* **Allow LAN Access (`0.0.0.0`) Setting** (`mac-app/HypuraMenuApp.swift`): Added an **"Allow LAN access (bind 0.0.0.0 instead of 127.0.0.1)"** checkbox in **Hypura Settings (`⌘,`)** so `Hypura.app` passes `--host 0.0.0.0` (or `127.0.0.1` when disabled) to `hypura-bin serve` and displays the active bind address (`0.0.0.0:<port>` / `127.0.0.1:<port>`) in the menu bar and Settings status header.
* **High-Context Hybrid Speculative Guard** (`src/compute/inference.rs`): Lowered `MAX_HYBRID_SPEC_STATE_BYTES` from `256 MiB` → `64 MiB` and added a `<= 12,288`-token threshold for hybrid snapshot rollback so long 35K–98K Qwen 4 sessions avoid copying ~200 MB of KV+recurrent state on rejected drafts (restoring full `~9–12+ tok/s` generation speed and removing `state_write_data` log spam).
* **Clean Live Activity Log Window** (`mac-app/HypuraMenuApp.swift`): Strips ANSI escape sequences before rendering `/tmp/hypura.log` in the Log Window (`⌘L`) and passes `NO_COLOR=1` to `hypura-bin`.

---

## [0.3.2] - 2026-12-19

### ⚡ Context-Independent Disk KV Cache, More Metal GPU MoE Layers & Live SSE Prefill Progress
* **Context-Independent Disk KV Prefix Cache Reuse** (`src/cache/disk_kv.rs`, `src/compute/inference.rs`): Dropped dynamic `n_ctx` from the Disk KV cache key (`{model}_q{kv_quant}_{hash}`) with backward compatibility for legacy `_c<ctx>_q<quant>_` snapshots, and snapped `alloc_ctx` to **16K buckets** (`32K`, `48K`, `64K`, …) so 35K+ system+tools prefixes restore in `~0.2s` even as sessions grow across context boundaries.
* **Tighter Hybrid Metal GPU Placement (~26–28/40 MoE Layers on 24 GB Macs)** (`src/scheduler/placement.rs`, `src/compute/inference.rs`): Eliminated double-counted GPU/pool headroom for linear-attention hybrids (`gpu_overhead` `3600 → 2400 MiB`, `pool_headroom` `2048 → 1536 MiB`, tunable via `HYPURA_GPU_POOL_HEADROOM_MB`) and passed hybrid effective KV layer count (`num_layers / 4`) into `MemoryBudget::compute` so RAM expert cache isn't shrunk at 64K–128K context.
* **Live Prefill Progress Streaming (SSE + Dashboard + Settings Toggle)** (`src/compute/inference.rs`, `src/server/openai_types.rs`, `src/server/streaming.rs`, `src/server/routes.rs`, `mac-app/HypuraMenuApp.swift`):
  * OpenAI `/v1/chat/completions` streams now emit real-time progress chunks (`hypura_status` JSON + human-readable `[Hypura] Prefill: ...` lines in `delta.reasoning_content`, keeping `delta.content` and tool-call parsing clean).
  * Added live `prefill_progress` to `GET /api/hypura/status`, live prefill ETA readout in **Dashboard (`⌘D`)**, and a **"Stream prefill progress to client (reasoning_content)"** toggle in **Settings** (`HYPURA_STREAM_PREFILL_REASONING`).

---

## [0.3.1] - 2026-12-18

### ⚡ 1024/1024 Hybrid Prefill (~2× Faster), 256K Context UI & Overflow/Parser Stability
* **1024/1024 Hybrid Expert-Streaming Prefill** (`src/compute/inference.rs`, `src/compute/nvme_backend.rs`): Raised hybrid MoE prefill batching from `512/256` to **`1024/1024`** (overridable via `HYPURA_PREFILL_UBATCH`), cutting NVMe expert sweeps ~4× and skipping redundant GPU→CPU router readbacks on large prefill chunks (`n_tokens >= 64`) for coalesced sequential reads. Verified on Qwen 4 (`qwen4-35b-a3b-q4_k_m`): 32K prompt prefill jumped from `~34 tok/s` to **`55.9–68.5 tok/s`**.
* **Expanded Context Size Presets (4K–256K)** (`mac-app/HypuraMenuApp.swift`, `src/server/manager.rs`): Added `48k`, `64k`, `96k`, `128k`, and `256k` context options to both **Settings** and **Dashboard → Models & Profiles**, with automatic safe clamping to each model's native max context length and active-model profile support.
* **Smart Context-Overflow Handling** (`src/compute/inference.rs`): Reserves proper generation headroom (`sampling.max_tokens.clamp(512, 4096)`, capped at 25% of context), preserves the leading **system prompt + tool definitions** while dropping oldest middle turns (keeping Disk KV & in-memory prefix cache hits working), and stops cleanly at `n_ctx` instead of failing with `KV cache full`.
* **Router Bounds & Truncated XML Stability** (`src/compute/nvme_backend.rs`, `src/server/chat.rs`): Fixed `GGML_ASSERT(offset + size <= ggml_nbytes(tensor))` on large `ubatch` agentic prefills by validating router tensor metadata/bounds, and fixed an out-of-bounds string slice panic when a model's XML `<tool_call>` is cut off before `</function>`.

---

## [0.3.0] - 2026-12-18

### 🚀 Hybrid Metal+NVMe MoE (13.8 tok/s Qwen 4), Async Prefetch, Disk KV Cache, Dashboard UI & Multimodal Vision

#### 1. Hybrid Metal + NVMe MoE Placement for Lazy-PLE Models (`src/model/tensor_role.rs`, `src/scheduler/placement.rs`, `src/compute/inference.rs`)
* Classified `per_layer_token_embd.weight` (Qwen 4) and `engram` (DeepSeek 4.1) lazy-read tables as `TensorRole::NgramEmbedding` (`0 GB` resident Metal/RAM footprint instead of double-counting 13.1 GB as RAM) and added `qwen4` to `compute_tier_capacities` linear-attention hybrid KV budgeting.
* Upgraded `try_expert_streaming_assign` to keep as many whole MoE layers as fit directly on **Metal GPU** (with a 2 GiB safety margin) while streaming only the remaining layers from NVMe.
* On **`Qwen4-35B-A3B-Q4_K_M` (33.59 GiB / 56.4B params on M4 Pro 24 GB)**: **22 MoE layers (`9.9 GB`) + all 41 attention/DeltaNet layers (`1.8 GB`) = `11.7 GB` on Metal GPU**, with only **18 active layers (`8.7 GB`)** streaming from NVMe!

#### 2. Async Co-Activation Prefetching in Permanent Virtual Pool Mode (`src/compute/nvme_backend.rs`, `src/compute/inference.rs`)
* Added `preallocate_virtual_pool_slots()` to bind permanent virtual slots for every NVMe MoE layer upfront (eliminating cross-layer slot eviction races), plus `prefetch_experts_pooled()` and `inflight_experts` deduplication so layer `L+1`'s predicted experts stream asynchronously from NVMe while layer `L` computes.
* **Verified Qwen 4 Benchmark (M4 Pro 24 GB)**:
  * **Prefill (50 tok):** `5.2 → 11.6 tok/s` (**2.23× faster**)
  * **Generation (64 tok avg):** `5.9 → 13.8 tok/s` (**2.34× faster** than v0.2.10, **10.6× faster** than v0.2.9!)

#### 3. Persistent Disk KV / Prompt Prefix Cache (`src/cache/disk_kv.rs`, `src/compute/ffi.rs`, `src/compute/inference.rs`)
* Added `DiskKvCache` (`~/.hypura/kv_cache/`, 8 GiB LRU budget, `<40 KB` `.tok` sidecars for `<0.1 ms` prefix lookup) backed by `llama_state_seq_save_file` / `llama_state_seq_load_file`.
* Automatically detects reusable **system + tool-schema prefix boundaries** (ChatML, Mistral `[AVAILABLE_TOOLS]`, Gemma 4, Inkling 2) so 3K–16K agentic prompts restore in `<1 s` across server restarts, idle unloads, and model switches (opt-out via `HYPURA_DISABLE_DISK_KV=1`).

#### 4. Extended Lossless N-gram Speculative Decoding (`src/compute/inference.rs`)
* Extended Prompt-Lookup N-gram Speculative Decoding beyond full-GPU pure-attention models to also support **partial-offload / streaming pure-attention models** (in-place KV trim) and **hybrid recurrent/DeltaNet/SWA models** (state-snapshot rollback with accepted-prefix replay, capped at 256 MiB state size).

#### 5. Live Dashboard UI, Model Manager & Per-Model Profiles (`src/server/profiles.rs`, `src/server/manager.rs`, `src/server/routes.rs`, `mac-app/HypuraMenuApp.swift`)
* Added persistent per-model defaults at `~/.hypura/profiles.json` (`context_size`, `kv_quant`, `reasoning_effort`, `mmproj_path`) and REST endpoints: `GET /api/hypura/status`, `POST /api/hypura/unload`, `GET/POST/DELETE /api/hypura/profiles`.
* Added a native AppKit **Dashboard & Models (`⌘D`)** window in `Hypura.app`: live `tok/s` & prefill speed, GPU / RAM / NVMe memory placement bars, expert cache hit rate, disk KV cache stats, one-click **Unload**, **Pull / Delete** model manager, and per-model profile editor.

#### 6. Multimodal Vision Support (`libmtmd` / OpenAI `image_url`) (`hypura-sys/build.rs`, `src/compute/vision.rs`, `src/server/openai_types.rs`, `src/server/routes.rs`)
* Built and statically linked `llama.cpp`'s `libmtmd` (`LLAMA_BUILD_MTMD=ON`) with native PNG/JPEG/GIF/BMP/TGA/PNM decoding (Wuffs).
* Auto-discovers sibling `mmproj*.gguf` projectors (or explicit `mmproj_path` in `~/.hypura/profiles.json`) and supports OpenAI multimodal content arrays (`{"type": "image_url", "image_url": {"url": "data:image/...;base64,..." | "file://..."}}`) on `/v1/chat/completions`.

---

## [0.2.10] - 2026-12-17

### 🚀 Qwen 4 (`qwen4exp`) Support & 4.5× Faster Large-MoE Expert Streaming

#### 1. Submodule Upgrade to `llama.cpp` `e1c548b6b` (`vendor/llama.cpp`)
* Upgraded `vendor/llama.cpp` from `51831d47d` to **`e1c548b6b`** (post-`b13438`), adding native `qwen4` pre-tokenizer and `qwen4exp` architecture support (hyper-connections, DeltaNet/QSA hybrid attention, Hadamard-folded weights, and lazy-read PLE N-gram tables).

#### 2. Large-MoE Expert-Streaming Correctness, Metal Batching & Virtual All-Layer Cache (`src/compute/nvme_backend.rs`, `src/compute/inference.rs`, `src/cache/neuron_cache.rs`)
* **256+ Expert Router Interception**: Raised `intercept_router_output` expert cap from `64` to **`4096`** and switched from raw `tensor->data` dereferencing to `ggml_backend_tensor_get`, fixing silent router misses on 256-expert MoE models like `Qwen4-35B-A3B` across Metal, CUDA, and CPU backends.
* **Pool-Safe Fallback & `pread` Diagnostics**: Cleared `buffer_base` when releasing the loading buffer, routed pool-mode cold-start fallbacks through `load_all_experts_pooled` (with contiguous region coalescing), prevented speculative prefetch from touching the freed loading buffer, and logged `pread` failures instead of reporting fake throughput.
* **Metal Command-Buffer Batching**: In expert-streaming mode, `eval_callback` now returns `false` on `ask=true` for all non-router nodes, reducing Metal GPU synchronization barriers from **~5,389/token down to 40/token** (1 per MoE layer at `ffn_moe_argsort-L`) and cutting compute latency **4.3×**.
* **Demand-Paged All-Layer Virtual Expert Pool + O(1) LRU**: Replaced the 18-slot (6-layer) pool cap—which evicted layers 0–33 every token—with demand-paged `MAP_ANON` virtual slots for every fused MoE tensor (`0 B` physical RAM until touched), bounded by a 65% available-RAM `NeuronCache` budget using O(1) lazy-generation LRU eviction and strict interior page-aligned `MADV_FREE`.
* **Verified Benchmark (`Qwen4-35B-A3B-Q4_K_M`, 33.59 GiB / 56.4B params on M4 Pro 24 GB)**: Improved from `1.3 tok/s` (garbled) to **`5.9 tok/s` average** (**`6.1 tok/s`** steady-state, **88.6%** expert cache hit rate, clean Rust code generation, zero OOM).

#### 3. Qwen 4 Hybrid Budget, Chat Template & Packaging (`src/compute/inference.rs`, `src/server/chat.rs`, `Cargo.toml`, `scripts/package_macos_app.sh`)
* Included `qwen4` in `is_linear_attn_hybrid` (`compute_gpu_budget`) and in `format_qwen_chat_prompt` XML tool-calling + `__hypura_no_think__` (`Reasoning effort is set to off.`).
* Bumped package version to `0.2.10` in `Cargo.toml` and synced `scripts/package_macos_app.sh` `CFBundleShortVersionString` directly from `Cargo.toml`.

---

## [0.2.9] - 2026-12-04

### ⚡ Inference Speed Pack & Lossless N-gram Speculative Decoding

See **[`docs/PERFORMANCE_OPTIMIZATIONS.md`](docs/PERFORMANCE_OPTIMIZATIONS.md)** for full technical details and benchmarks.

#### 1. Lossless Prompt-Lookup N-gram Speculative Decoding (`src/compute/inference.rs`, `src/compute/ffi.rs`)
* Added `find_ngram_draft()` (4/3/2-gram backwards prompt-lookup over the most recent 8,192 tokens, `<5 µs` overhead, **0 MB extra VRAM**) and `LlamaContext::decode_with_all_logits()`.
* Automatically activates on full-GPU pure-attention models (`all_layers_on_gpu && n_swa <= 0 && can_shift_memory()`) with exact sampler verification and instant KV rollback (`trim_kv_to_prefix`), delivering **bit-for-bit identical output** at up to **2×+ coding speed** (**15.9 $\to$ 33.1 tok/s**, 66% acceptance rate on `Devstral-Small-2-24B-Instruct-2512-Q4_K_M` Rust refactoring on M4 Pro 24 GB).
* Can be disabled for A/B benchmarking via `HYPURA_DISABLE_SPECULATIVE=1`.

#### 2. Apple Accelerate (AMX) BLAS, CPU Repack & Explicit Flash Attention (`hypura-sys/build.rs`, `src/compute/ffi.rs`)
* Enabled `GGML_BLAS=ON` (`BLAS (Accelerate)` backend), `GGML_CPU_REPACK=ON`, and linked static `ggml-blas` for 2×–4× faster CPU fallback layers on Apple Silicon.
* Explicitly enabled `LLAMA_FLASH_ATTN_TYPE_ENABLED` when KV quantization (`Q8_0` / `Q4_0`) is active (with automatic fallback to `AUTO`), ensuring Metal uses fused quantized Flash Attention kernels.

#### 3. Full-GPU Prefill Batching, Dynamic Metal Budget & Zero-Copy Pure-Attention Sessions (`src/compute/inference.rs`)
* Raised full-GPU prefill batching from `512/256` to **`2048/1024`** and fixed `MmapWithCpuOutputOverride` so models with all repeating layers on GPU (`n_gpu_layers >= max_layer + 2`) properly enable the full-GPU fast path.
* Replaced flat 3.6 GiB `runtime_overhead` on 24 GB Macs with an architecture-aware budget (`1.8 GiB` for 24–48L models, `2.4 GiB` for deep/hybrid models, `3.6 GiB` for looped models), reclaiming up to **+1.8 GiB** of Metal working set.
* Skipped redundant `save_state_to_memory()` calls on pure-attention models (`can_shift_memory() && n_swa <= 0`) where in-place KV prefix reuse already succeeds in `<1 ms`.

#### 4. Documentation Overhaul (`README.md`, `docs/PERFORMANCE_OPTIMIZATIONS.md`)
* Added [`docs/PERFORMANCE_OPTIMIZATIONS.md`](docs/PERFORMANCE_OPTIMIZATIONS.md) documenting all 6 optimizations, live M4 Pro benchmarks, and 2026 20B–31B coding model recommendations.
* Updated [`README.md`](README.md) with macOS Menu Bar App (`Hypura.app` & notarized DMG), `pull`/`rm` model management, Ollama registry & auto-discovery, 2026 benchmarks, and full CLI/API reference.

---

## [0.2.8] - 2026-11-24

### 🚀 Ollama Registry Pull, `llama.cpp` Upgrade & Inkling 2 Mini Support

#### 1. Ollama Registry & Hugging Face Tree API Pull (`src/model/pull.rs`, `src/cli/pull.rs`, `src/server/routes.rs`)
* Added `resolve_pull_spec_async` so `hypura pull` and `POST /api/pull` can download any GGUF model directly from the **Ollama Registry** (`registry.ollama.ai`) by bare `model` / `model:tag` or `namespace/model:tag`.
* Added clear detection and guidance when an Ollama registry tag uses per-tensor format (`application/vnd.ollama.image.tensor`) instead of GGUF.
* Added live **Hugging Face Tree API** resolution for `owner/repo:quant` queries (auto-selecting exact `.gguf` files, skipping `mmproj` and non-first shards, and stripping `-GGUF` suffixes on fallback filenames).

#### 2. Submodule Upgrade to `llama.cpp` `51831d47d` (`vendor/llama.cpp`)
* Upgraded `vendor/llama.cpp` from `b12086` (`749db7f03`) to `51831d47d` (post-`b12653`), adding native **Metal NVFP4** support (`#32825`), **Inkling 2 Mini** looped-transformer support (`#32694`, `#32704`), and fused DeepSeek-V4 / GLM MoE routing on Metal.

#### 3. Modern GGUF Quant Block Sizes & MoE `.scale` Handling (`src/model/gguf.rs`, `src/model/tensor_role.rs`)
* Added exact GGML block sizes for `TQ1_0 (34)`, `TQ2_0 (35)`, `MXFP4 (39)`, `NVFP4 (40)`, `Q1_0 (41)`, `Q2_0 (42)`, and `F8_E4M3 (43)` so 2026 quantized models report accurate memory sizes and stay in unified memory instead of spilling to NVMe.
* Restricted `is_fused_expert_tensor()` to `.weight` tensors only so tiny `.scale` / `.input_scale` / `.bias` auxiliary tensors remain resident on Metal GPU.

#### 4. Inkling 2 Mini Chat/Tool Template, Thinking Control & Stability (`src/server/chat.rs`, `src/server/streaming.rs`, `src/server/openai_types.rs`, `src/compute/ffi.rs`, `src/compute/inference.rs`)
* Added native Inkling 2 chat & tool-calling formatting (`<|message_system|>`, `<|message_user|>`, `<|message_model|>`, `<|message_tool|>`, `tool_declare<|content_xml|>`, `<|content_invoke_tool_json|>`) and stream filtering for `<|content_thinking|>...<|end_message|>`.
* Added `think` and `reasoning_effort` request fields on `OpenAIChatCompletionRequest` so `"think": false` / `"reasoning_effort": "none"` emits `Thinking effort level: 0`.
* Automatically disables `llama.cpp` graph reuse (`LLAMA_GRAPH_REUSE_DISABLE=1`) for `inkling2*` architectures to avoid a `GGML_ASSERT(i1 >= 0 && i1 < ne1)` crash in `ggml_compute_forward_set_rows` on full-ubatch prefills, and offloads all expanded logical layers (`999`) for looped architectures.
* **Hardware Requirement Note — Inkling 2 Mini (`inkling2_loop`)**: Requires **32 GB+ Unified Memory** (RAM) for practical speed. On 24 GB Macs, its 15.5 GB weights + 48 looped layers' F16 KV cache (2.6–5.1 GB at 16k–32k) + Metal compute buffers exceed the ~18.6 GB GPU working set, forcing partial CPU offload (~235 graph splits, ~7–8 tok/s prefill). For 24 GB Macs, use `lklimek/gemma4-text:26b-a4b-it-qat`, `devstral-small-2`, `ministral-3:14b`, or `qwen3:14b`.

---

## [0.2.7] - 2026-11-12

### 🐛 Multi-Shard GGUF & Sparse MoE Reasoning Fixes

#### 1. Multi-Shard Split GGUF Native Mmap Support (`src/model/gguf.rs`, `src/scheduler/placement.rs`, `src/compute/inference.rs`)
* Added `GgufFile::is_split()` detecting multi-file GGUF partitions (`split.count > 1`, `split.no`, or `*-00001-of-00004.gguf`).
* Fixed GGUF header parsing for 16-bit metadata fields (`Uint16` / `Int16` in `as_u32()`).
* Bypassed single-file streaming controllers (`try_expert_streaming_assign`, `try_dense_ffn_streaming_assign`) for split models, automatically remapping `StorageTier::Nvme` to `StorageTier::Ram` so `llama.cpp` natively memory-maps all split shards.
* Prevented `Hypura_NVMe` custom buffer type from performing single-descriptor `pread` on multi-shard files, which previously caused uninitialized all-zero weights and incoherent token soup across MoE layers.
* Updated `select_partial_offload_strategy_with_plan` to enforce `PartialOffloadStrategy::StandardMmap` for split models, eliminating 38+ GiB virtual memory allocation spikes caused by cross-shard intra-file offset differences.

#### 2. Submodule Upgrade to `llama.cpp` b12086 (`vendor/llama.cpp`)
* Upgraded `vendor/llama.cpp` submodule to official release `b12086` (`749db7f03`), preserving custom GLM-4 MLA support while adding official upstream support for `Q2_0` (type 42) and direct QSA attention selection (`build_qsa_sel`).
* Resolves attention-mask matrix corruption during autoregressive decoding on hybrid SSM/MoE architectures (such as `Qwen 3.8 Flash Next` / `qwen3next`).

#### 3. ModelManager Idle Reaper In-Flight Request Protection (`src/server/manager.rs`)
* Updated `maybe_unload_idle` to verify active request locks and reference counts (`Arc::strong_count(&active.loaded) > 1 || active.loaded.try_lock().is_err()`).
* Postpones the idle timeout timestamp (`active.last_used = Instant::now()`) while long prompt prefill or token generation requests are actively executing.
* Fixed case-insensitive model name matching in `get_or_load` so requests can match active models regardless of capitalization.
* Increased default `IDLE_TIMEOUT` in `start_qwen_flash.sh` to 1800s (30 minutes).

#### 4. Model Library Management: Pull, Rm, and Runtime Directory Overrides (`src/model/pull.rs`, `src/cli/pull.rs`, `src/cli/rm.rs`, `src/server/routes.rs`)
* **CLI `hypura pull <model>` & Ollama `POST /api/pull`**: Added model downloading with live resume (`curl -C - -L`), progress bar, speed reporting, and Ollama-compatible NDJSON streaming (`{"status": "downloading", "total": ..., "completed": ...}`).
* **Model Alias Resolution**: Resolves top 2026/2025 coding & tool-calling models (`gemma-4:26b`, `gemma-4:31b`, `qwen3.8:27b`, `qwen2.5-coder:32b`, `mistral-small:24b`, `deepseek-coder-v2-lite`), arbitrary HuggingFace repos (`owner/repo:quant`), and direct GGUF URLs.
* **CLI `hypura rm <model>` & Ollama `DELETE /api/delete`**: Safely removes model files (and all multi-shard parts) from the library, automatically unloads active instances if needed, and refreshes the model registry.
* **Runtime Models Directory Overrides**: Default models library can be overridden at runtime via `--models-dir` CLI flag, `models_dir` JSON parameter in `/api/pull` & `/api/delete`, `HYPURA_MODELS_DIR` environment variable, or automatic fallback to `/Volumes/RealtekData/models`.

#### 5. Native macOS Settings Window & Permission Protection (`mac-app/HypuraMenuApp.swift`, `src/server/registry.rs`)
* **macOS Settings / Preferences Window**: Added AppKit preferences window to `Hypura.app` with folder browser (`NSOpenPanel`), port input, context size dropdown (`32k`, `16k`, `8k`, `4k`), idle timeout, KV quantization (`q8_0`, `q4_0`, `f16`), server start/stop/restart controls, and persistent storage via `UserDefaults`.
* **TCC Permission Protection**: Prevented recursive scanning of `$HOME` when launched via Finder/LaunchServices, explicitly skipping macOS protected user folders (`Music`, `Pictures`, `Movies`, `Library`, etc.) to eliminate Apple Music/Media authorization dialogs.
* **Automatic Ollama Storage Discovery**: Automatically detects and resolves `/Volumes/RealtekData/OllamaModels` and `~/.ollama/models` symlinks, discovering existing installed models out-of-the-box.

---

## [0.2.6] - 2026-11-08

### 🐛 Bug Fixes & Agentic Coding Optimizations

#### 1. Quantized KV Cache Scaling in Metal GPU Budget (`src/compute/inference.rs`, `src/scheduler/placement.rs`)
* Fixed `compute_gpu_budget` subtracting unquantized FP16 KV memory at 16k–128k contexts instead of applying the auto-selected `Q4_0` ($0.28\times$ at $\ge 32\text{k}$ or $> 4\text{ GiB}$ raw KV) and `Q8_0` ($0.53\times$ at $\ge 16\text{k}$ or $> 500\text{ MiB}$ raw KV) multipliers.
* Restores ~5–7.5 GiB of Metal GPU layer offload budget for 26B–30B models (e.g., Gemma 4 26B) on 24 GB / 32 GB Apple Silicon Macs at 32k+ default context.

#### 2. Persistent Context & In-Memory Prompt Prefix KV Reuse (`src/compute/inference.rs`, `src/compute/ffi.rs`)
* Added persistent `CachedSession` on `LoadedModel` to reuse `LlamaContext` and cached token prefixes across consecutive HTTP requests instead of rebuilding the context from token 0 on every turn.
* Added `LlamaModel::n_swa`, `LlamaContext::clear_memory`, and `LlamaContext::trim_kv_to_prefix` with sliding-window attention (`n_swa`) and hybrid recurrent cache validation (`llama_memory_seq_rm` / `llama_memory_seq_pos_min`), cleanly falling back to full sequence reset when partial suffix removal is unsupported.
* Dramatically accelerates multi-turn coding-agent workflows that resend 10k–25k system + tool-schema tokens on every request.

#### 3. Streaming Keep-Alive Heartbeats & Proxy Anti-Buffering (`src/server/streaming.rs`, `src/server/routes.rs`)
* Added 15-second SSE `: keep-alive` comments (`sse_openai_chat_stream`, `sse_openai_completion_stream`) and empty NDJSON delta heartbeats (`ndjson_chat_stream`, `ndjson_generate_stream`) throughout prompt prefill, `<|channel>thought` / `<think>` stripping, and buffered `tool_calls` generation.
* Added `Cache-Control: no-cache`, `Connection: keep-alive`, and `X-Accel-Buffering: no` response headers across all streaming endpoints to prevent 120-second idle read timeouts over Tailscale Funnel, reverse proxies, and coding-agent HTTP clients.

#### 4. Immediate Client Disconnect Cancellation (`src/server/streaming.rs`, `src/compute/inference.rs`, `src/server/routes.rs`)
* Monitored `tx.closed()` inside all streaming tasks so dropped client connections immediately close the token channel even while thought or tool-call output is being buffered.
* Added `token_tx.is_closed()` checks on acquiring the model mutex and before each 512-token `ctx.decode` prefill batch so cancelled requests abort within seconds and release `LoadedModel` for subsequent requests.

#### 5. OpenAI `/v1/chat/completions` Tool-Call Wire Spec Compliance (`src/server/openai_types.rs`, `src/server/streaming.rs`, `src/server/routes.rs`)
* Added required `"index"` field (`0, 1, ...`) to streamed `delta.tool_calls[]` items in `sse_openai_chat_stream` and separated the `delta.tool_calls` chunk (`finish_reason: null`) from the final `finish_reason: "tool_calls"` chunk so strict OpenAI SDKs and coding agents execute multi-turn tool loops reliably.
* Fixed non-streaming `v1_chat_completions_handler` returning `finish_reason: "stop"` instead of `"tool_calls"` when `tool_calls` are present, set `message.content` to `null` on pure tool-call turns, added multi-part array `content` / string-or-array `stop` deserialization, and preserved `tool_call_id` → `tool_name` mapping across turns.
* Replaced duplicated prefix buffering with unified `ChatStreamFilter` so `<think>`, `<|channel>thought`, `[THINK]`, ```` ```json ````, and mid-stream `<tool_call>` / `[TOOL_CALLS]` / `<TOOLCALL>` tags never leak into streamed `content` deltas.

#### 6. Native Multi-Turn Tool Calling for Qwen 3.5/3.8, Gemma 4, Nemotron 30B & Mistral Small 3.x (`src/server/chat.rs`, `src/compute/inference.rs`)
* **Qwen 3.5 / 3.8 & Qwen3-Coder**: Added native XML `<tool_call><function=...><parameter=...>...</parameter></function></tool_call>` prompt & multi-turn history formatting, grouped `<tool_response>` turns, and `<think>` prefill tracking.
* **Gemma 4 (26B / 31B)**: Added native `<|turn>system\n<|think|>...<|tool>declaration:...<tool|><turn|>` declarations, open-turn `<|tool_response>response:...<tool_response|>` multi-turn grouping, and RFC-8259 JSON escaping for `<|"|>...<|"|>` string arguments containing quotes or code.
* **NVIDIA Nemotron-3 30B & Nano v2**: Fixed `"nemo"` substring misrouting `"nemotron"` to Mistral `[INST]`; added dedicated ChatML XML `<function>` and `<TOOLCALL>[...]</TOOLCALL>` formatting and parsing.
* **Mistral Small 3.1/3.2 (24B/26B) & Ministral 3**: Added `[SYSTEM_PROMPT]`, `[TOOL_CALLS]name[CALL_ID]id9[ARGS]{...}` (with 9-char alphanumeric call ID normalization), `[TOOL_RESULTS]id9[TOOL_CONTENT]...[/TOOL_RESULTS]`, and `[THINK]...[/THINK]` stripping/parsing.
* **CoT-Safe Early Stop (`should_stop_early`)**: Prevented hypothetical `</function>` or `</tool_call>` mentions inside active `<think>`, `<|channel>thought`, or `[THINK]` reasoning blocks from prematurely terminating generation before the real tool call is emitted.

#### 7. Metal Unified-Memory Residency & OOM Prevention on 27B–32B Partial GPU Offload (`src/compute/inference.rs`, `src/compute/ffi.rs`, `src/scheduler/placement.rs`)
* **Prevented Whole-File `MTLResidencySet` Wiring (`select_partial_offload_strategy`)**: During partial GPU offload (e.g., 34/65 layers of Qwen 3.8 27B on a 24 GB Mac), `output_norm` / tied `token_embd` at offset `0` plus `blk.63` at the end of the GGUF previously caused `llama.cpp`'s `get_mapping_range` to wire the entire ~17.2 GiB GGUF into Metal GPU residency (`kIOGPUCommandBufferCallbackErrorOutOfMemory`). Overriding output head tensors onto the CPU buffer type (or disabling `mmap` when layers are interleaved) restricts Metal residency wiring strictly to the offloaded GPU slice (~8.3 GiB).
* **Eliminated 400+ CPU↔Metal Graph Splits (`op_offload = false`, `n_ubatch = 256`)**: Disabled `op_offload` and capped `n_ubatch` on partially offloaded models so CPU layers run cleanly on Apple Accelerate/AMX without staging gigabytes of CPU weights through Metal command buffers during prefill.
* **Complete Gated Delta Net / SSM Hybrid Headroom (`qwen35`, `qwen3next`, `nemotron_h`) & Metal Error Recovery**: Added missing hybrid architectures to `is_ssm_hybrid`, pre-allocated `CachedSession` up to `min(n_ctx, 32768)` on Turn 1 to avoid mid-session context teardowns, and immediately dropped/recreated poisoned `LlamaContext` instances (`ctx->has_error`) with an automatic `batch=128` retry on GPU OOM (`code -3`).

#### 8. Multi-Turn Sequence State Checkpointing & Hybrid SSM Prompt Prefix Reuse (`src/compute/inference.rs`, `src/compute/ffi.rs`, `src/server/chat.rs`, `src/server/routes.rs`)
* **Prompt State Checkpointing**: Added `save_state_to_memory` and `load_state_from_memory` in `LlamaContext` wrapping `llama_state_get_size`, `llama_state_get_data`, and `llama_state_set_data` to checkpoint evaluated sequence states in memory after prefill.
* **Hybrid SSM Zero-Prefill Recovery**: On hybrid recurrent models (Qwen 3.5/3.8 Gated Delta Net, Gemma 4) where `llama_memory_recurrent` rejects `seq_rm` for suffix deletion, automatically restores matching prefix state checkpoints from `CachedSession.checkpoints` in $<1\text{ms}$ instead of wiping memory and re-evaluating thousands of prompt tokens from token 0.
* **Chat Prompt Prefix Stability**: Maintained consistent `<think>` formatting in `format_qwen_chat_prompt` across turns so multi-turn assistant messages match prompt history exactly without token divergence.
* **Non-Streaming Prefill Duration Warning**: Logged early ETA warnings when non-streaming requests with large prompts ($>12,000$ characters) arrive to advise operators on appropriate client socket timeouts ($\ge 300\text{s}$).

#### 9. Sparse N-Gram Embedding Tiering & Idle Memory TTL (`src/model/tensor_role.rs`, `src/scheduler/placement.rs`, `src/compute/inference.rs`, `src/server/manager.rs`, `src/cli/serve.rs`, `src/main.rs`)
* **Sparse N-Gram & MTP Recognition**: Added `TensorRole::NgramEmbedding` and `TensorRole::MultiTokenPrediction` to classify massive sparse lookup tables (e.g. Qwen 3.8 Flash Next's 51B parameter N-gram table) and speculative draft heads.
* **Host RAM/NVMe Embedding Placement**: Automatically routed N-gram lookup tables to `StorageTier::Ram` / `StorageTier::Nvme` and excluded them from GPU working-set calculations, saving 25–35 GiB of GPU VRAM on massive 180B-class models.
* **Metal Residency Protection**: Overrode N-gram embedding tensors to the CPU buffer type in `select_partial_offload_strategy_with_plan` to prevent them from being wired into Metal GPU residency collections.
* **Idle Memory Reclamation (`--idle-timeout`)**: Added `--idle-timeout <secs>` CLI flag to `hypura serve` to automatically unload models and release all Metal unified memory allocations when inactive.

#### 10. Native Jinja Template Execution & Qwen 3.8 Flash Next Startup Automation (`src/compute/ffi.rs`, `src/main.rs`, `start_qwen_flash.sh`)
* **Built-in Chat Template Execution (`LlamaModel::apply_chat_template`)**: Bound `llama_chat_apply_template` to format conversation turns with 100% fidelity using `llama.cpp`'s native C++ template engine when custom or model-embedded templates are present. Added verification unit test `test_llama_chat_apply_template`.
* **Flexible CLI Model Selection**: Added `-m, --model <NAME>` flag support in addition to positional arguments for `hypura serve` to prevent unexpected argument errors with complex parameter orders.
* **Qwen 3.8 Flash Next Turnkey Launcher (`start_qwen_flash.sh`)**: Added production startup script configuring 32k context, 600s idle memory timeout, `q8_0` KV quantization, external model directory mapping, and Tailscale Funnel endpoint display.

#### 11. Multi-Shard GGUF Discovery, Qwen 3.8 Flash Next Architecture & Q2_0 Quantization Support (`src/model/gguf.rs`, `src/server/registry.rs`, `src/server/manager.rs`, `src/compute/ffi.rs`, `vendor/llama.cpp`)
* **Multi-Shard GGUF Parsing & Metadata Aggregation (`src/model/gguf.rs`)**: Extended `GgufFile::open` to detect multi-part sharded models (`*-00001-of-0000X.gguf`) and automatically parse companion shard headers (`00002..=X`), providing the ILP scheduler with full visibility into all 176.9B parameters and 1200+ tensors across shards.
* **Recursive Model Discovery & Folder Aliasing (`src/server/registry.rs`)**: Implemented recursive scanning (up to depth 4) to find models stored in nested subdirectories (e.g. `qwen3.8-flash-next/UD-IQ3_XXS/`), added `is_non_first_shard` filter to register only the primary shard, computed cumulative multi-shard disk footprint (e.g. 77.9 GB total instead of 10 MB for the first header shard), and automatically registered parent folder aliases.
* **Dynamic Model Manager Resolution (`src/server/manager.rs`)**: Updated initial model pre-warming in `ModelManager::new` to use `get_or_load` instead of direct file path loading, allowing short alias names (e.g. `qwen3.8-flash-next`) to resolve correctly against the registry.
* **Qwen 3.8 Flash Next (`qwen4exp`) & Q2_0 Engine Support (`vendor/llama.cpp`, `src/compute/ffi.rs`)**:
  * Upgraded `vendor/llama.cpp` to official `b11048` featuring full support for Alibaba's `qwen4exp` architecture (sparse Gated Delta Net, hyper-connections, QSA indexer, and PLE n-gram table embeddings).
  * Enabled native support for `GGML_TYPE_Q2_0` (type ID 42) dynamically quantized expert tensors (`blk.*.ffn_down_exps.weight`) across CPU and Apple Silicon Metal shaders.
  * Adapted `hypura` FFI bindings to use `load_mode` (memory-mapping) and 5-argument penalty sampler initialization. Verified end-to-end inference and token generation.

---

## [0.2.5] - 2026-10-06

### ✨ Features & Enhancements

#### 1. Dynamic Context Scaling for Agentic Coding (64k–128k tokens)
* **Context Parameter in CLI & API (`src/main.rs`, `src/cli/estimate.rs`):**
  * Added `-c, --context <N>` (with visible alias `--ctx-size`, default: 8192) to `hypura estimate <model>` to inspect layer offload trade-offs and KV memory consumption upfront.
  * Standardized visible alias `--ctx-size` across `hypura run` and `hypura serve` to match Ollama/OpenAI API flags.
  * Updated `hypura estimate` terminal output to display the auto-selected KV quantization format (`FP16`, `Q8_0`, `Q4_0`).

#### 2. Adaptive 4-Bit & 8-Bit KV Cache Quantization (`src/scheduler/placement.rs`)
* **Auto-Selected Quantization (`compute_kv_cache_plan`):**
  * Automatically switches to `Q4_0` for contexts $\ge 32\text{k}$ tokens or when FP16 KV cache exceeds 4 GB (saving ~72% memory).
  * Automatically switches to `Q8_0` for contexts $\ge 16\text{k}$ tokens or when memory headroom is constrained (saving ~47% memory).
* **Quantized Headroom Accounting (`compute_tier_capacities`):**
  * Scaled KV headroom reservation by the actual quantization factor ($0.28\times$ for Q4_0, $0.53\times$ for Q8_0) during placement calculation, preventing premature eviction of model layers to disk while keeping Metal working sets safe.

#### 3. KV Cache & Context Disk Serialization (`src/compute/ffi.rs`, `src/cache/kv_cache.rs`)
* Added `save_state_to_file` and `load_state_from_file` to `LlamaContext`, bridging to `llama_state_save_file` and `llama_state_load_file`.
* Added `save_to_disk` and `restore_from_disk` in `KvCacheManager` for checkpointing long agent prompts and restoring sessions across restarts.

#### 4. Startup Script Flexibility & CLI Parameter Forwarding (`start_hypura_funnel.sh`)
* Added dynamic option parsing supporting `-c / --context / --ctx-size`, `-p / --port`, and arbitrary trailing Hypura CLI flags.
* Default baseline context increased to **32k** (`32768`) for modern long-horizon agent coding workloads.
* Supports runtime environment variables `HYPURA_CONTEXT`, `HYPURA_PORT`, and `HYPURA_EXTRA_ARGS`.
* **Usage Examples:**
  ```bash
  # Launch with 64k context window (all models dynamic on-demand)
  ./start_hypura_funnel.sh -c 65536

  # Launch a specific model pre-warmed with 128k context on port 8080
  ./start_hypura_funnel.sh qwen2.5-coder-32b -c 131072 -p 8080

  # Pass custom scan directories or extra flags through to hypura serve
  ./start_hypura_funnel.sh -c 65536 --models-dir /Volumes/Models/gguf
  ```

---

## [0.2.4] - 2026-09-09

### ✨ Features & Enhancements

#### 1. Full OpenAI-Compatible API Support (`/v1/*` and direct route aliases)
* Added standard OpenAI endpoints to allow seamless drop-in integration with tools like **TealKit**, **Cursor**, **Cline**, **Continue.dev**, **LangChain**, and official OpenAI SDKs:
  * `GET /v1/models` and `GET /models` — lists all discovered local and Ollama models in OpenAI model object format.
  * `POST /v1/chat/completions` and `POST /chat/completions` — supports single responses, structured `tool_calls` output, thought/reasoning channel stripping, and Server-Sent Events (SSE) streaming (`stream: true`).
  * `POST /v1/completions` and `POST /completions` — text completion with SSE streaming.
* Defined standard request and response data structures in `src/server/openai_types.rs`.
* Implemented Server-Sent Events streaming handlers (`sse_openai_chat_stream`, `sse_openai_completion_stream`) in `src/server/streaming.rs`.

#### 2. Metal Memory & Context Overflow Protections
* **Strict Memory Capacity Check for Sparse MoE (`src/scheduler/placement.rs`):** Ensured `try_sparse_moe_mmap` verifies that the total mapped model size strictly fits within the unified memory ceiling, preventing Metal `kIOGPUCommandBufferCallbackErrorOutOfMemory` command buffer failures.
* **Safety Prompt Windowing (`src/compute/inference.rs`):** Added automatic prompt truncation when massive tool outputs exceed the context capacity, preventing `failed to find a memory slot for batch` / unrecoverable KV cache exhaustion.
* **Effective Context Clamping (`src/compute/inference.rs`):** Capped `effective_ctx` to the server's configured context boundary (`config.n_ctx`) so multi-turn tool outputs do not trigger unbounded memory allocation.

#### 3. Dynamic KV Cache & Adaptive GPU Layer Offload
* **Dynamic Context Scaling (`src/server/manager.rs`):** Replaced static `default_context` clamp with dynamic scaling bounded by the model's native context limit (`metadata.context_length`), allowing client requests (`num_ctx`) to safely expand up to 16k, 32k, or native model context.
* **Adaptive Layer Placement on Context Expansion:** When an incoming request demands more context than currently loaded (`needed_ctx > active.context_size`), `ModelManager` dynamically recomputes the placement plan (`compute_placement_with_context`), automatically offloading fewer layers to GPU if needed to fit the expanded KV cache within the Metal working set without OOM.
* **OpenAI API Context Option Support (`src/server/openai_types.rs`, `src/server/routes.rs`):** Added `num_ctx` and `options` parsing to `OpenAIChatCompletionRequest` and `OpenAICompletionRequest`, passing client-requested context lengths directly to the dynamic model manager.
* **Startup Script Default Updated (`start_hypura_funnel.sh`):** Increased default context from 8k to 16k (`CONTEXT="${HYPURA_CONTEXT:-16384}"`) so server startup budgets GPU memory for 16k context upfront.

#### 4. Modern 14B–30B Model Optimization & Evaluation
* Authored comprehensive analysis and evaluation guide for modern 2026 models in **[docs/MODERN_MODELS_AND_OPENAI_INTERFACE.md](docs/MODERN_MODELS_AND_OPENAI_INTERFACE.md)**.
* Detailed performance and tier placement guidelines for 24GB & 32GB Apple Silicon Mac mini Pro models (M4 Pro / M5 / M6).

#### 5. CLI & Startup Banner Updates
* Updated `hypura serve` console output and `start_hypura_funnel.sh` startup script to display both Ollama and OpenAI endpoint availability.
* Added `.gitignore` rules for benchmark JSON results, test logs, and temporary documentation screenshots.

---

## [0.2.3] - 2026-08-29

### 🎥 Real-World Agent Demos & Verification
* 📺 **CumulusAI + Hypura: Gemma 4 26B Checks Datalogger Flash Space:** [https://youtu.be/6BRQYrkONqg](https://youtu.be/6BRQYrkONqg)
  *(Diagnostic check of remote meteorological station datalogger storage via cloud API).*
* 📺 **CumulusAI + Hypura: Run an Oversized Qwen 3.8 27B on Mac mini M4 Pro – Stations, Reasoning & Charts:** [https://youtu.be/brzBlL2LutQ](https://youtu.be/brzBlL2LutQ)
  *(Multi-station weather telemetry query, temperature filtering, reasoning, and chart formatting on 24GB Unified RAM).*
* Detailed benchmark summary available in **[docs/REAL_WORLD_TESTS.md](docs/REAL_WORLD_TESTS.md)**.

### ✨ Features & Enhancements

#### 1. Full CORS Middleware Support (`src/server/routes.rs`)
* Integrated `tower-http` CORS layer allowing browser-based web applications (such as web clients for CumulusAI, OpenWebUI, or custom agent frontends) to connect over local network or remote HTTPS tunnels (e.g. Tailscale Funnel).
* Automatically handles browser preflight `OPTIONS` requests and configures `Access-Control-Allow-Origin: *`, `Access-Control-Allow-Methods`, and `Access-Control-Allow-Headers`.
* Fully supports cross-origin chunked NDJSON streaming (`/api/chat`, `/api/generate`).

#### 2. Stream Chunk Deduplication (`src/server/streaming.rs`)
* Fixed the final streaming chunk (`done: true`) to emit an empty delta string (`message.content = ""`) in compliance with the Ollama streaming protocol.
* **Fixes UI Duplication:** Prevents web and desktop chat interfaces from duplicating the generated message or tables at the end of streaming.

#### 3. Multi-Model Native Tool Calling & Chat Formatting (`src/server/chat.rs`)
* **Qwen (2.5 & 3.8 27B):** Added XML and ChatML parameter extraction with reasoning/think tag isolation to prevent parameter cross-contamination and over-execution loops.
* **Mistral & Ministral (Small 24B, Ministral 3 14B):** Added native `[INST]`, `[AVAILABLE_TOOLS]`, and `[TOOL_RESULTS]` format support.
* **Gemma (4-26B & 4-31B):** Added `<start_of_turn>` / `<end_of_turn>` and `<|tool_call|>` support with automatic thought channel filtering (`<|channel>thought...<channel|>`).
* **IBM Granite (4.1 30B):** Structured turn boundaries and stop sequence detection.
* **GLM-4:** Added native GLM-4 prompt template and tool observation formatting.

#### 4. GLM-4 MoE Lite Architecture & Multi-Head Latent Attention (MLA) Support
* Implemented `LLM_ARCH_GLM4MOELITE` support across the model loader, compute graph, and RoPE.
* Optimized KV cache sizing for compressed MLA dimensions (576 dims per token), maximizing GPU layer offloading (up to 45/48 layers on 24GB Unified RAM).

#### 5. Metal Memory Headroom & SSM Hybrid Stability (`src/compute/inference.rs`, `src/scheduler/placement.rs`)
* **SSM / Gated Delta Net Headroom:** Added automatic architecture detection and scaled the Metal safety headroom (up to 5.8 GB) for hybrid SSM models (Gemma 4, Gated Delta Net, Mamba) on unified memory machines.
* **Eliminates Metal OOM:** Resolves `kIOGPUCommandBufferCallbackErrorOutOfMemory` command buffer failures on 24GB Apple Silicon Macs when evaluating models with 180+ compute graph splits.
* **Dynamic Context Headroom:** Automatically scales `effective_ctx` for large multi-turn tool payloads (tested with 25KB+ tool responses) to prevent KV cache saturation.

#### 6. Multi-Turn Resident Model Caching (`src/server/manager.rs`)
* Retains active models in memory between multi-turn tool execution steps without redundant reloads.
* Enforces server context limits to safeguard against client requests requesting oversized context windows.

---

## [0.2.2] - 2026-08-20

### ✨ Features & Bug Fixes

#### 1. Sampler State Synchronization (`llama_sampler_accept`)
* Integrated `llama_sampler_accept` into `LlamaSampler::sample()` to ensure newly sampled tokens are registered in the sampler chain.
* **Fixes Repetition Loops:** Resolves infinite word repeating loops (`type, type, type...`) during tool call generation on models like Qwen 2.5 / 3.8.

#### 2. Max 90% Unified Memory Limit Guard
* Added a hard 90% physical system memory limit (`(hw.memory.total_bytes * 0.90)`) for Metal GPU offloading (`compute_gpu_budget`) and RAM keep-resident mode (`load_model`).
* Prevents total memory exhaustion and system instability on Apple Silicon Macs (e.g. 24GB M-series).

#### 3. Expanded Native Tool Call Format Support (Mistral 24B & Qwen)
* Added support for `[TOOL_CALLS] [...]` array structures (standard Mistral v3 / Mistral 24B tool calling format) in `parse_tool_calls`.
* Reverted experimental `muse-glimmer` additions to maintain clean macOS compatibility.

---

## [0.2.1] - 2026-08-16

### 🚀 Major Highlights & Real-World Agent Demo
* **Demonstration & Verification:** Tested and validated with the **[Tealkit Agentic App](https://github.com/lschaffer/tealkit)** (Windows native application running on Windows 11) connected over local LAN to the **Hypura engine running on a Mac mini**.
* **Hardware & Engine:** Ran 100% locally on **Apple Silicon Mac mini M4 Pro (24 GB Unified RAM)** with **`devstral-small-2:24b`** (Mistral 3 architecture) with a **12k context window** under full Metal GPU acceleration.
* 🎥 **Video Demo:** Watch the cross-platform agentic workflow in action on YouTube: **[https://youtu.be/i28xrFum3KM](https://youtu.be/i28xrFum3KM)**

---

### ✨ Features & Enhancements

#### 1. Dynamic On-Demand Multi-Model Serving (`hypura serve`)
* `hypura serve` can now start as a dynamic background daemon without specifying a model upfront.
* Models are loaded on-demand when client requests arrive at `/api/generate` or `/api/chat`.
* Automatically hot-swaps models in GPU/Unified memory when the client selects a different model.
* Caches active models for instant response times on subsequent requests.

#### 2. Zero-Copy Ollama Model Sharing (`src/server/registry.rs`)
* Hypura automatically discovers all models installed in Ollama (`~/.ollama/models` or `$OLLAMA_MODELS`) by parsing manifests and mapping directly to `blobs/sha256-*` GGUF files.
* **Zero disk duplication:** Access all your downloaded Ollama models seamlessly without copying or manual symlinking.

#### 3. Native Ollama & OpenAI Tool Calling Support (`src/server/chat.rs`)
* Added full native tool calling parser and JSON schema prompt formatting.
* Supports Gemma 4 channel syntax (`<|tool_call>call:func{...}<tool_call|>`), standard ChatML JSON/XML tool calls, and OpenAI function calling structures.
* Automatically filters internal thought tokens (`<|channel>thought...<channel|>`) to ensure clean responses for client agents (Cline, Roo Code, Tealkit, Open WebUI).

#### 4. Dynamic Context Sizing & Auto-Expanding KV Cache
* Added `num_ctx` support in `GenerateOptions` and client request payloads.
* Context size is dynamically tokenized and allocated per-request (`effective_ctx = (prompt_len + max_tokens).max(config.n_ctx)`).
* Prevents `KV cache full / failed to find a memory slot` errors when prompts contain large tool schemas or long multi-turn conversations.

#### 5. New CLI Commands & Monitoring APIs
* **`hypura list` (`src/cli/list.rs`):** Displays all available local and Ollama models with parameter counts, quantization levels, architectures, and sizes.
* **`hypura ps` (`src/cli/ps.rs`):** CLI tool to inspect active models loaded in memory, context sizes, and GPU offload status.
* **`GET /api/ps` (`src/server/routes.rs`):** Standard Ollama-compatible process status endpoint.

#### 6. Multimodal GGUF LLM Loading Support
* Patched `llama.cpp` loader (`llama_model_loader::done_getting_tensors`) to tolerate unmapped multimodal vision/audio encoder tensors.
* Enables single-file loading of unified multimodal GGUF models (e.g. Mistral-Small 3.2 24B / Pixtral, Gemma 4) directly for text generation and tool calling.

#### 7. Tailscale Funnel & Public HTTPS Script (`start_hypura_funnel.sh`)
* Added automated startup script with background Tailscale Funnel configuration (`tailscale funnel --bg --yes 6000`).
* Displays public HTTPS endpoints (`https://<mac>.<tailnet>.ts.net`) for remote agent access over SSL.

---

### 📚 Documentation
* Added **[docs/MEMORY_SIZING.md](docs/MEMORY_SIZING.md)**: Detailed memory breakdown tables, KV cache calculation formulas, and context window sizing for Apple Silicon Unified RAM architectures.
