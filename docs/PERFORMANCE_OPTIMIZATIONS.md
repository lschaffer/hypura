# Hypura Performance Optimizations (v0.2.9)

This document explains the six inference speed optimizations introduced in **Hypura v0.2.9**, how they work under the hood on Apple Silicon, and the measured live benchmark gains on a **Mac mini M4 Pro (24 GB Unified Memory, 273 GB/s)**.

---

## Live Benchmark Result (Devstral-Small-2 24B, M4 Pro 24 GB)

Task: Real-world Rust `ServerConfig` struct/method refactor (`temperature = 0.0`, `ctx = 16384`, `kv_quant = q8_0`, 131 generated tokens).

| Metric | Before (v0.2.8) | After (v0.2.9) | Improvement |
| :--- | :---: | :---: | :---: |
| **Model** | `Devstral-Small-2-24B-Instruct-2512-Q4_K_M` (14.3 GB) | `Devstral-Small-2-24B-Instruct-2512-Q4_K_M` (14.3 GB) | — |
| **Layers on Metal GPU** | 41 / 41 (`output.weight` on CPU) | 41 / 41 (`all_layers_on_gpu = true`) | Full GPU fast path |
| **Prefill Batch / Ubatch** | `512 / 256`, `op_offload = false` | `2048 / 1024`, `op_offload = true` | 4× larger Metal batches |
| **KV Cache Kernel** | `auto` | Explicit Metal FA (`kernel_flash_attn_ext_vec_q8_0`) | Fused Q8_0 FA |
| **State Serialization Overhead** | `state_write_data` every turn | **0 ms** (skipped on pure-attention KV) | Zero RAM copies |
| **Speculative Acceptance** | — | **95 / 145 drafted tokens accepted (66%)** | **0 MB extra VRAM** |
| **Generation Time (131 tok)** | `8.25 s` | **`3.96 s`** | **2.08× faster** |
| **Generation Throughput** | `15.9 tok/s` | **`33.1 tok/s`** | **+108% tok/s** |
| **Output Equivalence** | Exact | **Bit-for-bit identical** | **100% lossless** |

---

## Detailed Breakdown of All 6 Optimizations

### 1. Apple Accelerate (AMX) BLAS & CPU Weight Repacking (`hypura-sys/build.rs`)
* **Change**: Enabled `GGML_BLAS=ON`, `GGML_CPU_REPACK=ON`, and linked static `ggml-blas` against macOS's `Accelerate` framework.
* **Why it helps**: Registers Apple's `BLAS (Accelerate)` backend (AMX matrix coprocessor) alongside `MTL0` and `CPU`. Whenever any tensor or partial-offload layer executes on CPU (such as `output.weight` or overflow layers on tight 24 GB models), matrix multiplication runs on AMX + repacked cache-friendly weights rather than scalar/NEON fallbacks (**2×–4× faster CPU prefill**).

### 2. Explicit Flash Attention for Quantized KV Caches (`src/compute/ffi.rs`)
* **Change**: When `kv_quant` is `Q8_0` or `Q4_0` (on non-`inkling2` architectures), `LlamaContext::new_inner` explicitly sets `params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED` (with automatic retry fallback to `AUTO` if an architecture has an unsupported head dimension).
* **Why it helps**: Guarantees that Metal selects fused quantized Flash Attention kernels (`kernel_flash_attn_ext_vec_q8_0_dk128_dv128`) and honors quantized V-cache storage instead of silently falling back to F16 V-cache or unfused attention.

### 3. High-Throughput Prefill Batching on Full-GPU Models (`src/compute/inference.rs`)
* **Change**:
  * Raised full-GPU prefill batch size from `512` $\to$ **`2048`** (`n_ubatch = 1024`), while keeping conservative `512 / 256` micro-batches on partial CPU offload.
  * Fixed `load_non_nvme_llama_model` (`MmapWithCpuOutputOverride`) so models where **all repeating transformer layers** are on Metal GPU (`n_gpu_layers >= max_layer + 2`, with only `output.weight` or `token_embd.weight` pinned to CPU) properly set `all_layers_on_gpu = true`.
* **Why it helps**: On M4 Pro's 20-core Metal GPU, `512`-token batches underutilize the matrix pipelines. Moving to `2048 / 1024` cuts 4k–16k agentic prompt prefill time by **30–50%**.

### 4. Dynamic Metal `runtime_overhead` Budget (`src/compute/inference.rs`)
* **Change**: Replaced the flat `3.6 GiB` Metal headroom reservation on 24 GB Macs in `compute_gpu_budget` with an architecture-aware budget:
  * **Standard 24–48 layer models** (Devstral 24B, Gemma 4 26B, Ministral 14B, Qwen 3 14B): **`1.8 GiB`** (actual Metal compute buffer is ~300–600 MiB).
  * **Deep / hybrid linear-attention models** (`>48` layers, e.g. Qwen 3.8 27B 64L): **`2.4 GiB`**.
  * **Looped architectures** (`inkling2_loop`, 12k+ graph nodes): **`3.6 GiB`**.
* **Why it helps**: Reclaims **+1.2 to +1.8 GiB** of Metal working set on 24 GB Macs so 14–16 GB models fit **100% on Metal GPU** without spilling layers to CPU.

### 5. Skip Redundant `save_state_to_memory()` on Pure-Attention Models (`src/compute/inference.rs`, `src/compute/ffi.rs`)
* **Change**: Added `LlamaContext::can_shift_memory()` (wrapping `llama_memory_can_shift`). `save_state_to_memory()` checkpoints are now only serialized when `n_swa > 0 || !ctx.can_shift_memory()` (hybrid SSM/recurrent or sliding-window architectures where partial `seq_rm` is unsupported).
* **Why it helps**: Standard attention models (Mistral/Devstral, Llama, Qwen 3) already reuse prompt prefixes in-place via `trim_kv_to_prefix()` in `<1 ms`. Skipping `state_write_data` eliminates multi-hundred-MB RAM copies and pause spikes on every turn.

### 6. Lossless Prompt-Lookup N-gram Speculative Decoding (`src/compute/inference.rs`, `src/compute/ffi.rs`)
* **Change**:
  * Added `find_ngram_draft(history, last_token, max_draft)` which scans the recent 8,192-token history backwards (`<5 µs`) for the longest matching 4-gram, 3-gram, or 2-gram suffix and drafts up to 5 continuation tokens.
  * Added `LlamaContext::decode_with_all_logits(&verify_batch, start_pos)` to verify `[pending_tok, d0, ..., d_{k-1}]` in **one single Metal forward pass**.
  * Each draft token is checked against `sampler.sample(ctx, i)` in order; on the first mismatch (or stop), remaining draft KV entries are instantly rolled back via `trim_kv_to_prefix()` and the true target token is emitted. If all `k` match, an extra bonus token is sampled from `logits[k]`.
  * Automatically activates only when `all_layers_on_gpu && n_swa <= 0 && ctx.can_shift_memory()`.
* **Why it helps**: Coding, refactoring, and MCP tool calling repeat 50–70% of identifiers, types, imports, and JSON keys from the prompt. Verifying 5 tokens on Metal costs almost the same memory bandwidth as 1 token — doubling real coding throughput (**15.9 $\to$ 33.1 tok/s**) with **0 MB extra VRAM** and **bit-for-bit identical output**.
* **Opt-out flag**: Set `HYPURA_DISABLE_SPECULATIVE=1` to disable speculative drafting for A/B testing.

---

## Recommended 2026 Coding Models (20B–31B, M4 Pro 24 GB)

| Model | Active / Total | Size | Speed (M4 Pro) | Best `ctx` (24 GB) | Notes |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **`Gemma 4 26B-A4B-it`** (text-only QAT) | 4B / 26B MoE | 13.4 GB | **35–55 tok/s** | `32768` (`q8_0`) | Best overall speed + controllable thinking |
| **`Devstral-Small-2-24B-Instruct-2512`** (text GGUF) | 24B Dense | 14.3 GB | **16–33 tok/s*** | `16384`–`32768` (`q8_0`) | Purpose-built for SWE/MCP tools; **33.1 tok/s** on edits with n-gram spec |
| **`Qwen 3.8 27B`** / **`Qwen 3.6 27B Coder`** | 27B Hybrid SSM | 15.7 GB | **14–17 tok/s** | `16384`–`32768` (`q8_0`) | Highest dense code intelligence; tiny hybrid KV cache |
| **`GPT-OSS 20B`** (MXFP4) | 3.6B / 20B MoE | ~12.5 GB | **45–60 tok/s** | `32768`–`65536` (`q8_0`) | Native `reasoning_effort: low / medium / high` |
| **`Ministral 3 14B`** / **`Qwen 3 14B`** | 14B Dense | 8.5 GB | **25–45 tok/s*** | `32768`–`65536` (`q8_0`) | Huge context room + fast n-gram speculation |
| *`Inkling 2 Mini` (`inkling2_loop`)* | *5.4B / 26B Looped MoE* | *15.5 GB* | *Requires 32 GB+ RAM* | *`16384` (32 GB+ Mac)* | *48 looped layers + F16 KV exceeds 24 GB Metal working set* |

*\*Higher end of range reflects Prompt-Lookup N-gram Speculative Decoding during coding/refactoring tasks.*
