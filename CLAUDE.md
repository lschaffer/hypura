# Hypura (`CLAUDE.md`)

Storage-tier-aware LLM inference engine, HTTP server (OpenAI + Ollama APIs), CLI, and native macOS Menu Bar app for Apple Silicon (`M1`–`M6`). Places tensors across **GPU (Metal) → RAM → NVMe** so models that fit in unified memory run at peak Metal speed while oversized models (e.g. `Qwen4-35B-A3B` 33.6 GiB on a 24 GB Mac) stream smoothly without OOM.

> For using Hypura from a coding agent (API endpoints, SSE prefill progress, tool calling, profiles, tuning knobs), see **[skills/hypura/SKILL.md](skills/hypura/SKILL.md)**.

---

## Architecture

- **Cargo workspace:** root `hypura` crate (`v0.3.8`) + `hypura-sys` (C/C++ FFI bindings)
- **llama.cpp:** vendored submodule at `vendor/llama.cpp/` (`80d05b1e6` — native `qwen4`/`qwen4exp`, Metal BF16 & `TQ1_0`, `libmtmd` vision, NVFP4/MXFP4/TQ1/TQ2, Apple Accelerate AMX BLAS), built via CMake in `hypura-sys/build.rs`
- **CLI binary:** `hypura` (embedded inside `Hypura.app/Contents/MacOS/hypura-bin`, symlinked to `~/.local/bin/hypura`)
- **macOS Menu Bar App:** `mac-app/HypuraMenuApp.swift` (pure AppKit, `LSUIElement=true`) — Live Dashboard (`⌘D`), Settings (`⌘,`), Activity Log (`⌘L`), model profile manager, and server lifecycle controls
- **Library-first:** all core logic lives in `src/lib.rs` modules; `src/main.rs` is a thin CLI wrapper

---

## Key Modules

### Scheduler & Model Analysis
- `src/scheduler/placement.rs` — LP + greedy tensor placement (`compute_tier_capacities`, `try_expert_streaming_assign`, `try_dense_ffn_streaming_assign`) with Hybrid Metal + NVMe MoE assignment (~26–28/40 Qwen 4 MoE layers on Metal on 24 GB Macs)
- `src/scheduler/types.rs` — `MemoryBudget`, `PlacementPlan`, `InferenceMode`, `KvQuantization`
- `src/model/tensor_role.rs` — tensor classification (`MoeFusedExperts`, `NgramEmbedding` for 0-RAM lazy PLE/engram tables, attention, norms)
- `src/model/pull.rs` — model downloader (aliases, Hugging Face Tree API, Ollama Registry, direct URLs)
- `src/profiler/` — hardware profiling (CPU cores, Metal `recommendedMaxWorkingSetSize`, RAM bandwidth, NVMe sequential/random throughput)

### Inference, NVMe Backend & Vision
- `src/compute/inference.rs` — core inference engine:
  - `load_model`, `generate_from_loaded`, `generate_with_nvme_scheduling`
  - `1024/1024` Hybrid ExpertStreaming prefill batching (`2048/1024` full-GPU)
  - Lossless Prompt-Lookup N-gram Speculative Decoding (full-GPU, partial-offload, and hybrid recurrent state-snapshot rollback)
  - Smart context-overflow handling (`compute_prompt_budget`, `truncate_prompt_preserving_system`, graceful stop at `n_ctx`)
  - Real-time `PrefillProgress` channel emission
- `src/compute/nvme_backend.rs` — multi-threaded `IoPool` (`F_NOCACHE`), custom GGML buffer type (`Hypura_NVMe`), demand-paged permanent virtual expert pool (`preallocate_virtual_pool_slots`), async co-activation prefetch (`prefetch_experts_pooled`), coalesced prefill reads for `n_tokens >= 64`, strict router bounds validation
- `src/compute/vision.rs` — multimodal image evaluation via statically linked `libmtmd` (`mtmd`, `vendor-hash`, `vendor-wuffs`) + automatic `mmproj*.gguf` discovery
- `src/compute/ffi.rs` — safe Rust wrappers over `llama.cpp` / `ggml` / `mtmd`

### Caches
- `src/cache/disk_kv.rs` — context-independent persistent Disk KV prefix cache (`~/.hypura/kv_cache/`, 8 GiB LRU, `<40 KB` `.tok` sidecars, system+tools boundary detection, backward-compatible with legacy `_c<ctx>_q<quant>_` files)
- `src/cache/neuron_cache.rs` — O(1) lazy-generation LRU cache for NVMe expert slices with interior page-aligned `MADV_FREE`
- `src/cache/coactivation.rs` — same-layer & cross-layer expert co-activation predictor (`~/.hypura/coactivation/`)
- `src/cache/kv_cache.rs` — KV sequence memory management & windowed compaction

### HTTP Server & Tool Calling
- `src/server/routes.rs` — Axum HTTP router:
  - OpenAI: `/v1/models`, `/v1/chat/completions`, `/v1/completions`
  - Ollama: `/api/tags`, `/api/ps`, `/api/show`, `/api/chat`, `/api/generate`, `/api/pull`, `/api/delete`, `/api/version`
  - Hypura telemetry & control: `GET /api/hypura/status` (includes live `prefill_progress`), `POST /api/hypura/unload`, `GET/POST/DELETE /api/hypura/profiles`
- `src/server/manager.rs` — dynamic multi-model lifecycle, safe per-model native context clamping, idle auto-unload, perf tracking
- `src/server/chat.rs` — prompt formatting & multi-format tool-call parser (Qwen 3/3.5/3.8/4 XML, Gemma 4, Mistral/Devstral, GPT-OSS Harmony, Granite 4, Nemotron, GLM-4, Inkling 2)
- `src/server/streaming.rs` — OpenAI SSE & Ollama NDJSON streaming, `<think>`/`<tool_call>` stream filtering, 10s keep-alive heartbeats, live `hypura_status` + `[Hypura]` `delta.reasoning_content` prefill progress emission
- `src/server/profiles.rs` — per-model overrides persisted at `~/.hypura/profiles.json` (`context_size`, `kv_quant`, `reasoning_effort`, `mmproj_path`)
- `src/server/registry.rs` — unified model discovery across local GGUF folders + `~/.ollama/models`

---

## Build, Test & Packaging

```sh
# Run unit tests (note: profiler::gpu test requires Metal outside sandbox)
cargo test --lib cache::
cargo test --lib compute::
cargo test --lib scheduler::
cargo test --lib server::

# Release binary
cargo build --release
# -> target/release/hypura

# Compile macOS Menu Bar app + bundle dist/Hypura.app
./scripts/package_macos_app.sh

# Build Xcode Archive for Developer ID notarization (dist/Hypura.xcarchive)
./scripts/create_xcarchive.sh --developer-id
```

### macOS Deployment Gotchas (Important!)
1. **Never overwrite a running binary in-place on Apple Silicon** — macOS kernel code-signature caching will `SIGKILL` (`zsh: killed`) the binary. Always unlink first, copy, then re-sign:
   ```sh
   rm -f /Applications/Hypura.app/Contents/MacOS/hypura-bin
   cp target/release/hypura /Applications/Hypura.app/Contents/MacOS/hypura-bin
   codesign --force -s - /Applications/Hypura.app/Contents/MacOS/hypura-bin
   codesign --force -s - /Applications/Hypura.app
   ```
   Unlinking first also keeps any in-flight inference request running safely on the old inode until the server restarts.
2. **Xcode Organizer Archive Signing**: `scripts/create_xcarchive.sh --developer-id` auto-detects `Apple Development` / `Developer ID` from the user's Keychain. If run in a restricted environment without Keychain access, it falls back to ad-hoc `-` (`No team found in archive` in Xcode). Re-sign the archive outside the sandbox with your Keychain identity and update `SigningIdentity` in `dist/Hypura.xcarchive/Info.plist`.
3. **DMG Packaging of Notarized `Hypura.app`**: Do **not** run `scripts/package_dmg.sh` on an already-notarized `dist/Hypura.app` (it rebuilds and replaces with an ad-hoc signature). Instead stage with `ditto dist/Hypura.app dist/dmg_staging/Hypura.app`, add `ln -s /Applications dist/dmg_staging/Applications`, and run `hdiutil create -volname Hypura -srcfolder dist/dmg_staging -ov -format UDZO dist/Hypura-vX.Y.Z-macOS-arm64.dmg`.
4. **Version Bumps**: Keep `Cargo.toml` (`version`), `scripts/package_macos_app.sh` (`BUILD_NUMBER`), `scripts/create_xcarchive.sh` (`BUILD_NUMBER`), and `CHANGELOG.md` in sync.

---

## Runtime Environment Tuning Knobs

| Env Variable | Default | Purpose |
| :--- | :--- | :--- |
| `HYPURA_PREFILL_UBATCH` | `1024` (hybrid) / `1024` (GPU) | Override prefill micro-batch size |
| `HYPURA_GPU_POOL_HEADROOM_MB` | `1536` | Extra headroom (MiB) reserved below `gpu_remaining` in Hybrid ExpertStreaming |
| `HYPURA_STREAM_PREFILL_REASONING` | `1` (enabled) | Stream `[Hypura] Prefill: ...` lines in `delta.reasoning_content` during SSE prefill (`0`/`false` disables) |
| `HYPURA_DISABLE_DISK_KV` | unset | Set to `1` to disable `~/.hypura/kv_cache/` persistent prefix caching |
| `HYPURA_DISABLE_SPECULATIVE` | unset | Set to `1` to disable lossless prompt-lookup N-gram speculative decoding |
| `HYPURA_SWA_FULL` | `0` (compact) | Set to `1` to force full-size SWA KV buffers instead of compact sliding-window KV (default saves ~5 GB VRAM on Gemma 4 26B) |
| `HYPURA_THINKING_BUDGET` | `0` (effort-based) | Global thinking-token ceiling (`512`/`1024`/`2048`/`4096`), `0` for effort defaults (`low=1024`/`medium=2048`/`high=4096`), `-1` to force thinking off |

---

## Benchmarks & Reference Hardware

### Apple M4 Pro (24 GB Unified Memory, ~19.07 GB Metal working set, 273 GB/s)
| Model | Size | Mode | Prefill / Gen Speed | Notes |
| :--- | :---: | :--- | :---: | :--- |
| `gemma4-text:26b-a4b-it-qat` | 13.4 GB | Full Metal | 35–55 tok/s | Best speed + multi-tool balance |
| `Devstral-Small-2-24B-Instruct-2512` | 14.3 GB | Full Metal + N-gram Spec | **33.1 tok/s** (15.9 base) | 2.08× coding speedup, 0 MB extra VRAM |
| `Qwen4-35B-A3B` (`qwen4-35b-a3b-q4_k_m`) | 33.6 GB | Hybrid Metal+NVMe (~26–28L GPU / 12–14L NVMe) | **56–68 tok/s** prefill (`1024/1024`), **9–13.8 tok/s** gen | 13.1 GB lazy PLE (`0 GB` RAM); 35K prefix restores in `~0.2s` from Disk KV |
| `qwen3.8:27b` | 15.7 GB | Full Metal | 14–17 tok/s | Hybrid SSM, tiny KV footprint |

### Apple M1 Max (32 GB Unified Memory, ~5.1 GB/s NVMe)
| Model | Size | Mode | tok/s | Notes |
| :--- | :---: | :--- | :---: | :--- |
| Mixtral 8x7B Q5_K_M | 30.9 GB | expert-streaming | 2.19 | 2.5× over keep-resident; 99.5% neuron cache hit |
| Llama 3.3 70B Q4_K_M | 39.6 GB | dense-FFN-streaming | 0.30 | 10× over FullStreaming; all 80 layers on Metal |

---

## Safety & Conventions

- **Commit style**: [Conventional Commits](https://www.conventionalcommits.org/) (`feat(scope):`, `fix(scope):`, `perf(scope):`, `docs:`, `chore(release):`).
- **Safety**: `bench --baseline` is hard-blocked when model exceeds `RAM - 4 GB` (override with `--force`). Always start with `--max-tokens 10` on untested oversized models.
- **Live server logs**: `Hypura.app` writes daemon stdout/stderr to `/tmp/hypura.log`. Never kill an active user inference request without checking `/tmp/hypura.log` first.
