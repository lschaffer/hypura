```
 _   _
| | | |_   _ _ __  _   _ _ __ __ _
| |_| | | | | '_ \| | | | '__/ _` |
|  _  | |_| | |_) | |_| | | | (_| |
|_| |_|\__, | .__/ \__,_|_|  \__,_|
       |___/|_|
   High-speed & storage-tier-aware LLM inference for Apple Silicon
```

[![Latest Release](https://img.shields.io/github/v/release/lschaffer/hypura?style=for-the-badge&color=ec6607)](https://github.com/lschaffer/hypura/releases/latest)
[![Platform](https://img.shields.io/badge/macOS-Apple%20Silicon%20(M1%E2%80%93M6)-black?style=for-the-badge&logo=apple)](https://github.com/lschaffer/hypura/releases/latest)
[![Windows & Linux Vulkan/CUDA](https://img.shields.io/badge/Windows%20%26%20Linux-Vulkan%20%2B%20CUDA%20(hypura__vk)-dc2626?style=for-the-badge&logo=vulkan)](https://github.com/lschaffer/hypura_vk)
[![Notarized](https://img.shields.io/badge/Apple-Signed%20%26%20Notarized-2ea44f?style=for-the-badge)](https://github.com/lschaffer/hypura/releases/latest)
[![API](https://img.shields.io/badge/API-OpenAI%20%2B%20Ollama-2563eb?style=for-the-badge)](#http-server-openai--ollama-compatible)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg?style=for-the-badge)](LICENSE)

> **Run 33.6 GiB `Qwen4-35B-A3B` (56.4B params) on a 24 GB Mac mini M4 Pro at `111.6 tok/s` prefill (`ubatch=2048`), up to `19.1 tok/s` generation, and `91–175 ms` Disk KV restore for 35K–42K-token tool prompts** — in a native, notarized macOS Menu Bar app.
>
> **[⬇ Download Latest Notarized macOS Installer (`.dmg`)](https://github.com/lschaffer/hypura/releases/latest)** &nbsp;|&nbsp; **[📊 Live 24 GB M4 Pro Benchmark (`Gemma 4` vs `Qwen 4` vs `Muse Glimmer 1.5`)](docs/LIVE_BENCHMARK_24GB_M4_PRO.md)** &nbsp;|&nbsp; **[🪟🐧 Windows & Linux Vulkan/CUDA (`hypura_vk`)](https://github.com/lschaffer/hypura_vk)**

| Platform | GPU Backend | Repository |
| :--- | :--- | :--- |
| **macOS (Apple Silicon M1–M6)** | Metal + Accelerate AMX | **[`lschaffer/hypura`](https://github.com/lschaffer/hypura)** *(this repo — notarized `.dmg` & Homebrew Cask)* |
| **Windows & Linux (NVIDIA / AMD / Intel)** | Vulkan & CUDA | **[`lschaffer/hypura_vk`](https://github.com/lschaffer/hypura_vk)** *(Hypura VK — published, tested on CUDA & Vulkan GPUs)* |

> [!NOTE]
> **Transparency / Development Model:** The code in this fork is authored by AI coding agents (**Antigravity**), while architecture decisions, hardware benchmarking, real-world testing, code signing/notarization, and releases are **directed, verified, and maintained by a human**.

![Hypura macOS Menu Bar & Live Dashboard running Qwen4-35B-A3B at 98K context on 24 GB Apple Silicon](docs/images/hypura-dashboard.jpg)

![Hypura Live Dashboard & Activity Log: 34,686/35,649 prefix tokens restored from Disk KV in 177ms, 66.5 tok/s prefill, 10.9 tok/s Qwen 4 generation](docs/images/hypura-disk-kv-live.jpg)
*Live 22-tool agent turn on a 24 GB Mac mini M4 Pro (`Qwen4-35B-A3B`, 33.6 GiB): **34,686 / 35,649 prefix tokens restored from Disk KV in `177 ms`** (`3,360 tok/s` effective prefill), `66.5 tok/s` new-token prefill (`1024/1024`), accelerating to **`10.9 tok/s`** generation.*

**Hypura** is a high-performance, storage-tier-aware LLM inference engine, CLI, and native macOS Menu Bar application for Apple Silicon (M1–M6).

* **Models that fit in Unified Memory** run at maximum Metal GPU speed — boosted by **Lossless Prompt-Lookup N-gram Speculative Decoding** (up to **2×+ faster** on coding & tool-calling tasks with **0 MB extra VRAM**), fused quantized Flash Attention (`Q8_0`/`Q4_0`), `2048/1024` Metal prefill batches, persistent KV prefix reuse, and Apple Accelerate AMX BLAS.
* **Models larger than Unified Memory** stream seamlessly across **GPU (Metal) $\to$ RAM $\to$ NVMe** without crashing macOS, using MoE expert-router interception, neuron caching (99.5% hit rate), and dense FFN pooling.
* **Drop-in OpenAI (`/v1/*`) & Ollama (`/api/*`) compatibility** with native multi-turn tool calling for **Qwen 3/3.5/3.8/4, Gemma 4, Muse Glimmer 1.5 (ATEM), Devstral / Mistral 3, GPT-OSS (Harmony), Granite 4, Nemotron, GLM-4, and Inkling 2**.

---

## ✨ What's New (Fork Highlights)

* **Native macOS Menu Bar App (`Hypura.app` & Notarized `.dmg`)**: Quiet menu bar daemon (`⚡`), **Live Dashboard & Model Manager (`Cmd+D`)** (real-time `tok/s`, GPU/RAM/NVMe placement bars, one-click Unload, Pull/Delete models, and Per-Model Profiles), Settings (`Cmd+,`), **Live Server Activity Log Window (`Cmd+L`)**, automatic CLI symlink (`~/.local/bin/hypura`), and Apple Developer ID notarization scripts.
* **Hybrid Metal+NVMe MoE, `1024/1024` Prefill & Live SSE Progress (v0.3.0–v0.3.2)**: Keeps ~26–28/40 hot MoE layers directly on Metal GPU while streaming overflow layers from permanent demand-paged virtual slots with background co-activation prefetching — running **`Qwen4-35B-A3B` (33.59 GiB / 56.4B params)** at **`56–68 tok/s` prefill** (`1024/1024`) and **`9–13.8 tok/s` generation** on a 24 GB Mac mini M4 Pro, while streaming live prefill progress (`hypura_status` + `delta.reasoning_content`) and ETA to clients and the Dashboard.
* **Context-Independent Disk KV Prefix Cache & Lossless N-gram Speculative Decoding**: Saves large 3K–35K+ agentic system+tools prefixes to `~/.hypura/kv_cache/` for **`~0.2s` restore** across restarts, model switches, and growing context windows (4K–256K UI presets + smart system-preserving overflow), and delivers up to **33.1 tok/s** (**2.08× faster**) on dense 24B coding models (`Devstral-Small-2-24B`). See **[docs/PERFORMANCE_OPTIMIZATIONS.md](docs/PERFORMANCE_OPTIMIZATIONS.md)**.
* **Multimodal Vision (`libmtmd` / `image_url`) & Full Model Management**: Auto-discovers `mmproj*.gguf` projectors for OpenAI `image_url` (`data:image/...;base64,...` / `file://...`) requests, plus `pull`/`rm`/`list` across Ollama Registry, Hugging Face Tree API, and `~/.ollama/models`.
* **Active Thinking Budget Cap & Full Thinking-Off Controls (v0.3.8)**: Automatically enforces effort-based thinking token ceilings (`minimal` → `512`, `low` → `1024`, `medium` → `2048`, `high` → `4096`), explicit per-request budgets (`thinking_budget` / `max_thinking_tokens` / `thinking.budget_tokens` / `reasoning.max_tokens`), and a Settings (`⌘,`) **Thinking Budget** selector (`HYPURA_THINKING_BUDGET`) — cleanly injecting each model's closing control tag (`</think>`, `<channel|>`, `<|eom|>`, `[/THINK]`) into the KV cache and SSE stream so reasoning models never burn their entire token budget overthinking. Honors `think: false`, `enable_thinking: false`, `chat_template_kwargs`, `thinking`, `reasoning`, and `max_completion_tokens`, with a default `max_tokens` of `8192`.
* **Native Meta Muse Glimmer 1.5, Configurable `ubatch` & Anti-Loop Guards (v0.3.5–v0.3.7)**: Native Muse Spark Open chat template & ATEM `<atem:function_calls>` parser, Settings UI **Prefill Batch (`ubatch`)** selector (`Auto` / `512` / `1024` / `2048` / `4096` — doubling Qwen 4 35K cold prefill to `111.6 tok/s`), DRY n-gram repetition sampling + periodic repetition-loop early stop, and pre-suffix multi-turn Disk KV checkpointing (`47,160 / 47,165` tokens reused across turns).
* **Compact SWA KV Cache (`swa_full=false`) & Up-to-date `llama.cpp` (`80d05b1e6`)**: Shrinks Gemma 4 26B SWA KV cache from `5.1 GiB` to **`212.5 MiB`** (~4.9 GB Metal VRAM freed) for **11.8× faster** 36K+ long-context prefill (`377–1,405 tok/s`, `38 tok/s` decode), alongside native `qwen4` / `qwen4exp`, Metal BF16 & `TQ1_0`, `libmtmd` vision, modern 2026 quantizations (`NVFP4`, `MXFP4`, `Q2_0`, `Q1_0`, `TQ1_0`, `TQ2_0`, `F8_E4M3`), multi-shard split GGUFs, and Apple Accelerate BLAS (`AMX`).

---

## ⚡ Performance Benchmarks

### Apple M4 Pro (24 GB Unified Memory, 273 GB/s) — 2026 Coding & Agentic Models

| Model | Active / Total | Size | Mode | Prefill / Gen Speed | Recommended `ctx` | Notes |
| :--- | :--- | :---: | :--- | :---: | :---: | :--- |
| **`lklimek/gemma4-text:26b-a4b-it-qat`** | 4B / 26B MoE | 13.4 GB | Full Metal (`swa_full=false`) | **372–1,405 tok/s** prefill / **36–55 tok/s** gen | `49152` (`q8_0`) | Fastest overall (`91 ms` Disk KV restore, `34.4s` 3-turn autonomous test) |
| **`Qwen 4 35B-A3B` (`qwen4-35b-a3b-q4_k_m`)** | 3B / 56.4B MoE+PLE | 33.6 GB | Hybrid Metal+NVMe (~25L GPU / 15L NVMe) | **111.6–127.3 tok/s** prefill (`ubatch=2048`) / **10.6–19.1 tok/s** gen | `65536` (`q8_0`) | 13.1 GB lazy PLE (`0 GB` RAM), `175 ms` Disk KV reuse, **quiet Mac fan** |
| **`Muse Glimmer 1.5 30B` (`muse-glimmer-1.5-latest`)** | 30B Dense + SWA | 15.0 GB | Full Metal (`swa_full=false`) | **89.3 tok/s** prefill / **12.4–12.7 tok/s** gen | `65536` (`q8_0`) | Native ATEM tool calling (`525 MiB` KV @ 64K, `102 ms` Disk KV) — [🎥 Watch Live Demo](https://thiescloud.com/thiesai/cumulusai/cumulusai_hypura_muse.mp4) |
| **`Devstral-Small-2-24B-Instruct-2512`** | 24B Dense | 14.3 GB | Full Metal + N-gram Spec | **33.1 tok/s** *(15.9 base)* | `16384`–`32768` (`q8_0`) | **2.08× coding speedup** (66% n-gram accept, 0 MB extra VRAM) |
| **`Qwen 3.8 27B` (`qwen3.8:27b`)** | 27B Hybrid SSM | 15.7 GB | Full Metal | **14–17 tok/s** | `16384`–`32768` (`q8_0`) | Top dense coding quality; tiny hybrid KV cache |
| **`Ministral 3 14B` / `Qwen 3 14B`** | 14B Dense | 8.5 GB | Full Metal + N-gram Spec | **25–45 tok/s** | `32768`–`65536` (`q8_0`) | Huge context headroom for large repos |
| *`Inkling 2 Mini` (`inkling2_loop`)* | *5.4B / 26B Looped* | *15.5 GB* | *Requires 32 GB+ RAM* | *Partial CPU on 24 GB* | *`16384` (32 GB+ Mac)* | *48 looped layers + F16 KV exceeds 24 GB GPU limit* |

> 📊 **Full head-to-head cold & warm Disk KV benchmark logs + reproducible runner:** **[docs/LIVE_BENCHMARK_24GB_M4_PRO.md](docs/LIVE_BENCHMARK_24GB_M4_PRO.md)** & [`scripts/bench_live_compare.py`](scripts/bench_live_compare.py).

---

## 🎬 Real-World Agent Demos & Workflows

Hypura has been verified in production multi-turn agentic & MCP workflows:

* 📺 **[CumulusAI + Hypura: Muse Glimmer 1.5 30B Live Multi-Tool Telemetry Demo (MP4)](https://thiescloud.com/thiesai/cumulusai/cumulusai_hypura_muse.mp4)** — Live 64K-context autonomous tool calling (`102 ms` Disk KV restore) on a 24 GB Mac mini M4 Pro.
* 📺 **[CumulusAI + Hypura: Gemma 4 26B Checks Datalogger Flash Space](https://youtu.be/6BRQYrkONqg)** — Live diagnostic check of remote meteorological station storage via cloud API.
* 📺 **[CumulusAI + Hypura: Run an Oversized Qwen 3.8 27B on Mac mini M4 Pro](https://youtu.be/brzBlL2LutQ)** — Multi-station telemetry queries, temperature filtering, reasoning, and chart formatting on 24 GB Unified RAM.
* 📺 **[Tealkit + Hypura: Cross-Platform Native Agent Workflow](https://youtu.be/i28xrFum3KM)** — Windows 11 client orchestrating multi-step agent actions over LAN to Hypura on Apple Silicon.

See **[docs/REAL_WORLD_TESTS.md](docs/REAL_WORLD_TESTS.md)** and **[docs/LIVE_BENCHMARK_24GB_M4_PRO.md](docs/LIVE_BENCHMARK_24GB_M4_PRO.md)** (head-to-head `Qwen 4 35B-A3B` vs `Gemma 4 26B` vs `Muse Glimmer 1.5 30B` + [`scripts/bench_live_compare.py`](scripts/bench_live_compare.py)) for detailed evaluations and live agent benchmarks.

---

## 📦 Installation

### Option 1: Download Signed & Notarized macOS App (Recommended)
1. Download **`Hypura-v0.3.9-macOS-arm64.dmg`** from **[GitHub Releases](https://github.com/lschaffer/hypura/releases/latest)**.
2. Drag **Hypura** into `/Applications` and launch it — the `⚡` icon appears in your Menu Bar.
3. Click **Install CLI** in the menu bar to link `~/.local/bin/hypura` for terminal use (`hypura list`, `hypura pull`, `hypura serve`).

**Or install via Homebrew (Apple Silicon):**
```sh
brew tap lschaffer/tap
brew trust lschaffer/tap
brew install --cask lschaffer/tap/hypura
```

### Option 2: Build Native macOS Menu Bar App from Source
Build and install the native macOS Menu Bar app (includes embedded binary, Dashboard `⌘D`, Settings `⌘,`, Live Log Window `⌘L`, and automatic `~/.local/bin/hypura` CLI symlink):

```sh
git clone --recurse-submodules https://github.com/lschaffer/hypura.git
cd hypura

# Build & install /Applications/Hypura.app
./scripts/package_macos_app.sh
cp -R dist/Hypura.app /Applications/
open /Applications/Hypura.app

# Or build a distributable drag-and-drop .dmg installer:
./scripts/package_dmg.sh
```

See **[docs/MACOS_APP_AND_CLI_GUIDE.md](docs/MACOS_APP_AND_CLI_GUIDE.md)** for Settings (`Cmd+,`), Log Window (`Cmd+L`), and Apple Notarization (`scripts/create_xcarchive.sh`).

### Option 3: CLI Build from Source
Requires Rust 1.75+ and CMake (for vendored `llama.cpp`).

```sh
cargo build --release
# Binary is at target/release/hypura
```

---

## 🚀 Quick Start (CLI)

```sh
# 1. Profile your hardware once (cached)
hypura profile

# 2. List all discovered local GGUF + Ollama (~/.ollama/models) models
hypura list

# 3. Pull a model from Hugging Face, Ollama Registry, or direct URL
hypura pull unsloth/Devstral-Small-2-24B-Instruct-2512-GGUF:Q4_K_M
hypura pull qwen3.8:27b
hypura pull qwen2.5:3b

# 4. Start dynamic multi-model HTTP server (loads models on demand, auto-unloads when idle)
hypura serve -p 6000 -c 32768 --kv-quant q8_0 --idle-timeout 1800

# 5. Or pre-warm a specific model directly
hypura serve "Devstral-Small-2-24B-Instruct-2512-Q4_K_M" -p 6000 -c 16384

# 6. Remove a model to reclaim disk space
hypura rm Inkling-2-Mini-UD-Q4_K_M

# 7. Run one-shot or interactive CLI inference / inspect / benchmark
hypura run ./model.gguf --prompt "Hello, world"
hypura inspect ./model.gguf
hypura bench ./model.gguf
```

---

## 🌐 HTTP Server (OpenAI & Ollama Compatible)

Drop-in local backend for **Cline, Cursor, Continue.dev, Aider, OpenCode, OpenClaw, LangChain**, and any OpenAI or Ollama SDK.

### Supported API Endpoints

| Endpoint | Standard | Description |
| :--- | :--- | :--- |
| `GET /` | Common | Health check |
| `GET /v1/models` | OpenAI | List all registered local & Ollama models |
| `POST /v1/chat/completions` | OpenAI | Chat completions (JSON or SSE `stream: true`), multi-turn `tool_calls`, `think` / `reasoning_effort` control |
| `POST /v1/completions` | OpenAI | Prompt completions (JSON or SSE streaming) |
| `GET /api/tags` | Ollama | List available models |
| `GET /api/ps` | Ollama | Active loaded model memory status |
| `GET /api/version` | Ollama | Server version |
| `POST /api/show` | Ollama | Model GGUF metadata & chat template |
| `POST /api/generate` | Ollama | Text completion (streaming NDJSON or single response) |
| `POST /api/chat` | Ollama | Chat completion (streaming NDJSON or single response) + tool calls |
| `POST /api/pull` | Ollama | Download GGUF model with streaming NDJSON progress |
| `DELETE /api/delete` | Ollama | Delete model files (multi-shard aware) & refresh registry |
| `GET /api/hypura/status` | Hypura | Live telemetry: active model, GPU/RAM/NVMe split, `tok/s`, Disk KV stats & live `prefill_progress` |
| `POST /api/hypura/unload` | Hypura | Immediately unload active model to reclaim Unified Memory |
| `GET/POST/DELETE /api/hypura/profiles` | Hypura | Manage per-model overrides (`context_size`, `kv_quant`, `reasoning_effort`, `mmproj_path`) |

### 3-Line Setup for Coding Agents & UIs

Point any OpenAI-compatible coding agent to `http://127.0.0.1:6000/v1` (any API key string works, e.g. `hypura`):

* **Cline / Roo Code**: API Provider → `OpenAI Compatible` · Base URL `http://127.0.0.1:6000/v1` · Model `qwen4-35b-a3b-q4_k_m` (or `Devstral-Small-2-24B-Instruct-2512-Q4_K_M`).
* **Cursor**: Settings → Models → Override OpenAI Base URL → `http://127.0.0.1:6000/v1` · Add custom model name from `hypura list`.
* **Continue.dev (`config.yaml`)**:
  ```yaml
  models:
    - name: Hypura Qwen 4
      provider: openai
      apiBase: http://127.0.0.1:6000/v1
      apiKey: hypura
      model: qwen4-35b-a3b-q4_k_m
  ```
* **Open WebUI**: Connections → OpenAI API URL `http://host.docker.internal:6000/v1` (or Ollama URL `http://host.docker.internal:6000`).
* **Coding Agent Skill**: See **[skills/hypura/SKILL.md](skills/hypura/SKILL.md)** for live SSE `hypura_status` / `reasoning_content` prefill progress integration, Disk KV prefix caching tips, and runtime tuning.

### Server CLI Options

```text
hypura serve [OPTIONS] [MODEL]

Options:
  -m, --model <MODEL>                  Optional initial model to pre-load (dynamic if omitted)
      --host <HOST>                    Host to bind to [default: 127.0.0.1]
  -p, --port <PORT>                    Port to bind to [default: 8080]
  -c, --context <N>                    Default context length [aliases: --ctx-size] [default: 4096]
      --models-dir <PATH>              Custom models directory to scan
      --ollama-models <PATH>           Ollama models directory [default: ~/.ollama/models]
      --idle-timeout <SECONDS>         Auto-unload model after idle seconds (0 to disable) [default: 0]
      --kv-quant <TYPE>                KV cache quantization: f16, q8_0, or q4_0
```

### Usage with OpenAI Python SDK

```python
from openai import OpenAI

client = OpenAI(
    base_url="http://127.0.0.1:6000/v1",
    api_key="hypura",  # Any string
)

response = client.chat.completions.create(
    model="Devstral-Small-2-24B-Instruct-2512-Q4_K_M",
    messages=[{"role": "user", "content": "Write a thread-safe LRU cache in Rust."}],
    stream=True,
)

for chunk in response:
    if chunk.choices[0].delta.content:
        print(chunk.choices[0].delta.content, end="", flush=True)
print()
```

---

## 🧠 How Storage-Tier Scheduling Works

Hypura parses the GGUF header, profiles your hardware (Metal working set, Unified RAM, NVMe throughput), and solves a placement optimization assigning every tensor to the optimal tier:

* **GPU (Metal)** — Norms, embeddings, attention layers, and resident weights (`recommendedMaxWorkingSetSize`).
* **RAM** — Overflow layers accessed via zero-copy mmap, accelerated by Apple Accelerate BLAS (AMX) + CPU weight repacking.
* **NVMe** — Oversized MoE experts or dense FFN tensors streamed via direct read-only I/O (`F_NOCACHE` + `pread`) through a dynamically-sized memory pool with prefetch lookahead.

---

## 🏗️ Architecture & Documentation

Hypura is a Cargo workspace with two crates (`hypura` and `hypura-sys` wrapping vendored `vendor/llama.cpp`) plus a zero-dependency AppKit Swift menu bar launcher (`mac-app/HypuraMenuApp.swift`).

| Module / Doc | Purpose |
| :--- | :--- |
| [`docs/PERFORMANCE_OPTIMIZATIONS.md`](docs/PERFORMANCE_OPTIMIZATIONS.md) | Deep dive into v0.2.9 speed optimizations, N-gram speculative decoding & 2026 benchmarks |
| [`docs/MACOS_APP_AND_CLI_GUIDE.md`](docs/MACOS_APP_AND_CLI_GUIDE.md) | macOS Menu Bar App (`Hypura.app`), Settings, Log Window, DMG & Notarization guide |
| [`CHANGELOG.md`](CHANGELOG.md) | Full release history |
| `src/compute/inference.rs` | Inference engine, prefix KV reuse, state checkpoints, N-gram speculative decoding |
| `src/compute/nvme_backend.rs` | Custom GGML buffer type, MoE expert / FFN streaming pool, neuron cache |
| `src/scheduler/placement.rs` | LP + greedy tensor placement across GPU / RAM / NVMe tiers |
| `src/model/pull.rs` | Ollama Registry, Hugging Face Tree API & resumable `curl` model downloader |
| `src/server/chat.rs` & `streaming.rs` | Multi-architecture chat templates, tool-call parsers & SSE/NDJSON stream filter |

---

## ❓ FAQ

### Will Hypura wear out my SSD?
**No.** Hypura only performs **read-only** `pread()` calls (`F_NOCACHE`) during inference — SSD wear is caused by write cycles, not reads. Normal inference writes zero bytes to your SSD.

### How do I disable speculative decoding for A/B testing?
Run with `HYPURA_DISABLE_SPECULATIVE=1 hypura serve ...`.
