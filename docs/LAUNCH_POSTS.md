# Hypura v0.3.4 — Launch & Promotion Kit

Ready-to-paste posts grounded in verified benchmarks on Apple Silicon (M4 Pro 24 GB & M1 Max 32 GB).

---

## 1. GitHub Repository Settings (5-Minute Quick Wins)
- **Description**: `Storage-tier-aware local LLM engine & notarized macOS Menu Bar app for Apple Silicon — run 33.6 GB Qwen 4 at 13.8 tok/s & 48K Gemma 4 at 38 tok/s on 24 GB Macs`
- **Topics** (space-separated for GitHub About box):
  `apple-silicon local-llm llama-cpp metal moe macos ollama-alternative mcp qwen4 gemma4 rust speculative-decoding openai-compatible nvme gguf coding-agent`
- **Social Preview Image**: [docs/images/hypura-dashboard.jpg](images/hypura-dashboard.jpg) (Menu Bar + Live Dashboard showing `qwen4-35b-a3b-q4_k_m`, GPU/RAM/NVMe split bars, and `tok/s`).

---

## 2. Hacker News (`Show HN`) — https://news.ycombinator.com/submit

> **Note:** Hacker News has no tags/topics — starting the title with `Show HN:` automatically places it in the **Show HN** section. Fill **title** + **url**, leave **text** empty, click **submit**, and immediately post the **First Comment** below on your new thread.

### Title (71 chars — HN limit is 80)
```text
Show HN: Hypura – Run 33.6GB Qwen4 and 48K Gemma4 on 24GB Apple Silicon
```

### URL
```text
https://github.com/lschaffer/hypura
```

### First Comment (Technical Systems Breakdown)
```text
Hi HN — I maintain this fork/extension of Hypura (Rust + vendored llama.cpp 80d05b1e6 + native AppKit menu bar UI) to make large 2026 coding/agentic MoE models actually usable on 24 GB Apple Silicon Macs. (Full transparency: the code is authored with AI coding agents while I direct architecture, benchmark on real hardware, sign/notarize, and maintain releases.)

Two concrete bottlenecks we ran into on a 24 GB Mac mini M4 Pro (Metal recommendedMaxWorkingSetSize ~19.07 GB) — and what fixed them:

1. Oversized MoE + Lazy PLE (Qwen4-35B-A3B, 33.59 GiB / 56.4B params, 13.1 GB per-layer token embedding table):
- Zero-RAM Lazy PLE + Hybrid Metal/NVMe MoE Split: Classify per_layer_token_embd.weight separately from resident weights, keep ~26–28 of 40 MoE layers + all attention/DeltaNet layers directly on Metal, and bind a custom GGML buffer type (Hypura_NVMe) only to the remaining ~12–14 overflow MoE layers.
- Demand-Paged Permanent Virtual Pool + Co-Activation Prefetch: Pre-allocate MAP_ANON virtual slots per fused expert tensor, stream active expert slices via a multi-threaded F_NOCACHE pread pool, track physical RAM residency in an O(1) LRU cache with interior page-aligned MADV_FREE eviction, and prefetch layer L+1's co-activated experts asynchronously while layer L computes.
- 1024/1024 Hybrid Prefill Coalescing: For large prefill micro-batches (n_tokens >= 64) where nearly all experts activate anyway, skip GPU->CPU router readback and do a single coalesced sequential read per fused tensor (doubling 32K–40K prefill speed to 56–68 tok/s; 9–13.8 tok/s decode).

2. Sliding-Window Attention KV bloat on Gemma 4 26B at 48K context:
- llama.cpp defaults to swa_full=true, allocating 5,100 MiB of SWA KV cache at 48K ctx and pushing a 13.4 GB model past Metal's working set.
- Switching to compact SWA KV buffers (swa_full=false) shrank SWA KV from 5,100 MiB to 212.5 MiB (~4.9 GB Metal VRAM freed), speeding up a 36,760-token 22-tool cold prefill 11.8x (288.4s -> 24.4s at 14.3K; full 36.7K prefill in 97.5s at 377 tok/s, peak 1,405 tok/s; 38.3 tok/s decode).

3. Agentic multi-turn latency & coding speed:
- Context-Independent Persistent Disk KV Prefix Cache (~/.hypura/kv_cache/): Detects the system+tools turn boundary and persists llama_state_seq_save_file snapshots keyed independently of dynamic n_ctx. Restoring a 34,686-token 22-tool agent prefix takes 177 ms on Qwen 4 (and 0.33s on cached Gemma 4 follow-up turns).
- Lossless Prompt-Lookup N-gram Speculative Decoding (0 MB extra VRAM): 2.08x speedup on Devstral-Small-2-24B (15.9 -> 33.1 tok/s) on coding/tool workflows.
- Live SSE prefill progress streaming, LAN binding toggle, Keep-on-Top Dashboard/Log windows, and drop-in OpenAI (/v1/*) + Ollama (/api/*) APIs.

Signed/notarized macOS .dmg (v0.3.4) is on GitHub Releases, or via Homebrew on Apple Silicon:
  brew tap lschaffer/tap && brew trust lschaffer/tap && brew install --cask lschaffer/tap/hypura

Feedback and profiling ideas from fellow Apple Silicon / llama.cpp hackers very welcome!
```

---

## 3. Reddit (`r/LocalLLaMA`, `r/LocalLLM`, `r/macapps`) — Show & Tell Post

### Title
```text
Running 33.6 GB Qwen 4 (56–68 tok/s prefill, 9–13.8 tok/s gen) & 48K Gemma 4 26B (11.8× faster prefill via swa_full=false, 38 tok/s gen) on a 24 GB Mac mini M4 Pro — Hypura v0.3.4 (open-source, notarized macOS app + Homebrew Cask)
```

### Body
```markdown
Like a lot of 24 GB Apple Silicon owners, I wanted to run large 2026 coding/agentic models (`Qwen4-35B-A3B` Q4_K_M is **33.59 GiB / 56.4B params** with its 13.1 GB per-layer token embedding table, and `Gemma 4 26B-A4B` at 48K context with 22 MCP tools) without OOMing macOS or waiting 10+ minutes per turn.

I've been building on top of [Hypura](https://github.com/lschaffer/hypura) (a Rust + vendored `llama.cpp` storage-tier-aware scheduler for Apple Silicon) and just released **v0.3.4** as a signed, Apple-notarized native macOS Menu Bar app (`.dmg` + Homebrew Cask) & CLI with drop-in OpenAI (`/v1/*`) and Ollama (`/api/*`) APIs. *(Note: authored with AI coding agents under human architecture, benchmarking, and maintenance.)*

### What actually moved the needle on a 24 GB M4 Pro (`19.07 GB` Metal working set):
1. **Compact SWA KV Cache (`swa_full=false`) — 11.8× Faster Gemma 4 Long-Context Prefill**: On `gemma4-text:26b-a4b-it-qat` at 48K context, switching SWA KV buffers from full-context to sliding-window cut SWA KV VRAM from **`5,100 MiB` → `212.5 MiB`** (~4.9 GB Metal VRAM freed). A 36,760-token 22-tool cold prefill dropped from `288.4s` → **`24.4s` at 14.3K** (full 36.7K in `97.5s` / `377 tok/s`, peak `1,405 tok/s`), with cached follow-up turns in **`0.33s`** and **`38.3 tok/s`** decode.
2. **Lazy-PLE Classification + Hybrid Metal/NVMe MoE Placement**: For `Qwen4-35B-A3B` (33.6 GiB), `per_layer_token_embd.weight` (`13.1 GB`) stays lazy-read on disk (`0 GB` RAM/VRAM), while **~26–28 of 40 MoE layers + all 41 attention/DeltaNet layers** stay resident on **Metal GPU**. Only the remaining **~12–14 MoE layers** stream on demand from NVMe through demand-paged virtual slots (`MAP_ANON` + `MADV_FREE`) with background co-activation prefetching.
3. **`1024/1024` Hybrid Prefill Batching**: Raising hybrid expert-streaming prefill from `512/256` to `1024/1024` and coalescing sequential SSD `pread`s on dense prefill chunks (`n_tokens >= 64`) pushed Qwen 4 32K–40K prefill from `~34 tok/s` to **`56–68 tok/s`**.
4. **Context-Independent Persistent Disk KV Prefix Cache (`~/.hypura/kv_cache/`)**: Automatically detects the system + tool-definitions boundary and saves `llama_state_seq_save_file` snapshots keyed independently of dynamic `n_ctx`. On my real 22-tool coding-agent workflow (**35,649 tokens**), Turn 2 restores **34,686 / 35,649 cached prefix tokens in `177 ms`**.
5. **Lossless Prompt-Lookup N-gram Speculative Decoding (0 MB extra VRAM)**: On models that fit fully on Metal, `Devstral-Small-2-24B-Instruct-2512` (Q4_K_M) jumped from `15.9 tok/s` → **`33.1 tok/s`** (**2.08× faster**, 66% acceptance on coding tasks).
6. **Native macOS Menu Bar App (`⌘D` Dashboard, `⌘L` Live Logs, Keep-on-Top, LAN toggle & Live SSE Prefill Progress)**: Streams live prefill progress (`hypura_status` JSON + `[Hypura]` lines in `delta.reasoning_content`), includes per-model profiles (`4K–256K` ctx, KV quant, reasoning effort), smart overflow trimming, and `libmtmd` vision (`image_url` + `mmproj*.gguf`).

### Verified Benchmarks (Mac mini M4 Pro, 24 GB Unified Memory)
| Model | Size | Mode | Speed |
| :--- | :---: | :--- | :--- |
| `gemma4-text:26b-a4b-it-qat` | 13.4 GB | Full Metal (`swa_full=false`) | **377–1,405 tok/s** prefill / **38–55 tok/s** gen (`0.33s` cached turn) |
| `Devstral-Small-2-24B-Instruct-2512` | 14.3 GB | Full Metal + N-gram Spec | **33.1 tok/s** (15.9 base) |
| `Qwen4-35B-A3B` (`Q4_K_M`) | 33.6 GB | Hybrid Metal+NVMe | **56–68 tok/s** prefill / **9–13.8 tok/s** gen (`177 ms` Disk KV restore) |
| `qwen3.8:27b` | 15.7 GB | Full Metal | **14–17 tok/s** |

- **Repo**: https://github.com/lschaffer/hypura
- **Signed & Notarized macOS `.dmg` (`v0.3.4`)**: https://github.com/lschaffer/hypura/releases/latest
- **Homebrew (Apple Silicon)**: `brew tap lschaffer/tap && brew trust lschaffer/tap && brew install --cask lschaffer/tap/hypura`
- Works directly with your existing `~/.ollama/models` folder, or pull GGUFs from Hugging Face / Ollama Registry via `hypura pull`.

Happy to answer any questions about `swa_full=false`, the Metal/NVMe virtual-slot pool, `MADV_FREE` eviction, or Disk KV caching!
```

---

## 4. X / Twitter & LinkedIn Short Post

```text
Just shipped Hypura v0.3.4 — an open-source, Apple-notarized local LLM engine & menu bar app for Apple Silicon (M1–M6).

Verified on a 24 GB Mac mini M4 Pro:
• Gemma 4 26B @ 48K ctx: compact SWA KV (5,100 → 212.5 MiB) = 11.8× faster prefill (377–1,405 tok/s), 38.3 tok/s gen, 0.33s cached turns
• 33.6 GB Qwen 4 35B-A3B (56.4B params): 56–68 tok/s prefill, 9–13.8 tok/s gen, 177ms Disk KV restore for 35K-token tool prompts
• Devstral-Small-2-24B: 33.1 tok/s via lossless N-gram speculative decoding (0 MB extra VRAM)
• Live SSE prefill progress, Keep-on-Top Dashboard/Logs, LAN toggle & drop-in OpenAI/Ollama API

Install:
brew tap lschaffer/tap && brew trust lschaffer/tap && brew install --cask lschaffer/tap/hypura
DMG: https://github.com/lschaffer/hypura/releases/latest
#LocalLLM #AppleSilicon #llama_cpp #Qwen4 #Gemma4 #MCP #Rust
```
