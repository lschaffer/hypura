# Hypura v0.3.8 + Hypura VK (Vulkan & CUDA) — Launch & Promotion Kit

Ready-to-paste posts grounded in verified benchmarks on Apple Silicon (24 GB Mac mini M4 Pro) and cross-linking **Hypura** (`macOS / Metal`) with **Hypura VK** (`Windows & Linux / Vulkan & CUDA`).

---

## 1. GitHub Repository Settings (5-Minute High-Impact SEO)

### A. `lschaffer/hypura` (macOS Apple Silicon / Metal)
- **Description**: `Storage-tier-aware local LLM engine & notarized macOS Menu Bar app for Apple Silicon — run 33.6 GB Qwen 4 (111 tok/s prefill, 19 tok/s gen), Gemma 4 26B & Muse Glimmer 1.5 on 24 GB Macs. (Windows/Linux Vulkan: lschaffer/hypura_vk)`
- **Topics**:
  `apple-silicon local-llm llama-cpp metal moe macos ollama-alternative mcp qwen4 gemma4 muse-glimmer rust speculative-decoding openai-compatible nvme gguf coding-agent`
- **Social Preview Image**: [docs/images/hypura-dashboard.jpg](images/hypura-dashboard.jpg)

### B. `lschaffer/hypura_vk` (Windows & Linux / Vulkan & CUDA)
- **Description**: `Hypura VK — Cross-platform Vulkan & CUDA edition of Hypura for Windows & Linux (NVIDIA, AMD, Intel). Storage-tier-aware local LLM engine (GPU -> RAM -> NVMe) with OpenAI/Ollama APIs, Disk KV cache & tool calling.`
- **Topics**:
  `vulkan cuda local-llm llama-cpp windows linux amd nvidia intel moe nvme ollama-alternative openai-compatible rust gguf mcp coding-agent hypura`
- **Tip**: Always write **"Hypura VK (Vulkan & CUDA for Windows & Linux)"** in the README H1 and GitHub Release titles so search engines index it for Vulkan/CUDA LLM inference instead of confusing `vk` with VKontakte.

---

## 2. `ggml-org/llama.cpp` Discussions — *Show and Tell* (Zero Karma Gate!)

**URL:** https://github.com/ggml-org/llama.cpp/discussions/new?category=show-and-tell

### Title
```text
Hypura v0.3.8 (macOS Metal) & Hypura VK (Windows/Linux Vulkan): Storage-tier-aware NVMe+GPU streaming, 175ms Disk KV prefix reuse & Active Thinking Budget Cap
```

### Body
```markdown
Hi everyone — sharing two related Rust + vendored `llama.cpp` (`80d05b1e6`) projects built to make large 2026 agentic / multi-tool models (26B–56B MoE + dense) practical on consumer 16–24 GB hardware:

- **macOS (Apple Silicon / Metal):** [lschaffer/hypura](https://github.com/lschaffer/hypura) — native notarized macOS Menu Bar app (`.dmg` + Homebrew Cask) & CLI
- **Windows & Linux (Vulkan & CUDA — NVIDIA/AMD/Intel):** [lschaffer/hypura_vk](https://github.com/lschaffer/hypura_vk) *(published, tested on CUDA & Vulkan GPUs)*

*(Full transparency: code is authored with AI coding agents while I direct architecture, benchmark on real hardware, test multi-turn MCP workflows, and maintain signed releases.)*

### Engineering highlights built on top of `llama.cpp`
1. **Hybrid Metal+NVMe MoE Streaming + Zero-RAM Lazy PLE**: For `Qwen4-35B-A3B` (`33.59 GiB` / `56.4B` params, including `13.1 GB` `per_layer_token_embd.weight`), keeps ~25–28/40 MoE layers + all attention/DeltaNet layers on Metal GPU while streaming overflow experts on demand from NVMe (`F_NOCACHE` `pread` pool + demand-paged `MAP_ANON` virtual slots + `MADV_FREE` eviction + async co-activation prefetch). Raising `ubatch` from `1024` → `2048` doubled 35K-token cold prefill (`55` → **`111.6 tok/s`**, peak `127.3 tok/s`) with decode up to **`19.1 tok/s`** on a 24 GB M4 Pro.
2. **Compact SWA KV Cache (`swa_full=false`)**: Cuts `gemma4-text:26b` 48K SWA KV from `5.1 GiB` → **`212.5 MiB`** (~4.9 GB VRAM freed; `372–1,405 tok/s` prefill, `36–55 tok/s` decode) and keeps `Muse Glimmer 1.5 30B` 64K KV at **`524.9 MiB`** (`442 MiB` full + `82.9 MiB` SWA).
3. **Context-Independent Persistent Disk KV Prefix Cache (`~/.hypura/kv_cache/`)**: Saves `llama_state_seq_save_file` snapshots right before the trailing generation suffix (`<|im_start|>assistant\n<think>\n`, `<|turn>model\n<|channel>thought\n`, `<|start|>assistant`) so multi-turn 22-tool agent prompts (`35K–47K` tokens) restore in **`91–175 ms`** even across restarts or when clients strip `<think>` from history.
4. **Active Thinking Budget Cap (`v0.3.8`)**: Maps `reasoning_effort` (`minimal` `512`, `low` `1024`, `medium` `2048`, `high` `4096`), explicit `thinking_budget`, or `HYPURA_THINKING_BUDGET` to an active token counter inside unclosed thought blocks; when hit, Hypura tokenizes (`parse_special=true`) and injects the model's exact closing control sequence (`\n</think>\n\n`, `<channel|>\n`, `<|eom|><|start|>assistant to=user<|message|>`, `[/THINK]`) directly into the KV cache and SSE stream so the model transitions immediately to its final answer or tool call.
5. **DRY N-gram Sampler + Periodic Loop Guard + Lossless N-gram Speculative Decoding**: Stops infinite JSON/array loops early and gives `2.08×` speedup on `Devstral-Small-2-24B` (`15.9` → `33.1 tok/s`, 0 MB extra VRAM).

### Verified 24 GB Mac mini M4 Pro Live Benchmark (22 MCP Tools, `ubatch=2048`)
| Model | Size | Mode | Cold Prefill (35K–43K) | Disk KV Restore | Decode | Warm Multi-Turn Total |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: |
| **`Gemma 4 26B-A4B`** (`QAT`) | 13.4 GB | Full Metal (`swa_full=false`) | `99.6s` (`372.6 tok/s`) | `91 ms` | `36–55 tok/s` | **`34.4s`** (3 turns) |
| **`Qwen 4 35B-A3B`** (`Q4_K_M`) | 33.6 GB | Hybrid Metal+NVMe | `312.7s` (`111.6 tok/s`) | `175 ms` | `10.6–19.1 tok/s` | quiet fan! |
| **`Muse Glimmer 1.5 30B`** | 15.0 GB | Full Metal (`swa_full=false`) | `478.1s` (`89.3 tok/s`) | `102 ms` | `12.4–12.7 tok/s` | **`43.5s`** (2 turns) |

Full logs + reproducible benchmark script: [`docs/LIVE_BENCHMARK_24GB_M4_PRO.md`](https://github.com/lschaffer/hypura/blob/main/docs/LIVE_BENCHMARK_24GB_M4_PRO.md)
Live Muse Glimmer 1.5 64K agent demo video: https://thiescloud.com/thiesai/cumulusai/cumulusai_hypura_muse.mp4

Feedback and Vulkan / Metal profiling ideas very welcome!
```

---

## 3. Hacker News (`Show HN`) — https://news.ycombinator.com/submit

> Fill **title** + **url**, leave **text** empty, click **submit**, and immediately post the **First Comment** below on your new thread.

### Title (76 chars — HN limit is 80)
```text
Show HN: Hypura – Run 33.6GB Qwen4 & 64K Muse/Gemma4 on 24GB Macs (+ Vulkan)
```

### URL
```text
https://github.com/lschaffer/hypura
```

### First Comment (Technical Systems Breakdown)
```text
Hi HN — I maintain Hypura (macOS Apple Silicon / Metal: https://github.com/lschaffer/hypura) and its Windows & Linux Vulkan/CUDA edition, Hypura VK (https://github.com/lschaffer/hypura_vk) — built in Rust over vendored llama.cpp (80d05b1e6) with a native AppKit Menu Bar UI, drop-in OpenAI (/v1/*) and Ollama (/api/*) APIs, and Apple Developer ID notarization. (Full transparency: code is written with AI coding agents while I direct architecture, benchmark on real hardware, and maintain releases.)

Five concrete bottlenecks we hit running real 22-tool, 35K–64K-context agentic workloads on a 24 GB Mac mini M4 Pro (Metal recommendedMaxWorkingSetSize ~19.07 GB) — and what solved them:

1. Oversized MoE + Lazy PLE (Qwen4-35B-A3B, 33.59 GiB / 56.4B params, 13.1 GB per-layer token embedding table):
- Zero-RAM Lazy PLE + Hybrid Metal/NVMe MoE split keeps ~25–28/40 MoE layers + all attention/DeltaNet layers on Metal GPU and streams only the remaining ~12–15 overflow MoE layers from NVMe via F_NOCACHE pread + demand-paged MAP_ANON slots + MADV_FREE eviction + async co-activation prefetch.
- Raising prefill ubatch 1024 -> 2048 doubled 35K cold prefill from 633.9s (55 tok/s) to 312.7s (111.6 tok/s, peak 127.3 tok/s), with 10.6–19.1 tok/s decode — and curiously a much quieter Mac mini fan than full-Metal models because NVMe reads throttle GPU duty cycle to ~35–50%.

2. Sliding-Window Attention KV bloat on Gemma 4 26B & Muse Glimmer 1.5 30B:
- Compact SWA KV buffers (swa_full=false) cut Gemma 4 26B 48K SWA KV from 5,100 MiB -> 212.5 MiB (~4.9 GB Metal VRAM freed; 372–1,405 tok/s prefill, 36–55 tok/s decode) and kept Muse Glimmer 1.5 30B's 64K KV at 524.9 MiB.

3. Multi-turn Disk KV Prefix Cache (~/.hypura/kv_cache/):
- Saves llama_state_seq_save_file snapshots right before the trailing generation suffix (<|im_start|>assistant\n<think>\n, <|turn>model\n<|channel>thought\n, <|start|>assistant) so Turn N+1 hits Turn N's snapshot even when clients strip <think> from history.
- Restoring 35K–42K-token 22-tool prompts takes 91 ms (Gemma 4), 102 ms (Muse Glimmer 1.5), and 175 ms (Qwen 4) across server restarts.

4. Active Thinking Budget Cap (v0.3.8):
- Reasoning models love spending 6,000+ tokens overthinking large tabular prompts before writing a single line of output. Hypura now maps reasoning_effort (low=1024, medium=2048, high=4096) or explicit thinking_budget / UI caps to an active token counter; when reached, it injects the model's exact closing control sequence (</think>, <channel|>, <|eom|>...) directly into the KV cache & SSE stream so the model transitions straight to its final answer or tool call.

5. Lossless Prompt-Lookup N-gram Speculative Decoding + Anti-Loop Guards:
- 2.08x coding speedup on Devstral-Small-2-24B (15.9 -> 33.1 tok/s, 0 MB extra VRAM), plus DRY n-gram sampling + 256-token periodic loop detection.

Full reproducible 24 GB M4 Pro benchmark (Gemma 4 vs Qwen 4 vs Muse Glimmer 1.5):
https://github.com/lschaffer/hypura/blob/main/docs/LIVE_BENCHMARK_24GB_M4_PRO.md

Install on Apple Silicon:
  brew tap lschaffer/tap && brew trust lschaffer/tap && brew install --cask lschaffer/tap/hypura
Or Windows/Linux (Vulkan & CUDA):
  https://github.com/lschaffer/hypura_vk

Happy to answer questions on Metal/Vulkan memory placement, swa_full=false, Disk KV prefix caching, or thinking-budget KV injection!
```

---

## 4. Dev.to / Medium / Hashnode Technical Post

### Title
```text
Running 33.6 GB Qwen 4, Gemma 4 26B & Muse Glimmer 1.5 Locally on 24 GB Hardware — Inside Hypura (Metal) & Hypura VK (Vulkan)
```

### Outline & Ready Opening
```markdown
Running modern 26B–56B agentic coding models with 22+ MCP tools and 48K–64K context on a 24 GB Mac mini M4 Pro — or a 12–24 GB Windows/Linux Vulkan GPU — exposes five brutal bottlenecks that stock inference runners don't solve out of the box:

1. **Unified Memory / VRAM overflow** (e.g. `Qwen4-35B-A3B` Q4_K_M is `33.59 GiB` with a `13.1 GB` per-layer embedding table)
2. **Sliding-Window Attention KV bloat** (`swa_full=true` wastes ~4.9 GB VRAM on Gemma 4 26B at 48K ctx)
3. **Multi-minute cold prefills** on 35K–43K-token tool prompts across restarts
4. **Reasoning overthinking loops** (burning 6,000+ `<think>` tokens before writing the answer)
5. **Degenerate repetition loops** in large structured JSON / UI outputs

That's why I built **[Hypura](https://github.com/lschaffer/hypura)** (Apple Silicon / Metal — signed & notarized macOS Menu Bar app + Homebrew Cask) and **[Hypura VK](https://github.com/lschaffer/hypura_vk)** (a **Vulkan & CUDA** edition for Windows & Linux, published and tested on CUDA & Vulkan GPUs).

[Paste the benchmark table & 5 findings from docs/LIVE_BENCHMARK_24GB_M4_PRO.md + screenshots docs/images/hypura-dashboard.jpg and docs/images/hypura-disk-kv-live.jpg + embed your YouTube demos.]
```

---

## 5. Hugging Face Model Discussions Comment (Qwen 4 / Gemma 4 / Muse Glimmer 1.5 GGUF Pages)

```markdown
Sharing verified local 24 GB Mac mini M4 Pro benchmarks (`ubatch=2048`, `q8_0` KV, 22 real MCP tools, 35K–43K-token prompts) using **[Hypura v0.3.8](https://github.com/lschaffer/hypura)** (macOS Metal; Windows/Linux Vulkan edition at [lschaffer/hypura_vk](https://github.com/lschaffer/hypura_vk)):

- **Gemma 4 26B-A4B QAT** (`swa_full=false`, `212.5 MiB` SWA KV @ 48K): `372.6 tok/s` cold prefill, `91 ms` Disk KV restore, `36–55 tok/s` decode (`34.4s` full 3-turn autonomous MCP workflow)
- **Qwen 4 35B-A3B Q4_K_M** (`33.6 GiB`, Hybrid Metal+NVMe + lazy 0-RAM PLE): `111.6 tok/s` cold prefill (`ubatch=2048`), `175 ms` Disk KV restore, `10.6–19.1 tok/s` decode, quiet fan
- **Muse Glimmer 1.5 30B** (native ATEM tool calling, `524.9 MiB` KV @ 64K): `89.3 tok/s` cold prefill, `102 ms` Disk KV restore, `12.4–12.7 tok/s` decode (`43.5s` 2-turn autonomous workflow)

Full logs + reproducible script: https://github.com/lschaffer/hypura/blob/main/docs/LIVE_BENCHMARK_24GB_M4_PRO.md
```

---

## 6. Reddit (`r/LocalLLaMA`, `r/LocalLLM`, `r/vulkan`, `r/macapps`)

> **Note:** `r/LocalLLaMA` requires a bit of subreddit comment karma first — post helpful replies there for a few days while posting immediately to `r/LocalLLM`, `r/vulkan` (for `hypura_vk`), or `r/macapps` (for the notarized macOS app).

### Title
```text
Head-to-head 24 GB M4 Pro benchmark: Qwen 4 35B-A3B (33.6 GB, 111 tok/s prefill, 19 tok/s gen), Gemma 4 26B (372 tok/s prefill, 55 tok/s gen) & Muse Glimmer 1.5 30B (64K ctx) — Hypura v0.3.8 (macOS Metal) + Hypura VK (Windows/Linux Vulkan)
```

### Body
```markdown
I benchmarked three of the best 2026 local tool-calling models head-to-head on a **24 GB Mac mini M4 Pro** using real 22-tool, 35K–43K-token MCP prompts — and built **[Hypura v0.3.8](https://github.com/lschaffer/hypura)** (signed/notarized macOS Menu Bar app + CLI) alongside **[Hypura VK](https://github.com/lschaffer/hypura_vk)** (Vulkan edition for Windows & Linux) to solve the real bottlenecks:

### Verified 24 GB M4 Pro Results (`ubatch=2048`, 22 MCP tools)
| Model | Size | Mode | Cold Prefill (35K–43K) | Disk KV Restore | Decode | Notes |
| :--- | :---: | :--- | :---: | :---: | :---: | :--- |
| **`Gemma 4 26B-A4B`** (`QAT`) | 13.4 GB | Full Metal (`swa_full=false`) | **`99.6s`** (`372.6 tok/s`) | `91 ms` | **`36–55 tok/s`** | Fastest overall (`34.4s` 3-turn warm test) |
| **`Qwen 4 35B-A3B`** (`Q4_K_M`) | 33.6 GB | Hybrid Metal+NVMe | **`312.7s`** (`111.6 tok/s`) | `175 ms` | **`10.6–19.1 tok/s`** | 13.1 GB lazy PLE (0 GB RAM) + **quiet Mac fan** |
| **`Muse Glimmer 1.5 30B`** | 15.0 GB | Full Metal (`swa_full=false`) | **`478.1s`** (`89.3 tok/s`) | `102 ms` | **`12.4–12.7 tok/s`** | Native ATEM tool calling, only `525 MiB` KV @ 64K |

### Key fixes in v0.3.8
- **Active Thinking Budget Cap**: Caps runaway `<think>` loops (`low=1024`, `medium=2048`, `high=4096`, or custom/UI setting) by injecting the model's exact closing control sequence (`</think>`, `<channel|>`, `<|eom|>`) directly into the KV cache & SSE stream so it always finishes the actual output.
- **`ubatch=2048` in Settings UI**: Cut Qwen 4 35K cold prefill in half (`633.9s` → `312.7s`, **2.03× faster**).
- **Pre-suffix Multi-Turn Disk KV Cache**: Restores 35K–47K-token tool prompts in `91–175 ms` even across server restarts or when clients strip `<think>` from history.
- **DRY N-gram Sampler + Periodic Loop Guard**: Eliminates infinite JSON/array repetition loops.

- **macOS (Metal, notarized `.dmg` + Homebrew)**: https://github.com/lschaffer/hypura (`brew tap lschaffer/tap && brew trust lschaffer/tap && brew install --cask lschaffer/tap/hypura`)
- **Windows & Linux (Vulkan & CUDA)**: https://github.com/lschaffer/hypura_vk
- **Full benchmark + script**: https://github.com/lschaffer/hypura/blob/main/docs/LIVE_BENCHMARK_24GB_M4_PRO.md
- **Live Muse Glimmer 1.5 64K demo**: https://thiescloud.com/thiesai/cumulusai/cumulusai_hypura_muse.mp4
```

---

## 7. YouTube Video Description Template (Top 3 Lines = Google SEO Gold)

```text
⚡ Hypura (macOS Apple Silicon / Metal): https://github.com/lschaffer/hypura
🌋 Hypura VK (Windows & Linux / Vulkan & CUDA): https://github.com/lschaffer/hypura_vk
📊 Full 24 GB M4 Pro Benchmark (Gemma 4 vs Qwen 4 vs Muse Glimmer 1.5): https://github.com/lschaffer/hypura/blob/main/docs/LIVE_BENCHMARK_24GB_M4_PRO.md

Install on Apple Silicon (signed & Apple-notarized):
brew tap lschaffer/tap && brew trust lschaffer/tap && brew install --cask lschaffer/tap/hypura

Drop-in OpenAI (/v1/*) & Ollama (/api/*) local LLM server with GPU->RAM->NVMe streaming, 91–175 ms Disk KV prefix cache, compact SWA KV (swa_full=false), Active Thinking Budget Cap, and native tool calling for Qwen 4, Gemma 4, Muse Glimmer 1.5, and Devstral.

#LocalLLM #AppleSilicon #Vulkan #llama_cpp #Qwen4 #Gemma4 #MuseGlimmer #MCP #Hypura
```

---

## 8. X / Twitter & LinkedIn Short Post

```text
Just shipped Hypura v0.3.8 (macOS Metal, Apple-notarized) — plus Hypura VK (Vulkan & CUDA for Windows & Linux)!

Live 24 GB M4 Pro benchmarks (22 MCP tools, 35K–43K prompts):
• Gemma 4 26B (swa_full=false): 372 tok/s prefill, 91ms Disk KV restore, 36–55 tok/s gen
• 33.6 GB Qwen 4 35B-A3B (Hybrid Metal+NVMe, ubatch=2048): 111.6 tok/s prefill, 175ms Disk KV, up to 19.1 tok/s gen & quiet fan
• Muse Glimmer 1.5 30B (native ATEM, 64K ctx): 525 MiB KV, 102ms Disk KV, 12.7 tok/s gen
• New in v0.3.8: Active Thinking Budget Cap (injects </think> into KV cache at 512/1K/2K/4K so reasoning models never loop forever)

macOS (Metal): https://github.com/lschaffer/hypura
Windows/Linux (Vulkan & CUDA): https://github.com/lschaffer/hypura_vk
#LocalLLM #AppleSilicon #Vulkan #llama_cpp #Qwen4 #Gemma4 #MCP #Rust
```
