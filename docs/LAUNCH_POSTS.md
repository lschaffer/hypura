# Hypura v0.3.2 — Launch & Promotion Kit

Ready-to-paste posts grounded in verified benchmarks on Apple Silicon (M4 Pro 24 GB & M1 Max 32 GB).

---

## 1. GitHub Repository Settings (5-Minute Quick Wins)
- **Description**: `Storage-tier-aware local LLM engine & notarized macOS Menu Bar app for Apple Silicon — run 33.6 GB Qwen 4 at 13.8 tok/s on 24 GB Macs`
- **Topics** (space-separated for GitHub About box):
  `apple-silicon local-llm llama-cpp metal moe macos ollama-alternative mcp qwen4 rust speculative-decoding openai-compatible nvme gguf coding-agent`
- **Social Preview Image**: Screenshot of the macOS Menu Bar + Live Dashboard (`⌘D`) showing `qwen4-35b-a3b-q4_k_m`, GPU/RAM/NVMe split bars, and `tok/s`.

---

## 2. Reddit (`r/LocalLLaMA`) — Show & Tell Post

### Title
```text
Running 33.6 GB Qwen 4 35B-A3B (56.4B params) on a 24 GB Mac mini M4 Pro at 56–68 tok/s prefill, 9–13.8 tok/s gen & 0.2s Disk KV restore for 35K-token tool prompts — Hypura v0.3.2 (open-source, notarized macOS app)
```

### Body
```markdown
Like a lot of 24 GB Apple Silicon owners, I wanted to run large 2026 coding/agentic models (`Qwen4-35B-A3B` Q4_K_M is **33.59 GiB / 56.4B params** with its 13.1 GB per-layer token embedding table) without OOMing macOS or crawling at 1 tok/s.

I've been building on top of [Hypura](https://github.com/lschaffer/hypura) (a Rust + vendored `llama.cpp` storage-tier-aware scheduler for Apple Silicon) and just released **v0.3.2** as a signed, Apple-notarized native macOS Menu Bar app (`.dmg`) + CLI with drop-in OpenAI (`/v1/*`) and Ollama (`/api/*`) APIs.

### What actually moved the needle on a 24 GB M4 Pro (`19.07 GB` Metal working set):
1. **Lazy-PLE Classification + Hybrid Metal/NVMe MoE Placement**: `per_layer_token_embd.weight` (`13.1 GB`) stays lazy-read on disk (`0 GB` RAM/VRAM), while **~26–28 of 40 MoE layers + all 41 attention/DeltaNet layers** stay resident on **Metal GPU**. Only the remaining **~12–14 MoE layers** stream on demand from NVMe through demand-paged virtual slots (`MAP_ANON` + interior page-aligned `MADV_FREE`) with background co-activation prefetching.
2. **`1024/1024` Hybrid Prefill Batching**: Raising hybrid expert-streaming prefill from `512/256` to `1024/1024` and coalescing sequential SSD `pread`s on dense prefill chunks (`n_tokens >= 64`) pushed Qwen 4 32K–40K prefill from `~34 tok/s` to **`56–68 tok/s`**.
3. **Context-Independent Persistent Disk KV Prefix Cache (`~/.hypura/kv_cache/`)**: Automatically detects the system + tool-definitions boundary and saves `llama_state_seq_save_file` snapshots keyed independently of dynamic `n_ctx`. On my real 22-tool coding-agent workflow (**35,894 tokens**), Turn 2 restores **34,686 / 35,894 cached prefix tokens in `192 ms`** instead of re-prefilling for ~10 minutes.
4. **Lossless Prompt-Lookup N-gram Speculative Decoding (0 MB extra VRAM)**: On models that fit fully on Metal, `Devstral-Small-2-24B-Instruct-2512` (Q4_K_M) jumped from `15.9 tok/s` → **`33.1 tok/s`** (**2.08× faster**, 66% acceptance on coding tasks).
5. **Live SSE Prefill Progress + Native macOS Dashboard (`⌘D`)**: Streams live prefill progress (`hypura_status` JSON + `[Hypura]` lines in `delta.reasoning_content`), includes per-model profiles (`4K–256K` ctx, KV quant, reasoning effort), smart overflow trimming that preserves the system prompt + tool definitions, and `libmtmd` vision (`image_url` + `mmproj*.gguf`).

### Verified Benchmarks (Mac mini M4 Pro, 24 GB Unified Memory)
| Model | Size | Mode | Speed |
| :--- | :---: | :--- | :--- |
| `gemma4-text:26b-a4b-it-qat` | 13.4 GB | Full Metal | **35–55 tok/s** |
| `Devstral-Small-2-24B-Instruct-2512` | 14.3 GB | Full Metal + N-gram Spec | **33.1 tok/s** (15.9 base) |
| `Qwen4-35B-A3B` (`Q4_K_M`) | 33.6 GB | Hybrid Metal+NVMe | **56–68 tok/s** prefill / **9–13.8 tok/s** gen (`0.2s` Disk KV restore) |
| `qwen3.8:27b` | 15.7 GB | Full Metal | **14–17 tok/s** |

- **Repo**: https://github.com/lschaffer/hypura
- **Signed & Notarized macOS `.dmg` (`v0.3.2`)**: https://github.com/lschaffer/hypura/releases/latest
- Works directly with your existing `~/.ollama/models` folder, or pull GGUFs from Hugging Face / Ollama Registry via `hypura pull`.

Happy to answer any questions about the Metal/NVMe virtual-slot pool, `MADV_FREE` eviction, or Disk KV caching!
```

---

## 3. Hacker News (`Show HN`)

### Title
```text
Show HN: Hypura – Storage-tier-aware LLM engine for Apple Silicon (33.6GB Qwen4 on 24GB Mac)
```

### URL
```text
https://github.com/lschaffer/hypura
```

### First Comment (Technical Systems Breakdown)
```text
Hi HN — I built this fork/extension of Hypura (Rust + vendored llama.cpp + native AppKit menu bar UI) to make oversized 2026 MoE models actually usable for multi-turn coding agents on 24 GB Apple Silicon machines.

The core problem: on a 24 GB Mac mini M4 Pro (recommendedMaxWorkingSetSize ~19.07 GB), a 33.6 GiB GGUF like Qwen4-35B-A3B (56.4B total params, 256 experts, 8 active/token, 13.1 GB per-layer token embedding table) either OOMs Metal or stalls on naive OS page-fault thrashing.

What we implemented in Rust on top of ggml/llama.cpp:
- **Zero-RAM Lazy PLE + Hybrid Metal/NVMe MoE Split**: Classify lazy per-layer embedding/engram tables separately from resident weights, keep ~26–28 of 40 MoE layers + all attention/DeltaNet layers directly on Metal, and bind a custom GGML buffer type (`Hypura_NVMe`) only to the remaining ~12–14 overflow MoE layers.
- **Demand-Paged Permanent Virtual Pool + Co-Activation Prefetch**: Pre-allocate `MAP_ANON` virtual slots per fused expert tensor, stream active expert slices via a multi-threaded `F_NOCACHE` `pread` pool (`IoPool`), track physical RAM residency in an O(1) LRU `NeuronCache` with strict interior page-aligned `MADV_FREE` eviction, and asynchronously prefetch layer L+1's co-activated experts while layer L computes.
- **1024/1024 Hybrid Prefill Coalescing**: For large prefill micro-batches (`n_tokens >= 64`) where ~99.97% of experts activate anyway, skip GPU→CPU router readback and do a single coalesced sequential read per fused tensor (doubling 32K–40K prefill speed to 56–68 tok/s).
- **Context-Independent Persistent Disk KV Prefix Cache**: Automatically detect the system+tools turn boundary and persist `llama_state_seq_save_file` snapshots + `<40 KB` `.tok` sidecars to `~/.hypura/kv_cache/`. Restoring a 34,686-token 22-tool agent prefix takes ~192 ms across restarts and growing context windows.
- **Lossless Prompt-Lookup N-gram Speculative Decoding**: Zero extra VRAM (no draft model) — 2.08x speedup on Devstral-Small-2-24B (15.9 -> 33.1 tok/s) for coding/tool workflows.

Drop-in OpenAI (`/v1/*`) & Ollama (`/api/*`) endpoints, multimodal `libmtmd` vision, and a signed/notarized macOS `.dmg` are in the latest release. Feedback and profiling ideas from fellow Apple Silicon / llama.cpp hackers very welcome!
```

---

## 4. X / Twitter & LinkedIn Short Post

```text
Just shipped Hypura v0.3.2 — an open-source, Apple-notarized local LLM engine & menu bar app for Apple Silicon.

Running 33.6 GB Qwen 4 35B-A3B (56.4B params) on a 24 GB Mac mini M4 Pro:
• 56–68 tok/s prefill (1024/1024 hybrid Metal+NVMe MoE)
• 9–13.8 tok/s generation (~26–28/40 MoE layers on Metal)
• 0.19s restore of a 35K-token 22-tool prompt via persistent Disk KV cache
• Live SSE prefill progress & ETA streamed to coding agents + native Dashboard (⌘D)
• 33.1 tok/s on Devstral-Small-2-24B via lossless N-gram speculative decoding (0 MB extra VRAM)

Drop-in OpenAI + Ollama API, works with your existing ~/.ollama/models, Cursor, Cline, Continue & Open WebUI.

Download notarized macOS .dmg: https://github.com/lschaffer/hypura/releases/latest
#LocalLLM #AppleSilicon #llama_cpp #Qwen4 #MCP #Rust
```
