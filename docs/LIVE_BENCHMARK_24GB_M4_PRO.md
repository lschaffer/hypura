# Live Multi-Turn Agentic Benchmark — 24 GB Mac mini M4 Pro

Real-world head-to-head comparison of **Qwen 4 35B-A3B** (oversized Hybrid Metal+NVMe MoE), **Gemma 4 26B-A4B** (Full-Metal MoE+SWA), and **Muse Glimmer 1.5 30B** (Full-Metal Dense+SWA) running the **exact same 22-tool multi-turn MCP agentic prompt** (~35K–43K prompt tokens) on **Hypura v0.3.6** (`llama.cpp 80d05b1e6`).

> **Hardware:** Apple Mac mini M4 Pro — 24 GB Unified Memory (273 GB/s, `19.07 GB` Metal `recommendedMaxWorkingSetSize`), models stored on external Realtek NVMe SSD (`/Volumes/RealtekData/models`), macOS arm64.
> **Reproducible Runner:** See [`scripts/bench_live_compare.py`](../scripts/bench_live_compare.py).

---

## 1. Head-to-Head Results (Verified from `/tmp/hypura.log`, Dec 20–21, 2026)

| Metric | **`gemma4-text:26b-a4b-it-qat`** | **`qwen4-35b-a3b-q4_k_m`** *(ubatch=1024)* | **`qwen4-35b-a3b-q4_k_m`** *(ubatch=2048)* | **`muse-glimmer-1.5-latest`** *(ubatch=2048)* |
| :--- | :---: | :---: | :---: | :---: |
| **Architecture** | Gemma 4 MoE + SWA (25 SWA / 5 Full) | Qwen 4 MoE + DeltaNet + Lazy PLE | Qwen 4 MoE + DeltaNet + Lazy PLE | Muse Glimmer Dense + SWA (39 SWA / 13 Full) |
| **Active / Total Params** | **4B / 26B** | **3B / 56.4B** | **3B / 56.4B** | **30B / 30B (Dense)** |
| **GGUF File Size** | `13.4 GB` | `33.6 GB` (`13.1 GB` lazy PLE) | `33.6 GB` (`13.1 GB` lazy PLE) | `15.0 GB` (`Q4_K`) |
| **Placement Mode** | 100% Metal GPU | Hybrid Metal (~25L) + NVMe (~15L) | Hybrid Metal (~25L) + NVMe (~15L) | 100% Metal GPU (53/53 layers) |
| **Context (`alloc_ctx`)** | `49,152` (`q8_0`) | `49,152` (`q8_0`) | `49,152` (`q8_0`) | `65,536` (`q8_0`) |
| **KV Cache VRAM (`swa_full=false`)** | `212.5 MiB` SWA *(down from `5,100 MiB`)* | `127.5 MiB` KV + `63.1 MiB` RS | `127.5 MiB` KV + `63.1 MiB` RS | `442.0 MiB` Full + `82.9 MiB` SWA |
| **Metal Compute Buffer** | `~900 MiB` | `1,047.1 MiB` | `2,094.1 MiB` | `928.1 MiB` |
| **Cold Prompt Tokens** | `36,989` tok | `34,884` tok | `34,896` tok | `42,671` tok |
| **Cold Prefill Time** | **`95.8s`** | `633.9s` *(10m 34s)* | **`312.7s`** *(5m 13s — **2.03× faster**)* | **`478.1s`** *(7m 58s)* |
| **Cold Prefill Speed** | **`386.0 tok/s`** *(peak `1,405 tok/s`)* | `55.0 tok/s` avg | **`111.6 tok/s`** *(peak `127.3 tok/s`)* | **`89.3 tok/s`** *(peak `101.9 tok/s`)* |
| **Disk KV Restore (Turn 2)** | **`~40–300 ms`** (`36,989/37,022`) | `667 ms` (`34,716/38,783`) | **`175 ms`** (`34,716/36,146`) | **`108 ms`** (`42,676/43,748` in-memory + `329 MiB` Disk KV) |
| **Cached Follow-Up Prefill** | **`0.29s`** (`33` tok) / **`1.50s`** (`317` tok) | `56.0s` (`4,067` tok @ `72.6 tok/s`) | **`17.1s`** (`1,430` tok @ `83.8 tok/s`) | **`13.6s`** (`1,072` tok @ `78.8 tok/s`) |
| **Generation Speed** | **`38–55 tok/s`** | `7.3–13.2 tok/s` | **`10.6–19.1 tok/s`** *(730 tok in `38.3s`)* | **`12.3–12.4 tok/s`** *(437 tok in `35.2s`)* |
| **Mac mini Fan Noise** | High (GPU pinned ~100%) | **Low / quiet** | **Low / quiet** | High (GPU pinned ~100%) |
| **Tool-Call Compliance** | Native (`<|tool_call>`) | Native (Qwen XML `<function=...>`) | Native (Qwen XML `<function=...>`) | Works via `<tool_call>` JSON *(native ATEM optional)* |

---

## 2. Key Engineering Takeaways

### 1. Doubling Hybrid `ubatch` (`1024` → `2048`) Doubled Oversized Qwen 4 Cold Prefill Speed
- On **`Qwen4-35B-A3B`** (33.6 GiB on a 24 GB Mac, streaming ~15 MoE layers = `~7.4 GB` per chunk from an external Realtek NVMe SSD):
  - At `batch=1024, ubatch=1024`, a `34,884`-token cold prefill required 35 NVMe sweeps and took **`633.87s` (`55.0 tok/s`)** — exceeding typical 10-minute client timeouts.
  - Switching **Settings (`⌘,`) → Prefill Batch** to **`2048`** (`HYPURA_PREFILL_UBATCH=2048`) cut NVMe sweeps in half (~18 sweeps), dropping the exact same `34,896`-token prefill to **`312.65s` (`111.6 tok/s`, peak `127.3 tok/s`)** — **2.03× faster**, at a modest `+1.0 GiB` Metal compute buffer cost (`1,047 → 2,094 MiB`, comfortably inside `19.07 GB`).
  - Turn 2 restored `34,716 / 36,146` tokens from Disk KV in **`175 ms`**, prefilled `1,430` tool-result tokens in **`17.06s` (`83.8 tok/s`)**, and generated a 730-token structured German analysis table at **`19.1 tok/s`**!

### 2. Compact SWA KV (`swa_full=false`) Unlocks 48K–64K Context on Both Gemma 4 & Muse Glimmer
- **`Gemma 4 26B`** (25 SWA / 5 Full layers): shrunk SWA KV from `5,100 MiB` → **`212.5 MiB`** (~4.9 GB Metal VRAM freed), accelerating 37K prefill **11.8×** to **`386 tok/s`** (`95.8s`) and **`38–55 tok/s`** decode.
- **`Muse Glimmer 1.5 30B`** (39 SWA / 13 Full layers, `head_count_kv=2`): even at **`65,536` context**, total KV cache is only **`524.9 MiB`** (`442.0 MiB` Full + `82.9 MiB` SWA), allowing all **53/53 dense layers (`15.0 GB`)** to stay 100% resident on Metal GPU.

### 3. Active Parameters Beat Residency During Long Prefill (MoE+NVMe vs. Full-Metal Dense)
- Surprisingly, **`Qwen 4 35B-A3B`** (33.6 GB, **3B active params**, streaming 15 layers from external USB-C NVMe) prefilled **faster (`111.6 tok/s` avg, `127.3 tok/s` peak)** AND generated faster on Turn 2 (**`19.1 tok/s`**) than **`Muse Glimmer 1.5 30B`** (15.0 GB, **30B active params**, 100% resident on Metal GPU, **`89.3 tok/s` avg prefill** / **`12.3 tok/s` decode**)!
- Why: dense 30B performs **~10× more FLOPs per prompt token** than 3B-active MoE on the exact same M4 Pro GPU. Even with NVMe streaming overhead amortized across `ubatch=2048`, sparse 3B compute finishes faster per token than dense 30B compute.

### 4. Thermal & Fan Behavior — Why Qwen 4 Stays Whisper-Quiet
- **Full-Metal models (`Gemma 4 26B`, `Muse Glimmer 1.5 30B`)** keep all Metal GPU cores pinned near **95–100% continuously** (`~35–45 W` SoC power), quickly saturating the compact Mac mini M4 Pro heatsink and ramping up the fan.
- **Hybrid Metal+NVMe (`Qwen 4 35B-A3B`)** alternates brief Metal compute bursts with NVMe `pread` waits (~35–50% effective GPU duty cycle, `~12–20 W` average SoC power), keeping the Mac mini cool and nearly silent even across 5-minute 35K prefills.

---

## 3. Practical Model Selection on a 24 GB Apple Silicon Mac

| Use Case | Best Model | Recommended Hypura Settings |
| :--- | :--- | :--- |
| **Fastest interactive multi-tool agent & A2UI** | **`gemma4-text:26b-a4b-it-qat`** | `ctx=49152`, `kv=q8_0`, `ubatch=Auto`, temp `0.6–0.8`, thinking `off`/`low` |
| **Best reasoning/coding quality + quiet Mac mini** | **`qwen4-35b-a3b-q4_k_m`** | `ctx=65536`, `kv=q8_0`, **`ubatch=2048`**, `max_tokens=8192` |
| **High-speed dense coding (with N-gram spec)** | **`Devstral-Small-2-24B-Instruct-2512`** | `ctx=32768`, `kv=q8_0`, `ubatch=Auto` (`33.1 tok/s`) |
| **Deep dense 30B reasoning (64K+ ctx)** | **`muse-glimmer-1.5-latest`** | `ctx=65536`, `kv=q8_0`, `ubatch=2048`, temp `1.0`, top_p `0.95`, `reasoning_effort=low/medium` |

---

## 4. Running the Live Testbench Yourself

Use [`scripts/bench_live_compare.py`](../scripts/bench_live_compare.py) against a running Hypura server (`http://127.0.0.1:6000`):

```sh
python3 scripts/bench_live_compare.py \
  --url http://127.0.0.1:6000 \
  --models qwen4-35b-a3b-q4_k_m lklimek/gemma4-text:26b-a4b-it-qat muse-glimmer-1.5-latest \
  --tools 22 \
  --max-tokens 512 \
  --markdown-out docs/bench_latest.md
```
