# Live Multi-Turn Agentic Benchmark — 24 GB Mac mini M4 Pro

Real-world head-to-head comparison of **Qwen 4 35B-A3B** (oversized Hybrid Metal+NVMe MoE), **Gemma 4 26B-A4B** (Full-Metal MoE+SWA), and **Muse Glimmer 1.5 30B** (Full-Metal Dense+SWA) running the **exact same 22-tool multi-turn MCP agentic prompt** (~35K–43K prompt tokens) on **Hypura v0.3.6** (`llama.cpp 80d05b1e6`).

> **Hardware:** Apple Mac mini M4 Pro — 24 GB Unified Memory (273 GB/s, `19.07 GB` Metal `recommendedMaxWorkingSetSize`), models stored on external Realtek NVMe SSD (`/Volumes/RealtekData/models`), macOS arm64.
> **Live Demo Video (Muse Glimmer 1.5 30B):** [🎥 Watch CumulusAI + Hypura Muse Glimmer 1.5 Demo (MP4)](https://thiescloud.com/thiesai/cumulusai/cumulusai_hypura_muse.mp4)
> **Reproducible Runner:** See [`scripts/bench_live_compare.py`](../scripts/bench_live_compare.py).

---

## 1. Head-to-Head Results — Exact Same 22-Tool WSC Agrar Prompt (Dec 21, 2026)

All three models were tested on the **exact same 22-tool multi-turn MCP prompt** (query `get_all_devices` for `type is wsc agrar` in CSV format and generate a concise German summary table) on **Hypura v0.3.6** (`ubatch=2048` unless noted):

| Metric | **`gemma4-text:26b-a4b-it-qat`** *(ubatch=2048)* | **`qwen4-35b-a3b-q4_k_m`** *(ubatch=1024)* | **`qwen4-35b-a3b-q4_k_m`** *(ubatch=2048)* | **`muse-glimmer-1.5-latest`** *(ubatch=2048)* |
| :--- | :---: | :---: | :---: | :---: |
| **Architecture** | Gemma 4 MoE + SWA (25 SWA / 5 Full) | Qwen 4 MoE + DeltaNet + Lazy PLE | Qwen 4 MoE + DeltaNet + Lazy PLE | Muse Glimmer Dense + SWA (39 SWA / 13 Full) |
| **Active / Total Params** | **4B / 26B** | **3B / 56.4B** | **3B / 56.4B** | **30B / 30B (Dense)** |
| **GGUF File Size** | `13.4 GB` | `33.6 GB` (`13.1 GB` lazy PLE) | `33.6 GB` (`13.1 GB` lazy PLE) | `15.0 GB` (`Q4_K`) |
| **Placement Mode** | 100% Metal GPU | Hybrid Metal (~25L) + NVMe (~15L) | Hybrid Metal (~25L) + NVMe (~15L) | 100% Metal GPU (53/53 layers) |
| **Context (`alloc_ctx`)** | `49,152` (`q8_0`) | `49,152` (`q8_0`) | `49,152` (`q8_0`) | `65,536` (`q8_0`) |
| **KV Cache VRAM (`swa_full=false`)** | `212.5 MiB` SWA *(down from `5,100 MiB`)* | `127.5 MiB` KV + `63.1 MiB` RS | `127.5 MiB` KV + `63.1 MiB` RS | `442.0 MiB` Full + `82.9 MiB` SWA |
| **Metal Compute Buffer** | `~900 MiB` | `1,047.1 MiB` | `2,094.1 MiB` | `928.1 MiB` |
| **Cold Prompt Tokens** | `37,117` tok | `34,884` tok | `34,896` tok | `42,671` tok |
| **Cold Prefill Time** | **`99.6s`** *(1m 40s)* | `633.9s` *(10m 34s)* | **`312.7s`** *(5m 13s — **2.03× faster**)* | **`478.1s`** *(7m 58s)* |
| **Cold Prefill Speed** | **`372.6 tok/s`** *(peak `709 tok/s`)* | `55.0 tok/s` avg | **`111.6 tok/s`** *(peak `127.3 tok/s`)* | **`89.3 tok/s`** *(peak `101.9 tok/s`)* |
| **Turns Taken** | 3 (`getgroupid` → `get_all_devices` → summary) | 2 | 2 (parallel tool call → summary) | 2 (`get_all_devices` → summary) |
| **Cached Prefix Reuse** | `37,117` / `37,150` tok (`~0.15s`) | `34,716` tok (`667 ms` Disk KV) | `34,716` tok (**`175 ms`** Disk KV) | `42,676` tok (**`108 ms`** in-memory) |
| **Cached CSV Prefill** | **`5.59s`** (`1,202` tok @ **`215.2 tok/s`**) | `56.0s` (`4,067` tok @ `72.6 tok/s`) | **`17.1s`** (`1,430` tok @ `83.8 tok/s`) | **`13.6s`** (`1,072` tok @ `78.8 tok/s`) |
| **Final Generation Speed** | **`36.3–37.8 tok/s`** *(2,392 tok in `64.8s`)* | `7.3–13.2 tok/s` | **`10.6–19.1 tok/s`** *(730 tok in `38.3s`)* | **`12.3–12.4 tok/s`** *(437 tok in `35.2s`)* |
| **End-to-End Total Time** | **`3m 13s` (`193s`)** *(~2m w/ thinking off)* | `~12m` | **`6m 26s` (`386s`)** | **`8m 58s` (`538s`)** |
| **Mac mini Fan Noise** | High (GPU pinned ~100%) | **Low / quiet** | **Low / quiet** | High (GPU pinned ~100%) |
| **Output & Analysis Quality** | Detected shifted CSV columns (verbose ~2K CoT) | Good | **Best:** concise CoT, flagged `⚠️` anomalies & `1007.8 hPa` | Concise table (0 CoT), noted ambiguous cols, kept literal CSV order |

---

## 1b. Test 2 — Autonomous Tool Discovery (Warm Disk KV After Server Restart)

Prompt with **no tool name specified** (requiring reasoning to choose the right MCP tool from 22 tools, filter online stations, and identify the coldest station):
> *"rufe die aktuellen temperaturdaten aller online stationen ab und zeige die Station mit der niedrigesten temperature"*

Both runs started immediately after a **full Hypura server restart** (`ubatch=2048`), demonstrating persistent Disk KV prefix restoration (`~/.hypura/kv_cache/`):

| Metric | **`gemma4-text:26b-a4b-it-qat`** | **`qwen4-35b-a3b-q4_k_m`** | **`muse-glimmer-1.5-latest`** |
| :--- | :---: | :---: | :---: |
| **Disk KV Restore After Restart** | **`91 ms`** (`36,918 / 36,948` tok) | **`~240 ms`** (`34,716 / 34,748` tok) | **`102 ms`** (`42,490 / 42,531` tok) |
| **Turn 1 Prefill (New Prompt)** | **`0.25s`** (`30` tok) | **`2.77s`** (`32` tok) | **`0.92s`** (`41` tok) |
| **Autonomous Tool Strategy** | `getgroupid` → **`get_stations_summary`** (`986` tok) | `getgroupid` → **`get_all_devices`** (`5,141` tok CSV) → **`get_stations_summary`** | **`get_stations_summary`** directly (`1,195` tok, skipped `getgroupid`!) |
| **Turns Taken** | 3 turns | 4 turns *(double-checked CSV + summary)* | **2 turns** *(most direct!)* |
| **Generation Speed** | **`37.5–38.3 tok/s`** | `7.6–16.6 tok/s` *(8.6 tok/s final)* | **`12.4–12.7 tok/s`** *(66 + 263 tok)* |
| **End-to-End Total (After Restart)** | **`34.4s`** *(cloud-like!)* | `5m 02s` (`302s`) *(~60s avoidable Turn 4 re-prefill)* | **`43.5s`** *(~33s without ChatML duplicate echo!)* |
| **Result Accuracy** | **`WSAgrar LB Zentrale` (ID 716), `1.7 °C`** | **`WSAgrar LB Zentrale` (ID 716), `1.8 °C`** *(+ ranked table & `1.8`/`1.9 °C` note)* | **`WSAgrar LB Zentrale` (ID 716), `1.7 °C`** *(table + min/max/avg; echoed answer 2× under fallback ChatML)* |

> **Key Takeaway:** With a warm Disk KV prefix cache (`91–102 ms` restore across restart!), **Gemma 4 26B (`34.4s`)** and **Muse Glimmer 1.5 30B (`43.5s`)** both delivered cloud-like multi-turn autonomous tool execution 100% locally on 24 GB! Muse Glimmer actually chose the **most direct tool path (2 turns, skipping `getgroupid` and requesting `channels="dl16_type:3"` immediately)**, and only took 43.5s instead of ~33s because fallback ChatML caused it to echo its 131-token summary twice before EOS. **Qwen 4 35B-A3B** gave the deepest verification (pulling the full 30-station CSV + cross-checking summary) while exposing a multi-turn Disk KV checkpoint optimization (saving before `<|im_start|>assistant\n<think>\n` so Turn 4 avoids re-prefilling ~5K tokens).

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
