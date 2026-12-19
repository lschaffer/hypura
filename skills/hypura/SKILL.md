---
name: hypura
description: Use, configure, tune, and integrate with Hypura (v0.3.2+) — a local OpenAI- and Ollama-compatible Apple Silicon LLM inference server supporting Hybrid Metal+NVMe MoE streaming, persistent Disk KV prefix caching, multimodal vision, per-model profiles, and live SSE prefill progress. Use when a coding agent needs to query Hypura, check server health/telemetry, manage local models/profiles, consume SSE prefill progress, or troubleshoot slow prefills/context limits.
---

# Hypura Coding-Agent Skill

Use this skill when interacting with a local **Hypura** server (default endpoint: `http://127.0.0.1:6000`) from a coding agent, MCP client, CLI workflow, or application.

---

## 1. Quick Health Check & Telemetry

Always verify server state and active model before diagnosing latency or context issues:

```sh
# Live telemetry: active model, GPU/RAM/NVMe split, tok/s, Disk KV stats, and live prefill progress
curl -s http://127.0.0.1:6000/api/hypura/status | jq .

# List available models (OpenAI format)
curl -s http://127.0.0.1:6000/v1/models | jq '.data[].id'

# List available models with sizes, quantization & architecture (Ollama format)
curl -s http://127.0.0.1:6000/api/tags | jq '.models[] | {name, size, details}'
```

Key fields in `GET /api/hypura/status`:
- `loaded_model`, `architecture`, `inference_mode` (`FullResident` | `ExpertStreaming` | `DenseFfnStreaming`)
- `context_size`, `n_gpu_layers`, `gpu_bytes`, `ram_bytes`, `nvme_bytes`
- `expert_cache_hit_rate`, `last_tok_per_sec`, `last_prefill_tok_per_sec`
- `disk_kv_entries`, `disk_kv_bytes`, `vision_enabled`
- `prefill_progress`: `null` when idle/generating, or live object `{phase, processed_tokens, total_tokens, reused_tokens, percent, tok_per_sec, elapsed_secs, eta_secs}` during prompt prefill

### Unload Active Model to Reclaim Unified Memory
```sh
curl -s -X POST http://127.0.0.1:6000/api/hypura/unload
```

---

## 2. Chat Completions, Tool Calling & Multimodal Vision

Hypura exposes drop-in **OpenAI** (`/v1/chat/completions`, `/v1/completions`, `/v1/models`) and **Ollama** (`/api/chat`, `/api/generate`, `/api/tags`, `/api/ps`, `/api/show`) endpoints.

### Recommended OpenAI Request Shape for Coding Agents
```json
{
  "model": "qwen4-35b-a3b-q4_k_m",
  "stream": true,
  "reasoning_effort": "low",
  "max_tokens": 2048,
  "messages": [
    {"role": "system", "content": "You are a coding assistant..."},
    {"role": "user", "content": "Inspect src/main.rs"}
  ],
  "tools": [
    {
      "type": "function",
      "function": {
        "name": "read_file",
        "description": "Read a file",
        "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}
      }
    }
  ]
}
```

### Best Practices for Coding Agents
1. **Always use `"stream": true`** for prompts > 4K tokens. Hypura emits 10s keep-alive chunks and live prefill progress so HTTP clients never hit socket read timeouts during long prefills.
2. **Keep the leading `system` prompt + `tools` array byte-identical across turns**:
   - Hypura automatically snapshots the system+tools prefix to `~/.hypura/kv_cache/` (context-independent as of v0.3.2).
   - Keeping the prefix stable lets a 35K-token tool prompt restore in **`~0.2s`** instead of re-prefilling for 5–10 minutes!
   - Put dynamic timestamps, current file paths, or turn-specific notes in the `user` message, **not** in the `system` message.
3. **Control reasoning overhead**:
   - Pass `"reasoning_effort": "off" | "low" | "medium" | "high"` (or `"chat_template_kwargs": {"enable_thinking": false}`), or persist it per model via `/api/hypura/profiles`.
4. **Multimodal Vision (`image_url`)**:
   - Place a matching `mmproj*.gguf` next to the model (or set `mmproj_path` in `~/.hypura/profiles.json`).
   - Send standard OpenAI `content: [{"type": "text", "text": "..."}, {"type": "image_url", "image_url": {"url": "data:image/png;base64,..."}}]` (supports `data:image/...;base64,...` and `file://...`).
5. **Context Overflow Safety**:
   - If a prompt exceeds `context_size`, Hypura automatically reserves proper generation headroom (`max_tokens.clamp(512, 4096)`, capped at 25% of context), preserves the leading system+tools prefix, trims oldest middle turns, and stops cleanly at `n_ctx` without returning `KV cache full`.

---

## 3. Consuming Live SSE Prefill Progress (v0.3.2+)

During long prompt prefills on `/v1/chat/completions` (`"stream": true`), Hypura emits OpenAI-compatible SSE chunks before the first generated token:

```json
{
  "id": "chatcmpl-...",
  "object": "chat.completion.chunk",
  "created": 1766143000,
  "model": "qwen4-35b-a3b-q4_k_m",
  "choices": [
    {
      "index": 0,
      "delta": {
        "reasoning_content": "[Hypura] Prefill: 10240/40863 tokens (25%, 59.8 tok/s, ETA ~8m 32s)\n"
      },
      "finish_reason": null
    }
  ],
  "hypura_status": {
    "phase": "prefill",
    "processed_tokens": 10240,
    "total_tokens": 40863,
    "reused_tokens": 0,
    "percent": 25.06,
    "tok_per_sec": 59.8,
    "elapsed_secs": 171.3,
    "eta_secs": 512.0
  }
}
```

- **Two integration paths**:
  1. **Zero-schema clients**: Watch `delta.reasoning_content` for lines starting with `[Hypura] ` and render them as a live status subtitle (do not append them to assistant `content` or count them as model thinking).
  2. **Native progress bars**: Read top-level `hypura_status` (`phase`: `"cache_hit"` | `"prefill"` | `"prefill_done"`, `percent`, `processed_tokens`, `total_tokens`, `tok_per_sec`, `eta_secs`).
- Toggle `delta.reasoning_content` progress via `HYPURA_STREAM_PREFILL_REASONING=0` (or Hypura Settings). `hypura_status` is always emitted.

---

## 4. Per-Model Profiles API (`~/.hypura/profiles.json`)

Persist optimal `context_size`, `kv_quant`, `reasoning_effort`, or `mmproj_path` per model without restarting the server:

```sh
# List profiles
curl -s http://127.0.0.1:6000/api/hypura/profiles | jq .

# Upsert a profile (e.g. Qwen 4 at 64K with Q8_0 KV and low reasoning)
curl -s -X POST http://127.0.0.1:6000/api/hypura/profiles \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen4-35b-a3b-q4_k_m","context_size":65536,"kv_quant":"q8_0","reasoning_effort":"low"}'

# Delete a profile
curl -s -X DELETE 'http://127.0.0.1:6000/api/hypura/profiles?model=qwen4-35b-a3b-q4_k_m'
```

---

## 5. CLI Model & Server Management

```sh
hypura list                                                     # Local GGUF + Ollama models
hypura pull unsloth/Devstral-Small-2-24B-Instruct-2512-GGUF:Q4_K_M
hypura pull qwen3.8:27b
hypura rm <model-name>
hypura serve -p 6000 -c 65536 --kv-quant q8_0 --idle-timeout 1800
hypura bench ./model.gguf --max-tokens 32
```

---

## 6. Model Selection Guide (24 GB Apple Silicon)

| Use Case | Recommended Model | Context (`kv_quant`) | Typical Speed |
| :--- | :--- | :---: | :---: |
| Fast multi-tool agentic loops | `lklimek/gemma4-text:26b-a4b-it-qat` | `32768` (`q8_0`) | 35–55 tok/s |
| Heavy code editing / refactoring | `Devstral-Small-2-24B-Instruct-2512` | `16384`–`32768` (`q8_0`) | 33 tok/s (N-gram spec) |
| Large-context agentic reasoning (oversized MoE) | `qwen4-35b-a3b-q4_k_m` (33.6 GiB) | `65536` (`q8_0`) | 56–68 tok/s prefill (`~0.2s` cached), 9–14 tok/s gen |
| Dense high-accuracy coding | `qwen3.8:27b` | `16384`–`32768` (`q8_0`) | 14–17 tok/s |
| Very large repo context (64K–128K) | `Ministral 3 14B` / `Qwen 3 14B` | `65536` (`q8_0`) | 25–45 tok/s |

---

## 7. Troubleshooting & Tuning

- **Check live logs**: `tail -n 60 /tmp/hypura.log` (or press `⌘L` in `Hypura.app`).
- **Disk KV cache not hitting**: Confirm the `system` prompt and `tools` definitions didn't change between turns, and check `~/.hypura/kv_cache/` (8 GiB LRU budget).
- **Tune hybrid Metal GPU vs RAM cache split**: Set `HYPURA_GPU_POOL_HEADROOM_MB` (default `1536`; lower e.g. `1024` for 1–2 more Metal layers if no other heavy apps are open, raise e.g. `2048` if macOS reports memory pressure).
- **Tune prefill batching**: Set `HYPURA_PREFILL_UBATCH` (default `1024` for hybrid streaming; lower to `512` or `256` if you ever see Metal command buffer OOM).
- **Disable caches/speculative decoding for debugging**: `HYPURA_DISABLE_DISK_KV=1` or `HYPURA_DISABLE_SPECULATIVE=1`.
