#!/usr/bin/env python3
"""
Hypura Live Multi-Turn Agentic Testbench
========================================
Compares multiple local models served by Hypura on the exact same multi-turn
tool-calling workload (Turn 1 cold prefill + tool call, Turn 2 cached Disk KV
prefix reuse + structured summary generation).

Measures per model:
  - Turn 1 TTFT / cold prefill wall time & effective tok/s
  - Turn 1 generation speed (tok/s) & whether a valid tool call was extracted
  - Turn 2 TTFT / cached prefill wall time (verifying Disk KV / in-memory reuse)
  - Turn 2 generation speed (tok/s) & output token count
  - Live Hypura memory placement snapshot from GET /api/hypura/status

Zero external dependencies (Python 3 stdlib only).

Example:
  python3 scripts/bench_live_compare.py \\
    --url http://127.0.0.1:6000 \\
    --models qwen4-35b-a3b-q4_k_m lklimek/gemma4-text:26b-a4b-it-qat muse-glimmer-1.5-latest \\
    --tools 22 \\
    --max-tokens 512
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any, Dict, List, Optional


def build_synthetic_tools(count: int) -> List[Dict[str, Any]]:
    """Build deterministic OpenAI tool definitions matching real MCP agent schemas."""
    tools: List[Dict[str, Any]] = [
        {
            "type": "function",
            "function": {
                "name": "get_all_devices",
                "description": (
                    "Query telemetry stations and dataloggers from the monitoring API. "
                    "Supports filtering by online status, device type, custom fields, and CSV output."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "filter": {"type": "string", "description": "Filter expression (e.g. 'online and type is dlu')"},
                        "format": {"type": "string", "enum": ["csv", "json"], "description": "Response format"},
                        "detail": {"type": "integer", "description": "Detail level 0..2"},
                        "fields": {"type": "string", "description": "Comma-separated field list"},
                    },
                    "required": ["filter"],
                },
            },
        }
    ]
    for i in range(1, max(1, count)):
        tools.append(
            {
                "type": "function",
                "function": {
                    "name": f"station_tool_{i:02d}",
                    "description": (
                        f"Auxiliary station diagnostic tool #{i:02d} for querying historical archives, "
                        "sensor calibration offsets, battery voltage curves, flash wear counters, "
                        "and network latency metrics across distributed meteorological nodes."
                    ),
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "station_id": {"type": "integer", "description": "Unique station identifier"},
                            "from_iso": {"type": "string", "description": "Start timestamp in ISO-8601 UTC"},
                            "to_iso": {"type": "string", "description": "End timestamp in ISO-8601 UTC"},
                            "channels": {
                                "type": "array",
                                "items": {"type": "string"},
                                "description": "List of sensor channels to include",
                            },
                            "aggregate": {
                                "type": "string",
                                "enum": ["raw", "10m", "1h", "1d"],
                                "description": "Aggregation interval",
                            },
                        },
                        "required": ["station_id"],
                    },
                },
            }
        )
    return tools


SYNTHETIC_TOOL_CSV = """dlu_id,dlu_name,dlu_custom_name,dlu_online,channel.temperatur,channel.luftdruck,channel.niederschlag,channel.windgeschwindigkeit
716,LB Zentrale,WSCAgrar LB Zentrale,true,1.5,993.1,0.0,2.4
691,CGlahe,WSCAgrar Buero Thies,false,23.2,1007.8,0.0,0.3
707,Messgarten,WSCAgrar Klein Lengden,false,6.5,981.9,0.0,1.1
689,ESTEBURG / JORK,Obstbauzentrum,false,26.4,57.3,0.0,0.0
751,AgrarstationLS,WSCAgrar Agrarstation,false,25.1,57.6,0.6,0.0
740,,WSCAgrar,false,,,,
"""


@dataclass
class TurnMetrics:
    ttft_s: float
    total_s: float
    gen_s: float
    prompt_tokens: int
    completion_tokens: int
    gen_tps: float
    tool_calls_count: int
    content_preview: str
    error: Optional[str] = None


@dataclass
class ModelBenchmark:
    model: str
    architecture: str
    mode: str
    gpu_gb: float
    ram_gb: float
    nvme_gb: float
    turn1: TurnMetrics
    turn2: Optional[TurnMetrics]


def http_get_json(url: str, timeout: float = 15.0) -> Dict[str, Any]:
    req = urllib.request.Request(url, method="GET")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def stream_chat_completion(
    base_url: str,
    model: str,
    messages: List[Dict[str, Any]],
    tools: List[Dict[str, Any]],
    max_tokens: int,
    temperature: float,
    timeout: float,
) -> tuple[TurnMetrics, List[Dict[str, Any]], str]:
    payload = {
        "model": model,
        "messages": messages,
        "tools": tools,
        "stream": True,
        "max_tokens": max_tokens,
        "temperature": temperature,
    }
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/v1/chat/completions",
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    t0 = time.perf_counter()
    first_content_t: Optional[float] = None
    content_parts: List[str] = []
    tool_calls: Dict[int, Dict[str, Any]] = {}
    prompt_tokens = 0
    completion_tokens = 0

    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            for raw_line in resp:
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line or not line.startswith("data:"):
                    continue
                data_str = line[len("data:") :].strip()
                if data_str == "[DONE]":
                    break
                try:
                    chunk = json.loads(data_str)
                except json.JSONDecodeError:
                    continue

                if isinstance(chunk.get("usage"), dict):
                    prompt_tokens = int(chunk["usage"].get("prompt_tokens") or prompt_tokens)
                    completion_tokens = int(chunk["usage"].get("completion_tokens") or completion_tokens)

                # Skip Hypura synthetic prefill-progress chunks when measuring TTFT
                if chunk.get("hypura_status") is not None:
                    continue

                choices = chunk.get("choices") or []
                if not choices:
                    continue
                delta = choices[0].get("delta") or {}

                c = delta.get("content")
                r = delta.get("reasoning_content")
                if c:
                    if first_content_t is None:
                        first_content_t = time.perf_counter()
                    content_parts.append(c)
                    completion_tokens += 1
                elif r and not str(r).startswith("[Hypura]"):
                    if first_content_t is None:
                        first_content_t = time.perf_counter()
                    completion_tokens += 1

                for tc in delta.get("tool_calls") or []:
                    if first_content_t is None:
                        first_content_t = time.perf_counter()
                    idx = int(tc.get("index", 0))
                    entry = tool_calls.setdefault(
                        idx,
                        {
                            "id": tc.get("id") or f"call_{idx}",
                            "type": "function",
                            "function": {"name": "", "arguments": ""},
                        },
                    )
                    fn = tc.get("function") or {}
                    if fn.get("name"):
                        entry["function"]["name"] += fn["name"]
                    if fn.get("arguments"):
                        entry["function"]["arguments"] += fn["arguments"]
                    completion_tokens += 1
    except Exception as exc:
        total_s = time.perf_counter() - t0
        return (
            TurnMetrics(
                ttft_s=total_s,
                total_s=total_s,
                gen_s=0.0,
                prompt_tokens=prompt_tokens,
                completion_tokens=0,
                gen_tps=0.0,
                tool_calls_count=0,
                content_preview="",
                error=str(exc),
            ),
            [],
            "",
        )

    t_end = time.perf_counter()
    total_s = t_end - t0
    ttft_s = (first_content_t - t0) if first_content_t is not None else total_s
    gen_s = max(0.001, t_end - first_content_t) if first_content_t is not None else 0.0
    gen_tps = (completion_tokens / gen_s) if gen_s > 0 and completion_tokens > 0 else 0.0
    full_content = "".join(content_parts)
    tc_list = [tool_calls[k] for k in sorted(tool_calls.keys())]

    return (
        TurnMetrics(
            ttft_s=ttft_s,
            total_s=total_s,
            gen_s=gen_s,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            gen_tps=gen_tps,
            tool_calls_count=len(tc_list),
            content_preview=full_content[:120].replace("\n", " "),
        ),
        tc_list,
        full_content,
    )


def benchmark_model(
    base_url: str,
    model: str,
    tools: List[Dict[str, Any]],
    max_tokens: int,
    temperature: float,
    timeout: float,
) -> ModelBenchmark:
    print(f"\n==> Benchmarking model: {model} ({len(tools)} tools)...", flush=True)
    system_prompt = (
        "You are an expert telemetry assistant. Use the provided tools when data is needed. "
        "When summarizing station CSV results, output a concise Markdown table highlighting "
        "online/offline status and any implausible sensor readings."
    )
    user_prompt = (
        "Call get_all_devices with filter='wsc agrar', format='csv', detail=1, "
        "and then summarize the stations in a compact table."
    )

    messages_t1: List[Dict[str, Any]] = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]

    print("  [Turn 1] Cold prefill + tool call...", flush=True)
    t1_metrics, t1_calls, t1_content = stream_chat_completion(
        base_url, model, messages_t1, tools, max_tokens, temperature, timeout
    )
    print(
        f"  [Turn 1] TTFT={t1_metrics.ttft_s:.2f}s, gen={t1_metrics.gen_s:.2f}s, "
        f"~{t1_metrics.gen_tps:.1f} tok/s, tool_calls={t1_metrics.tool_calls_count}"
        + (f", ERROR={t1_metrics.error}" if t1_metrics.error else ""),
        flush=True,
    )

    t2_metrics: Optional[TurnMetrics] = None
    if t1_metrics.error is None:
        call_id = t1_calls[0]["id"] if t1_calls else "call_bench_0"
        assistant_msg: Dict[str, Any] = {
            "role": "assistant",
            "content": t1_content or "",
        }
        if t1_calls:
            assistant_msg["tool_calls"] = t1_calls
        else:
            assistant_msg["tool_calls"] = [
                {
                    "id": call_id,
                    "type": "function",
                    "function": {
                        "name": "get_all_devices",
                        "arguments": json.dumps({"filter": "wsc agrar", "format": "csv", "detail": 1}),
                    },
                }
            ]

        messages_t2 = messages_t1 + [
            assistant_msg,
            {"role": "tool", "tool_call_id": call_id, "content": SYNTHETIC_TOOL_CSV},
        ]
        print("  [Turn 2] Cached prefix restore + summary generation...", flush=True)
        t2_metrics, _, _ = stream_chat_completion(
            base_url, model, messages_t2, tools, max_tokens, temperature, timeout
        )
        print(
            f"  [Turn 2] TTFT={t2_metrics.ttft_s:.2f}s, gen={t2_metrics.gen_s:.2f}s, "
            f"~{t2_metrics.gen_tps:.1f} tok/s"
            + (f", ERROR={t2_metrics.error}" if t2_metrics.error else ""),
            flush=True,
        )

    arch = "unknown"
    mode = "unknown"
    gpu_gb = ram_gb = nvme_gb = 0.0
    try:
        st = http_get_json(f"{base_url.rstrip('/')}/api/hypura/status")
        arch = str(st.get("architecture") or "unknown")
        mode = str(st.get("inference_mode") or "unknown")
        gpu_gb = float(st.get("gpu_bytes") or 0) / (1024**3)
        ram_gb = float(st.get("ram_bytes") or 0) / (1024**3)
        nvme_gb = float(st.get("nvme_bytes") or 0) / (1024**3)
    except Exception:
        pass

    return ModelBenchmark(
        model=model,
        architecture=arch,
        mode=mode,
        gpu_gb=gpu_gb,
        ram_gb=ram_gb,
        nvme_gb=nvme_gb,
        turn1=t1_metrics,
        turn2=t2_metrics,
    )


def format_markdown_table(results: List[ModelBenchmark]) -> str:
    lines = [
        "| Model | Arch | Mode | GPU / RAM / NVMe (GiB) | Turn 1 TTFT | Turn 1 Tool Calls | Turn 2 TTFT (Cached) | Turn 2 Gen Speed |",
        "| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in results:
        mem = f"{r.gpu_gb:.1f} / {r.ram_gb:.1f} / {r.nvme_gb:.1f}"
        t1_ttft = f"{r.turn1.ttft_s:.2f}s" if not r.turn1.error else f"ERR"
        t2_ttft = (
            f"{r.turn2.ttft_s:.2f}s"
            if (r.turn2 and not r.turn2.error)
            else ("ERR" if r.turn2 else "—")
        )
        t2_tps = (
            f"{r.turn2.gen_tps:.1f} tok/s"
            if (r.turn2 and not r.turn2.error)
            else "—"
        )
        lines.append(
            f"| `{r.model}` | `{r.architecture}` | `{r.mode}` | {mem} | {t1_ttft} | {r.turn1.tool_calls_count} | {t2_ttft} | {t2_tps} |"
        )
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="Live multi-turn agentic benchmark for Hypura.")
    parser.add_argument("--url", default="http://127.0.0.1:6000", help="Hypura base URL")
    parser.add_argument("--models", nargs="+", required=True, help="List of model names to compare")
    parser.add_argument("--tools", type=int, default=22, help="Number of MCP tool definitions (default: 22)")
    parser.add_argument("--max-tokens", type=int, default=512, help="Max generation tokens per turn")
    parser.add_argument("--temperature", type=float, default=0.6, help="Sampling temperature")
    parser.add_argument("--timeout", type=float, default=900.0, help="HTTP socket timeout in seconds")
    parser.add_argument("--markdown-out", default=None, help="Optional path to save Markdown summary")
    args = parser.parse_args()

    tools = build_synthetic_tools(args.tools)
    results = [
        benchmark_model(args.url, m, tools, args.max_tokens, args.temperature, args.timeout)
        for m in args.models
    ]

    md = format_markdown_table(results)
    print("\n### Benchmark Summary\n")
    print(md)

    if args.markdown_out:
        with open(args.markdown_out, "w", encoding="utf-8") as f:
            f.write("# Hypura Live Benchmark Results\n\n")
            f.write(md + "\n")
        print(f"\nSaved Markdown summary to {args.markdown_out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
