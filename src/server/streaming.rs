use std::sync::Arc;
use std::time::{Duration, Instant};

use axum::body::Body;
use tokio::sync::{mpsc, oneshot};
use tokio::time::{interval_at, Instant as TokioInstant, MissedTickBehavior};
use tokio_stream::wrappers::ReceiverStream;

use crate::compute::inference::{GeneratedToken, GenerationResult, PrefillProgress};
use crate::server::ollama_types::*;

/// Interval for keep-alive heartbeats during long prompt prefills, `<thought>` blocks,
/// and buffered tool-call generations so Tailscale Funnel and coding-agent HTTP clients
/// never hit their ~120s idle read timeout.
const STREAM_KEEPALIVE_INTERVAL: Duration = Duration::from_secs(10);

fn new_keepalive_timer() -> tokio::time::Interval {
    let mut timer = interval_at(
        TokioInstant::now() + STREAM_KEEPALIVE_INTERVAL,
        STREAM_KEEPALIVE_INTERVAL,
    );
    timer.set_missed_tick_behavior(MissedTickBehavior::Delay);
    timer
}

/// Convert a token channel into an NDJSON streaming body for `/api/generate`.
pub fn ndjson_generate_stream(
    model_name: String,
    mut token_rx: mpsc::UnboundedReceiver<GeneratedToken>,
    result_rx: oneshot::Receiver<GenerationResult>,
    request_start: Instant,
    load_duration_ns: u64,
) -> Body {
    let (tx, rx) = mpsc::channel::<Result<String, std::io::Error>>(64);

    tokio::spawn(async move {
        let mut keepalive = new_keepalive_timer();

        // Stream token chunks with periodic keep-alives & disconnect detection
        loop {
            let token = tokio::select! {
                biased;
                _ = tx.closed() => {
                    tracing::info!("Client disconnected from /api/generate stream; aborting generation");
                    return;
                }
                _ = keepalive.tick() => {
                    let hb = GenerateResponseChunk {
                        model: model_name.clone(),
                        created_at: now_rfc3339(),
                        response: String::new(),
                        done: false,
                        done_reason: None,
                        total_duration: None,
                        load_duration: None,
                        prompt_eval_count: None,
                        prompt_eval_duration: None,
                        eval_count: None,
                        eval_duration: None,
                    };
                    let mut line = serde_json::to_string(&hb).unwrap_or_default();
                    line.push('\n');
                    if tx.send(Ok(line)).await.is_err() {
                        return;
                    }
                    continue;
                }
                maybe_tok = token_rx.recv() => match maybe_tok {
                    Some(t) => t,
                    None => break,
                },
            };

            let chunk = GenerateResponseChunk {
                model: model_name.clone(),
                created_at: now_rfc3339(),
                response: token.text,
                done: false,
                done_reason: None,
                total_duration: None,
                load_duration: None,
                prompt_eval_count: None,
                prompt_eval_duration: None,
                eval_count: None,
                eval_duration: None,
            };
            let mut line = serde_json::to_string(&chunk).unwrap_or_default();
            line.push('\n');
            if tx.send(Ok(line)).await.is_err() {
                return;
            }
        }

        // Final chunk with timing
        let total_ns = request_start.elapsed().as_nanos() as u64;
        let result = result_rx.await.ok();
        let final_chunk = GenerateResponseChunk {
            model: model_name,
            created_at: now_rfc3339(),
            response: String::new(),
            done: true,
            done_reason: Some("stop".into()),
            total_duration: Some(total_ns),
            load_duration: Some(load_duration_ns),
            prompt_eval_count: result.as_ref().map(|r| r.prompt_tokens),
            prompt_eval_duration: result
                .as_ref()
                .map(|r| (r.prompt_eval_ms * 1_000_000.0) as u64),
            eval_count: result.as_ref().map(|r| r.tokens_generated),
            eval_duration: result.as_ref().map(|r| {
                if r.tok_per_sec_avg > 0.0 {
                    (r.tokens_generated as f64 / r.tok_per_sec_avg * 1e9) as u64
                } else {
                    0
                }
            }),
        };
        let mut line = serde_json::to_string(&final_chunk).unwrap_or_default();
        line.push('\n');
        let _ = tx.send(Ok(line)).await;
    });

    Body::from_stream(ReceiverStream::new(rx))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum StreamFilterState {
    Prefix,
    InThought {
        close_tag: &'static str,
        alt_close: Option<&'static str>,
    },
    StreamingProse,
    SuppressToolCall,
}

#[derive(Debug, Default, Clone, PartialEq, Eq)]
struct StreamFilterEvents {
    content: Option<String>,
    reasoning: Option<String>,
}

impl StreamFilterEvents {
    fn merge(&mut self, other: StreamFilterEvents) {
        if let Some(r) = other.reasoning {
            match self.reasoning {
                Some(ref mut existing) => existing.push_str(&r),
                None => self.reasoning = Some(r),
            }
        }
        if let Some(c) = other.content {
            match self.content {
                Some(ref mut existing) => existing.push_str(&c),
                None => self.content = Some(c),
            }
        }
    }
}

/// Stateful token-stream filter shared by `/api/chat` and `/v1/chat/completions`
/// so reasoning blocks stream cleanly into `reasoning_content` (and never leak
/// unclosed thoughts into `content`), while raw tool-call XML/JSON/tags and
/// turn-end control tokens are suppressed from user-visible `content` deltas.
struct ChatStreamFilter {
    state: StreamFilterState,
    buffer: String,
}

impl ChatStreamFilter {
    fn new() -> Self {
        Self {
            state: StreamFilterState::Prefix,
            buffer: String::new(),
        }
    }

    fn strip_control_suffixes(mut s: String) -> String {
        for tok in [
            "<turn|>",
            "<|turn|>",
            "<|im_end|>",
            "<|im_start|>",
            "<|end_of_text|>",
            "<|end_of_turn|>",
            "<end_of_turn>",
            "<|message_model|>",
            "<|content_text|>",
            "<|end_message|>",
            "<|eot|>",
            "<|eom|>",
            "<SPECIAL_12>",
            "<SPECIAL_11>",
            "</s>",
        ] {
            if s.contains(tok) {
                s = s.replace(tok, "");
            }
        }
        s
    }

    fn is_possible_prefix_of_protocol_tag(trimmed: &str) -> bool {
        const PROTOCOL_PREFIXES: &[&str] = &[
            "<|channel>thought",
            "<|channel|>thought",
            "<|channel|>analysis",
            "<|thought>",
            "<|content_thinking|>",
            "<|content_invoke_tool_json|>",
            "<|message_model|>",
            "<|content_text|>",
            "<thought>",
            "<think>",
            "[THINK]",
            "<tool_call",
            "<|tool_call",
            "<toolcall",
            "<TOOLCALL",
            "<function=",
            "<|call>",
            "```tool_call",
            "```json",
            "<atem:function_calls",
            "[TOOL_CALLS]",
            "call:",
            "to=functions.",
            "to=self<|message|>",
            "to=commentary<|message|>",
            "to=user<|message|>",
            "to=user\n",
            "<|start|>assistant to=self<|message|>",
            "<|start|>assistant to=commentary<|message|>",
            "<|start|>assistant to=user<|message|>",
            "<|start|>assistant",
        ];
        for p in PROTOCOL_PREFIXES {
            if p.starts_with(trimmed) {
                return true;
            }
        }
        // Hold back Muse/Harmony recipient headers (`to=<name><|message|>` / `<|start|>assistant to=<name><|message|>`)
        // until `<|message|>` or newline arrives so long tool names aren't leaked prematurely.
        if trimmed.len() < 96
            && !trimmed.contains("<|message|>")
            && !trimmed.contains('\n')
            && (trimmed.starts_with("to=") || trimmed.starts_with("<|start|>assistant to="))
        {
            return true;
        }
        // Hold back short potential protocol prefixes (`<...`, `[...`, `` `... ``, `to=...`)
        if trimmed.len() < 28
            && (trimmed.starts_with('<')
                || trimmed.starts_with("```")
                || trimmed.starts_with('`')
                || trimmed.starts_with("to="))
        {
            return true;
        }
        // Hold back `{...` or `[...` briefly in case it's a raw JSON tool call `{"name": ...}`
        if trimmed.len() < 64 && (trimmed.starts_with('{') || trimmed.starts_with('[')) {
            return true;
        }
        false
    }

    fn find_midstream_tool_marker(s: &str) -> Option<usize> {
        const MIDSTREAM_TOOL_MARKERS: &[&str] = &[
            "<tool_call",
            "<|tool_call",
            "<toolcall",
            "<TOOLCALL",
            "<function=",
            "<|call>",
            "[TOOL_CALLS]",
            "```tool_call",
            "<atem:function_calls",
            "<|content_invoke_tool_json|>",
            "to=functions.",
        ];
        MIDSTREAM_TOOL_MARKERS
            .iter()
            .filter_map(|m| s.find(m))
            .min()
    }

    fn trailing_holdback_len(s: &str) -> usize {
        const HOLD_TAGS: &[&str] = &[
            "<tool_call",
            "<|tool_call",
            "<toolcall",
            "<TOOLCALL",
            "<function=",
            "<|call>",
            "[TOOL_CALLS]",
            "```tool_call",
            "<atem:function_calls",
            "<|content_invoke_tool_json|>",
            "to=functions.",
            "<turn|>",
            "<|turn|>",
            "<|im_end|>",
            "<|end_of_text|>",
            "<end_of_turn>",
            "<|eot|>",
            "<|eom|>",
            "<SPECIAL_12>",
            "</s>",
        ];
        let max_check = s.len().min(20);
        let mut start_from = s.len() - max_check;
        while start_from > 0 && !s.is_char_boundary(start_from) {
            start_from -= 1;
        }
        for (offset, _) in s[start_from..].char_indices() {
            let idx = start_from + offset;
            let suffix = &s[idx..];
            if HOLD_TAGS.iter().any(|tag| tag.starts_with(suffix)) {
                return s.len() - idx;
            }
        }
        0
    }

    fn push(&mut self, piece: &str) -> Option<String> {
        self.push_events(piece).content
    }

    fn finish(&mut self) -> Option<String> {
        self.finish_events().content
    }

    fn push_events(&mut self, piece: &str) -> StreamFilterEvents {
        match self.state {
            StreamFilterState::SuppressToolCall => StreamFilterEvents::default(),
            StreamFilterState::InThought {
                close_tag,
                alt_close,
            } => {
                self.buffer.push_str(piece);
                let mut ev = StreamFilterEvents::default();

                // Match earliest closing tag (primary or alt)
                let primary = self.buffer.find(close_tag).map(|i| (i, close_tag.len()));
                let alt = alt_close.and_then(|a| self.buffer.find(a).map(|i| (i, a.len())));
                let earliest = match (primary, alt) {
                    (Some(p), Some(a)) => Some(if p.0 <= a.0 { p } else { a }),
                    (Some(p), None) => Some(p),
                    (None, Some(a)) => Some(a),
                    (None, None) => None,
                };

                if let Some((close_idx, close_len)) = earliest {
                    let thought_tail = self.buffer[..close_idx].to_string();
                    if !thought_tail.is_empty() {
                        ev.reasoning = Some(thought_tail);
                    }
                    let rest = self.buffer[close_idx + close_len..].trim_start().to_string();
                    self.buffer.clear();
                    self.state = StreamFilterState::Prefix;
                    if !rest.is_empty() {
                        let next = self.push_events(&rest);
                        ev.merge(next);
                    }
                    return ev;
                }

                // Still inside active thought block: stream safe prefix before any potential partial closing tag
                let hold = close_tag
                    .len()
                    .max(alt_close.map_or(0, str::len))
                    .saturating_sub(1);
                let mut safe_len = self.buffer.len().saturating_sub(hold);
                while safe_len > 0 && !self.buffer.is_char_boundary(safe_len) {
                    safe_len -= 1;
                }
                if safe_len > 0 {
                    let emit = self.buffer[..safe_len].to_string();
                    self.buffer.drain(..safe_len);
                    ev.reasoning = Some(emit);
                }
                ev
            }
            StreamFilterState::Prefix => {
                self.buffer.push_str(piece);
                let mut ev = StreamFilterEvents::default();

                // 1. Route leading thought blocks into `reasoning_content` (streaming incrementally
                // while inside an unclosed thought block so thinking never leaks into `content`).
                const THOUGHT_PAIRS: &[(&str, &str, Option<&str>)] = &[
                    ("<|start|>assistant to=self<|message|>", "<|eom|>", Some("<|eot|>")),
                    ("to=self<|message|>", "<|eom|>", Some("<|eot|>")),
                    ("<|start|>assistant to=commentary<|message|>", "<|eom|>", Some("<|eot|>")),
                    ("to=commentary<|message|>", "<|eom|>", Some("<|eot|>")),
                    ("<|channel>thought", "<channel|>", None),
                    ("<|channel|>thought", "<|end|>", Some("<channel|>")),
                    ("<|channel|>analysis", "<|end|>", None),
                    ("<|thought>", "<thought|>", Some("</thought|>")),
                    ("<|content_thinking|>", "<|end_message|>", None),
                    ("<thought>", "</thought>", None),
                    ("<think>", "</think>", None),
                    ("[THINK]", "[/THINK]", None),
                ];

                loop {
                    let trimmed = self.buffer.trim_start();
                    if trimmed.is_empty() {
                        return ev;
                    }
                    let mut matched_open = false;
                    for &(open_tag, close_tag, alt_close) in THOUGHT_PAIRS {
                        if let Some(after_open) = trimmed.strip_prefix(open_tag) {
                            let primary = after_open.find(close_tag).map(|i| (i, close_tag.len()));
                            let alt = alt_close.and_then(|a| after_open.find(a).map(|i| (i, a.len())));
                            let earliest = match (primary, alt) {
                                (Some(p), Some(a)) => Some(if p.0 <= a.0 { p } else { a }),
                                (Some(p), None) => Some(p),
                                (None, Some(a)) => Some(a),
                                (None, None) => None,
                            };

                            if let Some((close_idx, close_len)) = earliest {
                                let thought_text = after_open[..close_idx].to_string();
                                if !thought_text.is_empty() {
                                    ev.merge(StreamFilterEvents {
                                        content: None,
                                        reasoning: Some(thought_text),
                                    });
                                }
                                self.buffer = after_open[close_idx + close_len..].trim_start().to_string();
                                matched_open = true;
                                break;
                            } else {
                                // Transition into streaming `InThought` state
                                let rem = after_open.to_string();
                                self.buffer.clear();
                                self.state = StreamFilterState::InThought {
                                    close_tag,
                                    alt_close,
                                };
                                let next = self.push_events(&rem);
                                ev.merge(next);
                                return ev;
                            }
                        }
                    }
                    if !matched_open {
                        break;
                    }
                }

                let trimmed = self.buffer.trim_start();
                if trimmed.is_empty() {
                    return ev;
                }

                // 2. Detect tool calls early so raw XML/JSON/Mistral/Gemma tags never leak to content
                if trimmed.starts_with("<tool_call")
                    || trimmed.starts_with("<|tool_call")
                    || trimmed.starts_with("<toolcall")
                    || trimmed.starts_with("<TOOLCALL")
                    || trimmed.starts_with("<function=")
                    || trimmed.starts_with("<|call>")
                    || trimmed.starts_with("```tool_call")
                    || trimmed.starts_with("```json")
                    || trimmed.starts_with("<atem:function_calls")
                    || trimmed.starts_with("to=functions.")
                    || trimmed.starts_with("[TOOL_CALLS]")
                    || (trimmed.starts_with('{')
                        && (trimmed.contains("\"name\"")
                            || trimmed.contains("\"function\"")
                            || trimmed.contains("\"arguments\"")))
                    || (trimmed.starts_with('[') && trimmed.contains("\"name\""))
                    || trimmed.starts_with("call:")
                    || (trimmed.starts_with("to=")
                        && !trimmed.starts_with("to=user")
                        && !trimmed.starts_with("to=self")
                        && !trimmed.starts_with("to=commentary")
                        && (trimmed.contains("<|message|>") || trimmed.contains('\n')))
                    || (trimmed.starts_with("<|start|>assistant to=")
                        && !trimmed.starts_with("<|start|>assistant to=user")
                        && !trimmed.starts_with("<|start|>assistant to=self")
                        && !trimmed.starts_with("<|start|>assistant to=commentary")
                        && (trimmed.contains("<|message|>") || trimmed.contains('\n')))
                {
                    self.state = StreamFilterState::SuppressToolCall;
                    self.buffer.clear();
                    return ev;
                }

                // 3. Strip Harmony channel headers like `to=user<|message|>` or `to=user\n`
                if let Some(msg_idx) = trimmed.find("<|message|>") {
                    let user_text = trimmed[msg_idx + "<|message|>".len()..].to_string();
                    self.buffer.clear();
                    self.state = StreamFilterState::StreamingProse;
                    if !user_text.is_empty() {
                        ev.merge(self.push_events(&user_text));
                    }
                    return ev;
                }

                if let Some(user_text) = trimmed.strip_prefix("to=user\n") {
                    let rem = user_text.to_string();
                    self.buffer.clear();
                    self.state = StreamFilterState::StreamingProse;
                    if !rem.is_empty() {
                        ev.merge(self.push_events(&rem));
                    }
                    return ev;
                }

                // 4. Hold back while buffer could still complete into a protocol/tool tag
                if Self::is_possible_prefix_of_protocol_tag(trimmed) {
                    return ev;
                }

                // Confirmed prose: transition to StreamingProse and run mid-stream tail check
                let initial = std::mem::take(&mut self.buffer);
                self.state = StreamFilterState::StreamingProse;
                ev.merge(self.push_events(&initial));
                ev
            }
            StreamFilterState::StreamingProse => {
                self.buffer.push_str(piece);

                // If a tool call starts mid-stream after preamble prose, emit only the prose before it
                if let Some(tool_idx) = Self::find_midstream_tool_marker(&self.buffer) {
                    let before = Self::strip_control_suffixes(self.buffer[..tool_idx].to_string());
                    self.buffer.clear();
                    self.state = StreamFilterState::SuppressToolCall;
                    return StreamFilterEvents {
                        content: if before.is_empty() { None } else { Some(before) },
                        reasoning: None,
                    };
                }

                self.buffer = Self::strip_control_suffixes(std::mem::take(&mut self.buffer));
                let hold = Self::trailing_holdback_len(&self.buffer);
                let mut safe_len = self.buffer.len().saturating_sub(hold);
                while safe_len > 0 && !self.buffer.is_char_boundary(safe_len) {
                    safe_len -= 1;
                }
                if safe_len == 0 {
                    return StreamFilterEvents::default();
                }
                let emit = self.buffer[..safe_len].to_string();
                self.buffer.drain(..safe_len);
                StreamFilterEvents {
                    content: Some(emit),
                    reasoning: None,
                }
            }
        }
    }

    fn finish_events(&mut self) -> StreamFilterEvents {
        match self.state {
            StreamFilterState::SuppressToolCall => {
                self.buffer.clear();
                StreamFilterEvents::default()
            }
            StreamFilterState::InThought { .. } => {
                // Unclosed reasoning block at end of generation: flush to `reasoning_content`
                // and NEVER leak unfinished thinking into `content`.
                let rem = Self::strip_control_suffixes(std::mem::take(&mut self.buffer));
                StreamFilterEvents {
                    content: None,
                    reasoning: if rem.is_empty() { None } else { Some(rem) },
                }
            }
            StreamFilterState::Prefix | StreamFilterState::StreamingProse => {
                if self.buffer.is_empty() {
                    return StreamFilterEvents::default();
                }
                let rem = Self::strip_control_suffixes(std::mem::take(&mut self.buffer));
                StreamFilterEvents {
                    content: if rem.trim().is_empty() { None } else { Some(rem) },
                    reasoning: None,
                }
            }
        }
    }
}

/// Convert a token channel into an NDJSON streaming body for `/api/chat`.
pub fn ndjson_chat_stream(
    model_name: String,
    mut token_rx: mpsc::UnboundedReceiver<GeneratedToken>,
    result_rx: oneshot::Receiver<GenerationResult>,
    request_start: Instant,
    load_duration_ns: u64,
) -> Body {
    let (tx, rx) = mpsc::channel::<Result<String, std::io::Error>>(64);

    tokio::spawn(async move {
        let mut full_response = String::new();
        let mut filter = ChatStreamFilter::new();
        let mut keepalive = new_keepalive_timer();

        loop {
            let token = tokio::select! {
                biased;
                _ = tx.closed() => {
                    tracing::info!("Client disconnected from /api/chat stream; aborting generation");
                    return;
                }
                _ = keepalive.tick() => {
                    let hb = make_chat_chunk(&model_name, String::new(), false);
                    if tx.send(Ok(hb)).await.is_err() {
                        return;
                    }
                    continue;
                }
                maybe_tok = token_rx.recv() => match maybe_tok {
                    Some(t) => t,
                    None => break,
                },
            };

            full_response.push_str(&token.text);

            if let Some(visible) = filter.push(&token.text) {
                let chunk = make_chat_chunk(&model_name, visible, false);
                if tx.send(Ok(chunk)).await.is_err() {
                    return;
                }
            }
        }

        let total_ns = request_start.elapsed().as_nanos() as u64;
        let result = result_rx.await.ok();
        tracing::info!("STREAM CHAT RAW RESPONSE: {:?}", full_response);
        let (cleaned_content, tool_calls) = crate::server::chat::parse_tool_calls(&full_response);
        tracing::info!("STREAM PARSED TOOL CALLS: {:?}, CLEANED CONTENT: {:?}", tool_calls, cleaned_content);

        if tool_calls.is_none() {
            if let Some(rem) = filter.finish() {
                let chunk = make_chat_chunk(&model_name, rem, false);
                if tx.send(Ok(chunk)).await.is_err() {
                    return;
                }
            }
        }

        let final_chunk = ChatResponseChunk {
            model: model_name,
            created_at: now_rfc3339(),
            message: ChatMessage {
                role: "assistant".into(),
                content: String::new(),
                tool_calls,
                ..Default::default()
            },
            done: true,
            done_reason: Some("stop".into()),
            total_duration: Some(total_ns),
            load_duration: Some(load_duration_ns),
            prompt_eval_count: result.as_ref().map(|r| r.prompt_tokens),
            prompt_eval_duration: result
                .as_ref()
                .map(|r| (r.prompt_eval_ms * 1_000_000.0) as u64),
            eval_count: result.as_ref().map(|r| r.tokens_generated),
            eval_duration: result.as_ref().map(|r| {
                if r.tok_per_sec_avg > 0.0 {
                    (r.tokens_generated as f64 / r.tok_per_sec_avg * 1e9) as u64
                } else {
                    0
                }
            }),
        };
        let mut line = serde_json::to_string(&final_chunk).unwrap_or_default();
        line.push('\n');
        let _ = tx.send(Ok(line)).await;
    });

    Body::from_stream(ReceiverStream::new(rx))
}

fn make_chat_chunk(model_name: &str, content: String, done: bool) -> String {
    let chunk = ChatResponseChunk {
        model: model_name.to_string(),
        created_at: now_rfc3339(),
        message: ChatMessage {
            role: "assistant".into(),
            content,
            tool_calls: None,
            ..Default::default()
        },
        done,
        done_reason: None,
        total_duration: None,
        load_duration: None,
        prompt_eval_count: None,
        prompt_eval_duration: None,
        eval_count: None,
        eval_duration: None,
    };
    let mut line = serde_json::to_string(&chunk).unwrap_or_default();
    line.push('\n');
    line
}

fn stream_prefill_reasoning_enabled() -> bool {
    match std::env::var("HYPURA_STREAM_PREFILL_REASONING") {
        Ok(v) => !matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "false" | "off" | "no"),
        Err(_) => true,
    }
}

fn format_eta(secs: f64) -> String {
    let total = secs.round().max(0.0) as u64;
    if total >= 60 {
        format!("{}m {}s", total / 60, total % 60)
    } else {
        format!("{}s", total)
    }
}

fn format_prefill_reasoning_line(p: &PrefillProgress) -> String {
    match p.phase.as_str() {
        "cache_hit" => format!(
            "[Hypura] Restored {} cached prefix tokens — prefilling {} new tokens...\n",
            p.reused_tokens, p.total_tokens
        ),
        "prefill_done" => format!(
            "[Hypura] Prefill complete ({} tokens in {:.1}s, {:.1} tok/s) — generating response...\n\n",
            p.total_tokens, p.elapsed_secs, p.tok_per_sec
        ),
        _ => {
            if p.processed_tokens == 0 {
                format!(
                    "[Hypura] Prefilling {} prompt tokens...\n",
                    p.total_tokens
                )
            } else {
                format!(
                    "[Hypura] Prefill: {}/{} tokens ({:.0}%, {:.1} tok/s, ETA ~{})\n",
                    p.processed_tokens,
                    p.total_tokens,
                    p.percent,
                    p.tok_per_sec,
                    format_eta(p.eta_secs)
                )
            }
        }
    }
}

/// Convert a token channel into an SSE streaming body for OpenAI `/v1/chat/completions`.
pub fn sse_openai_chat_stream(
    model_name: String,
    token_rx: mpsc::UnboundedReceiver<GeneratedToken>,
    result_rx: oneshot::Receiver<GenerationResult>,
    chat_id: String,
    created: u64,
) -> Body {
    sse_openai_chat_stream_with_progress(
        model_name,
        token_rx,
        None,
        None,
        result_rx,
        chat_id,
        created,
    )
}

/// Convert token + optional prefill-progress channels into an SSE streaming body for
/// OpenAI `/v1/chat/completions`.
pub fn sse_openai_chat_stream_with_progress(
    model_name: String,
    mut token_rx: mpsc::UnboundedReceiver<GeneratedToken>,
    mut progress_rx: Option<mpsc::UnboundedReceiver<PrefillProgress>>,
    live_prefill: Option<Arc<std::sync::Mutex<Option<PrefillProgress>>>>,
    result_rx: oneshot::Receiver<GenerationResult>,
    chat_id: String,
    created: u64,
) -> Body {
    let (tx, rx) = mpsc::channel::<Result<String, std::io::Error>>(64);
    let emit_reasoning = stream_prefill_reasoning_enabled();

    tokio::spawn(async move {
        let mut full_response = String::new();
        let mut filter = ChatStreamFilter::new();
        let mut last_progress: Option<PrefillProgress> = None;
        let mut progress_closed = progress_rx.is_none();

        // Send initial role chunk
        let initial_chunk = crate::server::openai_types::OpenAIChatChunkResponse {
            id: chat_id.clone(),
            object: "chat.completion.chunk",
            created,
            model: model_name.clone(),
            choices: vec![crate::server::openai_types::OpenAIChatChunkChoice {
                index: 0,
                delta: crate::server::openai_types::OpenAIChatDelta {
                    role: Some("assistant".into()),
                    content: None,
                    reasoning_content: None,
                    tool_calls: None,
                },
                finish_reason: None,
            }],
            hypura_status: None,
        };
        let init_line = format!(
            "data: {}\n\n",
            serde_json::to_string(&initial_chunk).unwrap_or_default()
        );
        if tx.send(Ok(init_line)).await.is_err() {
            return;
        }

        let mut keepalive = new_keepalive_timer();

        loop {
            let token = tokio::select! {
                biased;
                _ = tx.closed() => {
                    tracing::info!("Client disconnected from /v1/chat/completions stream; aborting generation");
                    if let Some(ref lp) = live_prefill {
                        if let Ok(mut guard) = lp.lock() {
                            *guard = None;
                        }
                    }
                    return;
                }
                maybe_prog = async {
                    match progress_rx.as_mut() {
                        Some(rx) => rx.recv().await,
                        None => std::future::pending().await,
                    }
                }, if !progress_closed => {
                    match maybe_prog {
                        Some(prog) => {
                            let is_done = prog.phase == "prefill_done";
                            if let Some(ref lp) = live_prefill {
                                if let Ok(mut guard) = lp.lock() {
                                    *guard = if is_done { None } else { Some(prog.clone()) };
                                }
                            }
                            last_progress = if is_done { None } else { Some(prog.clone()) };
                            let reasoning = if emit_reasoning {
                                Some(format_prefill_reasoning_line(&prog))
                            } else {
                                None
                            };
                            let status_chunk = make_openai_chat_chunk_ext(
                                &chat_id,
                                &model_name,
                                created,
                                None,
                                reasoning,
                                None,
                                None,
                                Some(prog),
                            );
                            if tx.send(Ok(status_chunk)).await.is_err() {
                                if let Some(ref lp) = live_prefill {
                                    if let Ok(mut guard) = lp.lock() {
                                        *guard = None;
                                    }
                                }
                                return;
                            }
                            continue;
                        }
                        None => {
                            progress_closed = true;
                            continue;
                        }
                    }
                }
                _ = keepalive.tick() => {
                    // Emit an empty-content delta chunk (`data: {...}\n\n`) rather than only
                    // an SSE `: keep-alive` comment so OpenAI SDK / coding-agent stream parsers
                    // yield a chunk and reset their application-level per-chunk inactivity timer
                    // while prefill, `<think>...</think>`, and `<tool_call>...</tool_call>` run.
                    let hb_chunk = make_openai_chat_chunk_ext(
                        &chat_id,
                        &model_name,
                        created,
                        Some(String::new()),
                        None,
                        None,
                        None,
                        last_progress.clone(),
                    );
                    if tx.send(Ok(hb_chunk)).await.is_err() {
                        if let Some(ref lp) = live_prefill {
                            if let Ok(mut guard) = lp.lock() {
                                *guard = None;
                            }
                        }
                        return;
                    }
                    continue;
                }
                maybe_tok = token_rx.recv() => match maybe_tok {
                    Some(t) => t,
                    None => break,
                },
            };

            if last_progress.is_some() {
                last_progress = None;
                if let Some(ref lp) = live_prefill {
                    if let Ok(mut guard) = lp.lock() {
                        *guard = None;
                    }
                }
            }

            full_response.push_str(&token.text);

            let ev = filter.push_events(&token.text);
            if ev.reasoning.is_some() || ev.content.is_some() {
                let chunk = make_openai_chat_chunk_ext(
                    &chat_id,
                    &model_name,
                    created,
                    ev.content,
                    ev.reasoning,
                    None,
                    None,
                    None,
                );
                if tx.send(Ok(chunk)).await.is_err() {
                    return;
                }
            }
        }

        let _ = result_rx.await;
        let (_cleaned_content, tool_calls) = crate::server::chat::parse_tool_calls(&full_response);

        let tail_ev = filter.finish_events();
        let emit_content = if tool_calls.is_none() {
            tail_ev.content
        } else {
            None
        };
        if tail_ev.reasoning.is_some() || emit_content.is_some() {
            let chunk = make_openai_chat_chunk_ext(
                &chat_id,
                &model_name,
                created,
                emit_content,
                tail_ev.reasoning,
                None,
                None,
                None,
            );
            let _ = tx.send(Ok(chunk)).await;
        }

        if let Some(calls) = tool_calls {
            let openai_calls: Vec<crate::server::openai_types::OpenAIToolCall> = calls
                .into_iter()
                .enumerate()
                .map(|(i, tc)| crate::server::openai_types::OpenAIToolCall {
                    index: Some(i as u32),
                    id: tc
                        .id
                        .unwrap_or_else(crate::server::chat::generate_tool_call_id),
                    call_type: "function".into(),
                    function: crate::server::openai_types::OpenAIFunctionCall {
                        name: tc.function.name,
                        arguments: serde_json::to_string(&tc.function.arguments)
                            .unwrap_or_else(|_| "{}".into()),
                    },
                })
                .collect();

            // Per OpenAI SSE spec, emit the `delta.tool_calls` chunk with `finish_reason: null`
            // first, followed by an empty-delta chunk carrying `finish_reason: "tool_calls"`.
            let tool_delta_chunk = make_openai_chat_chunk(
                &chat_id,
                &model_name,
                created,
                None,
                Some(openai_calls),
                None,
            );
            let _ = tx.send(Ok(tool_delta_chunk)).await;

            let finish_chunk = make_openai_chat_chunk(
                &chat_id,
                &model_name,
                created,
                None,
                None,
                Some("tool_calls".into()),
            );
            let _ = tx.send(Ok(finish_chunk)).await;
        } else {
            let finish_chunk = make_openai_chat_chunk(
                &chat_id,
                &model_name,
                created,
                None,
                None,
                Some("stop".into()),
            );
            let _ = tx.send(Ok(finish_chunk)).await;
        }

        if let Some(ref lp) = live_prefill {
            if let Ok(mut guard) = lp.lock() {
                *guard = None;
            }
        }
        let _ = tx.send(Ok("data: [DONE]\n\n".into())).await;
    });

    Body::from_stream(ReceiverStream::new(rx))
}

fn make_openai_chat_chunk(
    chat_id: &str,
    model_name: &str,
    created: u64,
    content: Option<String>,
    tool_calls: Option<Vec<crate::server::openai_types::OpenAIToolCall>>,
    finish_reason: Option<String>,
) -> String {
    make_openai_chat_chunk_ext(
        chat_id,
        model_name,
        created,
        content,
        None,
        tool_calls,
        finish_reason,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
fn make_openai_chat_chunk_ext(
    chat_id: &str,
    model_name: &str,
    created: u64,
    content: Option<String>,
    reasoning_content: Option<String>,
    tool_calls: Option<Vec<crate::server::openai_types::OpenAIToolCall>>,
    finish_reason: Option<String>,
    hypura_status: Option<PrefillProgress>,
) -> String {
    let chunk = crate::server::openai_types::OpenAIChatChunkResponse {
        id: chat_id.to_string(),
        object: "chat.completion.chunk",
        created,
        model: model_name.to_string(),
        choices: vec![crate::server::openai_types::OpenAIChatChunkChoice {
            index: 0,
            delta: crate::server::openai_types::OpenAIChatDelta {
                role: None,
                content,
                reasoning_content,
                tool_calls,
            },
            finish_reason,
        }],
        hypura_status,
    };
    format!("data: {}\n\n", serde_json::to_string(&chunk).unwrap_or_default())
}

/// Convert a token channel into an SSE streaming body for OpenAI `/v1/completions`.
pub fn sse_openai_completion_stream(
    model_name: String,
    mut token_rx: mpsc::UnboundedReceiver<GeneratedToken>,
    result_rx: oneshot::Receiver<GenerationResult>,
    completion_id: String,
    created: u64,
) -> Body {
    let (tx, rx) = mpsc::channel::<Result<String, std::io::Error>>(64);

    tokio::spawn(async move {
        let mut keepalive = new_keepalive_timer();

        loop {
            let token = tokio::select! {
                biased;
                _ = tx.closed() => {
                    tracing::info!("Client disconnected from /v1/completions stream; aborting generation");
                    return;
                }
                _ = keepalive.tick() => {
                    if tx.send(Ok(": keep-alive\n\n".into())).await.is_err() {
                        return;
                    }
                    continue;
                }
                maybe_tok = token_rx.recv() => match maybe_tok {
                    Some(t) => t,
                    None => break,
                },
            };

            let chunk = crate::server::openai_types::OpenAICompletionChunkResponse {
                id: completion_id.clone(),
                object: "text_completion",
                created,
                model: model_name.clone(),
                choices: vec![crate::server::openai_types::OpenAICompletionChunkChoice {
                    index: 0,
                    text: token.text,
                    finish_reason: None,
                }],
            };
            let line = format!("data: {}\n\n", serde_json::to_string(&chunk).unwrap_or_default());
            if tx.send(Ok(line)).await.is_err() {
                return;
            }
        }

        let _ = result_rx.await;
        let final_chunk = crate::server::openai_types::OpenAICompletionChunkResponse {
            id: completion_id,
            object: "text_completion",
            created,
            model: model_name,
            choices: vec![crate::server::openai_types::OpenAICompletionChunkChoice {
                index: 0,
                text: String::new(),
                finish_reason: Some("stop".into()),
            }],
        };
        let _ = tx.send(Ok(format!("data: {}\n\n", serde_json::to_string(&final_chunk).unwrap_or_default()))).await;
        let _ = tx.send(Ok("data: [DONE]\n\n".into())).await;
    });

    Body::from_stream(ReceiverStream::new(rx))
}

/// Convert a pull progress receiver into an NDJSON streaming body for `/api/pull`.
pub fn ndjson_pull_stream(
    mut progress_rx: mpsc::Receiver<crate::server::ollama_types::PullResponseChunk>,
) -> Body {
    let (tx, rx) = mpsc::channel::<Result<String, std::io::Error>>(32);

    tokio::spawn(async move {
        while let Some(chunk) = progress_rx.recv().await {
            let mut line = serde_json::to_string(&chunk).unwrap_or_default();
            line.push('\n');
            if tx.send(Ok(line)).await.is_err() {
                break;
            }
        }
    });

    Body::from_stream(tokio_stream::wrappers::ReceiverStream::new(rx))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn test_sse_chat_stream_disconnect_closes_token_channel() {
        let (token_tx, token_rx) = mpsc::unbounded_channel();
        let (_result_tx, result_rx) = oneshot::channel::<GenerationResult>();

        let body = sse_openai_chat_stream(
            "gemma4-26b".into(),
            token_rx,
            result_rx,
            "chatcmpl-test".into(),
            1234567890,
        );

        // Simulate model emitting `<|channel>thought` tokens (buffered silently)
        token_tx
            .send(GeneratedToken {
                text: "<|channel>thought\nanalyzing project files...".into(),
                token_id: 1,
                tok_per_sec: 12.0,
                is_eog: false,
            })
            .unwrap();

        // Client disconnects (drops HTTP response body) while thought buffering is active
        drop(body);

        // Stream task must detect tx.closed() and drop token_rx promptly
        tokio::time::timeout(Duration::from_millis(250), token_tx.closed())
            .await
            .expect("token_rx should be dropped promptly when client disconnects");
    }

    #[tokio::test]
    async fn test_sse_openai_tool_calls_include_index_and_separate_finish_chunk() {
        let (token_tx, token_rx) = mpsc::unbounded_channel();
        let (result_tx, result_rx) = oneshot::channel::<GenerationResult>();

        let body = sse_openai_chat_stream(
            "qwen3.8-26b".into(),
            token_rx,
            result_rx,
            "chatcmpl-tool".into(),
            1700000000,
        );

        // Simulate split tokens: prefilled `<think>\n`, thinking mentioning `</function>`,
        // closing `</think>`, optional preamble, and XML `<tool_call><function=...>`
        for tok in [
            "<think>\n",
            "Should call <function=list_directory> on root",
            "</think>\n",
            "Checking root directory.",
            "\n<tool",
            "_call>\n<function=list_directory>\n<parameter=path>\n.\n</parameter>\n</function>\n</tool_call>",
        ] {
            token_tx
                .send(GeneratedToken {
                    text: tok.into(),
                    token_id: 1,
                    tok_per_sec: 25.0,
                    is_eog: false,
                })
                .unwrap();
        }
        drop(token_tx);
        drop(result_tx);

        let bytes = axum::body::to_bytes(body, 64 * 1024).await.unwrap();
        let sse_text = String::from_utf8(bytes.to_vec()).unwrap();

        // Raw XML tags and thought delimiters must never leak into SSE; thinking streams in
        // `reasoning_content` while tool tags never appear in user-visible `content`.
        assert!(!sse_text.contains("<think>"), "leaked <think> in SSE: {sse_text}");
        assert!(!sse_text.contains("</think>"), "leaked </think> in SSE: {sse_text}");
        assert!(!sse_text.contains("<tool_call"), "leaked <tool_call in SSE: {sse_text}");
        assert!(
            sse_text.contains("\"reasoning_content\":"),
            "expected reasoning_content deltas in SSE: {sse_text}"
        );
        for line in sse_text.lines() {
            if let Some(json_str) = line.strip_prefix("data: ") {
                if let Ok(v) = serde_json::from_str::<serde_json::Value>(json_str) {
                    if let Some(c) = v["choices"][0]["delta"]["content"].as_str() {
                        assert!(!c.contains("<function="), "leaked <function= in content: {c}");
                    }
                }
            }
        }

        // Tool call delta chunk must include `"index":0` and `finish_reason:null`,
        // followed by a separate chunk with `"finish_reason":"tool_calls"`.
        assert!(
            sse_text.contains("\"tool_calls\":[{\"index\":0,"),
            "missing index:0 in delta.tool_calls: {sse_text}"
        );
        assert!(
            sse_text.contains("\"name\":\"list_directory\""),
            "missing function name in delta.tool_calls: {sse_text}"
        );
        assert!(
            sse_text.contains("\"delta\":{},\"finish_reason\":\"tool_calls\""),
            "missing separate finish_reason:tool_calls chunk: {sse_text}"
        );
        assert!(sse_text.ends_with("data: [DONE]\n\n"));
    }

    #[test]
    fn test_chat_stream_filter_holds_back_codefence_and_mistral_think() {
        // Token 1 is "```" followed by "json\n{\"name\":...}" -> must not leak "```"
        let mut f1 = ChatStreamFilter::new();
        assert_eq!(f1.push("```"), None);
        assert_eq!(f1.push("json\n{\"name\":\"ls\",\"arguments\":{}}```"), None);
        assert_eq!(f1.finish(), None);

        // Mistral `[THINK]...[/THINK][TOOL_CALLS]ls[ARGS]{}` split across tokens
        let mut f2 = ChatStreamFilter::new();
        assert_eq!(f2.push("[TH"), None);
        assert_eq!(f2.push("INK]reasoning"), None);
        assert_eq!(f2.push("[/THINK][TOOL_"), None);
        assert_eq!(f2.push("CALLS]ls[ARGS]{}"), None);
        assert_eq!(f2.finish(), None);
    }

    #[test]
    fn test_chat_stream_filter_muse_glimmer_channels() {
        // Private `to=self<|message|>...<|eom|>` reasoning followed by `to=user<|message|>...<|eot|>`
        let mut f1 = ChatStreamFilter::new();
        let mut out = String::new();
        for piece in [
            " to=self",
            "<|message|>",
            "Checking stations...",
            "<|eom|>",
            "<|start|>assistant to=user",
            "<|message|>",
            "Coldest: LB Zentrale (1.7 C)",
            "<|eot|>",
        ] {
            if let Some(s) = f1.push(piece) {
                out.push_str(&s);
            }
        }
        if let Some(s) = f1.finish() {
            out.push_str(&s);
        }
        assert_eq!(out, "Coldest: LB Zentrale (1.7 C)");

        // Tool call `to=get_stations_summary<|message|><atem:function_calls>...` must not leak
        let mut f2 = ChatStreamFilter::new();
        for piece in [
            " to=self<|message|>Plan<|eom|>",
            "<|start|>assistant to=get_stations_summary",
            "<|message|><atem:function_calls>\n<atem:invoke name=\"get_stations_summary\">",
            "</atem:invoke></atem:function_calls><|eot|>",
        ] {
            assert_eq!(f2.push(piece), None);
        }
        assert_eq!(f2.finish(), None);
    }

    #[tokio::test]
    async fn test_sse_openai_streams_prefill_progress_and_hypura_status() {
        let (token_tx, token_rx) = mpsc::unbounded_channel();
        let (progress_tx, progress_rx) = mpsc::unbounded_channel();
        let (result_tx, result_rx) = oneshot::channel::<GenerationResult>();
        let live_prefill = Arc::new(std::sync::Mutex::new(None));

        let body = sse_openai_chat_stream_with_progress(
            "qwen4-35b-a3b-q4_k_m".into(),
            token_rx,
            Some(progress_rx),
            Some(live_prefill.clone()),
            result_rx,
            "chatcmpl-prefill".into(),
            1700000000,
        );

        progress_tx
            .send(PrefillProgress {
                phase: "prefill".into(),
                processed_tokens: 10240,
                total_tokens: 40960,
                reused_tokens: 0,
                percent: 25.0,
                tok_per_sec: 60.0,
                elapsed_secs: 170.0,
                eta_secs: 512.0,
            })
            .unwrap();
        progress_tx
            .send(PrefillProgress {
                phase: "prefill_done".into(),
                processed_tokens: 40960,
                total_tokens: 40960,
                reused_tokens: 0,
                percent: 100.0,
                tok_per_sec: 60.0,
                elapsed_secs: 682.0,
                eta_secs: 0.0,
            })
            .unwrap();
        drop(progress_tx);

        token_tx
            .send(GeneratedToken {
                text: "Done!".into(),
                token_id: 1,
                tok_per_sec: 12.0,
                is_eog: false,
            })
            .unwrap();
        drop(token_tx);
        drop(result_tx);

        let bytes = axum::body::to_bytes(body, 64 * 1024).await.unwrap();
        let sse_text = String::from_utf8(bytes.to_vec()).unwrap();

        assert!(sse_text.contains("\"hypura_status\":{"), "missing hypura_status: {sse_text}");
        assert!(sse_text.contains("\"processed_tokens\":10240"), "missing processed_tokens: {sse_text}");
        assert!(sse_text.contains("\"reasoning_content\":\"[Hypura] Prefill: 10240/40960"), "missing reasoning progress: {sse_text}");
        assert!(sse_text.contains("\"content\":\"Done!\""), "missing final content: {sse_text}");
        assert!(live_prefill.lock().unwrap().is_none(), "live_prefill should be cleared after stream ends");
    }

    #[test]
    fn test_chat_stream_filter_emoji_near_tag_boundary_does_not_panic_and_streams_reasoning() {
        // Multi-byte UTF-8 emojis & German umlauts around the 20-byte holdback boundary must never panic
        let mut f = ChatStreamFilter::new();
        let mut reasoning = String::new();
        let mut content = String::new();
        for piece in [
            "<think>\n",
            "Prüfe Stationen 🌡️🥇 und Temperaturen über 20 °C",
            "</think>\n",
            "Die kälteste Station ist 🥇 WSAgrar LB Zentrale mit 1,8 °C 🌡️ — alles läuft flüssig!",
            "<|im_end|>",
        ] {
            let ev = f.push_events(piece);
            if let Some(r) = ev.reasoning {
                reasoning.push_str(&r);
            }
            if let Some(c) = ev.content {
                content.push_str(&c);
            }
        }
        let tail = f.finish_events();
        if let Some(r) = tail.reasoning {
            reasoning.push_str(&r);
        }
        if let Some(c) = tail.content {
            content.push_str(&c);
        }
        assert!(reasoning.contains("🌡️🥇"));
        assert_eq!(
            content,
            "Die kälteste Station ist 🥇 WSAgrar LB Zentrale mit 1,8 °C 🌡️ — alles läuft flüssig!"
        );

        // Unclosed <think> must NEVER leak into `content`
        let mut unclosed = ChatStreamFilter::new();
        let mut u_reasoning = String::new();
        let mut u_content = String::new();
        for piece in ["<think>\n", "Still thinking about 🌡️...", " running out of tokens"] {
            let ev = unclosed.push_events(piece);
            if let Some(r) = ev.reasoning {
                u_reasoning.push_str(&r);
            }
            if let Some(c) = ev.content {
                u_content.push_str(&c);
            }
        }
        let tail = unclosed.finish_events();
        if let Some(r) = tail.reasoning {
            u_reasoning.push_str(&r);
        }
        if let Some(c) = tail.content {
            u_content.push_str(&c);
        }
        assert!(u_content.is_empty(), "unclosed think leaked into content: {u_content:?}");
        assert!(u_reasoning.contains("Still thinking about 🌡️... running out of tokens"));
    }
}
