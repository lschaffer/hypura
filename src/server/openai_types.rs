use serde::{Deserialize, Serialize};

// ── Request Types ──

#[derive(Debug, Deserialize)]
pub struct OpenAIChatCompletionRequest {
    pub model: String,
    pub messages: Vec<OpenAIRequestMessage>,
    #[serde(default)]
    pub stream: bool,
    #[serde(default)]
    pub temperature: Option<f32>,
    #[serde(default)]
    pub top_p: Option<f32>,
    #[serde(default)]
    pub top_k: Option<i32>,
    #[serde(default)]
    pub min_p: Option<f32>,
    #[serde(default)]
    pub repeat_penalty: Option<f32>,
    #[serde(default, alias = "max_completion_tokens")]
    pub max_tokens: Option<u32>,
    #[serde(default, deserialize_with = "deserialize_stop_sequences")]
    pub stop: Option<Vec<String>>,
    #[serde(default)]
    pub seed: Option<u32>,
    #[serde(default)]
    pub tools: Option<serde_json::Value>,
    #[serde(default)]
    pub tool_choice: Option<serde_json::Value>,
    #[serde(default)]
    pub presence_penalty: Option<f32>,
    #[serde(default)]
    pub frequency_penalty: Option<f32>,
    #[serde(default)]
    pub num_ctx: Option<u32>,
    #[serde(default)]
    pub options: Option<serde_json::Value>,
    #[serde(default)]
    pub think: Option<bool>,
    #[serde(default)]
    pub enable_thinking: Option<bool>,
    #[serde(default)]
    pub chat_template_kwargs: Option<serde_json::Value>,
    #[serde(default)]
    pub thinking: Option<serde_json::Value>,
    #[serde(default)]
    pub reasoning: Option<serde_json::Value>,
    #[serde(default)]
    pub reasoning_effort: Option<String>,
    #[serde(default, alias = "max_thinking_tokens", alias = "reasoning_budget")]
    pub thinking_budget: Option<u32>,
    #[serde(default)]
    pub extra_body: Option<serde_json::Value>,
}

fn is_effort_off(s: &str) -> bool {
    matches!(
        s.trim().to_ascii_lowercase().as_str(),
        "none" | "off" | "false" | "disabled" | "0" | "0.0"
    )
}

fn json_u32(val: &serde_json::Value, keys: &[&str]) -> Option<u32> {
    for key in keys {
        if let Some(n) = val.get(*key).and_then(|v| v.as_u64()) {
            return Some(n.min(u32::MAX as u64) as u32);
        }
    }
    None
}

impl OpenAIChatCompletionRequest {
    pub fn is_thinking_disabled(&self) -> bool {
        if self.think == Some(false) || self.enable_thinking == Some(false) {
            return true;
        }
        if let Some(ref eff) = self.reasoning_effort {
            if is_effort_off(eff) {
                return true;
            }
        }
        if let Some(ref kwargs) = self.chat_template_kwargs {
            if kwargs.get("enable_thinking").and_then(|v| v.as_bool()) == Some(false)
                || kwargs.get("think").and_then(|v| v.as_bool()) == Some(false)
            {
                return true;
            }
        }
        if let Some(ref t) = self.thinking {
            if t.as_bool() == Some(false)
                || t.get("enabled").and_then(|v| v.as_bool()) == Some(false)
                || t.get("type")
                    .and_then(|v| v.as_str())
                    .map_or(false, is_effort_off)
            {
                return true;
            }
        }
        if let Some(ref r) = self.reasoning {
            if r.as_bool() == Some(false)
                || r.get("enabled").and_then(|v| v.as_bool()) == Some(false)
                || r.get("exclude").and_then(|v| v.as_bool()) == Some(true)
                    && r.get("effort").is_none()
                    && r.get("max_tokens").is_none()
                || r.get("effort")
                    .and_then(|v| v.as_str())
                    .map_or(false, is_effort_off)
            {
                return true;
            }
        }
        if let Some(ref opts) = self.options {
            if opts.get("think").and_then(|v| v.as_bool()) == Some(false)
                || opts.get("enable_thinking").and_then(|v| v.as_bool()) == Some(false)
            {
                return true;
            }
        }
        if let Some(ref extra) = self.extra_body {
            if extra.get("think").and_then(|v| v.as_bool()) == Some(false)
                || extra.get("enable_thinking").and_then(|v| v.as_bool()) == Some(false)
                || extra
                    .get("chat_template_kwargs")
                    .and_then(|k| k.get("enable_thinking"))
                    .and_then(|v| v.as_bool())
                    == Some(false)
            {
                return true;
            }
        }
        false
    }

    pub fn effective_reasoning_effort(&self) -> Option<String> {
        if let Some(ref eff) = self.reasoning_effort {
            let trimmed = eff.trim();
            if !trimmed.is_empty() {
                return Some(trimmed.to_ascii_lowercase());
            }
        }
        if let Some(eff) = self
            .reasoning
            .as_ref()
            .and_then(|r| r.get("effort"))
            .and_then(|v| v.as_str())
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            return Some(eff.to_ascii_lowercase());
        }
        if let Some(eff) = self
            .options
            .as_ref()
            .and_then(|o| o.get("reasoning_effort"))
            .and_then(|v| v.as_str())
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            return Some(eff.to_ascii_lowercase());
        }
        if let Some(eff) = self
            .extra_body
            .as_ref()
            .and_then(|e| e.get("reasoning_effort"))
            .and_then(|v| v.as_str())
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            return Some(eff.to_ascii_lowercase());
        }
        None
    }

    pub fn requested_thinking_budget(&self) -> Option<u32> {
        if let Some(b) = self.thinking_budget {
            return Some(b);
        }
        if let Some(ref t) = self.thinking {
            if let Some(b) = json_u32(t, &["budget_tokens", "max_tokens", "thinking_budget"]) {
                return Some(b);
            }
        }
        if let Some(ref r) = self.reasoning {
            if let Some(b) = json_u32(r, &["max_tokens", "budget_tokens", "thinking_budget"]) {
                return Some(b);
            }
        }
        if let Some(ref kwargs) = self.chat_template_kwargs {
            if let Some(b) = json_u32(kwargs, &["thinking_budget", "max_thinking_tokens", "budget_tokens"]) {
                return Some(b);
            }
        }
        if let Some(ref opts) = self.options {
            if let Some(b) = json_u32(opts, &["thinking_budget", "max_thinking_tokens", "budget_tokens"]) {
                return Some(b);
            }
        }
        if let Some(ref extra) = self.extra_body {
            if let Some(b) = json_u32(extra, &["thinking_budget", "max_thinking_tokens", "budget_tokens"]) {
                return Some(b);
            }
        }
        None
    }

    pub fn requested_context(&self) -> Option<u32> {
        if let Some(ctx) = self.num_ctx {
            return Some(ctx);
        }
        if let Some(ref opts) = self.options {
            if let Some(ctx) = opts.get("num_ctx").and_then(|v| v.as_u64()) {
                return Some(ctx as u32);
            }
        }
        None
    }
}

/// Inbound OpenAI chat message supporting both string `content` and multimodal
/// content arrays (`[{"type": "text", ...}, {"type": "image_url", "image_url": {"url": ...}}]`).
#[derive(Debug, Clone, Deserialize)]
pub struct OpenAIRequestMessage {
    pub role: String,
    #[serde(default)]
    pub content: Option<serde_json::Value>,
    #[serde(default)]
    pub name: Option<String>,
    #[serde(default)]
    pub tool_calls: Option<Vec<OpenAIToolCall>>,
    #[serde(default)]
    pub tool_call_id: Option<String>,
}

impl OpenAIRequestMessage {
    /// Extract plain text (with `media_marker` inserted for each image part) and raw image URLs.
    pub fn extract_text_and_images(&self, media_marker: &str) -> (String, Vec<String>) {
        let Some(ref val) = self.content else {
            return (String::new(), Vec::new());
        };
        match val {
            serde_json::Value::Null => (String::new(), Vec::new()),
            serde_json::Value::String(s) => (s.clone(), Vec::new()),
            serde_json::Value::Array(parts) => {
                let mut joined = String::new();
                let mut images = Vec::new();
                for part in parts {
                    match part {
                        serde_json::Value::String(s) => joined.push_str(s),
                        serde_json::Value::Object(map) => {
                            let part_type = map
                                .get("type")
                                .and_then(|v| v.as_str())
                                .unwrap_or("");
                            if part_type == "image_url" || part_type == "input_image" {
                                let url = map.get("image_url").and_then(|v| {
                                    v.as_str()
                                        .map(String::from)
                                        .or_else(|| v.get("url").and_then(|u| u.as_str()).map(String::from))
                                });
                                if let Some(u) = url {
                                    if !joined.is_empty() && !joined.ends_with('\n') {
                                        joined.push('\n');
                                    }
                                    joined.push_str(media_marker);
                                    images.push(u);
                                }
                            } else if let Some(text) = map
                                .get("text")
                                .or_else(|| map.get("content"))
                                .and_then(|v| v.as_str())
                            {
                                if !joined.is_empty()
                                    && !joined.ends_with('\n')
                                    && !text.starts_with('\n')
                                {
                                    joined.push('\n');
                                }
                                joined.push_str(text);
                            }
                        }
                        other => joined.push_str(&other.to_string()),
                    }
                }
                (joined, images)
            }
            other => (other.to_string(), Vec::new()),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OpenAIChatMessage {
    pub role: String,
    #[serde(
        default,
        deserialize_with = "deserialize_openai_content",
        skip_serializing_if = "Option::is_none"
    )]
    pub content: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_content: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<OpenAIToolCall>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OpenAIToolCall {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub index: Option<u32>,
    pub id: String,
    #[serde(rename = "type")]
    pub call_type: String,
    pub function: OpenAIFunctionCall,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OpenAIFunctionCall {
    pub name: String,
    pub arguments: String,
}

fn deserialize_openai_content<'de, D>(deserializer: D) -> Result<Option<String>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    let val = Option::<serde_json::Value>::deserialize(deserializer)?;
    match val {
        None | Some(serde_json::Value::Null) => Ok(None),
        Some(serde_json::Value::String(s)) => Ok(Some(s)),
        Some(serde_json::Value::Array(parts)) => {
            let mut joined = String::new();
            for part in parts {
                match part {
                    serde_json::Value::String(s) => joined.push_str(&s),
                    serde_json::Value::Object(map) => {
                        if let Some(text) = map
                            .get("text")
                            .or_else(|| map.get("content"))
                            .and_then(|v| v.as_str())
                        {
                            if !joined.is_empty() && !joined.ends_with('\n') && !text.starts_with('\n') {
                                joined.push('\n');
                            }
                            joined.push_str(text);
                        }
                    }
                    other => joined.push_str(&other.to_string()),
                }
            }
            Ok(Some(joined))
        }
        Some(other) => Ok(Some(other.to_string())),
    }
}

fn deserialize_stop_sequences<'de, D>(deserializer: D) -> Result<Option<Vec<String>>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    let val = Option::<serde_json::Value>::deserialize(deserializer)?;
    match val {
        None | Some(serde_json::Value::Null) => Ok(None),
        Some(serde_json::Value::String(s)) => Ok(Some(vec![s])),
        Some(serde_json::Value::Array(arr)) => {
            let stops = arr
                .into_iter()
                .filter_map(|v| v.as_str().map(String::from))
                .collect();
            Ok(Some(stops))
        }
        Some(_) => Ok(None),
    }
}

#[derive(Debug, Deserialize)]
pub struct OpenAICompletionRequest {
    pub model: String,
    pub prompt: String,
    #[serde(default)]
    pub stream: bool,
    #[serde(default, alias = "max_completion_tokens")]
    pub max_tokens: Option<u32>,
    #[serde(default)]
    pub temperature: Option<f32>,
    #[serde(default)]
    pub top_p: Option<f32>,
    #[serde(default, deserialize_with = "deserialize_stop_sequences")]
    pub stop: Option<Vec<String>>,
    #[serde(default)]
    pub num_ctx: Option<u32>,
    #[serde(default)]
    pub options: Option<serde_json::Value>,
}

impl OpenAICompletionRequest {
    pub fn requested_context(&self) -> Option<u32> {
        if let Some(ctx) = self.num_ctx {
            return Some(ctx);
        }
        if let Some(ref opts) = self.options {
            if let Some(ctx) = opts.get("num_ctx").and_then(|v| v.as_u64()) {
                return Some(ctx as u32);
            }
        }
        None
    }
}

// ── Response Types ──

#[derive(Debug, Serialize)]
pub struct OpenAIModelList {
    pub object: &'static str,
    pub data: Vec<OpenAIModelEntry>,
}

#[derive(Debug, Serialize)]
pub struct OpenAIModelEntry {
    pub id: String,
    pub object: &'static str,
    pub created: u64,
    pub owned_by: &'static str,
}

#[derive(Debug, Serialize)]
pub struct OpenAIChatCompletionResponse {
    pub id: String,
    pub object: &'static str,
    pub created: u64,
    pub model: String,
    pub choices: Vec<OpenAIChatChoice>,
    pub usage: OpenAIUsage,
}

#[derive(Debug, Serialize)]
pub struct OpenAIChatChoice {
    pub index: u32,
    pub message: OpenAIChatMessage,
    pub finish_reason: Option<String>,
}

#[derive(Debug, Serialize)]
pub struct OpenAIChatChunkResponse {
    pub id: String,
    pub object: &'static str,
    pub created: u64,
    pub model: String,
    pub choices: Vec<OpenAIChatChunkChoice>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub hypura_status: Option<crate::compute::inference::PrefillProgress>,
}

#[derive(Debug, Serialize)]
pub struct OpenAIChatChunkChoice {
    pub index: u32,
    pub delta: OpenAIChatDelta,
    pub finish_reason: Option<String>,
}

#[derive(Debug, Serialize, Default)]
pub struct OpenAIChatDelta {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub role: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub content: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reasoning_content: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<OpenAIToolCall>>,
}

#[derive(Debug, Serialize)]
pub struct OpenAICompletionResponse {
    pub id: String,
    pub object: &'static str,
    pub created: u64,
    pub model: String,
    pub choices: Vec<OpenAICompletionChoice>,
    pub usage: OpenAIUsage,
}

#[derive(Debug, Serialize)]
pub struct OpenAICompletionChoice {
    pub index: u32,
    pub text: String,
    pub finish_reason: Option<String>,
}

#[derive(Debug, Serialize)]
pub struct OpenAICompletionChunkResponse {
    pub id: String,
    pub object: &'static str,
    pub created: u64,
    pub model: String,
    pub choices: Vec<OpenAICompletionChunkChoice>,
}

#[derive(Debug, Serialize)]
pub struct OpenAICompletionChunkChoice {
    pub index: u32,
    pub text: String,
    pub finish_reason: Option<String>,
}

#[derive(Debug, Serialize, Default)]
pub struct OpenAIUsage {
    pub prompt_tokens: u32,
    pub completion_tokens: u32,
    pub total_tokens: u32,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_extract_multimodal_text_and_images() {
        let json = serde_json::json!({
            "role": "user",
            "content": [
                {"type": "text", "text": "Describe this screenshot:"},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBORw0K"}},
                {"type": "text", "text": "Be brief."}
            ]
        });
        let msg: OpenAIRequestMessage = serde_json::from_value(json).unwrap();
        let (text, imgs) = msg.extract_text_and_images("<__media__>");
        assert_eq!(text, "Describe this screenshot:\n<__media__>\nBe brief.");
        assert_eq!(imgs, vec!["data:image/png;base64,iVBORw0K"]);
    }

    #[test]
    fn test_thinking_controls_and_budget_parsing() {
        // vLLM / Qwen `enable_thinking: false` + `reasoning_effort: "low"`
        let r1: OpenAIChatCompletionRequest = serde_json::from_value(serde_json::json!({
            "model": "qwen4",
            "messages": [],
            "enable_thinking": false,
            "reasoning_effort": "low"
        }))
        .unwrap();
        assert!(r1.is_thinking_disabled());
        assert_eq!(r1.effective_reasoning_effort().as_deref(), Some("low"));

        // `chat_template_kwargs.enable_thinking = false`
        let r2: OpenAIChatCompletionRequest = serde_json::from_value(serde_json::json!({
            "model": "qwen4",
            "messages": [],
            "chat_template_kwargs": { "enable_thinking": false }
        }))
        .unwrap();
        assert!(r2.is_thinking_disabled());

        // Anthropic/LiteLLM `thinking: {type: "disabled"}` vs `{type: "enabled", budget_tokens: 1024}`
        let r3: OpenAIChatCompletionRequest = serde_json::from_value(serde_json::json!({
            "model": "qwen4",
            "messages": [],
            "thinking": { "type": "disabled" }
        }))
        .unwrap();
        assert!(r3.is_thinking_disabled());

        let r4: OpenAIChatCompletionRequest = serde_json::from_value(serde_json::json!({
            "model": "qwen4",
            "messages": [],
            "thinking": { "type": "enabled", "budget_tokens": 1024 }
        }))
        .unwrap();
        assert!(!r4.is_thinking_disabled());
        assert_eq!(r4.requested_thinking_budget(), Some(1024));

        // OpenRouter `reasoning: {effort: "low", max_tokens: 768}` + `max_thinking_tokens` alias
        let r5: OpenAIChatCompletionRequest = serde_json::from_value(serde_json::json!({
            "model": "qwen4",
            "messages": [],
            "reasoning": { "effort": "low", "max_tokens": 768 }
        }))
        .unwrap();
        assert!(!r5.is_thinking_disabled());
        assert_eq!(r5.effective_reasoning_effort().as_deref(), Some("low"));
        assert_eq!(r5.requested_thinking_budget(), Some(768));

        let r6: OpenAIChatCompletionRequest = serde_json::from_value(serde_json::json!({
            "model": "qwen4",
            "messages": [],
            "max_thinking_tokens": 2048
        }))
        .unwrap();
        assert_eq!(r6.requested_thinking_budget(), Some(2048));
    }
}
