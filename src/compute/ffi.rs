use std::ffi::{CStr, CString};
use std::path::Path;
use std::ptr;

use serde::{Deserialize, Serialize};

fn default_dry_multiplier() -> f32 {
    0.5
}
fn default_dry_base() -> f32 {
    1.25
}
fn default_dry_allowed_length() -> i32 {
    12
}
fn default_dry_penalty_last_n() -> i32 {
    256
}

/// Sampling parameters for token generation.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SamplingParams {
    pub temperature: f32,
    pub top_k: i32,
    pub top_p: f32,
    pub min_p: f32,
    pub repeat_penalty: f32,
    pub repeat_last_n: i32,
    /// OpenAI-style presence penalty (`0.0` = disabled; positive penalizes tokens that already appeared).
    #[serde(default)]
    pub presence_penalty: f32,
    /// OpenAI-style frequency penalty (`0.0` = disabled; scales penalty by token occurrence count).
    #[serde(default)]
    pub frequency_penalty: f32,
    /// DRY (Don't Repeat Yourself) n-gram repetition penalty multiplier (`0.0` = disabled).
    #[serde(default = "default_dry_multiplier")]
    pub dry_multiplier: f32,
    /// DRY exponential base (`>= 1.0`, default `1.25` for a gentle ramp).
    #[serde(default = "default_dry_base")]
    pub dry_base: f32,
    /// DRY allowed matching token length before penalties apply (default `12` to preserve code/JSON/arrays).
    #[serde(default = "default_dry_allowed_length")]
    pub dry_allowed_length: i32,
    /// DRY history window in tokens (`0` = disabled, default `256`).
    #[serde(default = "default_dry_penalty_last_n")]
    pub dry_penalty_last_n: i32,
    pub seed: u32,
    pub max_tokens: u32,
    /// Optional cap on tokens spent inside an unclosed reasoning/thought block
    /// (e.g. `<think>...</think>`, `<|channel>thought...<channel|>`). When reached,
    /// Hypura injects the matching closing tag into KV cache & stream so the model
    /// transitions cleanly to its final answer or tool call. `None` = unlimited.
    #[serde(default)]
    pub thinking_budget: Option<u32>,
    #[serde(default)]
    pub stop_sequences: Vec<String>,
}

impl Default for SamplingParams {
    fn default() -> Self {
        Self {
            temperature: 0.8,
            top_k: 40,
            top_p: 0.9,
            min_p: 0.05,
            repeat_penalty: 1.0,
            repeat_last_n: 64,
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
            dry_multiplier: default_dry_multiplier(),
            dry_base: default_dry_base(),
            dry_allowed_length: default_dry_allowed_length(),
            dry_penalty_last_n: default_dry_penalty_last_n(),
            seed: 42,
            max_tokens: 8192,
            thinking_budget: None,
            stop_sequences: Vec::new(),
        }
    }
}

/// Performance data from llama.cpp context.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct PerfData {
    pub t_load_ms: f64,
    pub t_p_eval_ms: f64,
    pub t_eval_ms: f64,
    pub n_p_eval: i32,
    pub n_eval: i32,
}

/// RAII guard for llama.cpp backend initialization.
/// Must be created before any other llama.cpp calls.
pub struct LlamaBackend(());

impl LlamaBackend {
    pub fn init() -> Self {
        unsafe { hypura_sys::llama_backend_init() }
        Self(())
    }
}

impl Drop for LlamaBackend {
    fn drop(&mut self) {
        unsafe { hypura_sys::llama_backend_free() }
    }
}

/// Safe wrapper around `llama_model *`.
pub struct LlamaModel {
    ptr: *mut hypura_sys::llama_model,
    vocab: *const hypura_sys::llama_vocab,
}

impl LlamaModel {
    /// Load a model from a GGUF file.
    pub fn load(path: &Path, n_gpu_layers: i32, use_mmap: bool) -> anyhow::Result<Self> {
        let c_path = CString::new(
            path.to_str()
                .ok_or_else(|| anyhow::anyhow!("Invalid path encoding"))?,
        )?;

        let mut params = unsafe { hypura_sys::llama_model_default_params() };
        params.n_gpu_layers = n_gpu_layers;
        params.load_mode = if use_mmap {
            hypura_sys::llama_load_mode_LLAMA_LOAD_MODE_MMAP
        } else {
            hypura_sys::llama_load_mode_LLAMA_LOAD_MODE_NONE
        };

        let ptr = unsafe { hypura_sys::llama_model_load_from_file(c_path.as_ptr(), params) };
        anyhow::ensure!(!ptr.is_null(), "Failed to load model from {}", path.display());

        let vocab = unsafe { hypura_sys::llama_model_get_vocab(ptr) };
        anyhow::ensure!(!vocab.is_null(), "Failed to get vocab from model");

        Ok(Self { ptr, vocab })
    }

    /// Load a model with custom tensor buffer type overrides.
    /// `overrides` is a NULL-terminated array of pattern/buft pairs.
    pub fn load_with_overrides(
        path: &Path,
        n_gpu_layers: i32,
        use_mmap: bool,
        overrides: *const hypura_sys::llama_model_tensor_buft_override,
    ) -> anyhow::Result<Self> {
        let c_path = CString::new(
            path.to_str()
                .ok_or_else(|| anyhow::anyhow!("Invalid path encoding"))?,
        )?;

        let mut params = unsafe { hypura_sys::llama_model_default_params() };
        params.n_gpu_layers = n_gpu_layers;
        params.load_mode = if use_mmap {
            hypura_sys::llama_load_mode_LLAMA_LOAD_MODE_MMAP
        } else {
            hypura_sys::llama_load_mode_LLAMA_LOAD_MODE_NONE
        };
        params.tensor_buft_overrides = overrides;

        let ptr = unsafe { hypura_sys::llama_model_load_from_file(c_path.as_ptr(), params) };
        anyhow::ensure!(!ptr.is_null(), "Failed to load model from {}", path.display());

        let vocab = unsafe { hypura_sys::llama_model_get_vocab(ptr) };
        anyhow::ensure!(!vocab.is_null(), "Failed to get vocab from model");

        Ok(Self { ptr, vocab })
    }

    pub fn as_ptr(&self) -> *mut hypura_sys::llama_model {
        self.ptr
    }

    pub fn n_layers(&self) -> i32 {
        unsafe { hypura_sys::llama_model_n_layer(self.ptr) }
    }

    /// Sliding-window attention size (`0` if the model does not use SWA).
    pub fn n_swa(&self) -> i32 {
        unsafe { hypura_sys::llama_model_n_swa(self.ptr) }
    }

    /// Get the model's embedded chat template, if any.
    pub fn chat_template(&self) -> Option<String> {
        let ptr = unsafe { hypura_sys::llama_model_chat_template(self.ptr, ptr::null()) };
        if ptr.is_null() {
            None
        } else {
            Some(unsafe { CStr::from_ptr(ptr) }.to_string_lossy().to_string())
        }
    }

    /// Return the GGUF `general.architecture` string if present (e.g. `"inkling2_loop"`).
    pub fn architecture(&self) -> Option<String> {
        let key = std::ffi::CString::new("general.architecture").ok()?;
        let mut buf = [0u8; 128];
        let n = unsafe {
            hypura_sys::llama_model_meta_val_str(
                self.ptr,
                key.as_ptr(),
                buf.as_mut_ptr() as *mut std::os::raw::c_char,
                buf.len(),
            )
        };
        if n > 0 {
            let len = (n as usize).min(buf.len() - 1);
            Some(String::from_utf8_lossy(&buf[..len]).to_string())
        } else {
            None
        }
    }

    /// Raw vocab pointer for samplers that inspect vocabulary tokens (e.g. DRY).
    pub(crate) fn vocab_ptr(&self) -> *const hypura_sys::llama_vocab {
        self.vocab
    }

    /// Check if a token signals end of generation.
    pub fn is_eog(&self, token: i32) -> bool {
        unsafe { hypura_sys::llama_vocab_is_eog(self.vocab, token) }
    }

    /// Check if a token is a control / special token.
    pub fn is_control(&self, token: i32) -> bool {
        unsafe { hypura_sys::llama_vocab_is_control(self.vocab, token) }
    }

    /// Tokenize text into token IDs.
    ///
    /// `add_bos`: ask the tokenizer to add BOS/EOS as appropriate (controlled
    /// by `tokenizer.ggml.add_bos_token` in the GGUF metadata).
    /// `parse_special`: when true, special tokens like `<start_of_turn>` in the
    /// input text are matched against the vocab and tokenized as their special
    /// IDs. When false, they are tokenized as raw bytes (which produces
    /// gibberish when feeding chat-templated prompts to instruction models).
    pub fn tokenize(&self, text: &str, add_bos: bool, parse_special: bool) -> Vec<i32> {
        let c_text = CString::new(text).unwrap_or_default();
        let max = (text.len() as i32 + 32).max(64);
        let mut tokens = vec![0i32; max as usize];

        let n = unsafe {
            hypura_sys::llama_tokenize(
                self.vocab,
                c_text.as_ptr(),
                text.len() as i32,
                tokens.as_mut_ptr(),
                max,
                add_bos,
                parse_special,
            )
        };

        if n < 0 {
            // Buffer too small, retry
            tokens.resize((-n) as usize, 0);
            let n2 = unsafe {
                hypura_sys::llama_tokenize(
                    self.vocab,
                    c_text.as_ptr(),
                    text.len() as i32,
                    tokens.as_mut_ptr(),
                    -n,
                    add_bos,
                    parse_special,
                )
            };
            tokens.truncate(n2.max(0) as usize);
        } else {
            tokens.truncate(n as usize);
        }
        tokens
    }

    /// Convert a token ID to its raw UTF-8 byte piece without lossy replacement.
    ///
    /// BPE tokenizers frequently split 3–4 byte UTF-8 characters (emojis like `🥇`/`🌡️`,
    /// CJK, accented symbols) across multiple consecutive tokens. Feed these bytes through
    /// [`Utf8TokenDecoder`] when streaming tokens so split multi-byte characters reassemble
    /// cleanly instead of turning into `\u{FFFD}` (`` / `<?>`).
    pub fn token_to_bytes(&self, token: i32) -> Vec<u8> {
        let mut buf = vec![0u8; 128];
        let n = unsafe {
            hypura_sys::llama_token_to_piece(
                self.vocab,
                token,
                buf.as_mut_ptr() as *mut i8,
                buf.len() as i32,
                0,
                true,
            )
        };

        if n < 0 {
            buf.resize((-n) as usize, 0);
            let n2 = unsafe {
                hypura_sys::llama_token_to_piece(
                    self.vocab,
                    token,
                    buf.as_mut_ptr() as *mut i8,
                    buf.len() as i32,
                    0,
                    true,
                )
            };
            buf.truncate(n2.max(0) as usize);
        } else {
            buf.truncate(n as usize);
        }
        buf
    }

    /// Convert a token ID to its text piece (lossy on standalone incomplete UTF-8 fragments).
    pub fn token_to_piece(&self, token: i32) -> String {
        String::from_utf8_lossy(&self.token_to_bytes(token)).into_owned()
    }

    /// Apply a chat template to a series of `(role, content)` message tuples using llama.cpp's
    /// built-in template engine.
    ///
    /// If `custom_template` is `None`, uses the model's embedded template.
    /// `add_assistant_prompt` controls whether to append the assistant turn header (e.g. `<|im_start|>assistant\n`).
    pub fn apply_chat_template(
        &self,
        custom_template: Option<&str>,
        messages: &[(&str, &str)],
        add_assistant_prompt: bool,
    ) -> Option<String> {
        let custom_c = custom_template.and_then(|t| std::ffi::CString::new(t).ok());
        let tmpl_ptr = if let Some(ref c) = custom_c {
            c.as_ptr()
        } else {
            unsafe { hypura_sys::llama_model_chat_template(self.ptr, std::ptr::null()) }
        };

        if tmpl_ptr.is_null() {
            return None;
        }

        let mut role_cstrings = Vec::with_capacity(messages.len());
        let mut content_cstrings = Vec::with_capacity(messages.len());
        let mut chat_msgs = Vec::with_capacity(messages.len());

        for (role, content) in messages {
            let r = std::ffi::CString::new(*role).ok()?;
            let c = std::ffi::CString::new(*content).ok()?;
            chat_msgs.push(hypura_sys::llama_chat_message {
                role: r.as_ptr(),
                content: c.as_ptr(),
            });
            role_cstrings.push(r);
            content_cstrings.push(c);
        }

        // Measure formatted buffer size
        let needed_size = unsafe {
            hypura_sys::llama_chat_apply_template(
                tmpl_ptr,
                chat_msgs.as_ptr(),
                chat_msgs.len(),
                add_assistant_prompt,
                std::ptr::null_mut(),
                0,
            )
        };

        if needed_size < 0 {
            return None;
        }

        let mut buf = vec![0u8; (needed_size as usize) + 1];
        let res = unsafe {
            hypura_sys::llama_chat_apply_template(
                tmpl_ptr,
                chat_msgs.as_ptr(),
                chat_msgs.len(),
                add_assistant_prompt,
                buf.as_mut_ptr() as *mut i8,
                buf.len() as i32,
            )
        };

        if res < 0 {
            return None;
        }

        buf.truncate(res as usize);
        String::from_utf8(buf).ok()
    }
}

impl Drop for LlamaModel {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe { hypura_sys::llama_model_free(self.ptr) }
        }
    }
}

/// Streaming UTF-8 decoder that buffers incomplete multi-byte sequences across
/// consecutive BPE tokens (e.g. 4-byte emojis `🥇`, `🌡️`, `✅` split into 2–4 tokens)
/// so they reassemble into valid Unicode instead of turning into `\u{FFFD}` (``).
#[derive(Debug, Default, Clone)]
pub struct Utf8TokenDecoder {
    pending: Vec<u8>,
}

impl Utf8TokenDecoder {
    pub fn new() -> Self {
        Self {
            pending: Vec::with_capacity(16),
        }
    }

    /// Append raw token bytes and return all complete valid UTF-8 prefix text.
    /// Trailing incomplete multi-byte UTF-8 prefixes stay buffered until the next token.
    pub fn push_bytes(&mut self, bytes: &[u8]) -> String {
        if bytes.is_empty() && self.pending.is_empty() {
            return String::new();
        }
        self.pending.extend_from_slice(bytes);
        let mut out = String::new();

        while !self.pending.is_empty() {
            match std::str::from_utf8(&self.pending) {
                Ok(valid) => {
                    out.push_str(valid);
                    self.pending.clear();
                    break;
                }
                Err(e) => {
                    let valid_up_to = e.valid_up_to();
                    if valid_up_to > 0 {
                        if let Ok(valid) = std::str::from_utf8(&self.pending[..valid_up_to]) {
                            out.push_str(valid);
                        }
                        self.pending.drain(..valid_up_to);
                    }
                    match e.error_len() {
                        None => {
                            // Incomplete UTF-8 sequence at buffer tail — wait for next token.
                            break;
                        }
                        Some(invalid_len) => {
                            // Truly invalid byte sequence in the middle — emit replacement char and continue.
                            out.push('\u{FFFD}');
                            let drain_len = invalid_len.min(self.pending.len());
                            self.pending.drain(..drain_len);
                        }
                    }
                }
            }
        }
        out
    }

    /// Flush any leftover trailing incomplete bytes at end-of-stream.
    pub fn flush(&mut self) -> String {
        if self.pending.is_empty() {
            return String::new();
        }
        let s = String::from_utf8_lossy(&self.pending).into_owned();
        self.pending.clear();
        s
    }
}

/// Safe wrapper around `llama_context *`.
pub struct LlamaContext {
    ptr: *mut hypura_sys::llama_context,
}

impl LlamaContext {
    /// Create a new inference context from a loaded model.
    pub fn new(model: &LlamaModel, n_ctx: u32, n_batch: u32, n_threads: i32) -> anyhow::Result<Self> {
        Self::new_inner(model, n_ctx, n_batch, n_batch, n_threads, None, std::ptr::null_mut(), None, true)
    }

    /// Create a context with a cb_eval callback for layer tracking.
    /// `callback_data` must outlive the context.
    pub fn new_with_callback(
        model: &LlamaModel,
        n_ctx: u32,
        n_batch: u32,
        n_threads: i32,
        cb_eval: hypura_sys::ggml_backend_sched_eval_callback,
        callback_data: *mut std::ffi::c_void,
    ) -> anyhow::Result<Self> {
        Self::new_inner(model, n_ctx, n_batch, n_batch, n_threads, cb_eval, callback_data, None, false)
    }

    /// Create a context with callback and KV cache quantization.
    pub fn new_with_callback_and_kv(
        model: &LlamaModel,
        n_ctx: u32,
        n_batch: u32,
        n_threads: i32,
        cb_eval: hypura_sys::ggml_backend_sched_eval_callback,
        callback_data: *mut std::ffi::c_void,
        kv_quant: Option<crate::scheduler::types::KvQuantization>,
    ) -> anyhow::Result<Self> {
        Self::new_inner(
            model,
            n_ctx,
            n_batch,
            n_batch,
            n_threads,
            cb_eval,
            callback_data,
            kv_quant,
            cb_eval.is_none(),
        )
    }

    /// Create a context with explicit `n_ubatch` and `op_offload` control.
    /// Disabling `op_offload` and capping `n_ubatch` on partially GPU-offloaded models
    /// avoids hundreds of CPU<->Metal graph splits and prevents staging CPU weights into
    /// Metal command buffers under tight unified memory pressure.
    #[allow(clippy::too_many_arguments)]
    pub fn new_with_options(
        model: &LlamaModel,
        n_ctx: u32,
        n_batch: u32,
        n_ubatch: u32,
        n_threads: i32,
        cb_eval: hypura_sys::ggml_backend_sched_eval_callback,
        callback_data: *mut std::ffi::c_void,
        kv_quant: Option<crate::scheduler::types::KvQuantization>,
        op_offload: bool,
    ) -> anyhow::Result<Self> {
        Self::new_inner(
            model,
            n_ctx,
            n_batch,
            n_ubatch,
            n_threads,
            cb_eval,
            callback_data,
            kv_quant,
            op_offload,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn new_inner(
        model: &LlamaModel,
        n_ctx: u32,
        n_batch: u32,
        n_ubatch: u32,
        n_threads: i32,
        cb_eval: hypura_sys::ggml_backend_sched_eval_callback,
        callback_data: *mut std::ffi::c_void,
        kv_quant: Option<crate::scheduler::types::KvQuantization>,
        op_offload: bool,
    ) -> anyhow::Result<Self> {
        use crate::scheduler::types::KvQuantization;

        let mut params = unsafe { hypura_sys::llama_context_default_params() };
        params.n_ctx = n_ctx;
        params.n_batch = n_batch;
        params.n_ubatch = n_ubatch.min(n_batch).max(1);
        params.n_threads = n_threads;
        params.n_threads_batch = n_threads;
        params.offload_kqv = true;
        params.op_offload = op_offload;
        // Use compact sliding-window KV caches instead of full-size SWA buffers unless
        // explicitly overridden via `HYPURA_SWA_FULL=1`. On Gemma 4 26B at 48K-64K ctx,
        // this shrinks the 25 SWA layers' KV buffer from ~5.1 GiB down to ~200 MiB (~4.9 GiB
        // Metal VRAM saved on 24 GB Macs); Hypura already handles `n_swa > 0` prefix reuse
        // via exact-prefix Disk KV snapshots.
        params.swa_full = std::env::var("HYPURA_SWA_FULL")
            .map(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "yes"))
            .unwrap_or(false);

        let arch = model.architecture().unwrap_or_default();
        let is_inkling2 = arch.starts_with("inkling2");

        if let Some(kv) = kv_quant {
            let ggml_type = match kv {
                KvQuantization::F16 => hypura_sys::ggml_type_GGML_TYPE_F16,
                KvQuantization::Q8_0 => hypura_sys::ggml_type_GGML_TYPE_Q8_0,
                KvQuantization::Q4_0 => hypura_sys::ggml_type_GGML_TYPE_Q4_0,
            };
            params.type_k = ggml_type;
            params.type_v = ggml_type;
            // Explicitly enable Flash Attention when using quantized K/V (Q8_0 / Q4_0) so
            // Metal uses fused FA kernels and quantized V-cache instead of falling back to F16.
            if !matches!(kv, KvQuantization::F16) && !is_inkling2 {
                params.flash_attn_type = hypura_sys::llama_flash_attn_type_LLAMA_FLASH_ATTN_TYPE_ENABLED;
            }
            tracing::info!("KV cache quantization: {:?}", kv);
        }

        if cb_eval.is_some() {
            params.cb_eval = cb_eval;
            params.cb_eval_user_data = callback_data;
        }

        // Workaround for llama.cpp graph-reuse bug on inkling2_loop hybrid ISWA + recurrent graphs,
        // where reusing the reserved n_ubatch graph causes GGML_ASSERT(i1 >= 0 && i1 < ne1) in
        // ggml_compute_forward_set_rows on the first full-ubatch prefill.
        if is_inkling2 && std::env::var_os("LLAMA_GRAPH_REUSE_DISABLE").is_none() {
            tracing::info!("Disabling llama.cpp graph reuse for inkling2 architecture to prevent SET_ROWS crash");
            std::env::set_var("LLAMA_GRAPH_REUSE_DISABLE", "1");
        }

        let mut ptr = unsafe { hypura_sys::llama_init_from_model(model.as_ptr(), params) };
        // If explicit Flash Attention init failed for an unsupported head dim, retry with AUTO.
        if ptr.is_null()
            && params.flash_attn_type == hypura_sys::llama_flash_attn_type_LLAMA_FLASH_ATTN_TYPE_ENABLED
        {
            tracing::warn!("Flash Attention init failed for arch '{arch}'; retrying with AUTO");
            params.flash_attn_type = hypura_sys::llama_flash_attn_type_LLAMA_FLASH_ATTN_TYPE_AUTO;
            ptr = unsafe { hypura_sys::llama_init_from_model(model.as_ptr(), params) };
        }
        anyhow::ensure!(!ptr.is_null(), "Failed to create llama context");

        Ok(Self { ptr })
    }

    /// Decode a batch of tokens (prompt processing or single-token step).
    pub fn decode(&mut self, tokens: &[i32]) -> anyhow::Result<()> {
        let batch = unsafe {
            hypura_sys::llama_batch_get_one(tokens.as_ptr() as *mut i32, tokens.len() as i32)
        };
        let ret = unsafe { hypura_sys::llama_decode(self.ptr, batch) };
        match ret {
            0 => Ok(()),
            1 => anyhow::bail!("KV cache full — try reducing context or batch size"),
            _ => anyhow::bail!("llama_decode failed with code {ret}"),
        }
    }

    /// Decode a small batch starting at `start_pos`, requesting output logits for EVERY token
    /// (`logits[i] = 1`). Used for lossless prompt-lookup n-gram speculative verification.
    pub fn decode_with_all_logits(&mut self, tokens: &[i32], start_pos: i32) -> anyhow::Result<()> {
        if tokens.is_empty() {
            return Ok(());
        }
        let n = tokens.len() as i32;
        unsafe {
            let mut batch = hypura_sys::llama_batch_init(n, 0, 1);
            batch.n_tokens = n;
            for (i, &tok) in tokens.iter().enumerate() {
                *batch.token.add(i) = tok;
                *batch.pos.add(i) = start_pos + i as i32;
                *batch.n_seq_id.add(i) = 1;
                *(*batch.seq_id.add(i)) = 0;
                *batch.logits.add(i) = 1;
            }
            let ret = hypura_sys::llama_decode(self.ptr, batch);
            hypura_sys::llama_batch_free(batch);
            match ret {
                0 => Ok(()),
                1 => anyhow::bail!("KV cache full — try reducing context or batch size"),
                _ => anyhow::bail!("llama_decode (speculative batch) failed with code {ret}"),
            }
        }
    }

    /// Returns `true` if the underlying memory module supports partial KV cache removal/shifting
    /// (true for standard attention KV caches; false for hybrid recurrent/SSM models).
    pub fn can_shift_memory(&self) -> bool {
        let mem = unsafe { hypura_sys::llama_get_memory(self.ptr) };
        if mem.is_null() {
            return false;
        }
        unsafe { hypura_sys::llama_memory_can_shift(mem) }
    }

    /// Get performance counters.
    pub fn perf(&self) -> PerfData {
        let data = unsafe { hypura_sys::llama_perf_context(self.ptr) };
        PerfData {
            t_load_ms: data.t_load_ms,
            t_p_eval_ms: data.t_p_eval_ms,
            t_eval_ms: data.t_eval_ms,
            n_p_eval: data.n_p_eval,
            n_eval: data.n_eval,
        }
    }

    /// Save context/KV state to a disk file.
    pub fn save_state_to_file(&self, path: &std::path::Path) -> anyhow::Result<()> {
        let path_str = path
            .to_str()
            .ok_or_else(|| anyhow::anyhow!("Invalid unicode path"))?;
        let c_path = std::ffi::CString::new(path_str)?;

        let ok = unsafe { hypura_sys::llama_state_save_file(self.ptr, c_path.as_ptr(), std::ptr::null(), 0) };
        if !ok {
            anyhow::bail!("Failed to save llama context state to {}", path.display());
        }
        tracing::info!("Saved KV cache state to {}", path.display());
        Ok(())
    }

    /// Load context/KV state from a disk file.
    pub fn load_state_from_file(&mut self, path: &std::path::Path) -> anyhow::Result<()> {
        if !path.exists() {
            anyhow::bail!("State file {} does not exist", path.display());
        }
        let path_str = path
            .to_str()
            .ok_or_else(|| anyhow::anyhow!("Invalid unicode path"))?;
        let c_path = std::ffi::CString::new(path_str)?;

        let ok = unsafe { hypura_sys::llama_state_load_file(self.ptr, c_path.as_ptr(), std::ptr::null_mut(), 0, std::ptr::null_mut()) };
        if !ok {
            anyhow::bail!("Failed to load llama context state from {}", path.display());
        }
        tracing::info!("Loaded KV cache state from {}", path.display());
        Ok(())
    }

    /// Returns the total serialized size (in bytes) of this context's state.
    pub fn state_size(&self) -> usize {
        unsafe { hypura_sys::llama_state_get_size(self.ptr) }
    }

    /// Serializes the entire context state (KV cache and recurrent hidden states)
    /// into an in-memory buffer.
    pub fn save_state_to_memory(&self) -> anyhow::Result<Vec<u8>> {
        let size = self.state_size();
        if size == 0 {
            anyhow::bail!("Failed to determine context state size");
        }
        let mut buf = vec![0u8; size];
        let copied = unsafe {
            hypura_sys::llama_state_get_data(self.ptr, buf.as_mut_ptr(), size)
        };
        if copied == 0 {
            anyhow::bail!("Failed to copy context state to memory buffer");
        }
        buf.truncate(copied);
        Ok(buf)
    }

    /// Deserializes and restores context state (KV cache and recurrent hidden states)
    /// from an in-memory buffer.
    pub fn load_state_from_memory(&mut self, data: &[u8]) -> anyhow::Result<()> {
        let read = unsafe {
            hypura_sys::llama_state_set_data(self.ptr, data.as_ptr(), data.len())
        };
        if read == 0 {
            anyhow::bail!("Failed to restore context state from memory buffer");
        }
        Ok(())
    }

    /// Serializes sequence 0's KV/recurrent state into an in-memory buffer via
    /// `llama_state_seq_get_data`. Unlike full-context state, sequence state only stores
    /// active prefix cells (`0..n_tokens`) and can be restored into a newly grown context
    /// with a larger `n_ctx`.
    pub fn save_seq_state_to_memory(&self) -> anyhow::Result<Vec<u8>> {
        let size = unsafe { hypura_sys::llama_state_seq_get_size(self.ptr, 0) };
        if size == 0 {
            anyhow::bail!("llama_state_seq_get_size returned 0");
        }
        let mut buf = vec![0u8; size];
        let copied = unsafe {
            hypura_sys::llama_state_seq_get_data(self.ptr, buf.as_mut_ptr(), size, 0)
        };
        if copied == 0 {
            anyhow::bail!("llama_state_seq_get_data returned 0");
        }
        buf.truncate(copied);
        Ok(buf)
    }

    /// Restores sequence 0's KV/recurrent state from an in-memory buffer created by
    /// `save_seq_state_to_memory`, including across context growth (`n_ctx_new > n_ctx_old`).
    pub fn load_seq_state_from_memory(&mut self, data: &[u8]) -> anyhow::Result<()> {
        let read = unsafe {
            hypura_sys::llama_state_seq_set_data(self.ptr, data.as_ptr(), data.len(), 0)
        };
        if read == 0 {
            anyhow::bail!("llama_state_seq_set_data returned 0");
        }
        Ok(())
    }

    /// Persist sequence 0 KV/recurrent state and its token IDs directly to a disk file
    /// via `llama_state_seq_save_file`. Returns the number of bytes written.
    pub fn save_seq_state_file(&self, path: &Path, tokens: &[i32]) -> anyhow::Result<usize> {
        let c_path = CString::new(path.to_str().ok_or_else(|| anyhow::anyhow!("Invalid path"))?)?;
        let written = unsafe {
            hypura_sys::llama_state_seq_save_file(
                self.ptr,
                c_path.as_ptr(),
                0,
                tokens.as_ptr(),
                tokens.len(),
            )
        };
        if written == 0 {
            anyhow::bail!("llama_state_seq_save_file returned 0 bytes");
        }
        Ok(written)
    }

    /// Load sequence 0 KV/recurrent state from a disk file via `llama_state_seq_load_file`.
    /// Returns the restored token IDs.
    pub fn load_seq_state_file(&mut self, path: &Path, capacity: usize) -> anyhow::Result<Vec<i32>> {
        let c_path = CString::new(path.to_str().ok_or_else(|| anyhow::anyhow!("Invalid path"))?)?;
        let mut tokens_out = vec![0i32; capacity];
        let mut n_tokens_out: usize = 0;
        let read = unsafe {
            hypura_sys::llama_state_seq_load_file(
                self.ptr,
                c_path.as_ptr(),
                0,
                tokens_out.as_mut_ptr(),
                capacity,
                &mut n_tokens_out,
            )
        };
        if read == 0 {
            anyhow::bail!("llama_state_seq_load_file failed");
        }
        tokens_out.truncate(n_tokens_out);
        Ok(tokens_out)
    }

    pub fn as_ptr(&self) -> *mut hypura_sys::llama_context {
        self.ptr
    }

    /// Clear all KV / recurrent sequence metadata and buffers so decoding starts fresh from position 0.
    pub fn clear_memory(&mut self) {
        let mem = unsafe { hypura_sys::llama_get_memory(self.ptr) };
        if !mem.is_null() {
            unsafe { hypura_sys::llama_memory_clear(mem, true) };
        }
    }

    /// Trim sequence 0 KV memory to retain `[0, keep_len)` and remove `[keep_len, inf)`.
    ///
    /// Returns `keep_len` if the prefix remains valid (including SWA window & recurrent state
    /// checks), or `0` after clearing memory if partial sequence removal is unsupported or
    /// would invalidate the sliding-window cache.
    pub fn trim_kv_to_prefix(&mut self, keep_len: usize, n_swa: i32) -> usize {
        if keep_len == 0 {
            self.clear_memory();
            return 0;
        }

        let mem = unsafe { hypura_sys::llama_get_memory(self.ptr) };
        if mem.is_null() {
            return 0;
        }

        let pos_max = unsafe { hypura_sys::llama_memory_seq_pos_max(mem, 0) };
        let target_pos_max = (keep_len as i32) - 1;

        if pos_max < target_pos_max {
            self.clear_memory();
            return 0;
        }

        if pos_max > target_pos_max {
            let ok = unsafe { hypura_sys::llama_memory_seq_rm(mem, 0, keep_len as i32, -1) };
            if !ok {
                self.clear_memory();
                return 0;
            }
        }

        let new_min = unsafe { hypura_sys::llama_memory_seq_pos_min(mem, 0) };
        let new_max = unsafe { hypura_sys::llama_memory_seq_pos_max(mem, 0) };
        let swa_valid = n_swa <= 0 || new_min == 0 || new_min <= (keep_len as i32 - n_swa);

        if new_min < 0 || new_max != target_pos_max || !swa_valid {
            self.clear_memory();
            return 0;
        }

        keep_len
    }
}

impl Drop for LlamaContext {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe { hypura_sys::llama_free(self.ptr) }
        }
    }
}

/// Safe wrapper around a llama sampler chain.
pub struct LlamaSampler {
    ptr: *mut hypura_sys::llama_sampler,
}

impl LlamaSampler {
    /// Build a sampler chain from parameters (without vocab-aware DRY sampling).
    pub fn new(params: &SamplingParams) -> Self {
        Self::build(params, None)
    }

    /// Build a sampler chain from parameters, enabling vocab-aware DRY n-gram
    /// repetition penalties when `dry_multiplier > 0.0` (overridable via `HYPURA_DRY_MULTIPLIER`).
    pub fn new_with_model(params: &SamplingParams, model: &LlamaModel) -> Self {
        Self::build(params, Some(model.vocab_ptr()))
    }

    fn build(params: &SamplingParams, vocab: Option<*const hypura_sys::llama_vocab>) -> Self {
        let chain_params = hypura_sys::llama_sampler_chain_params { no_perf: false };
        let ptr = unsafe { hypura_sys::llama_sampler_chain_init(chain_params) };

        let effective_dry_multiplier = std::env::var("HYPURA_DRY_MULTIPLIER")
            .ok()
            .and_then(|v| v.parse::<f32>().ok())
            .unwrap_or(params.dry_multiplier);

        unsafe {
            if params.repeat_penalty != 1.0
                || params.frequency_penalty != 0.0
                || params.presence_penalty != 0.0
            {
                hypura_sys::llama_sampler_chain_add(
                    ptr,
                    hypura_sys::llama_sampler_init_penalties(
                        320_000,
                        params.repeat_last_n,
                        params.repeat_penalty,
                        params.frequency_penalty,
                        params.presence_penalty,
                    ),
                );
            }
            if let Some(vocab_ptr) = vocab {
                if !vocab_ptr.is_null()
                    && effective_dry_multiplier > 0.0
                    && params.dry_base >= 1.0
                    && params.dry_penalty_last_n > 0
                {
                    let mut breakers = [
                        c"\n".as_ptr(),
                        c":".as_ptr(),
                        c"\"".as_ptr(),
                        c"*".as_ptr(),
                    ];
                    hypura_sys::llama_sampler_chain_add(
                        ptr,
                        hypura_sys::llama_sampler_init_dry(
                            vocab_ptr,
                            effective_dry_multiplier,
                            params.dry_base,
                            params.dry_allowed_length,
                            params.dry_penalty_last_n,
                            breakers.as_mut_ptr(),
                            breakers.len(),
                        ),
                    );
                }
            }
            hypura_sys::llama_sampler_chain_add(ptr, hypura_sys::llama_sampler_init_top_k(params.top_k));
            hypura_sys::llama_sampler_chain_add(
                ptr,
                hypura_sys::llama_sampler_init_top_p(params.top_p, 1),
            );
            hypura_sys::llama_sampler_chain_add(
                ptr,
                hypura_sys::llama_sampler_init_min_p(params.min_p, 1),
            );
            hypura_sys::llama_sampler_chain_add(
                ptr,
                hypura_sys::llama_sampler_init_temp(params.temperature),
            );
            hypura_sys::llama_sampler_chain_add(
                ptr,
                hypura_sys::llama_sampler_init_dist(params.seed),
            );
        }

        Self { ptr }
    }

    /// Sample the next token. `idx = -1` means last token in context.
    pub fn sample(&mut self, ctx: &mut LlamaContext, idx: i32) -> i32 {
        let token = unsafe { hypura_sys::llama_sampler_sample(self.ptr, ctx.as_ptr(), idx) };
        unsafe {
            hypura_sys::llama_sampler_accept(self.ptr, token);
        }
        token
    }
}

impl Drop for LlamaSampler {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe { hypura_sys::llama_sampler_free(self.ptr) }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_backend_lifecycle() {
        let _backend = LlamaBackend::init();
        // Drop cleans up
    }

    #[test]
    fn test_sampling_params_default() {
        let p = SamplingParams::default();
        assert!(p.temperature > 0.0);
        assert!(p.top_k > 0);
        assert!(p.max_tokens > 0);
    }

    #[test]
    fn test_llama_chat_apply_template() {
        let _backend = LlamaBackend::init();
        let tmpl = std::ffi::CString::new("chatml").unwrap();
        let r1 = std::ffi::CString::new("user").unwrap();
        let c1 = std::ffi::CString::new("hello world").unwrap();
        let msgs = [hypura_sys::llama_chat_message {
            role: r1.as_ptr(),
            content: c1.as_ptr(),
        }];

        let len = unsafe {
            hypura_sys::llama_chat_apply_template(
                tmpl.as_ptr(),
                msgs.as_ptr(),
                msgs.len(),
                true,
                std::ptr::null_mut(),
                0,
            )
        };
        assert!(len > 0);
        let mut buf = vec![0u8; (len + 1) as usize];
        let res = unsafe {
            hypura_sys::llama_chat_apply_template(
                tmpl.as_ptr(),
                msgs.as_ptr(),
                msgs.len(),
                true,
                buf.as_mut_ptr() as *mut i8,
                buf.len() as i32,
            )
        };
        assert_eq!(res, len);
        buf.truncate(res as usize);
        let formatted = String::from_utf8(buf).unwrap();
        assert!(formatted.contains("<|im_start|>user\nhello world<|im_end|>"));
        assert!(formatted.contains("<|im_start|>assistant\n"));
    }

    #[test]
    fn test_utf8_token_decoder_reassembles_split_emojis_and_multibyte_chars() {
        let mut dec = Utf8TokenDecoder::new();

        // 4-byte emoji `🥇` (F0 9F A5 87) split across 3 BPE tokens
        let medal = "🥇".as_bytes();
        assert_eq!(medal.len(), 4);
        assert_eq!(dec.push_bytes(&medal[0..2]), "");
        assert_eq!(dec.push_bytes(&medal[2..3]), "");
        assert_eq!(dec.push_bytes(&medal[3..4]), "🥇");

        // Emoji with variation selector `🌡️` (U+1F321 + U+FE0F) split byte-by-byte
        let mut assembled = String::new();
        for &b in "Temp: 🌡️ 1,8 °C ✅".as_bytes() {
            assembled.push_str(&dec.push_bytes(&[b]));
        }
        assembled.push_str(&dec.flush());
        assert_eq!(assembled, "Temp: 🌡️ 1,8 °C ✅");
        assert!(!assembled.contains('\u{FFFD}'));

        // Truly invalid byte in middle emits U+FFFD but preserves following valid emoji
        let mut bad_then_good = vec![0xFF];
        bad_then_good.extend_from_slice("🚀".as_bytes());
        assert_eq!(dec.push_bytes(&bad_then_good), "\u{FFFD}🚀");
        assert_eq!(dec.flush(), "");
    }
}
