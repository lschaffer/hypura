use std::path::{Path, PathBuf};
use std::time::SystemTime;

/// Minimum prefix length (in tokens) worth persisting to disk.
pub const MIN_DISK_KV_TOKENS: usize = 256;

/// Default maximum disk budget for `~/.hypura/kv_cache/` (8 GiB).
const DEFAULT_MAX_CACHE_BYTES: u64 = 8 * (1 << 30);

/// A matching prefix checkpoint found on disk.
#[derive(Debug, Clone)]
pub struct DiskKvHit {
    pub kv_path: PathBuf,
    pub saved_tokens: Vec<i32>,
    pub common_len: usize,
}

/// Persistent disk-backed KV / sequence-state prefix cache (`~/.hypura/kv_cache/`).
///
/// Stores `llama_state_seq_save_file` snapshots alongside lightweight `.tok` token-ID
/// sidecars (<40 KB) so prefix matching runs in <0.1 ms without touching large `.kv` files.
/// Enables sub-second restoration of large 3K-16K agentic system+tools prompts across
/// server restarts, idle unloads, and model switches.
pub struct DiskKvCache {
    dir: PathBuf,
    max_bytes: u64,
}

impl DiskKvCache {
    pub fn new(dir: PathBuf, max_bytes: u64) -> Self {
        Self { dir, max_bytes }
    }

    pub fn is_enabled() -> bool {
        std::env::var_os("HYPURA_DISABLE_DISK_KV").is_none()
    }

    pub fn default_cache() -> Self {
        let dir = std::env::var_os("HYPURA_KV_CACHE_DIR")
            .map(PathBuf::from)
            .unwrap_or_else(|| {
                std::env::var_os("HOME")
                    .map(PathBuf::from)
                    .unwrap_or_else(|| PathBuf::from("."))
                    .join(".hypura")
                    .join("kv_cache")
            });
        let max_bytes = std::env::var("HYPURA_KV_CACHE_MAX_GB")
            .ok()
            .and_then(|s| s.parse::<u64>().ok())
            .filter(|&gb| gb > 0)
            .map(|gb| gb * (1 << 30))
            .unwrap_or(DEFAULT_MAX_CACHE_BYTES);
        Self { dir, max_bytes }
    }

    pub fn dir(&self) -> &Path {
        &self.dir
    }

    /// Return `(entry_count, total_bytes)` currently stored in the disk KV cache.
    pub fn stats(&self) -> (usize, u64) {
        let Ok(rd) = std::fs::read_dir(&self.dir) else {
            return (0, 0);
        };
        let mut count = 0usize;
        let mut bytes = 0u64;
        for entry in rd.flatten() {
            let path = entry.path();
            if path.extension().and_then(|e| e.to_str()) == Some("kv") {
                count += 1;
                if let Ok(meta) = entry.metadata() {
                    bytes += meta.len();
                }
            }
        }
        (count, bytes)
    }

    /// Sanitize model identifier into a safe filename prefix.
    fn sanitize_key(s: &str) -> String {
        let mut out: String = s
            .chars()
            .map(|c| {
                if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                    c
                } else {
                    '_'
                }
            })
            .collect();
        if out.len() > 64 {
            let hash = fnv1a_bytes(s.as_bytes());
            out.truncate(48);
            out.push_str(&format!("_{:016x}", hash));
        }
        out
    }

    /// Context-independent cache key prefix (`{model}_q{kv_quant}_`).
    /// `llama_state_seq_save_file` only stores cells `0..n_tokens` + recurrent state, so
    /// a saved prefix can be restored into any larger `n_ctx` as the conversation grows.
    fn key_prefix(model_key: &str, kv_quant: &str) -> String {
        format!(
            "{}_q{}_",
            Self::sanitize_key(model_key),
            Self::sanitize_key(kv_quant),
        )
    }

    /// Match both current (`{model}_q{kv_quant}_...`) and legacy (`{model}_c<ctx>_q{kv_quant}_...`)
    /// cache filenames so previously persisted snapshots remain reusable across upgrades.
    fn matches_key(fname: &str, model_key: &str, kv_quant: &str) -> bool {
        let model_part = Self::sanitize_key(model_key);
        let quant_part = format!("_q{}_", Self::sanitize_key(kv_quant));
        let Some(rest) = fname.strip_prefix(&model_part) else {
            return false;
        };
        if rest.starts_with(&quant_part) {
            return true;
        }
        // Legacy format: `_c<digits>_q{kv_quant}_...`
        if let Some(after_c) = rest.strip_prefix("_c") {
            let digits_end = after_c
                .bytes()
                .take_while(|b| b.is_ascii_digit())
                .count();
            if digits_end > 0 && after_c[digits_end..].starts_with(&quant_part) {
                return true;
            }
        }
        false
    }

    fn token_hash(tokens: &[i32]) -> u64 {
        let mut h: u64 = 0xcbf29ce484222325;
        for &tok in tokens {
            for b in tok.to_le_bytes() {
                h ^= b as u64;
                h = h.wrapping_mul(0x100000001b3);
            }
        }
        h
    }

    /// Find the longest matching cached prefix for `eval_tokens`.
    ///
    /// - When `exact_prefix_only` is `true` (hybrid recurrent/SWA models that cannot
    ///   partially trim KV memory), requires `saved_tokens` to be an exact strict prefix
    ///   of `eval_tokens` (`common_len == saved_tokens.len() < eval_tokens.len()`).
    /// - When `exact_prefix_only` is `false` (pure-attention models), any common prefix
    ///   of at least `MIN_DISK_KV_TOKENS` qualifies because trailing KV tokens can be trimmed.
    pub fn find_best_prefix(
        &self,
        model_key: &str,
        n_ctx: u32,
        kv_quant: &str,
        eval_tokens: &[i32],
        exact_prefix_only: bool,
    ) -> Option<DiskKvHit> {
        if eval_tokens.len() <= MIN_DISK_KV_TOKENS {
            return None;
        }
        let rd = std::fs::read_dir(&self.dir).ok()?;
        let max_reusable = eval_tokens.len().saturating_sub(1);

        let mut best: Option<DiskKvHit> = None;

        for entry in rd.flatten() {
            let path = entry.path();
            if path.extension().and_then(|e| e.to_str()) != Some("tok") {
                continue;
            }
            let Some(fname) = path.file_name().and_then(|n| n.to_str()) else {
                continue;
            };
            if !Self::matches_key(fname, model_key, kv_quant) {
                continue;
            }
            let kv_path = path.with_extension("kv");
            if !kv_path.exists() {
                continue;
            }
            let Ok(saved_tokens) = read_tokens_sidecar(&path) else {
                continue;
            };
            if saved_tokens.len() < MIN_DISK_KV_TOKENS || saved_tokens.len() >= n_ctx as usize {
                continue;
            }

            let raw_common = saved_tokens
                .iter()
                .zip(eval_tokens.iter())
                .take_while(|(a, b)| a == b)
                .count();
            let common_len = raw_common.min(max_reusable);

            if common_len < MIN_DISK_KV_TOKENS {
                continue;
            }
            if exact_prefix_only && common_len != saved_tokens.len() {
                continue;
            }

            let is_better = best
                .as_ref()
                .map_or(true, |b| common_len > b.common_len);
            if is_better {
                best = Some(DiskKvHit {
                    kv_path,
                    saved_tokens,
                    common_len,
                });
            }
        }

        best
    }

    /// Save a prefix state file atomically alongside its `.tok` sidecar, then enforce
    /// the LRU disk budget (`max_bytes`).
    pub fn save_prefix<F>(
        &self,
        model_key: &str,
        n_ctx: u32,
        kv_quant: &str,
        tokens: &[i32],
        write_kv_file: F,
    ) -> anyhow::Result<Option<PathBuf>>
    where
        F: FnOnce(&Path) -> anyhow::Result<usize>,
    {
        if tokens.len() < MIN_DISK_KV_TOKENS {
            return Ok(None);
        }
        std::fs::create_dir_all(&self.dir)?;

        let _ = n_ctx; // Cache keys are n_ctx-independent; restore checks saved_tokens.len() < n_ctx.
        let stem = format!(
            "{}{:016x}",
            Self::key_prefix(model_key, kv_quant),
            Self::token_hash(tokens),
        );
        let kv_path = self.dir.join(format!("{stem}.kv"));
        let tok_path = self.dir.join(format!("{stem}.tok"));

        // Already persisted with identical tokens
        if kv_path.exists() && tok_path.exists() {
            return Ok(Some(kv_path));
        }

        let kv_tmp = self.dir.join(format!("{stem}.kv.tmp"));
        let tok_tmp = self.dir.join(format!("{stem}.tok.tmp"));

        let written = match write_kv_file(&kv_tmp) {
            Ok(n) if n > 0 => n,
            Ok(_) => {
                let _ = std::fs::remove_file(&kv_tmp);
                return Ok(None);
            }
            Err(e) => {
                let _ = std::fs::remove_file(&kv_tmp);
                return Err(e);
            }
        };

        if let Err(e) = write_tokens_sidecar(&tok_tmp, tokens) {
            let _ = std::fs::remove_file(&kv_tmp);
            let _ = std::fs::remove_file(&tok_tmp);
            return Err(e);
        }

        std::fs::rename(&kv_tmp, &kv_path)?;
        std::fs::rename(&tok_tmp, &tok_path)?;

        tracing::info!(
            "Saved disk KV prefix cache: {} tokens ({:.1} MiB) -> {}",
            tokens.len(),
            written as f64 / (1024.0 * 1024.0),
            kv_path.display()
        );

        self.enforce_budget();
        Ok(Some(kv_path))
    }

    /// Evict oldest `.kv` / `.tok` pairs by modification time until total size <= `max_bytes`.
    fn enforce_budget(&self) {
        let Ok(rd) = std::fs::read_dir(&self.dir) else {
            return;
        };
        let mut entries: Vec<(PathBuf, u64, SystemTime)> = Vec::new();
        let mut total_bytes: u64 = 0;

        for entry in rd.flatten() {
            let path = entry.path();
            if path.extension().and_then(|e| e.to_str()) != Some("kv") {
                continue;
            }
            if let Ok(meta) = entry.metadata() {
                let len = meta.len();
                let mtime = meta.modified().unwrap_or(SystemTime::UNIX_EPOCH);
                total_bytes += len;
                entries.push((path, len, mtime));
            }
        }

        if total_bytes <= self.max_bytes {
            return;
        }

        entries.sort_by_key(|&(_, _, mtime)| mtime);
        for (kv_path, len, _) in entries {
            if total_bytes <= self.max_bytes {
                break;
            }
            let _ = std::fs::remove_file(&kv_path);
            let _ = std::fs::remove_file(kv_path.with_extension("tok"));
            total_bytes = total_bytes.saturating_sub(len);
        }
    }
}

fn fnv1a_bytes(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

fn write_tokens_sidecar(path: &Path, tokens: &[i32]) -> anyhow::Result<()> {
    let mut buf = Vec::with_capacity(4 + tokens.len() * 4);
    buf.extend_from_slice(&(tokens.len() as u32).to_le_bytes());
    for &tok in tokens {
        buf.extend_from_slice(&tok.to_le_bytes());
    }
    std::fs::write(path, buf)?;
    Ok(())
}

fn read_tokens_sidecar(path: &Path) -> anyhow::Result<Vec<i32>> {
    let data = std::fs::read(path)?;
    if data.len() < 4 {
        anyhow::bail!("Truncated token sidecar");
    }
    let count = u32::from_le_bytes(data[0..4].try_into()?) as usize;
    if data.len() != 4 + count * 4 {
        anyhow::bail!("Corrupted token sidecar length");
    }
    let mut out = Vec::with_capacity(count);
    for chunk in data[4..].chunks_exact(4) {
        out.push(i32::from_le_bytes(chunk.try_into()?));
    }
    Ok(out)
}

/// Detect the character offset of the end of the system/tools prefix block in a formatted
/// prompt so hybrid models can snapshot a reusable disk KV checkpoint right after the
/// system + tool definitions (before the per-request user message).
pub fn find_system_prefix_char_end(prompt: &str) -> Option<usize> {
    // ChatML (Qwen, Nemotron, default): `<|im_start|>system\n...<|im_end|>\n`
    if prompt.starts_with("<|im_start|>system") {
        if let Some(end) = prompt.find("<|im_end|>") {
            let after = end + "<|im_end|>".len();
            let with_nl = if prompt[after..].starts_with('\n') {
                after + 1
            } else {
                after
            };
            if with_nl < prompt.len() {
                return Some(with_nl);
            }
        }
    }
    // Mistral `[SYSTEM_PROMPT]...[/SYSTEM_PROMPT]` or `[AVAILABLE_TOOLS]...[/AVAILABLE_TOOLS]`
    if let Some(end) = prompt.find("[/AVAILABLE_TOOLS]") {
        let after = end + "[/AVAILABLE_TOOLS]".len();
        if after < prompt.len() {
            return Some(after);
        }
    }
    if let Some(end) = prompt.find("[/SYSTEM_PROMPT]") {
        let after = end + "[/SYSTEM_PROMPT]".len();
        if after < prompt.len() {
            return Some(after);
        }
    }
    // Inkling 2 `<|message_system|>...<|end_message|>`
    if prompt.starts_with("<|message_system|>") {
        if let Some(pos) = prompt.find("<|message_user|>") {
            if pos > 0 {
                return Some(pos);
            }
        }
    }
    // Gemma 4 `<|turn>system\n...<turn|>\n`
    if prompt.starts_with("<|turn>system") {
        if let Some(end) = prompt.find("<turn|>") {
            let after = end + "<turn|>".len();
            let with_nl = if prompt[after..].starts_with('\n') {
                after + 1
            } else {
                after
            };
            if with_nl < prompt.len() {
                return Some(with_nl);
            }
        }
    }
    // Muse Glimmer / Muse Spark Open `<|start|>system<|message|>...<|eot|>`
    if prompt.starts_with("<|start|>system<|message|>") {
        if let Some(end) = prompt.find("<|eot|>") {
            let after = end + "<|eot|>".len();
            if after < prompt.len() {
                return Some(after);
            }
        }
    }
    None
}

/// Detect the character offset immediately BEFORE the trailing assistant generation-prompt
/// suffix (e.g. `<|im_start|>assistant\n<think>\n`, `<|turn>model\n<|channel>thought\n`,
/// `<|start|>assistant`, `<|message_model|>`).
///
/// Persisting a multi-turn Disk KV snapshot at this boundary (just 2–5 tokens earlier than
/// the full prompt end) ensures Turn `N+1` hits Turn `N`'s snapshot even when the client
/// strips `<think>...</think>` or formats the historical assistant turn without `<think>\n`.
pub fn find_turn_prefix_char_end(prompt: &str) -> Option<usize> {
    const SUFFIXES: &[&str] = &[
        "<|im_start|>assistant\n<think>\n\n</think>\n\n",
        "<|im_start|>assistant\n<think>\n",
        "<|im_start|>assistant\n",
        "<|turn>model\n<|channel>thought\n<channel|>",
        "<|turn>model\n<|channel>thought\n",
        "<|turn>model\n",
        "<|start|>assistant",
        "<|message_model|>",
        "<start_of_turn>model\n",
        "<|start_of_role|>assistant<|end_of_role|>",
        "[THINK]\n",
    ];
    for suffix in SUFFIXES {
        if let Some(prefix) = prompt.strip_suffix(suffix) {
            if !prefix.is_empty() {
                return Some(prefix.len());
            }
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_disk_kv_save_find_and_evict() {
        let tmp = std::env::temp_dir().join(format!(
            "hypura_disk_kv_test_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&tmp);
        let cache = DiskKvCache::new(tmp.clone(), 1024);

        let sys_tokens: Vec<i32> = (0..300).collect();
        let saved = cache
            .save_prefix("Qwen4-35B-A3B", 16384, "Q8_0", &sys_tokens, |p| {
                std::fs::write(p, vec![42u8; 600])?;
                Ok(600)
            })
            .unwrap();
        assert!(saved.is_some());

        // Exact prefix match works across growing `n_ctx` (e.g. 16384 -> 65536)
        let mut query_tokens = sys_tokens.clone();
        query_tokens.extend_from_slice(&[900, 901, 902]);
        let hit = cache
            .find_best_prefix("Qwen4-35B-A3B", 65536, "Q8_0", &query_tokens, true)
            .expect("expected exact prefix hit across larger n_ctx");
        assert_eq!(hit.common_len, 300);

        // Snapshot larger than target context is safely skipped
        assert!(cache
            .find_best_prefix("Qwen4-35B-A3B", 300, "Q8_0", &query_tokens, true)
            .is_none());

        // Legacy `_c<ctx>_q<quant>_` filenames match cleanly
        assert!(DiskKvCache::matches_key(
            "Qwen4_35B_A3B_c49055_qSome_Q8_0__4723ec8620f796c8.tok",
            "Qwen4 35B A3B",
            "Some(Q8_0)",
        ));

        // Diverging suffix works for pure-attention (`exact_prefix_only = false`)
        let mut alt_query: Vec<i32> = (0..280).collect();
        alt_query.extend_from_slice(&[999, 998, 997]);
        assert!(cache
            .find_best_prefix("Qwen4-35B-A3B", 16384, "Q8_0", &alt_query, true)
            .is_none());
        let hit_partial = cache
            .find_best_prefix("Qwen4-35B-A3B", 16384, "Q8_0", &alt_query, false)
            .expect("expected partial prefix hit");
        assert_eq!(hit_partial.common_len, 280);

        // Saving a second 600-byte entry evicts the first under 1024-byte budget
        std::thread::sleep(std::time::Duration::from_millis(20));
        let sys2: Vec<i32> = (1000..1300).collect();
        cache
            .save_prefix("Qwen4-35B-A3B", 16384, "Q8_0", &sys2, |p| {
                std::fs::write(p, vec![7u8; 600])?;
                Ok(600)
            })
            .unwrap();
        let (count, bytes) = cache.stats();
        assert_eq!(count, 1);
        assert_eq!(bytes, 600);

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn test_find_system_prefix_char_end() {
        let p = "<|im_start|>system\n# Tools\n...<|im_end|>\n<|im_start|>user\nHi<|im_end|>";
        let idx = find_system_prefix_char_end(p).unwrap();
        assert_eq!(&p[..idx], "<|im_start|>system\n# Tools\n...<|im_end|>\n");

        let muse = "<|start|>system<|message|>Meta...<|eot|><|start|>user<|message|>Hi<|eot|><|start|>assistant";
        let midx = find_system_prefix_char_end(muse).unwrap();
        assert_eq!(&muse[..midx], "<|start|>system<|message|>Meta...<|eot|>");
    }

    #[test]
    fn test_find_turn_prefix_char_end() {
        let qwen = "<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think>\n";
        let qidx = find_turn_prefix_char_end(qwen).unwrap();
        assert_eq!(&qwen[..qidx], "<|im_start|>user\nHi<|im_end|>\n");

        let gemma = "<|turn>user\nHi<turn|>\n<|turn>model\n<|channel>thought\n";
        let gidx = find_turn_prefix_char_end(gemma).unwrap();
        assert_eq!(&gemma[..gidx], "<|turn>user\nHi<turn|>\n");

        let muse = "<|start|>user<|message|>Hi<|eot|><|start|>assistant";
        let midx = find_turn_prefix_char_end(muse).unwrap();
        assert_eq!(&muse[..midx], "<|start|>user<|message|>Hi<|eot|>");
    }
}
