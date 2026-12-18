use std::ffi::{CStr, CString};
use std::path::{Path, PathBuf};

use crate::compute::ffi::{LlamaContext, LlamaModel};

/// Safe Rust wrapper around `llama.cpp`'s `libmtmd` multimodal vision projector context.
pub struct VisionContext {
    ptr: *mut hypura_sys::mtmd_context,
    mmproj_path: PathBuf,
}

unsafe impl Send for VisionContext {}

impl VisionContext {
    /// Discover a matching `mmproj*.gguf` projector file for `model_path`.
    /// Checks an explicit profile override first, then scans the model's parent directory.
    pub fn discover_mmproj(model_path: &Path, profile_override: Option<&str>) -> Option<PathBuf> {
        if let Some(p) = profile_override.map(str::trim).filter(|s| !s.is_empty()) {
            let expanded = if let Some(rest) = p.strip_prefix("~/") {
                std::env::var_os("HOME")
                    .map(PathBuf::from)
                    .unwrap_or_else(|| PathBuf::from("."))
                    .join(rest)
            } else {
                PathBuf::from(p)
            };
            if expanded.exists() {
                return Some(expanded);
            }
        }

        let parent = model_path.parent()?;
        let model_stem = model_path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        let model_prefix: String = model_stem
            .split(['-', '_', '.'])
            .take(2)
            .collect::<Vec<_>>()
            .join("-");

        let rd = std::fs::read_dir(parent).ok()?;
        let mut candidates: Vec<PathBuf> = Vec::new();
        for entry in rd.flatten() {
            let p = entry.path();
            if p == model_path || !p.is_file() {
                continue;
            }
            let Some(fname) = p.file_name().and_then(|n| n.to_str()) else {
                continue;
            };
            let fl = fname.to_ascii_lowercase();
            if fl.ends_with(".gguf") && (fl.contains("mmproj") || fl.contains("vision-proj")) {
                candidates.push(p);
            }
        }

        if candidates.is_empty() {
            return None;
        }
        // Prefer an mmproj whose name shares the model's prefix (e.g. `gemma4-mmproj.gguf`)
        candidates.sort_by_key(|p| {
            let fl = p
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or("")
                .to_ascii_lowercase();
            let shares_prefix = !model_prefix.is_empty() && fl.contains(&model_prefix);
            (!shares_prefix, fl)
        });
        candidates.into_iter().next()
    }

    /// Initialize an `mtmd_context` from an `mmproj*.gguf` file bound to `model`.
    pub fn load(mmproj_path: &Path, model: &LlamaModel, n_threads: i32) -> anyhow::Result<Self> {
        let c_path = CString::new(
            mmproj_path
                .to_str()
                .ok_or_else(|| anyhow::anyhow!("Invalid mmproj path"))?,
        )?;
        let mut params = unsafe { hypura_sys::mtmd_context_params_default() };
        params.use_gpu = true;
        params.print_timings = false;
        params.n_threads = n_threads.max(1);

        let ptr = unsafe { hypura_sys::mtmd_init_from_file(c_path.as_ptr(), model.as_ptr(), params) };
        if ptr.is_null() {
            anyhow::bail!(
                "Failed to load multimodal projector from {}",
                mmproj_path.display()
            );
        }
        let supports_vision = unsafe { hypura_sys::mtmd_support_vision(ptr) };
        tracing::info!(
            "Loaded multimodal projector {} (vision={})",
            mmproj_path.display(),
            supports_vision
        );
        Ok(Self {
            ptr,
            mmproj_path: mmproj_path.to_path_buf(),
        })
    }

    pub fn mmproj_path(&self) -> &Path {
        &self.mmproj_path
    }

    /// Default media marker string expected by `mtmd_tokenize` (typically `"<__media__>"`).
    pub fn default_marker() -> &'static str {
        let ptr = unsafe { hypura_sys::mtmd_default_marker() };
        if ptr.is_null() {
            "<__media__>"
        } else {
            unsafe { CStr::from_ptr(ptr) }
                .to_str()
                .unwrap_or("<__media__>")
        }
    }

    /// Tokenize `prompt` (containing `<__media__>` markers) alongside raw encoded image
    /// buffers (PNG/JPEG/GIF/BMP/TGA/PNM) and evaluate all text + image embeddings into `ctx`.
    /// Returns the resulting KV cache position (`new_n_past`).
    pub fn eval_multimodal_prompt(
        &mut self,
        ctx: &mut LlamaContext,
        prompt: &str,
        image_buffers: &[Vec<u8>],
        n_batch: i32,
    ) -> anyhow::Result<i32> {
        anyhow::ensure!(!image_buffers.is_empty(), "No image buffers supplied");

        let init_opt = unsafe { hypura_sys::mtmd_helper_init_opt_default() };
        let mut bitmaps: Vec<*mut hypura_sys::mtmd_bitmap> = Vec::with_capacity(image_buffers.len());
        for (idx, buf) in image_buffers.iter().enumerate() {
            let wrapper = unsafe {
                hypura_sys::mtmd_helper_bitmap_init_from_buf(
                    self.ptr,
                    buf.as_ptr(),
                    buf.len(),
                    false,
                    init_opt,
                )
            };
            if wrapper.bitmap.is_null() {
                for b in bitmaps {
                    unsafe { hypura_sys::mtmd_bitmap_free(b) };
                }
                anyhow::bail!("Failed to decode image #{} ({} bytes)", idx + 1, buf.len());
            }
            bitmaps.push(wrapper.bitmap);
        }

        let const_bitmaps: Vec<*const hypura_sys::mtmd_bitmap> =
            bitmaps.iter().map(|&b| b as *const _).collect();

        let c_prompt = CString::new(prompt)?;
        let input_text = hypura_sys::mtmd_input_text {
            text: c_prompt.as_ptr(),
            text_len: prompt.len(),
            add_special: true,
            parse_special: true,
        };

        let chunks = unsafe { hypura_sys::mtmd_input_chunks_init() };
        if chunks.is_null() {
            for b in bitmaps {
                unsafe { hypura_sys::mtmd_bitmap_free(b) };
            }
            anyhow::bail!("Failed to allocate mtmd_input_chunks");
        }

        let tok_rc = unsafe {
            hypura_sys::mtmd_tokenize(
                self.ptr,
                chunks,
                &input_text,
                const_bitmaps.as_ptr(),
                const_bitmaps.len(),
            )
        };
        if tok_rc != 0 {
            unsafe {
                hypura_sys::mtmd_input_chunks_free(chunks);
                for b in bitmaps {
                    hypura_sys::mtmd_bitmap_free(b);
                }
            }
            anyhow::bail!("mtmd_tokenize failed with status {tok_rc}");
        }

        let mut new_n_past: hypura_sys::llama_pos = 0;
        let eval_rc = unsafe {
            hypura_sys::mtmd_helper_eval_chunks(
                self.ptr,
                ctx.as_ptr(),
                chunks,
                0,
                0,
                n_batch.max(1),
                true,
                &mut new_n_past,
            )
        };

        unsafe {
            hypura_sys::mtmd_input_chunks_free(chunks);
            for b in bitmaps {
                hypura_sys::mtmd_bitmap_free(b);
            }
        }

        if eval_rc != 0 {
            anyhow::bail!("mtmd_helper_eval_chunks failed with status {eval_rc}");
        }

        Ok(new_n_past)
    }
}

impl Drop for VisionContext {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe { hypura_sys::mtmd_free(self.ptr) };
        }
    }
}

/// Decode an OpenAI `image_url` string into raw image bytes.
/// Supports `data:image/...;base64,<payload>`, `file:///path/to/image`, and local file paths.
pub fn decode_image_url(url: &str) -> anyhow::Result<Vec<u8>> {
    let trimmed = url.trim();
    if let Some(rest) = trimmed.strip_prefix("data:") {
        let Some((_meta, payload)) = rest.split_once(";base64,") else {
            anyhow::bail!("Unsupported data URI (expected ';base64,' encoding)");
        };
        return decode_base64(payload);
    }
    if let Some(path) = trimmed.strip_prefix("file://") {
        return Ok(std::fs::read(path)?);
    }
    if Path::new(trimmed).exists() {
        return Ok(std::fs::read(trimmed)?);
    }
    anyhow::bail!(
        "Unsupported image_url '{}': pass a 'data:image/...;base64,...' URI or local file path",
        trimmed.chars().take(64).collect::<String>()
    )
}

/// Minimal, zero-dependency RFC 4648 standard base64 decoder (ignores ASCII whitespace).
pub fn decode_base64(input: &str) -> anyhow::Result<Vec<u8>> {
    let mut out = Vec::with_capacity(input.len() * 3 / 4);
    let mut buf: u32 = 0;
    let mut bits: u8 = 0;

    for b in input.bytes() {
        if b.is_ascii_whitespace() {
            continue;
        }
        if b == b'=' {
            break;
        }
        let val = match b {
            b'A'..=b'Z' => b - b'A',
            b'a'..=b'z' => b - b'a' + 26,
            b'0'..=b'9' => b - b'0' + 52,
            b'+' | b'-' => 62,
            b'/' | b'_' => 63,
            _ => anyhow::bail!("Invalid base64 byte: 0x{:02x}", b),
        };
        buf = (buf << 6) | (val as u32);
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push(((buf >> bits) & 0xFF) as u8);
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_decode_base64_and_data_uri() {
        assert_eq!(decode_base64("SGVsbG8=").unwrap(), b"Hello");
        assert_eq!(
            decode_image_url("data:image/png;base64,iVBORw0K").unwrap(),
            vec![0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A]
        );
    }

    #[test]
    fn test_discover_mmproj() {
        let tmp = std::env::temp_dir().join(format!("hypura_vision_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();
        let model = tmp.join("gemma4-26b-q4.gguf");
        let mmproj = tmp.join("gemma4-mmproj-f16.gguf");
        std::fs::write(&model, b"").unwrap();
        std::fs::write(&mmproj, b"").unwrap();

        let found = VisionContext::discover_mmproj(&model, None).expect("expected mmproj");
        assert_eq!(found, mmproj);

        let _ = std::fs::remove_dir_all(&tmp);
    }
}
