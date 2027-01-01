use std::collections::HashMap;
use std::path::PathBuf;

use serde::{Deserialize, Serialize};

use crate::scheduler::types::KvQuantization;

/// Per-model configuration defaults persisted in `~/.hypura/profiles.json`.
#[derive(Debug, Clone, Serialize, Deserialize, Default, PartialEq)]
pub struct ModelProfile {
    /// Preferred context size (e.g. `16384`, `32768`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub context_size: Option<u32>,
    /// Preferred KV cache quantization (`"auto"`, `"f16"`, `"q8_0"`, `"q4_0"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kv_quant: Option<String>,
    /// Preferred reasoning effort (`"off"`, `"low"`, `"medium"`, `"high"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_effort: Option<String>,
    /// Optional explicit multimodal projector GGUF path (`mmproj-*.gguf`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mmproj_path: Option<String>,
    /// Optional per-model sampling defaults (overridden by explicit request parameters).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub temperature: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub top_p: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub top_k: Option<i32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_p: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub repeat_penalty: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub presence_penalty: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub frequency_penalty: Option<f32>,
}

impl ModelProfile {
    pub fn parsed_kv_quant(&self) -> Option<KvQuantization> {
        match self.kv_quant.as_deref().map(|s| s.to_ascii_lowercase()).as_deref() {
            Some("f16") => Some(KvQuantization::F16),
            Some("q8_0") | Some("q8") => Some(KvQuantization::Q8_0),
            Some("q4_0") | Some("q4") => Some(KvQuantization::Q4_0),
            _ => None,
        }
    }

    pub fn apply_sampling_defaults(&self, sampling: &mut crate::compute::ffi::SamplingParams) {
        if let Some(t) = self.temperature {
            sampling.temperature = t;
        }
        if let Some(p) = self.top_p {
            sampling.top_p = p;
        }
        if let Some(k) = self.top_k {
            sampling.top_k = k;
        }
        if let Some(m) = self.min_p {
            sampling.min_p = m;
        }
        if let Some(r) = self.repeat_penalty {
            sampling.repeat_penalty = r;
        }
        if let Some(pp) = self.presence_penalty {
            sampling.presence_penalty = pp;
        }
        if let Some(fp) = self.frequency_penalty {
            sampling.frequency_penalty = fp;
        }
    }

    pub fn is_empty(&self) -> bool {
        self.context_size.is_none()
            && self.kv_quant.as_deref().map_or(true, |s| s.is_empty() || s.eq_ignore_ascii_case("auto"))
            && self.reasoning_effort.as_deref().map_or(true, |s| s.is_empty() || s.eq_ignore_ascii_case("default"))
            && self.mmproj_path.as_deref().map_or(true, |s| s.is_empty())
            && self.temperature.is_none()
            && self.top_p.is_none()
            && self.top_k.is_none()
            && self.min_p.is_none()
            && self.repeat_penalty.is_none()
            && self.presence_penalty.is_none()
            && self.frequency_penalty.is_none()
    }
}

/// Manages per-model profiles on disk at `~/.hypura/profiles.json`.
#[derive(Debug, Clone, Default)]
pub struct ModelProfileStore {
    path: PathBuf,
    profiles: HashMap<String, ModelProfile>,
}

impl ModelProfileStore {
    pub fn default_path() -> PathBuf {
        std::env::var_os("HYPURA_PROFILES_PATH")
            .map(PathBuf::from)
            .unwrap_or_else(|| {
                std::env::var_os("HOME")
                    .map(PathBuf::from)
                    .unwrap_or_else(|| PathBuf::from("."))
                    .join(".hypura")
                    .join("profiles.json")
            })
    }

    pub fn load() -> Self {
        Self::load_from(Self::default_path())
    }

    pub fn load_from(path: PathBuf) -> Self {
        let profiles = std::fs::read_to_string(&path)
            .ok()
            .and_then(|s| serde_json::from_str::<HashMap<String, ModelProfile>>(&s).ok())
            .unwrap_or_default();
        Self { path, profiles }
    }

    pub fn save(&self) -> anyhow::Result<()> {
        if let Some(parent) = self.path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let json = serde_json::to_string_pretty(&self.profiles)?;
        std::fs::write(&self.path, json)?;
        Ok(())
    }

    pub fn all(&self) -> &HashMap<String, ModelProfile> {
        &self.profiles
    }

    /// Look up a profile by exact model name, case-insensitive match, or prefix match.
    pub fn resolve(&self, model_name: &str) -> Option<&ModelProfile> {
        if let Some(p) = self.profiles.get(model_name) {
            return Some(p);
        }
        let needle = model_name.to_ascii_lowercase();
        for (k, v) in &self.profiles {
            let kl = k.to_ascii_lowercase();
            if kl == needle || needle.starts_with(&kl) || kl.starts_with(&needle) {
                return Some(v);
            }
        }
        None
    }

    pub fn upsert(&mut self, model_name: String, profile: ModelProfile) -> anyhow::Result<()> {
        if profile.is_empty() {
            self.profiles.remove(&model_name);
        } else {
            self.profiles.insert(model_name, profile);
        }
        self.save()
    }

    pub fn remove(&mut self, model_name: &str) -> anyhow::Result<bool> {
        let removed = self.profiles.remove(model_name).is_some();
        if removed {
            self.save()?;
        }
        Ok(removed)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_profile_store_roundtrip_and_resolve() {
        let tmp = std::env::temp_dir().join(format!(
            "hypura_profiles_test_{}.json",
            std::process::id()
        ));
        let _ = std::fs::remove_file(&tmp);

        let mut store = ModelProfileStore::load_from(tmp.clone());
        store
            .upsert(
                "qwen4-35b-a3b-q4_k_m".into(),
                ModelProfile {
                    context_size: Some(16384),
                    kv_quant: Some("q8_0".into()),
                    reasoning_effort: Some("low".into()),
                    temperature: Some(0.6),
                    presence_penalty: Some(0.4),
                    ..Default::default()
                },
            )
            .unwrap();

        let reloaded = ModelProfileStore::load_from(tmp.clone());
        let p = reloaded.resolve("Qwen4-35B-A3B-Q4_K_M").expect("expected profile");
        assert_eq!(p.context_size, Some(16384));
        assert_eq!(p.parsed_kv_quant(), Some(KvQuantization::Q8_0));
        assert_eq!(p.reasoning_effort.as_deref(), Some("low"));
        let mut sampling = crate::compute::ffi::SamplingParams::default();
        assert_eq!(sampling.repeat_penalty, 1.0);
        p.apply_sampling_defaults(&mut sampling);
        assert_eq!(sampling.temperature, 0.6);
        assert_eq!(sampling.presence_penalty, 0.4);

        let _ = std::fs::remove_file(&tmp);
    }
}
