use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use crate::compute::inference::{
    compute_gpu_budget, gpu_layers_from_placement, load_model, InferenceConfig, LoadedModel,
};
use crate::model::gguf::GgufFile;
use crate::profiler;
use crate::server::ollama_types::GgufInfo;
use crate::server::profiles::{ModelProfile, ModelProfileStore};
use crate::server::registry::{ModelRegistry, RegisteredModel};
use crate::scheduler::types::StorageTier;

pub struct ActiveModel {
    pub name: String,
    pub path: PathBuf,
    pub loaded: Arc<std::sync::Mutex<LoadedModel>>,
    pub gguf_info: GgufInfo,
    pub context_size: u32,
    pub last_used: Instant,
    pub entry: RegisteredModel,
    pub n_gpu_layers: i32,
    pub gpu_bytes: u64,
    pub ram_bytes: u64,
    pub nvme_bytes: u64,
    pub inference_mode: String,
}

pub struct ModelManager {
    pub registry: ModelRegistry,
    pub active_model: Option<ActiveModel>,
    pub default_context: u32,
    pub default_kv_quant: Option<crate::scheduler::types::KvQuantization>,
    pub profiles: ModelProfileStore,
    pub last_gen_tok_per_sec: f64,
    pub last_prefill_tok_per_sec: f64,
}

impl ModelManager {
    pub fn new(
        registry: ModelRegistry,
        default_context: u32,
        initial_model_path: Option<&str>,
        default_kv_quant: Option<crate::scheduler::types::KvQuantization>,
    ) -> anyhow::Result<Self> {
        let mut manager = Self {
            registry,
            active_model: None,
            default_context,
            default_kv_quant,
            profiles: ModelProfileStore::load(),
            last_gen_tok_per_sec: 0.0,
            last_prefill_tok_per_sec: 0.0,
        };

        if let Some(initial_name_or_path) = initial_model_path {
            manager.get_or_load(initial_name_or_path, Some(default_context))?;
        }

        Ok(manager)
    }

    /// Load or reuse an active model based on request model name and context size.
    /// If an active model is loaded but requested context exceeds its loaded capacity,
    /// dynamically reloads the model with adapted layer offloading to fit GPU memory.
    pub fn get_or_load(
        &mut self,
        requested_name: &str,
        requested_ctx: Option<u32>,
    ) -> anyhow::Result<(Arc<std::sync::Mutex<LoadedModel>>, String, GgufInfo)> {
        // 1. Check if an active model matches requested_name
        let active_match = self.active_model.as_ref().map(|active| {
            let a_lower = active.name.to_lowercase();
            let r_lower = requested_name.to_lowercase();
            a_lower == r_lower
                || requested_name.is_empty()
                || a_lower.starts_with(&r_lower)
                || r_lower.starts_with(&a_lower)
                || active.path == std::path::Path::new(requested_name)
        }).unwrap_or(false);

        if active_match {
            let active = self.active_model.as_mut().unwrap();
            let max_model_ctx = if active.entry.metadata.context_length > 0 {
                active.entry.metadata.context_length
            } else {
                131072
            };

            // Desired context: prefer explicit request, then model profile, then server default;
            // always clamp to the model's native maximum context length.
            let profile_ctx = self
                .profiles
                .resolve(&active.name)
                .and_then(|p| p.context_size);
            let needed_ctx = requested_ctx
                .or(profile_ctx)
                .unwrap_or(self.default_context)
                .min(max_model_ctx);

            // If current model context capacity already covers the needed context, reuse it directly
            if active.context_size >= needed_ctx {
                active.last_used = Instant::now();
                return Ok((
                    active.loaded.clone(),
                    active.name.clone(),
                    active.gguf_info.clone(),
                ));
            }

            // Otherwise, we need to adapt layer placement to the larger context!
            tracing::info!(
                "Adapting active model '{}' context capacity: current {} -> requested {} (recalculating GPU layer offload)",
                active.name,
                active.context_size,
                needed_ctx
            );
            let entry = active.entry.clone();
            return self.load_model_entry(&entry, needed_ctx);
        }

        // 2. Resolve model path from registry or direct path
        let resolved = if let Some(reg_model) = self.registry.resolve_model(requested_name) {
            reg_model.clone()
        } else if Path::new(requested_name).exists() {
            // Direct file path fallback
            let p = Path::new(requested_name);
            let file_size = std::fs::metadata(p).map(|m| m.len()).unwrap_or(0);
            let gguf = GgufFile::open(p)?;
            let metadata = crate::model::metadata::ModelMetadata::from_gguf(&gguf)?;
            RegisteredModel {
                name: p
                    .file_stem()
                    .map(|s| s.to_string_lossy().to_string())
                    .unwrap_or_else(|| "model".into()),
                path: p.to_path_buf(),
                source: "Direct".into(),
                size: file_size,
                metadata,
            }
        } else {
            anyhow::bail!(
                "Model '{}' not found. Run 'hypura list' to see available models.",
                requested_name
            );
        };

        let max_model_ctx = if resolved.metadata.context_length > 0 {
            resolved.metadata.context_length
        } else {
            131072
        };
        let profile_ctx = self
            .profiles
            .resolve(&resolved.name)
            .and_then(|p| p.context_size);
        let target_context = requested_ctx
            .or(profile_ctx)
            .unwrap_or(self.default_context)
            .min(max_model_ctx);

        // 3. Unload old model and load the requested model
        self.load_model_entry(&resolved, target_context)
    }

    /// Load a model from a RegisteredModel entry
    fn load_model_entry(
        &mut self,
        model_entry: &RegisteredModel,
        context_size: u32,
    ) -> anyhow::Result<(Arc<std::sync::Mutex<LoadedModel>>, String, GgufInfo)> {
        // Drop current model first to reclaim Metal GPU memory
        self.active_model = None;

        tracing::info!(
            "Loading model '{}' ({}) with context {}...",
            model_entry.name,
            model_entry.path.display(),
            context_size
        );

        let gguf = GgufFile::open(&model_entry.path)?;
        let hardware = match profiler::load_cached_profile()? {
            Some(p) if !profiler::is_profile_stale(&p) => p,
            _ => {
                let p = profiler::run_full_profile()?;
                let _ = profiler::save_profile(&p);
                p
            }
        };

        let profile_kv = self
            .profiles
            .resolve(&model_entry.name)
            .and_then(|p| p.parsed_kv_quant());
        let effective_kv_quant = profile_kv.or(self.default_kv_quant);

        let plan = crate::scheduler::placement::compute_placement_with_context_and_kv_quant(
            &gguf,
            &hardware,
            context_size,
            effective_kv_quant,
        )?;
        let gpu_budget = compute_gpu_budget(&hardware, &model_entry.metadata, context_size);
        let n_gpu_layers = gpu_layers_from_placement(&plan, &gguf, gpu_budget);

        let mut gpu_bytes = 0u64;
        let mut ram_bytes = 0u64;
        let mut nvme_bytes = 0u64;
        for t in &gguf.tensors {
            match plan.tier_assignments.get(&t.name) {
                Some(StorageTier::Gpu) => gpu_bytes += t.size_bytes,
                Some(StorageTier::Ram) => ram_bytes += t.size_bytes,
                Some(StorageTier::Nvme) => nvme_bytes += t.size_bytes,
                None => gpu_bytes += t.size_bytes,
            }
        }
        let inference_mode = format!("{:?}", plan.inference_mode);

        let config = InferenceConfig {
            n_ctx: context_size,
            ..InferenceConfig::default()
        };

        let mut loaded = load_model(&model_entry.path, &config, n_gpu_layers, &plan, &gguf)?;

        // Auto-discover & attach multimodal vision projector (`mmproj*.gguf`) if available
        let profile_mmproj = self
            .profiles
            .resolve(&model_entry.name)
            .and_then(|p| p.mmproj_path.as_deref());
        if let Some(mmproj_path) =
            crate::compute::vision::VisionContext::discover_mmproj(&model_entry.path, profile_mmproj)
        {
            match crate::compute::vision::VisionContext::load(
                &mmproj_path,
                &loaded.model,
                config.n_threads,
            ) {
                Ok(vctx) => {
                    loaded.vision = Some(vctx);
                }
                Err(e) => {
                    tracing::warn!(
                        "Could not initialize multimodal projector {}: {e}",
                        mmproj_path.display()
                    );
                }
            }
        }

        let gguf_info = model_entry.to_gguf_info();
        let loaded_arc = Arc::new(std::sync::Mutex::new(loaded));

        self.active_model = Some(ActiveModel {
            name: model_entry.name.clone(),
            path: model_entry.path.clone(),
            loaded: loaded_arc.clone(),
            gguf_info: gguf_info.clone(),
            context_size,
            last_used: Instant::now(),
            entry: model_entry.clone(),
            n_gpu_layers,
            gpu_bytes,
            ram_bytes,
            nvme_bytes,
            inference_mode,
        });

        tracing::info!(
            "Model '{}' loaded successfully ({} layers offloaded to GPU)",
            model_entry.name,
            n_gpu_layers
        );

        Ok((loaded_arc, model_entry.name.clone(), gguf_info))
    }

    /// Load a model directly by file path
    #[allow(dead_code)]
    fn load_model_by_path(
        &mut self,
        path: &Path,
        context_size: u32,
    ) -> anyhow::Result<(Arc<std::sync::Mutex<LoadedModel>>, String, GgufInfo)> {
        let file_size = std::fs::metadata(path).map(|m| m.len()).unwrap_or(0);
        let gguf = GgufFile::open(path)?;
        let metadata = crate::model::metadata::ModelMetadata::from_gguf(&gguf)?;
        let name = path
            .file_stem()
            .map(|s| s.to_string_lossy().to_string())
            .unwrap_or_else(|| "model".into());

        let entry = RegisteredModel {
            name,
            path: path.to_path_buf(),
            source: "Direct".into(),
            size: file_size,
            metadata,
        };

        self.load_model_entry(&entry, context_size)
    }

    /// Immediately unload the active model if no request is currently running.
    pub fn unload_active(&mut self) -> Result<bool, &'static str> {
        let Some(ref active) = self.active_model else {
            return Ok(false);
        };
        let is_busy = Arc::strong_count(&active.loaded) > 1 || active.loaded.try_lock().is_err();
        if is_busy {
            return Err("Model is currently busy serving a request");
        }
        tracing::info!("Unloading active model '{}' on user request", active.name);
        self.active_model = None;
        Ok(true)
    }

    pub fn profile_for(&self, model_name: &str) -> Option<ModelProfile> {
        self.profiles.resolve(model_name).cloned()
    }

    pub fn record_perf(&mut self, gen_tps: f64, prefill_tps: f64) {
        if gen_tps > 0.0 {
            self.last_gen_tok_per_sec = gen_tps;
        }
        if prefill_tps > 0.0 {
            self.last_prefill_tok_per_sec = prefill_tps;
        }
    }

    /// Check if the active model has been idle for longer than `idle_timeout` and unload it if so.
    /// Returns true if a model was unloaded.
    pub fn maybe_unload_idle(&mut self, idle_timeout: std::time::Duration) -> bool {
        if let Some(ref mut active) = self.active_model {
            // Ensure we never unload a model while a request is in flight:
            // 1. Arc::strong_count(&active.loaded) > 1 means an active route handler currently holds a reference.
            // 2. active.loaded.try_lock().is_err() means a thread is actively executing inference inside the lock.
            let is_busy = Arc::strong_count(&active.loaded) > 1 || active.loaded.try_lock().is_err();
            if is_busy {
                active.last_used = Instant::now();
                return false;
            }

            if active.last_used.elapsed() >= idle_timeout {
                tracing::info!(
                    "Active model '{}' has been idle for {:.1}s (timeout: {:.1}s); unloading to reclaim unified memory",
                    active.name,
                    active.last_used.elapsed().as_secs_f64(),
                    idle_timeout.as_secs_f64()
                );
                self.active_model = None;
                return true;
            }
        }
        false
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_maybe_unload_idle_timeout() {
        let registry = ModelRegistry::new(None, None);
        let mut manager = ModelManager {
            registry,
            active_model: None,
            default_context: 2048,
            default_kv_quant: None,
            profiles: ModelProfileStore::default(),
            last_gen_tok_per_sec: 0.0,
            last_prefill_tok_per_sec: 0.0,
        };

        // No model loaded -> returns false
        assert!(!manager.maybe_unload_idle(std::time::Duration::from_secs(60)));
    }
}
