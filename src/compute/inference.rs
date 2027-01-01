use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use serde::{Deserialize, Serialize};
use tokio::sync::mpsc;

use crate::cache::disk_kv::{
    find_system_prefix_char_end, find_turn_prefix_char_end, DiskKvCache, MIN_DISK_KV_TOKENS,
};
use crate::compute::ffi::*;
use crate::compute::nvme_backend::{
    build_override_patterns, eval_callback, HypuraBuftController, LayerStatus, PrefetchState,
};
use crate::model::gguf::GgufFile;
use crate::model::metadata::ModelMetadata;
use crate::model::tensor_role::TensorRole;
use crate::profiler::types::HardwareProfile;
use crate::scheduler::types::*;
use crate::telemetry::metrics::{TelemetryEmitter, TelemetryEvent};

/// A token emitted during generation.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GeneratedToken {
    pub text: String,
    pub token_id: i32,
    pub tok_per_sec: f64,
    pub is_eog: bool,
}

/// Real-time prompt prefill progress emitted during long prompt evaluations so
/// streaming clients and the Dashboard UI can display progress instead of silence.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PrefillProgress {
    pub phase: String,
    pub processed_tokens: usize,
    pub total_tokens: usize,
    pub reused_tokens: usize,
    pub percent: f64,
    pub tok_per_sec: f64,
    pub elapsed_secs: f64,
    pub eta_secs: f64,
}

/// Configuration for an inference session.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct InferenceConfig {
    pub n_ctx: u32,
    pub n_batch: u32,
    pub n_threads: i32,
    pub sampling: SamplingParams,
}

impl Default for InferenceConfig {
    fn default() -> Self {
        Self {
            n_ctx: 4096,
            n_batch: 512,
            n_threads: num_performance_cores(),
            sampling: SamplingParams::default(),
        }
    }
}

/// Result returned after generation completes.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GenerationResult {
    pub text: String,
    pub tokens_generated: u32,
    pub prompt_tokens: u32,
    pub tok_per_sec_avg: f64,
    pub prompt_eval_ms: f64,
    pub perf: PerfData,
}

/// In-memory serialized state checkpoint of a completed prompt prefill or turn boundary.
#[derive(Clone)]
struct StateCheckpoint {
    tokens: Vec<i32>,
    state_bytes: Arc<Vec<u8>>,
}

/// Persistent inference context & token history cached across HTTP requests for prefix KV reuse.
struct CachedSession {
    ctx: LlamaContext,
    n_ctx: u32,
    tokens: Vec<i32>,
    checkpoints: Vec<StateCheckpoint>,
}

/// A loaded model that can serve multiple generation requests.
///
/// Holds the llama.cpp backend, model, persistent KV session, and NVMe scheduling state.
/// Note: `cached_session` is declared first so `LlamaContext` drops before `LlamaModel`.
pub struct LoadedModel {
    cached_session: Option<CachedSession>,
    pub _backend: LlamaBackend,
    pub model: LlamaModel,
    pub config: InferenceConfig,
    pub n_gpu_layers: i32,
    pub all_layers_on_gpu: bool,
    pub model_name: String,
    pub kv_quantization: Option<crate::scheduler::types::KvQuantization>,
    // NVMe scheduling state (None when all tensors fit in GPU+RAM)
    _controller: Option<Box<HypuraBuftController>>,
    pub prefetch_state: Option<Arc<PrefetchState>>,
    _keep_resident: bool,
    /// Optional multimodal vision projector (`libmtmd` / `mmproj*.gguf`).
    pub vision: Option<crate::compute::vision::VisionContext>,
}

/// Strategy for loading a non-NVMe model onto Metal + CPU without over-wiring unified memory.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PartialOffloadStrategy {
    /// Standard zero-copy mmap without overrides.
    StandardMmap { all_layers_on_gpu: bool },
    /// Keep zero-copy mmap enabled, overriding only the non-contiguous output-head tensor(s)
    /// (e.g. tied `token_embd.weight` at file offset 0) onto the CPU buffer type while keeping
    /// any output-head tensors contiguous with the GPU layers (e.g. `output_norm.weight` or
    /// `output.weight` at the end of the file) on Metal GPU.
    MmapWithCpuOutputOverride { override_regex: String },
    /// Disable mmap (`use_mmap = false`) when GPU-assigned tensors are interleaved with
    /// >512 MiB of CPU tensors inside the GGUF file, forcing Metal to allocate exact GPU bytes.
    NoMmapExactAlloc,
}

fn escape_regex_literal(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 4);
    for c in s.chars() {
        if matches!(c, '.' | '+' | '*' | '?' | '^' | '$' | '(' | ')' | '[' | ']' | '{' | '}' | '|' | '\\') {
            out.push('\\');
        }
        out.push(c);
    }
    out
}

/// Inspect GGUF tensor file offsets to prevent `llama.cpp`'s `get_mapping_range` from
/// wiring the entire GGUF file into a Metal `MTLResidencySet` during partial GPU offload.
pub fn select_partial_offload_strategy(
    gguf: &GgufFile,
    n_gpu_layers: i32,
) -> PartialOffloadStrategy {
    select_partial_offload_strategy_with_plan(gguf, n_gpu_layers, None)
}

pub fn select_partial_offload_strategy_with_plan(
    gguf: &GgufFile,
    n_gpu_layers: i32,
    plan: Option<&PlacementPlan>,
) -> PartialOffloadStrategy {
    let max_layer = match gguf.tensors.iter().filter_map(|t| t.layer_index).max() {
        Some(m) => m,
        None => {
            return PartialOffloadStrategy::StandardMmap {
                all_layers_on_gpu: n_gpu_layers > 0,
            }
        }
    };

    let num_layers = (max_layer + 1) as i32;
    let total_offloadable = num_layers + 1; // repeating layers + output layer

    if n_gpu_layers <= 0 || gguf.is_split() {
        return PartialOffloadStrategy::StandardMmap {
            all_layers_on_gpu: false,
        };
    }

    let has_ram_spill = plan.map_or(false, |p| {
        p.tier_assignments
            .values()
            .any(|t| *t != StorageTier::Gpu)
    });

    if n_gpu_layers >= total_offloadable && !has_ram_spill {
        return PartialOffloadStrategy::StandardMmap {
            all_layers_on_gpu: true,
        };
    }

    // Partial GPU offload: llama.cpp assigns layers [i_gpu_start .. num_layers-1] + output to GPU.
    let i_gpu_start = (num_layers + 1 - n_gpu_layers).max(0) as u32;
    let mut rep_bytes: u64 = 0;
    let mut rep_min = u64::MAX;
    let mut rep_max = 0u64;

    for t in &gguf.tensors {
        if let Some(l) = t.layer_index {
            if l >= i_gpu_start {
                rep_bytes += t.size_bytes;
                rep_min = rep_min.min(t.offset);
                rep_max = rep_max.max(t.offset.saturating_add(t.size_bytes));
            }
        }
    }

    if rep_bytes == 0 || rep_min >= rep_max {
        return PartialOffloadStrategy::StandardMmap {
            all_layers_on_gpu: false,
        };
    }

    const MAX_MMAP_SLACK_BYTES: u64 = 512 * 1024 * 1024; // 512 MiB
    let span_without_output = rep_max.saturating_sub(rep_min);
    if span_without_output > rep_bytes.saturating_add(MAX_MMAP_SLACK_BYTES) {
        tracing::info!(
            "Partial GPU offload ({}/{} layers): GGUF GPU tensors span {:.2} GiB for {:.2} GiB weights; disabling mmap for exact Metal allocation",
            n_gpu_layers,
            total_offloadable,
            span_without_output as f64 / (1u64 << 30) as f64,
            rep_bytes as f64 / (1u64 << 30) as f64,
        );
        return PartialOffloadStrategy::NoMmapExactAlloc;
    }

    let has_explicit_output = gguf.tensors.iter().any(|t| t.name == "output.weight");
    let mut output_candidates: Vec<&crate::model::gguf::TensorInfo> = gguf
        .tensors
        .iter()
        .filter(|t| {
            t.layer_index.is_none()
                && (t.name.starts_with("output.")
                    || t.name.starts_with("output_norm.")
                    || (!has_explicit_output && t.name == "token_embd.weight"))
        })
        .collect();

    // Sort output candidates by distance to [rep_min .. rep_max] so contiguous tensors at the
    // end of the GGUF file are absorbed into the GPU mmap range first.
    output_candidates.sort_by_key(|t| {
        let t_end = t.offset.saturating_add(t.size_bytes);
        if t.offset >= rep_max {
            t.offset - rep_max
        } else if t_end <= rep_min {
            rep_min - t_end
        } else {
            0
        }
    });

    let mut cur_bytes = rep_bytes;
    let mut cur_min = rep_min;
    let mut cur_max = rep_max;
    let mut all_min = rep_min;
    let mut all_max = rep_max;
    let mut non_contiguous_names: Vec<String> = Vec::new();

    for t in output_candidates {
        let t_end = t.offset.saturating_add(t.size_bytes);
        all_min = all_min.min(t.offset);
        all_max = all_max.max(t_end);

        let cand_min = cur_min.min(t.offset);
        let cand_max = cur_max.max(t_end);
        let cand_bytes = cur_bytes.saturating_add(t.size_bytes);
        let cand_span = cand_max.saturating_sub(cand_min);

        // When all repeating layers fit on GPU (`i_gpu_start == 0`) but the model has a RAM spill,
        // keep large (`>= 128 MiB`) output / tied-embedding tensors on CPU so Metal only wires
        // the repeating layers (`~14.06 GiB` on Qwen 3.8 27B instead of `15.65 GiB`).
        let force_cpu_for_budget = has_ram_spill && t.size_bytes >= 128 * 1024 * 1024;

        if !force_cpu_for_budget && cand_span <= cand_bytes.saturating_add(MAX_MMAP_SLACK_BYTES) {
            cur_min = cand_min;
            cur_max = cand_max;
            cur_bytes = cand_bytes;
        } else {
            non_contiguous_names.push(t.name.clone());
        }
    }

    // Ensure any sparse N-gram / PLE embedding tables (e.g. Qwen 3.8 Flash Next 51B table)
    // are explicitly overridden onto the CPU buffer type so they are never wired into Metal GPU residency.
    for t in &gguf.tensors {
        let name_lower = t.name.to_ascii_lowercase();
        if (name_lower.contains("ngram") || name_lower.contains("ple_") || name_lower.contains("n_gram"))
            && !non_contiguous_names.contains(&t.name)
        {
            non_contiguous_names.push(t.name.clone());
        }
    }

    if non_contiguous_names.is_empty() {
        PartialOffloadStrategy::StandardMmap {
            all_layers_on_gpu: n_gpu_layers >= total_offloadable,
        }
    } else {
        let escaped: Vec<String> = non_contiguous_names
            .iter()
            .map(|n| escape_regex_literal(n))
            .collect();
        let override_regex = format!("^({})$", escaped.join("|"));
        let kept_span = cur_max.saturating_sub(cur_min);
        let full_span = all_max.saturating_sub(all_min);
        tracing::info!(
            "Partial GPU offload ({}/{} layers): overriding {:?} to CPU so Metal wires {:.2} GiB instead of {:.2} GiB via mmap",
            n_gpu_layers,
            total_offloadable,
            non_contiguous_names,
            kept_span as f64 / (1u64 << 30) as f64,
            full_span as f64 / (1u64 << 30) as f64,
        );
        PartialOffloadStrategy::MmapWithCpuOutputOverride { override_regex }
    }
}

fn load_non_nvme_llama_model(
    model_path: &Path,
    n_gpu_layers: i32,
    gguf: &GgufFile,
    plan: &PlacementPlan,
) -> anyhow::Result<(LlamaModel, bool)> {
    match select_partial_offload_strategy_with_plan(gguf, n_gpu_layers, Some(plan)) {
        PartialOffloadStrategy::StandardMmap { all_layers_on_gpu } => {
            let model = LlamaModel::load(model_path, n_gpu_layers, true)?;
            Ok((model, all_layers_on_gpu))
        }
        PartialOffloadStrategy::MmapWithCpuOutputOverride { override_regex } => {
            let cpu_buft = unsafe { hypura_sys::ggml_backend_cpu_buffer_type() };
            let pattern = std::ffi::CString::new(override_regex)?;
            let overrides = [
                hypura_sys::llama_model_tensor_buft_override {
                    pattern: pattern.as_ptr(),
                    buft: cpu_buft,
                },
                hypura_sys::llama_model_tensor_buft_override {
                    pattern: std::ptr::null(),
                    buft: std::ptr::null_mut(),
                },
            ];
            let model =
                LlamaModel::load_with_overrides(model_path, n_gpu_layers, true, overrides.as_ptr())?;
            let max_layer = gguf.tensors.iter().filter_map(|t| t.layer_index).max().unwrap_or(0) as i32;
            let all_repeating_on_gpu = n_gpu_layers >= max_layer + 2;
            Ok((model, all_repeating_on_gpu))
        }
        PartialOffloadStrategy::NoMmapExactAlloc => {
            let model = LlamaModel::load(model_path, n_gpu_layers, false)?;
            Ok((model, false))
        }
    }
}

// SAFETY: All access to LoadedModel is serialized under std::sync::Mutex
// and only happens from spawn_blocking threads.
unsafe impl Send for LoadedModel {}

impl Drop for LoadedModel {
    fn drop(&mut self) {
        // Free vision projector & LlamaContext before stopping the NVMe I/O pool or freeing LlamaModel
        self.vision = None;
        self.cached_session = None;
        if let Some(ref state) = self.prefetch_state {
            state.stop_io_pool();
        }
    }
}

/// Parameters for `generate_from_loaded`.
pub struct GenerateFromLoadedParams<'a> {
    pub prompt: &'a str,
    pub sampling: &'a SamplingParams,
    pub token_tx: mpsc::UnboundedSender<GeneratedToken>,
    pub telemetry: Arc<TelemetryEmitter>,
    /// Optional raw encoded image buffers (PNG/JPEG/etc.) matching `<__media__>` markers in `prompt`.
    pub images: &'a [Vec<u8>],
    /// Optional channel for streaming real-time prompt prefill progress to HTTP clients / Dashboard.
    pub progress_tx: Option<mpsc::UnboundedSender<PrefillProgress>>,
}

/// Load a model once for repeated generation (server use case).
///
/// Extracts the model loading logic from `generate_with_nvme_scheduling` so the
/// heavy work (GGUF parse, placement, buffer setup, model load, prefetch init)
/// happens once at startup.
pub fn load_model(
    model_path: &Path,
    config: &InferenceConfig,
    n_gpu_layers: i32,
    plan: &PlacementPlan,
    gguf: &GgufFile,
) -> anyhow::Result<LoadedModel> {
    let backend = LlamaBackend::init();

    let has_nvme = !gguf.is_split()
        && plan
            .tier_assignments
            .values()
            .any(|t| *t == StorageTier::Nvme);

    // Derive model name from GGUF metadata or filename
    let model_name = gguf
        .get_string("general.name")
        .map(|s| s.to_string())
        .unwrap_or_else(|| {
            model_path
                .file_stem()
                .map(|s| s.to_string_lossy().to_string())
                .unwrap_or_else(|| "unknown".into())
        });

    if !has_nvme {
        let (model, all_layers_on_gpu) =
            load_non_nvme_llama_model(model_path, n_gpu_layers, gguf, plan)?;
        return Ok(LoadedModel {
            cached_session: None,
            _backend: backend,
            model,
            config: config.clone(),
            n_gpu_layers,
            all_layers_on_gpu,
            model_name,
            kv_quantization: plan.kv_cache_plan.kv_quantization,
            _controller: None,
            prefetch_state: None,
            _keep_resident: false,
            vision: None,
        });
    }

    // NVMe path: create custom buffer type
    let controller = HypuraBuftController::new(model_path, gguf);
    let (_patterns, overrides) =
        build_override_patterns(plan, gguf, controller.buft_ptr(), n_gpu_layers);

    let nvme_count = plan
        .tier_assignments
        .values()
        .filter(|t| **t == StorageTier::Nvme)
        .count();
    tracing::info!("NVMe scheduling: {nvme_count} tensors on custom buffer type");

    let expert_streaming = plan.inference_mode == InferenceMode::ExpertStreaming;
    let dense_ffn_streaming = plan.inference_mode == InferenceMode::DenseFfnStreaming;
    let any_streaming = expert_streaming || dense_ffn_streaming;

    // Expert/dense-FFN streaming: use_mmap=false so Metal creates individual GPU buffers
    // for resident tensors instead of one giant MTLBuffer for the entire model file.
    let use_mmap = !any_streaming;
    if dense_ffn_streaming {
        controller.enable_dense_ffn_scratch(gguf);
    }

    let model =
        LlamaModel::load_with_overrides(model_path, n_gpu_layers, use_mmap, overrides.as_ptr())?;

    let num_layers = model.n_layers() as u32;

    let nvme_layers: std::collections::HashSet<u32> = gguf
        .tensors
        .iter()
        .filter(|t| plan.tier_assignments.get(&t.name) == Some(&StorageTier::Nvme))
        .filter_map(|t| t.layer_index)
        .collect();

    let prefetch_state = controller.build_prefetch_state(gguf, num_layers, nvme_layers);

    // Determine keep-resident mode
    let total_ram = total_physical_memory();
    let nvme_bytes: u64 = gguf
        .tensors
        .iter()
        .filter(|t| plan.tier_assignments.get(&t.name) == Some(&StorageTier::Nvme))
        .map(|t| t.size_bytes)
        .sum();

    let model_total_bytes = gguf.total_tensor_bytes();
    let buffer_bytes: u64 = gguf
        .tensors
        .iter()
        .filter(|t| {
            let tier = plan.tier_assignments.get(&t.name);
            tier == Some(&StorageTier::Nvme) || tier == Some(&StorageTier::Ram)
        })
        .map(|t| t.size_bytes)
        .sum();
    let gpu_bytes = model_total_bytes.saturating_sub(buffer_bytes);
    let gpu_committed_estimate = gpu_bytes * 60 / 100;
    let runtime_overhead: u64 = 5 * (1 << 29);
    let estimated_committed = gpu_committed_estimate + buffer_bytes + runtime_overhead;
    let headroom: u64 = 4 * (1 << 30);

    // Enforce 90% maximum unified memory limit (leave 10% for macOS OS/system safety)
    let max_ram_limit = (total_ram as f64 * 0.90) as u64;
    let effective_max_ram = max_ram_limit.min(total_ram.saturating_sub(headroom));

    let keep_resident = !any_streaming
        && nvme_bytes > 0
        && (estimated_committed + nvme_bytes) <= effective_max_ram;

    let should_preload = keep_resident
        && (estimated_committed + nvme_bytes) <= effective_max_ram.saturating_sub(2 * (1 << 30));

    if any_streaming {
        let metadata_for_budget = ModelMetadata::from_gguf(gguf).ok();
        let head_dim = metadata_for_budget
            .as_ref()
            .map(|m| if m.num_heads > 0 { m.embedding_dim as u64 / m.num_heads as u64 } else { 0 })
            .unwrap_or(0);
        let num_kv_heads = metadata_for_budget.as_ref().map(|m| m.num_kv_heads).unwrap_or(0);
        let is_linear_attn_hybrid = metadata_for_budget
            .as_ref()
            .map(|m| {
                let a = m.architecture.to_lowercase();
                a.contains("qwen35")
                    || a.contains("qwen3next")
                    || a.contains("qwen4")
                    || a.contains("nemotron_h")
                    || a.contains("falcon-h1")
                    || a.contains("granitehybrid")
                    || a.contains("plamo2")
                    || a.contains("delta")
                    || a.contains("mamba")
                    || a.contains("rwkv")
                    || a.contains("jamba")
            })
            .unwrap_or(false);
        let effective_kv_layers = if is_linear_attn_hybrid {
            (num_layers / 4).max(1)
        } else {
            num_layers
        };
        let memory_budget = MemoryBudget::compute(
            total_ram,
            gpu_bytes,
            false,
            effective_kv_layers,
            num_kv_heads,
            head_dim,
            config.n_ctx,
            plan.kv_cache_plan.kv_quantization,
        );
        if expert_streaming {
            let num_experts = gguf.get_u32("expert_count").unwrap_or(8);
            let expert_slot_size = gguf
                .tensors
                .iter()
                .filter(|t| matches!(TensorRole::from_name(&t.name), TensorRole::MoeFusedExperts))
                .map(|t| t.size_bytes)
                .max()
                .unwrap_or(1);
            let total_fused_tensors: usize =
                prefetch_state.expert_layouts.values().map(|v| v.len()).sum();
            // Demand-paged MAP_ANON virtual slots: giving every MoE layer its own virtual
            // slots costs 0 physical RAM until pread touches individual expert strides, while
            // physical RAM is strictly bounded by NeuronCache + page-safe MADV_FREE eviction.
            let num_slots = if total_fused_tensors > 0 {
                total_fused_tensors
            } else {
                memory_budget.pool_slots(expert_slot_size, 6, 18)
            };
            let pool = controller.activate_expert_pool(gguf, num_experts, num_slots)?;
            let physical_cache_budget = ((memory_budget.available as f64) * 0.65) as u64;
            let cache_entries = prefetch_state.configure_expert_cache_budget(physical_cache_budget);
            tracing::info!(
                "Expert-streaming cache: {} virtual slots, {:.1} GB physical RAM budget ({} cached expert slices)",
                pool.num_slots,
                physical_cache_budget as f64 / 1e9,
                cache_entries,
            );
            *prefetch_state.buffer_base.lock().unwrap() = std::ptr::null_mut();
            *prefetch_state.expert_pool.lock().unwrap() = Some(pool);
            let tensor_ptrs = controller.take_tensor_ptrs();
            let state_mut = unsafe { &mut *(Arc::as_ptr(&prefetch_state) as *mut PrefetchState) };
            state_mut.fused_tensor_ptrs = tensor_ptrs;
            prefetch_state.preallocate_virtual_pool_slots();
            prefetch_state
                .expert_streaming
                .store(true, std::sync::atomic::Ordering::Relaxed);
        } else if dense_ffn_streaming {
            let ffn_slot_size = gguf
                .tensors
                .iter()
                .filter(|t| {
                    matches!(
                        TensorRole::from_name(&t.name),
                        TensorRole::FfnGate | TensorRole::FfnUp | TensorRole::FfnDown
                    )
                })
                .map(|t| t.size_bytes)
                .max()
                .unwrap_or(1);
            let num_slots = memory_budget.pool_slots(ffn_slot_size, 6, 24);
            let pool = controller.activate_dense_ffn_pool(gguf, num_slots)?;
            *prefetch_state.buffer_base.lock().unwrap() = std::ptr::null_mut();
            let lookahead = ((num_slots / 3).saturating_sub(1)).max(1) as u32;
            *prefetch_state.expert_pool.lock().unwrap() = Some(pool);
            let tensor_ptrs = controller.take_tensor_ptrs();
            let state_mut = unsafe { &mut *(Arc::as_ptr(&prefetch_state) as *mut PrefetchState) };
            state_mut.fused_tensor_ptrs = tensor_ptrs;
            state_mut.dense_ffn_lookahead = lookahead;
            prefetch_state
                .dense_ffn_streaming
                .store(true, std::sync::atomic::Ordering::Relaxed);
        }
    } else {
        if keep_resident {
            tracing::info!(
                "NVMe keep-resident mode: {:.2} GB NVMe spill, est. committed {:.1}/{:.1} GB",
                nvme_bytes as f64 / (1u64 << 30) as f64,
                (estimated_committed + nvme_bytes) as f64 / (1u64 << 30) as f64,
                total_ram as f64 / (1u64 << 30) as f64,
            );
        } else if nvme_bytes > 0 {
            tracing::info!(
                "NVMe streaming mode: {:.2} GB NVMe spill",
                nvme_bytes as f64 / (1u64 << 30) as f64,
            );
        }
        prefetch_state
            .keep_nvme_resident
            .store(keep_resident, std::sync::atomic::Ordering::Relaxed);
    }

    // Start multi-threaded I/O pool
    let num_io_workers = (num_performance_cores() as usize / 2).clamp(2, 4);
    prefetch_state.start_io_pool(num_io_workers)?;

    if should_preload {
        prefetch_state.preload_ram_layers();
    } else if keep_resident {
        tracing::info!(
            "Skipping preload: model {:.1} GB exceeds preload threshold (will load lazily)",
            model_total_bytes as f64 / (1u64 << 30) as f64,
        );
    }

    // Initial NVMe prefetch (skip in pool modes where slots load on demand)
    if !any_streaming {
        prefetch_state.prefetch_all_nvme();
    }

    if keep_resident {
        prefetch_state
            .prefetch_enabled
            .store(false, std::sync::atomic::Ordering::Relaxed);
    }

    Ok(LoadedModel {
        cached_session: None,
        _backend: backend,
        model,
        config: config.clone(),
        n_gpu_layers,
        all_layers_on_gpu: false,
        model_name,
        kv_quantization: plan.kv_cache_plan.kv_quantization,
        _controller: Some(controller),
        prefetch_state: Some(prefetch_state),
        _keep_resident: keep_resident,
        vision: None,
    })
}

/// Helper: find matching closing bracket `]` accounting for strings and nesting
pub fn find_matching_bracket(s: &str) -> Option<usize> {
    let start = s.find('[')?;
    let mut depth = 0;
    let mut in_string = false;
    let mut escape = false;

    for (i, c) in s[start..].char_indices() {
        if escape {
            escape = false;
            continue;
        }
        if c == '\\' {
            escape = true;
            continue;
        }
        if c == '"' {
            in_string = !in_string;
            continue;
        }
        if in_string {
            continue;
        }
        if c == '[' {
            depth += 1;
        } else if c == ']' {
            depth -= 1;
            if depth == 0 {
                return Some(start + i + 1);
            }
        }
    }
    None
}

/// Helper: find matching closing brace `}` accounting for strings and nesting
pub fn find_matching_brace(s: &str) -> Option<usize> {
    let start = s.find('{')?;
    let mut depth = 0;
    let mut in_string = false;
    let mut escape = false;

    for (i, c) in s[start..].char_indices() {
        if escape {
            escape = false;
            continue;
        }
        if c == '\\' {
            escape = true;
            continue;
        }
        if c == '"' {
            in_string = !in_string;
            continue;
        }
        if in_string {
            continue;
        }
        if c == '{' {
            depth += 1;
        } else if c == '}' {
            depth -= 1;
            if depth == 0 {
                return Some(start + i + 1);
            }
        }
    }
    None
}

/// Extract the portion of `text` that follows all closed reasoning/thought blocks.
/// Returns `None` if an opening thought tag has been emitted without its closing tag yet
/// (meaning the model is actively thinking and must NOT be cut off by tool-call heuristics).
fn post_thought_slice(mut text: &str) -> Option<&str> {
    let thought_pairs = [
        ("<|channel>thought", "<channel|>"),
        ("<|channel|>thought", "<|end|>"),
        ("<|channel|>thought", "<channel|>"),
        ("<|channel|>analysis", "<|end|>"),
        ("<|thought>", "<thought|>"),
        ("<|thought>", "</thought|>"),
        ("<thought>", "</thought>"),
        ("<think>", "</think>"),
        ("[THINK]", "[/THINK]"),
    ];

    loop {
        let trimmed = text.trim_start();
        let mut matched_pair = false;
        for (open_tag, close_tag) in thought_pairs {
            if let Some(after_open) = trimmed.strip_prefix(open_tag) {
                if let Some(close_idx) = after_open.find(close_tag) {
                    text = &after_open[close_idx + close_tag.len()..];
                    matched_pair = true;
                    break;
                }
                // Also handle <|channel|>thought closed by either <|end|> or <channel|>
                if open_tag == "<|channel|>thought" {
                    if let Some(alt_idx) = after_open.find("<channel|>") {
                        text = &after_open[alt_idx + "<channel|>".len()..];
                        matched_pair = true;
                        break;
                    }
                }
                return None;
            }
        }
        if !matched_pair {
            return Some(text);
        }
    }
}

/// If `text` is currently inside an unclosed reasoning/thought block, return the
/// closing sequence to inject into the KV cache & stream to transition the model
/// cleanly out of thinking and into its final answer or tool call.
pub fn active_unclosed_thought_closer(mut text: &str) -> Option<&'static str> {
    // `(open_tag, primary_close, alt_close, injected_close_sequence)`
    const THOUGHT_SPECS: &[(&str, &str, Option<&str>, &str)] = &[
        ("<|channel>thought", "<channel|>", None, "<channel|>\n"),
        (
            "<|channel|>thought",
            "<|end|>",
            Some("<channel|>"),
            "<|end|>\n",
        ),
        (
            "<|channel|>analysis",
            "<|end|>",
            None,
            "<|end|><|start|>assistant<|channel|>final<|message|>",
        ),
        (
            "<|thought>",
            "<thought|>",
            Some("</thought|>"),
            "<thought|>\n",
        ),
        ("<thought>", "</thought>", None, "\n</thought>\n\n"),
        ("<think>", "</think>", None, "\n</think>\n\n"),
        ("[THINK]", "[/THINK]", None, "\n[/THINK]\n"),
        (
            "<|content_thinking|>",
            "<|end_message|>",
            None,
            "<|end_message|><|message_model|><|content_text|>",
        ),
        (
            "<|start|>assistant to=self<|message|>",
            "<|eom|>",
            Some("<|eot|>"),
            "<|eom|><|start|>assistant to=user<|message|>",
        ),
        (
            "to=self<|message|>",
            "<|eom|>",
            Some("<|eot|>"),
            "<|eom|><|start|>assistant to=user<|message|>",
        ),
    ];

    loop {
        let trimmed = text.trim_start();
        let mut matched_closed = false;
        for &(open_tag, close_tag, alt_close, inject_seq) in THOUGHT_SPECS {
            if let Some(after_open) = trimmed.strip_prefix(open_tag) {
                if let Some(close_idx) = after_open.find(close_tag) {
                    text = &after_open[close_idx + close_tag.len()..];
                    matched_closed = true;
                    break;
                }
                if let Some(alt) = alt_close {
                    if let Some(alt_idx) = after_open.find(alt) {
                        text = &after_open[alt_idx + alt.len()..];
                        matched_closed = true;
                        break;
                    }
                }
                return Some(inject_seq);
            }
        }
        if !matched_closed {
            return None;
        }
    }
}

/// Check if generation should terminate early due to stop tokens, turn boundaries, or tool call completion.
/// Read the degenerate repetition-loop detection window from `HYPURA_LOOP_DETECT_TOKENS`
/// (default `256` tokens; set `0` to disable).
fn loop_detect_window() -> usize {
    std::env::var("HYPURA_LOOP_DETECT_TOKENS")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(256)
}

/// Detect degenerate periodic repetition loops in generated token IDs
/// (e.g. `0.0, 0.0, 0.0, ...` or repeating JSON/prose blocks that otherwise stall until `max_tokens`).
///
/// Triggers only when the trailing `window` tokens consist of an exact repeating cycle of
/// period `1..=64` (and at least 4 consecutive full cycles across `window`), so legitimate
/// short runs like a 24–48 hour dry weather array (`<= 192` tokens) are never false-positived.
pub fn detect_degenerate_repetition_loop(tokens: &[i32], window: usize) -> Option<usize> {
    if window < 64 || tokens.len() <= window {
        return None;
    }
    let n = tokens.len();
    let max_period = 192.min(n.saturating_sub(window));
    for period in 1..=max_period {
        if n < window + period {
            continue;
        }
        let mut matches = true;
        for i in 0..window {
            if tokens[n - 1 - i] != tokens[n - 1 - i - period] {
                matches = false;
                break;
            }
        }
        if matches {
            return Some(period);
        }
    }
    None
}

pub fn should_stop_early(generated_text: &str, custom_stops: &[String]) -> bool {
    // 1. User/client-specified stop sequences
    for stop in custom_stops {
        if !stop.is_empty() && generated_text.contains(stop.as_str()) {
            return true;
        }
    }

    // 2. ChatML, Qwen & Nemotron stop / turn boundary tokens
    if generated_text.contains("<|im_end|>")
        || generated_text.contains("<|im_start|>")
        || generated_text.contains("<|endoftext|>")
        || generated_text.contains("<|eot_id|>")
        || generated_text.contains("<SPECIAL_12>")
        || generated_text.contains("<SPECIAL_11>")
    {
        return true;
    }

    // 3. Mistral stop / turn boundary tokens
    if generated_text.contains("</s>")
        || generated_text.contains("[INST]")
        || generated_text.contains("[AVAILABLE_TOOLS]")
        || generated_text.contains("[/TOOL_CALLS]")
        || generated_text.contains("[TOOL_RESULTS]")
    {
        return true;
    }

    // 4. Granite, Gemma & Muse Glimmer stop / turn boundary tokens
    if generated_text.contains("<|end_of_text|>")
        || generated_text.contains("<|end_of_turn|>")
        || generated_text.contains("<|start_of_role|>")
        || generated_text.contains("<end_of_turn>")
        || generated_text.contains("<start_of_turn>")
        || generated_text.contains("<turn|>")
        || generated_text.contains("<|turn|>")
        || generated_text.contains("<|eot|>")
    {
        return true;
    }

    // Only inspect content AFTER any completed reasoning/thought channel.
    // While the model is inside an unclosed thought block (`None`), never trigger
    // tool-call closure stops on hypothetical XML/JSON tags mentioned during CoT.
    let Some(after_thought) = post_thought_slice(generated_text) else {
        return false;
    };

    // 5. Tool call closure tags or complete JSON tool call objects
    if after_thought.contains("</tool_call>")
        || after_thought.contains("</tool__call>")
        || after_thought.contains("</toolcall>")
        || after_thought.contains("</TOOLCALL>")
        || after_thought.contains("<tool_call|>")
        || after_thought.contains("<call|>")
        || (!after_thought.contains("<tool_call>") && after_thought.contains("</function>"))
        || after_thought.contains("[/TOOL_CALLS]")
        || (after_thought.contains("<|tool_call|>")
            && (after_thought.ends_with('}') || after_thought.ends_with(']')))
    {
        return true;
    }

    let trimmed = after_thought.trim_start();

    // Check complete [TOOL_CALLS] [...] / [TOOL_CALLS] {...} / [TOOL_CALLS]name[ARGS]{...} syntax
    if let Some(tc_idx) = trimmed.rfind("[TOOL_CALLS]") {
        let after_tc = trimmed[tc_idx + "[TOOL_CALLS]".len()..].trim_start();
        if after_tc.starts_with('[') {
            if let Some(bracket_len) = find_matching_bracket(after_tc) {
                let candidate = &after_tc[..bracket_len];
                if candidate.contains("\"name\"") && serde_json::from_str::<serde_json::Value>(candidate).is_ok() {
                    return true;
                }
            }
        } else if after_tc.starts_with('{') {
            if let Some(brace_len) = find_matching_brace(after_tc) {
                let candidate = &after_tc[..brace_len];
                if candidate.contains("\"name\"") && serde_json::from_str::<serde_json::Value>(candidate).is_ok() {
                    return true;
                }
            }
        } else if let Some(args_idx) = after_tc.find("[ARGS]") {
            let after_args = after_tc[args_idx + "[ARGS]".len()..].trim_start();
            if after_args.starts_with('{') {
                if let Some(brace_len) = find_matching_brace(after_args) {
                    let trailing = &after_args[brace_len..];
                    // Allow chained `[TOOL_CALLS]fn2...` or `</s>`, but stop if model starts
                    // emitting prose lines after closing the JSON arguments object.
                    if trailing.starts_with("\n\n") {
                        return true;
                    }
                }
            }
        }
    }

    // Check complete raw JSON array [ {"name": ...} ]
    if trimmed.starts_with('[')
        && !trimmed.starts_with("[TOOL_CALLS]")
        && !trimmed.starts_with("[INST]")
        && !trimmed.starts_with("[AVAILABLE_TOOLS]")
        && !trimmed.starts_with("[THINK]")
    {
        if let Some(bracket_len) = find_matching_bracket(trimmed) {
            let candidate = &trimmed[..bracket_len];
            if candidate.contains("\"name\"") && serde_json::from_str::<serde_json::Value>(candidate).is_ok() {
                return true;
            }
        }
    }

    // Check complete raw JSON object { "name": ... }
    if trimmed.starts_with('{') {
        if let Some(brace_len) = find_matching_brace(trimmed) {
            let candidate = &trimmed[..brace_len];
            if candidate.contains("\"name\"") && serde_json::from_str::<serde_json::Value>(candidate).is_ok() {
                return true;
            }
        }
    }

    // 6. Prevent reasoning over-thinking loops (e.g. model finished thinking, gave answer, then reopened <think>)
    if after_thought.contains("<think>")
        || after_thought.contains("<thought>")
        || after_thought.contains("[THINK]")
    {
        let had_closed_thought = generated_text.contains("</think>")
            || generated_text.contains("</thought>")
            || generated_text.contains("[/THINK]")
            || generated_text.contains("<channel|>");
        if had_closed_thought {
            return true;
        }
    }

    false
}

fn create_loaded_context(
    loaded: &LoadedModel,
    alloc_ctx: u32,
    n_batch: u32,
    n_ubatch: u32,
    n_threads: i32,
    op_offload: bool,
) -> anyhow::Result<LlamaContext> {
    if let Some(ref prefetch_state) = loaded.prefetch_state {
        let state_ptr = Arc::into_raw(prefetch_state.clone()) as *mut std::ffi::c_void;
        let ctx_res = LlamaContext::new_with_options(
            &loaded.model,
            alloc_ctx,
            n_batch,
            n_ubatch,
            n_threads,
            Some(eval_callback),
            state_ptr,
            loaded.kv_quantization,
            op_offload,
        );
        // Immediately convert back to avoid leak — the PrefetchState is kept alive
        // by the Arc in LoadedModel, not by this raw pointer.
        unsafe {
            Arc::from_raw(state_ptr as *const PrefetchState);
        }
        ctx_res
    } else {
        LlamaContext::new_with_options(
            &loaded.model,
            alloc_ctx,
            n_batch,
            n_ubatch,
            n_threads,
            None,
            std::ptr::null_mut(),
            loaded.kv_quantization,
            op_offload,
        )
    }
}

/// Generate text from a pre-loaded model.
///
/// Reuses a persistent `LlamaContext` and cached prompt KV prefix across requests
/// when compatible, and aborts promptly if the HTTP client disconnects.
pub fn generate_from_loaded(
    loaded: &mut LoadedModel,
    params: GenerateFromLoadedParams<'_>,
) -> anyhow::Result<GenerationResult> {
    let GenerateFromLoadedParams {
        prompt,
        sampling,
        token_tx,
        telemetry,
        images,
        progress_tx,
    } = params;

    if token_tx.is_closed() {
        anyhow::bail!("Generation cancelled: client disconnected before start");
    }

    let n_ctx_limit = loaded.config.n_ctx;
    let is_expert_streaming = loaded
        .prefetch_state
        .as_ref()
        .map_or(false, |p| p.expert_streaming.load(std::sync::atomic::Ordering::Relaxed));
    // - Full-GPU models: raise prefill batch/ubatch to 2048/1024 to saturate Metal matrix units.
    // - Hybrid ExpertStreaming models (e.g. Qwen 4 22L GPU / 18L NVMe): raise prefill batch/ubatch
    //   to 1024/1024 so each NVMe sweep processes 4x more tokens (cutting 25K prefill NVMe passes
    //   from ~98 down to ~25). Overridable via `HYPURA_PREFILL_UBATCH`.
    // - Partial dense CPU/Metal offload: keep 512/256 to bound staging memory.
    let env_ubatch = std::env::var("HYPURA_PREFILL_UBATCH")
        .ok()
        .and_then(|s| s.parse::<u32>().ok())
        .filter(|&u| u >= 64);
    let n_batch = if loaded.all_layers_on_gpu {
        let target = env_ubatch.unwrap_or(2048).max(2048);
        loaded.config.n_batch.max(target).min(n_ctx_limit)
    } else if is_expert_streaming {
        let target = env_ubatch.unwrap_or(1024);
        loaded.config.n_batch.max(target).min(n_ctx_limit)
    } else {
        let target = env_ubatch.unwrap_or(loaded.config.n_batch);
        loaded.config.n_batch.max(target).min(n_ctx_limit)
    };
    let n_threads = loaded.config.n_threads;
    let default_ubatch = if loaded.all_layers_on_gpu {
        n_batch.min(env_ubatch.unwrap_or(1024))
    } else if is_expert_streaming {
        n_batch.min(env_ubatch.unwrap_or(1024))
    } else {
        n_batch.min(env_ubatch.unwrap_or(256))
    };
    // Disable `op_offload` during partial GPU offload (`!loaded.all_layers_on_gpu`):
    // on hybrid recurrent/attention models (like Qwen 3.5 / 3.8 27B), `op_offload = true`
    // bounces individual matmuls inside CPU layers back and forth across CPU<->Metal,
    // exploding `graph splits` from 3 to 99 and inflating the Metal compute buffer from
    // ~83 MiB to >1.24 GiB. With `GGML_CPU_ARM_ARCH=armv8.6-a+dotprod+fp16+i8mm`, CPU layers
    // execute directly on ARM64 NEON `i8mm` / `dotprod` with only 3 graph splits.
    let op_offload = loaded.all_layers_on_gpu;

    let tokens = loaded.model.tokenize(prompt, true, true);
    let prompt_len = tokens.len() as u32;
    anyhow::ensure!(!tokens.is_empty(), "Prompt tokenized to zero tokens");

    // Dynamic context calculation: keep within config.n_ctx bounds to ensure
    // KV cache allocations stay within the reserved Metal working set limit.
    let gen_headroom = sampling.max_tokens.min(4096).max(512);
    let effective_ctx = (prompt_len + gen_headroom).min(n_ctx_limit).max(1024);

    let need_new_ctx = loaded
        .cached_session
        .as_ref()
        .map_or(true, |s| s.n_ctx < effective_ctx);

    let n_swa = loaded.model.n_swa();

    if need_new_ctx {
        // Carry matching prefix state & context-independent sequence checkpoints across
        // dynamic context growth (e.g. 32K -> 48K -> 64K) so growing multi-turn agent chats
        // do not throw away their already-prefilled KV cache.
        const MAX_CARRY_SEQ_BYTES: usize = 1536 * 1024 * 1024; // 1.5 GiB safety ceiling
        let mut old_n_ctx: u32 = 0;
        let mut carried_checkpoints: Vec<StateCheckpoint> = Vec::new();
        let mut carried_prefix: Option<(Vec<i32>, Vec<u8>)> = None;
        let carry_start = Instant::now();

        if let Some(mut old_session) = loaded.cached_session.take() {
            old_n_ctx = old_session.n_ctx;
            carried_checkpoints = std::mem::take(&mut old_session.checkpoints);
            if images.is_empty() && old_session.tokens.len() >= 64 {
                let common_len = old_session
                    .tokens
                    .iter()
                    .zip(tokens.iter())
                    .take_while(|(a, b)| a == b)
                    .count();
                let desired_reuse = common_len.min(tokens.len().saturating_sub(1));
                if desired_reuse >= 64 {
                    let kept = old_session.ctx.trim_kv_to_prefix(desired_reuse, n_swa);
                    old_session.tokens.truncate(kept);
                    if kept >= 64 {
                        if let Ok(seq_bytes) = old_session.ctx.save_seq_state_to_memory() {
                            if seq_bytes.len() <= MAX_CARRY_SEQ_BYTES {
                                carried_prefix =
                                    Some((old_session.tokens[..kept].to_vec(), seq_bytes));
                            }
                        }
                    }
                }
            }
            // Drop `old_session` explicitly here so previous Metal KV buffers are freed
            // BEFORE allocating the larger context.
            drop(old_session);
        }

        // Pre-allocate up to min(n_ctx_limit, 32768) right from Turn 1 and round larger
        // allocations to generous buckets (16K steps up to 64K, 32K steps above 64K) so
        // growing coding-agent sessions minimize context resizes.
        let desired_ctx = effective_ctx.saturating_add(4096);
        let step = if desired_ctx > 65536 { 32768 } else { 16384 };
        let bucketed_ctx = desired_ctx.div_ceil(step).saturating_mul(step);
        let alloc_ctx = bucketed_ctx
            .max(n_ctx_limit.min(32768))
            .min(n_ctx_limit)
            .max(effective_ctx);

        let mut ctx = create_loaded_context(
            loaded,
            alloc_ctx,
            n_batch,
            default_ubatch,
            n_threads,
            op_offload,
        )?;

        let mut restored_tokens = Vec::new();
        if let Some((prefix_toks, seq_bytes)) = carried_prefix {
            let seq_mib = seq_bytes.len() as f64 / (1024.0 * 1024.0);
            match ctx.load_seq_state_from_memory(&seq_bytes) {
                Ok(()) => {
                    tracing::info!(
                        "Preserved {}/{} KV prefix tokens across context growth ({} -> {} tokens, {:.1} MiB) in {}ms",
                        prefix_toks.len(),
                        tokens.len(),
                        old_n_ctx,
                        alloc_ctx,
                        seq_mib,
                        carry_start.elapsed().as_millis()
                    );
                    restored_tokens = prefix_toks;
                }
                Err(e) => {
                    tracing::warn!(
                        "Failed to carry KV prefix across context growth ({} -> {}): {}; falling back to checkpoints/Disk KV",
                        old_n_ctx,
                        alloc_ctx,
                        e
                    );
                    ctx.clear_memory();
                }
            }
        }

        loaded.cached_session = Some(CachedSession {
            ctx,
            n_ctx: alloc_ctx,
            tokens: restored_tokens,
            checkpoints: carried_checkpoints,
        });
    }

    let mut sampler = LlamaSampler::new_with_model(sampling, &loaded.model);

    // Prefetch NVMe layers before prompt eval
    if let Some(ref state) = loaded.prefetch_state {
        if !state.expert_streaming.load(std::sync::atomic::Ordering::Relaxed)
            && !state.dense_ffn_streaming.load(std::sync::atomic::Ordering::Relaxed)
        {
            state.prefetch_all_nvme();
        }
    }

    // Process prompt: reserve proper generation headroom (at least 512 tokens, up to
    // sampling.max_tokens capped at 4096 and 25% of context) and preserve the leading
    // system+tools prefix when truncating oversized prompts.
    let active_ctx = loaded
        .cached_session
        .as_ref()
        .map(|s| s.n_ctx)
        .unwrap_or(effective_ctx);
    let (max_prompt_tokens, reserved_gen_tokens) =
        compute_prompt_budget(active_ctx, sampling.max_tokens);
    let sys_prefix_tok_len = if tokens.len() > max_prompt_tokens {
        find_system_prefix_char_end(prompt).and_then(|char_end| {
            let sys_toks = loaded.model.tokenize(&prompt[..char_end], true, true);
            if !sys_toks.is_empty() && tokens.starts_with(&sys_toks) {
                Some(sys_toks.len())
            } else {
                None
            }
        })
    } else {
        None
    };
    let (eval_tokens_buf, preserved_sys_len, dropped_tokens) =
        truncate_prompt_preserving_system(&tokens, sys_prefix_tok_len, max_prompt_tokens);
    if dropped_tokens > 0 {
        if preserved_sys_len > 0 {
            tracing::warn!(
                "Prompt length ({} tokens) exceeds context budget ({}, reserving {} tokens for generation in ctx={}). Preserving {} system/tools prefix tokens + {} most-recent tokens (dropped {} middle tokens).",
                tokens.len(),
                max_prompt_tokens,
                reserved_gen_tokens,
                active_ctx,
                preserved_sys_len,
                eval_tokens_buf.len().saturating_sub(preserved_sys_len),
                dropped_tokens
            );
        } else {
            tracing::warn!(
                "Prompt length ({} tokens) exceeds context budget ({}, reserving {} tokens for generation in ctx={}). Truncating {} leading tokens...",
                tokens.len(),
                max_prompt_tokens,
                reserved_gen_tokens,
                active_ctx,
                dropped_tokens
            );
        }
    }
    let eval_tokens: &[i32] = eval_tokens_buf.as_ref();

    let mut prompt_eval_override_ms: Option<f64> = None;
    let mut prompt_tokens_override: Option<u32> = None;

    // Multimodal vision evaluation path when images are present (`libmtmd` + `mmproj*.gguf`)
    if !images.is_empty() {
        let Some(ref mut vis) = loaded.vision else {
            anyhow::bail!(
                "Image input received, but no multimodal projector (mmproj*.gguf) was found next to '{}' (or configured in ~/.hypura/profiles.json).",
                loaded.model_name
            );
        };
        let mm_start = Instant::now();
        let session = loaded.cached_session.as_mut().unwrap();
        session.ctx.clear_memory();
        session.tokens.clear();
        session.checkpoints.clear();
        let new_n_past =
            vis.eval_multimodal_prompt(&mut session.ctx, prompt, images, n_batch as i32)?;
        // Record placeholder token slots so `session.tokens.len()` matches KV position
        session.tokens.resize(new_n_past.max(0) as usize, 0);
        prompt_eval_override_ms = Some(mm_start.elapsed().as_secs_f64() * 1000.0);
        prompt_tokens_override = Some(new_n_past.max(0) as u32);
        tracing::info!(
            "Multimodal prompt evaluated ({} image(s), {} total positions in {:.2}s)",
            images.len(),
            new_n_past,
            mm_start.elapsed().as_secs_f64()
        );
    }

    // Reuse longest valid common token prefix already present in KV memory,
    // leaving at least 1 token to decode so logits are freshly computed for sampling.
    let mut reused_len = if prompt_eval_override_ms.is_some() {
        eval_tokens.len()
    } else {
        let session = loaded.cached_session.as_mut().unwrap();
        let common_len = session
            .tokens
            .iter()
            .zip(eval_tokens.iter())
            .take_while(|(a, b)| a == b)
            .count();
        let desired_reuse = common_len.min(eval_tokens.len().saturating_sub(1));
        let kept = session.ctx.trim_kv_to_prefix(desired_reuse, n_swa);
        session.tokens.truncate(kept);
        kept
    };

    // If live KV memory could not be partially rolled back (common on hybrid SSM / recurrent
    // architectures like Qwen 3.5/3.8 or Gemma 4, where `llama_memory_recurrent` rejects `seq_rm`),
    // check if a saved checkpoint matches an exact prefix of `eval_tokens`.
    if reused_len == 0 {
        let session = loaded.cached_session.as_mut().unwrap();
        let mut best_idx = None;
        let mut best_len = 0;
        for (idx, cp) in session.checkpoints.iter().enumerate() {
            let mlen = cp
                .tokens
                .iter()
                .zip(eval_tokens.iter())
                .take_while(|(a, b)| a == b)
                .count();
            if mlen == cp.tokens.len() && mlen < eval_tokens.len() && mlen > best_len {
                best_len = mlen;
                best_idx = Some(idx);
            }
        }
        if let Some(idx) = best_idx {
            let cp = session.checkpoints[idx].clone();
            session.ctx.clear_memory();
            match session.ctx.load_seq_state_from_memory(&cp.state_bytes) {
                Ok(()) => {
                    session.tokens = cp.tokens.clone();
                    reused_len = best_len;
                    tracing::info!(
                        "Restored sequence state checkpoint #{}/{} (reused {}/{} prefix tokens in <1ms without re-prefill)",
                        idx + 1,
                        session.checkpoints.len(),
                        reused_len,
                        eval_tokens.len()
                    );
                }
                Err(e) => {
                    tracing::warn!("Failed to restore sequence state checkpoint: {e}; clearing context");
                    session.ctx.clear_memory();
                    session.tokens.clear();
                }
            }
        }
    }

    // If live KV memory and in-memory checkpoints did not match (e.g. cold start, server
    // restart, idle unload, or model switch), check persistent disk KV prefix cache
    // (`~/.hypura/kv_cache/`).
    let disk_kv_cache = if DiskKvCache::is_enabled() {
        Some(DiskKvCache::default_cache())
    } else {
        None
    };
    let kv_quant_label = format!("{:?}", loaded.kv_quantization);
    let exact_disk_prefix_only = {
        let session = loaded.cached_session.as_ref().unwrap();
        n_swa > 0 || !session.ctx.can_shift_memory()
    };

    if reused_len == 0 && eval_tokens.len() > MIN_DISK_KV_TOKENS {
        if let Some(ref dcache) = disk_kv_cache {
            let session = loaded.cached_session.as_mut().unwrap();
            if let Some(hit) = dcache.find_best_prefix(
                &loaded.model_name,
                session.n_ctx,
                &kv_quant_label,
                eval_tokens,
                exact_disk_prefix_only,
            ) {
                let restore_start = Instant::now();
                session.ctx.clear_memory();
                match session
                    .ctx
                    .load_seq_state_file(&hit.kv_path, session.n_ctx as usize)
                {
                    Ok(restored_tokens) => {
                        let valid_common = restored_tokens
                            .iter()
                            .zip(eval_tokens.iter())
                            .take_while(|(a, b)| a == b)
                            .count()
                            .min(eval_tokens.len().saturating_sub(1));
                        let kept = if exact_disk_prefix_only {
                            if valid_common == restored_tokens.len() {
                                valid_common
                            } else {
                                session.ctx.clear_memory();
                                0
                            }
                        } else if valid_common < restored_tokens.len() {
                            session.ctx.trim_kv_to_prefix(valid_common, n_swa)
                        } else {
                            valid_common
                        };
                        if kept >= MIN_DISK_KV_TOKENS {
                            session.tokens = eval_tokens[..kept].to_vec();
                            reused_len = kept;
                            tracing::info!(
                                "Restored persistent disk KV cache: reused {}/{} prefix tokens in {:.0}ms ({})",
                                reused_len,
                                eval_tokens.len(),
                                restore_start.elapsed().as_secs_f64() * 1000.0,
                                hit.kv_path.display()
                            );
                        } else {
                            session.ctx.clear_memory();
                            session.tokens.clear();
                        }
                    }
                    Err(e) => {
                        tracing::warn!(
                            "Failed to load disk KV cache {}: {e}; prefilling from scratch",
                            hit.kv_path.display()
                        );
                        session.ctx.clear_memory();
                        session.tokens.clear();
                    }
                }
            }
        }
    }

    // Detect reusable system+tools prefix boundary so we can persist a clean disk KV
    // checkpoint right after system/tool definitions before the per-request user message.
    let sys_prefix_split: Option<usize> = if disk_kv_cache.is_some()
        && eval_tokens.len() >= MIN_DISK_KV_TOKENS + 16
    {
        find_system_prefix_char_end(prompt).and_then(|char_end| {
            let sys_toks = loaded.model.tokenize(&prompt[..char_end], true, true);
            let slen = sys_toks.len();
            if slen >= MIN_DISK_KV_TOKENS
                && slen > reused_len
                && slen + 16 < eval_tokens.len()
                && eval_tokens.starts_with(&sys_toks)
            {
                Some(slen)
            } else {
                None
            }
        })
    } else {
        None
    };

    // Detect clean turn-end boundary right BEFORE the trailing generation suffix
    // (e.g. `<|im_start|>assistant\n<think>\n`, `<|turn>model\n<|channel>thought\n`,
    // `<|start|>assistant`) so multi-turn Disk KV snapshots match Turn N+1 even when the
    // client strips `<think>` in historical assistant turns.
    let turn_prefix_split: Option<usize> = if disk_kv_cache.is_some()
        && eval_tokens.len() >= MIN_DISK_KV_TOKENS + 2
    {
        find_turn_prefix_char_end(prompt).and_then(|char_end| {
            let turn_toks = loaded.model.tokenize(&prompt[..char_end], true, true);
            let tlen = turn_toks.len();
            let min_after = sys_prefix_split
                .map(|s| s + MIN_DISK_KV_TOKENS / 2)
                .unwrap_or(reused_len + MIN_DISK_KV_TOKENS);
            if tlen >= MIN_DISK_KV_TOKENS
                && tlen >= min_after
                && tlen < eval_tokens.len()
                && eval_tokens.starts_with(&turn_toks)
            {
                Some(tlen)
            } else {
                None
            }
        })
    } else {
        None
    };

    let tokens_to_decode = eval_tokens.len().saturating_sub(reused_len);
    let session_n_ctx = loaded.cached_session.as_ref().map(|s| s.n_ctx).unwrap_or(effective_ctx);
    tracing::info!(
        "Prefilling {} prompt tokens (reused {}/{} cached prefix tokens, ctx={}, batch={}, ubatch={}, threads={}, op_offload={})...",
        tokens_to_decode,
        reused_len,
        eval_tokens.len(),
        session_n_ctx,
        n_batch,
        default_ubatch,
        n_threads,
        op_offload
    );

    let prompt_start = Instant::now();
    let batch_size = n_batch as usize;
    let total_eval_len = eval_tokens.len();

    if let Some(ref ptx) = progress_tx {
        if reused_len > 0 && tokens_to_decode > 0 {
            let pct = (reused_len as f64 / total_eval_len.max(1) as f64) * 100.0;
            let _ = ptx.send(PrefillProgress {
                phase: "cache_hit".into(),
                processed_tokens: 0,
                total_tokens: tokens_to_decode,
                reused_tokens: reused_len,
                percent: pct,
                tok_per_sec: 0.0,
                elapsed_secs: 0.0,
                eta_secs: 0.0,
            });
        } else if tokens_to_decode > batch_size {
            let _ = ptx.send(PrefillProgress {
                phase: "prefill".into(),
                processed_tokens: 0,
                total_tokens: tokens_to_decode,
                reused_tokens: reused_len,
                percent: 0.0,
                tok_per_sec: 0.0,
                elapsed_secs: 0.0,
                eta_secs: 0.0,
            });
        }
    }

    let mut prefill_err: Option<anyhow::Error> = None;
    if prompt_eval_override_ms.is_none() {
        let session = loaded.cached_session.as_mut().unwrap();
        let mut decoded_so_far = 0usize;
        let mut decode_range = |sess: &mut CachedSession, range: &[i32]| -> Result<(), anyhow::Error> {
            for chunk in range.chunks(batch_size) {
                if token_tx.is_closed() {
                    tracing::info!("Client disconnected during prompt prefill; aborting generation");
                    anyhow::bail!("Generation cancelled: client disconnected");
                }
                let chunk_start = Instant::now();
                sess.ctx.decode(chunk)?;
                sess.tokens.extend_from_slice(chunk);
                decoded_so_far += chunk.len();
                if tokens_to_decode > batch_size {
                    let chunk_secs = chunk_start.elapsed().as_secs_f64().max(1e-6);
                    let total_secs = prompt_start.elapsed().as_secs_f64().max(1e-6);
                    let avg_tps = decoded_so_far as f64 / total_secs;
                    tracing::info!(
                        "Prefill progress: {}/{} tokens (chunk {:.1} tok/s, avg {:.1} tok/s, {:.1}s elapsed)",
                        decoded_so_far,
                        tokens_to_decode,
                        chunk.len() as f64 / chunk_secs,
                        avg_tps,
                        total_secs
                    );
                    if let Some(ref ptx) = progress_tx {
                        let remaining_toks = tokens_to_decode.saturating_sub(decoded_so_far);
                        let eta_secs = if avg_tps > 0.0 {
                            remaining_toks as f64 / avg_tps
                        } else {
                            0.0
                        };
                        let pct = (decoded_so_far as f64 / tokens_to_decode.max(1) as f64) * 100.0;
                        let _ = ptx.send(PrefillProgress {
                            phase: "prefill".into(),
                            processed_tokens: decoded_so_far,
                            total_tokens: tokens_to_decode,
                            reused_tokens: reused_len,
                            percent: pct,
                            tok_per_sec: avg_tps,
                            elapsed_secs: total_secs,
                            eta_secs,
                        });
                    }
                }
            }
            Ok(())
        };

        let mut cursor = reused_len;
        if let Some(split_pos) = sys_prefix_split {
            if split_pos > cursor {
                if let Err(e) = decode_range(session, &eval_tokens[cursor..split_pos]) {
                    prefill_err = Some(e);
                } else {
                    cursor = split_pos;
                    if let Some(ref dcache) = disk_kv_cache {
                        let sys_slice = &eval_tokens[..split_pos];
                        let _ = dcache.save_prefix(
                            &loaded.model_name,
                            session.n_ctx,
                            &kv_quant_label,
                            sys_slice,
                            |p| session.ctx.save_seq_state_file(p, sys_slice),
                        );
                    }
                }
            }
        }
        if prefill_err.is_none() {
            if let Some(turn_pos) = turn_prefix_split {
                if turn_pos > cursor {
                    if let Err(e) = decode_range(session, &eval_tokens[cursor..turn_pos]) {
                        prefill_err = Some(e);
                    } else {
                        cursor = turn_pos;
                        let turn_slice = &eval_tokens[..turn_pos];
                        if let Some(ref dcache) = disk_kv_cache {
                            let _ = dcache.save_prefix(
                                &loaded.model_name,
                                session.n_ctx,
                                &kv_quant_label,
                                turn_slice,
                                |p| session.ctx.save_seq_state_file(p, turn_slice),
                            );
                        }
                        if exact_disk_prefix_only {
                            if let Ok(bytes) = session.ctx.save_seq_state_to_memory() {
                                if session.checkpoints.len() >= 4 {
                                    session.checkpoints.remove(0);
                                }
                                session.checkpoints.push(StateCheckpoint {
                                    tokens: turn_slice.to_vec(),
                                    state_bytes: Arc::new(bytes),
                                });
                            }
                        }
                    }
                }
            }
        }
        if prefill_err.is_none() && cursor < eval_tokens.len() {
            if let Err(e) = decode_range(session, &eval_tokens[cursor..]) {
                prefill_err = Some(e);
            }
        }
    }

    // Persist full prompt prefix to disk KV cache only if no clean turn-end checkpoint was
    // already saved just before the trailing generation-prompt suffix.
    if prefill_err.is_none()
        && turn_prefix_split.is_none()
        && tokens_to_decode >= MIN_DISK_KV_TOKENS
    {
        if let Some(ref dcache) = disk_kv_cache {
            let session = loaded.cached_session.as_ref().unwrap();
            let _ = dcache.save_prefix(
                &loaded.model_name,
                session.n_ctx,
                &kv_quant_label,
                eval_tokens,
                |p| session.ctx.save_seq_state_file(p, eval_tokens),
            );
        }
    }

    // Snapshot the evaluated prompt state ONLY for hybrid/SWA models where in-place partial
    // KV rollback (`trim_kv_to_prefix`) is unsupported. Pure-attention models (`can_shift_memory()
    // && n_swa <= 0`) trim KV prefixes in-place in <1ms without allocating hundreds of MB.
    let needs_state_checkpoint = {
        let session = loaded.cached_session.as_ref().unwrap();
        n_swa > 0 || !session.ctx.can_shift_memory()
    };
    if prefill_err.is_none() && tokens_to_decode > 0 && needs_state_checkpoint {
        let session = loaded.cached_session.as_mut().unwrap();
        match session.ctx.save_seq_state_to_memory() {
            Ok(bytes) => {
                let snap = StateCheckpoint {
                    tokens: eval_tokens.to_vec(),
                    state_bytes: Arc::new(bytes),
                };
                // Bound checkpoint cache to 4 turns to conserve memory
                if session.checkpoints.len() >= 4 {
                    session.checkpoints.remove(0);
                }
                session.checkpoints.push(snap);
                tracing::debug!(
                    "Saved state checkpoint for {} tokens ({} checkpoints in cache)",
                    eval_tokens.len(),
                    session.checkpoints.len()
                );
            }
            Err(e) => {
                tracing::debug!("Could not save state checkpoint: {e}");
            }
        }
    }

    if let Some(first_err) = prefill_err {
        // Destroy poisoned LlamaContext immediately (`ggml-metal` latches `ctx->has_error = true`
        // after any command buffer failure and requires recreating the backend to recover).
        loaded.cached_session = None;

        let is_oom_code = first_err.to_string().contains("-3");
        if !token_tx.is_closed() && is_oom_code && default_ubatch > 128 {
            let fallback_batch = n_batch.min(128);
            tracing::warn!(
                "Metal command buffer OOM during prompt prefill ({first_err}); recreating backend with conservative batch=128 and retrying once..."
            );
            let retry_ctx = create_loaded_context(
                loaded,
                effective_ctx,
                fallback_batch,
                fallback_batch,
                n_threads,
                false,
            )?;
            loaded.cached_session = Some(CachedSession {
                ctx: retry_ctx,
                n_ctx: effective_ctx,
                tokens: Vec::new(),
                checkpoints: Vec::new(),
            });
            let session = loaded.cached_session.as_mut().unwrap();
            for chunk in eval_tokens.chunks(fallback_batch as usize) {
                if token_tx.is_closed() {
                    anyhow::bail!("Generation cancelled: client disconnected");
                }
                if let Err(retry_err) = session.ctx.decode(chunk) {
                    loaded.cached_session = None;
                    return Err(retry_err);
                }
                session.tokens.extend_from_slice(chunk);
            }
        } else {
            return Err(first_err);
        }
    }
    let prompt_ms = prompt_eval_override_ms.unwrap_or_else(|| prompt_start.elapsed().as_secs_f64() * 1000.0);
    let effective_prompt_tokens = prompt_tokens_override.unwrap_or(eval_tokens.len() as u32);
    let prefill_tps = if prompt_ms > 0.0 {
        (tokens_to_decode as f64) / (prompt_ms / 1000.0)
    } else {
        0.0
    };
    tracing::info!(
        "Prompt prefill complete: {} tokens in {:.2}s ({:.1} tok/s); starting token generation (max_tokens={})...",
        tokens_to_decode,
        prompt_ms / 1000.0,
        prefill_tps,
        sampling.max_tokens
    );

    if let Some(ref ptx) = progress_tx {
        if tokens_to_decode > batch_size || reused_len > 0 {
            let _ = ptx.send(PrefillProgress {
                phase: "prefill_done".into(),
                processed_tokens: tokens_to_decode,
                total_tokens: tokens_to_decode,
                reused_tokens: reused_len,
                percent: 100.0,
                tok_per_sec: prefill_tps,
                elapsed_secs: prompt_ms / 1000.0,
                eta_secs: 0.0,
            });
        }
    }

    if token_tx.is_closed() {
        tracing::info!("Client disconnected after prompt prefill; aborting generation");
        anyhow::bail!("Generation cancelled: client disconnected");
    }

    // Generation loop (with lossless Prompt-Lookup N-gram Speculative Decoding when full-GPU
    // and the KV cache supports instant in-place rollback).
    let mut generated_text = if prompt.ends_with("<think>\n") {
        "<think>\n".to_string()
    } else {
        String::new()
    };
    let mut n_generated: u32 = 0;
    let mut spec_drafted: u32 = 0;
    let mut spec_accepted: u32 = 0;
    let gen_start = Instant::now();
    let mut decode_err: Option<anyhow::Error> = None;

    const MAX_NGRAM_DRAFT: usize = 5;
    // Hybrid state-snapshot rollback copies the full KV+recurrent state on every rejected
    // draft; cap at 64 MiB and <=12K filled tokens so large 35K-98K agentic sessions stay
    // at full ~10+ tok/s instead of spending >50% of decode time copying snapshots.
    const MAX_HYBRID_SPEC_STATE_BYTES: usize = 64 * 1024 * 1024;
    const MAX_HYBRID_SPEC_TOKENS: usize = 12288;
    let spec_allowed = std::env::var_os("HYPURA_DISABLE_SPECULATIVE").is_none();
    let can_in_place_trim = n_swa <= 0
        && loaded
            .cached_session
            .as_ref()
            .map_or(false, |s| s.ctx.can_shift_memory());
    let can_hybrid_snapshot = !can_in_place_trim
        && loaded
            .cached_session
            .as_ref()
            .map_or(false, |s| {
                if s.tokens.len() > MAX_HYBRID_SPEC_TOKENS {
                    return false;
                }
                let sz = s.ctx.state_size();
                sz > 0 && sz <= MAX_HYBRID_SPEC_STATE_BYTES
            });
    let speculative_enabled =
        spec_allowed && images.is_empty() && (can_in_place_trim || can_hybrid_snapshot);
    let min_draft_len: usize = if can_in_place_trim { 2 } else { 3 };

    {
        let session = loaded.cached_session.as_mut().unwrap();
        let max_tokens = sampling.max_tokens;
        let stop_seqs = &sampling.stop_sequences;
        let loop_window = loop_detect_window();
        let thinking_budget = sampling.thinking_budget.filter(|&b| b > 0);
        let mut thinking_tokens_used: u32 = 0;
        let mut thinking_budget_forced = false;
        let mut force_close_seq: Option<&'static str> = None;
        let mut generated_token_ids: Vec<i32> = Vec::with_capacity(256);
        let mut utf8_decoder = Utf8TokenDecoder::new();

        let emit_and_check_stop = |token_id: i32,
                                   n_gen: &mut u32,
                                   gen_text: &mut String,
                                   gen_ids: &mut Vec<i32>,
                                   think_used: &mut u32,
                                   think_forced: bool,
                                   pending_close: &mut Option<&'static str>,
                                   utf8_dec: &mut Utf8TokenDecoder|
         -> bool {
            let is_eog = loaded.model.is_eog(token_id);
            let is_control = loaded.model.is_control(token_id);
            let raw_bytes = loaded.model.token_to_bytes(token_id);
            let mut piece = utf8_dec.push_bytes(&raw_bytes);
            if is_eog {
                let tail = utf8_dec.flush();
                if !tail.is_empty() {
                    piece.push_str(&tail);
                }
            }

            *n_gen += 1;
            gen_ids.push(token_id);
            gen_text.push_str(&piece);

            let elapsed = gen_start.elapsed().as_secs_f64();
            let tok_per_sec = if elapsed > 0.0 {
                *n_gen as f64 / elapsed
            } else {
                0.0
            };

            if *n_gen == 1 || *n_gen % 32 == 0 {
                let tail_preview: String = gen_text
                    .chars()
                    .rev()
                    .take(80)
                    .collect::<Vec<_>>()
                    .into_iter()
                    .rev()
                    .collect();
                tracing::info!(
                    "Generating token #{}: {:.1} tok/s ({:.1}s elapsed) — tail: {:?}",
                    *n_gen,
                    tok_per_sec,
                    elapsed,
                    tail_preview
                );
            }

            telemetry.emit(TelemetryEvent::TokenGenerated {
                tok_per_sec,
                token: piece.clone(),
            });

            if token_tx
                .send(GeneratedToken {
                    text: piece.clone(),
                    token_id,
                    tok_per_sec,
                    is_eog,
                })
                .is_err()
            {
                tracing::info!(
                    "Client closed stream after {} generated tokens ({:.1}s); stopping generation",
                    *n_gen,
                    elapsed
                );
                return true;
            }

            if is_eog {
                return true;
            }

            if is_control
                && (piece.contains("end")
                    || piece.contains("im_end")
                    || piece.contains("eot")
                    || piece.contains("stop")
                    || piece.contains("start_of_role")
                    || piece.contains("im_start")
                    || piece.contains("INST"))
            {
                return true;
            }

            if should_stop_early(gen_text, stop_seqs) {
                return true;
            }

            if loop_window > 0 && (*n_gen % 16 == 0) {
                if let Some(period) = detect_degenerate_repetition_loop(gen_ids, loop_window) {
                    tracing::warn!(
                        "Detected degenerate repetition loop (period={} tokens over {} trailing tokens) at token #{}; stopping generation early",
                        period,
                        loop_window,
                        *n_gen
                    );
                    return true;
                }
            }

            if let Some(budget) = thinking_budget {
                if !think_forced && pending_close.is_none() {
                    if let Some(closer) = active_unclosed_thought_closer(gen_text) {
                        *think_used += 1;
                        if *think_used >= budget {
                            *pending_close = Some(closer);
                        }
                    }
                }
            }

            *n_gen >= max_tokens
        };

        if max_tokens > 0 {
            let first_tok = sampler.sample(&mut session.ctx, -1);
            let mut stopped = emit_and_check_stop(
                first_tok,
                &mut n_generated,
                &mut generated_text,
                &mut generated_token_ids,
                &mut thinking_tokens_used,
                thinking_budget_forced,
                &mut force_close_seq,
                &mut utf8_decoder,
            );
            let mut pending_token: Option<i32> = if stopped { None } else { Some(first_tok) };

            while !stopped {
                let Some(tok) = pending_token.take() else {
                    break;
                };
                let start_pos = session.tokens.len();
                if start_pos >= session.n_ctx as usize {
                    tracing::warn!(
                        "Reached KV context capacity ({} tokens) after {} generated tokens; stopping generation cleanly",
                        session.n_ctx,
                        n_generated
                    );
                    break;
                }

                // Enforce thinking budget cap by injecting the matching closing tag into KV cache
                // and output stream so the model transitions immediately to its final answer / tool call.
                if let Some(closer) = force_close_seq.take() {
                    thinking_budget_forced = true;
                    if let Err(e) = session.ctx.decode(&[tok]) {
                        decode_err = Some(e);
                        break;
                    }
                    session.tokens.push(tok);

                    let close_toks = loaded.model.tokenize(closer, false, true);
                    if !close_toks.is_empty()
                        && session.tokens.len() + close_toks.len() < session.n_ctx as usize
                    {
                        if let Err(e) = session.ctx.decode(&close_toks) {
                            decode_err = Some(e);
                            break;
                        }
                        session.tokens.extend_from_slice(&close_toks);
                        generated_token_ids.extend_from_slice(&close_toks);
                        n_generated = n_generated.saturating_add(close_toks.len() as u32);
                        let flushed = utf8_decoder.flush();
                        let close_emit = if flushed.is_empty() {
                            closer.to_string()
                        } else {
                            format!("{flushed}{closer}")
                        };
                        generated_text.push_str(&close_emit);

                        let elapsed = gen_start.elapsed().as_secs_f64();
                        let tok_per_sec = if elapsed > 0.0 {
                            n_generated as f64 / elapsed
                        } else {
                            0.0
                        };
                        tracing::info!(
                            "Thinking budget cap reached ({}/{} tokens at {:.1}s); injected {:?} ({} tok) to transition to final answer",
                            thinking_tokens_used,
                            thinking_budget.unwrap_or(0),
                            elapsed,
                            closer,
                            close_toks.len()
                        );
                        if token_tx
                            .send(GeneratedToken {
                                text: close_emit,
                                token_id: *close_toks.last().unwrap_or(&0),
                                tok_per_sec,
                                is_eog: false,
                            })
                            .is_err()
                        {
                            break;
                        }
                        if n_generated >= max_tokens {
                            break;
                        }
                    } else {
                        tracing::warn!(
                            "Skipping thinking-budget close injection {:?}: empty tokens or insufficient KV headroom",
                            closer
                        );
                    }

                    let next_tok = sampler.sample(&mut session.ctx, -1);
                    if emit_and_check_stop(
                        next_tok,
                        &mut n_generated,
                        &mut generated_text,
                        &mut generated_token_ids,
                        &mut thinking_tokens_used,
                        thinking_budget_forced,
                        &mut force_close_seq,
                        &mut utf8_decoder,
                    ) {
                        stopped = true;
                    } else {
                        pending_token = Some(next_tok);
                    }
                    continue;
                }

                let remaining = (max_tokens - n_generated) as usize;
                let kv_room = (session.n_ctx as usize).saturating_sub(start_pos + 1);

                // Pause speculative multi-token drafting right before a thinking budget cap
                // so the close tag fires on the exact token boundary without overshoot.
                let near_thinking_budget = thinking_budget.map_or(false, |b| {
                    !thinking_budget_forced
                        && thinking_tokens_used.saturating_add(MAX_NGRAM_DRAFT as u32 + 2) >= b
                });

                // Attempt prompt-lookup n-gram speculative batch verification when enabled
                let draft = if speculative_enabled
                    && !near_thinking_budget
                    && remaining >= min_draft_len + 1
                    && kv_room >= min_draft_len + 1
                {
                    let max_d = MAX_NGRAM_DRAFT.min(remaining - 1).min(kv_room - 1);
                    find_ngram_draft(&session.tokens, tok, max_d)
                } else {
                    Vec::new()
                };

                if draft.len() >= min_draft_len {
                    let k = draft.len();
                    let hybrid_pre_state = if !can_in_place_trim {
                        session.ctx.save_state_to_memory().ok()
                    } else {
                        None
                    };
                    if !can_in_place_trim && hybrid_pre_state.is_none() {
                        // Fall back to standard single-token decode if snapshot unavailable
                        if let Err(e) = session.ctx.decode(&[tok]) {
                            decode_err = Some(e);
                            break;
                        }
                        session.tokens.push(tok);
                        let next_tok = sampler.sample(&mut session.ctx, -1);
                        if emit_and_check_stop(
                            next_tok,
                            &mut n_generated,
                            &mut generated_text,
                            &mut generated_token_ids,
                            &mut thinking_tokens_used,
                            thinking_budget_forced,
                            &mut force_close_seq,
                            &mut utf8_decoder,
                        ) {
                            stopped = true;
                        } else {
                            pending_token = Some(next_tok);
                        }
                        continue;
                    }

                    spec_drafted += k as u32;
                    let mut verify_batch = Vec::with_capacity(k + 1);
                    verify_batch.push(tok);
                    verify_batch.extend_from_slice(&draft);

                    if let Err(e) = session
                        .ctx
                        .decode_with_all_logits(&verify_batch, start_pos as i32)
                    {
                        decode_err = Some(e);
                        break;
                    }
                    // `tok` is now decoded into KV cache at `start_pos`
                    session.tokens.push(tok);

                    let mut all_matched = true;
                    let mut accepted_in_batch: Vec<i32> = vec![tok];
                    for (i, &draft_tok) in draft.iter().enumerate() {
                        let sampled = sampler.sample(&mut session.ctx, i as i32);
                        let should_stop = emit_and_check_stop(
                            sampled,
                            &mut n_generated,
                            &mut generated_text,
                            &mut generated_token_ids,
                            &mut thinking_tokens_used,
                            thinking_budget_forced,
                            &mut force_close_seq,
                            &mut utf8_decoder,
                        );
                        if sampled == draft_tok && !should_stop {
                            // Draft accepted — already decoded at `start_pos + 1 + i`
                            session.tokens.push(sampled);
                            accepted_in_batch.push(sampled);
                            spec_accepted += 1;
                        } else {
                            // Roll back rejected draft KV/recurrent slots
                            if can_in_place_trim {
                                let kept = session.ctx.trim_kv_to_prefix(session.tokens.len(), 0);
                                session.tokens.truncate(kept);
                            } else if let Some(ref pre_bytes) = hybrid_pre_state {
                                if !should_stop {
                                    session.ctx.clear_memory();
                                    if let Err(e) = session.ctx.load_state_from_memory(pre_bytes) {
                                        decode_err = Some(e);
                                        stopped = true;
                                        break;
                                    }
                                    // Replay ONLY the accepted tokens `[tok, d0, ..., d_{i-1}]`
                                    // so recurrent/DeltaNet state matches exact prefix position.
                                    if let Err(e) = session.ctx.decode(&accepted_in_batch) {
                                        decode_err = Some(e);
                                        stopped = true;
                                        break;
                                    }
                                }
                            }
                            all_matched = false;
                            if should_stop {
                                stopped = true;
                            } else {
                                pending_token = Some(sampled);
                            }
                            break;
                        }
                    }

                    if all_matched && !stopped {
                        // All `k` drafts matched — collect bonus token from logits[k]
                        let bonus = sampler.sample(&mut session.ctx, k as i32);
                        if emit_and_check_stop(
                            bonus,
                            &mut n_generated,
                            &mut generated_text,
                            &mut generated_token_ids,
                            &mut thinking_tokens_used,
                            thinking_budget_forced,
                            &mut force_close_seq,
                            &mut utf8_decoder,
                        ) {
                            stopped = true;
                        } else {
                            pending_token = Some(bonus);
                        }
                    }
                } else {
                    // Standard single-token decode path
                    if let Err(e) = session.ctx.decode(&[tok]) {
                        decode_err = Some(e);
                        break;
                    }
                    session.tokens.push(tok);

                    let next_tok = sampler.sample(&mut session.ctx, -1);
                    if emit_and_check_stop(
                        next_tok,
                        &mut n_generated,
                        &mut generated_text,
                        &mut generated_token_ids,
                        &mut thinking_tokens_used,
                        thinking_budget_forced,
                        &mut force_close_seq,
                        &mut utf8_decoder,
                    ) {
                        stopped = true;
                    } else {
                        pending_token = Some(next_tok);
                    }
                }
            }
        }
    }

    if let Some(e) = decode_err {
        // Destroy poisoned LlamaContext so the next request gets a fresh Metal backend
        loaded.cached_session = None;
        return Err(e);
    }

    let perf = loaded.cached_session.as_ref().unwrap().ctx.perf();
    let total_gen_time = gen_start.elapsed().as_secs_f64();
    let avg_tps = if total_gen_time > 0.0 {
        n_generated as f64 / total_gen_time
    } else {
        0.0
    };
    let summary_preview: String = generated_text.chars().take(160).collect();
    if spec_drafted > 0 {
        tracing::info!(
            "Generation finished: {} tokens in {:.2}s ({:.1} tok/s, prefill {:.2}s, n-gram spec {}/{} accepted [{:.0}%]) — start: {:?}",
            n_generated,
            total_gen_time,
            avg_tps,
            prompt_ms / 1000.0,
            spec_accepted,
            spec_drafted,
            (spec_accepted as f64 / spec_drafted as f64) * 100.0,
            summary_preview
        );
    } else {
        tracing::info!(
            "Generation finished: {} tokens in {:.2}s ({:.1} tok/s, prefill {:.2}s) — start: {:?}",
            n_generated,
            total_gen_time,
            avg_tps,
            prompt_ms / 1000.0,
            summary_preview
        );
    }

    Ok(GenerationResult {
        text: generated_text,
        tokens_generated: n_generated,
        prompt_tokens: effective_prompt_tokens,
        tok_per_sec_avg: avg_tps,
        prompt_eval_ms: prompt_ms,
        perf,
    })
}

/// Compute `(max_prompt_tokens, reserved_gen_tokens)` for a given context window
/// and requested `max_tokens`. Reserves enough KV slots for generation (at least
/// 512 tokens and up to 4096, capped at 25% of context so small contexts keep >=75%
/// for the prompt).
fn compute_prompt_budget(ctx_size: u32, requested_max_tokens: u32) -> (usize, u32) {
    let max_reserve = (ctx_size / 4).max(64).min(ctx_size.saturating_sub(1));
    let reserved_gen = requested_max_tokens.clamp(512, 4096).min(max_reserve);
    let max_prompt = ctx_size.saturating_sub(reserved_gen).max(1) as usize;
    (max_prompt, reserved_gen)
}

/// Truncate `tokens` to fit within `max_prompt_tokens`, preserving the leading
/// system/tools prefix `[0..sys_len]` when available (as long as at least half the
/// budget remains for the recent conversation) and dropping the oldest middle tokens
/// instead of amputating system instructions and tool schemas.
fn truncate_prompt_preserving_system<'a>(
    tokens: &'a [i32],
    sys_prefix_len: Option<usize>,
    max_prompt_tokens: usize,
) -> (std::borrow::Cow<'a, [i32]>, usize, usize) {
    if tokens.len() <= max_prompt_tokens {
        return (std::borrow::Cow::Borrowed(tokens), 0, 0);
    }
    let dropped = tokens.len() - max_prompt_tokens;
    if let Some(sys_len) = sys_prefix_len {
        if sys_len > 0 && sys_len <= max_prompt_tokens / 2 && sys_len < tokens.len() {
            let tail_budget = max_prompt_tokens - sys_len;
            let tail_start = tokens.len() - tail_budget;
            let mut out = Vec::with_capacity(max_prompt_tokens);
            out.extend_from_slice(&tokens[..sys_len]);
            out.extend_from_slice(&tokens[tail_start..]);
            return (std::borrow::Cow::Owned(out), sys_len, dropped);
        }
    }
    (
        std::borrow::Cow::Borrowed(&tokens[tokens.len() - max_prompt_tokens..]),
        0,
        dropped,
    )
}

/// Prompt-Lookup N-gram Speculative Drafter (0 MB extra VRAM).
///
/// Searches the recent token history backwards for the longest suffix n-gram
/// (4-gram, 3-gram, or 2-gram) ending with `last_token`, and returns up to
/// `max_draft` continuation tokens that immediately followed that occurrence.
/// Particularly effective for coding & tool-calling where identifiers, paths,
/// imports, and JSON schemas recur from the prompt and recent edits.
pub fn find_ngram_draft(history: &[i32], last_token: i32, max_draft: usize) -> Vec<i32> {
    if max_draft < 2 || history.len() < 4 {
        return Vec::new();
    }

    // Bound search window to the most recent 8,192 tokens so lookup stays <5µs
    let search_start = history.len().saturating_sub(8192);
    let window = &history[search_start..];
    let wlen = window.len();

    for n in [4usize, 3, 2] {
        let prefix_len = n - 1; // tokens from history before `last_token`
        if wlen < n + 2 {
            continue;
        }
        let suffix_prefix = &window[wlen - prefix_len..];

        // Scan backwards so the most recent matching context wins;
        // ensure at least 2 continuation tokens exist after the match.
        let max_start = wlen - n - 2;
        for pos in (0..=max_start).rev() {
            if window[pos + prefix_len] == last_token
                && &window[pos..pos + prefix_len] == suffix_prefix
            {
                let cont_start = pos + n;
                let cont_end = (cont_start + max_draft).min(wlen);
                let draft = &window[cont_start..cont_end];
                if draft.len() >= 2 {
                    return draft.to_vec();
                }
            }
        }
    }

    Vec::new()
}

/// Compute GPU budget for model weights (bytes) after reserving space for
/// KV cache and compute buffers within the Metal working set.
pub fn compute_gpu_budget(hw: &HardwareProfile, metadata: &ModelMetadata, context_length: u32) -> u64 {
    let raw_vram = hw.gpu.as_ref().map_or(0, |g| g.vram_bytes);
    let max_memory_limit = (hw.memory.total_bytes as f64 * 0.90) as u64;
    let gpu_working_set = raw_vram.min(max_memory_limit);

    // KV cache on GPU: for MLA models (like GLM-4 MoE Lite, DeepSeek), KV is compressed (576 dims per token)
    let arch_lower = metadata.architecture.to_lowercase();
    let is_mla = arch_lower.contains("glm4moe") || arch_lower.contains("deepseek2") || arch_lower.contains("deepseek3");

    let swa_full_forced = std::env::var("HYPURA_SWA_FULL")
        .ok()
        .map_or(false, |v| v == "1" || v.eq_ignore_ascii_case("true"));

    let raw_kv_on_gpu = if is_mla {
        // 576 bytes per layer * Q8_0 (1 byte/elem) * layers * context
        576 * metadata.num_layers as u64 * context_length as u64
    } else {
        let head_dim = if metadata.num_heads > 0 {
            metadata.embedding_dim as u64 / metadata.num_heads as u64
        } else {
            0
        };
        let bytes_per_layer_tok = 2 * metadata.num_kv_heads as u64 * head_dim * 2;
        // When `swa_full = false` (default) and GGUF metadata reports a sliding window smaller
        // than `context_length`, SWA layers only allocate `window + ubatch` cells instead of the
        // full context (e.g. Gemma 4 26B @ 48K: ~5.1 GiB -> ~212 MiB).
        if !swa_full_forced {
            if let Some(swa_win) = metadata.sliding_window.filter(|&w| w > 0 && w < context_length) {
                let swa_cells = (swa_win as u64 + 2048).min(context_length as u64);
                let (full_layers, swa_layers) = match metadata.full_attention_interval {
                    Some(iv) if iv > 1 => {
                        let full = ((metadata.num_layers / iv).max(1)) as u64;
                        let swa = (metadata.num_layers as u64).saturating_sub(full);
                        (full, swa)
                    }
                    _ => (0u64, metadata.num_layers as u64),
                };
                bytes_per_layer_tok * (full_layers * context_length as u64 + swa_layers * swa_cells)
            } else {
                bytes_per_layer_tok * metadata.num_layers as u64 * context_length as u64
            }
        } else {
            bytes_per_layer_tok * metadata.num_layers as u64 * context_length as u64
        }
    };

    // Prefer GGUF metadata (`ssm.*` / `recurrent_layers`, or `full_attention_interval > 1` without
    // SWA) over hardcoded architecture name substrings so new hybrid models work automatically.
    let is_linear_attn_hybrid = metadata.has_ssm_or_recurrent
        || (metadata.full_attention_interval.map_or(false, |iv| iv > 1)
            && metadata.sliding_window.is_none())
        || arch_lower.contains("qwen35")
        || arch_lower.contains("qwen3next")
        || arch_lower.contains("qwen4")
        || arch_lower.contains("nemotron_h")
        || arch_lower.contains("falcon-h1")
        || arch_lower.contains("granitehybrid")
        || arch_lower.contains("plamo2")
        || arch_lower.contains("delta")
        || arch_lower.contains("mamba")
        || arch_lower.contains("rwkv")
        || arch_lower.contains("jamba");

    // Scale GPU KV reservation by the auto-selected KV cache quantization (Q4_0 / Q8_0),
    // matching compute_tier_capacities and compute_kv_cache_plan in placement.rs.
    let kv_scale = if is_mla {
        1.0 // already compressed above
    } else if context_length >= 32768 || raw_kv_on_gpu > (4u64 << 30) {
        0.28 // Q4_0
    } else if context_length >= 16384 || raw_kv_on_gpu > (500 * (1 << 20)) {
        0.53 // Q8_0
    } else {
        1.0 // F16
    };
    // Linear-attention / Mamba hybrids (e.g. Qwen 3.5/3.8/4 with full_attention_interval=4,
    // Nemotron-H) only allocate KV cache on `1 / full_attention_interval` layers plus ~160 MiB
    // of fixed recurrent/conv state.
    let kv_on_gpu = if is_linear_attn_hybrid {
        let attn_frac = match metadata.full_attention_interval {
            Some(iv) if iv > 1 => (1.0 / iv as f64).max(0.15),
            _ => 0.28,
        };
        ((raw_kv_on_gpu as f64 * kv_scale * attn_frac) as u64) + 160 * 1024 * 1024
    } else {
        (raw_kv_on_gpu as f64 * kv_scale) as u64
    };

    let runtime_overhead: u64 = if hw.memory.total_bytes <= 24 * 1024 * 1024 * 1024 {
        // Scale Metal compute-buffer headroom by model complexity on 24 GB Macs:
        // - Looped architectures (e.g. inkling2_loop, 12k+ nodes) need ~3.6 GB.
        // - Deep/hybrid models (>48 layers, e.g. Qwen 3.8 27B 64L) need ~2.4 GB.
        // - Standard 24-48L models (Devstral 24B, Gemma 4 26B, Ministral 14B) only use ~300-600 MiB
        //   of Metal compute buffer, so 1.8 GB headroom leaves +1.8 GB more VRAM to stay 100% on GPU.
        if arch_lower.contains("loop") {
            3600 * 1024 * 1024
        } else if metadata.num_layers > 48 || is_linear_attn_hybrid {
            2400 * 1024 * 1024
        } else {
            1800 * 1024 * 1024
        }
    } else {
        3800 * 1024 * 1024
    };

    gpu_working_set
        .saturating_sub(kv_on_gpu)
        .saturating_sub(runtime_overhead)
}

/// Derive `n_gpu_layers` from a PlacementPlan.
///
/// In expert-streaming mode, expert tensors are on the Hypura NVMe buffer (not Metal),
/// so they don't count against GPU working set or the NVMe-layer cutoff. All layers
/// can be offloaded to Metal — the eval_callback loads expert data on demand.
///
/// In other modes, caps at the minimum of:
/// 1. The first NVMe layer (layers with NVMe tensors must stay on CPU)
/// 2. The GPU working set capacity
pub fn gpu_layers_from_placement(
    plan: &PlacementPlan,
    gguf: &GgufFile,
    gpu_budget_bytes: u64,
) -> i32 {
    let is_looped_arch = gguf
        .get_string("general.architecture")
        .map_or(false, |a| a.contains("loop"));

    // SparseMoeMmap: if model fits entirely in GPU, offload all layers. If not,
    // offload as many layers as fit in the GPU budget rather than falling back to CPU-only (ngl=0).
    if plan.inference_mode == InferenceMode::SparseMoeMmap {
        let total_bytes = gguf.total_tensor_bytes();
        if total_bytes <= gpu_budget_bytes {
            if is_looped_arch {
                return 999; // Looped models expand physical layers into more logical layers in llama.cpp
            }
            let max_layer = gguf.tensors.iter().filter_map(|t| t.layer_index).max().unwrap_or(0);
            return max_layer as i32 + 1 + 1; // all layers + output
        }
        // Fall through to compute max fitting layers within gpu_budget_bytes below
    }

    let expert_streaming = plan.inference_mode == InferenceMode::ExpertStreaming;
    let dense_ffn_streaming = plan.inference_mode == InferenceMode::DenseFfnStreaming;
    let mut max_layer: i32 = -1;
    let mut first_nvme_layer: Option<u32> = None;

    // Compute per-layer sizes (excluding streamed tensors from GPU budget)
    let mut layer_sizes: std::collections::BTreeMap<u32, u64> = std::collections::BTreeMap::new();

    for t in &gguf.tensors {
        if let Some(layer_idx) = t.layer_index {
            max_layer = max_layer.max(layer_idx as i32);

            // In streaming modes, NVMe-streamed tensors go to the Hypura pool buffer,
            // not Metal shared buffers — don't count them for GPU budget/NVMe cutoff.
            // Hybrid ExpertStreaming keeps GPU-assigned MoE experts on Metal while
            // overriding only NVMe-assigned experts to Hypura_NVMe.
            if expert_streaming {
                let role = TensorRole::from_name(&t.name);
                if matches!(role, TensorRole::MoeFusedExperts)
                    && plan.tier_assignments.get(&t.name) == Some(&StorageTier::Nvme)
                {
                    continue;
                }
            }
            if dense_ffn_streaming {
                let role = TensorRole::from_name(&t.name);
                if matches!(role, TensorRole::FfnGate | TensorRole::FfnUp | TensorRole::FfnDown) {
                    continue;
                }
            }

            *layer_sizes.entry(layer_idx).or_default() += t.size_bytes;
            if plan.tier_assignments.get(&t.name) == Some(&StorageTier::Nvme) {
                first_nvme_layer = Some(match first_nvme_layer {
                    Some(existing) => existing.min(layer_idx),
                    None => layer_idx,
                });
            }
        }
    }

    if max_layer < 0 {
        return 0;
    }

    // Cap by NVMe cutoff (layers with NVMe tensors must stay on CPU)
    let from_plan = match first_nvme_layer {
        Some(nvme_start) => nvme_start as i32,
        None => max_layer + 1 + 1,
    };

    let total_layer_bytes: u64 = layer_sizes.values().sum();
    let non_layer_gpu_size: u64 = gguf
        .tensors
        .iter()
        .filter(|t| {
            t.layer_index.is_none()
                && !matches!(TensorRole::from_name(&t.name), TensorRole::NgramEmbedding)
        })
        .map(|t| t.size_bytes)
        .sum();

    // If all repeating layers + non-layer tensors fit in the GPU budget, offload everything (+1 for output).
    if total_layer_bytes.saturating_add(non_layer_gpu_size) <= gpu_budget_bytes {
        if is_looped_arch && first_nvme_layer.is_none() {
            return 999; // Offload all expanded logical layers (e.g. 49/49 for inkling2_loop)
        }
        return from_plan.min(max_layer + 1 + 1);
    }

    // Partial GPU offload: `select_partial_offload_strategy` (`MmapWithCpuOutputOverride`) keeps
    // `output.weight`, `output_norm.weight`, and `token_embd.weight` on CPU so they consume 0 bytes
    // of Metal buffer memory. Sum repeating layers from the top (`max_layer` down to `0`, matching
    // `llama.cpp`'s `i_gpu_start..=max_layer` assignment order) up to `gpu_budget_bytes`.
    let mut cumulative: u64 = 0;
    let mut fitting_repeating: i32 = 0;
    for (&_layer_idx, &size) in layer_sizes.iter().rev() {
        if cumulative.saturating_add(size) <= gpu_budget_bytes {
            cumulative += size;
            fitting_repeating += 1;
        } else {
            break;
        }
    }

    // In `llama.cpp`, `n_gpu_layers` includes the output slot (`i_gpu_start = num_layers + 1 - ngl`),
    // so `fitting_repeating + 1` offloads `fitting_repeating` repeating layers while our CPU buffer
    // override keeps the non-fitting output / tied-embedding tensor on CPU.
    let from_capacity = if fitting_repeating > 0 {
        (fitting_repeating + 1).min(max_layer + 2)
    } else {
        0
    };

    from_plan.min(from_capacity)
}

/// Run inference on a blocking thread. Streams tokens via `token_tx`.
pub fn generate_blocking(
    model_path: &Path,
    prompt: &str,
    config: &InferenceConfig,
    n_gpu_layers: i32,
    token_tx: mpsc::UnboundedSender<GeneratedToken>,
    telemetry: Arc<TelemetryEmitter>,
) -> anyhow::Result<GenerationResult> {
    let _backend = LlamaBackend::init();

    let model = LlamaModel::load(model_path, n_gpu_layers, true)?;
    let mut ctx = LlamaContext::new(&model, config.n_ctx, config.n_batch, config.n_threads)?;
    let mut sampler = LlamaSampler::new_with_model(&config.sampling, &model);

    // Tokenize prompt
    let tokens = model.tokenize(prompt, true, true);
    let prompt_len = tokens.len() as u32;
    anyhow::ensure!(!tokens.is_empty(), "Prompt tokenized to zero tokens");

    // Process prompt
    let prompt_start = Instant::now();
    // Decode in batches if prompt is longer than n_batch
    let batch_size = config.n_batch as usize;
    for chunk in tokens.chunks(batch_size) {
        ctx.decode(chunk)?;
    }
    let prompt_ms = prompt_start.elapsed().as_secs_f64() * 1000.0;

    // Generation loop
    let mut generated_text = if prompt.ends_with("<think>\n") {
        "<think>\n".to_string()
    } else {
        String::new()
    };
    let mut n_generated: u32 = 0;
    let loop_window = loop_detect_window();
    let mut generated_token_ids: Vec<i32> = Vec::with_capacity(256);
    let mut utf8_decoder = Utf8TokenDecoder::new();
    let gen_start = Instant::now();

    for _ in 0..config.sampling.max_tokens {
        let token_id = sampler.sample(&mut ctx, -1);
        let is_eog = model.is_eog(token_id);
        let is_control = model.is_control(token_id);
        let raw_bytes = model.token_to_bytes(token_id);
        let mut piece = utf8_decoder.push_bytes(&raw_bytes);
        if is_eog {
            let tail = utf8_decoder.flush();
            if !tail.is_empty() {
                piece.push_str(&tail);
            }
        }

        n_generated += 1;
        generated_token_ids.push(token_id);
        generated_text.push_str(&piece);

        let elapsed = gen_start.elapsed().as_secs_f64();
        let tok_per_sec = if elapsed > 0.0 {
            n_generated as f64 / elapsed
        } else {
            0.0
        };

        telemetry.emit(TelemetryEvent::TokenGenerated {
            tok_per_sec,
            token: piece.clone(),
        });

        let gen_token = GeneratedToken {
            text: piece.clone(),
            token_id,
            tok_per_sec,
            is_eog,
        };

        if token_tx.send(gen_token).is_err() {
            break;
        }

        if is_eog {
            break;
        }

        if is_control
            && (piece.contains("end")
                || piece.contains("im_end")
                || piece.contains("eot")
                || piece.contains("stop")
                || piece.contains("start_of_role")
                || piece.contains("im_start")
                || piece.contains("INST"))
        {
            break;
        }

        if should_stop_early(&generated_text, &config.sampling.stop_sequences) {
            break;
        }

        if loop_window > 0 && (n_generated % 16 == 0) {
            if let Some(period) = detect_degenerate_repetition_loop(&generated_token_ids, loop_window) {
                tracing::warn!(
                    "Detected degenerate repetition loop (period={} tokens over {} trailing tokens) at token #{}; stopping generation early",
                    period,
                    loop_window,
                    n_generated
                );
                break;
            }
        }

        ctx.decode(&[token_id])?;
    }

    let perf = ctx.perf();
    let total_gen_time = gen_start.elapsed().as_secs_f64();
    let avg_tps = if total_gen_time > 0.0 {
        n_generated as f64 / total_gen_time
    } else {
        0.0
    };

    Ok(GenerationResult {
        text: generated_text,
        tokens_generated: n_generated,
        prompt_tokens: prompt_len,
        tok_per_sec_avg: avg_tps,
        prompt_eval_ms: prompt_ms,
        perf,
    })
}

/// Run inference with NVMe-aware tensor scheduling.
/// Uses custom buffer type for NVMe-tier tensors + cb_eval for layer tracking.
pub fn generate_with_nvme_scheduling(
    model_path: &Path,
    prompt: &str,
    config: &InferenceConfig,
    n_gpu_layers: i32,
    plan: &PlacementPlan,
    gguf: &GgufFile,
    token_tx: mpsc::UnboundedSender<GeneratedToken>,
    telemetry: Arc<TelemetryEmitter>,
) -> anyhow::Result<GenerationResult> {
    let _backend = LlamaBackend::init();

    // Check if there are any NVMe tensors
    let has_nvme = !gguf.is_split()
        && plan
            .tier_assignments
            .values()
            .any(|t| *t == StorageTier::Nvme);

    if !has_nvme {
        let mut loaded = load_model(model_path, config, n_gpu_layers, plan, gguf)?;
        return generate_from_loaded(
            &mut loaded,
            GenerateFromLoadedParams {
                prompt,
                sampling: &config.sampling,
                token_tx,
                telemetry,
                images: &[],
                progress_tx: None,
            },
        );
    }

    // Create custom buffer type for NVMe-tier tensors
    let controller = HypuraBuftController::new(model_path, gguf);
    let (_patterns, overrides) =
        build_override_patterns(plan, gguf, controller.buft_ptr(), n_gpu_layers);

    let nvme_count = plan
        .tier_assignments
        .values()
        .filter(|t| **t == StorageTier::Nvme)
        .count();
    tracing::info!("NVMe scheduling: {nvme_count} tensors on custom buffer type");

    // Expert/dense-FFN streaming: use_mmap=false so Metal creates individual GPU buffers
    // for resident tensors instead of one giant MTLBuffer for the entire model file.
    let use_mmap = !matches!(
        plan.inference_mode,
        InferenceMode::ExpertStreaming | InferenceMode::DenseFfnStreaming
    );

    // Dense FFN streaming: redirect FFN tensor fread to a small scratch buffer during
    // model loading. Without this, fread commits ~22 GB of anonymous mmap pages for
    // FFN tensors, causing OOM on 32 GB machines.
    if plan.inference_mode == InferenceMode::DenseFfnStreaming {
        controller.enable_dense_ffn_scratch(gguf);
    }

    let model = LlamaModel::load_with_overrides(
        model_path,
        n_gpu_layers,
        use_mmap,
        overrides.as_ptr(),
    )?;

    // Build prefetch state with layer groupings and file offsets
    let num_layers = model.n_layers() as u32;

    // Determine which layers are NVMe (released after use) vs RAM (loaded once, kept)
    let nvme_layers: std::collections::HashSet<u32> = gguf
        .tensors
        .iter()
        .filter(|t| plan.tier_assignments.get(&t.name) == Some(&StorageTier::Nvme))
        .filter_map(|t| t.layer_index)
        .collect();

    let prefetch_state = controller.build_prefetch_state(gguf, num_layers, nvme_layers);

    // Determine if NVMe layers can stay resident in physical memory.
    // When the NVMe spill is modest relative to total RAM, we keep NVMe-tier data
    // loaded after the first forward pass — eliminating all NVMe I/O for subsequent
    // tokens. This is the key optimization for "barely overflows" models like
    // Mixtral 30.9GB on 32GB: the 2GB NVMe spill stays resident, so only the first
    // forward pass incurs NVMe I/O.
    let total_ram = total_physical_memory();
    let nvme_bytes: u64 = gguf
        .tensors
        .iter()
        .filter(|t| plan.tier_assignments.get(&t.name) == Some(&StorageTier::Nvme))
        .map(|t| t.size_bytes)
        .sum();
    // Keep-resident mode: keep NVMe data loaded after the first forward pass,
    // eliminating all NVMe I/O for subsequent tokens.
    //
    // Estimate actual committed memory: GPU layers via mmap commit ~60% of their
    // size on Apple Silicon (demand paging), our buffer commits its full allocation,
    // plus ~2.5 GB for KV cache + Metal overhead.
    //
    // Keep-resident when: estimated_committed + nvme_bytes fits in RAM with 4 GB
    // headroom for page cache. This lets small-spill models (Mixtral 2 GB on 32 GB)
    // stay resident while large-spill models (Llama 70B, 16 GB NVMe) use streaming.
    let model_total_bytes = gguf.total_tensor_bytes();
    let buffer_bytes: u64 = gguf
        .tensors
        .iter()
        .filter(|t| {
            let tier = plan.tier_assignments.get(&t.name);
            tier == Some(&StorageTier::Nvme) || tier == Some(&StorageTier::Ram)
        })
        .map(|t| t.size_bytes)
        .sum();
    let gpu_bytes = model_total_bytes.saturating_sub(buffer_bytes);
    let gpu_committed_estimate = gpu_bytes * 60 / 100; // ~60% committed via mmap
    let runtime_overhead: u64 = 5 * (1 << 29); // ~2.5 GB for KV cache + Metal
    let estimated_committed = gpu_committed_estimate + buffer_bytes + runtime_overhead;
    let headroom: u64 = 4 * (1 << 30); // 4 GB for page cache + system

    let keep_resident = nvme_bytes > 0
        && (estimated_committed + nvme_bytes) <= total_ram.saturating_sub(headroom);

    // Preloading is separate: only preload when estimated committed memory
    // (including all buffer layers pre-loaded) fits with 6 GB headroom.
    let should_preload = keep_resident
        && (estimated_committed + nvme_bytes) <= total_ram.saturating_sub(6 * (1 << 30));

    if keep_resident {
        tracing::info!(
            "NVMe keep-resident mode: {:.2} GB NVMe spill, est. committed {:.1}/{:.1} GB",
            nvme_bytes as f64 / (1u64 << 30) as f64,
            (estimated_committed + nvme_bytes) as f64 / (1u64 << 30) as f64,
            total_ram as f64 / (1u64 << 30) as f64,
        );
    } else if nvme_bytes > 0 {
        tracing::info!(
            "NVMe streaming mode: {:.2} GB NVMe spill, est. committed {:.1} GB + {:.1} GB NVMe > {:.1} GB limit",
            nvme_bytes as f64 / (1u64 << 30) as f64,
            estimated_committed as f64 / (1u64 << 30) as f64,
            nvme_bytes as f64 / (1u64 << 30) as f64,
            total_ram.saturating_sub(headroom) as f64 / (1u64 << 30) as f64,
        );
    }
    let expert_streaming = plan.inference_mode == InferenceMode::ExpertStreaming;
    let dense_ffn_streaming = plan.inference_mode == InferenceMode::DenseFfnStreaming;
    let any_streaming = expert_streaming || dense_ffn_streaming;

    // Unified memory budget for pool sizing and residency decisions.
    // Streaming modes use use_mmap=false → GPU tensors 100% committed.
    let metadata_for_budget = ModelMetadata::from_gguf(gguf).ok();
    let head_dim = metadata_for_budget
        .as_ref()
        .map(|m| {
            if m.num_heads > 0 {
                m.embedding_dim as u64 / m.num_heads as u64
            } else {
                0
            }
        })
        .unwrap_or(0);
    let num_kv_heads = metadata_for_budget
        .as_ref()
        .map(|m| m.num_kv_heads)
        .unwrap_or(0);

    let memory_budget = MemoryBudget::compute(
        total_ram,
        gpu_bytes,
        !any_streaming, // use_mmap=false for streaming modes
        num_layers,
        num_kv_heads,
        head_dim,
        config.n_ctx,
        plan.kv_cache_plan.kv_quantization,
    );

    tracing::info!(
        "Memory budget: {:.1} GB committed ({:.1} GPU + {:.1} KV + {:.1} Metal + {:.1} OS), {:.1} GB available",
        memory_budget.total_committed as f64 / 1e9,
        memory_budget.gpu_committed as f64 / 1e9,
        memory_budget.kv_cache_bytes as f64 / 1e9,
        memory_budget.metal_overhead as f64 / 1e9,
        memory_budget.os_overhead as f64 / 1e9,
        memory_budget.available as f64 / 1e9,
    );

    if expert_streaming {
        // Expert-streaming: non-expert tensors on GPU/Metal, experts on NVMe buffer.
        let num_experts = gguf.get_u32("expert_count").unwrap_or(8);
        // Dynamic pool slots: each slot = largest fused expert tensor (~385 MB for Mixtral).
        // Min 6 (2 layers × 3 tensors), max 18 (6 layers).
        let expert_slot_size = gguf
            .tensors
            .iter()
            .filter(|t| matches!(TensorRole::from_name(&t.name), TensorRole::MoeFusedExperts))
            .map(|t| t.size_bytes)
            .max()
            .unwrap_or(1);
        let total_fused_tensors: usize =
            prefetch_state.expert_layouts.values().map(|v| v.len()).sum();
        let num_slots = if total_fused_tensors > 0 {
            total_fused_tensors
        } else {
            memory_budget.pool_slots(expert_slot_size, 6, 18)
        };
        let pool = controller.activate_expert_pool(gguf, num_experts, num_slots)?;
        let physical_cache_budget = ((memory_budget.available as f64) * 0.65) as u64;
        let cache_entries = prefetch_state.configure_expert_cache_budget(physical_cache_budget);
        tracing::info!(
            "Expert-streaming mode: {:.2} GB expert tensors on NVMe, {} virtual slots ({:.1} GB physical cache budget, {} slices), {:.1} GB available",
            nvme_bytes as f64 / (1u64 << 30) as f64,
            pool.num_slots,
            physical_cache_budget as f64 / 1e9,
            cache_entries,
            memory_budget.available as f64 / 1e9,
        );

        *prefetch_state.buffer_base.lock().unwrap() = std::ptr::null_mut();
        *prefetch_state.expert_pool.lock().unwrap() = Some(pool);
        let tensor_ptrs = controller.take_tensor_ptrs();
        let state_mut = unsafe {
            &mut *(Arc::as_ptr(&prefetch_state) as *mut PrefetchState)
        };
        state_mut.fused_tensor_ptrs = tensor_ptrs;
        prefetch_state.preallocate_virtual_pool_slots();

        prefetch_state
            .expert_streaming
            .store(true, std::sync::atomic::Ordering::Relaxed);
    } else if dense_ffn_streaming {
        // Dense FFN-streaming: attention+norms on GPU, FFN on NVMe pool buffer.
        // Dynamic pool slots: each slot = largest FFN tensor (~193 MB for Llama 70B).
        // Min 6 (2 layers × 3 tensors), max 24 (8 layers).
        let ffn_slot_size = gguf
            .tensors
            .iter()
            .filter(|t| {
                matches!(
                    TensorRole::from_name(&t.name),
                    TensorRole::FfnGate | TensorRole::FfnUp | TensorRole::FfnDown
                )
            })
            .map(|t| t.size_bytes)
            .max()
            .unwrap_or(1);
        let num_slots = memory_budget.pool_slots(ffn_slot_size, 6, 24);
        let pool = controller.activate_dense_ffn_pool(gguf, num_slots)?;
        let _memory_budget = memory_budget.with_pool(pool.pool_size as u64);
        tracing::info!(
            "Dense FFN-streaming mode: {:.2} GB FFN tensors on NVMe, {:.0} MB pool ({} slots), {:.1} GB available",
            nvme_bytes as f64 / (1u64 << 30) as f64,
            pool.pool_size as f64 / 1e6,
            pool.num_slots,
            _memory_budget.available as f64 / 1e9,
        );

        // Prefetch lookahead = (pool_slots / 3) - 1 (reserve current layer)
        let lookahead = ((num_slots / 3).saturating_sub(1)).max(1) as u32;
        *prefetch_state.buffer_base.lock().unwrap() = std::ptr::null_mut();
        *prefetch_state.expert_pool.lock().unwrap() = Some(pool);
        let tensor_ptrs = controller.take_tensor_ptrs();
        let state_mut = unsafe {
            &mut *(Arc::as_ptr(&prefetch_state) as *mut PrefetchState)
        };
        state_mut.fused_tensor_ptrs = tensor_ptrs;
        state_mut.dense_ffn_lookahead = lookahead;

        prefetch_state
            .dense_ffn_streaming
            .store(true, std::sync::atomic::Ordering::Relaxed);
    } else {
        prefetch_state
            .keep_nvme_resident
            .store(keep_resident, std::sync::atomic::Ordering::Relaxed);
    }

    // Start multi-threaded I/O pool (opens per-worker F_NOCACHE fds)
    let num_io_workers = (num_performance_cores() as usize / 2).clamp(2, 4);
    prefetch_state.start_io_pool(num_io_workers)?;

    // Only preload when the full model fits with 6 GB headroom.
    // For "barely overflows" models (Mixtral on 32GB), skip preloading —
    // layers will be loaded lazily via ensure_layer_loaded on first use,
    // then kept resident (not released) for subsequent tokens.
    // Expert-streaming never preloads — experts are loaded on demand.
    let any_streaming = expert_streaming || dense_ffn_streaming;
    if !any_streaming && should_preload {
        prefetch_state.preload_ram_layers();
    } else if keep_resident && !any_streaming {
        tracing::info!(
            "Skipping preload: model {:.1} GB exceeds preload threshold {:.1} GB (will load lazily)",
            model_total_bytes as f64 / (1u64 << 30) as f64,
            (total_ram.saturating_sub(6 * (1 << 30))) as f64 / (1u64 << 30) as f64,
        );
    }

    let nvme_tensor_count = prefetch_state.tensor_map.len();
    let nvme_layer_count = prefetch_state.layer_regions.len();
    tracing::info!(
        "Prefetch state: {nvme_tensor_count} tensors across {nvme_layer_count} layers"
    );

    // Pass PrefetchState to cb_eval callback
    let state_ptr = Arc::into_raw(prefetch_state.clone()) as *mut std::ffi::c_void;

    let kv_quant = plan.kv_cache_plan.kv_quantization;
    // Expert-streaming with use_mmap=false + pool buffer keeps Metal working set small
    // enough for full batch size. No n_batch reduction needed.
    let effective_batch = config.n_batch;
    let mut ctx = LlamaContext::new_with_callback_and_kv(
        &model,
        config.n_ctx,
        effective_batch,
        config.n_threads,
        Some(eval_callback),
        state_ptr,
        kv_quant,
    )?;

    let mut sampler = LlamaSampler::new_with_model(&config.sampling, &model);

    // KV cache manager for windowed compaction (Phase 3b)
    let mut kv_manager = if plan.kv_cache_plan.warm_window_tokens > 0 {
        Some(crate::cache::kv_cache::KvCacheManager::new(
            plan.kv_cache_plan.hot_window_tokens,
        ))
    } else {
        None
    };

    // Tokenize prompt
    let tokens = model.tokenize(prompt, true, true);
    let prompt_len = tokens.len() as u32;
    anyhow::ensure!(!tokens.is_empty(), "Prompt tokenized to zero tokens");

    // Enable I/O tracing for streaming/expert-streaming diagnostics.
    if !keep_resident || any_streaming {
        prefetch_state.enable_trace();
    }

    // Hybrid residency: keep first N layers' FFN permanently in RAM.
    // Uses the unified MemoryBudget (already accounts for GPU, KV, Metal, OS, pool).
    if dense_ffn_streaming {
        let pool_size = prefetch_state
            .expert_pool
            .lock()
            .unwrap()
            .as_ref()
            .map_or(0, |p| p.pool_size as u64);
        let budget = MemoryBudget::compute(
            total_ram,
            gpu_bytes,
            false, // use_mmap=false for dense FFN streaming
            num_layers,
            num_kv_heads,
            head_dim,
            config.n_ctx,
            plan.kv_cache_plan.kv_quantization,
        )
        .with_pool(pool_size);
        let resident_budget = budget.available;

        // Compute per-layer FFN size from first layer with layouts
        let per_layer_ffn: u64 = prefetch_state
            .dense_ffn_layouts
            .values()
            .next()
            .map(|layouts| layouts.iter().map(|l| l.size as u64).sum())
            .unwrap_or(0);

        if per_layer_ffn > 0 {
            let max_resident = (resident_budget / per_layer_ffn) as u32;
            // Cap conservatively: Metal needs significant headroom for compute
            // buffers, KV cache, and page cache. On 32 GB M1 Max, 10+ resident
            // layers causes memory pressure that slows Metal compute more than
            // the I/O savings. Scale with available memory.
            let num_resident = max_resident.min(num_layers / 4);
            // Only activate residency when available memory is >50% of total RAM.
            // On 32 GB M1 Max, residency causes memory pressure that slows Metal
            // compute more than the I/O savings. Needs 64 GB+ to be beneficial.
            // Residency needs abundant headroom — Metal compute buffers, KV cache,
            // and page cache all compete with resident data. On 32 GB, even 7 GB
            // of resident data causes measurable compute slowdown.
            let min_available_for_residency = total_ram * 75 / 100;
            if num_resident >= 4 && budget.available > min_available_for_residency {
                if let Some((base, size, layers, offsets)) =
                    prefetch_state.activate_resident_ffn(num_resident)
                {
                    let state_mut = unsafe {
                        &mut *(Arc::as_ptr(&prefetch_state) as *mut PrefetchState)
                    };
                    state_mut.resident_ffn_base = base;
                    state_mut.resident_ffn_size = size;
                    state_mut.resident_ffn_layers = layers;
                    state_mut.resident_ffn_offsets = offsets;
                }
            }
        }
    }

    // Eagerly prefetch NVMe layers before the first forward pass.
    if expert_streaming {
        prefetch_state.warm_cache_from_coactivation();
    } else if dense_ffn_streaming {
        // Pre-load the first streaming layers' FFN data so the initial eval_callback
        // doesn't stall. Skip resident layers (already loaded).
        let first_streaming = prefetch_state.resident_ffn_layers.len() as u32;
        for layer in first_streaming..(first_streaming + 4).min(num_layers) {
            if prefetch_state.dense_ffn_layouts.contains_key(&layer) {
                prefetch_state.prefetch_dense_ffn(layer);
            }
        }
    } else {
        prefetch_state.prefetch_all_nvme();
    }

    if keep_resident && !any_streaming {
        // Keep-resident mode: disable the eval callback immediately. Layer data
        // is provided by llama.cpp's own mmap mechanism (use_mmap=true) — our
        // buffer's posix_memalign pages are overlaid with mmap file pages during
        // model loading. Calling pread would REPLACE these efficient file-backed
        // pages with anonymous pages, increasing memory pressure.
        //
        // The prefetch_all_nvme above still runs to ensure NVMe layers are loaded
        // via pread (those might not have mmap pages committed). The callback is
        // disabled so it won't block the forward pass.
        tracing::info!("Keep-resident mode; disabling eval callback");
        prefetch_state
            .prefetch_enabled
            .store(false, std::sync::atomic::Ordering::Relaxed);
    }

    // Process prompt
    let prompt_start = Instant::now();
    let prompt_batch = effective_batch as usize;
    for chunk in tokens.chunks(prompt_batch) {
        ctx.decode(chunk)?;
    }
    let prompt_ms = prompt_start.elapsed().as_secs_f64() * 1000.0;

    // Set KV cache manager position after prompt processing
    if let Some(ref mut kv_mgr) = kv_manager {
        kv_mgr.set_position(prompt_len);
    }

    // Generation loop with active prefetch/release
    let mut generated_text = String::new();
    let mut n_generated: u32 = 0;
    let loop_window = loop_detect_window();
    let mut generated_token_ids: Vec<i32> = Vec::with_capacity(256);
    let mut utf8_decoder = Utf8TokenDecoder::new();
    let gen_start = Instant::now();

    for _ in 0..config.sampling.max_tokens {
        let token_id = sampler.sample(&mut ctx, -1);
        let is_eog = model.is_eog(token_id);
        let is_control = model.is_control(token_id);
        let raw_bytes = model.token_to_bytes(token_id);
        let mut piece = utf8_decoder.push_bytes(&raw_bytes);
        if is_eog {
            let tail = utf8_decoder.flush();
            if !tail.is_empty() {
                piece.push_str(&tail);
            }
        }

        n_generated += 1;
        generated_token_ids.push(token_id);
        generated_text.push_str(&piece);

        let elapsed = gen_start.elapsed().as_secs_f64();
        let tok_per_sec = if elapsed > 0.0 {
            n_generated as f64 / elapsed
        } else {
            0.0
        };

        telemetry.emit(TelemetryEvent::TokenGenerated {
            tok_per_sec,
            token: piece.clone(),
        });

        if token_tx
            .send(GeneratedToken {
                text: piece.clone(),
                token_id,
                tok_per_sec,
                is_eog,
            })
            .is_err()
        {
            break;
        }

        if is_eog {
            break;
        }

        if is_control
            && (piece.contains("end")
                || piece.contains("im_end")
                || piece.contains("eot")
                || piece.contains("stop")
                || piece.contains("start_of_role")
                || piece.contains("im_start")
                || piece.contains("INST"))
        {
            break;
        }

        if should_stop_early(&generated_text, &config.sampling.stop_sequences) {
            break;
        }

        if loop_window > 0 && (n_generated % 16 == 0) {
            if let Some(period) = detect_degenerate_repetition_loop(&generated_token_ids, loop_window) {
                tracing::warn!(
                    "Detected degenerate repetition loop (period={} tokens over {} trailing tokens) at token #{}; stopping generation early",
                    period,
                    loop_window,
                    n_generated
                );
                break;
            }
        }

        // KV cache compaction for long-context inference
        if let Some(ref mut kv_mgr) = kv_manager {
            kv_mgr.advance(&ctx);
        }

        // In standard streaming mode, request NVMe layers before next forward pass.
        // Keep-resident and expert-streaming modes don't need this — keep-resident
        // has all data loaded, expert-streaming loads experts via eval_callback.
        if !keep_resident && !any_streaming {
            prefetch_state.prefetch_all_nvme();
        }

        // Dense FFN-streaming: pre-submit early STREAMING layer prefetches before the
        // next forward pass. At the token boundary, the I/O pipe goes idle. Priming
        // the first streaming layers keeps the pipe busy through the sampling gap.
        // Resident layers are skipped (always ready).
        if dense_ffn_streaming {
            let first_streaming = prefetch_state.resident_ffn_layers.len() as u32;
            let status = prefetch_state.layer_status.lock().unwrap();
            let mut to_prefetch = Vec::new();
            for layer in first_streaming..(first_streaming + 4).min(num_layers) {
                if !prefetch_state.dense_ffn_layouts.contains_key(&layer) {
                    continue;
                }
                let s = status.get(&layer).copied();
                if s != Some(LayerStatus::Loaded) && s != Some(LayerStatus::Loading) {
                    to_prefetch.push(layer);
                }
            }
            drop(status);
            for layer in to_prefetch {
                prefetch_state.prefetch_dense_ffn(layer);
            }
        }

        let decode_start = std::time::Instant::now();
        ctx.decode(&[token_id])?;
        let decode_ms = decode_start.elapsed().as_secs_f64() * 1000.0;
        prefetch_state.record_decode(decode_ms);
    }

    // Print I/O trace summary (streaming mode only)
    prefetch_state.print_trace_summary();

    // Stop I/O pool and clean up
    prefetch_state.stop_io_pool();

    // Clean up the Arc we leaked into the callback
    unsafe {
        Arc::from_raw(state_ptr as *const PrefetchState);
    }

    let perf = ctx.perf();
    let total_gen_time = gen_start.elapsed().as_secs_f64();
    let avg_tps = if total_gen_time > 0.0 {
        n_generated as f64 / total_gen_time
    } else {
        0.0
    };

    Ok(GenerationResult {
        text: generated_text,
        tokens_generated: n_generated,
        prompt_tokens: prompt_len,
        tok_per_sec_avg: avg_tps,
        prompt_eval_ms: prompt_ms,
        perf,
    })
}

/// Query total physical RAM via sysctl (macOS).
fn total_physical_memory() -> u64 {
    unsafe {
        let mut size: u64 = 0;
        let mut len = std::mem::size_of::<u64>();
        let name = b"hw.memsize\0";
        libc::sysctlbyname(
            name.as_ptr() as *const i8,
            &mut size as *mut u64 as *mut libc::c_void,
            &mut len as *mut usize,
            std::ptr::null_mut(),
            0,
        );
        if size == 0 { 32 * (1 << 30) } else { size }
    }
}

fn num_performance_cores() -> i32 {
    crate::profiler::cpu::sysctl_u32("hw.perflevel0.logicalcpu")
        .map(|n| n as i32)
        .unwrap_or_else(|_| {
            std::thread::available_parallelism()
                .map(|n| (n.get() / 2).max(1) as i32)
                .unwrap_or(4)
        })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    use crate::model::gguf::{GgmlType, TensorInfo};

    fn make_gguf(layers: u32, tensors_per_layer: u32) -> GgufFile {
        let mut tensors = Vec::new();
        for l in 0..layers {
            for i in 0..tensors_per_layer {
                let name = format!("blk.{l}.tensor_{i}.weight");
                tensors.push(TensorInfo {
                    name,
                    dimensions: vec![4096, 4096],
                    dtype: GgmlType::Q4K,
                    offset: 0,
                    size_bytes: 1 << 26,
                    layer_index: Some(l),
                });
            }
        }
        GgufFile {
            version: 3,
            metadata: Default::default(),
            tensors,
            data_offset: 0,
        }
    }

    fn make_plan(assignments: HashMap<String, StorageTier>) -> PlacementPlan {
        PlacementPlan {
            model_id: "test".into(),
            hardware_profile_hash: "".into(),
            tier_assignments: assignments,
            prefetch_schedule: PrefetchSchedule { layer_prefetches: vec![] },
            estimated_tok_per_sec: 0.0,
            estimated_time_to_first_token: 0.0,
            kv_cache_plan: KvCachePlan {
                hot_window_tokens: 0, warm_window_tokens: 0,
                hot_tier: StorageTier::Gpu, warm_tier: StorageTier::Ram,
                hot_bytes: 0, warm_bytes: 0, kv_quantization: None,
            },
            experience_tier: ExperienceTier::Fast,
            inference_mode: InferenceMode::FullStreaming,
        }
    }

    #[test]
    fn test_gpu_layers_offloads_all() {
        // On unified memory, all layers should be GPU-offloaded
        // regardless of individual tensor tier assignments
        let gguf = make_gguf(10, 3);
        let mut assignments = HashMap::new();
        for t in &gguf.tensors {
            assignments.insert(t.name.clone(), StorageTier::Gpu);
        }
        let plan = make_plan(assignments);
        // 10 layers (0-9) + 1 output = 11
        assert_eq!(gpu_layers_from_placement(&plan, &gguf, u64::MAX), 11);
    }

    #[test]
    fn test_gpu_layers_mixed_tiers_stops_at_nvme() {
        // Only offload layers before the first NVMe layer
        // Layers 0-5 on GPU, layers 6-9 on NVMe
        let gguf = make_gguf(10, 3);
        let mut assignments = HashMap::new();
        for t in &gguf.tensors {
            let tier = if t.layer_index.unwrap() < 6 {
                StorageTier::Gpu
            } else {
                StorageTier::Nvme
            };
            assignments.insert(t.name.clone(), tier);
        }
        let plan = make_plan(assignments);
        // Layers 0-5 on GPU (6 layers)
        assert_eq!(gpu_layers_from_placement(&plan, &gguf, u64::MAX), 6);
    }

    #[test]
    fn test_gpu_layers_empty() {
        let gguf = GgufFile {
            version: 3,
            metadata: Default::default(),
            tensors: vec![],
            data_offset: 0,
        };
        let plan = make_plan(HashMap::new());
        assert_eq!(gpu_layers_from_placement(&plan, &gguf, u64::MAX), 0);
    }

    #[test]
    fn test_should_stop_early() {
        let empty_stops: Vec<String> = vec![];
        // ChatML / Qwen
        assert!(should_stop_early("Here is the answer.<|im_end|>", &empty_stops));
        assert!(should_stop_early("Here is the answer.\n<|im_start|>user", &empty_stops));
        // Mistral
        assert!(should_stop_early("Result: 42</s>", &empty_stops));
        assert!(should_stop_early("Result: 42\n[INST]", &empty_stops));
        // Granite
        assert!(should_stop_early("Result: 42<|end_of_text|>", &empty_stops));
        assert!(should_stop_early("Result: 42<|start_of_role|>user", &empty_stops));
        // Tool call closure
        assert!(should_stop_early("<tool_call>\n{\"name\": \"test\", \"arguments\": {}}\n</tool_call>", &empty_stops));
        // Tool call partial should NOT stop
        assert!(!should_stop_early("[TOOL_CALLS][\n   {\n     \"name\":", &empty_stops));
        assert!(!should_stop_early("[TOOL_CALLS][\n   {\n     \"name\": \"get_devices_by_name\",\n     \"arguments\": {", &empty_stops));
        // Complete [TOOL_CALLS] array should stop
        assert!(should_stop_early("[TOOL_CALLS][\n   {\n     \"name\": \"get_devices_by_name\",\n     \"arguments\": {}\n   }\n]", &empty_stops));
        // Thinking loop prevention
        assert!(should_stop_early("<think>analyzing</think>\nDone!\n<think>wait", &empty_stops));
        // Custom stop
        let custom_stops = vec!["### Human:".to_string()];
        assert!(should_stop_early("Done.\n### Human:", &custom_stops));
        // Normal text should not stop
        assert!(!should_stop_early("Here are 3 weather stations with the lowest temperature:\n1. Station A", &empty_stops));
    }

    #[test]
    fn test_compute_gpu_budget_applies_kv_quantization_at_32k() {
        use crate::profiler::types::{CpuProfile, GpuBackend, GpuProfile, MemoryProfile, SystemInfo};
        use chrono::Utc;

        let hw = HardwareProfile {
            timestamp: Utc::now(),
            system: SystemInfo {
                os: "macos".into(),
                arch: "aarch64".into(),
                machine_model: "Mac16,7".into(),
                total_cores: 14,
            },
            memory: MemoryProfile {
                total_bytes: 24 * (1 << 30),
                available_bytes: 20 * (1 << 30),
                bandwidth_bytes_per_sec: 273_000_000_000,
                is_unified: true,
            },
            gpu: Some(GpuProfile {
                name: "Apple M4 Pro".into(),
                vram_bytes: 19069 * 1024 * 1024, // 19069 MiB Metal working set on 24 GB M4 Pro
                bandwidth_bytes_per_sec: 273_000_000_000,
                fp16_tflops: 20.0,
                backend: GpuBackend::Metal,
            }),
            storage: vec![],
            cpu: CpuProfile {
                model_name: "Apple M4 Pro".into(),
                cores_performance: 10,
                cores_efficiency: 4,
                has_amx: true,
                has_neon: true,
                has_avx512: false,
                has_avx2: false,
                int8_gflops: 1000.0,
            },
        };

        // 26B Gemma-class metadata where unquantized 32k FP16 KV would be ~6.44 GiB
        let meta = ModelMetadata {
            architecture: "gemma4".into(),
            parameter_count: 26_000_000_000,
            context_length: 131072,
            embedding_dim: 4096,
            num_layers: 42,
            num_heads: 32,
            num_kv_heads: 16,
            vocab_size: 262144,
            quantization: Some("Q4_K_M".into()),
            is_moe: false,
            num_experts: None,
            num_experts_used: None,
            full_attention_interval: Some(6),
            sliding_window: Some(1024),
            has_ssm_or_recurrent: false,
        };

        let budget_32k = compute_gpu_budget(&hw, &meta, 32768);
        // Raw FP16 KV at 32k here is 10.5 GiB, which previously crushed GPU budget down to ~2.4 GiB.
        // With Q4_0 KV scaling (0.28x -> ~2.94 GiB), GPU budget stays above 9.5 GiB on 24 GB M4 Pro.
        assert!(
            budget_32k > (95 * (1 << 30)) / 10,
            "Expected > 9.5 GiB GPU budget at 32k context with Q4_0 KV, got {} bytes",
            budget_32k
        );
    }

    #[test]
    fn test_should_stop_early_ignores_tool_tags_inside_thought_blocks() {
        // Hypothetical </function> and </tool_call> inside unclosed <think> must NOT abort generation
        let mid_think = "<think>\nShould use <tool_call><function=read_file></function></tool_call> next...";
        assert!(!should_stop_early(mid_think, &[]));

        // Once </think> closes, tags mentioned INSIDE <think> still must NOT abort before the real call
        let just_closed_think = "<think>\nShould use <tool_call><function=read_file></function></tool_call></think>\n<tool_call>\n<function=read_file>\n";
        assert!(!should_stop_early(just_closed_think, &[]));

        // Once the real post-thought </tool_call> closes, stop immediately
        let finished_call = "<think>\nShould use <function=read_file></function></think>\n<tool_call>\n<function=read_file>\n<parameter=path>\nCargo.toml\n</parameter>\n</function>\n</tool_call>";
        assert!(should_stop_early(finished_call, &[]));
    }

    #[test]
    fn test_select_partial_offload_strategy_prevents_whole_file_metal_mmap() {
        use crate::model::gguf::{GgmlType, TensorInfo};

        // Simulate Qwen 3.8 27B GGUF layout (tied embeddings at offset 0, output_norm right after,
        // followed by 64 layers of ~260 MiB each = ~17.6 GiB total).
        let mut tensors = Vec::new();
        let mut offset = 0u64;
        let embd_size = 1024 * 1024 * 1024; // 1 GiB
        tensors.push(TensorInfo {
            name: "token_embd.weight".into(),
            dimensions: vec![5120, 151936],
            dtype: GgmlType::Q4K,
            offset,
            size_bytes: embd_size,
            layer_index: None,
        });
        offset += embd_size;

        tensors.push(TensorInfo {
            name: "output_norm.weight".into(),
            dimensions: vec![5120],
            dtype: GgmlType::F32,
            offset,
            size_bytes: 20480,
            layer_index: None,
        });
        offset += 20480;

        let layer_bytes = 260 * 1024 * 1024; // 260 MiB
        for l in 0..64u32 {
            tensors.push(TensorInfo {
                name: format!("blk.{l}.ffn_down.weight"),
                dimensions: vec![5120, 25600],
                dtype: GgmlType::Q4K,
                offset,
                size_bytes: layer_bytes,
                layer_index: Some(l),
            });
            offset += layer_bytes;
        }

        let gguf = GgufFile {
            version: 3,
            metadata: Default::default(),
            tensors,
            data_offset: 4096,
        };

        // Full GPU offload (65 = 64 layers + output) -> standard mmap
        assert_eq!(
            select_partial_offload_strategy(&gguf, 65),
            PartialOffloadStrategy::StandardMmap {
                all_layers_on_gpu: true
            }
        );

        // Partial GPU offload (34/65 layers): without overriding output/tied token_embd onto CPU,
        // Metal's get_mapping_range would span [0 .. 17.6 GiB] and trigger kIOGPU OOM!
        assert_eq!(
            select_partial_offload_strategy(&gguf, 34),
            PartialOffloadStrategy::MmapWithCpuOutputOverride {
                override_regex: "^(output_norm\\.weight|token_embd\\.weight)$".into(),
            }
        );

        // When `output_norm.weight` is at the end of the file (contiguous with `blk.63`) and only
        // tied `token_embd.weight` is at offset 0, ONLY `token_embd.weight` is overridden to CPU
        // so `output_norm.weight` stays on Metal and `CPU_Mapped` does not span the whole file.
        let mut trailing_norm_gguf = gguf.clone();
        trailing_norm_gguf.tensors[1].offset = offset;
        assert_eq!(
            select_partial_offload_strategy(&trailing_norm_gguf, 34),
            PartialOffloadStrategy::MmapWithCpuOutputOverride {
                override_regex: "^(token_embd\\.weight)$".into(),
            }
        );

        // Now simulate a wildly interleaved GGUF where >512 MiB of CPU layers sit inside the GPU slice
        let mut interleaved = gguf.clone();
        // Swap offsets of blk.0..blk.3 (1.04 GiB of CPU layers) with blk.40..blk.43 (inside GPU slice)
        for i in 0..4usize {
            let cpu_idx = 2 + i;
            let gpu_idx = 2 + 40 + i;
            let tmp = interleaved.tensors[cpu_idx].offset;
            interleaved.tensors[cpu_idx].offset = interleaved.tensors[gpu_idx].offset;
            interleaved.tensors[gpu_idx].offset = tmp;
        }
        assert_eq!(
            select_partial_offload_strategy(&interleaved, 34),
            PartialOffloadStrategy::NoMmapExactAlloc
        );
    }

    #[test]
    fn test_qwen35_and_nemotron_h_use_ssm_hybrid_overhead() {
        use crate::profiler::types::{CpuProfile, GpuBackend, GpuProfile, MemoryProfile, SystemInfo};
        use chrono::Utc;

        let hw = HardwareProfile {
            timestamp: Utc::now(),
            system: SystemInfo {
                os: "macos".into(),
                arch: "aarch64".into(),
                machine_model: "Mac16,7".into(),
                total_cores: 14,
            },
            memory: MemoryProfile {
                total_bytes: 24 * (1 << 30),
                available_bytes: 18 * (1 << 30),
                bandwidth_bytes_per_sec: 273_000_000_000,
                is_unified: true,
            },
            gpu: Some(GpuProfile {
                name: "Apple M4 Pro".into(),
                vram_bytes: 19069 * 1024 * 1024,
                bandwidth_bytes_per_sec: 273_000_000_000,
                fp16_tflops: 20.0,
                backend: GpuBackend::Metal,
            }),
            storage: vec![],
            cpu: CpuProfile {
                model_name: "Apple M4 Pro".into(),
                cores_performance: 10,
                cores_efficiency: 4,
                has_amx: true,
                has_neon: true,
                has_avx512: false,
                has_avx2: false,
                int8_gflops: 1000.0,
            },
        };

        let make_meta = |arch: &str| ModelMetadata {
            architecture: arch.into(),
            parameter_count: 27_000_000_000,
            context_length: 262144,
            embedding_dim: 5120,
            num_layers: 64,
            num_heads: 24,
            num_kv_heads: 4,
            vocab_size: 248320,
            quantization: Some("Q4_K_M".into()),
            is_moe: false,
            num_experts: None,
            num_experts_used: None,
            full_attention_interval: None,
            sliding_window: None,
            has_ssm_or_recurrent: false,
        };

        let dense_llama_budget = compute_gpu_budget(&hw, &make_meta("llama"), 32768);
        let qwen35_budget = compute_gpu_budget(&hw, &make_meta("qwen35"), 32768);
        let nemotron_h_budget = compute_gpu_budget(&hw, &make_meta("nemotron_h"), 32768);

        // Linear-attention hybrids (`qwen35`, `nemotron_h`) only allocate KV cache on ~1/4 of layers
        // plus ~160 MiB of fixed R/S state, yielding >1 GiB more GPU weight budget than a 64-layer full-attention model.
        assert!(qwen35_budget > dense_llama_budget + 1024 * 1024 * 1024);
        assert_eq!(qwen35_budget, nemotron_h_budget);

        // Verify `gpu_layers_from_placement` does NOT subtract CPU-resident non-layer tensors
        // (`token_embd.weight` + `output.weight` ≈ 3.8 GiB) during partial offload, allowing ~57/65
        // repeating layers (`n_gpu_layers = 58`) on Metal GPU instead of 31.
        let mut tensors = Vec::new();
        tensors.push(TensorInfo {
            name: "token_embd.weight".into(),
            dimensions: vec![5120, 248320],
            dtype: GgmlType::Q4K,
            offset: 0,
            size_bytes: 1900 * 1024 * 1024,
            layer_index: None,
        });
        tensors.push(TensorInfo {
            name: "output.weight".into(),
            dimensions: vec![5120, 248320],
            dtype: GgmlType::Q6K,
            offset: 1900 * 1024 * 1024,
            size_bytes: 1900 * 1024 * 1024,
            layer_index: None,
        });
        let mut assignments = HashMap::new();
        assignments.insert("token_embd.weight".into(), StorageTier::Ram);
        assignments.insert("output.weight".into(), StorageTier::Ram);
        for l in 0..65u32 {
            let name = format!("blk.{l}.ffn_down.weight");
            tensors.push(TensorInfo {
                name: name.clone(),
                dimensions: vec![5120, 25600],
                dtype: GgmlType::Q4K,
                offset: (3800 + l as u64 * 221) * 1024 * 1024,
                size_bytes: 221 * 1024 * 1024,
                layer_index: Some(l),
            });
            assignments.insert(
                name,
                if l < 31 { StorageTier::Gpu } else { StorageTier::Ram },
            );
        }
        let gguf = GgufFile {
            version: 3,
            metadata: Default::default(),
            tensors,
            data_offset: 4096,
        };
        let plan = make_plan(assignments);
        let ngl = gpu_layers_from_placement(&plan, &gguf, qwen35_budget);
        assert_eq!(
            ngl, 66,
            "Expected all 65 repeating layers + output slot (ngl=66) for Qwen 3.8 27B on 24 GB M4 Pro, got {ngl}"
        );
        assert_eq!(
            select_partial_offload_strategy_with_plan(&gguf, ngl, Some(&plan)),
            PartialOffloadStrategy::MmapWithCpuOutputOverride {
                override_regex: "^(output\\.weight)$".into(),
            }
        );
    }

    #[test]
    fn test_checkpoint_prefix_matching() {
        let checkpoints = vec![
            StateCheckpoint {
                tokens: vec![101, 102, 103, 104],
                state_bytes: Arc::new(vec![1, 2, 3]),
            },
            StateCheckpoint {
                tokens: vec![101, 102, 103, 104, 201, 202, 203],
                state_bytes: Arc::new(vec![4, 5, 6]),
            },
        ];

        // Case 1: Prompt is an extension of Turn 2 -> matches Turn 2 checkpoint (len=7)
        let eval_turn3 = vec![101, 102, 103, 104, 201, 202, 203, 301, 302];
        let mut best_idx = None;
        let mut best_len = 0;
        for (idx, cp) in checkpoints.iter().enumerate() {
            let mlen = cp
                .tokens
                .iter()
                .zip(eval_turn3.iter())
                .take_while(|(a, b)| a == b)
                .count();
            if mlen == cp.tokens.len() && mlen < eval_turn3.len() && mlen > best_len {
                best_len = mlen;
                best_idx = Some(idx);
            }
        }
        assert_eq!(best_idx, Some(1));
        assert_eq!(best_len, 7);

        // Case 2: Prompt branches off Turn 1 -> matches Turn 1 checkpoint (len=4)
        let eval_branch = vec![101, 102, 103, 104, 999, 1000];
        let mut best_idx = None;
        let mut best_len = 0;
        for (idx, cp) in checkpoints.iter().enumerate() {
            let mlen = cp
                .tokens
                .iter()
                .zip(eval_branch.iter())
                .take_while(|(a, b)| a == b)
                .count();
            if mlen == cp.tokens.len() && mlen < eval_branch.len() && mlen > best_len {
                best_len = mlen;
                best_idx = Some(idx);
            }
        }
        assert_eq!(best_idx, Some(0));
        assert_eq!(best_len, 4);

        // Case 3: Prompt completely differs -> no checkpoint matches (reused_len = 0)
        let eval_different = vec![555, 666, 777];
        let mut best_idx = None;
        let mut best_len = 0;
        for (idx, cp) in checkpoints.iter().enumerate() {
            let mlen = cp
                .tokens
                .iter()
                .zip(eval_different.iter())
                .take_while(|(a, b)| a == b)
                .count();
            if mlen == cp.tokens.len() && mlen < eval_different.len() && mlen > best_len {
                best_len = mlen;
                best_idx = Some(idx);
            }
        }
        assert_eq!(best_idx, None);
        assert_eq!(best_len, 0);
    }

    #[test]
    fn test_find_ngram_draft_prefers_longest_and_most_recent() {
        let history = vec![
            10, 20, 30, 40, 50, 60, 70, // earlier occurrence
            99, 98, 97,
            10, 20, 30, 40, 55, 66, 77, // newer occurrence
            100, 10, 20, 30,            // tail before last_token=40
        ];
        let draft = find_ngram_draft(&history, 40, 5);
        assert_eq!(draft, vec![55, 66, 77, 100, 10]);

        // No match -> empty draft
        assert!(find_ngram_draft(&history, 999, 5).is_empty());
    }

    #[test]
    fn test_compute_prompt_budget_reserves_proper_generation_headroom() {
        // Default 512 max_tokens in 32k context -> reserves full 512 tokens
        assert_eq!(compute_prompt_budget(32768, 512), (32256, 512));
        // Large requested max_tokens (2048 / 8192) -> reserves up to 4096
        assert_eq!(compute_prompt_budget(32768, 2048), (30720, 2048));
        assert_eq!(compute_prompt_budget(65536, 8192), (61440, 4096));
        // Small context (4096) caps generation reserve at 25% (1024)
        assert_eq!(compute_prompt_budget(4096, 4096), (3072, 1024));
    }

    #[test]
    fn test_truncate_prompt_preserving_system_drops_middle_turns() {
        let tokens: Vec<i32> = (0..100).collect();

        // Fits within budget -> borrowed unchanged
        let (res, sys, dropped) = truncate_prompt_preserving_system(&tokens, Some(20), 100);
        assert_eq!(res.as_ref(), tokens.as_slice());
        assert_eq!((sys, dropped), (0, 0));

        // Exceeds budget with system prefix (20 <= 60/2) -> keeps [0..20] + [60..100]
        let (res, sys, dropped) = truncate_prompt_preserving_system(&tokens, Some(20), 60);
        assert_eq!(sys, 20);
        assert_eq!(dropped, 40);
        assert_eq!(res.len(), 60);
        assert_eq!(&res[..20], &(0..20).collect::<Vec<_>>()[..]);
        assert_eq!(&res[20..], &(60..100).collect::<Vec<_>>()[..]);

        // System prefix too huge (> 50% of budget) -> falls back to keeping recent tail
        let (res, sys, dropped) = truncate_prompt_preserving_system(&tokens, Some(45), 60);
        assert_eq!(sys, 0);
        assert_eq!(dropped, 40);
        assert_eq!(res.as_ref(), &(40..100).collect::<Vec<_>>()[..]);
    }

    #[test]
    fn test_detect_degenerate_repetition_loop() {
        // Disabled window -> never triggers
        assert_eq!(detect_degenerate_repetition_loop(&[7; 400], 0), None);

        // Single-token loop
        assert_eq!(detect_degenerate_repetition_loop(&[42; 260], 256), Some(1));

        // Realistic Gemma 4 `0.0, ` (4 tokens) repeating 70 times after a valid prefix
        let mut loop_4: Vec<i32> = (1000..1200).collect();
        for _ in 0..70 {
            loop_4.extend_from_slice(&[10, 11, 10, 12]);
        }
        assert_eq!(detect_degenerate_repetition_loop(&loop_4, 256), Some(4));

        // Legitimate 48-hour dry precipitation array (48 * 4 = 192 tokens < 256) -> NOT flagged
        let mut dry_48h: Vec<i32> = (1000..1200).collect();
        for _ in 0..48 {
            dry_48h.extend_from_slice(&[10, 11, 10, 12]);
        }
        assert_eq!(detect_degenerate_repetition_loop(&dry_48h, 256), None);

        // Multi-line block repetition (period 32 repeated 10 times = 320 tokens)
        let mut block_32: Vec<i32> = vec![999, 998];
        for _ in 0..10 {
            block_32.extend(1..=32);
        }
        assert_eq!(detect_degenerate_repetition_loop(&block_32, 256), Some(32));

        // Varied normal output -> NOT flagged
        let varied: Vec<i32> = (0..500).collect();
        assert_eq!(detect_degenerate_repetition_loop(&varied, 256), None);
    }

    #[test]
    fn test_active_unclosed_thought_closer() {
        // Unclosed Qwen / DeepSeek <think>
        assert_eq!(
            active_unclosed_thought_closer("<think>\nStill reasoning..."),
            Some("\n</think>\n\n")
        );
        // Closed Qwen <think> -> None
        assert_eq!(
            active_unclosed_thought_closer("<think>\nDone</think>\n\nFinal HTML"),
            None
        );
        // Gemma 4 unclosed / closed
        assert_eq!(
            active_unclosed_thought_closer("<|channel>thought\nEvaluating stations"),
            Some("<channel|>\n")
        );
        assert_eq!(
            active_unclosed_thought_closer("<|channel>thought\nDone<channel|>Answer"),
            None
        );
        // Harmony / GPT-OSS unclosed analysis
        assert_eq!(
            active_unclosed_thought_closer("<|channel|>analysis<|message|>Working..."),
            Some("<|end|><|start|>assistant<|channel|>final<|message|>")
        );
        // Muse Glimmer to=self unclosed / closed
        assert_eq!(
            active_unclosed_thought_closer("to=self<|message|>Checking weather tools"),
            Some("<|eom|><|start|>assistant to=user<|message|>")
        );
        assert_eq!(
            active_unclosed_thought_closer("to=self<|message|>Done<|eom|><|start|>assistant to=user<|message|>Hi"),
            None
        );
        // Mistral [THINK]
        assert_eq!(
            active_unclosed_thought_closer("[THINK]thinking..."),
            Some("\n[/THINK]\n")
        );
        // Normal non-thinking output -> None
        assert_eq!(active_unclosed_thought_closer("Hello world"), None);
    }

    #[test]
    fn test_metadata_driven_swa_and_ssm_gpu_budget() {
        use crate::profiler::types::*;
        let hw = HardwareProfile {
            timestamp: chrono::Utc::now(),
            system: SystemInfo {
                os: "macos".into(),
                arch: "aarch64".into(),
                machine_model: "Mac mini M4 Pro".into(),
                total_cores: 14,
            },
            memory: MemoryProfile {
                total_bytes: 24 * 1024 * 1024 * 1024,
                available_bytes: 20 * 1024 * 1024 * 1024,
                bandwidth_bytes_per_sec: 273_000_000_000,
                is_unified: true,
            },
            gpu: Some(GpuProfile {
                backend: GpuBackend::Metal,
                name: "Apple M4 Pro".into(),
                vram_bytes: 19 * 1024 * 1024 * 1024,
                bandwidth_bytes_per_sec: 273_000_000_000,
                fp16_tflops: 14.0,
            }),
            storage: vec![],
            cpu: CpuProfile {
                model_name: "Apple M4 Pro".into(),
                cores_performance: 10,
                cores_efficiency: 4,
                has_amx: true,
                has_neon: true,
                has_avx512: false,
                has_avx2: false,
                int8_gflops: 1000.0,
            },
        };

        // Unknown future architecture name detected purely via GGUF `has_ssm_or_recurrent` + `full_attention_interval=4`
        let base_meta = ModelMetadata {
            architecture: "future_arch_2027".into(),
            parameter_count: 30_000_000_000,
            context_length: 131072,
            embedding_dim: 4096,
            num_layers: 48,
            num_heads: 32,
            num_kv_heads: 8,
            vocab_size: 128000,
            quantization: Some("Q4_K_M".into()),
            is_moe: false,
            num_experts: None,
            num_experts_used: None,
            full_attention_interval: None,
            sliding_window: None,
            has_ssm_or_recurrent: false,
        };
        let mut ssm_meta = base_meta.clone();
        ssm_meta.has_ssm_or_recurrent = true;
        ssm_meta.full_attention_interval = Some(4);

        let mut swa_meta = base_meta.clone();
        swa_meta.sliding_window = Some(1024);
        swa_meta.full_attention_interval = Some(6);

        let base_budget = compute_gpu_budget(&hw, &base_meta, 49152);
        let ssm_budget = compute_gpu_budget(&hw, &ssm_meta, 49152);
        let swa_budget = compute_gpu_budget(&hw, &swa_meta, 49152);

        // Both metadata-detected SSM hybrid and compact SWA free > 1.5 GiB of GPU budget at 48K ctx
        assert!(ssm_budget > base_budget + 1024 * 1024 * 1024);
        assert!(swa_budget > base_budget + 1500 * 1024 * 1024);
    }
}
