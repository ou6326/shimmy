//! llama.cpp inference engine, via the upstream `llama-cpp-2` bindings.
//!
//! GPU support is chosen at build time (`llama-cuda`, `llama-vulkan`, `llama-metal`,
//! `llama-opencl`); without one of those the engine runs on the CPU.

use super::{GenOptions, GenerationOutput, InferenceEngine, LoadedModel, ModelSpec, TokenUsage};
use crate::cli::{EngineArgs, FlashAttn, LlamaArgs, RopeScaling, SplitMode};
use anyhow::{anyhow, Context as _, Result};
use async_trait::async_trait;
use llama_cpp_2::context::params::{
    KvCacheType, LlamaContextParams, LlamaContextType, RopeScalingType,
};
use llama_cpp_2::context::LlamaContext;
use llama_cpp_2::llama_backend::LlamaBackend;
use llama_cpp_2::llama_batch::LlamaBatch;
use llama_cpp_2::model::params::{LlamaModelParams, LlamaSplitMode};
use llama_cpp_2::model::{LlamaLoraAdapter, LlamaModel};
use llama_cpp_2::sampling::LlamaSampler;
use llama_cpp_2::speculative::{MtpSpeculative, MtpSpeculativeParams};
use llama_cpp_2::token::LlamaToken;
use std::ffi::CString;
use std::num::NonZeroU32;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use tracing::info;

mod session;
use session::{Ctx, Session};

/// Default logical batch (prompt tokens per `llama_decode` call).
const MAX_BATCH: u32 = 2048;
/// Smallest batch that still fits an MTP verify batch (id_last + 16 drafts).
const MIN_BATCH: u32 = 32;
/// Repetition-penalty window, as in llama.cpp's default sampler settings.
const PENALTY_LAST_N: i32 = 64;
/// `LLAMA_DEFAULT_SEED`: llama.cpp picks a random seed.
const RANDOM_SEED: u32 = u32::MAX;

static BACKEND: OnceLock<std::result::Result<LlamaBackend, String>> = OnceLock::new();

/// The llama.cpp backend may be initialised only once per process (Issue #128).
fn backend() -> Result<&'static LlamaBackend> {
    BACKEND
        .get_or_init(|| {
            // llama.cpp is chatty; route its logs to tracing only when asked.
            let enabled = std::env::var_os("SHIMMY_LLAMA_LOG").is_some();
            llama_cpp_2::send_logs_to_tracing(
                llama_cpp_2::LogOptions::default().with_logs_enabled(enabled),
            );
            info!("Initializing llama.cpp backend ({})", compiled_backend());
            LlamaBackend::init().map_err(|e| e.to_string())
        })
        .as_ref()
        .map_err(|e| anyhow!("Failed to initialize llama.cpp backend: {e}"))
}

/// GPU backend compiled into this binary.
pub fn compiled_backend() -> &'static str {
    if cfg!(feature = "llama-cuda") {
        "CUDA"
    } else if cfg!(feature = "llama-vulkan") {
        "Vulkan"
    } else if cfg!(feature = "llama-metal") {
        "Metal"
    } else if cfg!(feature = "llama-opencl") {
        "OpenCL"
    } else {
        "CPU"
    }
}

/// Devices llama.cpp can use; `index` is what `--devices` takes.
pub fn devices() -> Result<Vec<llama_cpp_2::LlamaBackendDevice>> {
    backend()?;
    Ok(llama_cpp_2::list_llama_ggml_backend_devices())
}

fn default_thread_count() -> i32 {
    let logical = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4);
    // Physical cores are what matters for llama.cpp; assume SMT on larger machines.
    let physical = if logical > 4 { logical / 2 } else { logical };
    i32::try_from(physical.max(1)).unwrap_or(4)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum MoeOffload {
    None,
    All,
    FirstLayers(usize),
}

type ModelKey = (PathBuf, Option<PathBuf>);

/// KV cache element types (K, V). `None` keeps llama.cpp's default (F16).
pub type KvTypes = Option<(KvCacheType, KvCacheType)>;

fn kv_type(name: &str) -> Option<KvCacheType> {
    Some(match name.trim().to_ascii_lowercase().as_str() {
        "f32" => KvCacheType::F32,
        "f16" => KvCacheType::F16,
        "bf16" => KvCacheType::BF16,
        "q8_0" | "q8" | "int8" => KvCacheType::Q8_0,
        "q5_1" => KvCacheType::Q5_1,
        "q5_0" | "q5" => KvCacheType::Q5_0,
        "q4_1" => KvCacheType::Q4_1,
        "q4_0" | "q4" | "int4" => KvCacheType::Q4_0,
        "iq4_nl" => KvCacheType::IQ4_NL,
        _ => return None,
    })
}

/// Parse a `--kv-quant` / `SHIMMY_KV_QUANT` value: `auto`, one type for both K and V
/// (`q8_0`), or `K,V` (`q8_0,q4_0`). Quantized V needs Flash Attention, which
/// llama.cpp then enables automatically.
pub fn parse_kv_quant(value: &str) -> Result<KvTypes> {
    let value = value.trim();
    if value.is_empty() || value.eq_ignore_ascii_case("auto") {
        return Ok(None);
    }
    let bad = || {
        anyhow!(
            "invalid KV cache type '{value}' (expected auto, f32, f16, bf16, q8_0, q5_1, q5_0, q4_1, q4_0, iq4_nl or K,V)"
        )
    };
    let (k, v) = match value.split_once(',') {
        Some((k, v)) => (kv_type(k).ok_or_else(bad)?, kv_type(v).ok_or_else(bad)?),
        None => {
            let t = kv_type(value).ok_or_else(bad)?;
            (t, t)
        }
    };
    Ok(Some((k, v)))
}

/// Multi-token-prediction speculative decoding settings. Only models that bundle
/// NextN/MTP layers (`<arch>.nextn_predict_layers > 0`) use it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MtpConfig {
    /// Draft tokens proposed per step.
    pub n_max: i32,
    /// Stop drafting once the drafter's top probability falls below this.
    pub p_min: f32,
}

const MTP_DEFAULT_DRAFT: i32 = 3;
const MTP_MAX_DRAFT: i32 = 16;

/// Parse `--mtp` / `SHIMMY_MTP`: `auto`/`on` (default draft length), `off`, or a
/// draft length `N` (1-16).
pub fn parse_mtp(value: &str) -> Result<Option<i32>> {
    let v = value.trim().to_ascii_lowercase();
    match v.as_str() {
        "" | "auto" | "on" | "true" => Ok(Some(MTP_DEFAULT_DRAFT)),
        "off" | "false" | "no" | "0" => Ok(None),
        _ => match v.parse::<i32>() {
            Ok(n) if (1..=MTP_MAX_DRAFT).contains(&n) => Ok(Some(n)),
            _ => Err(anyhow!(
                "invalid MTP setting '{value}' (expected auto, off or a draft length 1-{MTP_MAX_DRAFT})"
            )),
        },
    }
}

/// llama.cpp engine settings, resolved once from the command line.
#[derive(Debug, Clone)]
pub struct LlamaConfig {
    n_gpu_layers: u32,
    moe: MoeOffload,
    kv: KvTypes,
    mtp: Option<MtpConfig>,
    args: LlamaArgs,
}

impl LlamaConfig {
    /// Validate and resolve `--kv-quant`, `--mtp` and the llama.cpp options.
    pub fn from_args(engine: &EngineArgs) -> Result<Self> {
        let a = &engine.llama;
        let kv = parse_kv_quant(&engine.kv_quant).context("--kv-quant")?;
        let mtp = match parse_mtp(a.mtp.as_deref().unwrap_or("auto")).context("--mtp")? {
            Some(n_max) => {
                let p_min = a.mtp_p_min.unwrap_or(0.0);
                if !(0.0..=1.0).contains(&p_min) {
                    return Err(anyhow!("--mtp-p-min must be between 0 and 1, got {p_min}"));
                }
                Some(MtpConfig { n_max, p_min })
            }
            None => None,
        };
        let force_cpu = engine
            .gpu_backend
            .as_deref()
            .is_some_and(|b| b.eq_ignore_ascii_case("cpu"));
        let n_gpu_layers = if force_cpu || compiled_backend() == "CPU" {
            0
        } else {
            a.n_gpu_layers.unwrap_or(999)
        };
        let moe = match (a.cpu_moe, a.n_cpu_moe) {
            (true, _) => MoeOffload::All,
            (false, Some(n)) if n > 0 => MoeOffload::FirstLayers(n),
            _ => MoeOffload::None,
        };
        if let Some(bad) = a.cpu_tensor.iter().find(|p| p.contains('\0')) {
            return Err(anyhow!("--cpu-tensor pattern contains a NUL byte: {bad:?}"));
        }
        Ok(Self {
            n_gpu_layers,
            moe,
            kv,
            mtp,
            args: a.clone(),
        })
    }
}

impl Default for LlamaConfig {
    fn default() -> Self {
        Self::from_args(&EngineArgs::default()).expect("default engine options are valid")
    }
}

/// Bytes per KV cache element of a given type (quantised types are 32-element blocks).
fn kv_elem_bytes(t: KvCacheType) -> f64 {
    match t {
        KvCacheType::F32 => 4.0,
        KvCacheType::F16 | KvCacheType::BF16 => 2.0,
        KvCacheType::Q8_0 => 34.0 / 32.0,
        KvCacheType::Q5_1 => 24.0 / 32.0,
        KvCacheType::Q5_0 => 22.0 / 32.0,
        KvCacheType::Q4_1 => 20.0 / 32.0,
        KvCacheType::Q4_0 | KvCacheType::IQ4_NL => 18.0 / 32.0,
        _ => 2.0,
    }
}

/// Projected memory use of a model under the current settings, from its GGUF
/// tensor table and shape metadata (before anything is loaded).
#[derive(Debug, Clone, Default)]
pub struct MemoryEstimate {
    pub n_ctx: u32,
    pub kv_label: String,
    pub mtp_draft: Option<i32>,
    /// Main layers on the GPU, of `n_layers`.
    pub gpu_layers: u32,
    pub n_layers: u32,
    pub gpu_weights: u64,
    pub gpu_kv: u64,
    pub gpu_state: u64,
    pub gpu_compute: u64,
    /// CUDA/Vulkan context, cuBLAS workspace and similar fixed costs.
    pub gpu_runtime: u64,
    pub host_weights: u64,
    /// KV / state / compute that stay in host memory.
    pub host_other: u64,
    /// Host weights are memory-mapped from the file (the OS can page them out).
    pub host_mapped: bool,
    /// Free memory on the GPUs llama.cpp will use, and their names.
    pub gpu_free: Option<u64>,
    pub gpu_names: Vec<String>,
    pub host_available: u64,
}

impl MemoryEstimate {
    pub fn gpu_total(&self) -> u64 {
        self.gpu_weights + self.gpu_kv + self.gpu_state + self.gpu_compute + self.gpu_runtime
    }
    pub fn host_total(&self) -> u64 {
        self.host_weights + self.host_other
    }
}

/// Fixed GPU cost of a llama.cpp process (driver context, cuBLAS workspace, ...).
const GPU_RUNTIME_BYTES: u64 = 350 << 20;

/// Estimate memory for `spec` under `cfg`, the same placement rules llama.cpp uses:
/// the token embedding stays on the host, the last `--n-gpu-layers` blocks and (when
/// every block is offloaded) the output head go to the GPU, `--cpu-moe` /
/// `--cpu-tensor` matches stay on the host.
pub fn estimate_memory(spec: &ModelSpec, cfg: &LlamaConfig) -> Result<MemoryEstimate> {
    let layout = crate::gguf_meta::layout(&spec.base_path)
        .with_context(|| format!("cannot read {}", spec.base_path.display()))?;
    let a = &cfg.args;
    let n_layer = layout.n_layer;
    let nextn = layout.nextn_predict_layers.min(n_layer);
    let n_main = n_layer - nextn;
    let mtp = cfg
        .mtp
        .filter(|_| nextn > 0 && spec.lora_path.is_none())
        .map(|m| m.n_max);

    let n_ctx_train = crate::gguf_meta::info(&spec.base_path)
        .and_then(|i| i.context_length)
        .unwrap_or(u64::from(u32::MAX));
    let n_ctx = (spec.ctx_len as u64)
        .min(n_ctx_train)
        .max(512)
        .min(u64::from(u32::MAX)) as u32;
    let n_batch = a.batch_size.unwrap_or(MAX_BATCH).clamp(MIN_BATCH, n_ctx);
    let n_ubatch = u64::from(a.ubatch_size.unwrap_or(512).clamp(1, n_batch));

    let ngl = cfg.n_gpu_layers.min(n_main + 1);
    let first_gpu_layer = n_main.saturating_sub(ngl);
    let all_on_gpu = ngl > n_main;

    let mut cpu_patterns: Vec<regex::Regex> = Vec::new();
    match cfg.moe {
        MoeOffload::All => cpu_patterns.push(regex::Regex::new(r"\.ffn_(up|down|gate)_(ch|)exps")?),
        MoeOffload::FirstLayers(n) => {
            for i in 0..n {
                cpu_patterns.push(regex::Regex::new(&format!(
                    r"blk\.{i}\.ffn_(up|down|gate)_(ch|)exps"
                ))?);
            }
        }
        MoeOffload::None => {}
    }
    for p in &a.cpu_tensor {
        cpu_patterns.push(regex::Regex::new(p).with_context(|| format!("--cpu-tensor {p}"))?);
    }

    let mut est = MemoryEstimate {
        n_ctx,
        mtp_draft: mtp,
        gpu_layers: ngl.min(n_main),
        n_layers: n_main,
        host_mapped: !a.no_mmap,
        ..Default::default()
    };
    for (name, bytes) in &layout.tensors {
        let block = name
            .strip_prefix("blk.")
            .and_then(|r| r.split('.').next())
            .and_then(|n| n.parse::<u32>().ok());
        let on_gpu = match block {
            Some(b) if b >= n_main => {
                if mtp.is_none() {
                    continue; // NextN tensors are only loaded for MTP
                }
                all_on_gpu
            }
            Some(b) => b >= first_gpu_layer && ngl > 0,
            None => all_on_gpu && !name.starts_with("token_embd"),
        };
        if on_gpu && !cpu_patterns.iter().any(|re| re.is_match(name)) {
            est.gpu_weights += bytes;
        } else {
            est.host_weights += bytes;
        }
    }

    // KV cache for the attention layers (+ the MTP draft context's NextN layers).
    let (bk, bv) = match cfg.kv {
        Some((k, v)) => (kv_elem_bytes(k), kv_elem_bytes(v)),
        None => (2.0, 2.0),
    };
    est.kv_label = match cfg.kv {
        Some((k, v)) if k == v => format!("{k:?}"),
        Some((k, v)) => format!("{k:?}/{v:?}"),
        None => "F16".into(),
    };
    let kv_bytes = |range: std::ops::Range<usize>| {
        let (k, v) = layout.kv_per_token(range);
        ((k as f64 * bk + v as f64 * bv) * f64::from(n_ctx)) as u64
    };
    // Each layer's KV and recurrent state live on the device that runs the layer.
    let split = first_gpu_layer as usize;
    let mtp_kv = if mtp.is_some() {
        kv_bytes(n_main as usize..n_layer as usize)
    } else {
        0
    };
    let kv_host = kv_bytes(0..split);
    let kv_gpu = kv_bytes(split..n_main as usize) + mtp_kv;
    // Recurrent state: one per sequence plus the MTP rollback snapshots.
    let state = layout.recurrent_state_bytes() * (1 + mtp.unwrap_or(0) as u64);
    let state_gpu = state * u64::from(n_main - first_gpu_layer) / u64::from(n_main.max(1));
    let state_host = state - state_gpu;
    // Compute buffers are dominated by n_ubatch rows of logits (the MTP draft context
    // reserves a second set) plus activations.
    let logits = layout.vocab_size * n_ubatch * 4;
    let activations = layout.n_embd * n_ubatch * 4 * 6;
    let compute = logits + activations + if mtp.is_some() { 2 * logits } else { 0 };

    if cfg.n_gpu_layers == 0 {
        est.host_other = kv_host + kv_gpu + state + compute;
    } else {
        if a.no_kv_offload {
            est.host_other += kv_host + kv_gpu + state;
        } else {
            est.gpu_kv = kv_gpu;
            est.gpu_state = state_gpu;
            est.host_other += kv_host + state_host;
        }
        est.gpu_compute = compute;
        est.gpu_runtime = GPU_RUNTIME_BYTES;
    }

    // What is free right now on the devices llama.cpp would use.
    if cfg.n_gpu_layers > 0 {
        if let Ok(devices) = devices() {
            let gpus: Vec<_> = devices
                .into_iter()
                .filter(|d| {
                    matches!(
                        d.device_type,
                        llama_cpp_2::LlamaBackendDeviceType::Gpu
                            | llama_cpp_2::LlamaBackendDeviceType::IntegratedGpu
                    )
                })
                .filter(|d| a.devices.is_empty() || a.devices.contains(&d.index))
                .collect();
            if !gpus.is_empty() {
                est.gpu_free = Some(gpus.iter().map(|d| d.memory_free as u64).sum());
                est.gpu_names = gpus.iter().map(|d| d.name.clone()).collect();
            }
        }
    }
    if let Ok(mut sys) = sysinfo::System::new() {
        sys.refresh_memory();
        est.host_available = sys.available_memory();
    }
    Ok(est)
}

/// How many models stay loaded at once (`SHIMMY_MAX_LOADED_MODELS`, default 1).
/// Every resident model holds its weights in VRAM, so switching models evicts the
/// least recently used one *before* loading the next.
fn max_loaded_models() -> usize {
    std::env::var("SHIMMY_MAX_LOADED_MODELS")
        .ok()
        .and_then(|v| v.parse().ok())
        .filter(|&n: &usize| n > 0)
        .unwrap_or(1)
}

pub struct LlamaEngine {
    cfg: Arc<LlamaConfig>,
    max_models: usize,
    /// Base path -> last load time (unix ms), persisted to `recent_models.json`.
    history: Mutex<std::collections::HashMap<PathBuf, u64>>,
    /// Most recently used last.
    models: Mutex<Vec<(ModelKey, Arc<LoadedLlama>)>>,
    /// Serialises loading so two different models are never allocated concurrently.
    load_lock: tokio::sync::Mutex<()>,
}

impl LlamaEngine {
    pub fn new(cfg: LlamaConfig) -> Self {
        Self {
            cfg: Arc::new(cfg),
            max_models: max_loaded_models(),
            history: Mutex::new(load_history()),
            models: Mutex::new(Vec::new()),
            load_lock: tokio::sync::Mutex::new(()),
        }
    }

    /// Return a resident model and mark it most recently used.
    fn cached(&self, key: &ModelKey) -> Result<Option<Arc<LoadedLlama>>> {
        let mut models = self
            .models
            .lock()
            .map_err(|_| anyhow!("llama model cache poisoned"))?;
        let Some(idx) = models.iter().position(|(k, _)| k == key) else {
            return Ok(None);
        };
        let entry = models.remove(idx);
        let model = entry.1.clone();
        models.push(entry);
        Ok(Some(model))
    }
}

#[async_trait]
impl InferenceEngine for LlamaEngine {
    async fn load(&self, spec: &ModelSpec) -> Result<Box<dyn LoadedModel>> {
        let key = (spec.base_path.clone(), spec.lora_path.clone());
        if let Some(model) = self.cached(&key)? {
            return Ok(Box::new(LlamaHandle(model)));
        }

        let _loading = self.load_lock.lock().await;
        // Another request may have loaded it while we waited for the lock.
        if let Some(model) = self.cached(&key)? {
            return Ok(Box::new(LlamaHandle(model)));
        }
        {
            let mut models = self
                .models
                .lock()
                .map_err(|_| anyhow!("llama model cache poisoned"))?;
            while models.len() >= self.max_models {
                let (evicted, _) = models.remove(0);
                // VRAM is released once in-flight requests drop their handles.
                info!(model = %evicted.0.display(), "Unloading model to make room");
            }
        }

        let spec_owned = spec.clone();
        let cfg = self.cfg.clone();
        let loaded = tokio::task::spawn_blocking(move || LoadedLlama::load(spec_owned, cfg))
            .await
            .map_err(|e| anyhow!("llama.cpp load task panicked: {e}"))??;
        let loaded = Arc::new(loaded);

        self.models
            .lock()
            .map_err(|_| anyhow!("llama model cache poisoned"))?
            .push((key, loaded.clone()));
        self.record_load(&spec.base_path, loaded.loaded_at_ms);
        Ok(Box::new(LlamaHandle(loaded)))
    }

    fn loaded_models(&self) -> Vec<crate::engine::LoadedModelInfo> {
        let Ok(models) = self.models.lock() else {
            return Vec::new();
        };
        let mut out: Vec<_> = models.iter().map(|(_, m)| m.info()).collect();
        out.sort_by_key(|m| std::cmp::Reverse(m.last_used_ms.max(m.loaded_at_ms)));
        out
    }

    fn recent_models(&self) -> Vec<(PathBuf, u64)> {
        let Ok(history) = self.history.lock() else {
            return Vec::new();
        };
        let mut out: Vec<_> = history.iter().map(|(p, t)| (p.clone(), *t)).collect();
        out.sort_by_key(|(_, t)| std::cmp::Reverse(*t));
        out
    }

    fn unload(&self, path: &std::path::Path) -> bool {
        let Ok(mut models) = self.models.lock() else {
            return false;
        };
        let before = models.len();
        models.retain(|((p, _), _)| p != path);
        let unloaded = models.len() != before;
        if unloaded {
            info!(model = %path.display(), "Model unloaded");
        }
        unloaded
    }
}

/// How many entries `recent_models.json` keeps.
const HISTORY_LIMIT: usize = 200;

fn history_file() -> Option<PathBuf> {
    Some(
        dirs::data_local_dir()?
            .join("shimmy")
            .join("recent_models.json"),
    )
}

fn load_history() -> std::collections::HashMap<PathBuf, u64> {
    history_file()
        .and_then(|f| std::fs::read(f).ok())
        .and_then(|bytes| serde_json::from_slice(&bytes).ok())
        .unwrap_or_default()
}

impl LlamaEngine {
    fn record_load(&self, path: &std::path::Path, at_ms: u64) {
        let Ok(mut history) = self.history.lock() else {
            return;
        };
        history.insert(path.to_path_buf(), at_ms);
        // Another shimmy may have recorded loads since we read the file: merge.
        for (p, t) in load_history() {
            let e = history.entry(p).or_insert(t);
            *e = (*e).max(t);
        }
        if history.len() > HISTORY_LIMIT {
            let mut by_age: Vec<_> = history.iter().map(|(p, t)| (*t, p.clone())).collect();
            by_age.sort();
            for (_, p) in by_age.iter().take(history.len() - HISTORY_LIMIT) {
                history.remove(p);
            }
        }
        let Some(file) = history_file() else {
            return;
        };
        let saved = file
            .parent()
            .map_or(Ok(()), std::fs::create_dir_all)
            .and_then(|()| {
                std::fs::write(
                    &file,
                    serde_json::to_vec_pretty(&*history).unwrap_or_default(),
                )
            });
        if let Err(e) = saved {
            tracing::debug!("could not save {}: {e}", file.display());
        }
    }
}

/// LoRA adapter handle; only touched while holding `LoadedLlama::generation`.
struct Lora(LlamaLoraAdapter);
// SAFETY: the adapter is a plain llama.cpp object pointer owned by this struct; all
// access is serialised by the `generation` mutex of the owning `LoadedLlama`.
unsafe impl Send for Lora {}

/// What generation mutates, behind one lock: contexts must not be created in
/// parallel from one model (see `LlamaModel::new_context`), a context runs one
/// batch at a time, and the LoRA adapter needs `&mut`.
struct GenState {
    /// Declared first so the context is freed before the LoRA adapter it uses.
    session: Option<Session>,
    lora: Option<Lora>,
}

struct LoadedLlama {
    /// Declared first: the resident context borrows `model` (its lifetime is
    /// erased to `'static`) and must be dropped before it.
    generation: Mutex<GenState>,
    spec: ModelSpec,
    model: LlamaModel,
    cfg: Arc<LlamaConfig>,
    /// Set when the model bundles MTP layers and MTP is enabled.
    mtp: Option<MtpConfig>,
    /// Flipped after MTP fails once, so later requests go straight to plain decoding.
    mtp_failed: AtomicBool,
    loaded_at_ms: u64,
    load_ms: u64,
    /// Unix ms of the last generation request.
    last_used_ms: AtomicU64,
}

impl LoadedLlama {
    fn info(&self) -> crate::engine::LoadedModelInfo {
        crate::engine::LoadedModelInfo {
            path: self.spec.base_path.clone(),
            lora_path: self.spec.lora_path.clone(),
            loaded_at_ms: self.loaded_at_ms,
            load_ms: self.load_ms,
            last_used_ms: self.last_used_ms.load(Ordering::Relaxed),
            n_ctx: self.n_ctx(),
            mtp_draft: self
                .mtp
                .filter(|_| !self.mtp_failed.load(Ordering::Relaxed))
                .map(|m| m.n_max),
            kv_cache: match self.cfg.kv {
                Some((k, v)) if k == v => format!("{k:?}"),
                Some((k, v)) => format!("{k:?}/{v:?}"),
                None => "F16".to_string(),
            },
            backend: match self.cfg.n_gpu_layers {
                0 => "CPU".to_string(),
                n if n >= self.model.n_layer() => compiled_backend().to_string(),
                n => format!("{} ({n} layers)", compiled_backend()),
            },
        }
    }

    fn load(spec: ModelSpec, cfg: Arc<LlamaConfig>) -> Result<Self> {
        let be = backend()?;
        let started = std::time::Instant::now();
        let a = &cfg.args;

        // Override patterns are referenced by pointer until the model is loaded.
        let mut patterns: Vec<CString> = match cfg.moe {
            MoeOffload::All => vec![CString::new(r"\.ffn_(up|down|gate)_(ch|)exps")?],
            MoeOffload::FirstLayers(n) => (0..n)
                .map(|i| CString::new(format!(r"blk\.{i}\.ffn_(up|down|gate)_(ch|)exps")))
                .collect::<std::result::Result<_, _>>()?,
            MoeOffload::None => Vec::new(),
        };
        for p in &a.cpu_tensor {
            patterns.push(CString::new(p.as_str())?);
        }
        // MTP needs the NextN tensors, which llama.cpp skips unless asked; a LoRA
        // would make the bundled draft head disagree with the adapted target.
        let nextn = crate::gguf_meta::nextn_predict_layers(&spec.base_path);
        let mtp = cfg.mtp.filter(|_| nextn > 0 && spec.lora_path.is_none());

        let mut params = LlamaModelParams::default()
            .with_n_gpu_layers(cfg.n_gpu_layers)
            .with_use_mmap(!a.no_mmap)
            .with_use_mlock(a.mlock)
            .with_load_mtp(mtp.is_some());
        if let Some(gpu) = a.main_gpu {
            params = params.with_main_gpu(gpu);
        }
        if let Some(mode) = a.split_mode {
            params = params.with_split_mode(match mode {
                SplitMode::None => LlamaSplitMode::None,
                SplitMode::Layer => LlamaSplitMode::Layer,
                SplitMode::Row => LlamaSplitMode::Row,
                SplitMode::Tensor => LlamaSplitMode::Tensor,
            });
        }
        if !a.devices.is_empty() {
            params = params
                .with_devices(&a.devices)
                .map_err(|e| anyhow!("--devices: {e}"))?;
        }
        if !a.tensor_split.is_empty() {
            params = params
                .with_tensor_split(&a.tensor_split)
                .map_err(|e| anyhow!("--tensor-split: {e}"))?;
        }
        let mut params = std::pin::pin!(params);
        match cfg.moe {
            MoeOffload::All => info!("MoE: keeping all expert tensors on the CPU"),
            MoeOffload::FirstLayers(n) => {
                info!("MoE: keeping expert tensors of the first {n} layers on the CPU")
            }
            MoeOffload::None => {}
        }
        for p in &patterns {
            params.as_mut().add_cpu_buft_override(p);
        }

        info!(
            model = %spec.base_path.display(),
            n_gpu_layers = cfg.n_gpu_layers,
            backend = compiled_backend(),
            mmap = !a.no_mmap,
            mtp_layers = nextn,
            mtp = mtp.is_some(),
            "Loading model with llama.cpp"
        );
        let mut model = LlamaModel::load_from_file(be, &spec.base_path, &params)
            .with_context(|| format!("llama.cpp failed to load {}", spec.base_path.display()))?;

        let lora = match &spec.lora_path {
            Some(path) if path.extension().and_then(|e| e.to_str()) == Some("safetensors") => {
                return Err(anyhow!(
                    "SafeTensors LoRA {} must be converted to GGUF first",
                    path.display()
                ));
            }
            Some(path) => {
                let adapter = model
                    .lora_adapter_init(path)
                    .with_context(|| format!("failed to load LoRA {}", path.display()))?;
                info!(adapter = %path.display(), "LoRA adapter loaded");
                Some(Lora(adapter))
            }
            None => None,
        };

        Ok(Self {
            generation: Mutex::new(GenState {
                session: None,
                lora,
            }),
            spec,
            model,
            cfg,
            mtp,
            mtp_failed: AtomicBool::new(false),
            loaded_at_ms: crate::engine::unix_ms(std::time::SystemTime::now()),
            load_ms: started.elapsed().as_millis() as u64,
            last_used_ms: AtomicU64::new(0),
        })
    }

    fn piece(&self, token: LlamaToken, special: bool) -> String {
        String::from_utf8_lossy(&self.model.vocab().token_to_piece(token, special, None))
            .into_owned()
    }

    /// Apply the model's chat template unless the caller already rendered the prompt.
    fn render_prompt(&self, prompt: &str, raw: bool) -> String {
        if raw {
            return prompt.to_string();
        }
        let template = self.spec.chat_template.clone().or_else(|| {
            self.model
                .chat_template(None)
                .ok()
                .and_then(|t| t.to_string().ok())
        });
        let vocab = self.model.vocab();
        let mut extras = crate::prompt_render::JinjaExtras::for_model(&self.spec.name);
        extras.bos_token = Some(self.piece(vocab.bos(), true));
        extras.eos_token = Some(self.piece(vocab.eos(), true));
        let family =
            crate::prompt_render::family_from_spec(self.spec.template.as_deref(), &self.spec.name);
        crate::prompt_render::render_completion_prompt_with_extras(
            prompt,
            template.as_deref(),
            family,
            false,
            &extras,
        )
        .text
    }

    fn tokenize(&self, text: &str) -> Vec<LlamaToken> {
        let vocab = self.model.vocab();
        let bos = self.piece(vocab.bos(), true);
        // Templates usually emit the BOS text themselves; don't add a second one.
        let add_special = bos.is_empty() || !text.starts_with(&bos);
        vocab.tokenize(text.as_bytes(), add_special, true)
    }

    fn sampler(&self, opts: &GenOptions) -> LlamaSampler {
        let mut chain = Vec::new();
        if (opts.repeat_penalty - 1.0).abs() > f32::EPSILON {
            chain.push(LlamaSampler::penalties(
                self.model.n_vocab(),
                PENALTY_LAST_N,
                opts.repeat_penalty,
                0.0,
                0.0,
            ));
        }
        if opts.temperature <= 0.0 {
            chain.push(LlamaSampler::greedy());
        } else {
            if opts.top_k > 0 {
                chain.push(LlamaSampler::top_k(opts.top_k));
            }
            if opts.top_p > 0.0 && opts.top_p < 1.0 {
                chain.push(LlamaSampler::top_p(opts.top_p, 1));
            }
            chain.push(LlamaSampler::temp(opts.temperature));
            chain.push(LlamaSampler::dist(opts.seed.unwrap_or(RANDOM_SEED)));
        }
        LlamaSampler::chain_simple(chain)
    }

    fn n_ctx(&self) -> u32 {
        u32::try_from(self.spec.ctx_len)
            .unwrap_or(u32::MAX)
            .min(self.model.n_ctx_train())
            .max(512)
    }

    /// Logical batch: `--batch-size`, else min(ctx, 2048).
    fn n_batch(&self) -> u32 {
        let n_ctx = self.n_ctx();
        self.cfg
            .args
            .batch_size
            .unwrap_or(MAX_BATCH)
            .clamp(MIN_BATCH, n_ctx)
    }

    fn context_params(&self) -> LlamaContextParams {
        let a = &self.cfg.args;
        let n_batch = self.n_batch();
        let n_ubatch = a.ubatch_size.unwrap_or(512).clamp(1, n_batch);
        let threads = a
            .threads
            .or(self.spec.n_threads)
            .unwrap_or_else(default_thread_count);
        let mut p = LlamaContextParams::default()
            .with_n_ctx(NonZeroU32::new(self.n_ctx()))
            .with_n_batch(n_batch)
            .with_n_ubatch(n_ubatch)
            .with_n_threads(threads)
            .with_n_threads_batch(a.threads_batch.unwrap_or(threads))
            .with_flash_attention_policy(match a.flash_attn {
                FlashAttn::Auto => -1,
                FlashAttn::Off => 0,
                FlashAttn::On => 1,
            })
            .with_offload_kqv(!a.no_kv_offload)
            .with_op_offload(!a.no_op_offload);
        if let Some((k, v)) = self.cfg.kv {
            p = p.with_type_k(k).with_type_v(v);
        }
        if let Some(r) = a.rope_scaling {
            p = p.with_rope_scaling_type(match r {
                RopeScaling::None => RopeScalingType::None,
                RopeScaling::Linear => RopeScalingType::Linear,
                RopeScaling::Yarn => RopeScalingType::Yarn,
            });
        }
        if let Some(v) = a.rope_freq_base {
            p = p.with_rope_freq_base(v);
        }
        if let Some(v) = a.rope_freq_scale {
            p = p.with_rope_freq_scale(v);
        }
        if let Some(v) = a.yarn_ext_factor {
            p = p.with_yarn_ext_factor(v);
        }
        if let Some(v) = a.yarn_attn_factor {
            p = p.with_yarn_attn_factor(v);
        }
        if let Some(v) = a.yarn_beta_fast {
            p = p.with_yarn_beta_fast(v);
        }
        if let Some(v) = a.yarn_beta_slow {
            p = p.with_yarn_beta_slow(v);
        }
        if let Some(v) = a.yarn_orig_ctx {
            p = p.with_yarn_orig_ctx(v);
        }
        p
    }

    /// Create the model's resident context (MTP target + draft when available).
    fn new_session(&self, be: &LlamaBackend, lora: Option<&mut Lora>) -> Result<Session> {
        let recurrent = self.model.is_recurrent() || self.model.is_hybrid();
        let n_ctx = self.n_ctx();
        if let Some(cfg) = self
            .mtp
            .filter(|_| !self.mtp_failed.load(Ordering::Relaxed))
        {
            match self.mtp_speculative(be, cfg) {
                Ok(spec) => {
                    info!(n_ctx, recurrent, mtp = cfg.n_max, "llama.cpp context ready");
                    // SAFETY: only the lifetime changes. The session lives in
                    // `LoadedLlama::generation`, which is dropped before `model`.
                    let spec = unsafe {
                        std::mem::transmute::<MtpSpeculative<'_>, MtpSpeculative<'static>>(spec)
                    };
                    return Ok(Session::new(Ctx::Mtp(spec), recurrent));
                }
                Err(e) => {
                    tracing::warn!(
                        "MTP unavailable for {}, using plain decoding: {e:#}",
                        self.spec.name
                    );
                    self.mtp_failed.store(true, Ordering::Relaxed);
                }
            }
        }
        let mut ctx = self
            .model
            .new_context(be, self.context_params())
            .with_context(|| match self.cfg.kv {
                Some((k, v)) => {
                    format!("failed to create llama.cpp context (KV cache {k:?}/{v:?})")
                }
                None => "failed to create llama.cpp context".to_string(),
            })?;
        if let Some(Lora(adapter)) = lora {
            ctx.lora_adapter_set(adapter, 1.0)
                .map_err(|e| anyhow!("failed to attach LoRA adapter: {e:?}"))?;
        }
        info!(n_ctx, recurrent, "llama.cpp context ready");
        // SAFETY: as above.
        let ctx = unsafe { std::mem::transmute::<LlamaContext<'_>, LlamaContext<'static>>(ctx) };
        Ok(Session::new(Ctx::Plain(ctx), recurrent))
    }

    fn generate(
        &self,
        prompt: &str,
        opts: &GenOptions,
        on_token: Option<Box<dyn FnMut(String) + Send>>,
        cancel: &AtomicBool,
    ) -> Result<GenerationOutput> {
        let be = backend()?;
        self.last_used_ms.store(
            crate::engine::unix_ms(std::time::SystemTime::now()),
            Ordering::Relaxed,
        );
        // Rendering and tokenising don't touch the context: do them before queueing.
        let text = self.render_prompt(prompt, opts.raw_prompt);
        let tokens = self.tokenize(&text);
        if tokens.is_empty() {
            return Err(anyhow!("prompt produced no tokens"));
        }
        let n_ctx = self.n_ctx();
        if tokens.len() >= n_ctx as usize {
            return Err(anyhow!(
                "prompt is {} tokens but the context window is {n_ctx}; raise --ctx",
                tokens.len()
            ));
        }

        let mut state = self
            .generation
            .lock()
            .map_err(|_| anyhow!("llama generation lock poisoned"))?;
        if cancel.load(Ordering::Relaxed) {
            return Err(anyhow!("request cancelled while queued"));
        }
        let GenState { session, lora } = &mut *state;
        let session = match session {
            Some(s) => s,
            None => session.insert(self.new_session(be, lora.as_mut())?),
        };
        let result = self.run(session, &tokens, opts, on_token, cancel);
        if result.is_err() {
            // The context may hold a half-decoded batch; start the next request clean.
            session.clear();
        }
        result
    }

    fn run(
        &self,
        session: &mut Session,
        tokens: &[LlamaToken],
        opts: &GenOptions,
        on_token: Option<Box<dyn FnMut(String) + Send>>,
        cancel: &AtomicBool,
    ) -> Result<GenerationOutput> {
        let n_ctx = self.n_ctx() as usize;
        let t_prefill = std::time::Instant::now();
        let reused = session.reuse(tokens);
        session.prefill(tokens, reused, self.n_batch() as usize)?;
        info!(
            prompt = tokens.len(),
            reused,
            ms = t_prefill.elapsed().as_millis() as u64,
            "prefill"
        );

        let run = Run {
            n_ctx,
            max_tokens: opts.max_tokens,
            cancel,
        };
        let mut stream = TextStream::new(&opts.stop_tokens, on_token);
        let mut sampler = self.sampler(opts);
        sampler.accept_many(tokens.iter());

        let Session { ctx, cached, .. } = &mut *session;
        let outcome = match ctx {
            Ctx::Plain(ctx) => self.decode_plain(ctx, cached, &run, &mut sampler, &mut stream),
            Ctx::Mtp(spec) => self.decode_mtp(spec, cached, &run, &mut sampler, &mut stream),
        }?;
        session.settle();

        Ok(GenerationOutput {
            text: stream.finish(),
            usage: Some(TokenUsage {
                prompt_tokens: tokens.len(),
                completion_tokens: outcome.completion_tokens,
                total_tokens: tokens.len() + outcome.completion_tokens,
            }),
            finish_reason: Some(outcome.finish.to_string()),
        })
    }

    /// Target + MTP draft contexts. The target keeps `n_max` recurrent-state
    /// snapshots so hybrid models (qwen35) can roll back rejected draft tokens.
    fn mtp_speculative<'m>(
        &'m self,
        be: &LlamaBackend,
        cfg: MtpConfig,
    ) -> Result<MtpSpeculative<'m>> {
        let target = self
            .model
            .new_context(be, self.context_params().with_n_rs_seq(cfg.n_max as u32))
            .context("failed to create MTP target context")?;
        let draft = self
            .model
            .new_context_with_ctx_other(
                be,
                self.context_params()
                    .with_context_type(LlamaContextType::Mtp)
                    .with_n_rs_seq(0),
                &target,
            )
            .context("failed to create MTP draft context")?;
        MtpSpeculative::new(
            target,
            draft,
            MtpSpeculativeParams {
                n_max: cfg.n_max,
                n_min: 0,
                p_min: cfg.p_min,
            },
        )
        .map_err(|e| anyhow!("{e}"))
    }

    /// `history` holds the tokens in the context (the prompt after prefill); every
    /// decoded token is appended to it.
    fn decode_plain(
        &self,
        ctx: &mut LlamaContext<'static>,
        history: &mut Vec<LlamaToken>,
        run: &Run,
        sampler: &mut LlamaSampler,
        stream: &mut TextStream,
    ) -> Result<Outcome> {
        let vocab = self.model.vocab();
        let mut batch = LlamaBatch::new(1, 1);
        let mut out = Outcome::default();
        let t_decode = std::time::Instant::now();
        while history.len() < run.n_ctx {
            // `sample` also feeds the chosen token back into the sampler chain.
            let token = sampler.sample(ctx, -1);
            if out.emit(&vocab, token, stream, run) {
                break;
            }
            batch.clear();
            batch.add(token, history.len() as i32, &[0], true)?;
            ctx.decode(&mut batch).context("token decode failed")?;
            history.push(token);
        }
        let secs = t_decode.elapsed().as_secs_f64();
        info!(
            tokens = out.completion_tokens,
            tok_s = format!("{:.1}", out.completion_tokens as f64 / secs),
            "decode"
        );
        Ok(out)
    }

    /// Speculative decoding with the model's own MTP head: draft up to `n_max`
    /// tokens, verify them in one target batch, keep the longest prefix the target
    /// sampler agrees with. Every emitted token is sampled from the target, so the
    /// output follows the same distribution as plain decoding.
    fn decode_mtp(
        &self,
        spec: &mut MtpSpeculative<'static>,
        history: &mut Vec<LlamaToken>,
        run: &Run,
        sampler: &mut LlamaSampler,
        stream: &mut TextStream,
    ) -> Result<Outcome> {
        let mtp_err = |e: llama_cpp_2::speculative::MtpSpeculativeError| anyhow!("MTP: {e}");
        // Also clears a draft left pending by a previous request that stopped mid-verify.
        spec.begin(history).map_err(mtp_err)?;

        let vocab = self.model.vocab();
        let mut batch = LlamaBatch::new(MTP_MAX_DRAFT as usize + 1, 1);
        let mut out = Outcome::default();
        // Tokens at positions < n_cur (prompt + accepted output).
        let mut n_cur = history.len();
        let t_decode = std::time::Instant::now();
        let mut id_last = sampler.sample(spec.target_context(), -1);
        let (mut drafted, mut accepted) = (0usize, 0usize);

        loop {
            if out.emit(&vocab, id_last, stream, run) || n_cur >= run.n_ctx {
                break;
            }
            let room = (run.max_tokens - out.completion_tokens).min(run.n_ctx - n_cur - 1);
            let mut draft = spec
                .draft(n_cur as i32, id_last, history)
                .map_err(mtp_err)?;
            let had_draft = !draft.is_empty();
            draft.truncate(room);
            // Drafting wrote speculative rows into the draft context from n_cur on;
            // `process` below re-adds those positions from the target's hidden states.
            spec.draft_context_mut()
                .kv_cache_seq_rm(0, Some(n_cur as u32), None)
                .map_err(|e| anyhow!("MTP draft reset failed: {e}"))?;

            // Verify: id_last plus the draft, logits for every row.
            batch.clear();
            batch.add(id_last, n_cur as i32, &[0], true)?;
            for (i, &t) in draft.iter().enumerate() {
                batch.add(t, (n_cur + 1 + i) as i32, &[0], true)?;
            }
            spec.target_context_mut()
                .decode(&mut batch)
                .context("MTP verify decode failed")?;
            spec.process(&batch).map_err(mtp_err)?;
            history.push(id_last);

            // Sample-and-match: row i's target sample must equal draft[i].
            let mut n_ok = 0;
            let mut stop = false;
            let next = loop {
                let t = sampler.sample(spec.target_context(), n_ok as i32);
                if n_ok < draft.len() && t == draft[n_ok] {
                    n_ok += 1;
                    if out.emit(&vocab, t, stream, run) {
                        stop = true;
                        break t;
                    }
                    history.push(t);
                    continue;
                }
                break t;
            };
            drafted += draft.len();
            accepted += n_ok;
            if stop {
                // The verify rows past `history` are dropped by `Session::settle`.
                break;
            }

            // Keep id_last and the accepted drafts; drop the rejected tail from
            // both contexts (the target restores its recurrent-state snapshot).
            n_cur += 1 + n_ok;
            spec.target_context_mut()
                .kv_cache_seq_rm(0, Some(n_cur as u32), None)
                .map_err(|e| anyhow!("MTP target rollback failed: {e}"))?;
            spec.draft_context_mut()
                .kv_cache_seq_rm(0, Some(n_cur as u32), None)
                .map_err(|e| anyhow!("MTP draft rollback failed: {e}"))?;
            if had_draft {
                spec.accept(n_ok as u16).map_err(mtp_err)?;
            }
            id_last = next;
        }

        let secs = t_decode.elapsed().as_secs_f64();
        info!(
            tokens = out.completion_tokens,
            tok_s = format!("{:.1}", out.completion_tokens as f64 / secs),
            drafted,
            accepted,
            rate = format!("{:.0}%", 100.0 * accepted as f64 / drafted.max(1) as f64),
            "MTP decode"
        );
        Ok(out)
    }
}

/// Per-request decoding limits shared by the plain and MTP loops.
struct Run<'a> {
    n_ctx: usize,
    max_tokens: usize,
    /// Set when the client goes away.
    cancel: &'a AtomicBool,
}

struct Outcome {
    completion_tokens: usize,
    finish: &'static str,
}

impl Default for Outcome {
    fn default() -> Self {
        Self {
            completion_tokens: 0,
            finish: "length",
        }
    }
}

impl Outcome {
    /// Count and stream one sampled token. Returns true when generation must stop.
    fn emit(
        &mut self,
        vocab: &llama_cpp_2::vocab::LlamaVocab<'_>,
        token: LlamaToken,
        stream: &mut TextStream,
        run: &Run,
    ) -> bool {
        if self.completion_tokens >= run.max_tokens {
            return true;
        }
        if run.cancel.load(Ordering::Relaxed) {
            self.finish = "cancelled";
            return true;
        }
        self.completion_tokens += 1;
        if vocab.is_eog(token) || stream.push(&vocab.token_to_piece(token, false, None)) {
            self.finish = "stop";
            return true;
        }
        self.completion_tokens >= run.max_tokens
    }
}

struct LlamaHandle(Arc<LoadedLlama>);

/// Flags the running generation as cancelled when the request future is dropped
/// (client disconnected): the blocking decode loop keeps running otherwise.
struct CancelOnDrop(Arc<AtomicBool>);

impl Drop for CancelOnDrop {
    fn drop(&mut self) {
        self.0.store(true, Ordering::Relaxed);
    }
}

#[async_trait]
impl LoadedModel for LlamaHandle {
    async fn generate(
        &self,
        prompt: &str,
        opts: GenOptions,
        on_token: Option<Box<dyn FnMut(String) + Send>>,
    ) -> Result<String> {
        Ok(self
            .generate_with_metadata(prompt, opts, on_token)
            .await?
            .text)
    }

    async fn generate_with_metadata(
        &self,
        prompt: &str,
        opts: GenOptions,
        on_token: Option<Box<dyn FnMut(String) + Send>>,
    ) -> Result<GenerationOutput> {
        let model = self.0.clone();
        let prompt = prompt.to_string();
        let cancel = Arc::new(AtomicBool::new(false));
        let _cancel_on_drop = CancelOnDrop(cancel.clone());
        tokio::task::spawn_blocking(move || model.generate(&prompt, &opts, on_token, &cancel))
            .await
            .map_err(|e| anyhow!("llama.cpp generation task panicked: {e}"))?
    }
}

/// Accumulates generated bytes into text, emitting only complete UTF-8 characters
/// (a character may span several tokens, Issue #139) and holding back anything that
/// could still turn into a stop string.
struct TextStream<'a> {
    stops: &'a [String],
    on_token: Option<Box<dyn FnMut(String) + Send>>,
    pending: Vec<u8>,
    text: String,
    emitted: usize,
}

impl<'a> TextStream<'a> {
    fn new(stops: &'a [String], on_token: Option<Box<dyn FnMut(String) + Send>>) -> Self {
        Self {
            stops,
            on_token,
            pending: Vec::new(),
            text: String::new(),
            emitted: 0,
        }
    }

    /// Returns true once a stop string has been produced (it is cut from the text).
    fn push(&mut self, bytes: &[u8]) -> bool {
        self.pending.extend_from_slice(bytes);
        let valid = match std::str::from_utf8(&self.pending) {
            Ok(s) => s.len(),
            // Incomplete trailing sequence: wait for the next token.
            Err(e) if e.error_len().is_none() => e.valid_up_to(),
            // Genuinely invalid bytes: don't stall, replace them.
            Err(_) => {
                let lossy = String::from_utf8_lossy(&self.pending).into_owned();
                self.pending.clear();
                self.text.push_str(&lossy);
                return self.after_append();
            }
        };
        let chunk: Vec<u8> = self.pending.drain(..valid).collect();
        self.text
            .push_str(std::str::from_utf8(&chunk).expect("validated above"));
        self.after_append()
    }

    fn after_append(&mut self) -> bool {
        let earliest_stop = self
            .stops
            .iter()
            .filter(|s| !s.is_empty())
            .filter_map(|s| self.text[self.emitted.min(self.text.len())..].find(s.as_str()))
            .min();
        if let Some(rel) = earliest_stop {
            self.text.truncate(self.emitted + rel);
            self.pending.clear();
            self.emit_up_to(self.text.len());
            return true;
        }
        let hold = self.stop_prefix_len();
        self.emit_up_to(self.text.len() - hold);
        false
    }

    /// Length of the longest suffix of the text that is a proper prefix of a stop string.
    fn stop_prefix_len(&self) -> usize {
        let tail = &self.text[self.emitted..];
        self.stops
            .iter()
            .flat_map(|stop| {
                stop.char_indices()
                    .skip(1)
                    .map(move |(i, _)| &stop[..i])
                    .filter(|prefix| tail.ends_with(prefix))
                    .map(str::len)
            })
            .max()
            .unwrap_or(0)
    }

    fn emit_up_to(&mut self, end: usize) {
        if end > self.emitted {
            if let Some(cb) = self.on_token.as_mut() {
                cb(self.text[self.emitted..end].to_string());
            }
            self.emitted = end;
        }
    }

    fn finish(mut self) -> String {
        if !self.pending.is_empty() {
            let rest = String::from_utf8_lossy(&self.pending).into_owned();
            self.text.push_str(&rest);
        }
        self.emit_up_to(self.text.len());
        self.text
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex as StdMutex;

    type Sink = Box<dyn FnMut(String) + Send>;

    fn collector() -> (Arc<StdMutex<Vec<String>>>, Sink) {
        let out = Arc::new(StdMutex::new(Vec::new()));
        let sink = out.clone();
        (out, Box::new(move |s| sink.lock().unwrap().push(s)))
    }

    #[test]
    fn multibyte_characters_split_across_tokens_are_joined() {
        let (out, cb) = collector();
        let stops = Vec::new();
        let mut s = TextStream::new(&stops, Some(cb));
        let bytes = "你好".as_bytes();
        for b in bytes {
            assert!(!s.push(&[*b]));
        }
        assert_eq!(s.finish(), "你好");
        assert_eq!(out.lock().unwrap().concat(), "你好");
        assert!(out.lock().unwrap().iter().all(|p| !p.contains('\u{FFFD}')));
    }

    #[test]
    fn stop_string_is_cut_and_never_streamed() {
        let (out, cb) = collector();
        let stops = vec!["<|im_end|>".to_string()];
        let mut s = TextStream::new(&stops, Some(cb));
        assert!(!s.push(b"Hello"));
        assert!(!s.push(b" <|im"));
        assert!(s.push(b"_end|> trailing"));
        assert_eq!(s.finish(), "Hello ");
        assert_eq!(out.lock().unwrap().concat(), "Hello ");
    }

    #[test]
    fn held_back_prefix_is_released_when_it_is_not_a_stop() {
        let (out, cb) = collector();
        let stops = vec!["</s>".to_string()];
        let mut s = TextStream::new(&stops, Some(cb));
        assert!(!s.push(b"a <"));
        assert_eq!(out.lock().unwrap().concat(), "a ");
        assert!(!s.push(b"b"));
        assert_eq!(s.finish(), "a <b");
        assert_eq!(out.lock().unwrap().concat(), "a <b");
    }

    #[test]
    fn invalid_utf8_does_not_stall() {
        let stops = Vec::new();
        let mut s = TextStream::new(&stops, None);
        s.push(&[0xFF, b'o', b'k']);
        assert_eq!(s.finish(), "\u{FFFD}ok");
    }

    #[test]
    fn engine_options_map_to_offload_modes() {
        let mut args = EngineArgs {
            gpu_backend: Some("cpu".into()),
            ..EngineArgs::default()
        };
        args.llama.n_cpu_moe = Some(4);
        args.llama.n_gpu_layers = Some(20);
        let cfg = LlamaConfig::from_args(&args).unwrap();
        assert_eq!(
            cfg.n_gpu_layers, 0,
            "--gpu-backend cpu wins over --n-gpu-layers"
        );
        assert_eq!(cfg.moe, MoeOffload::FirstLayers(4));

        let mut args = EngineArgs::default();
        args.llama.cpu_moe = true;
        assert_eq!(LlamaConfig::from_args(&args).unwrap().moe, MoeOffload::All);
        args.llama.cpu_moe = false;
        args.llama.n_cpu_moe = Some(0);
        assert_eq!(LlamaConfig::from_args(&args).unwrap().moe, MoeOffload::None);
    }

    #[test]
    fn invalid_engine_options_are_rejected() {
        let mut args = EngineArgs {
            kv_quant: "q3".into(),
            ..EngineArgs::default()
        };
        assert!(LlamaConfig::from_args(&args).is_err());
        args.kv_quant = "auto".into();
        args.llama.mtp = Some("99".into());
        assert!(LlamaConfig::from_args(&args).is_err());
        args.llama.mtp = None;
        args.llama.mtp_p_min = Some(1.5);
        assert!(LlamaConfig::from_args(&args).is_err());
        args.llama.mtp = Some("off".into());
        assert!(LlamaConfig::from_args(&args).unwrap().mtp.is_none());
    }

    #[test]
    fn kv_quant_values_parse() {
        assert_eq!(parse_kv_quant("auto").unwrap(), None);
        assert_eq!(parse_kv_quant("").unwrap(), None);
        assert_eq!(
            parse_kv_quant("q8_0").unwrap(),
            Some((KvCacheType::Q8_0, KvCacheType::Q8_0))
        );
        assert_eq!(
            parse_kv_quant("int4").unwrap(),
            Some((KvCacheType::Q4_0, KvCacheType::Q4_0))
        );
        assert_eq!(
            parse_kv_quant("F16, Q4_0").unwrap(),
            Some((KvCacheType::F16, KvCacheType::Q4_0))
        );
        assert!(parse_kv_quant("q3_k").is_err());
        assert!(parse_kv_quant("q8_0,").is_err());
    }

    #[test]
    fn mtp_values_parse() {
        assert_eq!(parse_mtp("auto").unwrap(), Some(MTP_DEFAULT_DRAFT));
        assert_eq!(parse_mtp("").unwrap(), Some(MTP_DEFAULT_DRAFT));
        assert_eq!(parse_mtp("off").unwrap(), None);
        assert_eq!(parse_mtp("0").unwrap(), None);
        assert_eq!(parse_mtp("5").unwrap(), Some(5));
        assert!(parse_mtp("17").is_err());
        assert!(parse_mtp("fast").is_err());
    }
}
