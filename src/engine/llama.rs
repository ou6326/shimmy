//! llama.cpp inference engine, via the upstream `llama-cpp-2` bindings.
//!
//! GPU support is chosen at build time (`llama-cuda`, `llama-vulkan`, `llama-metal`,
//! `llama-opencl`); without one of those the engine runs on the CPU.

use super::{GenOptions, GenerationOutput, InferenceEngine, LoadedModel, ModelSpec, TokenUsage};
use anyhow::{anyhow, Context as _, Result};
use async_trait::async_trait;
use llama_cpp_2::context::params::{KvCacheType, LlamaContextParams, LlamaContextType};
use llama_cpp_2::context::LlamaContext;
use llama_cpp_2::llama_backend::LlamaBackend;
use llama_cpp_2::llama_batch::LlamaBatch;
use llama_cpp_2::model::params::LlamaModelParams;
use llama_cpp_2::model::{LlamaLoraAdapter, LlamaModel};
use llama_cpp_2::sampling::LlamaSampler;
use llama_cpp_2::speculative::{MtpSpeculative, MtpSpeculativeParams};
use llama_cpp_2::token::LlamaToken;
use std::ffi::CString;
use std::num::NonZeroU32;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use tracing::info;

mod session;
use session::{Ctx, Session};

/// Maximum prompt tokens submitted per `llama_decode` call.
const MAX_BATCH: usize = 2048;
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

fn mtp_from_env() -> Option<MtpConfig> {
    let value = std::env::var("SHIMMY_MTP").unwrap_or_default();
    let n_max = parse_mtp(&value).unwrap_or_else(|e| {
        tracing::warn!("{e}; MTP disabled");
        None
    })?;
    let p_min = std::env::var("SHIMMY_MTP_P_MIN")
        .ok()
        .and_then(|v| v.parse::<f32>().ok())
        .filter(|p| (0.0..=1.0).contains(p))
        .unwrap_or(0.0);
    Some(MtpConfig { n_max, p_min })
}

fn kv_types_from_env() -> KvTypes {
    let value = std::env::var("SHIMMY_KV_QUANT").unwrap_or_default();
    parse_kv_quant(&value).unwrap_or_else(|e| {
        tracing::warn!("{e}; using the default F16 KV cache");
        None
    })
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
    n_gpu_layers: u32,
    moe: MoeOffload,
    kv: KvTypes,
    mtp: Option<MtpConfig>,
    max_models: usize,
    /// Most recently used last.
    models: Mutex<Vec<(ModelKey, Arc<LoadedLlama>)>>,
    /// Serialises loading so two different models are never allocated concurrently.
    load_lock: tokio::sync::Mutex<()>,
}

impl LlamaEngine {
    /// `gpu_backend = Some("cpu")` forces CPU inference; anything else offloads every
    /// layer to the compiled GPU backend (if any).
    pub fn new(gpu_backend: Option<&str>, cpu_moe: bool, n_cpu_moe: Option<usize>) -> Self {
        let force_cpu = gpu_backend.is_some_and(|b| b.eq_ignore_ascii_case("cpu"));
        let n_gpu_layers = if force_cpu || compiled_backend() == "CPU" {
            0
        } else {
            999
        };
        let moe = match (cpu_moe, n_cpu_moe) {
            (true, _) => MoeOffload::All,
            (false, Some(n)) if n > 0 => MoeOffload::FirstLayers(n),
            _ => MoeOffload::None,
        };
        Self {
            n_gpu_layers,
            moe,
            kv: kv_types_from_env(),
            mtp: mtp_from_env(),
            max_models: max_loaded_models(),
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
        let (n_gpu_layers, moe, kv, mtp) = (self.n_gpu_layers, self.moe, self.kv, self.mtp);
        let loaded = tokio::task::spawn_blocking(move || {
            LoadedLlama::load(spec_owned, n_gpu_layers, moe, kv, mtp)
        })
        .await
        .map_err(|e| anyhow!("llama.cpp load task panicked: {e}"))??;
        let loaded = Arc::new(loaded);

        self.models
            .lock()
            .map_err(|_| anyhow!("llama model cache poisoned"))?
            .push((key, loaded.clone()));
        Ok(Box::new(LlamaHandle(loaded)))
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
    kv: KvTypes,
    /// Set when the model bundles MTP layers and MTP is enabled.
    mtp: Option<MtpConfig>,
    /// Flipped after MTP fails once, so later requests go straight to plain decoding.
    mtp_failed: AtomicBool,
}

impl LoadedLlama {
    fn load(
        spec: ModelSpec,
        n_gpu_layers: u32,
        moe: MoeOffload,
        kv: KvTypes,
        mtp: Option<MtpConfig>,
    ) -> Result<Self> {
        let be = backend()?;

        // Override patterns are referenced by pointer until the model is loaded.
        let patterns: Vec<CString> = match moe {
            MoeOffload::FirstLayers(n) => (0..n)
                .map(|i| CString::new(format!(r"blk\.{i}\.ffn_(up|down|gate)_(ch|)exps")))
                .collect::<std::result::Result<_, _>>()?,
            _ => Vec::new(),
        };
        // MTP needs the NextN tensors, which llama.cpp skips unless asked; a LoRA
        // would make the bundled draft head disagree with the adapted target.
        let nextn = crate::gguf_meta::nextn_predict_layers(&spec.base_path);
        let mtp = mtp.filter(|_| nextn > 0 && spec.lora_path.is_none());
        let mut params = std::pin::pin!(LlamaModelParams::default()
            .with_n_gpu_layers(n_gpu_layers)
            .with_load_mtp(mtp.is_some()));
        match moe {
            MoeOffload::All => {
                info!("MoE: offloading all expert tensors to CPU");
                params.as_mut().add_cpu_moe_override();
            }
            MoeOffload::FirstLayers(n) => {
                info!("MoE: offloading expert tensors of the first {n} layers to CPU");
                for p in &patterns {
                    params.as_mut().add_cpu_buft_override(p);
                }
            }
            MoeOffload::None => {}
        }

        info!(
            model = %spec.base_path.display(),
            n_gpu_layers,
            backend = compiled_backend(),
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
            kv,
            mtp,
            mtp_failed: AtomicBool::new(false),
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

    fn context_params(&self) -> LlamaContextParams {
        let n_ctx = self.n_ctx();
        let n_batch = n_ctx.min(MAX_BATCH as u32);
        let threads = self.spec.n_threads.unwrap_or_else(default_thread_count);
        let p = LlamaContextParams::default()
            .with_n_ctx(NonZeroU32::new(n_ctx))
            .with_n_batch(n_batch)
            .with_n_ubatch(n_batch.min(512))
            .with_n_threads(threads)
            .with_n_threads_batch(threads);
        match self.kv {
            Some((k, v)) => p.with_type_k(k).with_type_v(v),
            None => p,
        }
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
            .with_context(|| match self.kv {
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
        session.prefill(tokens, reused, n_ctx.min(MAX_BATCH))?;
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
        let e = LlamaEngine::new(Some("cpu"), false, Some(4));
        assert_eq!(e.n_gpu_layers, 0);
        assert_eq!(e.moe, MoeOffload::FirstLayers(4));
        assert_eq!(LlamaEngine::new(None, true, None).moe, MoeOffload::All);
        assert_eq!(LlamaEngine::new(None, false, Some(0)).moe, MoeOffload::None);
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
