use anyhow::Result;
use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use std::path::PathBuf;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GenOptions {
    pub max_tokens: usize,
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: i32,
    pub repeat_penalty: f32,
    pub seed: Option<u32>,
    pub stream: bool,
    #[serde(default)]
    pub stop_tokens: Vec<String>,
    #[serde(default)]
    pub grammar_mode: String,
    #[serde(default)]
    pub fse_reject_patterns: String,
    #[serde(default)]
    pub math_bypass: bool,
    #[serde(default)]
    pub trace_path: String,
    #[serde(default)]
    pub session_id: String,
    /// Force raw completion (bypass chat template). Serde default false.
    #[serde(default)]
    pub raw_prompt: bool,
}

impl Default for GenOptions {
    fn default() -> Self {
        Self {
            max_tokens: 256,
            temperature: 0.7,
            top_p: 0.9,
            top_k: 40,
            repeat_penalty: 1.1,
            seed: None,
            stream: true,
            stop_tokens: Vec::new(),
            grammar_mode: "none".to_string(),
            fse_reject_patterns: String::new(),
            math_bypass: false,
            trace_path: String::new(),
            session_id: String::new(),
            raw_prompt: false,
        }
    }
}

#[derive(Debug, Clone)]
pub struct ModelSpec {
    pub name: String,
    pub base_path: PathBuf,
    pub lora_path: Option<PathBuf>,
    pub template: Option<String>,
    /// The real GGUF `tokenizer.chat_template` (Jinja) for this model, if any.
    /// Populated at registry-load from the GGUF header (see model_registry).
    pub chat_template: Option<String>,
    pub ctx_len: usize,
    pub n_threads: Option<i32>,
}

/// A model the engine holds in memory.
#[derive(Debug, Clone, serde::Serialize)]
pub struct LoadedModelInfo {
    pub path: PathBuf,
    pub lora_path: Option<PathBuf>,
    /// Unix milliseconds.
    pub loaded_at_ms: u64,
    /// How long loading the weights took.
    pub load_ms: u64,
    /// Unix milliseconds of the last generation request (0 = none yet).
    pub last_used_ms: u64,
    pub n_ctx: u32,
    /// MTP draft length when speculative decoding is on.
    pub mtp_draft: Option<i32>,
    pub kv_cache: String,
    pub backend: String,
}

pub fn unix_ms(t: std::time::SystemTime) -> u64 {
    t.duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

#[async_trait]
pub trait InferenceEngine: Send + Sync {
    async fn load(&self, spec: &ModelSpec) -> Result<Box<dyn LoadedModel>>;

    /// Models currently in memory, most recently used first.
    fn loaded_models(&self) -> Vec<LoadedModelInfo> {
        Vec::new()
    }

    /// Base paths with the time (unix ms) they were last loaded, kept across restarts.
    fn recent_models(&self) -> Vec<(PathBuf, u64)> {
        Vec::new()
    }

    /// Drop a loaded model; memory is freed once in-flight requests finish.
    /// Returns whether it was loaded.
    fn unload(&self, _path: &std::path::Path) -> bool {
        false
    }
}

#[derive(Debug, Clone, serde::Serialize)]
pub struct TokenUsage {
    pub prompt_tokens: usize,
    pub completion_tokens: usize,
    pub total_tokens: usize,
}

#[derive(Debug, Clone)]
pub struct GenerationOutput {
    pub text: String,
    pub usage: Option<TokenUsage>,
    pub finish_reason: Option<String>,
}

#[async_trait]
pub trait LoadedModel: Send + Sync {
    async fn generate(
        &self,
        prompt: &str,
        opts: GenOptions,
        on_token: Option<Box<dyn FnMut(String) + Send>>,
    ) -> Result<String>;

    /// Backends that cannot supply exact accounting leave metadata unavailable.
    async fn generate_with_metadata(
        &self,
        prompt: &str,
        opts: GenOptions,
        on_token: Option<Box<dyn FnMut(String) + Send>>,
    ) -> Result<GenerationOutput> {
        Ok(GenerationOutput {
            text: self.generate(prompt, opts, on_token).await?,
            usage: None,
            finish_reason: None,
        })
    }
}

pub mod llama;

/// Engine for code paths and tests that never load a model: every load fails.
#[cfg_attr(not(test), allow(dead_code))] // the binary only uses it in tests
pub struct NullEngine;

#[async_trait]
impl InferenceEngine for NullEngine {
    async fn load(&self, spec: &ModelSpec) -> Result<Box<dyn LoadedModel>> {
        Err(anyhow::anyhow!(
            "no inference engine available to load {}",
            spec.name
        ))
    }
}
