use super::engine::ModelSpec;
use crate::auto_discovery::{DiscoveredModel, ModelAutoDiscovery};
use serde::{Deserialize, Serialize};
use std::{collections::HashMap, path::PathBuf};

/// Context window used when neither `--ctx` nor `SHIMMY_MAX_CTX` is set. The
/// llama.cpp engine keeps one resident context per model and reuses it across
/// turns, so a chat history has to fit; the engine also caps it at the model's
/// trained context.
pub const DEFAULT_CTX_LEN: usize = 8192;

/// Read `SHIMMY_MAX_CTX` env var and return a validated context window size.
/// Accepted range: 512–131072 tokens. Defaults to [`DEFAULT_CTX_LEN`] when unset
/// or invalid.
pub fn shimmy_ctx_len() -> usize {
    std::env::var("SHIMMY_MAX_CTX")
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
        .filter(|&c| (512..=131_072).contains(&c))
        .unwrap_or(DEFAULT_CTX_LEN)
}

/// Read the GGUF `tokenizer.chat_template` (real Jinja) from a model file. Returns
/// None for non-GGUF/absent. This is the source of the REAL chat template that
/// prompt_render's Jinja-first path uses. Engine-independent and cached per path,
/// since it runs on every request.
pub fn read_chat_template(path: &std::path::Path) -> Option<String> {
    crate::gguf_meta::chat_template(path)
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelEntry {
    pub name: String,
    pub base_path: PathBuf,
    pub lora_path: Option<PathBuf>,
    pub template: Option<String>,
    pub ctx_len: Option<usize>,
    pub n_threads: Option<i32>,
}

#[derive(Default, Clone)]
pub struct Registry {
    inner: HashMap<String, ModelEntry>,
    pub discovered_models: HashMap<String, DiscoveredModel>,
    /// Models registered while serving (`POST /api/models/load` with a path), shared
    /// by every clone of the registry.
    runtime: std::sync::Arc<parking_lot::RwLock<HashMap<String, ModelEntry>>>,
}

// Alias for backward compatibility and mission expectations; use `Registry` directly.
impl Registry {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_discovery() -> Self {
        let mut registry = Self::new();
        registry.refresh_discovered_models();
        registry
    }

    pub fn refresh_discovered_models(&mut self) {
        let discovery = ModelAutoDiscovery::new();
        if let Ok(models) = discovery.discover_models() {
            self.discovered_models.clear();
            for model in models {
                self.discovered_models.insert(model.name.clone(), model);
            }
        }
    }

    pub fn auto_register_discovered(&mut self) {
        // Convert discovered models to registry entries
        for (name, discovered) in &self.discovered_models {
            if !self.inner.contains_key(name) {
                let entry = ModelEntry {
                    name: name.clone(),
                    base_path: discovered.path.clone(),
                    lora_path: discovered.lora_path.clone(),
                    template: Some(self.infer_template(name)),
                    ctx_len: Some(shimmy_ctx_len()),
                    n_threads: None,
                };
                self.inner.insert(name.clone(), entry);
            }
        }
    }

    pub fn infer_template(&self, model_name: &str) -> String {
        let name_lower = model_name.to_lowercase();

        // Only route to llama3 template when explicitly Llama 3 (uses different special tokens)
        if name_lower.contains("llama-3")
            || name_lower.contains("llama3")
            || name_lower.contains("meta-llama-3")
        {
            "llama3".to_string()
        } else {
            // Everything else (TinyLlama, Llama 1/2, Mistral, Phi, Qwen, etc.) uses ChatML
            "chatml".to_string()
        }
    }

    pub fn register(&mut self, e: ModelEntry) {
        self.inner.insert(e.name.clone(), e);
    }
    pub fn get(&self, name: &str) -> Option<&ModelEntry> {
        // First check manually registered models, then auto-discovered
        self.inner.get(name)
    }
    pub fn list(&self) -> Vec<&ModelEntry> {
        self.inner.values().collect()
    }

    /// Registered entries, including those added while serving.
    pub fn registered(&self) -> Vec<ModelEntry> {
        let mut out: Vec<ModelEntry> = self.inner.values().cloned().collect();
        out.extend(self.runtime.read().values().cloned());
        out
    }

    /// Register a model while serving; visible to every clone of this registry.
    pub fn register_runtime(&self, e: ModelEntry) {
        self.runtime.write().insert(e.name.clone(), e);
    }

    /// Any name under which `path` is known.
    pub fn name_for_path(&self, path: &std::path::Path) -> Option<String> {
        let same = |p: &std::path::Path| {
            p == path
                || std::fs::canonicalize(p).ok().as_deref()
                    == std::fs::canonicalize(path).ok().as_deref()
        };
        let mut registered = self.registered();
        registered.sort_by(|a, b| a.name.cmp(&b.name));
        registered
            .into_iter()
            .find(|e| same(&e.base_path))
            .map(|e| e.name)
            .or_else(|| {
                let mut found: Vec<_> = self
                    .discovered_models
                    .iter()
                    .filter(|(_, d)| same(&d.path))
                    .map(|(n, _)| n.clone())
                    .collect();
                found.sort();
                found.into_iter().next()
            })
    }

    /// Whether `name` is taken by any registered or discovered model.
    pub fn contains(&self, name: &str) -> bool {
        self.inner.contains_key(name)
            || self.runtime.read().contains_key(name)
            || self.discovered_models.contains_key(name)
    }

    pub fn list_all_available(&self) -> Vec<String> {
        let mut available = Vec::new();
        available.extend(self.inner.keys().cloned());
        available.extend(self.runtime.read().keys().cloned());
        available.extend(self.discovered_models.keys().cloned());
        available.sort();
        available.dedup();
        available
    }

    pub fn to_spec(&self, name: &str) -> Option<ModelSpec> {
        // Try manually registered first, then models registered while serving
        let runtime = self.runtime.read().get(name).cloned();
        if let Some(e) = self.inner.get(name).or(runtime.as_ref()) {
            return Some(ModelSpec {
                name: e.name.clone(),
                base_path: e.base_path.clone(),
                lora_path: e.lora_path.clone(),
                template: e.template.clone(),
                chat_template: read_chat_template(&e.base_path),
                ctx_len: e.ctx_len.unwrap_or_else(shimmy_ctx_len),
                n_threads: e.n_threads,
            });
        }

        // Fall back to discovered models
        if let Some(discovered) = self.discovered_models.get(name) {
            return Some(ModelSpec {
                name: discovered.name.clone(),
                base_path: discovered.path.clone(),
                lora_path: discovered.lora_path.clone(),
                template: Some(self.infer_template(&discovered.name)),
                chat_template: read_chat_template(&discovered.path),
                ctx_len: shimmy_ctx_len(),
                n_threads: None,
            });
        }

        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_registry_new() {
        let registry = Registry::new();
        assert!(registry.inner.is_empty());
        assert!(registry.discovered_models.is_empty());
    }

    #[test]
    fn test_registry_default() {
        let registry = Registry::default();
        assert!(registry.inner.is_empty());
    }

    #[test]
    fn test_register_model() {
        let mut registry = Registry::new();
        let entry = ModelEntry {
            name: "test-model".to_string(),
            base_path: PathBuf::from("/path/to/model"),
            lora_path: None,
            template: Some("chatml".to_string()),
            ctx_len: Some(2048),
            n_threads: Some(4),
        };

        registry.register(entry.clone());
        assert_eq!(registry.inner.len(), 1);
        assert!(registry.get("test-model").is_some());
    }

    #[test]
    fn test_list_models() {
        let mut registry = Registry::new();
        let entry = ModelEntry {
            name: "test".to_string(),
            base_path: PathBuf::from("/test"),
            lora_path: None,
            template: None,
            ctx_len: None,
            n_threads: None,
        };

        registry.register(entry);
        let models = registry.list();
        assert_eq!(models.len(), 1);
        assert_eq!(models[0].name, "test");
    }

    #[test]
    fn test_infer_template_llama3_variants() {
        let registry = Registry::new();
        assert_eq!(registry.infer_template("llama-3-8b"), "llama3");
        assert_eq!(registry.infer_template("llama3-70b"), "llama3");
        assert_eq!(registry.infer_template("meta-llama-3-instruct"), "llama3");
        assert_eq!(registry.infer_template("Meta-Llama-3.1-8B"), "llama3");
    }

    #[test]
    fn test_infer_template_chatml_variants() {
        let registry = Registry::new();
        // These should all fall back to chatml
        assert_eq!(registry.infer_template("tinyllama-1.1b"), "chatml");
        assert_eq!(registry.infer_template("mistral-7b"), "chatml");
        assert_eq!(registry.infer_template("phi-3-mini"), "chatml");
        assert_eq!(registry.infer_template("qwen2-7b"), "chatml");
        assert_eq!(registry.infer_template("llama-2-7b"), "chatml"); // Llama 2, not 3
    }

    #[test]
    fn test_to_spec_registered_model() {
        let mut registry = Registry::new();
        let entry = ModelEntry {
            name: "my-model".to_string(),
            base_path: PathBuf::from("/models/my-model.gguf"),
            lora_path: None,
            template: Some("chatml".to_string()),
            ctx_len: Some(4096),
            n_threads: Some(8),
        };
        registry.register(entry);

        let spec = registry.to_spec("my-model").unwrap();
        assert_eq!(spec.name, "my-model");
        assert_eq!(spec.ctx_len, 4096);
        assert_eq!(spec.template.as_deref(), Some("chatml"));
        assert_eq!(spec.n_threads, Some(8));
    }

    #[test]
    fn test_to_spec_missing_model_returns_none() {
        let registry = Registry::new();
        assert!(registry.to_spec("does-not-exist").is_none());
    }

    #[test]
    fn test_to_spec_ctx_len_defaults_to_default_ctx_len() {
        let mut registry = Registry::new();
        let entry = ModelEntry {
            name: "ctx-model".to_string(),
            base_path: PathBuf::from("/models/ctx-model.gguf"),
            lora_path: None,
            template: None,
            ctx_len: None, // No ctx_len set
            n_threads: None,
        };
        registry.register(entry);

        let spec = registry.to_spec("ctx-model").unwrap();
        assert_eq!(spec.ctx_len, shimmy_ctx_len());
    }

    #[test]
    fn test_list_all_available_deduplicates() {
        let mut registry = Registry::new();
        registry.register(ModelEntry {
            name: "model-a".to_string(),
            base_path: PathBuf::from("/a"),
            lora_path: None,
            template: None,
            ctx_len: None,
            n_threads: None,
        });
        registry.register(ModelEntry {
            name: "model-b".to_string(),
            base_path: PathBuf::from("/b"),
            lora_path: None,
            template: None,
            ctx_len: None,
            n_threads: None,
        });

        let all = registry.list_all_available();
        assert!(all.contains(&"model-a".to_string()));
        assert!(all.contains(&"model-b".to_string()));
        // All entries should be unique
        let mut deduped = all.clone();
        deduped.dedup();
        assert_eq!(all, deduped);
    }
}
