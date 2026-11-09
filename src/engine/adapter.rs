use anyhow::Result;
use async_trait::async_trait;

use super::{InferenceEngine, LoadedModel, ModelSpec};

pub struct InferenceEngineAdapter {
    safetensors_engine: super::safetensors_native::SafeTensorsEngine,
}

impl Default for InferenceEngineAdapter {
    fn default() -> Self {
        Self::new()
    }
}

impl InferenceEngineAdapter {
    pub fn new() -> Self {
        Self {
            safetensors_engine: super::safetensors_native::SafeTensorsEngine::new(),
        }
    }

    /// Backend arg retained for CLI compatibility; ignored
    pub fn new_with_backend(_gpu_backend: Option<&str>) -> Self {
        Self::new()
    }

    fn select_backend(&self, _spec: &ModelSpec) -> BackendChoice {
        BackendChoice::SafeTensors
    }
}

#[derive(Debug, Clone, PartialEq)]
enum BackendChoice {
    SafeTensors,
}

#[async_trait]
impl InferenceEngine for InferenceEngineAdapter {
    async fn load(&self, spec: &ModelSpec) -> Result<Box<dyn LoadedModel>> {
        match self.select_backend(spec) {
            BackendChoice::SafeTensors => self.safetensors_engine.load(spec).await,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    fn spec(name: &str, path: &str) -> ModelSpec {
        ModelSpec {
            name: name.to_string(),
            base_path: PathBuf::from(path),
            lora_path: None,
            template: None,
            chat_template: None,
            ctx_len: 2048,
            n_threads: None,
        }
    }

    #[test]
    fn test_safetensors_routes_to_safetensors() {
        let a = InferenceEngineAdapter::new();
        assert_eq!(
            a.select_backend(&spec("m", "model.safetensors")),
            BackendChoice::SafeTensors
        );
    }

    #[test]
    fn test_safetensors_priority() {
        let a = InferenceEngineAdapter::new();
        assert_eq!(
            a.select_backend(&spec("m", "/models/org/pytorch_model.safetensors")),
            BackendChoice::SafeTensors
        );
    }
}
