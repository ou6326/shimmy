mod locations;
mod ollama;
mod scan;

use crate::invariant_ppt::shimmy_invariants;
use anyhow::Result;
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DiscoveredModel {
    pub name: String,
    pub path: PathBuf,
    pub lora_path: Option<PathBuf>,
    pub size_bytes: u64,
    pub model_type: String,
    pub parameter_count: Option<String>,
    pub quantization: Option<String>,
}

/// Which known model store a file lives in, for grouping in the UI.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize)]
pub struct ModelLocation {
    /// "Ollama", "Hugging Face", "LM Studio", "shimmy", "Custom", "Home", "Downloads",
    /// "./models" or "Other".
    pub kind: String,
    /// The store's root directory (for "Other": the file's own directory).
    pub root: PathBuf,
}

/// The model stores discovery knows about, most specific first.
pub fn model_roots() -> Vec<(String, PathBuf)> {
    let mut roots: Vec<(String, PathBuf)> = Vec::new();
    let mut add = |kind: &str, dirs: Vec<PathBuf>| {
        roots.extend(dirs.into_iter().map(|d| (kind.to_string(), d)));
    };
    add("Ollama", ollama::ollama_model_dirs());
    add(
        "Hugging Face",
        locations::huggingface_hub_cache().into_iter().collect(),
    );
    add("LM Studio", locations::lmstudio_model_dirs());
    add("shimmy", locations::shimmy_model_dirs());
    add(
        "Custom",
        std::env::var("SHIMMY_MODEL_PATHS")
            .unwrap_or_default()
            .split(';')
            .filter(|s| !s.is_empty())
            .map(PathBuf::from)
            .collect(),
    );
    add(
        "Home",
        dirs::home_dir()
            .map(|h| vec![h.join("models")])
            .unwrap_or_default(),
    );
    #[cfg(windows)]
    add("Downloads", dirs::download_dir().into_iter().collect());
    add("./models", vec![PathBuf::from("./models")]);
    roots
}

fn normalized(path: &Path) -> String {
    let abs = std::path::absolute(path).unwrap_or_else(|_| path.to_path_buf());
    let s = abs.to_string_lossy().replace('\\', "/");
    let s = s.trim_end_matches('/');
    if cfg!(windows) {
        s.to_lowercase()
    } else {
        s.to_string()
    }
}

/// The store `path` belongs to; the longest matching root wins.
pub fn locate(path: &Path, roots: &[(String, PathBuf)]) -> ModelLocation {
    let file = normalized(path);
    roots
        .iter()
        .filter_map(|(kind, root)| {
            let r = normalized(root);
            (file.starts_with(&r) && file[r.len()..].starts_with('/')).then_some((
                r.len(),
                kind,
                root,
            ))
        })
        .max_by_key(|(len, _, _)| *len)
        .map(|(_, kind, root)| ModelLocation {
            kind: kind.clone(),
            root: root.clone(),
        })
        .unwrap_or_else(|| ModelLocation {
            kind: "Other".into(),
            root: path.parent().map(Path::to_path_buf).unwrap_or_default(),
        })
}

pub struct ModelAutoDiscovery {
    pub search_paths: Vec<PathBuf>,
}

impl ModelAutoDiscovery {
    pub fn new() -> Self {
        let mut search_paths = vec![PathBuf::from("./models")];

        // Add paths from environment variables
        if let Ok(shimmy_base) = std::env::var("SHIMMY_BASE_GGUF") {
            let path = PathBuf::from(shimmy_base);
            if let Some(parent) = path.parent() {
                search_paths.push(parent.to_path_buf());
            }
        }

        // Add custom model directories from environment variable
        if let Ok(custom_dirs) = std::env::var("SHIMMY_MODEL_PATHS") {
            for dir in custom_dirs.split(';').filter(|s| !s.is_empty()) {
                search_paths.push(PathBuf::from(dir));
            }
        }

        // Other local-LLM software, each resolved by its own rules. Ollama's store
        // is handled by `discover_ollama_models` (manifest-aware, no `.gguf` names).
        search_paths.extend(locations::huggingface_hub_cache());
        search_paths.extend(locations::lmstudio_model_dirs());
        search_paths.extend(locations::shimmy_model_dirs());

        if let Some(home) = dirs::home_dir() {
            search_paths.push(home.join("models"));
        }

        // Downloaded GGUF files (known folder, so a relocated Downloads is followed)
        #[cfg(windows)]
        search_paths.extend(dirs::download_dir());

        let mut seen = std::collections::HashSet::new();
        search_paths.retain(|p| seen.insert(p.clone()));

        Self { search_paths }
    }

    #[allow(dead_code)] // utility method — available for dynamic path registration at runtime
    pub fn add_search_path(&mut self, path: PathBuf) {
        self.search_paths.push(path);
    }

    /// Models in `dir` (and its subdirectories) only, ignoring the default locations.
    #[allow(dead_code)] // library API; the server scans the configured locations
    pub fn discover_in(dir: &Path) -> Result<Vec<DiscoveredModel>> {
        Self {
            search_paths: Vec::new(),
        }
        .scan_directory(dir)
    }

    pub fn discover_models(&self) -> Result<Vec<DiscoveredModel>> {
        let mut discovered = Vec::new();

        for search_path in &self.search_paths {
            if search_path.exists() && search_path.is_dir() {
                // Add error handling to prevent one bad directory from killing discovery
                match self.scan_directory(search_path) {
                    Ok(models) => discovered.extend(models),
                    Err(e) => {
                        eprintln!("Warning: Failed to scan {}: {}", search_path.display(), e);
                        continue; // Skip problematic directories instead of failing
                    }
                }
            }
        }

        // Discover Ollama models specifically
        match self.discover_ollama_models() {
            Ok(ollama_models) => discovered.extend(ollama_models),
            Err(e) => eprintln!("Warning: Failed to discover Ollama models: {}", e),
        }

        // Remove duplicates based on file hash or path
        discovered.sort_by(|a, b| a.path.cmp(&b.path));
        discovered.dedup_by(|a, b| a.path == b.path);

        // PPT Invariant: Validate discovery results before returning
        shimmy_invariants::assert_discovery_valid(discovered.len());

        // PPT Invariant: Validate each discovered model
        for model in &discovered {
            // Windows path normalization for Issue #106
            let path_str = if cfg!(target_os = "windows") {
                model.path.to_string_lossy().replace('\\', "/")
            } else {
                model.path.to_string_lossy().to_string()
            };
            shimmy_invariants::assert_backend_selection_valid(&path_str, &model.model_type);
        }

        Ok(discovered)
    }
}

impl Default for ModelAutoDiscovery {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_discovered_model_creation() {
        let model = DiscoveredModel {
            name: "test".to_string(),
            path: PathBuf::from("/test"),
            lora_path: None,
            size_bytes: 1024,
            model_type: "Llama".to_string(),
            parameter_count: Some("7B".to_string()),
            quantization: Some("Q4_K_M".to_string()),
        };
        assert_eq!(model.name, "test");
        assert_eq!(model.size_bytes, 1024);
    }

    #[test]
    fn test_model_auto_discovery_new() {
        let discovery = ModelAutoDiscovery::new();
        assert!(!discovery.search_paths.is_empty());
    }

    #[test]
    fn models_are_located_in_the_longest_matching_root() {
        let roots = vec![
            ("Custom".to_string(), PathBuf::from("D:/models")),
            ("LM Studio".to_string(), PathBuf::from("D:/models/lmstudio")),
        ];
        let at = |p: &str| locate(Path::new(p), &roots);
        assert_eq!(at("D:/models/lmstudio/org/m.gguf").kind, "LM Studio");
        assert_eq!(at("D:/models/x/m.gguf").kind, "Custom");
        // A sibling whose name only shares a prefix is not inside the root.
        assert_eq!(at("D:/models-old/m.gguf").kind, "Other");
        assert_eq!(
            at("E:/elsewhere/m.gguf").root,
            PathBuf::from("E:/elsewhere")
        );
        if cfg!(windows) {
            assert_eq!(at(r"d:\MODELS\lmstudio\m.gguf").kind, "LM Studio");
        }
    }

    #[test]
    fn only_gguf_files_are_models() {
        let discovery = ModelAutoDiscovery::new();
        assert!(discovery.is_model_file(Path::new("D:/m/qwen3-4b-q4_k_m.gguf")));
        assert!(discovery.is_model_file(Path::new("D:/m/MODEL.GGUF")));
        for other in [
            "D:/m/model.safetensors",
            "D:/m/llama-model.bin",
            "D:/m/pytorch_model.bin",
            "D:/m/model.ggml",
            "D:/m/README.md",
        ] {
            assert!(!discovery.is_model_file(Path::new(other)), "{other}");
        }
    }

    #[test]
    fn test_filename_parsing() {
        let discovery = ModelAutoDiscovery::new();
        let (model_type, params, quant) = discovery.parse_filename("llama-7b-q4_k_m.gguf");
        assert_eq!(model_type, "Llama");
        assert_eq!(params, Some("7B".to_string()));
        assert_eq!(quant, Some("Q4_K_M".to_string()));
    }
}
