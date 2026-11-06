//! Model directories of other local-LLM software, resolved the way each tool
//! resolves them itself (environment overrides, pointer/config files, defaults).
//! Ollama lives in `ollama.rs` because its store needs manifest-aware scanning.

use std::ffi::OsString;
use std::path::{Path, PathBuf};

/// Hugging Face hub cache, per huggingface_hub's environment variable reference:
/// `HF_HUB_CACHE` > `HUGGINGFACE_HUB_CACHE` (deprecated alias) > `$HF_HOME/hub` >
/// `$XDG_CACHE_HOME/huggingface/hub` > `~/.cache/huggingface/hub` (on every OS).
pub(super) fn huggingface_hub_cache() -> Option<PathBuf> {
    hf_hub_cache_from(|name| std::env::var_os(name), dirs::home_dir())
}

fn hf_hub_cache_from(
    env: impl Fn(&str) -> Option<OsString>,
    home: Option<PathBuf>,
) -> Option<PathBuf> {
    let var = |name: &str| {
        env(name)
            .filter(|v| !v.is_empty())
            .map(|v| expand_tilde(PathBuf::from(v), home.as_deref()))
    };

    var("HF_HUB_CACHE")
        .or_else(|| var("HUGGINGFACE_HUB_CACHE"))
        .or_else(|| var("HF_HOME").map(|p| p.join("hub")))
        .or_else(|| var("XDG_CACHE_HOME").map(|p| p.join("huggingface").join("hub")))
        .or_else(|| {
            home.as_ref()
                .map(|h| h.join(".cache").join("huggingface").join("hub"))
        })
}

/// LM Studio model directories.
///
/// LM Studio's home is `~/.lmstudio`, unless `~/.lmstudio-home-pointer` names another
/// one. The models folder chosen in "My Models" is stored as `downloadsFolder` in
/// `<home>/settings.json`; without it the default is `<home>/models`. LM Studio 0.2.x
/// used `~/.cache/lm-studio/models`, which is kept for older installs.
pub(super) fn lmstudio_model_dirs() -> Vec<PathBuf> {
    dirs::home_dir()
        .map(|home| lmstudio_model_dirs_from(&home))
        .unwrap_or_default()
}

fn lmstudio_model_dirs_from(home: &Path) -> Vec<PathBuf> {
    let lms_home = std::fs::read_to_string(home.join(".lmstudio-home-pointer"))
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(|| home.join(".lmstudio"));

    let configured = std::fs::read_to_string(lms_home.join("settings.json"))
        .ok()
        .and_then(|text| lmstudio_downloads_folder(&text));

    vec![
        configured.unwrap_or_else(|| lms_home.join("models")),
        home.join(".cache").join("lm-studio").join("models"),
    ]
}

/// Only `downloadsFolder` is read: settings.json also holds Hugging Face tokens.
fn lmstudio_downloads_folder(settings_json: &str) -> Option<PathBuf> {
    let value: serde_json::Value = serde_json::from_str(settings_json).ok()?;
    value
        .get("downloadsFolder")?
        .as_str()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(PathBuf::from)
}

/// shimmy's own model directory: the platform data dir (`%LOCALAPPDATA%`,
/// `$XDG_DATA_HOME` or `~/.local/share`, `~/Library/Application Support`), plus the
/// XDG-style path earlier releases used on every Unix.
pub(super) fn shimmy_model_dirs() -> Vec<PathBuf> {
    let mut found = Vec::new();
    if let Some(data) = dirs::data_local_dir() {
        found.push(data.join("shimmy").join("models"));
    }
    #[cfg(unix)]
    if let Some(home) = dirs::home_dir() {
        found.push(
            home.join(".local")
                .join("share")
                .join("shimmy")
                .join("models"),
        );
    }
    found
}

/// Expand a leading `~` like Python's `os.path.expanduser`, which HF applies to its
/// environment variables.
fn expand_tilde(path: PathBuf, home: Option<&Path>) -> PathBuf {
    match (path.strip_prefix("~"), home) {
        (Ok(rest), Some(home)) => home.join(rest),
        _ => path,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    fn env_of(pairs: &[(&str, &str)]) -> impl Fn(&str) -> Option<OsString> {
        let map: HashMap<String, OsString> = pairs
            .iter()
            .map(|(k, v)| (k.to_string(), OsString::from(v)))
            .collect();
        move |name| map.get(name).cloned()
    }

    #[test]
    fn hf_cache_resolution_order() {
        let home = Some(PathBuf::from("/home/u"));
        let all = [
            ("HF_HUB_CACHE", "/a"),
            ("HUGGINGFACE_HUB_CACHE", "/b"),
            ("HF_HOME", "/c"),
            ("XDG_CACHE_HOME", "/d"),
        ];
        let resolve = |n: usize| hf_hub_cache_from(env_of(&all[n..]), home.clone()).unwrap();
        assert_eq!(resolve(0), PathBuf::from("/a"));
        assert_eq!(resolve(1), PathBuf::from("/b"));
        assert_eq!(resolve(2), PathBuf::from("/c").join("hub"));
        assert_eq!(
            resolve(3),
            PathBuf::from("/d").join("huggingface").join("hub")
        );
        assert_eq!(
            resolve(4),
            PathBuf::from("/home/u")
                .join(".cache")
                .join("huggingface")
                .join("hub")
        );
        assert_eq!(hf_hub_cache_from(env_of(&[]), None), None);
    }

    #[test]
    fn hf_cache_ignores_empty_and_expands_tilde() {
        let home = Some(PathBuf::from("/home/u"));
        let env = env_of(&[("HF_HUB_CACHE", ""), ("HF_HOME", "~/hf")]);
        assert_eq!(
            hf_hub_cache_from(env, home).unwrap(),
            PathBuf::from("/home/u").join("hf").join("hub")
        );
    }

    #[test]
    fn lmstudio_defaults_without_config() {
        let home = tempfile::tempdir().unwrap();
        let dirs = lmstudio_model_dirs_from(home.path());
        assert_eq!(dirs[0], home.path().join(".lmstudio").join("models"));
        assert_eq!(
            dirs[1],
            home.path().join(".cache").join("lm-studio").join("models")
        );
    }

    #[test]
    fn lmstudio_follows_home_pointer_and_downloads_folder() {
        let home = tempfile::tempdir().unwrap();
        let lms_home = home.path().join("elsewhere");
        std::fs::create_dir_all(&lms_home).unwrap();
        std::fs::write(
            home.path().join(".lmstudio-home-pointer"),
            format!("{}\n", lms_home.display()),
        )
        .unwrap();

        // Pointer alone: models under the relocated home
        assert_eq!(
            lmstudio_model_dirs_from(home.path())[0],
            lms_home.join("models")
        );

        // Custom models folder from settings.json wins
        let custom = home.path().join("my models");
        let settings = serde_json::json!({
            "downloadsFolder": custom,
            "hfDownloadToken": "secret",
        });
        std::fs::write(lms_home.join("settings.json"), settings.to_string()).unwrap();
        assert_eq!(lmstudio_model_dirs_from(home.path())[0], custom);
    }

    #[test]
    fn lmstudio_settings_parsing_is_tolerant() {
        assert_eq!(lmstudio_downloads_folder("not json"), None);
        assert_eq!(
            lmstudio_downloads_folder(r#"{"downloadsFolder": ""}"#),
            None
        );
        assert_eq!(lmstudio_downloads_folder(r#"{"downloadsFolder": 3}"#), None);
        assert_eq!(
            lmstudio_downloads_folder(r#"{"downloadsFolder": "D:\\models"}"#),
            Some(PathBuf::from("D:\\models"))
        );
    }

    #[test]
    fn shimmy_dirs_are_named_consistently() {
        for dir in shimmy_model_dirs() {
            assert!(dir.ends_with(Path::new("shimmy").join("models")), "{dir:?}");
        }
    }
}
