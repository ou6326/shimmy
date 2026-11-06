use super::{DiscoveredModel, ModelAutoDiscovery};
use anyhow::Result;
use serde::Deserialize;
use std::fs;
use std::path::{Path, PathBuf};

#[derive(Debug, Deserialize)]
pub(super) struct OllamaManifest {
    #[serde(rename = "schemaVersion")]
    #[allow(dead_code)] // Ollama manifest schema field — present in JSON, consumed by serde
    schema_version: i32,
    #[serde(rename = "mediaType")]
    #[allow(dead_code)] // Ollama manifest media type — present in JSON, consumed by serde
    media_type: String,
    #[allow(dead_code)] // Ollama manifest config section — present in JSON, consumed by serde
    config: OllamaConfig,
    layers: Vec<OllamaLayer>,
}

#[derive(Debug, Deserialize)]
pub(super) struct OllamaConfig {
    #[serde(rename = "mediaType")]
    #[allow(dead_code)] // Ollama config media type — present in JSON, consumed by serde
    media_type: String,
    #[allow(dead_code)] // Ollama config digest — present in JSON, consumed by serde
    digest: String,
    #[allow(dead_code)] // Ollama config size — present in JSON, consumed by serde
    size: i64,
}

#[derive(Debug, Deserialize)]
pub(super) struct OllamaLayer {
    #[serde(rename = "mediaType")]
    pub(super) media_type: String,
    pub(super) digest: String,
    pub(super) size: i64,
}

impl ModelAutoDiscovery {
    pub(super) fn discover_ollama_models(&self) -> Result<Vec<DiscoveredModel>> {
        let mut models = Vec::new();

        // Collect potential Ollama directories to check
        let mut ollama_dirs = Vec::new();

        // Check SHIMMY_BASE_GGUF parent directory for Ollama structure
        if let Ok(shimmy_base) = std::env::var("SHIMMY_BASE_GGUF") {
            let path = PathBuf::from(shimmy_base);
            if let Some(parent) = path.parent() {
                // Check if we're directly in an Ollama structure
                ollama_dirs.push(parent.to_path_buf());

                // Also check if we're in a 'blobs' directory - go up one more level
                if parent.file_name().and_then(|n| n.to_str()) == Some("blobs") {
                    if let Some(grandparent) = parent.parent() {
                        ollama_dirs.push(grandparent.to_path_buf());
                    }
                }
            }
        }

        // Model directories resolved the way Ollama itself resolves them
        ollama_dirs.extend(ollama_model_dirs());

        let mut seen = std::collections::HashSet::new();
        ollama_dirs.retain(|dir| seen.insert(dir.clone()));

        // Check each potential Ollama directory
        for ollama_dir in ollama_dirs {
            if !ollama_dir.is_dir() {
                continue;
            }

            // One unreadable directory (e.g. permissions on the Linux service
            // store) must not hide models found in the others.
            if let Err(e) = self.discover_ollama_dir(&ollama_dir, &mut models) {
                eprintln!(
                    "Warning: Failed to scan Ollama directory {}: {}",
                    ollama_dir.display(),
                    e
                );
            }
        }

        Ok(models)
    }

    fn discover_ollama_dir(
        &self,
        ollama_dir: &Path,
        models: &mut Vec<DiscoveredModel>,
    ) -> Result<()> {
        let manifests_dir = ollama_dir.join("manifests");
        let blobs_dir = ollama_dir.join("blobs");

        // Try new manifest/blob format first
        if manifests_dir.exists() && blobs_dir.exists() {
            models.extend(self.discover_ollama_manifest_models(&manifests_dir, &blobs_dir)?);
        }

        // Fallback: scan for GGUF files directly in ollama directory structure
        // This handles legacy Ollama installations and custom directory layouts
        models.extend(self.discover_ollama_direct_models(ollama_dir)?);
        Ok(())
    }

    fn discover_ollama_manifest_models(
        &self,
        manifests_dir: &Path,
        blobs_dir: &Path,
    ) -> Result<Vec<DiscoveredModel>> {
        let mut models = Vec::new();

        // Recursively scan manifests directory to find all manifest files
        self.scan_manifest_directory(manifests_dir, blobs_dir, &mut models, Vec::new())?;

        Ok(models)
    }

    fn scan_manifest_directory(
        &self,
        dir: &Path,
        blobs_dir: &Path,
        models: &mut Vec<DiscoveredModel>,
        path_components: Vec<String>,
    ) -> Result<()> {
        for entry in
            fs::read_dir(dir).map_err(|_| anyhow::anyhow!("Cannot read directory: {:?}", dir))?
        {
            let entry = entry?;
            let entry_name = entry.file_name().to_string_lossy().to_string();
            let mut new_path_components = path_components.clone();
            new_path_components.push(entry_name.clone());

            if entry.path().is_dir() {
                // Recursively scan subdirectories
                self.scan_manifest_directory(
                    &entry.path(),
                    blobs_dir,
                    models,
                    new_path_components,
                )?;
            } else if entry.path().is_file() {
                // This is a manifest file, try to parse it
                if let Ok(manifest_content) = fs::read_to_string(entry.path()) {
                    if let Ok(manifest) = serde_json::from_str::<OllamaManifest>(&manifest_content)
                    {
                        // Find the model blob (largest layer that's likely a GGUF)
                        for layer in &manifest.layers {
                            if layer.media_type == "application/vnd.ollama.image.model" {
                                if let Some(hash) = layer.digest.strip_prefix("sha256:") {
                                    let blob_path = blobs_dir.join(format!("sha256-{}", hash));
                                    if blob_path.exists()
                                        && self.is_gguf_blob(&blob_path).unwrap_or(false)
                                    {
                                        // Build display name from path components
                                        let display_name = if path_components.len() >= 2 {
                                            // Format: registry/namespace/model:tag or namespace/model:tag
                                            let mut name_parts = path_components.clone();
                                            name_parts.push(entry_name.clone());
                                            name_parts.join("/")
                                        } else {
                                            // Fallback to simple name
                                            format!("{}:{}", path_components.join("/"), entry_name)
                                        };

                                        let discovered = DiscoveredModel {
                                            name: display_name,
                                            path: blob_path,
                                            lora_path: None,
                                            size_bytes: layer.size as u64,
                                            model_type: "Ollama".to_string(),
                                            parameter_count: None,
                                            quantization: None,
                                        };
                                        models.push(discovered);
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        Ok(())
    }

    fn discover_ollama_direct_models(&self, ollama_dir: &Path) -> Result<Vec<DiscoveredModel>> {
        let mut models = Vec::new();

        // Skip manifest and blob directories to avoid duplicate detection
        let skip_dirs = ["manifests", "blobs"];

        // Recursively scan ollama directory for GGUF files
        if let Ok(entries) = fs::read_dir(ollama_dir) {
            for entry in entries.flatten() {
                let path = entry.path();
                if path.is_dir() {
                    let dir_name = path.file_name().and_then(|n| n.to_str()).unwrap_or("");

                    // Skip manifest/blob dirs and hidden dirs
                    if skip_dirs.contains(&dir_name) || dir_name.starts_with('.') {
                        continue;
                    }

                    // Recursively scan subdirectories
                    models.extend(self.discover_ollama_direct_models_recursive(&path, 0)?);
                } else if self.is_model_file(&path) {
                    // Found a model file directly in ollama directory
                    if let Ok(mut model) = self.analyze_model_file(&path) {
                        // Prefix with ollama: to distinguish from other sources
                        model.name = format!("ollama:{}", model.name);
                        model.model_type = "Ollama".to_string();
                        models.push(model);
                    }
                }
            }
        }

        Ok(models)
    }

    fn discover_ollama_direct_models_recursive(
        &self,
        dir: &Path,
        depth: usize,
    ) -> Result<Vec<DiscoveredModel>> {
        let mut models = Vec::new();

        // Limit recursion depth to prevent infinite loops
        if depth >= 5 {
            return Ok(models);
        }

        if let Ok(entries) = fs::read_dir(dir) {
            for entry in entries.flatten() {
                let path = entry.path();
                if path.is_dir() {
                    let dir_name = path.file_name().and_then(|n| n.to_str()).unwrap_or("");

                    // Skip hidden directories and common non-model dirs
                    if dir_name.starts_with('.') || dir_name == "tmp" || dir_name == "cache" {
                        continue;
                    }

                    models.extend(self.discover_ollama_direct_models_recursive(&path, depth + 1)?);
                } else if self.is_model_file(&path) {
                    if let Ok(mut model) = self.analyze_model_file(&path) {
                        // Extract model name from directory structure for better naming
                        let relative_path = path
                            .strip_prefix(dir.ancestors().nth(depth).unwrap_or(dir))
                            .unwrap_or(&path);
                        let parent_name = relative_path
                            .parent()
                            .and_then(|p| p.file_name())
                            .and_then(|n| n.to_str())
                            .unwrap_or("unknown");

                        model.name = format!("ollama:{}", parent_name);
                        model.model_type = "Ollama".to_string();
                        models.push(model);
                    }
                }
            }
        }

        Ok(models)
    }

    pub(super) fn is_gguf_blob(&self, path: &Path) -> Result<bool> {
        let mut file = std::fs::File::open(path)?;
        let mut buffer = [0u8; 4];
        use std::io::Read;
        file.read_exact(&mut buffer)?;
        Ok(&buffer == b"GGUF")
    }
}

/// Directories where Ollama stores models, resolved per the official FAQ
/// (<https://docs.ollama.com/faq#where-are-models-stored>):
///
/// - `OLLAMA_MODELS` overrides the default store on every platform.
/// - Windows: `C:\Users\%username%\.ollama\models`. Ollama inherits the *persisted*
///   user/system environment, which may not be in our process env yet (shell opened
///   before the variable was set), so the registry is consulted as well.
/// - macOS: `~/.ollama/models`; the app gets `OLLAMA_MODELS` via `launchctl setenv`.
/// - Linux: the installer runs a systemd service as user `ollama` storing models in
///   `/usr/share/ollama/.ollama/models` (overridable in the unit's `Environment=`),
///   independently of a user-run `ollama serve` that uses `~/.ollama/models`.
pub(super) fn ollama_model_dirs() -> Vec<PathBuf> {
    let mut found = Vec::new();
    let env_override = std::env::var_os("OLLAMA_MODELS")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from);

    #[cfg(windows)]
    let configured = env_override.or_else(windows_persisted_ollama_models);
    #[cfg(target_os = "macos")]
    let configured = env_override.or_else(launchctl_ollama_models);
    #[cfg(not(any(windows, target_os = "macos")))]
    let configured = env_override;

    match configured {
        Some(dir) => found.push(dir),
        None => {
            if let Some(home) = dirs::home_dir() {
                found.push(home.join(".ollama").join("models"));
            }
        }
    }

    #[cfg(target_os = "linux")]
    found.push(
        systemd_ollama_models()
            .unwrap_or_else(|| PathBuf::from("/usr/share/ollama/.ollama/models")),
    );

    found
}

/// Run a short query command and return its stdout, or `None` on any failure.
#[cfg(any(target_os = "macos", target_os = "linux"))]
fn command_stdout(program: &str, args: &[&str]) -> Option<String> {
    let output = std::process::Command::new(program)
        .args(args)
        .stdin(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .output()
        .ok()?;
    output
        .status
        .success()
        .then(|| String::from_utf8_lossy(&output.stdout).into_owned())
}

/// Read the persisted `OLLAMA_MODELS` (user, then system) that a freshly started
/// Ollama would inherit. Uses the registry API directly: `reg.exe` output is in the
/// console code page and would mangle non-ASCII paths. `REG_EXPAND_SZ` values are
/// expanded by `RegGetValueW` itself.
#[cfg(windows)]
fn windows_persisted_ollama_models() -> Option<PathBuf> {
    use windows_sys::Win32::System::Registry::{HKEY_CURRENT_USER, HKEY_LOCAL_MACHINE};

    [
        (HKEY_CURRENT_USER, "Environment"),
        (
            HKEY_LOCAL_MACHINE,
            r"SYSTEM\CurrentControlSet\Control\Session Manager\Environment",
        ),
    ]
    .into_iter()
    .find_map(|(root, subkey)| read_registry_string(root, subkey, "OLLAMA_MODELS"))
    .map(PathBuf::from)
}

/// Read a `REG_SZ`/`REG_EXPAND_SZ` value via the registry API. `reg.exe` output is in
/// the console code page and would mangle non-ASCII paths; `RegGetValueW` also
/// expands `%VAR%` references itself.
#[cfg(windows)]
fn read_registry_string(
    root: windows_sys::Win32::System::Registry::HKEY,
    subkey: &str,
    name: &str,
) -> Option<std::ffi::OsString> {
    use std::os::windows::ffi::OsStringExt;
    use windows_sys::Win32::Foundation::{ERROR_MORE_DATA, ERROR_SUCCESS};
    use windows_sys::Win32::System::Registry::{RegGetValueW, RRF_RT_REG_SZ};

    let wide = |s: &str| -> Vec<u16> { s.encode_utf16().chain(std::iter::once(0)).collect() };
    let subkey = wide(subkey);
    let name = wide(name);
    let mut buf: Vec<u16> = vec![0; 260];
    for _ in 0..4 {
        let mut size = (buf.len() * 2) as u32;
        // SAFETY: both strings are NUL-terminated UTF-16 that outlive the call;
        // `buf` is writable for `size` bytes and `size` is a valid out-pointer.
        let status = unsafe {
            RegGetValueW(
                root,
                subkey.as_ptr(),
                name.as_ptr(),
                RRF_RT_REG_SZ,
                std::ptr::null_mut(),
                buf.as_mut_ptr().cast(),
                &mut size,
            )
        };
        match status {
            ERROR_SUCCESS => {
                let len = buf.iter().position(|&c| c == 0).unwrap_or(buf.len());
                return (len > 0).then(|| std::ffi::OsString::from_wide(&buf[..len]));
            }
            ERROR_MORE_DATA => buf.resize((size as usize).div_ceil(2) + 1, 0),
            _ => return None, // not set, no access, ...
        }
    }
    None
}

#[cfg(target_os = "macos")]
fn launchctl_ollama_models() -> Option<PathBuf> {
    let out = command_stdout("launchctl", &["getenv", "OLLAMA_MODELS"])?;
    let value = out.trim();
    (!value.is_empty()).then(|| PathBuf::from(value))
}

#[cfg(target_os = "linux")]
fn systemd_ollama_models() -> Option<PathBuf> {
    let out = command_stdout(
        "systemctl",
        &[
            "show",
            "ollama.service",
            "--property=Environment",
            "--value",
        ],
    )?;
    parse_systemd_environment(&out, "OLLAMA_MODELS").map(PathBuf::from)
}

/// Find `name=value` in `systemctl show -p Environment --value` output, which
/// lists assignments separated by spaces and double-quotes those containing spaces.
#[cfg_attr(not(target_os = "linux"), allow(dead_code))] // only called on Linux; unit-tested everywhere
fn parse_systemd_environment(output: &str, name: &str) -> Option<String> {
    let mut tokens = Vec::new();
    let mut current = String::new();
    let mut in_quotes = false;
    let mut chars = output.trim().chars();
    while let Some(c) = chars.next() {
        match c {
            '"' => in_quotes = !in_quotes,
            '\\' if in_quotes => {
                if let Some(next) = chars.next() {
                    current.push(next);
                }
            }
            c if c.is_whitespace() && !in_quotes => {
                if !current.is_empty() {
                    tokens.push(std::mem::take(&mut current));
                }
            }
            c => current.push(c),
        }
    }
    if !current.is_empty() {
        tokens.push(current);
    }

    let prefix = format!("{name}=");
    tokens
        .iter()
        .rev() // later assignments win, as in systemd
        .find_map(|t| t.strip_prefix(prefix.as_str()))
        .filter(|v| !v.is_empty())
        .map(str::to_string)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn systemd_environment_is_parsed() {
        let out = "OLLAMA_HOST=0.0.0.0 \"OLLAMA_MODELS=/data/ollama models\" PATH=/usr/bin\n";
        assert_eq!(
            parse_systemd_environment(out, "OLLAMA_MODELS").as_deref(),
            Some("/data/ollama models")
        );
        assert_eq!(
            parse_systemd_environment("OLLAMA_MODELS=/a OLLAMA_MODELS=/b", "OLLAMA_MODELS")
                .as_deref(),
            Some("/b")
        );
        assert_eq!(parse_systemd_environment("\n", "OLLAMA_MODELS"), None);
    }

    #[cfg(windows)]
    #[test]
    fn registry_string_is_read_and_expanded() {
        use windows_sys::Win32::System::Registry::HKEY_CURRENT_USER;
        // HKCU\Environment\TEMP is a REG_EXPAND_SZ like %USERPROFILE%\AppData\Local\Temp
        if let Some(temp) = read_registry_string(HKEY_CURRENT_USER, "Environment", "TEMP") {
            let temp = temp.to_string_lossy().into_owned();
            assert!(!temp.contains('%'), "not expanded: {temp}");
            assert!(PathBuf::from(&temp).is_absolute(), "{temp}");
        }
        assert!(
            read_registry_string(HKEY_CURRENT_USER, "Environment", "SHIMMY_NO_SUCH_VAR").is_none()
        );
    }

    #[test]
    fn ollama_model_dirs_honours_env_override() {
        let dirs = ollama_model_dirs();
        assert!(!dirs.is_empty());
        if let Some(v) = std::env::var_os("OLLAMA_MODELS").filter(|v| !v.is_empty()) {
            assert_eq!(dirs[0], PathBuf::from(v));
        }
    }
}
