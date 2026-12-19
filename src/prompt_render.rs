//! Unified prompt rendering: **shimmyjinja + GGUF chat_template first**,
//! hardcoded TemplateFamily only as fallback.
//!
//! Goal: every chat/instruct path prefers the model's own Jinja from GGUF
//! (`tokenizer.chat_template`) instead of name→ChatML heuristics alone.

use crate::templates::TemplateFamily;
use shimmyjinja::{try_render_chat_template_with_context, ChatMessage, RenderContext};
use std::panic::{catch_unwind, AssertUnwindSafe};

/// How the prompt was produced (for logs / factory diagnostics).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RenderSource {
    /// GGUF Jinja via shimmyjinja
    GgufJinja,
    /// Hardcoded TemplateFamily (ChatML / Llama3 / OpenChat)
    FamilyFallback,
    /// Unchanged raw string (explicit --raw / no template available)
    Raw,
}

#[derive(Debug, Clone)]
pub struct RenderedPrompt {
    pub text: String,
    // RenderSource is part of the public substrate API (used by gguf_routing +
    // observability in later beads); allowed as dead in the bin build for now.
    #[allow(dead_code)]
    pub source: RenderSource,
}

/// Optional Jinja context knobs (BOS/EOS, thinking policy).
#[derive(Debug, Clone, Default)]
pub struct JinjaExtras {
    pub bos_token: Option<String>,
    pub eos_token: Option<String>,
    /// Model/path name used for Qwen/DeepSeek thinking heuristics.
    pub model_hint: Option<String>,
    /// Override enable_thinking (None = heuristic).
    pub enable_thinking: Option<bool>,
    /// Extra template variables (OpenAI-style `chat_template_kwargs`).
    pub template_kwargs: serde_json::Map<String, serde_json::Value>,
}

impl JinjaExtras {
    pub fn for_model(model_name: &str) -> Self {
        Self {
            model_hint: Some(model_name.to_string()),
            ..Default::default()
        }
    }

    /// Model hint plus the real BOS/EOS strings from the GGUF header, so templates
    /// that print `{{ bos_token }}` (Llama 3, Gemma, DeepSeek) get e.g.
    /// `<|begin_of_text|>` rather than a literal `<s>`. Tokenizers without a BOS
    /// (Qwen) render it as empty, as transformers does.
    pub fn for_spec(spec: &crate::engine::ModelSpec) -> Self {
        let mut extras = Self::for_model(&spec.name);
        if let Some(info) = crate::gguf_meta::info(&spec.base_path) {
            extras.bos_token = Some(info.bos_token.clone().unwrap_or_default());
            extras.eos_token = info.eos_token.clone();
        }
        extras
    }

    /// Per-request thinking switch and template variables. An explicit
    /// `thinking` wins over `enable_thinking` inside `kwargs`.
    pub fn with_request(
        mut self,
        thinking: Option<bool>,
        kwargs: Option<&serde_json::Map<String, serde_json::Value>>,
    ) -> Self {
        if let Some(kwargs) = kwargs {
            self.template_kwargs = kwargs.clone();
        }
        self.enable_thinking = thinking.or_else(|| {
            self.template_kwargs
                .get("enable_thinking")
                .and_then(serde_json::Value::as_bool)
        });
        self
    }
}

/// How the renderer should choose a source (the single decision point).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[allow(dead_code)] // public substrate API consumed by oqu.2/routing + later beads
pub enum RenderMode {
    /// Auto: GGUF Jinja when present, else Raw for base models, else family fallback.
    Auto,
    /// Force raw completion (bypass template + thinking heuristic).
    ForceRaw,
    /// Force template rendering (Jinja, with family fallback if it fails).
    ForceTemplate,
}

/// The single render-decision point. All served/CLI paths call this so there is
/// exactly ONE rule for how a prompt is built. Returns the source to use (the
/// actual rendered text is produced by the render_* functions with that source).
///
/// Priority (Auto):
/// 1. `gguf_chat_template` (real GGUF Jinja) is Some → GgufJinja.
/// 2. Otherwise, if `registry_template` (shimmy's coarse "chatml"/"llama3") or
///    model-name heuristic resolves a non-OpenChat family → FamilyFallback.
/// 3. Otherwise (no template at all, e.g. base/code models) → Raw.
///
/// `registry_template` is the shimmy model-registry coarse string; it is the
/// fallback only — the real GGUF template always wins when present.
#[allow(dead_code)]
pub fn decide(
    gguf_chat_template: Option<&str>,
    registry_template: Option<&str>,
    model_name: &str,
    mode: RenderMode,
) -> RenderSource {
    match mode {
        RenderMode::ForceRaw => RenderSource::Raw,
        RenderMode::ForceTemplate => {
            if let Some(tpl) = gguf_chat_template {
                if !tpl.trim().is_empty() {
                    return RenderSource::GgufJinja;
                }
            }
            RenderSource::FamilyFallback
        }
        RenderMode::Auto => {
            if let Some(tpl) = gguf_chat_template {
                if !tpl.trim().is_empty() {
                    return RenderSource::GgufJinja;
                }
            }
            // Auto with no GGUF template: family fallback or raw.
            match family_from_spec(registry_template, model_name) {
                TemplateFamily::OpenChat => RenderSource::Raw,
                _ => RenderSource::FamilyFallback,
            }
        }
    }
}

/// Build a chat-style prompt.
///
/// Priority:
/// 1. If `gguf_chat_template` is Some and renders successfully → shimmyjinja
/// 2. Else → `family` hardcoded renderer
///
/// `messages` are (role, content). If `user_input` is Some, it is treated as
/// the final user turn (and omitted from history when rendering via family
/// path that uses history+input).
#[allow(dead_code)] // public API / tests; binary uses `_with_extras`
pub fn render_chat_prompt(
    gguf_chat_template: Option<&str>,
    family: TemplateFamily,
    system: Option<&str>,
    messages: &[(String, String)],
    user_input: Option<&str>,
) -> RenderedPrompt {
    render_chat_prompt_with_extras(
        gguf_chat_template,
        family,
        system,
        messages,
        user_input,
        &JinjaExtras::default(),
    )
}

/// Same as [`render_chat_prompt`] with BOS/EOS and thinking-policy knobs.
pub fn render_chat_prompt_with_extras(
    gguf_chat_template: Option<&str>,
    family: TemplateFamily,
    system: Option<&str>,
    messages: &[(String, String)],
    user_input: Option<&str>,
    extras: &JinjaExtras,
) -> RenderedPrompt {
    if let Some(tpl) = gguf_chat_template {
        match render_via_jinja(tpl, system, messages, user_input, extras) {
            Ok(text) => {
                return RenderedPrompt {
                    text,
                    source: RenderSource::GgufJinja,
                };
            }
            Err(e) => {
                tracing::warn!(
                    "GGUF chat_template could not be rendered ({}); falling back to {:?}",
                    e,
                    family
                );
            }
        }
    }

    // Family path: TemplateFamily::render takes history + optional last user input
    let history: Vec<(String, String)> = if user_input.is_some() && !messages.is_empty() {
        let last_is_user = messages.last().map(|(r, _)| r == "user").unwrap_or(false);
        if last_is_user {
            messages[..messages.len() - 1].to_vec()
        } else {
            messages.to_vec()
        }
    } else {
        messages.to_vec()
    };

    let text = family.render(system, &history, user_input);
    RenderedPrompt {
        text,
        source: RenderSource::FamilyFallback,
    }
}

/// Wrap a raw completion prompt as a single user message when a GGUF template exists.
/// If `raw` is true or no template, return the prompt unchanged.
#[allow(dead_code)] // public API / tests; binary uses `_with_extras`
pub fn render_completion_prompt(
    raw_prompt: &str,
    gguf_chat_template: Option<&str>,
    family: TemplateFamily,
    force_raw: bool,
) -> RenderedPrompt {
    render_completion_prompt_with_extras(
        raw_prompt,
        gguf_chat_template,
        family,
        force_raw,
        &JinjaExtras::default(),
    )
}

/// Same as [`render_completion_prompt`] with Jinja extras (model hint for thinking).
pub fn render_completion_prompt_with_extras(
    raw_prompt: &str,
    gguf_chat_template: Option<&str>,
    family: TemplateFamily,
    force_raw: bool,
    extras: &JinjaExtras,
) -> RenderedPrompt {
    if force_raw || raw_prompt.is_empty() {
        return RenderedPrompt {
            text: raw_prompt.to_string(),
            source: RenderSource::Raw,
        };
    }

    if gguf_chat_template.is_some() {
        return render_chat_prompt_with_extras(
            gguf_chat_template,
            family,
            None,
            &[],
            Some(raw_prompt),
            extras,
        );
    }

    // No GGUF Jinja: only family-wrap if the model actually has a chat family
    // (ChatML/Llama3). OpenChat = no real chat structure → true raw completion
    // (base/code models like starcoder2, phi-2). This is the behavior change
    // that makes base models render RAW instead of a bogus "role: content" wrap.
    if family == TemplateFamily::OpenChat {
        return RenderedPrompt {
            text: raw_prompt.to_string(),
            source: RenderSource::Raw,
        };
    }
    let text = family.render(None, &[], Some(raw_prompt));
    RenderedPrompt {
        text,
        source: RenderSource::FamilyFallback,
    }
}

/// Whether the template has a real thinking switch (Qwen3/3.5, DeepSeek, GLM, ...).
fn template_has_thinking_switch(template: &str) -> bool {
    template.contains("enable_thinking")
}

/// Server-wide default from `SHIMMY_ENABLE_THINKING` (true/false), if set.
fn thinking_env_default() -> Option<bool> {
    match std::env::var("SHIMMY_ENABLE_THINKING")
        .ok()?
        .trim()
        .to_ascii_lowercase()
        .as_str()
    {
        "1" | "true" | "on" | "yes" => Some(true),
        "0" | "false" | "off" | "no" => Some(false),
        _ => None,
    }
}

fn thinking_policy(template: &str, extras: &JinjaExtras) -> (Option<bool>, &'static str) {
    if let Some(v) = extras.enable_thinking {
        return (Some(v), "explicit");
    }
    if let Some(v) = thinking_env_default() {
        return (Some(v), "env");
    }
    // Reasoning models often default-open <think>; keep no-think unless overridden.
    if template_has_thinking_switch(template) {
        return (Some(false), "template_switch_no_think");
    }
    let hint = extras
        .model_hint
        .as_deref()
        .unwrap_or("")
        .to_ascii_lowercase();
    if hint.contains("qwen")
        || hint.contains("qwq")
        || hint.contains("deepseek-r1")
        || hint.contains("deepseek_r1")
    {
        (Some(false), "heuristic_no_think")
    } else {
        (None, "template_default")
    }
}

/// Render a HF-style chat template with minijinja, configured like transformers'
/// `apply_chat_template` (trim_blocks + lstrip_blocks, loop controls, Python
/// string methods, `raise_exception`, `strftime_now`).
fn render_minijinja(
    template: &str,
    msgs: &[ChatMessage],
    bos: &str,
    eos: &str,
    enable_thinking: Option<bool>,
    kwargs: &serde_json::Map<String, serde_json::Value>,
) -> Result<String, String> {
    use minijinja::{Environment, Error, ErrorKind};

    let mut env = Environment::new();
    env.set_syntax(
        minijinja::syntax::SyntaxConfig::builder()
            .trim_blocks(true)
            .lstrip_blocks(true)
            .build()
            .map_err(|e| format!("minijinja syntax error: {e}"))?,
    );
    env.set_unknown_method_callback(minijinja_contrib::pycompat::unknown_method_callback);
    env.add_function("raise_exception", |msg: String| -> Result<String, Error> {
        Err(Error::new(ErrorKind::InvalidOperation, msg))
    });
    env.add_function("strftime_now", |fmt: String| {
        jiff::ZonedDateTime::now().strftime(&fmt).to_string()
    });

    let messages: Vec<serde_json::Value> = msgs
        .iter()
        .map(|m| serde_json::json!({ "role": m.role, "content": m.content }))
        .collect();
    let mut ctx = kwargs.clone();
    ctx.insert("messages".into(), messages.into());
    ctx.insert("bos_token".into(), bos.into());
    ctx.insert("eos_token".into(), eos.into());
    ctx.insert("add_generation_prompt".into(), true.into());
    if let Some(t) = enable_thinking {
        ctx.insert("enable_thinking".into(), t.into());
    }

    let tmpl = env
        .template_from_str(template)
        .map_err(|e| format!("minijinja parse error: {e}"))?;
    tmpl.render(minijinja::Value::from(minijinja::value::Serde(&ctx)))
        .map_err(|e| format!("minijinja render error: {e}"))
}

fn render_via_jinja(
    template: &str,
    system: Option<&str>,
    messages: &[(String, String)],
    user_input: Option<&str>,
    extras: &JinjaExtras,
) -> Result<String, String> {
    let (enable_thinking, policy) = thinking_policy(template, extras);
    tracing::debug!(?enable_thinking, policy, "chat template thinking policy");

    let mut msgs: Vec<ChatMessage> = Vec::new();
    if let Some(sys) = system {
        if !sys.is_empty() {
            msgs.push(ChatMessage {
                role: "system".into(),
                content: sys.into(),
            });
        }
    }
    for (role, content) in messages {
        msgs.push(ChatMessage {
            role: role.clone(),
            content: content.clone(),
        });
    }
    if let Some(inp) = user_input {
        let dup = msgs
            .last()
            .map(|m| m.role == "user" && m.content == inp)
            .unwrap_or(false);
        if !dup {
            if msgs.last().map(|m| m.role.as_str()) == Some("user") {
                if let Some(last) = msgs.last_mut() {
                    last.content = inp.to_string();
                }
            } else {
                msgs.push(ChatMessage {
                    role: "user".into(),
                    content: inp.into(),
                });
            }
        }
    }

    // Templates with a real `enable_thinking` switch get it as a variable. Only
    // older Qwen3-style templates without one fall back to the `/nothink` soft
    // switch , since that text lands in the
    // user message verbatim.
    if matches!(enable_thinking, Some(false)) && !template_has_thinking_switch(template) {
        for m in &mut msgs {
            if m.role != "assistant" && !m.content.ends_with("/nothink") {
                m.content.push_str("\n/nothink");
            }
        }
    }

    let bos = extras.bos_token.as_deref().unwrap_or("<s>");
    let eos = extras.eos_token.as_deref().unwrap_or("</s>");

    let mini_err = match render_minijinja(
        template,
        &msgs,
        bos,
        eos,
        enable_thinking,
        &extras.template_kwargs,
    ) {
        Ok(text) => return Ok(text),
        Err(e) => e,
    };

    // Fallback: the in-tree shimmyjinja subset.
    let mut ctx = RenderContext::new();
    ctx.set_var("bos_token", bos);
    ctx.set_var("eos_token", eos);
    ctx.set_flag("add_generation_prompt", true);
    if let Some(t) = enable_thinking {
        ctx.set_flag("enable_thinking", t);
    }
    let template = template.to_string();
    let result = catch_unwind(AssertUnwindSafe(|| {
        try_render_chat_template_with_context(&template, &msgs, &ctx)
    }));
    match result {
        Ok(Ok(s)) => Ok(s),
        Ok(Err(e)) => Err(format!("{mini_err}; shimmyjinja: {e}")),
        Err(_) => Err(format!("{mini_err}; shimmyjinja panicked during render")),
    }
}

/// Infer TemplateFamily from registry template name or model name.
pub fn family_from_spec(template: Option<&str>, model_name: &str) -> TemplateFamily {
    match template.map(|s| s.to_lowercase()) {
        Some(ref t) if t == "chatml" => TemplateFamily::ChatML,
        Some(ref t) if t == "llama3" || t == "llama-3" => TemplateFamily::Llama3,
        Some(ref t) if t == "openchat" => TemplateFamily::OpenChat,
        Some(ref t) if t == "gemma" => TemplateFamily::Gemma,
        _ => {
            let n = model_name.to_lowercase();
            if n.contains("llama-3") || n.contains("llama3") || n.contains("meta-llama-3") {
                TemplateFamily::Llama3
            } else if n.contains("qwen") || n.contains("chatglm") || n.contains("phi") {
                TemplateFamily::ChatML
            } else if n.contains("gemma") {
                TemplateFamily::Gemma
            } else {
                TemplateFamily::OpenChat
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn raw_force_skips_template() {
        let r = render_completion_prompt(
            "The capital of France is",
            Some("{{ messages }}"),
            TemplateFamily::ChatML,
            true,
        );
        assert_eq!(r.source, RenderSource::Raw);
        assert_eq!(r.text, "The capital of France is");
    }

    #[test]
    fn family_fallback_chatml_wraps_user() {
        let r = render_completion_prompt("hi", None, TemplateFamily::ChatML, false);
        assert_eq!(r.source, RenderSource::FamilyFallback);
        assert!(r.text.contains("<|im_start|>user"));
        assert!(r.text.contains("hi"));
        assert!(r.text.contains("<|im_start|>assistant"));
    }

    #[test]
    fn jinja_simple_template() {
        let tpl = "{% for message in messages %}{{ message.role }}: {{ message.content }}\n{% endfor %}{% if add_generation_prompt %}assistant: {% endif %}";
        let r = render_chat_prompt(Some(tpl), TemplateFamily::ChatML, None, &[], Some("Hello"));
        assert_eq!(r.source, RenderSource::GgufJinja);
        assert!(r.text.contains("user: Hello"));
        assert!(r.text.contains("assistant:"));
    }

    #[test]
    fn qwen_hint_appends_nothink() {
        let tpl = "{% for message in messages %}{{ message.role }}: {{ message.content }}\n{% endfor %}{% if add_generation_prompt %}assistant: {% endif %}";
        let extras = JinjaExtras::for_model("qwen3-4b-q4-k-m");
        let r = render_completion_prompt_with_extras(
            "The capital of France is",
            Some(tpl),
            TemplateFamily::ChatML,
            false,
            &extras,
        );
        assert_eq!(r.source, RenderSource::GgufJinja);
        assert!(
            r.text.contains("/nothink"),
            "expected /nothink for qwen hint, got: {}",
            r.text
        );
    }

    #[test]
    fn non_qwen_no_nothink() {
        let tpl = "{% for message in messages %}{{ message.role }}: {{ message.content }}\n{% endfor %}{% if add_generation_prompt %}assistant: {% endif %}";
        let extras = JinjaExtras::for_model("tinyllama-1.1b");
        let r = render_completion_prompt_with_extras(
            "hi",
            Some(tpl),
            TemplateFamily::ChatML,
            false,
            &extras,
        );
        assert_eq!(r.source, RenderSource::GgufJinja);
        assert!(!r.text.contains("/nothink"));
    }

    #[test]
    fn family_chat_messages_add_generation_prompt() {
        // API-style: messages only, no user_input — the family renderer emits the
        // user turn but does NOT append an assistant marker (no input to prompt).
        // The correct generation-prompt behavior is driven by input (see
        // render_completion / api paths); this test pins the family path's contract.
        let msgs = vec![("user".into(), "Hello".into())];
        let r = render_chat_prompt(None, TemplateFamily::ChatML, None, &msgs, None);
        assert_eq!(r.source, RenderSource::FamilyFallback);
        assert!(
            r.text.contains("<|im_start|>user\nHello<|im_end|>"),
            "family path must emit the user turn; got: {}",
            r.text
        );
        // With user_input the assistant marker IS appended (generation prompt).
        let r2 = render_chat_prompt(None, TemplateFamily::ChatML, None, &msgs, Some("Hello"));
        assert!(
            r2.text.contains("<|im_start|>assistant"),
            "with input the family path must add the assistant marker; got: {}",
            r2.text
        );
    }

    // ── decide() — the single render-decision point ─────────────────────────

    #[test]
    fn decide_gguf_template_wins() {
        let src = decide(
            Some("{% for m in messages %}{{ m.role }}: {{ m.content }}{% endfor %}"),
            Some("chatml"),
            "qwen3-0.6b",
            RenderMode::Auto,
        );
        assert_eq!(src, RenderSource::GgufJinja);
    }

    #[test]
    fn decide_no_template_base_model_is_raw() {
        // starcoder2/phi-2: no GGUF template, no registry template -> RAW, not OpenChat wrap.
        let src = decide(None, None, "starcoder2-3b", RenderMode::Auto);
        assert_eq!(src, RenderSource::Raw);
    }

    #[test]
    fn decide_registry_family_fallback() {
        // No GGUF template but registry says llama3 -> FamilyFallback (not raw).
        let src = decide(None, Some("llama3"), "llama-3.2-1b", RenderMode::Auto);
        assert_eq!(src, RenderSource::FamilyFallback);
    }

    #[test]
    fn decide_force_raw_overrides_template() {
        let src = decide(
            Some("{% for m in messages %}{{ m.role }}{% endfor %}"),
            Some("chatml"),
            "qwen3-0.6b",
            RenderMode::ForceRaw,
        );
        assert_eq!(src, RenderSource::Raw);
    }

    #[test]
    fn decide_force_template_without_gguf_is_family() {
        let src = decide(
            None,
            Some("chatml"),
            "qwen2-0.5b",
            RenderMode::ForceTemplate,
        );
        assert_eq!(src, RenderSource::FamilyFallback);
    }

    #[test]
    fn decide_empty_template_treated_as_none() {
        let src = decide(Some("   "), None, "base-model", RenderMode::Auto);
        assert_eq!(src, RenderSource::Raw);
    }

    // ── completion no-template -> RAW (base models) ─────────────────────────

    #[test]
    fn completion_openchat_family_is_raw() {
        // Base model: OpenChat family with no GGUF template -> raw, not "role: content" wrap.
        let r = render_completion_prompt("fn main() {}", None, TemplateFamily::OpenChat, false);
        assert_eq!(r.source, RenderSource::Raw);
        assert_eq!(r.text, "fn main() {}");
    }

    #[test]
    fn completion_chatml_family_wraps_when_no_gguf() {
        // Instruct model with ChatML fallback (no GGUF template) -> family wrap.
        let r = render_completion_prompt("Hello", None, TemplateFamily::ChatML, false);
        assert_eq!(r.source, RenderSource::FamilyFallback);
        assert!(r.text.contains("<|im_start|>user"));
    }

    // ── Gemma family fallback ───────────────────────────────────────────────

    #[test]
    fn gemma_family_renders_start_of_turn() {
        // Gemma model with no GGUF template (or template render failure) -> Gemma family wrap.
        let msgs = vec![("user".into(), "Hi".into())];
        let r = render_chat_prompt(None, TemplateFamily::Gemma, None, &msgs, None);
        assert_eq!(r.source, RenderSource::FamilyFallback);
        assert!(
            r.text.contains("<start_of_turn>user\nHi<end_of_turn>"),
            "gemma user turn; got: {}",
            r.text
        );
        assert!(
            r.text.contains("<start_of_turn>model\n"),
            "gemma gen prompt; got: {}",
            r.text
        );
    }

    #[test]
    fn gemma_assistant_rendered_as_model() {
        let msgs = vec![
            ("user".into(), "Hi".into()),
            ("assistant".into(), "Hello".into()),
        ];
        let r = render_chat_prompt(None, TemplateFamily::Gemma, None, &msgs, None);
        assert!(
            r.text.contains("<start_of_turn>model\nHello<end_of_turn>"),
            "assistant role must render as model; got: {}",
            r.text
        );
    }

    #[test]
    fn decide_gemma_no_template_is_family_not_raw() {
        // Gemma is an instruct family; with no GGUF template it should fall back
        // to the Gemma family wrap, NOT raw (and NOT OpenChat).
        let src = decide(None, None, "gemma-2-2b-it", RenderMode::Auto);
        assert_eq!(src, RenderSource::FamilyFallback);
        assert_eq!(family_from_spec(None, "gemma-4-e4b"), TemplateFamily::Gemma);
    }

    const QWEN35: &str = include_str!("../tests/fixtures/chat_templates/qwen35.jinja");

    fn qwen35(extras: &JinjaExtras, messages: &[(String, String)]) -> RenderedPrompt {
        render_chat_prompt_with_extras(
            Some(QWEN35),
            TemplateFamily::ChatML,
            None,
            messages,
            None,
            extras,
        )
    }

    fn msg(role: &str, content: &str) -> (String, String) {
        (role.to_string(), content.to_string())
    }

    #[test]
    fn qwen35_template_renders_with_minijinja_and_no_think_default() {
        let r = qwen35(
            &JinjaExtras::for_model("index-translate-9b.q4-k-s"),
            &[msg("user", "把这句话翻译成英文：你好")],
        );
        assert_eq!(r.source, RenderSource::GgufJinja);
        assert_eq!(
            r.text,
            concat!(
                "<|im_start|>user\n把这句话翻译成英文：你好<|im_end|>\n",
                "<|im_start|>assistant\n<think>\n\n</think>\n\n",
            )
        );
        assert!(!r.text.contains("/nothink"));
    }

    #[test]
    fn qwen35_template_explicit_thinking_opens_think_block() {
        let extras = JinjaExtras {
            enable_thinking: Some(true),
            ..JinjaExtras::for_model("index-translate-9b")
        };
        let r = qwen35(&extras, &[msg("user", "hi")]);
        assert!(
            r.text.ends_with("<|im_start|>assistant\n<think>\n"),
            "{}",
            r.text
        );
    }

    #[test]
    fn qwen35_template_system_and_history() {
        let r = qwen35(
            &JinjaExtras::for_model("qwen3.5"),
            &[
                msg("system", "You are a translator."),
                msg("user", "一"),
                msg("assistant", "<think>\nok\n</think>\n\nOne"),
                msg("user", "二"),
            ],
        );
        // History turns before the last user query drop their reasoning.
        assert_eq!(
            r.text,
            concat!(
                "<|im_start|>system\nYou are a translator.<|im_end|>\n",
                "<|im_start|>user\n一<|im_end|>\n",
                "<|im_start|>assistant\nOne<|im_end|>\n",
                "<|im_start|>user\n二<|im_end|>\n",
                "<|im_start|>assistant\n<think>\n\n</think>\n\n",
            )
        );
    }

    #[test]
    fn request_thinking_switch_precedence() {
        let mut kwargs = serde_json::Map::new();
        kwargs.insert("enable_thinking".into(), true.into());
        let e = JinjaExtras::for_model("m").with_request(None, Some(&kwargs));
        assert_eq!(e.enable_thinking, Some(true));
        let e = JinjaExtras::for_model("m").with_request(Some(false), Some(&kwargs));
        assert_eq!(e.enable_thinking, Some(false));
        let e = JinjaExtras::for_model("m").with_request(None, None);
        assert_eq!(e.enable_thinking, None);

        let on = JinjaExtras::for_model("m").with_request(Some(true), None);
        let r = qwen35(&on, &[msg("user", "hi")]);
        assert!(r.text.ends_with("<|im_start|>assistant\n<think>\n"));
    }

    #[test]
    fn template_kwargs_reach_the_template() {
        let tpl = "{{ greeting }} {{ messages[0].content }}";
        let mut extras = JinjaExtras::for_model("x");
        extras
            .template_kwargs
            .insert("greeting".into(), "hello".into());
        let r = render_chat_prompt_with_extras(
            Some(tpl),
            TemplateFamily::ChatML,
            None,
            &[msg("user", "world")],
            None,
            &extras,
        );
        assert_eq!(r.text, "hello world");
    }

    #[test]
    fn raise_exception_is_a_render_error() {
        let tpl = "{{ raise_exception('nope') }}";
        let err = render_minijinja(tpl, &[], "", "", None, &Default::default()).unwrap_err();
        assert!(err.contains("nope"), "{err}");
    }

    #[test]
    fn strftime_now_supports_year_directive() {
        let output = render_minijinja(
            "{{ strftime_now('%Y') }}",
            &[],
            "",
            "",
            None,
            &Default::default(),
        )
        .unwrap();
        assert_eq!(output.len(), 4);
        assert!(output.chars().all(|c| c.is_ascii_digit()));
    }

    /// Dev smoke test: `SHIMMY_TEMPLATE_DIR=<dir of .jinja files> cargo test
    /// prompt_render::tests::render_template_dir -- --ignored --nocapture`
    #[test]
    #[ignore]
    fn render_template_dir() {
        let dir = std::env::var("SHIMMY_TEMPLATE_DIR").expect("SHIMMY_TEMPLATE_DIR");
        let mut failed = Vec::new();
        for entry in std::fs::read_dir(dir).unwrap().flatten() {
            let tpl = std::fs::read_to_string(entry.path()).unwrap();
            let msgs = [
                msg("system", "S"),
                msg("user", "U1"),
                msg("assistant", "A1"),
                msg("user", "U2"),
            ];
            let (thinking, _) = thinking_policy(&tpl, &JinjaExtras::default());
            let list: Vec<ChatMessage> = msgs
                .iter()
                .map(|(r, c)| ChatMessage {
                    role: r.clone(),
                    content: c.clone(),
                })
                .collect();
            let out =
                render_minijinja(&tpl, &list, "<BOS>", "<EOS>", thinking, &Default::default());
            match out {
                Ok(t) => println!("=== {}\n{t}\n", entry.file_name().to_string_lossy()),
                Err(e) => {
                    println!("!!! {}: {e}", entry.file_name().to_string_lossy());
                    failed.push(entry.file_name());
                }
            }
        }
        assert!(failed.is_empty(), "failed: {failed:?}");
    }
}
