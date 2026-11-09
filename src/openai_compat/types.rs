use crate::api::ChatMessage;
use serde::{Deserialize, Serialize};

/// OpenAI spec allows `content` to be either a plain string or an array of content parts
/// (used by Zed, Cursor, Continue, GitHub Copilot when attaching file context).
/// We flatten arrays to a newline-joined string before passing to the engine.
#[derive(Debug, Deserialize)]
#[serde(untagged)]
pub enum MessageContent {
    Text(String),
    Parts(Vec<ContentPart>),
}

impl MessageContent {
    #[allow(dead_code)]
    pub fn into_text(self) -> String {
        match self {
            MessageContent::Text(s) => s,
            MessageContent::Parts(parts) => parts
                .into_iter()
                .filter_map(|p| p.text)
                .collect::<Vec<_>>()
                .join("\n"),
        }
    }

    pub fn as_text(&self) -> String {
        match self {
            MessageContent::Text(s) => s.clone(),
            MessageContent::Parts(parts) => parts
                .iter()
                .filter_map(|p| p.text.as_deref().map(str::to_owned))
                .collect::<Vec<_>>()
                .join("\n"),
        }
    }

    pub fn has_unsupported_media(&self) -> bool {
        match self {
            MessageContent::Text(_) => false,
            MessageContent::Parts(parts) => parts.iter().any(|part| part.part_type != "text"),
        }
    }
}

#[derive(Debug, Deserialize)]
pub struct ContentPart {
    #[serde(rename = "type")]
    #[allow(dead_code)]
    pub part_type: String,
    pub text: Option<String>,
}

/// OpenAI-compatible message for incoming requests — supports both string and
/// multi-part content arrays per the OpenAI Chat Completions spec.
#[derive(Debug, Deserialize)]
pub struct OAIMessage {
    pub role: String,
    pub content: MessageContent,
}

impl OAIMessage {
    pub fn content_text(&self) -> String {
        self.content.as_text()
    }
    #[allow(dead_code)]
    pub fn into_chat_message(self) -> ChatMessage {
        ChatMessage {
            role: self.role,
            content: self.content.into_text(),
        }
    }
}

#[derive(Debug, Deserialize)]
pub struct StreamOptions {
    #[serde(default)]
    pub include_usage: bool,
}

#[derive(Debug, Deserialize)]
pub struct ChatCompletionRequest {
    pub model: String,
    pub messages: Vec<OAIMessage>,
    #[serde(default)]
    pub stream: Option<bool>,
    #[serde(default)]
    pub stream_options: Option<StreamOptions>,
    #[serde(default)]
    pub temperature: Option<f32>,
    #[serde(default)]
    pub max_tokens: Option<usize>,
    #[serde(default)]
    pub top_p: Option<f32>,
    #[serde(default)]
    pub stop: Option<StopTokens>,
    /// OpenAI-compatible penalty fields. Values in [0, 2].
    /// We map the larger of the two onto `repeat_penalty` using the formula:
    /// `repeat_penalty = 1.0 + max(frequency_penalty, presence_penalty) * 0.5`
    #[serde(default)]
    pub frequency_penalty: Option<f32>,
    #[serde(default)]
    pub presence_penalty: Option<f32>,
    /// Extra chat-template variables (vLLM / llama.cpp server convention), e.g.
    /// `{"enable_thinking": true}`.
    #[serde(default)]
    pub chat_template_kwargs: Option<serde_json::Map<String, serde_json::Value>>,
    /// OpenAI reasoning effort; only consulted when no explicit switch is sent.
    #[serde(default)]
    pub reasoning_effort: Option<String>,
    /// Top-level switch some clients send (vLLM / SGLang style).
    #[serde(default)]
    pub enable_thinking: Option<bool>,
    /// Ollama-style switch.
    #[serde(default)]
    pub think: Option<bool>,
    /// Anthropic-style `{"type": "enabled" | "disabled"}`.
    #[serde(default)]
    pub thinking: Option<serde_json::Value>,
    /// OpenRouter-style `{"enabled": bool, "effort": "..."}`.
    #[serde(default)]
    pub reasoning: Option<serde_json::Value>,
}

/// `none` and `minimal` mean no reasoning, as in OpenAI's API; other efforts mean on.
fn effort_enables_thinking(effort: &str) -> bool {
    let e = effort.trim();
    !(e.eq_ignore_ascii_case("none") || e.eq_ignore_ascii_case("minimal"))
}

impl ChatCompletionRequest {
    /// Thinking switch requested by the client, if any. Explicit switches win over
    /// an effort level, in this order: `chat_template_kwargs.enable_thinking`,
    /// top-level `enable_thinking`, `think`, `thinking.type`, `reasoning.enabled`;
    /// then `reasoning_effort` / `reasoning.effort`.
    pub fn thinking(&self) -> Option<bool> {
        let kwarg = self
            .chat_template_kwargs
            .as_ref()
            .and_then(|k| k.get("enable_thinking"))
            .and_then(serde_json::Value::as_bool);
        let thinking_type = self
            .thinking
            .as_ref()
            .and_then(|t| t.get("type"))
            .and_then(serde_json::Value::as_str)
            .and_then(|t| match t.trim().to_ascii_lowercase().as_str() {
                "enabled" | "adaptive" => Some(true),
                "disabled" => Some(false),
                _ => None,
            });
        let reasoning = self.reasoning.as_ref();
        let reasoning_enabled = reasoning
            .and_then(|r| r.get("enabled"))
            .and_then(serde_json::Value::as_bool);
        let effort = self.reasoning_effort.as_deref().or_else(|| {
            reasoning
                .and_then(|r| r.get("effort"))
                .and_then(serde_json::Value::as_str)
        });
        kwarg
            .or(self.enable_thinking)
            .or(self.think)
            .or(thinking_type)
            .or(reasoning_enabled)
            .or_else(|| effort.map(effort_enables_thinking))
    }
}

/// Request body for POST /v1/completions (legacy text completion).
#[derive(Debug, Deserialize)]
pub struct CompletionRequest {
    pub model: String,
    pub prompt: String,
    #[serde(default)]
    pub temperature: Option<f32>,
    #[serde(default)]
    pub max_tokens: Option<usize>,
    #[serde(default)]
    pub top_p: Option<f32>,
    #[serde(default)]
    #[allow(dead_code)]
    // accepted from clients for API compat; completions path forces stream=false
    pub stream: Option<bool>,
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
pub enum StopTokens {
    Single(String),
    Multiple(Vec<String>),
}

impl StopTokens {
    pub(super) fn into_vec(self) -> Vec<String> {
        match self {
            StopTokens::Single(s) => vec![s],
            StopTokens::Multiple(v) => v,
        }
    }
}

#[derive(Debug, Serialize)]
pub struct ChatCompletionResponse {
    pub id: String,
    pub object: String,
    pub created: u64,
    pub model: String,
    pub choices: Vec<Choice>,
    pub usage: Option<Usage>,
}

#[derive(Debug, Serialize)]
pub struct Choice {
    pub index: usize,
    pub message: ChatMessage,
    pub finish_reason: Option<String>,
}

#[derive(Debug, Serialize, Deserialize)]
pub struct Usage {
    pub prompt_tokens: usize,
    pub completion_tokens: usize,
    pub total_tokens: usize,
}

#[derive(Debug, Serialize, Deserialize)]
pub struct ChatCompletionChunk {
    pub id: String,
    pub object: String,
    pub created: u64,
    pub model: String,
    pub choices: Vec<ChunkChoice>,
}

#[derive(Debug, Serialize, Deserialize)]
pub struct ChunkChoice {
    pub index: usize,
    pub delta: Delta,
    pub finish_reason: Option<String>,
}

#[derive(Debug, Serialize, Deserialize)]
pub struct Delta {
    pub content: Option<String>,
    pub role: Option<String>,
}

#[derive(Debug, Serialize, Deserialize)]
pub struct ModelsResponse {
    pub object: String,
    pub data: Vec<ListModel>,
}

#[derive(Debug, Serialize, Deserialize)]
pub struct ListModel {
    pub id: String,
    pub object: String,
    pub created: u64,
    pub owned_by: String,
}

/// Extended OpenAI model representation with optional permission/lineage fields.
/// Defined for API completeness; not yet surfaced by any active route.
#[allow(dead_code)]
#[derive(Debug, Serialize, Deserialize)]
pub struct Model {
    pub id: String,
    pub object: String,
    pub created: u64,
    pub owned_by: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub permission: Option<Vec<String>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub root: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub parent: Option<String>,
}

#[cfg(test)]
mod tests {
    use super::*;

    fn thinking_of(body: serde_json::Value) -> Option<bool> {
        serde_json::from_value::<ChatCompletionRequest>(body)
            .unwrap()
            .thinking()
    }

    #[test]
    fn explicit_thinking_switches_beat_reasoning_effort() {
        let base = || serde_json::json!({"model": "m", "messages": []});
        // LiveCaptionsTranslator's body: every explicit switch says off, effort says low.
        let mut client = base();
        let extra = serde_json::json!({
            "max_tokens": 128, "stream": false, "keep_alive": 600,
            "think": false, "enable_thinking": false, "reasoning_effort": "low",
            "reasoning": {"exclude": true, "enabled": false, "effort": "low"},
            "thinking": {"type": "disabled"}
        });
        client
            .as_object_mut()
            .unwrap()
            .extend(extra.as_object().unwrap().clone());
        assert_eq!(thinking_of(client), Some(false));

        let with = |k: &str, v: serde_json::Value| {
            let mut b = base();
            b[k] = v;
            thinking_of(b)
        };
        assert_eq!(with("reasoning_effort", "low".into()), Some(true));
        assert_eq!(with("reasoning_effort", "minimal".into()), Some(false));
        assert_eq!(with("reasoning_effort", "None".into()), Some(false));
        assert_eq!(with("enable_thinking", true.into()), Some(true));
        assert_eq!(with("think", false.into()), Some(false));
        assert_eq!(
            with("thinking", serde_json::json!({"type": "disabled"})),
            Some(false)
        );
        assert_eq!(
            with("thinking", serde_json::json!({"type": "enabled"})),
            Some(true)
        );
        assert_eq!(
            with("reasoning", serde_json::json!({"effort": "high"})),
            Some(true)
        );
        assert_eq!(
            with("reasoning", serde_json::json!({"enabled": false})),
            Some(false)
        );
        assert_eq!(thinking_of(base()), None);

        // chat_template_kwargs is the most specific switch.
        let mut b = base();
        b["enable_thinking"] = false.into();
        b["chat_template_kwargs"] = serde_json::json!({"enable_thinking": true});
        assert_eq!(thinking_of(b), Some(true));
    }

    #[test]
    fn test_completion_request_deserializes() {
        let json = r#"{"model":"test","prompt":"hello"}"#;
        let req: CompletionRequest = serde_json::from_str(json).unwrap();
        assert_eq!(req.model, "test");
        assert_eq!(req.prompt, "hello");
        assert!(req.temperature.is_none());
        assert!(req.max_tokens.is_none());
    }

    #[test]
    fn test_chat_request_accepts_penalty_fields() {
        let json = r#"{"model":"m","messages":[],"frequency_penalty":0.5,"presence_penalty":0.3}"#;
        let req: ChatCompletionRequest = serde_json::from_str(json).unwrap();
        assert_eq!(req.frequency_penalty, Some(0.5));
        assert_eq!(req.presence_penalty, Some(0.3));
    }

    #[test]
    fn test_chat_request_penalty_fields_default_to_none() {
        let json = r#"{"model":"m","messages":[]}"#;
        let req: ChatCompletionRequest = serde_json::from_str(json).unwrap();
        assert!(req.frequency_penalty.is_none());
        assert!(req.presence_penalty.is_none());
    }

    #[test]
    fn test_stop_tokens_single() {
        let json = r#"{"model":"m","messages":[],"stop":"</s>"}"#;
        let req: ChatCompletionRequest = serde_json::from_str(json).unwrap();
        assert_eq!(req.stop.unwrap().into_vec(), vec!["</s>"]);
    }

    #[test]
    fn test_stop_tokens_multiple() {
        let json = r#"{"model":"m","messages":[],"stop":["</s>","<|eot_id|>"]}"#;
        let req: ChatCompletionRequest = serde_json::from_str(json).unwrap();
        let v = req.stop.unwrap().into_vec();
        assert_eq!(v.len(), 2);
        assert!(v.contains(&"</s>".to_string()));
        assert!(v.contains(&"<|eot_id|>".to_string()));
    }

    #[test]
    fn test_message_content_text_roundtrip() {
        let msg = OAIMessage {
            role: "user".to_string(),
            content: MessageContent::Text("hello".to_string()),
        };
        assert_eq!(msg.content_text(), "hello");
        assert_eq!(msg.into_chat_message().content, "hello");
    }

    #[test]
    fn test_message_content_parts_joined_with_newline() {
        let content = MessageContent::Parts(vec![
            ContentPart {
                part_type: "text".to_string(),
                text: Some("part1".to_string()),
            },
            ContentPart {
                part_type: "text".to_string(),
                text: Some("part2".to_string()),
            },
        ]);
        assert_eq!(content.as_text(), "part1\npart2");
        assert_eq!(content.into_text(), "part1\npart2");
    }

    #[test]
    fn test_message_content_parts_skips_none_text() {
        let content = MessageContent::Parts(vec![
            ContentPart {
                part_type: "image_url".to_string(),
                text: None,
            },
            ContentPart {
                part_type: "text".to_string(),
                text: Some("only".to_string()),
            },
        ]);
        assert_eq!(content.as_text(), "only");
        assert!(content.has_unsupported_media());
    }

    #[test]
    fn test_message_content_parts_empty_joins_empty() {
        let content = MessageContent::Parts(vec![]);
        assert_eq!(content.as_text(), "");
        assert_eq!(content.into_text(), "");
    }

    #[test]
    fn test_message_content_deserializes_string_and_parts() {
        // String form
        let json = r#"{"role":"user","content":"hi"}"#;
        let msg: OAIMessage = serde_json::from_str(json).unwrap();
        assert_eq!(msg.content_text(), "hi");

        // Parts array form (OpenAI multi-modal shape)
        let json =
            r#"{"role":"user","content":[{"type":"text","text":"a"},{"type":"text","text":"b"}]}"#;
        let msg: OAIMessage = serde_json::from_str(json).unwrap();
        assert_eq!(msg.content_text(), "a\nb");
    }
}
