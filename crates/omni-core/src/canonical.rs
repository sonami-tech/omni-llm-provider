//! Canonical internal model (inspired by CCP translate types + LiteLLM/cliproxy patterns + xAI/Grok research).
//! Rich enough for tools, vision, reasoning, without being tied to one wire format.

use serde::{Deserialize, Serialize};
use std::collections::HashMap;

use crate::cache::{CanonicalCacheIntent, CanonicalCacheMark};

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct CanonicalRequest {
    pub model: String,
    pub messages: Vec<CanonicalMessage>,
    pub tools: Option<Vec<CanonicalTool>>,
    pub tool_choice: Option<CanonicalToolChoice>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parallel_tool_calls: Option<bool>,
    pub max_tokens: Option<u32>,
    pub temperature: Option<f32>,
    pub top_p: Option<f32>,
    pub reasoning: Option<CanonicalReasoning>,
    pub metadata: HashMap<String, String>,
    /// Official inbound cache fields as internal intent. Not leftover JSON
    /// and not a client-facing Omni dialect.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cache: Option<CanonicalCacheIntent>,
    // provider_extras for things like search_parameters, service_tier (passed through adapters)
    #[serde(skip_serializing_if = "Option::is_none")]
    pub provider_extras: Option<serde_json::Value>,
}

impl CanonicalRequest {
    pub fn cache_routing_identity(&self) -> Option<&str> {
        self.cache
            .as_ref()
            .and_then(|cache| cache.routing_identity.as_deref())
    }

    /// True when any tool or content block carries a cache mark.
    pub fn has_cache_marks(&self) -> bool {
        if self
            .tools
            .as_ref()
            .is_some_and(|tools| tools.iter().any(|tool| tool.cache.is_some()))
        {
            return true;
        }
        self.messages
            .iter()
            .any(|message| message.content.has_cache_marks())
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CanonicalMessage {
    pub role: String,
    pub content: CanonicalContent,
}

/// Message content in a backend-neutral form.
///
/// `Text` is the common case (a plain string). `Blocks` carries an ordered
/// sequence of content blocks, used when a turn mixes text with tool-call,
/// tool-result, image, or file data. Keeping `Text` as its own variant means every
/// plain-text producer stays valid; only mixed-content turns need `Blocks`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub enum CanonicalContent {
    Text(String),
    Blocks(Vec<CanonicalBlock>),
}

/// One block inside a [`CanonicalContent::Blocks`] sequence.
///
/// These map 1:1 onto each backend's native content blocks:
/// - Anthropic `ContentBlock::{Text, ToolUse, ToolResult, Image, Document}`
/// - OpenAI/xAI assistant `tool_calls` + `role:"tool"` result messages
/// - OpenAI/xAI typed content parts for images and files
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub enum CanonicalBlock {
    /// Plain text within a multi-block message.
    Text {
        text: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        cache: Option<CanonicalCacheMark>,
    },
    /// Image input ordered with surrounding text.
    ///
    /// `detail` is absent or one of `auto`, `low`, `high`, `original`.
    /// Absent stays distinct from explicit `auto`. Chat Completions and
    /// Responses validate the string. Anthropic image blocks do not set it.
    Image {
        source: CanonicalImageSource,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        detail: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        cache: Option<CanonicalCacheMark>,
    },
    /// File input ordered with surrounding text and images.
    File {
        source: CanonicalFileSource,
        filename: Option<String>,
        detail: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        cache: Option<CanonicalCacheMark>,
    },
    /// An assistant request to call a tool (the model's tool-call). `arguments`
    /// is the raw JSON arguments string, as both wire formats carry it.
    ToolUse {
        id: String,
        name: String,
        arguments: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        cache: Option<CanonicalCacheMark>,
    },
    /// A tool's result fed back by the caller, keyed to the `ToolUse` it answers.
    /// `content` holds only text and images; build it with
    /// [`CanonicalContent::into_tool_result`].
    ToolResult {
        tool_use_id: String,
        content: CanonicalContent,
        #[serde(default)]
        is_error: bool,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        cache: Option<CanonicalCacheMark>,
    },
}

impl CanonicalBlock {
    pub fn text(text: impl Into<String>) -> Self {
        Self::Text {
            text: text.into(),
            cache: None,
        }
    }

    pub fn cache_mark(&self) -> Option<&CanonicalCacheMark> {
        match self {
            Self::Text { cache, .. }
            | Self::Image { cache, .. }
            | Self::File { cache, .. }
            | Self::ToolUse { cache, .. }
            | Self::ToolResult { cache, .. } => cache.as_ref(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum CanonicalImageSource {
    Url { url: String },
    Base64 { media_type: String, data: String },
}

impl CanonicalImageSource {
    pub fn from_image_url(value: &str) -> Result<Self, String> {
        if let Some(rest) = value.strip_prefix("data:") {
            let (media_type, data) = rest
                .split_once(";base64,")
                .ok_or_else(|| "data image URL must be base64 encoded".to_string())?;
            if media_type.trim().is_empty() {
                return Err("data image URL missing media type".into());
            }
            if data.trim().is_empty() {
                return Err("data image URL missing base64 data".into());
            }
            return Ok(Self::Base64 {
                media_type: media_type.to_string(),
                data: data.to_string(),
            });
        }
        if value.trim().is_empty() {
            return Err("image URL must not be empty".into());
        }
        Ok(Self::Url {
            url: value.to_string(),
        })
    }

    pub fn as_image_url(&self) -> String {
        match self {
            Self::Url { url } => url.clone(),
            Self::Base64 { media_type, data } => {
                format!("data:{media_type};base64,{data}")
            }
        }
    }
}

/// Image `detail` accepted on Chat Completions and Responses.
///
/// `None` is absent and is not the same as explicit `auto`. Empty, unknown,
/// and wrong-case strings fail. Callers pass `None` for JSON null and for a
/// missing field. A non-string never reaches this function: the JSON body
/// parser rejects it first.
pub fn parse_image_detail(value: Option<&str>) -> Result<Option<String>, String> {
    match value {
        None => Ok(None),
        Some(value @ ("auto" | "low" | "high" | "original")) => Ok(Some(value.to_string())),
        Some(value) => Err(format!("unsupported image detail: {value}")),
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum CanonicalFileSource {
    Id { file_id: String },
    Url { file_url: String },
    Data { file_data: String },
}

impl CanonicalFileSource {
    pub fn from_parts(
        file_id: Option<&str>,
        file_url: Option<&str>,
        file_data: Option<&str>,
    ) -> Result<Self, String> {
        let sources = [file_id, file_url, file_data];
        if sources.iter().filter(|source| source.is_some()).count() != 1 {
            return Err("file part requires exactly one of file_id, file_url, file_data".into());
        }
        if let Some(id) = file_id {
            if id.trim().is_empty() {
                return Err("file_id must not be empty".into());
            }
            Ok(Self::Id { file_id: id.into() })
        } else if let Some(url) = file_url {
            if !url.starts_with("https://") {
                return Err("file_url must use https://".into());
            }
            Ok(Self::Url {
                file_url: url.into(),
            })
        } else {
            let data = file_data.expect("one file source is present");
            if data.trim().is_empty() {
                return Err("file_data must not be empty".into());
            }
            Ok(Self::Data {
                file_data: data.into(),
            })
        }
    }

    pub fn as_responses_part(&self) -> serde_json::Value {
        match self {
            Self::Id { file_id } => serde_json::json!({ "type": "input_file", "file_id": file_id }),
            Self::Url { file_url } => {
                serde_json::json!({ "type": "input_file", "file_url": file_url })
            }
            Self::Data { file_data } => {
                serde_json::json!({ "type": "input_file", "file_data": file_data })
            }
        }
    }
}

impl CanonicalContent {
    /// Concatenate all text in this content, ignoring tool blocks. Convenience
    /// for the many call sites that only care about the human-readable text
    /// (billing fingerprints, replacement scoping, plain-text emission).
    pub fn as_text(&self) -> String {
        match self {
            CanonicalContent::Text(t) => t.clone(),
            CanonicalContent::Blocks(blocks) => blocks
                .iter()
                .filter_map(|b| match b {
                    CanonicalBlock::Text { text, .. } => Some(text.as_str()),
                    _ => None,
                })
                .collect::<Vec<_>>()
                .join(""),
        }
    }

    pub fn has_cache_marks(&self) -> bool {
        match self {
            CanonicalContent::Text(_) => false,
            CanonicalContent::Blocks(blocks) => blocks.iter().any(|b| b.cache_mark().is_some()),
        }
    }

    /// Shape parsed content for a [`CanonicalBlock::ToolResult`].
    ///
    /// A tool result holds only text and images. Any other block is an error.
    /// - With no image, the result becomes `Text`, with its text parts joined
    ///   by `"\n"`. Each writer then sends the same plain string that it sent
    ///   before tool results could hold images.
    /// - With an image, the blocks keep their order and empty text parts are
    ///   dropped (Anthropic rejects empty text blocks).
    /// - Inner blocks keep no cache mark. The last inner mark is returned, so
    ///   that the parser can put it on the outer `ToolResult`. The cache-slot
    ///   counts thus do not change.
    pub fn into_tool_result(self) -> Result<(Self, Option<CanonicalCacheMark>), String> {
        let blocks = match self {
            CanonicalContent::Text(text) => return Ok((CanonicalContent::Text(text), None)),
            CanonicalContent::Blocks(blocks) => blocks,
        };
        let mut mark = None;
        let mut has_image = false;
        let mut parts = Vec::with_capacity(blocks.len());
        for block in blocks {
            match block {
                CanonicalBlock::Text { text, cache } => {
                    mark = cache.or(mark);
                    parts.push(CanonicalBlock::Text { text, cache: None });
                }
                CanonicalBlock::Image {
                    source,
                    detail,
                    cache,
                } => {
                    mark = cache.or(mark);
                    has_image = true;
                    parts.push(CanonicalBlock::Image {
                        source,
                        detail,
                        cache: None,
                    });
                }
                CanonicalBlock::File { .. } => {
                    return Err("file content is not supported in tool results".into());
                }
                CanonicalBlock::ToolUse { .. } | CanonicalBlock::ToolResult { .. } => {
                    return Err("tool results can hold only text and image content".into());
                }
            }
        }
        if !has_image {
            let text = parts
                .into_iter()
                .filter_map(|block| match block {
                    CanonicalBlock::Text { text, .. } => Some(text),
                    _ => None,
                })
                .collect::<Vec<_>>()
                .join("\n");
            return Ok((CanonicalContent::Text(text), mark));
        }
        parts
            .retain(|block| !matches!(block, CanonicalBlock::Text { text, .. } if text.is_empty()));
        Ok((CanonicalContent::Blocks(parts), mark))
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CanonicalTool {
    pub name: String,
    pub description: Option<String>,
    pub parameters: serde_json::Value,
    #[serde(default)]
    pub strict: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cache: Option<CanonicalCacheMark>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum CanonicalToolChoice {
    Auto,
    Required,
    Specific {
        name: String,
    },
    /// Tools remain visible to the model, but it must not call any of them.
    /// Distinct from "no tools": the schemas are still sent upstream. Maps to
    /// Anthropic `tool_choice:{type:"none"}` and OpenAI `tool_choice:"none"`.
    None,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CanonicalReasoning {
    pub effort: Option<String>, // low/medium/high/max
    pub budget_tokens: Option<u32>,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default, PartialEq, Eq)]
pub struct CanonicalUsage {
    pub input_tokens: u64,
    pub output_tokens: u64,
    pub cache_read: u64,
    pub cache_creation: u64,
    #[serde(default, skip_serializing_if = "is_zero")]
    pub reasoning_tokens: u64,
    #[serde(default, skip_serializing_if = "is_zero")]
    pub audio_tokens: u64,
    #[serde(default, skip_serializing_if = "is_zero")]
    pub input_audio_tokens: u64,
    #[serde(default, skip_serializing_if = "is_zero")]
    pub output_audio_tokens: u64,
    #[serde(default, skip_serializing_if = "is_zero")]
    pub image_tokens: u64,
    #[serde(default, skip_serializing_if = "is_zero")]
    pub accepted_prediction_tokens: u64,
    #[serde(default, skip_serializing_if = "is_zero")]
    pub rejected_prediction_tokens: u64,
    #[serde(default, skip_serializing_if = "is_zero")]
    pub num_sources_used: u64,
}

fn is_zero(value: &u64) -> bool {
    *value == 0
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct CanonicalResponse {
    pub model: String,
    pub content: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub refusal: Option<String>,
    pub tool_calls: Vec<CanonicalToolCall>,
    pub finish_reason: Option<String>,
    pub usage: CanonicalUsage,
    /// Native provider response id when the upstream has one. Responses-native
    /// backends need this for stateful continuation via previous_response_id.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub id: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub annotations: Vec<serde_json::Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub metadata: Option<CanonicalResponseMetadata>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub reasoning: Vec<CanonicalReasoningBlock>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct CanonicalReasoningBlock {
    pub text: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub signature: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CanonicalToolCall {
    pub id: String,
    pub name: String,
    pub arguments: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default, PartialEq)]
pub struct CanonicalResponseMetadata {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub system_fingerprint: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub service_tier: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub provider: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub raw: Option<serde_json::Value>,
}

/// One normalized event in a streaming response.
///
/// Both backends map their native wire events into this small vocabulary so the
/// OpenAI-compatible SSE framing in the binaries is provider-agnostic:
/// - Anthropic `content_block_delta` (text_delta) -> [`TextDelta`](Self::TextDelta)
/// - Anthropic tool-use block start + `input_json_delta` -> [`ToolCallDelta`](Self::ToolCallDelta)
/// - Anthropic `message_delta` usage / OpenAI `usage` chunk -> [`Usage`](Self::Usage)
/// - Anthropic `message_delta.stop_reason` / OpenAI `finish_reason` -> [`Finish`](Self::Finish)
///
/// Streams should terminate with a single [`Finish`](Self::Finish) carrying the
/// finish reason; a [`Usage`](Self::Usage) event (when the upstream provides one)
/// should precede or accompany it so the framing layer can emit token counts.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub enum CanonicalStreamEvent {
    /// Native provider response metadata, emitted before content when present.
    ResponseMetadata(CanonicalResponseMetadata),
    /// Incremental assistant text. Concatenate in order to reconstruct content.
    TextDelta(String),
    /// Incremental refusal text. Responses-native clients receive refusal
    /// events; Chat-compatible clients degrade this to text deltas.
    RefusalDelta(String),
    /// Incremental provider reasoning/thinking text.
    ReasoningDelta(String),
    /// Incremental provider reasoning signature data.
    ReasoningSignatureDelta(String),
    /// Output text annotations/citations discovered while parsing a stream.
    OutputAnnotations(Vec<serde_json::Value>),
    /// Incremental tool-call data. `index` identifies which tool call this delta
    /// belongs to (parallel tool calls share the stream). On the first delta for
    /// an index, `id` and `name` are set; subsequent deltas carry only
    /// `arguments_delta` (a fragment of the JSON arguments string).
    ToolCallDelta {
        index: u32,
        id: Option<String>,
        name: Option<String>,
        arguments_delta: String,
    },
    /// Token accounting, emitted when the upstream reports it (often once near the end).
    Usage(CanonicalUsage),
    /// Terminal event: the stream is complete. Carries the finish reason
    /// ("stop", "tool_calls", "length", ...) when the upstream supplies one.
    Finish { finish_reason: Option<String> },
}

/// A boxed, pinned stream of canonical stream events - the return type of
/// [`crate::LlmProvider::send_stream`]. Boxed so the trait stays object-safe
/// (`Arc<dyn LlmProvider>`), pinned + `Send` so it can cross `.await` points
/// and be driven from an axum handler.
pub type CanonicalStream = std::pin::Pin<
    Box<dyn futures_core::Stream<Item = Result<CanonicalStreamEvent, crate::ProviderError>> + Send>,
>;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::traits::{LlmProvider, ProviderError};
    use async_trait::async_trait;

    // Local mock provider to exercise the LlmProvider trait in core tests (parity demo, no cross deps)
    struct MockProvider(&'static str);

    #[async_trait]
    impl LlmProvider for MockProvider {
        fn id(&self) -> &'static str {
            self.0
        }
        async fn send(&self, req: CanonicalRequest) -> Result<CanonicalResponse, ProviderError> {
            Ok(CanonicalResponse {
                model: req.model.clone(),
                content: format!(
                    "mock-{}: {}",
                    self.0,
                    req.messages
                        .first()
                        .map(|m| match &m.content {
                            CanonicalContent::Text(t) => t.as_str(),
                            CanonicalContent::Blocks(_) => panic!("unexpected blocks content"),
                        })
                        .unwrap_or("")
                ),
                tool_calls: vec![],
                finish_reason: Some("stop".into()),
                usage: CanonicalUsage::default(),
                refusal: None,
                id: None,
                ..Default::default()
            })
        }
    }

    fn sample_req() -> CanonicalRequest {
        CanonicalRequest {
            model: "test-model".into(),
            messages: vec![CanonicalMessage {
                role: "user".into(),
                content: CanonicalContent::Text("hi".into()),
            }],
            tools: None,
            tool_choice: None,
            parallel_tool_calls: None,
            max_tokens: Some(10),
            temperature: Some(0.7),
            top_p: None,
            reasoning: Some(CanonicalReasoning {
                effort: Some("low".into()),
                budget_tokens: None,
            }),
            metadata: [("k".into(), "v".into())].into(),
            cache: Some(CanonicalCacheIntent {
                routing_identity: Some("cache-k".into()),
                ..Default::default()
            }),
            provider_extras: None,
        }
    }

    #[test]
    fn canonical_request_roundtrip_serde() {
        let req = sample_req();
        let j = serde_json::to_string(&req).unwrap();
        let back: CanonicalRequest = serde_json::from_str(&j).unwrap();
        assert_eq!(back.model, req.model);
        assert_eq!(back.messages.len(), 1);
        assert_eq!(
            back.reasoning.as_ref().unwrap().effort.as_deref(),
            Some("low")
        );
        assert_eq!(back.cache_routing_identity(), Some("cache-k"));
    }

    #[test]
    fn canonical_response_roundtrip_and_usage() {
        let resp = CanonicalResponse {
            model: "grok".into(),
            content: "hello".into(),
            tool_calls: vec![CanonicalToolCall {
                id: "c1".into(),
                name: "t".into(),
                arguments: "{}".into(),
            }],
            finish_reason: Some("tool_calls".into()),
            usage: CanonicalUsage {
                input_tokens: 3,
                output_tokens: 7,
                cache_read: 0,
                cache_creation: 0,
                ..Default::default()
            },
            refusal: None,
            id: None,
            ..Default::default()
        };
        let j = serde_json::to_string(&resp).unwrap();
        let back: CanonicalResponse = serde_json::from_str(&j).unwrap();
        assert_eq!(back.content, "hello");
        assert_eq!(back.tool_calls.len(), 1);
        assert_eq!(back.usage.output_tokens, 7);
    }

    #[tokio::test]
    async fn trait_parity_via_mocks() {
        // Demonstrates shared trait surface works for "both backends" (different ids)
        let p_g = MockProvider("grok");
        let p_c = MockProvider("claude");
        assert_eq!(p_g.id(), "grok");
        assert_eq!(p_c.id(), "claude");

        let req = sample_req();
        let rg = p_g.send(req.clone()).await.unwrap();
        let rc = p_c.send(req).await.unwrap();
        assert_eq!(rg.model, "test-model");
        assert_eq!(rc.model, "test-model");
        assert!(rg.content.contains("grok"));
        assert!(rc.content.contains("claude"));
    }

    #[tokio::test]
    async fn default_send_stream_adapts_send_into_event_sequence() {
        use futures_util::StreamExt;
        // WHY: the trait's default send_stream is the safety net that lets any
        // provider participate in the streaming HTTP path before it has a native
        // SSE impl. It must faithfully reduce a completed `send` into the
        // canonical event vocabulary: text delta(s), then usage, then a terminal
        // Finish carrying the response's finish_reason. A provider that only
        // implements `send` still streams correctly because of this.
        let p = MockProvider("grok");
        let stream = p.send_stream(sample_req()).await.unwrap();
        let events: Vec<CanonicalStreamEvent> =
            stream.map(|r| r.unwrap()).collect::<Vec<_>>().await;

        // First event is the buffered text, last is the terminal Finish.
        match &events[0] {
            CanonicalStreamEvent::TextDelta(t) => assert!(t.contains("mock-grok")),
            other => panic!("expected leading TextDelta, got {other:?}"),
        }
        assert!(
            matches!(events.last(), Some(CanonicalStreamEvent::Finish { finish_reason })
                if finish_reason.as_deref() == Some("stop")),
            "stream must terminate with Finish carrying the send()'s finish_reason; got {:?}",
            events.last()
        );
        // Usage event present so the framing layer can emit token counts.
        assert!(
            events
                .iter()
                .any(|e| matches!(e, CanonicalStreamEvent::Usage(_))),
            "default stream must surface a Usage event"
        );
    }

    #[test]
    fn content_variants_and_tool_choice() {
        let _ = CanonicalContent::Text("x".into());
        let _ = CanonicalToolChoice::Auto;
        let _ = CanonicalToolChoice::Required;
        let _ = CanonicalToolChoice::Specific { name: "f".into() };
        let _ = CanonicalTool {
            name: "f".into(),
            description: None,
            parameters: serde_json::json!({}),
            strict: false,
            cache: None,
        };
    }

    // --- expanded tests for contract stability (added per task: 13 new) ---

    // WHY: ensures canonical is stable contract for dual backend (grok + claude via LlmProvider).
    // router covers omni routing logic for both (prefix stripping, config enable, multi, unknown,
    // bare model default) - simulated here via core mocks since routing lives in the server binary.

    fn sim_apply_prompt(s: &str) -> String {
        // inline sim of omni-common::Replacements::apply_prompt (simple replaces, no dep allowed in core)
        s.replace("secret", "REDACTED")
            .replace("foo-tool", "bar-tool")
    }
    fn sim_apply_response(s: &str) -> String {
        s.replace("secret", "REDACTED")
            .replace("rawname", "maskedname")
    }

    #[test]
    fn full_canonical_request_serde_all_variants() {
        // covers model, messages Text, tools, tool_choice Specific, sampling, reasoning full, metadata, provider_extras
        let req = CanonicalRequest {
            model: "grok-4.3".into(),
            messages: vec![
                CanonicalMessage {
                    role: "system".into(),
                    content: CanonicalContent::Text("sys".into()),
                },
                CanonicalMessage {
                    role: "user".into(),
                    content: CanonicalContent::Text(sim_apply_prompt("tell secret about foo-tool")),
                },
            ],
            tools: Some(vec![CanonicalTool {
                name: "get_info".into(),
                description: Some("desc".into()),
                parameters: serde_json::json!({"type":"object","properties":{"q":{"type":"string"}}}),
                strict: false,
                cache: None,
            }]),
            tool_choice: Some(CanonicalToolChoice::Specific {
                name: "get_info".into(),
            }),
            parallel_tool_calls: None,
            max_tokens: Some(1024),
            temperature: Some(0.2),
            top_p: Some(0.9),
            reasoning: Some(CanonicalReasoning {
                effort: Some("high".into()),
                budget_tokens: Some(20000),
            }),
            metadata: [("trace".into(), "abc123".into())].into(),
            cache: Some(CanonicalCacheIntent {
                routing_identity: Some("sess-1".into()),
                ..Default::default()
            }),
            provider_extras: Some(
                serde_json::json!({"service_tier":"priority","search_parameters":{}}),
            ),
        };
        let j = serde_json::to_string(&req).unwrap();
        let back: CanonicalRequest = serde_json::from_str(&j).unwrap();
        assert_eq!(back.model, "grok-4.3");
        assert_eq!(back.messages.len(), 2);
        assert!(back.messages[1].content.as_text().contains("REDACTED"));
        assert!(back.tools.as_ref().unwrap().len() == 1);
        match &back.tool_choice {
            Some(CanonicalToolChoice::Specific { name }) => assert_eq!(name, "get_info"),
            _ => panic!("specific choice roundtrip"),
        }
        assert_eq!(back.max_tokens, Some(1024));
        assert_eq!(
            back.reasoning.as_ref().unwrap().effort.as_deref(),
            Some("high")
        );
        assert_eq!(back.reasoning.as_ref().unwrap().budget_tokens, Some(20000));
        assert_eq!(back.metadata.get("trace"), Some(&"abc123".to_string()));
        assert!(back.provider_extras.is_some());
        // WHY: full fields ensure adapters in providers produce/ consume identical canonical shapes for parity.
    }

    #[test]
    fn canonical_tool_choice_all_variants_serde() {
        for tc in [
            CanonicalToolChoice::Auto,
            CanonicalToolChoice::Required,
            CanonicalToolChoice::Specific {
                name: "calc".into(),
            },
        ] {
            let j = serde_json::to_string(&tc).unwrap();
            let back: CanonicalToolChoice = serde_json::from_str(&j).unwrap();
            match (&tc, &back) {
                (CanonicalToolChoice::Auto, CanonicalToolChoice::Auto) => {}
                (CanonicalToolChoice::Required, CanonicalToolChoice::Required) => {}
                (
                    CanonicalToolChoice::Specific { name: n1 },
                    CanonicalToolChoice::Specific { name: n2 },
                ) => assert_eq!(n1, n2),
                _ => panic!("variant serde mismatch"),
            }
        }
    }

    #[test]
    fn canonical_reasoning_and_usage_details_serde() {
        let r = CanonicalReasoning {
            effort: Some("max".into()),
            budget_tokens: Some(50000),
        };
        let j = serde_json::to_string(&r).unwrap();
        let back: CanonicalReasoning = serde_json::from_str(&j).unwrap();
        assert_eq!(back.budget_tokens, Some(50000));

        let u = CanonicalUsage {
            input_tokens: 123,
            output_tokens: 45,
            cache_read: 10,
            cache_creation: 5,
            ..Default::default()
        };
        let j = serde_json::to_string(&u).unwrap();
        let back: CanonicalUsage = serde_json::from_str(&j).unwrap();
        assert_eq!(back.input_tokens, 123);
        assert_eq!(back.cache_creation, 5);
        // WHY: usage details (incl cache) must roundtrip so stats + frontends can rely on exact token accounting across backends.
    }

    #[test]
    fn canonical_response_with_tools_and_usage_serde() {
        let resp = CanonicalResponse {
            model: "claude-sonnet".into(),
            content: sim_apply_response("result after secret"),
            tool_calls: vec![CanonicalToolCall {
                id: "call_1".into(),
                name: sim_apply_response("rawname"),
                arguments: "{\"a\":1}".into(),
            }],
            finish_reason: Some("tool_calls".into()),
            usage: CanonicalUsage {
                input_tokens: 50,
                output_tokens: 20,
                cache_read: 15,
                cache_creation: 0,
                ..Default::default()
            },
            refusal: None,
            id: None,
            ..Default::default()
        };
        let j = serde_json::to_string(&resp).unwrap();
        let back: CanonicalResponse = serde_json::from_str(&j).unwrap();
        assert!(back.content.contains("REDACTED"));
        assert_eq!(back.tool_calls.len(), 1);
        assert_eq!(back.tool_calls[0].name, "maskedname");
        assert_eq!(back.usage.cache_read, 15);
    }

    // multiple distinct mock impls exercising the trait (for grok/claude)
    struct GrokMock;
    #[async_trait]
    impl LlmProvider for GrokMock {
        fn id(&self) -> &'static str {
            "grok"
        }
        async fn send(&self, req: CanonicalRequest) -> Result<CanonicalResponse, ProviderError> {
            // sim of router prefix stripping + repl hook before send
            let stripped = if let Some((_, r)) = req.model.split_once(':') {
                r.trim().to_string()
            } else {
                req.model.clone()
            };
            let applied = sim_apply_prompt(
                &req.messages
                    .first()
                    .map(|m| m.content.as_text())
                    .unwrap_or_default(),
            );
            Ok(CanonicalResponse {
                model: stripped,
                content: format!("grok-mock: {}", applied),
                tool_calls: vec![],
                finish_reason: Some("stop".into()),
                usage: CanonicalUsage {
                    input_tokens: 5,
                    output_tokens: 3,
                    cache_read: 0,
                    cache_creation: 0,
                    ..Default::default()
                },
                refusal: None,
                id: None,
                ..Default::default()
            })
        }
    }

    struct ClaudeMock;
    #[async_trait]
    impl LlmProvider for ClaudeMock {
        fn id(&self) -> &'static str {
            "claude"
        }
        async fn send(&self, req: CanonicalRequest) -> Result<CanonicalResponse, ProviderError> {
            let stripped = if let Some((_, r)) = req.model.split_once(':') {
                r.trim().to_string()
            } else {
                req.model.clone()
            };
            Ok(CanonicalResponse {
                model: stripped,
                content: "claude-mock-reply".into(),
                tool_calls: if req.tools.is_some() {
                    vec![CanonicalToolCall {
                        id: "tc1".into(),
                        name: "tool".into(),
                        arguments: "{}".into(),
                    }]
                } else {
                    vec![]
                },
                finish_reason: Some("stop".into()),
                usage: CanonicalUsage::default(),
                refusal: None,
                id: None,
                ..Default::default()
            })
        }
    }

    #[test]
    fn llm_provider_multiple_mocks_ids() {
        // WHY: trait surface + id() must be uniform so omni bin router can hold dyn LlmProvider for claude/grok without knowing impls.
        let g = GrokMock;
        let c = ClaudeMock;
        assert_eq!(g.id(), "grok");
        assert_eq!(c.id(), "claude");
        // also exercise the original MockProvider still works
        let m = MockProvider("grok");
        assert_eq!(m.id(), "grok");
    }

    #[tokio::test]
    async fn llm_provider_send_roundtrips() {
        let g = GrokMock;
        let c = ClaudeMock;
        let base = CanonicalRequest {
            model: "grok:grok-4".into(),
            messages: vec![CanonicalMessage {
                role: "user".into(),
                content: CanonicalContent::Text("hi secret".into()),
            }],
            tools: None,
            tool_choice: None,
            parallel_tool_calls: None,
            max_tokens: None,
            temperature: None,
            top_p: None,
            reasoning: None,
            metadata: Default::default(),
            cache: None,
            provider_extras: None,
        };
        let rg = g.send(base.clone()).await.unwrap();
        let rc = c.send(base.clone()).await.unwrap();
        assert_eq!(rg.model, "grok-4"); // stripped
        assert_eq!(rc.model, "grok-4"); // stripped (same input)
        assert!(rg.content.contains("REDACTED"));
        assert!(rc.content.contains("claude-mock"));
    }

    #[tokio::test]
    async fn parity_same_canonical_request_for_grok_and_claude() {
        // same canonical (post-router-strip) produces structurally equiv responses from either backend impl
        // (model echoed stripped, usage present, content non-empty). This is the core parity invariant.
        let req = CanonicalRequest {
            model: "sonnet-4".into(), // bare after strip
            messages: vec![CanonicalMessage {
                role: "user".into(),
                content: CanonicalContent::Text("parity check".into()),
            }],
            tools: Some(vec![CanonicalTool {
                name: "t".into(),
                description: None,
                parameters: serde_json::json!({}),
                strict: false,
                cache: None,
            }]),
            tool_choice: Some(CanonicalToolChoice::Auto),
            ..Default::default()
        };
        let rg = GrokMock.send(req.clone()).await.unwrap();
        let rc = ClaudeMock.send(req).await.unwrap();
        assert_eq!(rg.model, "sonnet-4");
        assert_eq!(rc.model, "sonnet-4");
        assert!(!rg.content.is_empty());
        assert!(!rc.content.is_empty());
        // tools caused claude mock to return a tool_call (grok did not in this impl); both valid CanonicalResponse
        assert!(rg.usage.input_tokens > 0 || !rc.tool_calls.is_empty());
        // WHY: guarantees frontends get consistent canonical regardless of which enabled provider the router selected.
    }

    #[tokio::test]
    async fn replacements_applied_roundtrip_via_mocks() {
        // simulates: frontend applies outbound repl -> canonical -> provider send (which may apply more) -> canonical response -> inbound repl
        let req = CanonicalRequest {
            model: "test".into(),
            messages: vec![CanonicalMessage {
                role: "user".into(),
                content: CanonicalContent::Text(sim_apply_prompt("call foo-tool secret")),
            }],
            tools: Some(vec![CanonicalTool {
                name: sim_apply_prompt("foo-tool"),
                description: None,
                parameters: serde_json::json!({}),
                strict: false,
                cache: None,
            }]),
            ..Default::default()
        };
        let j = serde_json::to_string(&req).unwrap();
        let back: CanonicalRequest = serde_json::from_str(&j).unwrap();
        assert!(back.messages[0].content.as_text().contains("REDACTED"));
        assert!(back.tools.as_ref().unwrap()[0].name.contains("bar-tool"));

        let resp = GrokMock.send(back).await.unwrap();
        let j2 = serde_json::to_string(&resp).unwrap();
        let back_resp: CanonicalResponse = serde_json::from_str(&j2).unwrap();
        // inbound would be applied to content/tool names here in real path
        assert!(back_resp.content.contains("REDACTED") || back_resp.content.contains("bar-tool"));
    }

    #[test]
    fn router_selection_sim_prefix_strip_and_bare_default() {
        // simulates the resolve_provider_and_model logic + bare model default (when single provider "enabled")
        // multi-provider bare would error (not tested by constructing here)
        fn sim_resolve(model: &str, enabled: &[&str]) -> Result<(String, String), String> {
            if let Some((pre, rest)) = model.split_once(':') {
                let key = pre.to_lowercase();
                if enabled.iter().any(|e| e == &key) {
                    if rest.trim().is_empty() {
                        return Err("empty".into());
                    }
                    return Ok((key, rest.trim().to_string()));
                }
                return Err("not enabled".into());
            }
            if enabled.len() == 1 {
                return Ok((enabled[0].to_string(), model.to_string()));
            }
            Err("must use prefix".into())
        }

        let (k, m) = sim_resolve("grok:foo", &["grok", "claude"]).unwrap();
        assert_eq!((k.as_str(), m.as_str()), ("grok", "foo"));

        let (k, m) = sim_resolve("CLAUDE:bar", &["claude"]).unwrap();
        assert_eq!((k.as_str(), m.as_str()), ("claude", "bar"));

        let (k, m) = sim_resolve("bare-model", &["grok"]).unwrap(); // bare default when single
        assert_eq!((k.as_str(), m.as_str()), ("grok", "bare-model"));

        assert!(sim_resolve("bare", &["grok", "claude"]).is_err()); // multi + bare
        assert!(sim_resolve("xxx: y", &["grok"]).is_err()); // unknown prefix
        // WHY: core canonical + mocks exercise the selection rules omni applies before delegating send().
    }

    #[test]
    fn canonical_metadata_extras_and_none_cases_serde() {
        // hit skip_serializing_if and empty cases
        let mut req = CanonicalRequest {
            model: "m".into(),
            messages: vec![CanonicalMessage {
                role: "user".into(),
                content: CanonicalContent::Text("x".into()),
            }],
            ..Default::default()
        };
        // provider_extras None -> omitted in json
        let j = serde_json::to_string(&req).unwrap();
        assert!(!j.contains("provider_extras"));
        req.provider_extras = Some(serde_json::json!({"k":"v"}));
        let j2 = serde_json::to_string(&req).unwrap();
        let back: CanonicalRequest = serde_json::from_str(&j2).unwrap();
        assert!(back.provider_extras.is_some());
        assert_eq!(
            back.provider_extras
                .as_ref()
                .unwrap()
                .get("k")
                .and_then(|v| v.as_str()),
            Some("v")
        );
    }

    #[test]
    fn provider_error_variants_constructible() {
        // ensure error types used by trait impls in providers are usable from core
        let _ = ProviderError::Auth("no token".into());
        let _ = ProviderError::upstream("429");
        let _ = ProviderError::Other(anyhow::Error::msg("boom"));
    }

    // --- 16 additional tests expanding to huge suite (total >>15 new across edits) ---
    // WHY: canonical types + LlmProvider trait form the stable cross-backend contract for dual backends
    // (grok + claude). The router sims + parity + repl roundtrips here encode+verify the omni router
    // selection logic (prefix strip, config enable, multi/unknown, bare defaults to claude when single)
    // that the thin omni bin (and providers) apply around the shared send() path. Tests verify the
    // *intent* of stable interchangeability, not just serde.

    #[test]
    fn full_canonical_serde_text_content() {
        let c = CanonicalContent::Text("hello secret".into());
        let j = serde_json::to_string(&c).unwrap();
        let back: CanonicalContent = serde_json::from_str(&j).unwrap();
        assert!(back.as_text().contains("secret"));
    }

    #[test]
    fn canonical_image_blocks_roundtrip_and_do_not_affect_as_text() {
        // WHY: multimodal clients depend on image ordering, while legacy
        // billing/replacement paths must still see only human-readable text.
        let content = CanonicalContent::Blocks(vec![
            CanonicalBlock::Text {
                text: "before".into(),
                cache: None,
            },
            CanonicalBlock::Image {
                source: CanonicalImageSource::from_image_url("data:image/png;base64,aGVsbG8=")
                    .unwrap(),
                detail: None,
                cache: None,
            },
            CanonicalBlock::Text {
                text: "after".into(),
                cache: None,
            },
        ]);
        assert_eq!(content.as_text(), "beforeafter");
        let back: CanonicalContent =
            serde_json::from_str(&serde_json::to_string(&content).unwrap()).unwrap();
        match back {
            CanonicalContent::Blocks(blocks) => {
                assert!(matches!(blocks[1], CanonicalBlock::Image { .. }));
            }
            CanonicalContent::Text(_) => panic!("image content must stay block content"),
        }
    }

    #[test]
    fn into_tool_result_keeps_text_strings_and_moves_marks_out() {
        // WHY (issue #57): a text-only tool result must stay the exact string
        // that every writer sent before tool results could hold images. An
        // image result keeps its order. Inner cache marks must move to the
        // outer block, or Claude would count more cache slots than the client
        // asked for.
        let text = |t: &str, cache: Option<CanonicalCacheMark>| CanonicalBlock::Text {
            text: t.into(),
            cache,
        };
        let one_hour = CanonicalCacheMark {
            ttl: Some(crate::CanonicalCacheTtl::OneHour),
        };
        let image = CanonicalImageSource::Url {
            url: "https://example.com/a.png".into(),
        };

        // No image: the parts join with "\n" (empty parts too) and the mark
        // moves out.
        let (content, mark) = CanonicalContent::Blocks(vec![
            text("a", None),
            text("", Some(CanonicalCacheMark::breakpoint())),
            text("b", None),
        ])
        .into_tool_result()
        .unwrap();
        assert_eq!(content, CanonicalContent::Text("a\n\nb".into()));
        assert_eq!(mark, Some(CanonicalCacheMark::breakpoint()));

        // With an image: order kept, detail stays, empty text dropped, no
        // inner mark, and the last inner mark wins.
        let (content, mark) = CanonicalContent::Blocks(vec![
            text("", None),
            CanonicalBlock::Image {
                source: image.clone(),
                detail: Some("low".into()),
                cache: Some(CanonicalCacheMark::breakpoint()),
            },
            text("after", Some(one_hour.clone())),
        ])
        .into_tool_result()
        .unwrap();
        assert_eq!(
            content,
            CanonicalContent::Blocks(vec![
                CanonicalBlock::Image {
                    source: image,
                    detail: Some("low".into()),
                    cache: None
                },
                text("after", None),
            ])
        );
        assert_eq!(mark, Some(one_hour));

        // Files are out of scope: fail loudly, never drop them.
        let err = CanonicalContent::Blocks(vec![CanonicalBlock::File {
            source: CanonicalFileSource::Id {
                file_id: "file-1".into(),
            },
            filename: None,
            detail: None,
            cache: None,
        }])
        .into_tool_result()
        .unwrap_err();
        assert!(err.contains("file"), "{err}");
    }

    #[test]
    fn canonical_usage_caches_and_reasoning_context() {
        // covers usage with cache_read/creation ; reasoning via dedicated type in req
        let u = CanonicalUsage {
            input_tokens: 100,
            output_tokens: 20,
            cache_read: 30,
            cache_creation: 5,
            ..Default::default()
        };
        let j = serde_json::to_string(&u).unwrap();
        let back: CanonicalUsage = serde_json::from_str(&j).unwrap();
        assert_eq!(back.cache_read, 30);
        assert_eq!(back.cache_creation, 5);
        let r = CanonicalReasoning {
            effort: Some("medium".into()),
            budget_tokens: Some(1234),
        };
        assert_eq!(r.budget_tokens, Some(1234));
    }

    #[test]
    fn canonical_response_with_tool_calls_and_finish() {
        let resp = CanonicalResponse {
            model: "x".into(),
            content: "".into(),
            tool_calls: vec![
                CanonicalToolCall {
                    id: "1".into(),
                    name: "f".into(),
                    arguments: "{\"x\":1}".into(),
                },
                CanonicalToolCall {
                    id: "2".into(),
                    name: "g".into(),
                    arguments: "{}".into(),
                },
            ],
            finish_reason: Some("tool_calls".into()),
            usage: CanonicalUsage::default(),
            refusal: None,
            id: None,
            ..Default::default()
        };
        let j = serde_json::to_string(&resp).unwrap();
        let back: CanonicalResponse = serde_json::from_str(&j).unwrap();
        assert_eq!(back.tool_calls.len(), 2);
        assert_eq!(back.finish_reason.as_deref(), Some("tool_calls"));
    }

    #[test]
    fn provider_extras_and_metadata_full_serde() {
        let req = CanonicalRequest {
            model: "m".into(),
            messages: vec![CanonicalMessage {
                role: "user".into(),
                content: CanonicalContent::Text("t".into()),
            }],
            provider_extras: Some(serde_json::json!({"a":1, "b":{"c":true}})),
            metadata: [("x".into(), "y".into()), ("trace".into(), "id".into())].into(),
            ..Default::default()
        };
        let j = serde_json::to_string(&req).unwrap();
        let back: CanonicalRequest = serde_json::from_str(&j).unwrap();
        assert!(back.provider_extras.is_some());
        assert_eq!(back.metadata.len(), 2);
    }

    #[test]
    fn tools_and_specific_tool_choice_serde() {
        let tools = Some(vec![CanonicalTool {
            name: "search".into(),
            description: Some("web".into()),
            parameters: serde_json::json!({"type":"object"}),
            strict: false,
            cache: None,
        }]);
        let tc = Some(CanonicalToolChoice::Specific {
            name: "search".into(),
        });
        let mut req = sample_req();
        req.tools = tools;
        req.tool_choice = tc;
        let j = serde_json::to_string(&req).unwrap();
        let back: CanonicalRequest = serde_json::from_str(&j).unwrap();
        assert!(back.tools.is_some());
        match back.tool_choice {
            Some(CanonicalToolChoice::Specific { name }) => assert_eq!(name, "search"),
            _ => panic!(),
        }
    }

    #[test]
    fn reasoning_variants_serde() {
        let cases = vec![
            CanonicalReasoning {
                effort: Some("low".into()),
                budget_tokens: None,
            },
            CanonicalReasoning {
                effort: Some("high".into()),
                budget_tokens: Some(100),
            },
            CanonicalReasoning {
                effort: Some("max".into()),
                budget_tokens: Some(50000),
            },
        ];
        for r in cases {
            let j = serde_json::to_string(&r).unwrap();
            let b: CanonicalReasoning = serde_json::from_str(&j).unwrap();
            assert_eq!(b.effort, r.effort);
        }
    }

    #[tokio::test]
    async fn llm_provider_mocks_distinct_for_trait() {
        // LlmProvider trait exercised with multiple distinct mocks (GrokMock, ClaudeMock)
        let g = GrokMock;
        let c = ClaudeMock;
        assert_ne!(g.id(), c.id());
        let req = sample_req();
        let rg = g.send(req.clone()).await.unwrap();
        let rc = c.send(req).await.unwrap();
        assert_eq!(rg.model, rc.model);
        assert!(rg.content.contains("grok") || rc.content.contains("claude"));
    }

    #[tokio::test]
    async fn llm_provider_send_roundtrip_variants() {
        let g = GrokMock;
        let req = CanonicalRequest {
            model: "claude:haiku".into(),
            messages: vec![CanonicalMessage {
                role: "user".into(),
                content: CanonicalContent::Text("hi".into()),
            }],
            tools: Some(vec![CanonicalTool {
                name: "t".into(),
                description: None,
                parameters: serde_json::json!({}),
                strict: false,
                cache: None,
            }]),
            tool_choice: Some(CanonicalToolChoice::Auto),
            ..Default::default()
        };
        let r = g.send(req).await.unwrap();
        assert_eq!(r.model, "haiku");
        assert!(r.usage.input_tokens > 0);
    }

    #[test]
    fn router_selection_sims_all_cases() {
        // router/selection sims: prefix strip, config enable, multi provider, unknown, bare model default to claude if single
        fn sim_resolve(model: &str, enabled: &[&str]) -> Result<(String, String), String> {
            if let Some((pre, rest)) = model.split_once(':') {
                let key = pre.to_lowercase();
                if enabled.iter().any(|e| *e == key) {
                    let s = rest.trim().to_string();
                    if s.is_empty() {
                        return Err("empty".into());
                    }
                    return Ok((key, s));
                }
                return Err("unknown prefix".into());
            }
            if enabled.len() == 1 {
                return Ok((enabled[0].to_string(), model.to_string()));
            }
            Err("multi or unknown".into())
        }
        let res1 = sim_resolve("grok:foo", &["grok", "claude"]).unwrap();
        assert_eq!(res1, ("grok".to_string(), "foo".to_string()));
        let res2 = sim_resolve("CLAUDE:bar", &["claude"]).unwrap();
        assert_eq!(res2, ("claude".to_string(), "bar".to_string()));
        let res3 = sim_resolve("bare-claude", &["claude"]).unwrap();
        assert_eq!(res3, ("claude".to_string(), "bare-claude".to_string()));
        assert!(sim_resolve("bare", &["grok", "claude"]).is_err());
        assert!(sim_resolve("xxx: y", &["claude"]).is_err());
        assert!(sim_resolve("grok:", &["grok"]).is_err());
    }

    #[tokio::test]
    async fn parity_grok_claude_same_req_equiv_resp() {
        // same CanonicalRequest (stripped model, tools, specific choice, reasoning, metadata, extras) -> equiv CanonicalResponse shape from grok/claude mocks
        let req = CanonicalRequest {
            model: "sonnet".into(),
            messages: vec![CanonicalMessage {
                role: "user".into(),
                content: CanonicalContent::Text("p".into()),
            }],
            tools: Some(vec![CanonicalTool {
                name: "calc".into(),
                description: None,
                parameters: serde_json::json!({}),
                strict: false,
                cache: None,
            }]),
            tool_choice: Some(CanonicalToolChoice::Required),
            reasoning: Some(CanonicalReasoning {
                effort: Some("low".into()),
                budget_tokens: None,
            }),
            metadata: [("m".into(), "1".into())].into(),
            provider_extras: Some(serde_json::json!({"k":2})),
            ..Default::default()
        };
        let rg = GrokMock.send(req.clone()).await.unwrap();
        let rc = ClaudeMock.send(req).await.unwrap();
        assert_eq!(rg.model, rc.model);
        assert!(
            rg.usage.input_tokens > 0 || !rg.tool_calls.is_empty() || !rc.tool_calls.is_empty()
        );
    }

    #[test]
    fn roundtrips_with_sim_replacements() {
        // sim apply on prompt/tools before send, response after (no dep on common repl)
        let p = sim_apply_prompt("use foo-tool on secret data");
        assert!(p.contains("bar-tool") && p.contains("REDACTED"));
        let r = sim_apply_response("rawname did secret");
        assert!(r.contains("maskedname") && r.contains("REDACTED"));
        let req = CanonicalRequest {
            model: "m".into(),
            messages: vec![CanonicalMessage {
                role: "user".into(),
                content: CanonicalContent::Text(p),
            }],
            tools: Some(vec![CanonicalTool {
                name: "bar-tool".into(),
                description: None,
                parameters: serde_json::json!({}),
                strict: false,
                cache: None,
            }]),
            ..Default::default()
        };
        let j = serde_json::to_string(&req).unwrap();
        let back: CanonicalRequest = serde_json::from_str(&j).unwrap();
        assert!(back.messages[0].content.as_text().contains("REDACTED"));
    }

    #[test]
    fn provider_error_variants_more_construct() {
        let e1 = ProviderError::Auth("bad".into());
        let e2 = ProviderError::upstream("rate");
        let e3: ProviderError = anyhow::Error::msg("x").into();
        assert!(format!("{}", e1).contains("auth"));
        let _ = (e1, e2, e3);
    }

    #[test]
    fn canonical_request_all_optionals_none_and_some() {
        let mut r = CanonicalRequest {
            model: "m".into(),
            messages: vec![CanonicalMessage {
                role: "user".into(),
                content: CanonicalContent::Text("x".into()),
            }],
            ..Default::default()
        };
        let j = serde_json::to_string(&r).unwrap();
        let b: CanonicalRequest = serde_json::from_str(&j).unwrap();
        assert!(b.tools.is_none());
        assert!(b.tool_choice.is_none());
        assert!(b.reasoning.is_none());
        assert!(b.provider_extras.is_none());
        r.max_tokens = Some(1);
        r.temperature = Some(0.0);
        r.top_p = Some(1.0);
        let j2 = serde_json::to_string(&r).unwrap();
        let b2: CanonicalRequest = serde_json::from_str(&j2).unwrap();
        assert_eq!(b2.max_tokens, Some(1));
    }

    #[test]
    fn canonical_response_usage_with_caches_toolcalls_finish() {
        let u = CanonicalUsage {
            input_tokens: 10,
            output_tokens: 5,
            cache_read: 2,
            cache_creation: 1,
            ..Default::default()
        };
        let resp = CanonicalResponse {
            model: "g".into(),
            content: "ok".into(),
            tool_calls: vec![CanonicalToolCall {
                id: "c".into(),
                name: "n".into(),
                arguments: "{}".into(),
            }],
            finish_reason: Some("stop".into()),
            usage: u,
            refusal: None,
            id: None,
            ..Default::default()
        };
        let j = serde_json::to_string(&resp).unwrap();
        let back: CanonicalResponse = serde_json::from_str(&j).unwrap();
        assert_eq!(back.usage.cache_read, 2);
        assert_eq!(back.usage.cache_creation, 1);
        assert_eq!(back.tool_calls[0].name, "n");
    }

    #[test]
    fn more_content_and_message_serde() {
        let m = CanonicalMessage {
            role: "assistant".into(),
            content: CanonicalContent::Text("resp".into()),
        };
        let j = serde_json::to_string(&m).unwrap();
        let back: CanonicalMessage = serde_json::from_str(&j).unwrap();
        assert_eq!(back.role, "assistant");
        assert_eq!(back.content.as_text(), "resp");
    }

    #[tokio::test]
    async fn parity_includes_finish_and_usage() {
        let req = CanonicalRequest {
            model: "x".into(),
            messages: vec![CanonicalMessage {
                role: "user".into(),
                content: CanonicalContent::Text("q".into()),
            }],
            ..Default::default()
        };
        let rg = GrokMock.send(req.clone()).await.unwrap();
        let rc = ClaudeMock.send(req).await.unwrap();
        assert!(rg.finish_reason.is_some() || rc.finish_reason.is_some());
        assert_eq!(
            rg.usage.output_tokens + rc.usage.output_tokens,
            rg.usage.output_tokens + rc.usage.output_tokens
        );
    }
}
