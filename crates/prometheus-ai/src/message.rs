//! Provider-neutral conversation types.

use std::fmt;

use serde::{Deserialize, Serialize};
use serde_json::Value;

/// One turn of a conversation.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "role", rename_all = "snake_case")]
pub enum Message {
    /// Operator text and tool results.
    User {
        /// The blocks of the turn, in order.
        content: Vec<ContentBlock>,
    },
    /// A model reply, kept exactly as the provider sent it so it can be echoed back.
    Assistant {
        /// The blocks of the reply, in order.
        content: Vec<ContentBlock>,
    },
}

impl Message {
    /// A user turn holding one text block.
    #[must_use]
    pub fn user_text(text: impl Into<String>) -> Self {
        Self::User {
            content: vec![ContentBlock::Text { text: text.into() }],
        }
    }
}

/// One block of a message.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ContentBlock {
    /// Plain text.
    Text {
        /// The text.
        text: String,
    },
    /// An image the user sent, such as a screenshot.
    Image {
        /// Its type: `image/png`, `image/jpeg`, `image/gif` or `image/webp`.
        media_type: String,
        /// The image, base64-encoded.
        data: String,
    },
    /// Model reasoning. Its text may be a summary, or empty when the provider omits it.
    Thinking {
        /// The reasoning text.
        thinking: String,
        /// Anthropic's signature. Blocks without one came from another provider and are not
        /// sent to Anthropic.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        signature: Option<String>,
    },
    /// Encrypted reasoning, echoed back unchanged.
    RedactedThinking {
        /// The opaque payload.
        data: String,
    },
    /// A tool call.
    ToolUse {
        /// The provider's call id; the matching result refers to it.
        id: String,
        /// The tool name.
        name: String,
        /// The arguments. When `input_error` is set, this is the raw text the model produced.
        input: Value,
        /// Why the arguments are unusable (invalid JSON, or not an object). The tool must not
        /// run; answer with an error result that quotes the raw input.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        input_error: Option<String>,
    },
    /// The result of a tool call.
    ToolResult {
        /// The id of the call this answers.
        tool_use_id: String,
        /// The result text.
        content: String,
        /// Whether the call failed.
        #[serde(default)]
        is_error: bool,
    },
    /// A provider block this crate does not model, such as Anthropic's `fallback` marker.
    /// It is kept verbatim and echoed back to the provider that produced it.
    Opaque {
        /// The block as the provider sent it.
        value: Value,
    },
    /// Context from the harness itself, such as a reminder or a recalled fact. It is never the
    /// user speaking. Where the model accepts system messages mid-conversation, a note that
    /// ends a user turn is sent as one; elsewhere it is sent as text labeled by [`note_text`].
    Note {
        /// The part of the harness that wrote it, such as `intuition`; the model sees it.
        source: String,
        /// The note.
        text: String,
        /// Whether it concerns the next reply only. Where the provider supports it, the model
        /// stops seeing it after that reply; it stays in the history either way.
        #[serde(default, skip_serializing_if = "std::ops::Not::not")]
        turn: bool,
    },
}

impl ContentBlock {
    /// Whether this is a Responses API reasoning item, kept to be sent back to that API. No
    /// other provider takes it.
    #[must_use]
    pub fn is_reasoning_item(&self) -> bool {
        matches!(self, Self::Opaque { value } if value["type"] == "reasoning")
    }
}

/// A note as text, labeled so the model can tell it from the user's words.
#[must_use]
pub fn note_text(source: &str, text: &str) -> String {
    format!("<harness_note source=\"{source}\">\n{text}\n</harness_note>")
}

/// A tool the model may call.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ToolSpec {
    /// The name the model calls the tool by.
    pub name: String,
    /// What the tool does, as shown to the model.
    pub description: String,
    /// JSON Schema for the arguments.
    pub input_schema: Value,
}

/// One request for a model reply.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Request {
    /// The provider's model id, such as `claude-opus-5-5`.
    pub model: String,
    /// System prompt sections, in order. Keep them byte-stable across a session: they form the
    /// cached prompt prefix.
    pub system: Vec<String>,
    /// The conversation so far.
    pub messages: Vec<Message>,
    /// Tools the model may call.
    pub tools: Vec<ToolSpec>,
    /// Output token limit; `None` uses the provider default.
    pub max_tokens: Option<u32>,
    /// A limit to send when `max_tokens` is `None`, for providers that would otherwise send none
    /// and leave it to the server (OpenAI-compatible chat, Responses, Gemini). Anthropic, which
    /// always sends one, ignores it.
    pub default_max_tokens: Option<u32>,
}

impl Request {
    /// The output limit a provider that sends one when asked should send: `max_tokens`, else
    /// `default_max_tokens`.
    #[must_use]
    pub fn output_limit(&self) -> Option<u32> {
        self.max_tokens.or(self.default_max_tokens)
    }
}

/// Progress of a streamed reply, delivered as soon as the provider sends it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StreamEvent {
    /// The provider accepted the request. `model` serves the reply. It can repeat, and differs
    /// from the requested model after a server-side fallback.
    Started {
        /// The serving model.
        model: String,
    },
    /// A new block opened at `index`.
    BlockStarted {
        /// Position of the block in the reply.
        index: usize,
        /// What kind of block it is.
        kind: BlockKind,
    },
    /// Text appended to a text block.
    TextDelta {
        /// Position of the block.
        index: usize,
        /// The new text.
        text: String,
    },
    /// Reasoning appended to a thinking block.
    ThinkingDelta {
        /// Position of the block.
        index: usize,
        /// The new reasoning text.
        text: String,
    },
    /// A fragment of a tool call's JSON arguments.
    ToolInputDelta {
        /// Position of the block.
        index: usize,
        /// The new fragment.
        json: String,
    },
    /// A block is complete. Tool calls can be scheduled from here, before the reply ends.
    BlockFinished {
        /// Position of the block.
        index: usize,
        /// The finished block.
        block: ContentBlock,
    },
    /// What the response's headers said about plan or rate limits. It comes before any block,
    /// and again with a refused request's error.
    Quota(crate::quota::Quota),
    /// The request failed in a way worth retrying; the client waits `delay` and sends it again.
    Retrying {
        /// The retry about to be made, from 1.
        attempt: u32,
        /// The most retries there will be.
        of: u32,
        /// How long it waits first.
        delay: std::time::Duration,
        /// What went wrong, in a few words: `HTTP 429 rate_limit_error`.
        reason: String,
    },
    /// The model failed in a way another candidate can answer, and none had produced output yet:
    /// the request goes on to `to`.
    Failover {
        /// The model that failed.
        from: String,
        /// The model tried next.
        to: String,
        /// What went wrong, in a few words.
        reason: String,
    },
    /// An API key was refused (revoked, no quota, not allowed) and put aside; the request goes on
    /// with the next key when there is one.
    KeyRefused {
        /// Which key, from 0, in the order configured.
        key: usize,
        /// What went wrong, in a few words.
        reason: String,
    },
}

/// The kind of a streamed block.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BlockKind {
    /// Plain text.
    Text,
    /// Reasoning.
    Thinking,
    /// Encrypted reasoning.
    RedactedThinking,
    /// A tool call.
    ToolUse {
        /// The call id.
        id: String,
        /// The tool name.
        name: String,
    },
    /// A provider block this crate does not model.
    Opaque {
        /// The provider's block type.
        kind: String,
    },
}

impl StreamEvent {
    /// Whether it is about the request rather than the reply: limits and retries. Such events
    /// can come before a failure that is still safe to retry, so they never count as output.
    #[must_use]
    pub const fn is_meta(&self) -> bool {
        matches!(
            self,
            Self::Quota(_)
                | Self::Retrying { .. }
                | Self::Failover { .. }
                | Self::KeyRefused { .. }
        )
    }
}

/// A complete model reply.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Response {
    /// The configured provider that served it, when the caller knows: `claude`, `cheap`.
    pub provider: Option<String>,
    /// The provider's message id.
    pub id: Option<String>,
    /// The model that produced the reply.
    pub model: String,
    /// The reply blocks, in order.
    pub content: Vec<ContentBlock>,
    /// Why the reply ended.
    pub stop_reason: StopReason,
    /// Token counts.
    pub usage: Usage,
}

/// A tool call to run.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ToolCall {
    /// The call id; the result must refer to it.
    pub id: String,
    /// The tool name.
    pub name: String,
    /// The arguments, or the raw text when `input_error` is set.
    pub input: Value,
    /// Why the arguments are unusable; the tool must not run.
    pub input_error: Option<String>,
}

/// The position just after the last `fallback` block, or 0 when there is none.
///
/// Anthropic marks a mid-output model switch with a `fallback` block. The fallback model saw
/// only the text before it, so thinking and tool calls before that position belong to the
/// declined attempt: they are neither run nor sent back.
#[must_use]
pub fn fallback_boundary(content: &[ContentBlock]) -> usize {
    content
        .iter()
        .rposition(|block| {
            matches!(block, ContentBlock::Opaque { value }
                if value.get("type").and_then(Value::as_str) == Some("fallback"))
        })
        .map_or(0, |position| position + 1)
}

impl Response {
    /// The tool calls to run, in order, skipping any from a declined attempt before a fallback.
    #[must_use]
    pub fn tool_calls(&self) -> Vec<ToolCall> {
        self.content[fallback_boundary(&self.content)..]
            .iter()
            .filter_map(|block| match block {
                ContentBlock::ToolUse {
                    id,
                    name,
                    input,
                    input_error,
                } => Some(ToolCall {
                    id: id.clone(),
                    name: name.clone(),
                    input: input.clone(),
                    input_error: input_error.clone(),
                }),
                _ => None,
            })
            .collect()
    }

    /// The text blocks, joined.
    #[must_use]
    pub fn text(&self) -> String {
        self.content
            .iter()
            .filter_map(|block| match block {
                ContentBlock::Text { text } => Some(text.as_str()),
                _ => None,
            })
            .collect()
    }

    /// The reply as a conversation turn.
    #[must_use]
    pub fn into_message(self) -> Message {
        Message::Assistant {
            content: self.content,
        }
    }
}

/// Why a reply ended.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StopReason {
    /// The model finished.
    EndTurn,
    /// The model called tools and waits for their results.
    ToolUse,
    /// The output token limit cut the reply short.
    MaxTokens,
    /// A stop sequence matched.
    StopSequence,
    /// A server-side tool loop paused; resend to continue.
    PauseTurn,
    /// The conversation no longer fits the model's context window.
    ContextWindowExceeded,
    /// The model or a provider safety classifier declined. Any partial output is incomplete.
    Refusal(Refusal),
    /// A provider content filter stopped the reply.
    ContentFilter,
    /// A reason this crate does not know, as the provider named it.
    Other(String),
}

impl fmt::Display for StopReason {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::EndTurn => "end_turn",
            Self::ToolUse => "tool_use",
            Self::MaxTokens => "max_tokens",
            Self::StopSequence => "stop_sequence",
            Self::PauseTurn => "pause_turn",
            Self::ContextWindowExceeded => "context_window_exceeded",
            Self::Refusal(_) => "refusal",
            Self::ContentFilter => "content_filter",
            Self::Other(reason) => reason,
        })
    }
}

/// Details of a declined request, when the provider gives them.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Refusal {
    /// The policy category, such as `cyber`. Informational; it can be absent on any refusal.
    pub category: Option<String>,
    /// The provider's explanation.
    pub explanation: Option<String>,
}

/// Token counts for one reply.
///
/// `input` counts only uncached input; tokens read from or written to the prompt cache are
/// counted separately.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Usage {
    /// Uncached input tokens.
    pub input: u64,
    /// Output tokens, including reasoning.
    pub output: u64,
    /// Input tokens read from the prompt cache.
    pub cache_read: u64,
    /// Input tokens written to the prompt cache.
    pub cache_write: u64,
}
