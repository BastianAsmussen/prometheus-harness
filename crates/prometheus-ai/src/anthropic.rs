//! The Anthropic Messages API, over raw HTTP (there is no official Rust SDK).
//!
//! Requests follow the current API: `anthropic-version: 2026-10-21`, adaptive thinking with
//! `output_config.effort`, and no sampling parameters (that API version rejects them).
//!
//! **Prompt caching.** The last system section carries an explicit cache breakpoint, so tools
//! and system are always cached together. On the first-party API, top-level automatic caching
//! also covers the growing conversation. `usage.cache_read` shows whether it works.
//!
//! **Tool input.** Tools are declared with `eager_input_streaming`, so long arguments (file
//! bodies) stream instead of arriving after a silent pause. The API then no longer validates
//! them, so arguments are parsed strictly when the block completes; unusable input is reported in
//! [`ContentBlock::ToolUse::input_error`](crate::ContentBlock::ToolUse) and the tool must not run.
//!
//! **Harness notes.** On models that accept system messages mid-conversation, the notes that end
//! a user turn are sent as one `role: "system"` message right after it: the channel these models
//! treat as operator text, and one that leaves the cached prefix intact. A note for the next reply
//! only gets `clear_at: "next_user_message"`, so the model stops seeing it afterwards while the
//! transcript stays append-only. Anywhere else, and on other models, a note is labeled text.
//!
//! **Refusals.** A declined request ends with [`StopReason::Refusal`]; nothing here rewrites or
//! re-asks. On models that support it, the request opts into Anthropic's server-side fallback
//! (`fallbacks: "default"`), where the API itself re-runs a classifier-declined request on the
//! model it recommends for that category. The switch arrives as an opaque `fallback` block, and
//! [`Response::model`] names the model that served the reply. When the history is sent back,
//! thinking and `tool_use` blocks before the last `fallback` block are omitted, and the
//! `fallback` block stays in place, as the API requires.

use std::fmt;

use serde::Deserialize;
use serde_json::{Map, Value, json};
use sha2::{Digest, Sha256};

use crate::blocks::{Blocks, Partial};
use crate::http::{self, Decode, RetryPolicy};
use crate::message::fallback_boundary;
use crate::{
    ContentBlock, Error, Message, Refusal, Request, Response, StopReason, StreamEvent, Usage,
    note_text, sse,
};

/// The first-party API endpoint.
pub const API_URL: &str = "https://api.anthropic.com";
/// The default model.
pub const DEFAULT_MODEL: &str = "claude-opus-5-5";

const API_VERSION: &str = "2026-10-21";
const OAUTH_API_VERSION: &str = "2023-06-01";
const FALLBACK_BETA: &str = "server-side-fallback-2026-07-01";
const CLEAR_AT_BETA: &str = "mid-conversation-system-clear-at-2026-08-21";
/// Beta flags required by the Claude Code OAuth subscription endpoint.
pub const CLAUDE_CODE_OAUTH_BETAS: &[&str] = &[
    "claude-code-20250219",
    "oauth-2025-04-20",
    "interleaved-thinking-2025-05-14",
    "context-management-2025-06-27",
    "effort-2025-11-24",
    "compact-2026-01-12",
    "files-api-2025-04-14",
];
/// Required system block when authenticating with a Claude Code subscription token.
pub const CLAUDE_CODE_IDENTITY: &str = "You are Claude Code, Anthropic's official CLI for Claude.";
/// Salt the Claude Code billing fingerprint is hashed with. The API checks it.
const FINGERPRINT_SALT: &str = "59cf53e54c78";
/// Minimum Claude CLI version presented on subscription requests.
pub const CLAUDE_CLI_FLOOR_VERSION: &str = "2.1.283";
/// Streaming has no HTTP timeout to fear, so give the model room to finish.
const DEFAULT_MAX_TOKENS: u32 = 64_000;
/// Models that accept `fallbacks: "default"`.
const FALLBACK_MODELS: &[&str] = &[
    "claude-fable-5-2",
    "claude-fable-5-1",
    "claude-opus-5-5",
    "claude-opus-5",
    "claude-sonnet-5-5",
];

/// Models that accept `role: "system"` messages mid-conversation.
const SYSTEM_MESSAGE_MODELS: &[&str] = &[
    "claude-fable-5-2",
    "claude-fable-5-1",
    "claude-fable-5",
    "claude-mythos-5-2",
    "claude-mythos-5-1",
    "claude-mythos-5",
    "claude-opus-5-5",
    "claude-opus-5",
    "claude-opus-4-8",
    "claude-sonnet-5-5",
    "claude-haiku-5-5",
];

/// How much the model thinks before answering (`output_config.effort`), from the one
/// vocabulary every API is spelled in.
pub use crate::effort::Effort;

/// Whether the API returns reasoning text (`thinking.display`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ThinkingDisplay {
    /// A readable summary of the reasoning streams as it happens.
    Summarized,
    /// Thinking blocks arrive empty; the reply looks like a pause, then text.
    Omitted,
}

impl ThinkingDisplay {
    const fn as_str(self) -> &'static str {
        match self {
            Self::Summarized => "summarized",
            Self::Omitted => "omitted",
        }
    }
}

/// How to reach the API and which request features to use.
#[derive(Clone)]
#[expect(
    clippy::struct_excessive_bools,
    reason = "independent request features, each switched on per endpoint"
)]
pub struct Config {
    /// The API base URL, without `/v1`.
    pub base_url: String,
    /// The API key (`x-api-key`) or OAuth bearer token (`sk-ant-oat*`).
    pub api_key: String,
    /// Present the request as the Claude Code CLI (`Authorization: Bearer`, OAuth beta headers,
    /// the billing attribution block, and the Claude Code identity). Without the attribution
    /// block the subscription treats the call as outside Claude Code and the quota drains on
    /// the smaller pool. Automatically enabled for `sk-ant-oat*` tokens.
    pub claude_code_oauth: bool,
    /// Extra headers to attach to every request (such as Kimi or Copilot headers).
    pub extra_headers: Vec<(String, String)>,
    /// The effort level; `None` omits it (required for models without effort support).
    pub effort: Option<Effort>,
    /// Adaptive thinking display; `None` omits the `thinking` parameter.
    pub thinking: Option<ThinkingDisplay>,
    /// Opt into server-side fallback on models that support it.
    pub server_fallbacks: bool,
    /// Stream tool arguments as they are generated.
    pub eager_tool_input: bool,
    /// Top-level automatic prompt caching for the conversation tail.
    pub auto_cache: bool,
    /// Send harness notes as mid-conversation system messages on models that accept them.
    pub system_notes: bool,
    /// When to retry failed requests.
    pub retry: RetryPolicy,
    /// Whether the session has the fast tier on, which `/fast` changes between requests.
    pub fast: crate::speed::Switch,
}

impl Config {
    /// Defaults for an endpoint: the first-party API when `base_url` is `None`.
    ///
    /// Server-side fallback, eager tool input and automatic caching are on only for the
    /// first-party URL, since proxies and gateways may reject those fields.
    #[must_use]
    pub fn new(api_key: impl Into<String>, base_url: Option<String>) -> Self {
        let base_url = base_url.unwrap_or_else(|| API_URL.to_owned());
        let first_party = base_url.trim_end_matches('/') == API_URL;
        let api_key = api_key.into();
        let claude_code_oauth = api_key.starts_with("sk-ant-oat");
        Self {
            base_url,
            api_key,
            claude_code_oauth,
            extra_headers: Vec::new(),
            effort: Some(Effort::High),
            thinking: Some(ThinkingDisplay::Summarized),
            server_fallbacks: first_party && !claude_code_oauth,
            eager_tool_input: first_party && !claude_code_oauth,
            auto_cache: first_party && !claude_code_oauth,
            system_notes: first_party && !claude_code_oauth,
            retry: RetryPolicy::default(),
            fast: crate::speed::Switch::default(),
        }
    }
}

impl fmt::Debug for Config {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Config")
            .field("base_url", &self.base_url)
            .field("api_key", &"<redacted>")
            .field("claude_code_oauth", &self.claude_code_oauth)
            .field("effort", &self.effort)
            .field("thinking", &self.thinking)
            .field("server_fallbacks", &self.server_fallbacks)
            .field("eager_tool_input", &self.eager_tool_input)
            .field("auto_cache", &self.auto_cache)
            .field("system_notes", &self.system_notes)
            .field("retry", &self.retry)
            .finish_non_exhaustive()
    }
}

/// A Messages API client.
#[derive(Debug, Clone)]
pub struct Client {
    http: reqwest::Client,
    config: Config,
}

impl Client {
    /// At most `retries` retries after a failed attempt.
    pub(crate) const fn set_max_retries(&mut self, retries: u32) {
        self.config.retry.max_retries = retries;
    }

    /// A client for `config`, sharing `http`'s connection pool.
    #[must_use]
    pub const fn new(http: reqwest::Client, config: Config) -> Self {
        Self { http, config }
    }

    /// Streams one reply, reporting progress to `on_event` as it arrives.
    ///
    /// # Errors
    ///
    /// Returns the API, transport or protocol error that ended the request, after retrying
    /// retryable failures that happened before any output.
    pub async fn stream(
        &self,
        request: &Request,
        on_event: &mut (dyn FnMut(StreamEvent) + Send),
    ) -> Result<Response, Error> {
        let is_oauth =
            self.config.claude_code_oauth || self.config.api_key.starts_with("sk-ant-oat");
        let mut betas: Vec<&str> = if is_oauth {
            CLAUDE_CODE_OAUTH_BETAS.to_vec()
        } else {
            Vec::new()
        };
        if self.fallbacks(&request.model) && !betas.contains(&FALLBACK_BETA) {
            betas.push(FALLBACK_BETA);
        }
        if self.system_notes(&request.model)
            && has_turn_note(&request.messages)
            && !betas.contains(&CLEAR_AT_BETA)
        {
            betas.push(CLEAR_AT_BETA);
        }
        if crate::speed::wanted(
            self.config.fast.on(),
            crate::effort::Api::Anthropic,
            &request.model,
        ) && crate::speed::anthropic_beta_needed(&request.model)
            && !betas.contains(&crate::speed::ANTHROPIC_BETA)
        {
            betas.push(crate::speed::ANTHROPIC_BETA);
        }
        let betas = betas.join(",");
        let body = serde_json::to_vec(&self.body(request))
            .map_err(|error| Error::Encode(error.to_string()))?;
        let base = self.config.base_url.trim_end_matches('/');
        let path = if base.ends_with("/v1") {
            "messages"
        } else {
            "v1/messages"
        };
        let url = if is_oauth {
            format!("{base}/{path}?beta=true")
        } else {
            format!("{base}/{path}")
        };
        let build = || {
            let mut builder = self
                .http
                .post(&url)
                .header(
                    "anthropic-version",
                    if is_oauth {
                        OAUTH_API_VERSION
                    } else {
                        API_VERSION
                    },
                )
                .header("content-type", "application/json")
                .header("accept", "text/event-stream");
            if is_oauth {
                builder = builder
                    .bearer_auth(&self.config.api_key)
                    .header("user-agent", claude_cli_user_agent())
                    .header("x-app", "cli")
                    .header("anthropic-dangerous-direct-browser-access", "true");
            } else {
                builder = builder.header("x-api-key", &self.config.api_key);
            }
            for (k, v) in &self.config.extra_headers {
                builder = builder.header(k.as_str(), v.as_str());
            }
            if !betas.is_empty() {
                builder = builder.header("anthropic-beta", &betas);
            }
            builder.body(body.clone())
        };
        http::stream(self.config.retry, build, Decoder::default, on_event).await
    }

    /// The request's messages as the API takes them.
    fn messages(&self, request: &Request) -> Vec<Value> {
        let system_notes = self.system_notes(&request.model);
        let mut messages = Vec::with_capacity(request.messages.len());
        for (position, message) in request.messages.iter().enumerate() {
            let next = request.messages.get(position + 1);
            let notes_allowed =
                system_notes && matches!(next, None | Some(Message::Assistant { .. }));
            push_message(&mut messages, message, notes_allowed);
        }
        // A subscription login or another endpoint gets no automatic caching, and without a mark
        // of its own the conversation would be read in full on every request.
        if !self.config.auto_cache {
            mark_newest(&mut messages);
        }
        messages
    }

    /// The JSON body sent for `request`.
    #[must_use]
    pub fn body(&self, request: &Request) -> Value {
        let is_oauth =
            self.config.claude_code_oauth || self.config.api_key.starts_with("sk-ant-oat");
        let mut body = Map::new();
        body.insert("model".to_owned(), request.model.clone().into());
        body.insert(
            "max_tokens".to_owned(),
            request.max_tokens.unwrap_or(DEFAULT_MAX_TOKENS).into(),
        );
        body.insert("stream".to_owned(), true.into());
        let mut sys_sections: Vec<String> = Vec::new();
        if is_oauth {
            // The billing block has to come first. Its fingerprint is of the first thing the
            // operator typed, the same way the CLI computes it, and the version matches the
            // user agent.
            if !request
                .system
                .iter()
                .any(|section| section.starts_with("x-anthropic-billing-header:"))
            {
                sys_sections.push(billing_header(
                    claude_cli_version(),
                    &first_user_text(&request.messages),
                ));
            }
            if !request
                .system
                .iter()
                .any(|section| section.starts_with("You are Claude Code"))
            {
                sys_sections.push(CLAUDE_CODE_IDENTITY.to_owned());
            }
        }
        // An empty section is refused as an empty text block, the last one with its cache mark.
        sys_sections.extend(
            request
                .system
                .iter()
                .filter(|section| !section.trim().is_empty())
                .cloned(),
        );
        if let Some((last, rest)) = sys_sections.split_last() {
            let mut system: Vec<Value> = rest
                .iter()
                .map(|text| json!({"type": "text", "text": text}))
                .collect();
            system.push(
                json!({"type": "text", "text": last, "cache_control": {"type": "ephemeral"}}),
            );
            body.insert("system".to_owned(), system.into());
        }
        body.insert("messages".to_owned(), self.messages(request).into());
        if !request.tools.is_empty() {
            let tools: Vec<Value> = request
                .tools
                .iter()
                .map(|tool| {
                    let mut spec = json!({
                        "name": tool.name,
                        "description": tool.description,
                        "input_schema": tool.input_schema,
                    });
                    if self.config.eager_tool_input {
                        spec["eager_input_streaming"] = true.into();
                    }
                    spec
                })
                .collect();
            body.insert("tools".to_owned(), tools.into());
        }
        if let Some(display) = self.config.thinking {
            body.insert(
                "thinking".to_owned(),
                json!({"type": "adaptive", "display": display.as_str()}),
            );
        }
        if let Some(effort) = self
            .config
            .effort
            .and_then(|effort| effort.spelling(crate::effort::Api::Anthropic))
        {
            body.insert("output_config".to_owned(), json!({"effort": effort}));
        }
        if crate::speed::wanted(
            self.config.fast.on(),
            crate::effort::Api::Anthropic,
            &request.model,
        ) {
            body.insert("speed".to_owned(), "fast".into());
        }
        if self.config.auto_cache {
            body.insert("cache_control".to_owned(), json!({"type": "ephemeral"}));
        }
        if self.fallbacks(&request.model) {
            body.insert("fallbacks".to_owned(), "default".into());
        }
        Value::Object(body)
    }

    fn fallbacks(&self, model: &str) -> bool {
        self.config.server_fallbacks && FALLBACK_MODELS.contains(&model)
    }

    fn system_notes(&self, model: &str) -> bool {
        self.config.system_notes && SYSTEM_MESSAGE_MODELS.contains(&model)
    }
}

/// The CLI version presented on Claude Code subscription requests: probes `claude --version`
/// once and uses the higher of the installed CLI and [`CLAUDE_CLI_FLOOR_VERSION`].
#[must_use]
pub fn claude_cli_version() -> &'static str {
    static VERSION: std::sync::OnceLock<String> = std::sync::OnceLock::new();
    VERSION
        .get_or_init(|| {
            let detected = std::process::Command::new("claude")
                .arg("--version")
                .stdin(std::process::Stdio::null())
                .stderr(std::process::Stdio::null())
                .output()
                .ok()
                .filter(|out| out.status.success())
                .and_then(|out| {
                    let s = String::from_utf8_lossy(&out.stdout);
                    s.split_whitespace()
                        .find(|word| word.chars().filter(|&c| c == '.').count() == 2)
                        .map(str::to_owned)
                });
            match detected {
                Some(v) if version_tuple(&v) > version_tuple(CLAUDE_CLI_FLOOR_VERSION) => v,
                _ => CLAUDE_CLI_FLOOR_VERSION.to_owned(),
            }
        })
        .as_str()
}

/// The `User-Agent` header presented on Claude Code subscription requests.
#[must_use]
pub fn claude_cli_user_agent() -> &'static str {
    static UA: std::sync::OnceLock<String> = std::sync::OnceLock::new();
    UA.get_or_init(|| format!("claude-cli/{} (external, cli)", claude_cli_version()))
        .as_str()
}

/// The system block Claude Code puts first, so the subscription counts the call as its own.
fn billing_header(version: &str, first_user_text: &str) -> String {
    format!(
        "x-anthropic-billing-header: cc_version={version}.{}; cc_entrypoint=cli;",
        fingerprint(first_user_text, version)
    )
}

/// Three hex characters: SHA256 of the salt, three characters of the first user text, and the
/// CLI version. Indices follow UTF-16 code units, which is how the CLI counts them.
fn fingerprint(message: &str, version: &str) -> String {
    let chars: String = [4, 7, 20]
        .into_iter()
        .map(|index| utf16_at(message, index))
        .collect();
    let digest = Sha256::digest(format!("{FINGERPRINT_SALT}{chars}{version}").as_bytes());
    let hex = format!("{digest:x}");
    hex.chars().take(3).collect()
}

fn utf16_at(text: &str, index: usize) -> char {
    text.encode_utf16()
        .nth(index)
        .and_then(|unit| char::from_u32(u32::from(unit)))
        .unwrap_or('0')
}

fn first_user_text(messages: &[Message]) -> String {
    messages
        .iter()
        .find_map(|message| match message {
            Message::User { content } => content.iter().find_map(|block| match block {
                ContentBlock::Text { text } if !text.is_empty() => Some(text.clone()),
                _ => None,
            }),
            Message::Assistant { .. } => None,
        })
        .unwrap_or_default()
}

fn version_tuple(ver: &str) -> (u32, u32, u32) {
    let mut parts = ver
        .split(|c: char| !c.is_ascii_digit())
        .filter(|s| !s.is_empty())
        .filter_map(|s| s.parse::<u32>().ok());
    (
        parts.next().unwrap_or(0),
        parts.next().unwrap_or(0),
        parts.next().unwrap_or(0),
    )
}

fn has_turn_note(messages: &[Message]) -> bool {
    messages.iter().any(|message| {
        matches!(message, Message::User { content }
            if content.iter().any(|block| matches!(block, ContentBlock::Note { turn: true, .. })))
    })
}

/// Ends a cached prefix at the newest block that can carry a mark, so the next request reads the
/// conversation up to here. Marks left by earlier requests stay readable as cache entries.
fn mark_newest(messages: &mut [Value]) {
    let newest = messages
        .iter_mut()
        .rev()
        .filter_map(|message| message["content"].as_array_mut())
        .flat_map(|content| content.iter_mut().rev())
        .find(|block| {
            matches!(
                block["type"].as_str(),
                Some("text" | "tool_result" | "tool_use" | "image" | "document")
            ) && block["text"].as_str() != Some("")
        });
    if let Some(block) = newest {
        block["cache_control"] = json!({"type": "ephemeral"});
    }
}

/// Adds `message` to the request body. When `notes_allowed` (the model accepts system messages,
/// and this turn is the last or is followed by a reply, as the API requires), the notes that end
/// a user turn become one system message after it.
fn push_message(out: &mut Vec<Value>, message: &Message, notes_allowed: bool) {
    let Message::User { content } = message else {
        out.push(message_json(message));
        return;
    };
    let trailing = content
        .iter()
        .rev()
        .take_while(|block| matches!(block, ContentBlock::Note { .. }))
        .count();
    if !notes_allowed || trailing == 0 || trailing == content.len() {
        out.push(message_json(message));
        return;
    }
    let (spoken, notes) = content.split_at(content.len() - trailing);
    let blocks: Vec<Value> = spoken.iter().filter_map(block_json).collect();
    out.push(json!({"role": "user", "content": blocks}));
    let mut turn_only = true;
    let texts: Vec<String> = notes
        .iter()
        .filter_map(|block| match block {
            ContentBlock::Note { source, text, turn } => {
                turn_only &= *turn;
                Some(note_text(source, text))
            }
            _ => None,
        })
        .collect();
    let mut system = json!({"role": "system", "content": texts.join("\n\n")});
    if turn_only {
        system["clear_at"] = "next_user_message".into();
    }
    out.push(system);
}

fn message_json(message: &Message) -> Value {
    let mut blocks: Vec<Value> = match message {
        Message::User { content } => content.iter().filter_map(block_json).collect(),
        Message::Assistant { content } => {
            let boundary = fallback_boundary(content);
            content
                .iter()
                .enumerate()
                .filter(|&(position, block)| {
                    position >= boundary
                        || !matches!(
                            block,
                            ContentBlock::Thinking { .. }
                                | ContentBlock::RedactedThinking { .. }
                                | ContentBlock::ToolUse { .. }
                        )
                })
                .filter_map(|(_, block)| block_json(block))
                .collect()
        }
    };
    // A message with nothing left in it (an empty reply kept in the history, or one whose only
    // blocks are left out above) is refused outright, and every later request with it. It keeps
    // its place with a placeholder.
    if blocks.is_empty() {
        blocks.push(json!({"type": "text", "text": "(no content)"}));
    }
    let role = match message {
        Message::User { .. } => "user",
        Message::Assistant { .. } => "assistant",
    };
    json!({"role": role, "content": blocks})
}

fn block_json(block: &ContentBlock) -> Option<Value> {
    Some(match block {
        // The API refuses a text block with nothing in it: leave it out of what is sent.
        ContentBlock::Text { text } if text.trim().is_empty() => return None,
        ContentBlock::Text { text } => json!({"type": "text", "text": text}),
        ContentBlock::Image { media_type, data } => json!({
            "type": "image",
            "source": {"type": "base64", "media_type": media_type, "data": data},
        }),
        ContentBlock::Thinking {
            thinking,
            signature: Some(signature),
        } if !signature.starts_with(crate::gemini::SIGNATURE_PREFIX) => {
            json!({"type": "thinking", "thinking": thinking, "signature": signature})
        }
        // Reasoning from another provider has no signature, or Gemini's, and Anthropic rejects
        // it.
        ContentBlock::Thinking { .. } => return None,
        ContentBlock::RedactedThinking { data } => {
            json!({"type": "redacted_thinking", "data": data})
        }
        ContentBlock::ToolUse {
            id,
            name,
            input,
            input_error,
        } => {
            let input = if input_error.is_some() {
                json!({})
            } else {
                input.clone()
            };
            json!({"type": "tool_use", "id": id, "name": name, "input": input})
        }
        ContentBlock::ToolResult {
            tool_use_id,
            content,
            is_error,
        } => json!({
            "type": "tool_result",
            "tool_use_id": tool_use_id,
            "content": content,
            "is_error": is_error,
        }),
        // OpenAI's reasoning, after a switch of model: this API refuses it.
        ContentBlock::Opaque { .. } if block.is_reasoning_item() => return None,
        ContentBlock::Opaque { value } => value.clone(),
        ContentBlock::Note { source, text, .. } => {
            json!({"type": "text", "text": note_text(source, text)})
        }
    })
}

/// Decodes a Messages API event stream.
#[derive(Debug, Default)]
pub struct Decoder {
    id: Option<String>,
    model: String,
    blocks: Blocks,
    /// API block index to position in `blocks`.
    positions: Vec<(usize, usize)>,
    usage: Usage,
    stop_reason: Option<String>,
    stop_details: Option<StopDetails>,
}

#[derive(Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum Wire {
    MessageStart {
        message: WireMessage,
    },
    ContentBlockStart {
        index: usize,
        content_block: Value,
    },
    ContentBlockDelta {
        index: usize,
        delta: WireDelta,
    },
    ContentBlockStop {
        index: usize,
    },
    MessageDelta {
        delta: WireMessageDelta,
        #[serde(default)]
        usage: Option<WireUsage>,
    },
    MessageStop,
    Ping,
    Error {
        error: WireError,
    },
    #[serde(other)]
    Unknown,
}

#[derive(Deserialize)]
struct WireMessage {
    id: Option<String>,
    #[serde(default)]
    model: String,
    usage: Option<WireUsage>,
}

#[derive(Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum WireDelta {
    TextDelta {
        text: String,
    },
    ThinkingDelta {
        thinking: String,
    },
    SignatureDelta {
        signature: String,
    },
    InputJsonDelta {
        partial_json: String,
    },
    #[serde(other)]
    Unknown,
}

#[derive(Deserialize)]
struct WireMessageDelta {
    stop_reason: Option<String>,
    stop_details: Option<StopDetails>,
}

#[derive(Debug, Deserialize)]
struct StopDetails {
    category: Option<String>,
    explanation: Option<String>,
}

#[derive(Deserialize)]
#[expect(clippy::struct_field_names, reason = "the field names are the API's")]
struct WireUsage {
    input_tokens: Option<u64>,
    output_tokens: Option<u64>,
    cache_creation_input_tokens: Option<u64>,
    cache_read_input_tokens: Option<u64>,
}

#[derive(Deserialize)]
struct WireError {
    #[serde(rename = "type", default)]
    kind: String,
    #[serde(default)]
    message: String,
}

impl Decoder {
    fn apply_usage(&mut self, usage: Option<WireUsage>) {
        let Some(usage) = usage else { return };
        let fields = [
            (usage.input_tokens, &mut self.usage.input),
            (usage.output_tokens, &mut self.usage.output),
            (usage.cache_read_input_tokens, &mut self.usage.cache_read),
            (
                usage.cache_creation_input_tokens,
                &mut self.usage.cache_write,
            ),
        ];
        for (value, field) in fields {
            if let Some(value) = value {
                *field = value;
            }
        }
    }

    fn position(&self, index: usize) -> Result<usize, Error> {
        self.positions
            .iter()
            .find_map(|&(api, position)| (api == index).then_some(position))
            .ok_or_else(|| Error::Protocol(format!("an event refers to unknown block {index}")))
    }

    fn start(
        &mut self,
        index: usize,
        block: Value,
        emit: &mut dyn FnMut(StreamEvent),
    ) -> Result<(), Error> {
        let text = |key: &str| {
            block
                .get(key)
                .and_then(Value::as_str)
                .unwrap_or_default()
                .to_owned()
        };
        let position = match block.get("type").and_then(Value::as_str) {
            Some("text") => {
                let initial = text("text");
                let position = self.blocks.open(Partial::Text(String::new()), emit);
                if !initial.is_empty() {
                    self.blocks.text(position, initial, emit)?;
                }
                position
            }
            Some("thinking") => {
                let initial = text("thinking");
                let signature = Some(text("signature")).filter(|signature| !signature.is_empty());
                let position = self.blocks.open(
                    Partial::Thinking {
                        text: String::new(),
                        signature,
                    },
                    emit,
                );
                if !initial.is_empty() {
                    self.blocks.thinking(position, initial, emit)?;
                }
                position
            }
            Some("redacted_thinking") => self.blocks.open(Partial::Redacted(text("data")), emit),
            Some("tool_use") => {
                let partial = Partial::ToolUse {
                    id: text("id"),
                    name: text("name"),
                    json: String::new(),
                    initial: block.get("input").cloned().unwrap_or_else(|| json!({})),
                };
                self.blocks.open(partial, emit)
            }
            _ => self.blocks.open(
                Partial::Opaque {
                    value: block,
                    json: String::new(),
                },
                emit,
            ),
        };
        self.positions.push((index, position));
        Ok(())
    }
}

impl Decode for Decoder {
    fn event(
        &mut self,
        event: sse::Event,
        emit: &mut dyn FnMut(StreamEvent),
    ) -> Result<bool, Error> {
        let wire: Wire = serde_json::from_str(&event.data).map_err(|error| {
            Error::Protocol(format!(
                "cannot parse a `{}` event: {error}",
                event.name.as_deref().unwrap_or("message")
            ))
        })?;
        match wire {
            Wire::MessageStart { message } => {
                self.id = message.id;
                self.model = message.model;
                self.apply_usage(message.usage);
                emit(StreamEvent::Started {
                    model: self.model.clone(),
                });
            }
            Wire::ContentBlockStart {
                index,
                content_block,
            } => self.start(index, content_block, emit)?,
            Wire::ContentBlockDelta { index, delta } => {
                let position = self.position(index)?;
                match delta {
                    WireDelta::TextDelta { text } => self.blocks.text(position, text, emit)?,
                    WireDelta::ThinkingDelta { thinking } => {
                        self.blocks.thinking(position, thinking, emit)?;
                    }
                    WireDelta::SignatureDelta { signature } => {
                        self.blocks.signature(position, &signature)?;
                    }
                    WireDelta::InputJsonDelta { partial_json } => {
                        self.blocks.tool_json(position, partial_json, emit)?;
                    }
                    WireDelta::Unknown => {}
                }
            }
            Wire::ContentBlockStop { index } => {
                let position = self.position(index)?;
                self.blocks.close(position, emit)?;
            }
            Wire::MessageDelta { delta, usage } => {
                if delta.stop_reason.is_some() {
                    self.stop_reason = delta.stop_reason;
                }
                if delta.stop_details.is_some() {
                    self.stop_details = delta.stop_details;
                }
                self.apply_usage(usage);
            }
            Wire::MessageStop => return Ok(true),
            Wire::Error { error } => {
                return Err(Error::Stream {
                    kind: error.kind,
                    message: error.message,
                });
            }
            Wire::Ping | Wire::Unknown => {}
        }
        Ok(false)
    }

    fn finish(self, complete: bool, emit: &mut dyn FnMut(StreamEvent)) -> Result<Response, Error> {
        if !complete {
            return Err(Error::Truncated(
                "the connection closed before `message_stop`".to_owned(),
            ));
        }
        let stop_reason = match self.stop_reason.as_deref() {
            Some("end_turn") => StopReason::EndTurn,
            Some("tool_use") => StopReason::ToolUse,
            Some("max_tokens") => StopReason::MaxTokens,
            Some("stop_sequence") => StopReason::StopSequence,
            Some("pause_turn") => StopReason::PauseTurn,
            Some("model_context_window_exceeded") => StopReason::ContextWindowExceeded,
            Some("refusal") => {
                let details = self.stop_details;
                StopReason::Refusal(Refusal {
                    category: details
                        .as_ref()
                        .and_then(|details| details.category.clone()),
                    explanation: details.and_then(|details| details.explanation),
                })
            }
            Some(other) => StopReason::Other(other.to_owned()),
            None => StopReason::Other("unspecified".to_owned()),
        };
        Ok(Response {
            provider: None,
            id: self.id,
            model: self.model,
            content: self.blocks.finish(emit)?,
            stop_reason,
            usage: self.usage,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn without_automatic_caching_the_newest_block_is_marked_and_no_other() {
        let request = Request {
            model: "claude-sonnet-5-5".to_owned(),
            messages: vec![
                Message::User {
                    content: vec![ContentBlock::Text {
                        text: "Read it.".to_owned(),
                    }],
                },
                Message::Assistant {
                    content: vec![ContentBlock::Text {
                        text: "Reading.".to_owned(),
                    }],
                },
                Message::User {
                    content: vec![ContentBlock::Text {
                        text: "Go on.".to_owned(),
                    }],
                },
            ],
            ..Request::default()
        };
        let body =
            |key: &str| Client::new(reqwest::Client::new(), Config::new(key, None)).body(&request);
        let marked = |body: &Value| -> Vec<bool> {
            body["messages"]
                .as_array()
                .expect("messages")
                .iter()
                .map(|message| message["content"][0]["cache_control"].is_object())
                .collect()
        };
        let subscription = body("sk-ant-oat01-x");
        assert_eq!(marked(&subscription), [false, false, true]);
        // An API key at Anthropic's own endpoint has the automatic mark instead.
        let api = body("sk-ant-api03-x");
        assert_eq!(marked(&api), [false, false, false]);
        assert!(api["cache_control"].is_object());
    }

    #[test]
    fn fingerprint_matches_the_cli_algorithm() {
        // "hello world this is a" yields units o, o, a at the CLI's indices.
        assert_eq!(fingerprint("hello world this is a", "2.1.283"), "8ec");
    }

    #[test]
    fn a_subscription_request_is_attributed_as_claude_code() {
        let mut config = Config::new("sk-ant-oat-test", None);
        config.claude_code_oauth = true;
        let client = Client::new(reqwest::Client::new(), config);
        let request = Request {
            model: "claude-opus-5-5".to_owned(),
            system: vec!["You are Prometheus.".to_owned()],
            messages: vec![Message::user_text("hello world this is a")],
            ..Request::default()
        };
        let body = client.body(&request);
        let system = body["system"].as_array().expect("system blocks");
        let header = system[0]["text"].as_str().expect("billing block");
        assert_eq!(
            header,
            billing_header(claude_cli_version(), "hello world this is a")
        );
        assert!(header.contains("cc_entrypoint=cli;"), "{header}");
        assert_eq!(system[1]["text"], CLAUDE_CODE_IDENTITY);
        assert_eq!(system[2]["text"], "You are Prometheus.");

        let plain = Client::new(reqwest::Client::new(), Config::new("sk-ant-api", None));
        let body = plain.body(&request);
        let first = body["system"][0]["text"].as_str().unwrap_or_default();
        assert!(!first.contains("x-anthropic-billing-header"), "{first}");
    }
}
