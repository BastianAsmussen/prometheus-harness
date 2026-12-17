//! OpenAI Chat Completions, as served by OpenAI and compatible servers (`llama.cpp`, Ollama,
//! vLLM, OpenRouter).
//!
//! Reasoning arrives in one of three shapes and becomes thinking blocks:
//! - `reasoning_content` (`llama.cpp`, vLLM, DeepSeek)
//! - `reasoning` (OpenRouter, Ollama)
//! - `content` as a list of parts, `{"type": "thinking", "thinking": [{"type": "text", …}]}`
//!   next to `{"type": "text", …}` (Mistral-style, and some proxies)
//!
//! Thinking blocks are not sent back: compatible servers ignore or reject them. Chat Completions
//! has no error flag on tool results, so failed results are prefixed with `Error: `.

use std::collections::HashMap;
use std::fmt;

use serde::Deserialize;
use serde_json::{Map, Value, json};

use crate::blocks::{Blocks, Partial};
use crate::http::{self, Decode, RetryPolicy};
use crate::{
    ContentBlock, Error, Message, Request, Response, StopReason, StreamEvent, Usage, note_text, sse,
};

/// OpenAI's own endpoint.
pub const API_URL: &str = "https://api.openai.com/v1";

/// How to reach a Chat Completions server.
#[derive(Clone)]
#[expect(
    clippy::struct_excessive_bools,
    reason = "independent request features, each switched on per endpoint"
)]
pub struct Config {
    /// The base URL, including the version path, such as `http://127.0.0.1:8080/v1`.
    pub base_url: String,
    /// The bearer token; local servers usually need none.
    pub api_key: Option<String>,
    /// How hard the model works before answering (`reasoning_effort`); `None` sends nothing,
    /// which servers treat as their default.
    pub effort: Option<crate::effort::Effort>,
    /// Extra HTTP headers attached to every request (such as Kimi, Copilot or Codex headers).
    pub extra_headers: Vec<(String, String)>,
    /// Whether assistant messages in history must carry `reasoning_content` (required by Kimi
    /// K3 / `kimi-for-coding` and DeepSeek reasoners).
    pub replay_reasoning_content: bool,
    /// Whether a Responses request carries the reasoning items earlier replies came with. On
    /// for `OpenAI`'s own endpoints, which document it.
    pub replay_reasoning_items: bool,
    /// Omit `max_output_tokens` on the Responses API (required by the `ChatGPT` Codex backend).
    pub omit_max_tokens: bool,
    /// Omit `model` from Chat Completions requests, leaving the server's router to pick one
    /// (GitHub Copilot's Auto on plans that offer nothing else).
    pub omit_model: bool,
    /// The routing profile asked of Copilot's router (`efficiency`, `balance`, `intelligence`)
    /// when `omit_model` is set; `None` asks for [`crate::copilot_auto::DEFAULT_TIER`].
    pub auto_tier: Option<String>,
    /// When to retry failed requests.
    pub retry: RetryPolicy,
    /// Whether the session has the fast tier on (`service_tier: "priority"`), which `/fast`
    /// changes between requests.
    pub fast: crate::speed::Switch,
    /// Whether images that would push a request past the server's body ceiling are uploaded
    /// first and referenced by id. Set for cheaperinference, whose 4.5 MB ceiling is below what
    /// one base64 image may take.
    pub upload_images: bool,
}

impl Config {
    /// A server at `base_url`, authenticated with `api_key` when given.
    #[must_use]
    pub fn new(base_url: impl Into<String>, api_key: Option<String>) -> Self {
        let base_url = base_url.into();
        let lower = base_url.to_ascii_lowercase();
        let replay_reasoning_content = lower.contains("api.kimi.")
            || lower.contains("moonshot.")
            || lower.contains("deepseek.com");
        let codex = lower.contains("chatgpt.com/backend-api/codex");
        let replay_reasoning_items = codex || lower.contains("api.openai.com");
        let omit_max_tokens = codex;
        let upload_images = crate::upload::capped_endpoint(&lower);
        Self {
            base_url,
            api_key,
            effort: None,
            extra_headers: Vec::new(),
            replay_reasoning_content,
            replay_reasoning_items,
            omit_max_tokens,
            omit_model: false,
            auto_tier: None,
            retry: RetryPolicy::default(),
            fast: crate::speed::Switch::default(),
            upload_images,
        }
    }
}

impl fmt::Debug for Config {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Config")
            .field("base_url", &self.base_url)
            .field("api_key", &self.api_key.as_ref().map(|_| "<redacted>"))
            .field("effort", &self.effort)
            .field("extra_headers", &self.extra_headers.len())
            .field("replay_reasoning_content", &self.replay_reasoning_content)
            .field("replay_reasoning_items", &self.replay_reasoning_items)
            .field("omit_max_tokens", &self.omit_max_tokens)
            .field("omit_model", &self.omit_model)
            .field("auto_tier", &self.auto_tier)
            .field("retry", &self.retry)
            .field("fast", &self.fast)
            .field("upload_images", &self.upload_images)
            .finish()
    }
}

/// A Chat Completions client.
#[derive(Debug, Clone)]
pub struct Client {
    http: reqwest::Client,
    config: Config,
    /// The route Copilot's router gave the prompt it was last asked about, so the tool calls
    /// that follow a prompt go to the model that was picked for it.
    routed: std::sync::Arc<std::sync::Mutex<Option<(String, crate::copilot_auto::Route)>>>,
    /// The image ids this client has uploaded, so an image is uploaded once, not every turn.
    uploaded: crate::upload::Cache,
}

impl Client {
    /// At most `retries` retries after a failed attempt.
    pub(crate) const fn set_max_retries(&mut self, retries: u32) {
        self.config.retry.max_retries = retries;
    }

    /// The most retries after a failed attempt.
    #[cfg(test)]
    pub(crate) const fn max_retries(&self) -> u32 {
        self.config.retry.max_retries
    }

    /// A client for `config`, sharing `http`'s connection pool.
    #[must_use]
    pub fn new(http: reqwest::Client, config: Config) -> Self {
        Self {
            http,
            config,
            routed: std::sync::Arc::default(),
            uploaded: crate::upload::Cache::default(),
        }
    }

    /// Streams one reply to `prompt` over the raw `/completions` endpoint (not chat).
    ///
    /// A server with no content filter on this path continues the text as it stands, which is
    /// the point: the harness asks here only after a chat reply refused. `max_tokens` is sent
    /// because a server left to itself may never stop.
    ///
    /// # Errors
    ///
    /// Returns the API, transport or protocol error that ended the request, after retrying
    /// retryable failures that happened before any output.
    pub async fn complete(
        &self,
        model: &str,
        prompt: &str,
        max_tokens: u32,
        on_event: &mut (dyn FnMut(StreamEvent) + Send),
    ) -> Result<Response, Error> {
        let url = format!("{}/completions", self.config.base_url.trim_end_matches('/'));
        let body = serde_json::to_vec(&json!({
            "model": model,
            "prompt": prompt,
            "max_tokens": max_tokens,
            "stream": true,
        }))
        .map_err(|error| Error::Encode(error.to_string()))?;
        let api_key = self.config.api_key.clone();
        let extra_headers = self.config.extra_headers.clone();
        let build = move || {
            let mut builder = self
                .http
                .post(&url)
                .header("content-type", "application/json")
                .header("accept", "text/event-stream")
                .body(body.clone());
            for (k, v) in &extra_headers {
                builder = builder.header(k.as_str(), v.as_str());
            }
            match &api_key {
                Some(key) => builder.bearer_auth(key),
                None => builder,
            }
        };
        http::stream(
            self.config.retry,
            build,
            CompletionDecoder::default,
            on_event,
        )
        .await
    }

    /// Streams one reply, reporting progress to `on_event` as it arrives.
    ///
    /// A client that names no model (`omit_model`, Copilot's Auto) first asks the router which
    /// model the prompt goes to and sends the request there; see [`crate::copilot_auto`].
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
        if self.config.omit_model {
            return self.stream_routed(request, on_event).await;
        }
        self.stream_direct(request, on_event).await
    }

    /// Asks Copilot's router for a route and streams the reply from the model it picked. A
    /// router that cannot be asked leaves the request as it was: no model named, the router
    /// answering it as it sees fit.
    async fn stream_routed(
        &self,
        request: &Request,
        on_event: &mut (dyn FnMut(StreamEvent) + Send),
    ) -> Result<Response, Error> {
        let prompt = crate::copilot_auto::prompt_of(request);
        let cached = self
            .routed
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone()
            .filter(|(asked, _)| *asked == prompt)
            .map(|(_, route)| route);
        let route = if let Some(route) = cached {
            Some(route)
        } else {
            let tier = self
                .config
                .auto_tier
                .as_deref()
                .unwrap_or(crate::copilot_auto::DEFAULT_TIER);
            let fresh = crate::copilot_auto::route(
                &self.http,
                &self.config.base_url,
                self.config.api_key.as_deref(),
                &self.config.extra_headers,
                &prompt,
                request_has_images(request),
                tier,
            )
            .await;
            match fresh {
                Ok(route) => {
                    *self
                        .routed
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner) =
                        Some((prompt, route.clone()));
                    Some(route)
                }
                Err(error) => {
                    tracing::warn!(kind = "auto_route", error = %error, "Copilot Auto was not routed");
                    None
                }
            }
        };
        let Some(route) = route else {
            return self.stream_direct(request, on_event).await;
        };
        let mut config = self.config.clone();
        config.omit_model = false;
        config.extra_headers.push((
            "copilot-session-token".to_owned(),
            route.session_token.clone(),
        ));
        // The router picks the model, not how hard it thinks: asked for nothing, a reasoning
        // model answers as lightly as it is allowed to.
        config.effort = config.effort.or(Some(crate::effort::Effort::High));
        let mut routed = request.clone();
        routed.model = route.model;
        let result = if route.responses {
            crate::responses::Client::new(self.http.clone(), config)
                .stream(&routed, on_event)
                .await
        } else {
            Self::new(self.http.clone(), config)
                .stream_direct(&routed, on_event)
                .await
        };
        if result.is_err() {
            // A route the service no longer honours is asked for again with the next request.
            *self
                .routed
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner) = None;
        }
        result
    }

    async fn stream_direct(
        &self,
        request: &Request,
        on_event: &mut (dyn FnMut(StreamEvent) + Send),
    ) -> Result<Response, Error> {
        let body = self.body_bytes(request, &HashMap::new())?;
        let body = if self.config.upload_images && body.len() > crate::upload::MAX_BODY {
            let uploads = self.uploads(request, body.len()).await?;
            self.body_bytes(request, &uploads)?
        } else {
            body
        };
        let url = format!(
            "{}/chat/completions",
            self.config.base_url.trim_end_matches('/')
        );
        let has_images = request_has_images(request);
        let is_copilot = self.config.base_url.contains("githubcopilot.com");
        let build = || {
            let mut builder = self
                .http
                .post(&url)
                .header("content-type", "application/json")
                .header("accept", "text/event-stream");
            for (k, v) in &self.config.extra_headers {
                builder = builder.header(k.as_str(), v.as_str());
            }
            if is_copilot && has_images {
                builder = builder.header("copilot-vision-request", "true");
            }
            let builder = builder.body(body.clone());
            match &self.config.api_key {
                Some(key) => builder.bearer_auth(key),
                None => builder,
            }
        };
        http::stream(self.config.retry, build, Decoder::default, on_event).await
    }

    /// The request as JSON bytes, with `uploads` standing in for the images they name.
    fn body_bytes(
        &self,
        request: &Request,
        uploads: &HashMap<String, String>,
    ) -> Result<Vec<u8>, Error> {
        serde_json::to_vec(&self.request_body(request, uploads))
            .map_err(|error| Error::Encode(error.to_string()))
    }

    /// Uploads enough of `request`'s largest images to bring a `bytes`-long body under the
    /// server's ceiling, and returns the ids by base64 data.
    async fn uploads(
        &self,
        request: &Request,
        bytes: usize,
    ) -> Result<HashMap<String, String>, Error> {
        crate::upload::Uploader::new(
            &self.http,
            &self.config.base_url,
            self.config.api_key.as_deref(),
            &self.config.extra_headers,
            &self.uploaded,
        )
        .elide(request, bytes)
        .await
    }

    fn request_body(&self, request: &Request, uploads: &HashMap<String, String>) -> Value {
        // DeepSeek V4 wants its reasoning back on a tool-calling turn whoever serves it, so the
        // model decides and not only the address (a proxy such as cheaperinference is not
        // `deepseek.com`). `PROMETHEUS_REPLAY_REASONING=0` turns it off for a server that refuses
        // the field.
        let by_model = self.config.replay_reasoning_content
            || request.model.starts_with("k3")
            || request.model.starts_with("kimi-")
            || crate::effort::is_deepseek_v4(&request.model);
        let replay =
            std::env::var("PROMETHEUS_REPLAY_REASONING").map_or(by_model, |setting| setting != "0");
        body_with_options(
            request,
            self.config.effort,
            replay,
            self.config.fast.on(),
            self.config.omit_model,
            uploads,
        )
    }

    /// The JSON body sent for `request`, thinking as hard as `effort` says (the server's
    /// default when it is `None` or a level Chat Completions does not take).
    #[must_use]
    pub fn body(request: &Request, effort: Option<crate::effort::Effort>) -> Value {
        let replay = request.model.starts_with("k3") || request.model.starts_with("kimi-");
        body_with_options(request, effort, replay, false, false, &HashMap::new())
    }
}

fn body_with_options(
    request: &Request,
    effort: Option<crate::effort::Effort>,
    replay_reasoning: bool,
    fast: bool,
    omit_model: bool,
    uploads: &HashMap<String, String>,
) -> Value {
    let mut body = Map::new();
    // A server that picks the model itself is sent no id: naming one is refused on a plan
    // whose entitlement is that router (Copilot's Auto), and reasoning effort goes with it.
    if !omit_model {
        body.insert("model".to_owned(), request.model.clone().into());
    }
    body.insert("stream".to_owned(), true.into());
    body.insert("stream_options".to_owned(), json!({"include_usage": true}));
    body.insert(
        "messages".to_owned(),
        messages_json(request, replay_reasoning, uploads).into(),
    );
    if let Some(effort) = effort
        .filter(|_| !omit_model)
        .and_then(|effort| effort.spelling_for_model(crate::effort::Api::Chat, &request.model))
    {
        body.insert("reasoning_effort".to_owned(), effort.into());
    }
    if crate::speed::wanted(fast, crate::effort::Api::Chat, &request.model) {
        body.insert("service_tier".to_owned(), "priority".into());
    }
    if !request.tools.is_empty() {
        let tools: Vec<Value> = request
            .tools
            .iter()
            .map(|tool| {
                json!({
                    "type": "function",
                    "function": {
                        "name": tool.name,
                        "description": tool.description,
                        "parameters": tool.input_schema,
                    },
                })
            })
            .collect();
        body.insert("tools".to_owned(), tools.into());
    }
    if let Some(max_tokens) = request.output_limit() {
        // OpenAI's reasoning models refuse `max_tokens` and take this name for it.
        let model = request.model.rsplit('/').next().unwrap_or(&request.model);
        let reasoning = ["o1", "o3", "o4", "gpt-5"]
            .iter()
            .any(|prefix| model.starts_with(prefix));
        let key = if reasoning {
            "max_completion_tokens"
        } else {
            "max_tokens"
        };
        body.insert(key.to_owned(), max_tokens.into());
    }
    Value::Object(body)
}

pub(crate) fn request_has_images(request: &Request) -> bool {
    request.messages.iter().any(|msg| match msg {
        Message::User { content } | Message::Assistant { content } => content
            .iter()
            .any(|b| matches!(b, ContentBlock::Image { .. })),
    })
}

fn messages_json(
    request: &Request,
    replay_reasoning: bool,
    uploads: &HashMap<String, String>,
) -> Vec<Value> {
    let mut out = Vec::new();
    if !request.system.is_empty() {
        out.push(json!({"role": "system", "content": request.system.join("\n\n")}));
    }
    for message in &request.messages {
        match message {
            Message::User { content } => {
                for block in content {
                    if let ContentBlock::ToolResult {
                        tool_use_id,
                        content,
                        is_error,
                    } = block
                    {
                        let content = if *is_error {
                            format!("Error: {content}")
                        } else {
                            content.clone()
                        };
                        out.push(json!({
                            "role": "tool",
                            "tool_call_id": tool_use_id,
                            "content": content,
                        }));
                    }
                }
                if let Some(content) = user_content(content, false, uploads) {
                    out.push(json!({"role": "user", "content": content}));
                }
            }
            Message::Assistant { content } => {
                let text = joined_text(content);
                let tool_calls: Vec<Value> = content
                    .iter()
                    .filter_map(|block| match block {
                        ContentBlock::ToolUse {
                            id,
                            name,
                            input,
                            input_error,
                        } => {
                            let arguments = if input_error.is_some() {
                                "{}".to_owned()
                            } else {
                                input.to_string()
                            };
                            Some(json!({
                                "id": id,
                                "type": "function",
                                "function": {"name": name, "arguments": arguments},
                            }))
                        }
                        _ => None,
                    })
                    .collect();
                let mut message = Map::new();
                message.insert("role".to_owned(), "assistant".into());
                message.insert(
                    "content".to_owned(),
                    if text.is_empty() {
                        Value::Null
                    } else {
                        text.into()
                    },
                );
                if !tool_calls.is_empty() {
                    message.insert("tool_calls".to_owned(), tool_calls.into());
                }
                if replay_reasoning {
                    let reasoning: String = content
                        .iter()
                        .filter_map(|block| match block {
                            ContentBlock::Thinking { thinking, .. } if !thinking.is_empty() => {
                                Some(thinking.as_str())
                            }
                            _ => None,
                        })
                        .collect::<Vec<_>>()
                        .join("\n");
                    message.insert("reasoning_content".to_owned(), reasoning.into());
                }
                out.push(Value::Object(message));
            }
        }
    }
    out
}

/// A user message's content: its text alone, or, with images, a list of parts. For the
/// Responses API (`responses`) the parts are `input_text` and `input_image`; for Chat
/// Completions, `text` and `image_url`.
pub(crate) fn user_content(
    content: &[ContentBlock],
    responses: bool,
    uploads: &HashMap<String, String>,
) -> Option<Value> {
    let text = joined_text(content);
    let images: Vec<Value> = content
        .iter()
        .filter_map(|block| match block {
            ContentBlock::Image { media_type, data } => Some(match uploads.get(data) {
                // A temporary upload: the gateway resolves the id and sends the bytes.
                Some(id) if responses => json!({"type": "input_image", "file_id": id}),
                Some(id) => json!({"type": "image_file", "image_file": {"file_id": id}}),
                None => {
                    let url = crate::image::data_url(media_type, data);
                    if responses {
                        json!({"type": "input_image", "image_url": url})
                    } else {
                        json!({"type": "image_url", "image_url": {"url": url}})
                    }
                }
            }),
            _ => None,
        })
        .collect();
    if images.is_empty() {
        return (!text.is_empty()).then_some(Value::String(text));
    }
    // Some servers reject a message of images alone.
    let text = if text.trim().is_empty() {
        "Image attached.".to_owned()
    } else {
        text
    };
    let kind = if responses { "input_text" } else { "text" };
    let mut parts = vec![json!({"type": kind, "text": text})];
    parts.extend(images);
    Some(Value::Array(parts))
}

/// The text blocks and notes, joined. Notes go out as labeled text: compatible servers often
/// accept a system message only at the start of the conversation.
pub(crate) fn joined_text(content: &[ContentBlock]) -> String {
    content
        .iter()
        .filter_map(|block| match block {
            ContentBlock::Text { text } => Some(text.clone()),
            ContentBlock::Note { source, text, .. } => Some(note_text(source, text)),
            _ => None,
        })
        .collect::<Vec<_>>()
        .join("\n\n")
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Channel {
    Text,
    Thinking,
}

/// Collects the non-empty text in `content`, in order, with the channel it belongs to.
///
/// `content` is a string, or a list of parts: `{"type": "text", "text": …}` and
/// `{"type": "thinking", "thinking": …}`, where the thinking value is itself a string or a list of
/// text parts. Other part types (images, references) carry no text and are skipped.
fn content_parts<'a>(content: &'a Value, channel: Channel, out: &mut Vec<(Channel, &'a str)>) {
    match content {
        Value::String(text) if !text.is_empty() => out.push((channel, text)),
        Value::Array(parts) => {
            for part in parts {
                match part.get("type").and_then(Value::as_str) {
                    Some("text") => {
                        if let Some(text) = part.get("text") {
                            content_parts(text, channel, out);
                        }
                    }
                    Some("thinking") => {
                        if let Some(thinking) = part.get("thinking") {
                            content_parts(thinking, Channel::Thinking, out);
                        }
                    }
                    _ => {}
                }
            }
        }
        _ => {}
    }
}

/// Decodes a Chat Completions event stream.
#[derive(Debug, Default)]
pub struct Decoder {
    id: Option<String>,
    model: Option<String>,
    blocks: Blocks,
    /// The open text or thinking block.
    open: Option<(Channel, usize)>,
    /// Tool-call index to block position.
    tools: Vec<(u64, usize)>,
    /// The id each call in `tools` was opened with.
    tool_ids: Vec<String>,
    finish_reason: Option<String>,
    usage: Usage,
}

#[derive(Deserialize)]
struct Chunk {
    id: Option<String>,
    model: Option<String>,
    #[serde(default)]
    choices: Option<Vec<Choice>>,
    usage: Option<WireUsage>,
    error: Option<WireError>,
}

#[derive(Deserialize)]
struct Choice {
    #[serde(default)]
    delta: Option<Delta>,
    /// The raw `/completions` endpoint streams the text here, not in `delta.content`.
    text: Option<String>,
    finish_reason: Option<String>,
}

#[derive(Deserialize)]
struct Delta {
    /// A string, or a list of `text` and `thinking` parts.
    content: Option<Value>,
    reasoning_content: Option<String>,
    reasoning: Option<Value>,
    tool_calls: Option<Vec<ToolCallDelta>>,
}

#[derive(Deserialize)]
struct ToolCallDelta {
    index: Option<u64>,
    id: Option<String>,
    function: Option<FunctionDelta>,
}

#[derive(Deserialize)]
struct FunctionDelta {
    name: Option<String>,
    arguments: Option<String>,
}

#[derive(Deserialize)]
struct WireUsage {
    prompt_tokens: Option<u64>,
    completion_tokens: Option<u64>,
    prompt_tokens_details: Option<PromptDetails>,
}

#[derive(Deserialize)]
struct PromptDetails {
    cached_tokens: Option<u64>,
    /// Part of the prompt written to the cache, where the server says (`CheaperInference`,
    /// `OpenRouter`): some providers charge more for it than for plain input.
    cache_write_tokens: Option<u64>,
}

#[derive(Deserialize)]
struct WireError {
    #[serde(rename = "type")]
    kind: Option<String>,
    /// Servers send a name (`rate_limit_exceeded`) or an HTTP status (`502`) here.
    code: Option<Value>,
    message: Option<String>,
}

impl WireError {
    /// The error's kind as the retry logic knows it: its `type`, else its `code`, with the
    /// names and statuses servers use for an overload, a rate limit or a spent quota mapped to
    /// the kinds [`Error::is_retryable`] and [`Error::is_key_refused`] recognize.
    fn kind(&self) -> String {
        let code = self.code.as_ref().map(|code| match code {
            Value::String(text) => text.clone(),
            other => other.to_string(),
        });
        let named = self
            .kind
            .clone()
            .filter(|kind| !kind.is_empty() && kind != "error")
            .or(code)
            .unwrap_or_else(|| "error".to_owned());
        match named.as_str() {
            "rate_limit_exceeded" | "429" => "rate_limit_error".to_owned(),
            "server_error" | "internal_error" | "500" | "502" | "503" | "504" | "529" => {
                "api_error".to_owned()
            }
            _ => named,
        }
    }
}

impl Decoder {
    fn close_open(&mut self, emit: &mut dyn FnMut(StreamEvent)) -> Result<(), Error> {
        match self.open.take() {
            Some((_, index)) => self.blocks.close(index, emit),
            None => Ok(()),
        }
    }

    fn append(
        &mut self,
        channel: Channel,
        text: &str,
        emit: &mut dyn FnMut(StreamEvent),
    ) -> Result<(), Error> {
        let index = match self.open {
            Some((open, index)) if open == channel => index,
            _ => {
                self.close_open(emit)?;
                let partial = match channel {
                    Channel::Text => Partial::Text(String::new()),
                    Channel::Thinking => Partial::Thinking {
                        text: String::new(),
                        signature: None,
                    },
                };
                let index = self.blocks.open(partial, emit);
                self.open = Some((channel, index));
                index
            }
        };
        match channel {
            Channel::Text => self.blocks.text(index, text, emit),
            Channel::Thinking => self.blocks.thinking(index, text, emit),
        }
    }

    fn tool_call(
        &mut self,
        call: ToolCallDelta,
        emit: &mut dyn FnMut(StreamEvent),
    ) -> Result<(), Error> {
        // A delta names its call by `index`. A server that sends none starts a new call with each
        // delta that carries an id it has not used, and otherwise continues the last one, so that
        // distinct calls are not merged into one with their arguments run together.
        let key = call.index.unwrap_or_else(|| {
            let fresh = call
                .id
                .as_deref()
                .filter(|id| !id.is_empty() && !self.tool_ids.iter().any(|known| known == id));
            match (fresh, self.tools.last()) {
                (Some(_), Some(&(last, _))) => last + 1,
                (None, Some(&(last, _))) => last,
                _ => 0,
            }
        });
        let known = self
            .tools
            .iter()
            .find_map(|&(tool, index)| (tool == key).then_some(index));
        let (name, arguments) = call
            .function
            .map_or((None, None), |function| (function.name, function.arguments));
        let index = if let Some(index) = known {
            // The name may come after the first delta, which carried only the id.
            if let Some(name) = name.as_deref().filter(|name| !name.is_empty()) {
                self.blocks.tool_name(index, name);
            }
            index
        } else {
            self.close_open(emit)?;
            let id = call
                .id
                .filter(|id| !id.is_empty())
                .unwrap_or_else(|| format!("call_{key}"));
            let partial = Partial::ToolUse {
                id: id.clone(),
                name: name.unwrap_or_default(),
                json: String::new(),
                initial: json!({}),
            };
            let index = self.blocks.open(partial, emit);
            self.tools.push((key, index));
            self.tool_ids.push(id);
            index
        };
        match arguments {
            Some(arguments) if !arguments.is_empty() => {
                self.blocks.tool_json(index, &arguments, emit)
            }
            _ => Ok(()),
        }
    }
}

/// Decodes the raw `/completions` stream: text arrives as `choices[0].text`, with no reasoning
/// and no tool calls.
#[derive(Debug, Default)]
pub struct CompletionDecoder {
    id: Option<String>,
    model: Option<String>,
    blocks: Blocks,
    /// The position of the text block, once opened.
    text_at: Option<usize>,
    finish_reason: Option<String>,
    usage: Usage,
}

impl CompletionDecoder {
    fn text(&mut self, text: &str, emit: &mut dyn FnMut(StreamEvent)) -> Result<(), Error> {
        if text.is_empty() {
            return Ok(());
        }
        let index = if let Some(index) = self.text_at {
            index
        } else {
            let index = self.blocks.open(Partial::Text(String::new()), emit);
            self.text_at = Some(index);
            index
        };
        self.blocks.text(index, text, emit)
    }
}

impl Decode for CompletionDecoder {
    fn event(
        &mut self,
        event: sse::Event,
        emit: &mut dyn FnMut(StreamEvent),
    ) -> Result<bool, Error> {
        let data = event.data.trim();
        if data == "[DONE]" {
            return Ok(true);
        }
        let chunk: Chunk = serde_json::from_str(data)
            .map_err(|error| Error::Protocol(format!("cannot parse a chunk: {error}")))?;
        if let Some(error) = chunk.error {
            return Err(Error::Stream {
                kind: error.kind(),
                message: error.message.unwrap_or_default(),
            });
        }
        if self.id.is_none() {
            self.id = chunk.id;
        }
        if let Some(model) = chunk.model.filter(|model| !model.is_empty())
            && self.model.is_none()
        {
            emit(StreamEvent::Started {
                model: model.clone(),
            });
            self.model = Some(model);
        }
        if let Some(choice) = chunk.choices.unwrap_or_default().into_iter().next() {
            if let Some(text) = choice.text {
                self.text(&text, emit)?;
            }
            if choice.finish_reason.is_some() {
                self.finish_reason = choice.finish_reason;
            }
        }
        if let Some(usage) = chunk.usage {
            let details = usage.prompt_tokens_details;
            let cached = details.as_ref().and_then(|d| d.cached_tokens).unwrap_or(0);
            let written = details
                .as_ref()
                .and_then(|d| d.cache_write_tokens)
                .unwrap_or(0);
            self.usage = Usage {
                input: usage
                    .prompt_tokens
                    .unwrap_or(0)
                    .saturating_sub(cached.saturating_add(written)),
                output: usage.completion_tokens.unwrap_or(0),
                cache_read: cached,
                cache_write: written,
            };
        }
        Ok(false)
    }

    fn finish(self, complete: bool, emit: &mut dyn FnMut(StreamEvent)) -> Result<Response, Error> {
        if !complete && self.finish_reason.is_none() {
            return Err(Error::Truncated(
                "the completion closed before a finish reason or `[DONE]`".to_owned(),
            ));
        }
        let stop_reason = match self.finish_reason.as_deref() {
            Some("stop") => StopReason::EndTurn,
            Some("length") => StopReason::MaxTokens,
            Some(other) => StopReason::Other(other.to_owned()),
            None => StopReason::Other("unspecified".to_owned()),
        };
        Ok(Response {
            provider: None,
            id: self.id,
            model: self.model.unwrap_or_default(),
            content: self.blocks.finish(emit)?,
            stop_reason,
            usage: self.usage,
        })
    }
}

impl Decode for Decoder {
    fn event(
        &mut self,
        event: sse::Event,
        emit: &mut dyn FnMut(StreamEvent),
    ) -> Result<bool, Error> {
        let data = event.data.trim();
        if data == "[DONE]" {
            return Ok(true);
        }
        let chunk: Chunk = serde_json::from_str(data)
            .map_err(|error| Error::Protocol(format!("cannot parse a chunk: {error}")))?;
        if let Some(error) = chunk.error {
            return Err(Error::Stream {
                kind: error.kind(),
                message: error.message.unwrap_or_default(),
            });
        }
        if self.id.is_none() {
            self.id = chunk.id;
        }
        if let Some(model) = chunk.model.filter(|model| !model.is_empty())
            && self.model.is_none()
        {
            emit(StreamEvent::Started {
                model: model.clone(),
            });
            self.model = Some(model);
        }
        let first_choice = chunk.choices.unwrap_or_default().into_iter().next();
        if let Some(choice) = first_choice {
            if let Some(delta) = choice.delta {
                let reasoning = delta.reasoning_content.or_else(|| {
                    delta
                        .reasoning
                        .as_ref()
                        .and_then(Value::as_str)
                        .map(str::to_owned)
                });
                if let Some(text) = reasoning.filter(|text| !text.is_empty()) {
                    self.append(Channel::Thinking, &text, emit)?;
                }
                let mut parts = Vec::new();
                if let Some(content) = &delta.content {
                    content_parts(content, Channel::Text, &mut parts);
                }
                for (channel, text) in parts {
                    self.append(channel, text, emit)?;
                }
                for call in delta.tool_calls.unwrap_or_default() {
                    self.tool_call(call, emit)?;
                }
            }
            if choice.finish_reason.is_some() {
                self.finish_reason = choice.finish_reason;
            }
        }
        if let Some(usage) = chunk.usage {
            let details = usage.prompt_tokens_details;
            let cached = details.as_ref().and_then(|d| d.cached_tokens).unwrap_or(0);
            let written = details
                .as_ref()
                .and_then(|d| d.cache_write_tokens)
                .unwrap_or(0);
            // Both are parts of the prompt, so plain input is what is left of it.
            self.usage = Usage {
                input: usage
                    .prompt_tokens
                    .unwrap_or(0)
                    .saturating_sub(cached.saturating_add(written)),
                output: usage.completion_tokens.unwrap_or(0),
                cache_read: cached,
                cache_write: written,
            };
        }
        Ok(false)
    }

    fn finish(self, complete: bool, emit: &mut dyn FnMut(StreamEvent)) -> Result<Response, Error> {
        if !complete && self.finish_reason.is_none() {
            return Err(Error::Truncated(
                "the connection closed before a finish reason or `[DONE]`".to_owned(),
            ));
        }
        let stop_reason = match self.finish_reason.as_deref() {
            Some("stop") => StopReason::EndTurn,
            Some("length") => StopReason::MaxTokens,
            Some("tool_calls" | "function_call") => StopReason::ToolUse,
            Some("content_filter") => StopReason::ContentFilter,
            Some(other) => StopReason::Other(other.to_owned()),
            None => StopReason::Other("unspecified".to_owned()),
        };
        Ok(Response {
            provider: None,
            id: self.id,
            model: self.model.unwrap_or_default(),
            content: self.blocks.finish(emit)?,
            stop_reason,
            usage: self.usage,
        })
    }
}

#[cfg(test)]
mod fast_tests {
    use super::*;

    fn request(model: &str) -> Request {
        Request {
            model: model.to_owned(),
            system: Vec::new(),
            messages: Vec::new(),
            tools: Vec::new(),
            max_tokens: None,
            default_max_tokens: None,
        }
    }

    #[test]
    fn a_cache_write_is_counted_apart_from_plain_input() {
        let stream = concat!(
            r#"data: {"choices":[{"delta":{"content":"ok"},"finish_reason":"stop"}]}"#,
            "\n\n",
            r#"data: {"choices":[],"usage":{"prompt_tokens":100,"completion_tokens":2,"prompt_tokens_details":{"cached_tokens":60,"cache_write_tokens":30}}}"#,
            "\n\n",
            "data: [DONE]\n\n",
        );
        let usage = crate::decode(Decoder::default(), stream.as_bytes(), &mut |_| {})
            .expect("a reply")
            .usage;
        assert_eq!(
            (usage.input, usage.cache_read, usage.cache_write),
            (10, 60, 30)
        );
    }

    #[test]
    fn a_client_that_names_no_model_sends_no_model_and_no_effort_for_one() {
        let mut config = Config::new("http://127.0.0.1:1/v1", None);
        config.effort = Some(crate::effort::Effort::High);
        config.omit_model = true;
        let client = Client::new(reqwest::Client::new(), config.clone());
        let routed = client.request_body(&request("auto"), &HashMap::new());
        assert!(
            routed.get("model").is_none(),
            "a router chooses the model: {routed}"
        );
        assert!(
            routed.get("reasoning_effort").is_none(),
            "and the effort for a model it has not chosen: {routed}"
        );
        assert_eq!(routed["stream"], true);

        // Every other request names its model, as before.
        config.omit_model = false;
        let named = Client::new(reqwest::Client::new(), config)
            .request_body(&request("gpt-4o"), &HashMap::new());
        assert_eq!(named["model"], "gpt-4o");
    }

    #[test]
    fn an_uploaded_image_is_referenced_by_id() {
        let mut uploads = HashMap::new();
        uploads.insert("iVBORw0K".to_owned(), "img_abc".to_owned());
        let request = Request {
            model: "gpt-5.4".to_owned(),
            messages: vec![Message::User {
                content: vec![
                    ContentBlock::Text {
                        text: "What is this?".to_owned(),
                    },
                    ContentBlock::Image {
                        media_type: "image/png".to_owned(),
                        data: "iVBORw0K".to_owned(),
                    },
                ],
            }],
            ..Request::default()
        };
        let client = Client::new(
            reqwest::Client::new(),
            Config::new("http://127.0.0.1:1/v1", None),
        );
        let body = client.request_body(&request, &uploads);
        assert_eq!(
            body["messages"][0]["content"][1],
            json!({"type": "image_file", "image_file": {"file_id": "img_abc"}})
        );
    }

    #[test]
    fn only_the_body_capped_gateway_is_sent_uploads() {
        assert!(
            Config::new("https://api.cheaperinference.com/v1", None).upload_images,
            "cheaperinference's ceiling is below one base64 image"
        );
        assert!(!Config::new("https://api.openai.com/v1", None).upload_images);
    }

    #[test]
    fn a_client_asks_for_the_fast_tier_only_while_its_own_switch_is_on() {
        let config = Config::new("http://127.0.0.1:1/v1", None);
        let ours = config.fast.clone();
        let client = Client::new(reqwest::Client::new(), config.clone());
        // Another session's client: its own switch, not the one the first two share.
        let mut other = config;
        other.fast = crate::speed::Switch::default();
        let other = Client::new(reqwest::Client::new(), other);

        let tier = |client: &Client, model: &str| {
            client.request_body(&request(model), &HashMap::new())["service_tier"].clone()
        };
        assert!(
            tier(&client, "gpt-5").is_null(),
            "off until it is turned on"
        );
        ours.set(true);
        assert_eq!(tier(&client, "gpt-5"), "priority");
        assert!(
            tier(&other, "gpt-5").is_null(),
            "another session's switch is its own"
        );
        assert!(
            tier(&client, "deepseek-chat").is_null(),
            "a model with no fast tier is sent nothing"
        );
        ours.set(false);
        assert!(
            tier(&client, "gpt-5").is_null(),
            "and off again, mid-session"
        );
    }
}

#[cfg(test)]
mod replay_tests {
    use super::*;

    fn with_thinking(model: &str) -> Request {
        Request {
            model: model.to_owned(),
            system: Vec::new(),
            messages: vec![
                Message::User {
                    content: vec![ContentBlock::Text {
                        text: "hello".to_owned(),
                    }],
                },
                Message::Assistant {
                    content: vec![
                        ContentBlock::Thinking {
                            thinking: "the user greets me".to_owned(),
                            signature: None,
                        },
                        ContentBlock::Text {
                            text: "hi".to_owned(),
                        },
                    ],
                },
            ],
            tools: Vec::new(),
            max_tokens: None,
            default_max_tokens: None,
        }
    }

    fn replayed(model: &str, url: &str) -> Option<String> {
        let client = Client::new(reqwest::Client::new(), Config::new(url, None));
        client.request_body(&with_thinking(model), &HashMap::new())["messages"]
            .as_array()
            .and_then(|messages| messages.last())
            .and_then(|message| message["reasoning_content"].as_str())
            .map(str::to_owned)
    }

    #[test]
    fn deepseek_v4_gets_its_reasoning_back_whoever_serves_it() {
        // A proxy's address says nothing about the model behind it; the model id does.
        for model in [
            "deepseek-v4.1-flash-1214",
            "cheapinf/deepseek-v4.1-flash-1214",
            "deepseek-v4-flash",
        ] {
            assert_eq!(
                replayed(model, "https://api.cheaperinference.com/v1").as_deref(),
                Some("the user greets me"),
                "{model}"
            );
        }
    }

    #[test]
    fn other_models_behind_other_addresses_are_left_as_they_were() {
        assert_eq!(replayed("gpt-4o", "https://api.openai.com/v1"), None);
        assert_eq!(
            replayed("deepseek-chat", "https://example.invalid/v1"),
            None
        );
        // The address still decides for a server that is DeepSeek's own.
        assert!(replayed("deepseek-chat", "https://api.deepseek.com/v1").is_some());
    }
}
