//! Google's Gemini API (`streamGenerateContent`), natively rather than through its OpenAI
//! compatibility layer, which loses the thought signatures Gemini 3 needs back.
//!
//! A thought signature belongs to the part it came on: the first function call of a step, or
//! the last text. It is kept as a thinking block, tagged `gemini:<origin>@<signature>`, placed
//! just before that part, and sent back on the part that follows it. Other providers never see
//! it: the Anthropic adapter drops signatures with the prefix. Thought summaries arrive as
//! thinking text and are not sent back.
//!
//! A signature is only good for the model that made it: Google answers "Corrupted thought
//! signature" (HTTP 400) to one from another model. So the tag names the origin (the model id;
//! for Antigravity `antigravity/<model>`) and a request sends back only the signatures of its
//! own origin. A call left without one carries [`SKIP_VALIDATION`] on Gemini 3 and later. If
//! Google still refuses a signature, the request is sent once more with none.
//!
//! Function calls have no id on older models; one is made up and not sent back.

use std::collections::HashMap;
use std::fmt;
use std::sync::atomic::{AtomicU64, Ordering};

use serde_json::{Map, Value, json};

use crate::blocks::{Blocks, Partial};
use crate::http::{self, Decode, RetryPolicy};
use crate::{
    ContentBlock, Error, Message, Request, Response, StopReason, StreamEvent, Usage, note_text, sse,
};

/// Google's endpoint.
pub const API_URL: &str = "https://generativelanguage.googleapis.com/v1beta";
/// What starts a Gemini thought signature kept in a thinking block.
pub const SIGNATURE_PREFIX: &str = "gemini:";
/// What starts a function call id made up here.
const MADE_UP: &str = "gemini_call_";

/// How to reach the Gemini API.
#[derive(Clone)]
pub struct Config {
    /// The key, sent as `x-goog-api-key`.
    pub api_key: String,
    /// The base URL, including the version path.
    pub base_url: String,
    /// How hard the model thinks (`thinkingConfig`); `None` leaves it to the model.
    pub effort: Option<crate::effort::Effort>,
    /// When to retry failed requests.
    pub retry: RetryPolicy,
}

impl Config {
    /// Google's endpoint, or `base_url`.
    #[must_use]
    pub fn new(api_key: impl Into<String>, base_url: Option<String>) -> Self {
        Self {
            api_key: api_key.into(),
            base_url: base_url.unwrap_or_else(|| API_URL.to_owned()),
            effort: None,
            retry: RetryPolicy::default(),
        }
    }
}

impl fmt::Debug for Config {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Config")
            .field("api_key", &"<redacted>")
            .field("base_url", &self.base_url)
            .field("effort", &self.effort)
            .field("retry", &self.retry)
            .finish()
    }
}

/// A Gemini client.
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
        let model = request.model.trim_start_matches("models/");
        match self.send(request, Signatures::From(model), on_event).await {
            Err(error) if refused_signature(&error) => {
                tracing::warn!(kind = "signatures_stripped", model = %model);
                self.send(request, Signatures::Strip, on_event).await
            }
            other => other,
        }
    }

    async fn send(
        &self,
        request: &Request,
        signatures: Signatures<'_>,
        on_event: &mut (dyn FnMut(StreamEvent) + Send),
    ) -> Result<Response, Error> {
        let body = serde_json::to_vec(&Self::body_with(request, self.config.effort, signatures))
            .map_err(|error| Error::Encode(error.to_string()))?;
        let model = request.model.trim_start_matches("models/");
        let url = format!(
            "{}/models/{model}:streamGenerateContent?alt=sse",
            self.config.base_url.trim_end_matches('/')
        );
        let build = || {
            self.http
                .post(&url)
                .header("content-type", "application/json")
                .header("x-goog-api-key", &self.config.api_key)
                .body(body.clone())
        };
        http::stream(
            self.config.retry,
            build,
            || Decoder::for_origin(model),
            on_event,
        )
        .await
    }

    /// The JSON body sent for `request`, thinking as hard as `effort` says on a model that takes
    /// a thinking setting.
    #[must_use]
    pub fn body(request: &Request, effort: Option<crate::effort::Effort>) -> Value {
        let model = request.model.trim_start_matches("models/");
        Self::body_with(request, effort, Signatures::From(model))
    }

    /// [`Client::body`] sending back the thought signatures `signatures` allows.
    pub(crate) fn body_with(
        request: &Request,
        effort: Option<crate::effort::Effort>,
        signatures: Signatures<'_>,
    ) -> Value {
        let mut body = Map::new();
        body.insert(
            "contents".to_owned(),
            contents(&request.messages, takes_level(&request.model), signatures).into(),
        );
        if !request.system.is_empty() {
            body.insert(
                "systemInstruction".to_owned(),
                json!({"parts": [{"text": request.system.join("\n\n")}]}),
            );
        }
        if !request.tools.is_empty() {
            let declarations: Vec<Value> = request
                .tools
                .iter()
                .map(|tool| {
                    json!({
                        "name": tool.name,
                        "description": tool.description,
                        "parametersJsonSchema": tool.input_schema,
                    })
                })
                .collect();
            body.insert(
                "tools".to_owned(),
                json!([{"functionDeclarations": declarations}]),
            );
        }
        let mut generation = Map::new();
        if let Some(max) = request.output_limit() {
            generation.insert("maxOutputTokens".to_owned(), max.into());
        }
        if thinks(&request.model) {
            let mut thinking = Map::new();
            thinking.insert("includeThoughts".to_owned(), true.into());
            if let Some(effort) = effort {
                // Gemini 3 takes a level; 2.5 takes a budget. Both are what the same level
                // means there.
                if takes_level(&request.model) {
                    if let Some(level) = effort.spelling(crate::effort::Api::Gemini) {
                        thinking.insert("thinkingLevel".to_owned(), level.into());
                    }
                } else if let Some(budget) = effort.thinking_budget() {
                    // 2.5 Pro takes 128 to 32768 and cannot switch thinking off; 2.5 Flash takes
                    // 0 to 24576. A request outside the range is a 400, whatever the level.
                    let pro = request.model.contains("pro");
                    let (least, most) = if pro { (128, 0x8000) } else { (0, 24_576) };
                    thinking.insert(
                        "thinkingBudget".to_owned(),
                        budget.clamp(least, most).into(),
                    );
                }
            }
            generation.insert("thinkingConfig".to_owned(), Value::Object(thinking));
        }
        if !generation.is_empty() {
            body.insert("generationConfig".to_owned(), Value::Object(generation));
        }
        Value::Object(body)
    }
}

/// Whether `model` thinks, and so takes a thinking configuration: Gemini 2.5 and later.
fn thinks(model: &str) -> bool {
    let model = model.trim_start_matches("models/");
    model.starts_with("gemini-")
        && !model.starts_with("gemini-1")
        && !model.starts_with("gemini-2.0")
}

/// Whether `model` takes `thinkingLevel` rather than `thinkingBudget`: Gemini 3 and later.
fn takes_level(model: &str) -> bool {
    let model = model.trim_start_matches("models/");
    let Some(version) = model.strip_prefix("gemini-") else {
        return false;
    };
    let major: u32 = version
        .split(|c: char| !c.is_ascii_digit())
        .next()
        .unwrap_or_default()
        .parse()
        .unwrap_or_default();
    major >= 3
}

/// The conversation as Gemini contents.
fn contents(
    messages: &[Message],
    needs_signatures: bool,
    signatures: Signatures<'_>,
) -> Vec<Value> {
    let names: HashMap<&str, &str> = messages
        .iter()
        .filter_map(|message| match message {
            Message::Assistant { content } => Some(content),
            Message::User { .. } => None,
        })
        .flatten()
        .filter_map(|block| match block {
            ContentBlock::ToolUse { id, name, .. } => Some((id.as_str(), name.as_str())),
            _ => None,
        })
        .collect();
    messages
        .iter()
        .filter_map(|message| {
            let (role, parts) = match message {
                Message::User { content } => ("user", user_parts(content, &names)),
                Message::Assistant { content } => {
                    ("model", model_parts(content, needs_signatures, signatures))
                }
            };
            (!parts.is_empty()).then(|| json!({"role": role, "parts": parts}))
        })
        .collect()
}

fn user_parts(content: &[ContentBlock], names: &HashMap<&str, &str>) -> Vec<Value> {
    let mut parts = Vec::new();
    for block in content {
        if let ContentBlock::ToolResult {
            tool_use_id,
            content,
            is_error,
        } = block
        {
            let mut response = json!({
                "name": names.get(tool_use_id.as_str()).copied().unwrap_or("tool"),
                "response": {if *is_error { "error" } else { "output" }: content},
            });
            if !tool_use_id.starts_with(MADE_UP) {
                response["id"] = tool_use_id.clone().into();
            }
            parts.push(json!({"functionResponse": response}));
        }
    }
    for block in content {
        match block {
            ContentBlock::Text { text } => parts.push(json!({"text": text})),
            ContentBlock::Image { media_type, data } => {
                parts.push(json!({"inlineData": {"mimeType": media_type, "data": data}}));
            }
            ContentBlock::Note { source, text, .. } => {
                parts.push(json!({"text": note_text(source, text)}));
            }
            _ => {}
        }
    }
    parts
}

/// Which stored thought signatures a request sends back.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Signatures<'a> {
    /// Those that this origin made.
    From(&'a str),
    /// None: for a request Google refused over a signature.
    Strip,
}

/// The stored form of `signature`, made by `origin`.
fn tagged_signature(origin: &str, signature: &str) -> String {
    format!("{SIGNATURE_PREFIX}{origin}@{signature}")
}

/// The Base64 a stored Gemini signature sends. `None` for a signature another provider made, one
/// another model made (Google refuses it as corrupt), an empty one, and one saved before the tag
/// named an origin (`gemini:<Base64>`, possibly two glued together, so no way to tell which model
/// made it).
fn wire_signature<'a>(stored: &'a str, signatures: Signatures<'_>) -> Option<&'a str> {
    let Signatures::From(origin) = signatures else {
        return None;
    };
    let (from, signature) = stored.strip_prefix(SIGNATURE_PREFIX)?.split_once('@')?;
    (from == origin && !signature.is_empty()).then_some(signature)
}

/// Whether `error` is Google refusing a thought signature.
pub(crate) fn refused_signature(error: &Error) -> bool {
    matches!(error, Error::Api(api)
        if api.status == 400 && api.message.to_ascii_lowercase().contains("signature"))
}

/// What Gemini 3 takes in place of a signature the call never had.
const SKIP_VALIDATION: &str = "skip_thought_signature_validator";

/// The model's turn as Gemini parts. With `needs_signatures` (Gemini 3), a function call that has
/// no thought signature of its own, because another provider made it, carries the documented
/// placeholder that skips the check: Gemini 3 answers a 400 to a call in the history without one.
fn model_parts(
    content: &[ContentBlock],
    needs_signatures: bool,
    signatures: Signatures<'_>,
) -> Vec<Value> {
    let mut parts: Vec<Value> = Vec::new();
    let mut pending: Option<&str> = None;
    for block in content {
        let mut part = match block {
            ContentBlock::Thinking {
                signature: Some(signature),
                ..
            } => {
                if let Some(signature) = wire_signature(signature, signatures) {
                    pending = Some(signature);
                }
                continue;
            }
            ContentBlock::Text { text } => json!({"text": text}),
            ContentBlock::ToolUse {
                id,
                name,
                input,
                input_error,
            } => {
                let args = if input_error.is_some() {
                    json!({})
                } else {
                    input.clone()
                };
                let mut call = json!({"name": name, "args": args});
                if !id.starts_with(MADE_UP) {
                    call["id"] = id.clone().into();
                }
                json!({"functionCall": call})
            }
            _ => continue,
        };
        if let Some(signature) = pending.take() {
            part["thoughtSignature"] = signature.into();
        } else if needs_signatures && part.get("functionCall").is_some() {
            part["thoughtSignature"] = SKIP_VALIDATION.into();
        }
        parts.push(part);
    }
    if let Some(signature) = pending {
        match parts.last_mut() {
            Some(last) if last.get("thoughtSignature").is_none() => {
                last["thoughtSignature"] = signature.into();
            }
            _ => parts.push(json!({"text": "", "thoughtSignature": signature})),
        }
    }
    parts
}

/// A unique id for a function call that came without one.
fn made_up_id() -> String {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let millis = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |since| since.as_millis());
    format!("{MADE_UP}{millis}_{}", NEXT.fetch_add(1, Ordering::Relaxed))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Channel {
    Text,
    Thought,
}

/// Decodes a Gemini event stream: each event is a whole `GenerateContentResponse`.
#[derive(Debug, Default)]
pub struct Decoder {
    /// What the thought signatures it keeps are tagged with: who made them.
    origin: String,
    id: Option<String>,
    model: Option<String>,
    blocks: Blocks,
    open: Option<(Channel, usize)>,
    calls: usize,
    finish_reason: Option<String>,
    usage: Usage,
}

impl Decoder {
    /// A decoder whose thought signatures are tagged as `origin`'s.
    #[must_use]
    pub fn for_origin(origin: &str) -> Self {
        Self {
            origin: origin.to_owned(),
            ..Self::default()
        }
    }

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
                    Channel::Thought => Partial::Thinking {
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
            Channel::Thought => self.blocks.thinking(index, text, emit),
        }
    }

    /// Keeps `signature` before the part that comes next.
    fn signature(
        &mut self,
        signature: &str,
        emit: &mut dyn FnMut(StreamEvent),
    ) -> Result<(), Error> {
        let signature = tagged_signature(&self.origin, signature);
        // A signature belongs to the part it came on, and two never share a block: appending
        // one to another glues two Base64 strings with the tag between them.
        if let Some((Channel::Thought, index)) = self.open
            && !self.blocks.has_signature(index)
        {
            return self.blocks.signature(index, &signature);
        }
        self.close_open(emit)?;
        let index = self.blocks.open(
            Partial::Thinking {
                text: String::new(),
                signature: Some(signature),
            },
            emit,
        );
        self.blocks.close(index, emit)
    }

    fn part(&mut self, part: &Value, emit: &mut dyn FnMut(StreamEvent)) -> Result<(), Error> {
        let signature = part["thoughtSignature"].as_str();
        if let Some(call) = part.get("functionCall") {
            self.close_open(emit)?;
            if let Some(signature) = signature {
                self.signature(signature, emit)?;
            }
            let index = self.blocks.open(
                Partial::ToolUse {
                    id: call["id"].as_str().map_or_else(made_up_id, str::to_owned),
                    name: call["name"].as_str().unwrap_or("").to_owned(),
                    json: String::new(),
                    initial: call.get("args").cloned().unwrap_or_else(|| json!({})),
                },
                emit,
            );
            self.calls += 1;
            return self.blocks.close(index, emit);
        }
        let text = part["text"].as_str().unwrap_or("");
        let channel = if part["thought"] == true {
            Channel::Thought
        } else {
            Channel::Text
        };
        match signature {
            // On a thought, the signature goes with it; on text, before it.
            Some(signature) if channel == Channel::Thought => {
                if !text.is_empty() {
                    self.append(channel, text, emit)?;
                }
                self.signature(signature, emit)
            }
            Some(signature) => {
                if text.is_empty() {
                    self.signature(signature, emit)
                } else {
                    self.close_open(emit)?;
                    self.signature(signature, emit)?;
                    self.append(channel, text, emit)
                }
            }
            None if text.is_empty() => Ok(()),
            None => self.append(channel, text, emit),
        }
    }
}

/// A provider error, with Google's statuses named as the retry logic knows them.
fn stream_error(error: &Value) -> Error {
    let status = error["status"].as_str().unwrap_or("error");
    let kind = match status {
        "UNAVAILABLE" | "INTERNAL" | "DEADLINE_EXCEEDED" => "api_error",
        "RESOURCE_EXHAUSTED" => "rate_limit_error",
        other => other,
    };
    Error::Stream {
        kind: kind.to_owned(),
        message: error["message"].as_str().unwrap_or("").to_owned(),
    }
}

impl Decode for Decoder {
    fn event(
        &mut self,
        event: sse::Event,
        emit: &mut dyn FnMut(StreamEvent),
    ) -> Result<bool, Error> {
        let chunk: Value = serde_json::from_str(event.data.trim())
            .map_err(|error| Error::Protocol(format!("cannot parse a chunk: {error}")))?;
        if let Some(error) = chunk.get("error") {
            return Err(stream_error(error));
        }
        if self.id.is_none() {
            self.id = chunk["responseId"].as_str().map(str::to_owned);
        }
        if self.model.is_none()
            && let Some(model) = chunk["modelVersion"].as_str().filter(|m| !m.is_empty())
        {
            emit(StreamEvent::Started {
                model: model.to_owned(),
            });
            self.model = Some(model.to_owned());
        }
        let candidate = &chunk["candidates"][0];
        for part in candidate["content"]["parts"]
            .as_array()
            .into_iter()
            .flatten()
        {
            self.part(part, emit)?;
        }
        if let Some(reason) = candidate["finishReason"].as_str() {
            self.finish_reason = Some(reason.to_owned());
        } else if chunk["promptFeedback"]["blockReason"].is_string() {
            self.finish_reason = Some("PROMPT_BLOCKED".to_owned());
        }
        let usage = &chunk["usageMetadata"];
        if usage.is_object() {
            let count = |field: &str| usage[field].as_u64().unwrap_or(0);
            let cached = count("cachedContentTokenCount");
            self.usage = Usage {
                input: count("promptTokenCount").saturating_sub(cached),
                output: count("candidatesTokenCount") + count("thoughtsTokenCount"),
                cache_read: cached,
                cache_write: 0,
            };
        }
        Ok(self.finish_reason.is_some())
    }

    fn finish(self, complete: bool, emit: &mut dyn FnMut(StreamEvent)) -> Result<Response, Error> {
        if !complete && self.finish_reason.is_none() {
            return Err(Error::Truncated(
                "the connection closed before a finish reason".to_owned(),
            ));
        }
        let stop_reason = match self.finish_reason.as_deref() {
            Some("STOP") if self.calls > 0 => StopReason::ToolUse,
            Some("STOP") => StopReason::EndTurn,
            Some("MAX_TOKENS") => StopReason::MaxTokens,
            Some(
                "SAFETY" | "RECITATION" | "BLOCKLIST" | "PROHIBITED_CONTENT" | "SPII"
                | "IMAGE_SAFETY" | "PROMPT_BLOCKED",
            ) => StopReason::ContentFilter,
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
mod tests {
    use super::*;
    use crate::{ToolSpec, decode};

    fn chunks(chunks: &[Value]) -> String {
        chunks
            .iter()
            .map(|chunk| format!("data: {chunk}\r\n\r\n"))
            .collect::<Vec<_>>()
            .concat()
    }

    #[test]
    fn thoughts_text_and_a_signed_call_decode_in_order() {
        let stream = chunks(&[
            json!({"candidates": [{"content": {"role": "model", "parts": [{"text": "Look at ", "thought": true}]}}], "modelVersion": "gemini-3-pro", "responseId": "r1"}),
            json!({"candidates": [{"content": {"role": "model", "parts": [{"text": "the file.", "thought": true}]}}]}),
            json!({"candidates": [{"content": {"role": "model", "parts": [{"text": "Reading."}, {"functionCall": {"name": "read", "args": {"path": "a.rs"}}, "thoughtSignature": "SIG"}]}, "finishReason": "STOP"}], "usageMetadata": {"promptTokenCount": 100, "cachedContentTokenCount": 60, "candidatesTokenCount": 10, "thoughtsTokenCount": 5}}),
        ]);
        let response = decode(
            Decoder::for_origin("gemini-3-pro"),
            stream.as_bytes(),
            &mut |_| {},
        )
        .expect("reply");
        assert_eq!(response.model, "gemini-3-pro");
        assert_eq!(response.stop_reason, StopReason::ToolUse);
        assert_eq!(
            response.usage,
            Usage {
                input: 40,
                output: 15,
                cache_read: 60,
                cache_write: 0
            }
        );
        let [thought, text, signed, call] = response.content.as_slice() else {
            panic!("{:#?}", response.content);
        };
        assert_eq!(
            thought,
            &ContentBlock::Thinking {
                thinking: "Look at the file.".to_owned(),
                signature: None
            }
        );
        assert_eq!(
            text,
            &ContentBlock::Text {
                text: "Reading.".to_owned()
            }
        );
        assert_eq!(
            signed,
            &ContentBlock::Thinking {
                thinking: String::new(),
                signature: Some("gemini:gemini-3-pro@SIG".to_owned())
            }
        );
        let ContentBlock::ToolUse {
            id, name, input, ..
        } = call
        else {
            panic!("a call");
        };
        assert!(id.starts_with(MADE_UP));
        assert_eq!((name.as_str(), input), ("read", &json!({"path": "a.rs"})));

        // Sent back: thoughts dropped, the signature on the call, no made-up id.
        let request = Request {
            model: "gemini-3-pro".to_owned(),
            system: vec!["rules".to_owned()],
            messages: vec![
                Message::user_text("Read a.rs."),
                Message::Assistant {
                    content: response.content.clone(),
                },
                Message::User {
                    content: vec![ContentBlock::ToolResult {
                        tool_use_id: id.clone(),
                        content: "fn main() {}".to_owned(),
                        is_error: false,
                    }],
                },
            ],
            tools: vec![ToolSpec {
                name: "read".to_owned(),
                description: "Read a file.".to_owned(),
                input_schema: json!({"type": "object"}),
            }],
            max_tokens: Some(2000),
            default_max_tokens: None,
        };
        let body = Client::body(&request, None);
        assert_eq!(
            body["contents"],
            json!([
                {"role": "user", "parts": [{"text": "Read a.rs."}]},
                {"role": "model", "parts": [
                    {"text": "Reading."},
                    {"functionCall": {"name": "read", "args": {"path": "a.rs"}}, "thoughtSignature": "SIG"},
                ]},
                {"role": "user", "parts": [
                    {"functionResponse": {"name": "read", "response": {"output": "fn main() {}"}}},
                ]},
            ])
        );
        assert_eq!(
            body["systemInstruction"],
            json!({"parts": [{"text": "rules"}]})
        );
        assert_eq!(
            body["generationConfig"],
            json!({"maxOutputTokens": 2000, "thinkingConfig": {"includeThoughts": true}})
        );
        assert_eq!(body["tools"][0]["functionDeclarations"][0]["name"], "read");
    }

    #[test]
    fn effort_becomes_a_level_on_3_and_a_budget_on_2_5() {
        let request = |model: &str| Request {
            model: model.to_owned(),
            messages: vec![Message::user_text("hi")],
            ..Request::default()
        };
        let level = Client::body(&request("gemini-3-pro"), Some(crate::effort::Effort::XHigh));
        assert_eq!(
            level["generationConfig"]["thinkingConfig"],
            json!({"includeThoughts": true, "thinkingLevel": "high"}),
            "3 takes a level, and xhigh is the highest it has"
        );
        let budget = Client::body(
            &request("gemini-2.5-flash"),
            Some(crate::effort::Effort::Low),
        );
        assert_eq!(
            budget["generationConfig"]["thinkingConfig"],
            json!({"includeThoughts": true, "thinkingBudget": 4096}),
            "2.5 takes a budget"
        );
        let none = Client::body(&request("gemini-3-pro"), None);
        assert_eq!(
            none["generationConfig"]["thinkingConfig"],
            json!({"includeThoughts": true}),
            "nothing said: the model decides"
        );
    }

    #[test]
    fn a_call_another_provider_made_gets_the_placeholder_signature_on_gemini_3_only() {
        let call = [ContentBlock::ToolUse {
            id: "toolu_1".to_owned(),
            name: "read".to_owned(),
            input: json!({"path": "a.rs"}),
            input_error: None,
        }];
        let gemini_3 = model_parts(&call, true, Signatures::From("m"));
        assert_eq!(gemini_3[0]["thoughtSignature"], SKIP_VALIDATION);
        let older = model_parts(&call, false, Signatures::From("m"));
        assert!(older[0].get("thoughtSignature").is_none());
    }

    #[test]
    fn two_signed_thoughts_keep_a_signature_each() {
        let stream = chunks(&[
            json!({"candidates": [{"content": {"role": "model", "parts": [{"text": "One.", "thought": true, "thoughtSignature": "AAA="}]}}]}),
            json!({"candidates": [{"content": {"role": "model", "parts": [{"text": "Two.", "thought": true, "thoughtSignature": "BBB="}]}}]}),
            json!({"candidates": [{"content": {"role": "model", "parts": [{"functionCall": {"name": "read", "args": {}}, "thoughtSignature": "CCC="}]}, "finishReason": "STOP"}]}),
        ]);
        let response =
            decode(Decoder::for_origin("m"), stream.as_bytes(), &mut |_| {}).expect("reply");
        let signatures: Vec<&str> = response
            .content
            .iter()
            .filter_map(|block| match block {
                ContentBlock::Thinking {
                    signature: Some(signature),
                    ..
                } => Some(signature.as_str()),
                _ => None,
            })
            .collect();
        assert_eq!(
            signatures,
            ["gemini:m@AAA=", "gemini:m@BBB=", "gemini:m@CCC="]
        );
    }

    /// A turn with a thought signature, then a function call.
    fn signed_turn(stored: &str) -> Vec<ContentBlock> {
        vec![
            ContentBlock::Thinking {
                thinking: "thought".to_owned(),
                signature: Some(stored.to_owned()),
            },
            ContentBlock::ToolUse {
                id: "call_1".to_owned(),
                name: "read".to_owned(),
                input: json!({}),
                input_error: None,
            },
        ]
    }

    #[test]
    fn a_signature_goes_back_only_to_the_model_that_made_it() {
        let turn = signed_turn("gemini:gemini-3-pro@AAA=");
        let same = model_parts(&turn, true, Signatures::From("gemini-3-pro"));
        assert_eq!(same[0]["thoughtSignature"], "AAA=");
        // Another model refuses it as corrupt: the call carries the placeholder instead.
        let other = model_parts(&turn, true, Signatures::From("gemini-4-neon-medium"));
        assert_eq!(other[0]["thoughtSignature"], SKIP_VALIDATION);
        // The same model name behind another provider is another origin too.
        let antigravity = model_parts(&turn, true, Signatures::From("antigravity/gemini-3-pro"));
        assert_eq!(antigravity[0]["thoughtSignature"], SKIP_VALIDATION);
        let stripped = model_parts(&turn, true, Signatures::Strip);
        assert_eq!(stripped[0]["thoughtSignature"], SKIP_VALIDATION);
    }

    #[test]
    fn a_signature_saved_without_an_origin_is_not_sent() {
        for stored in [
            "gemini:AAA=",
            "gemini:AAA=gemini:BBB=",
            "gemini:",
            "gemini:m@",
            "c2ln",
        ] {
            assert_eq!(
                wire_signature(stored, Signatures::From("m")),
                None,
                "{stored}"
            );
        }
        let text = [
            ContentBlock::Thinking {
                thinking: String::new(),
                signature: Some("gemini:AAA=".to_owned()),
            },
            ContentBlock::Text {
                text: "Done.".to_owned(),
            },
        ];
        assert_eq!(
            model_parts(&text, true, Signatures::From("m")),
            [json!({"text": "Done."})]
        );
    }

    #[test]
    fn only_a_400_about_a_signature_is_retried_without_them() {
        let api = |status, message: &str| {
            Error::Api(crate::ApiError {
                status,
                kind: None,
                message: message.to_owned(),
                request_id: None,
                retry_after: None,
                quota: None,
            })
        };
        assert!(refused_signature(&api(400, "Corrupted thought signature.")));
        assert!(!refused_signature(&api(400, "Unknown name \"foo\"")));
        assert!(!refused_signature(&api(500, "thought signature")));
    }

    #[test]
    fn a_trailing_signature_goes_back_on_the_last_text() {
        let parts = model_parts(
            &[
                ContentBlock::Text {
                    text: "Done.".to_owned(),
                },
                ContentBlock::Thinking {
                    thinking: String::new(),
                    signature: Some("gemini:m@END".to_owned()),
                },
                ContentBlock::Thinking {
                    thinking: "an Anthropic one".to_owned(),
                    signature: Some("c2ln".to_owned()),
                },
            ],
            false,
            Signatures::From("m"),
        );
        assert_eq!(parts, [json!({"text": "Done.", "thoughtSignature": "END"})]);
    }

    #[test]
    fn limits_blocks_and_errors_are_reported() {
        let long = chunks(&[
            json!({"candidates": [{"content": {"parts": [{"text": "Half"}]}, "finishReason": "MAX_TOKENS"}]}),
        ]);
        let response = decode(Decoder::default(), long.as_bytes(), &mut |_| {}).expect("reply");
        assert_eq!(response.stop_reason, StopReason::MaxTokens);

        let blocked = chunks(&[json!({"promptFeedback": {"blockReason": "SAFETY"}})]);
        let response = decode(Decoder::default(), blocked.as_bytes(), &mut |_| {}).expect("reply");
        assert_eq!(response.stop_reason, StopReason::ContentFilter);

        let busy = chunks(&[
            json!({"error": {"code": 503, "message": "overloaded", "status": "UNAVAILABLE"}}),
        ]);
        let error = decode(Decoder::default(), busy.as_bytes(), &mut |_| {}).expect_err("busy");
        assert!(error.is_retryable(), "{error}");

        let cut = chunks(&[json!({"candidates": [{"content": {"parts": [{"text": "Hal"}]}}]})]);
        assert!(matches!(
            decode(Decoder::default(), cut.as_bytes(), &mut |_| {}),
            Err(Error::Truncated(_))
        ));
        assert!(!thinks("gemini-2.0-flash") && thinks("gemini-2.5-pro") && !thinks("gemma-3-27b"));
    }
}
