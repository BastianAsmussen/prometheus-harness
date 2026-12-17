//! The OpenAI Responses API (`/v1/responses`), OpenAI's current API and the only one some of
//! its models (the `-pro` and `codex` ones) answer on.
//!
//! Requests are stateless (`store: false`): the whole conversation goes each time, as with the
//! other adapters. Reasoning summaries arrive as thinking blocks, which are only shown. The
//! reasoning itself arrives as an item with encrypted content, kept verbatim as an opaque block
//! and, where [`Config::replay_reasoning_items`] says so, sent back in its place before the
//! message or call it led to. Tool results have no error flag, so failed ones are prefixed
//! with `Error: `.

use std::collections::HashMap;

use serde_json::{Map, Value, json};

use crate::blocks::{Blocks, Partial};
use crate::http::{self, Decode};
use crate::openai::{Config, joined_text, request_has_images, user_content};
use crate::{ContentBlock, Error, Message, Request, Response, StopReason, StreamEvent, Usage, sse};

const DEFAULT_CODEX_INSTRUCTIONS: &str = "You are Codex, a coding agent based on GPT-5. Help the user with their software engineering tasks.";
const CALL_ID_MAX_LEN: usize = 64;

/// A Responses API client. It takes the same [`Config`] as Chat Completions.
#[derive(Debug, Clone)]
pub struct Client {
    http: reqwest::Client,
    config: Config,
    /// The image ids this client has uploaded, so an image is uploaded once, not every turn.
    uploaded: crate::upload::Cache,
}

impl Client {
    /// At most `retries` retries after a failed attempt.
    pub(crate) const fn set_max_retries(&mut self, retries: u32) {
        self.config.retry.max_retries = retries;
    }

    /// A client for `config`, sharing `http`'s connection pool.
    #[must_use]
    pub fn new(http: reqwest::Client, config: Config) -> Self {
        Self {
            http,
            config,
            uploaded: crate::upload::Cache::default(),
        }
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
        let is_codex = self
            .config
            .base_url
            .to_ascii_lowercase()
            .contains("chatgpt.com/backend-api/codex");
        let is_copilot = self.config.base_url.contains("githubcopilot.com");
        let has_images = request_has_images(request);
        let replay = std::env::var("PROMETHEUS_REPLAY_REASONING")
            .map_or(self.config.replay_reasoning_items, |setting| setting != "0");
        let encode = |uploads: &HashMap<String, String>| {
            let mut body = body_with_options(
                request,
                self.config.effort,
                self.config.omit_max_tokens || is_codex,
                is_codex,
                self.config.fast.on(),
                uploads,
            );
            if replay {
                replay_reasoning(&mut body, request, uploads, is_codex);
            }
            serde_json::to_vec(&body).map_err(|error| Error::Encode(error.to_string()))
        };
        let mut body = encode(&HashMap::new())?;
        if self.config.upload_images && body.len() > crate::upload::MAX_BODY {
            body = encode(&self.uploads(request, body.len()).await?)?;
        }
        let base = self.config.base_url.trim_end_matches('/');
        let url = if base.ends_with("/responses") {
            base.to_owned()
        } else {
            format!("{base}/responses")
        };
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

    /// The JSON body sent for `request`, thinking as hard as `effort` says.
    #[must_use]
    pub fn body(request: &Request, effort: Option<crate::effort::Effort>) -> Value {
        body_with_options(request, effort, false, false, false, &HashMap::new())
    }
}

fn body_with_options(
    request: &Request,
    effort: Option<crate::effort::Effort>,
    omit_max_tokens: bool,
    is_codex: bool,
    fast: bool,
    uploads: &HashMap<String, String>,
) -> Value {
    let mut body = Map::new();
    body.insert("model".to_owned(), request.model.clone().into());
    body.insert("stream".to_owned(), true.into());
    body.insert("store".to_owned(), false.into());
    if let Some(effort) = effort
        .and_then(|effort| effort.spelling_for_model(crate::effort::Api::Responses, &request.model))
    {
        // A summary is what turns the reasoning into the thinking blocks the interface
        // shows; without `auto` the effort would buy thinking nobody can read.
        body.insert(
            "reasoning".to_owned(),
            json!({"effort": effort, "summary": "auto"}),
        );
    }
    if crate::speed::wanted(fast, crate::effort::Api::Responses, &request.model) {
        body.insert("service_tier".to_owned(), "priority".into());
    }
    if !request.system.is_empty() {
        body.insert(
            "instructions".to_owned(),
            request.system.join("\n\n").into(),
        );
    } else if is_codex {
        body.insert("instructions".to_owned(), DEFAULT_CODEX_INSTRUCTIONS.into());
    }
    body.insert("input".to_owned(), input(request, uploads, false).into());
    if !request.tools.is_empty() {
        let tools: Vec<Value> = request
            .tools
            .iter()
            .map(|tool| {
                json!({
                    "type": "function",
                    "name": tool.name,
                    "description": tool.description,
                    "parameters": tool.input_schema,
                    "strict": false,
                })
            })
            .collect();
        body.insert("tools".to_owned(), tools.into());
    }
    if !omit_max_tokens && let Some(max) = request.output_limit() {
        body.insert("max_output_tokens".to_owned(), max.into());
    }
    Value::Object(body)
}

fn normalize_call_id(id: &str) -> String {
    use std::fmt::Write as _;

    use sha2::{Digest as _, Sha256};

    if id.len() <= CALL_ID_MAX_LEN {
        return id.to_owned();
    }
    let digest = Sha256::digest(id.as_bytes());
    let mut hex = String::with_capacity(64);
    for b in digest {
        let _ = write!(hex, "{b:02x}");
    }
    format!("call_{}", &hex[..CALL_ID_MAX_LEN - 5])
}

/// Puts the earlier replies' reasoning items back into `body`. Codex is also asked for the
/// encrypted content by name; elsewhere a request that stores nothing gets it unasked.
fn replay_reasoning(
    body: &mut Value,
    request: &Request,
    uploads: &HashMap<String, String>,
    is_codex: bool,
) {
    body["input"] = input(request, uploads, true).into();
    if is_codex {
        body["include"] = json!(["reasoning.encrypted_content"]);
    }
}

/// The conversation as input items: messages, reasoning (when `reasoning` says to send it),
/// function calls and their outputs, in order.
fn input(request: &Request, uploads: &HashMap<String, String>, reasoning: bool) -> Vec<Value> {
    let mut out = Vec::new();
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
                        let output = if *is_error {
                            format!("Error: {content}")
                        } else {
                            content.clone()
                        };
                        out.push(json!({
                            "type": "function_call_output",
                            "call_id": normalize_call_id(tool_use_id),
                            "output": output,
                        }));
                    }
                }
                if let Some(content) = user_content(content, true, uploads) {
                    out.push(json!({"role": "user", "content": content}));
                }
            }
            Message::Assistant { content } => assistant_items(content, reasoning, &mut out),
        }
    }
    out
}

/// A reply's input items. Its text is one message, unless a reasoning item stands inside it.
fn assistant_items(content: &[ContentBlock], reasoning: bool, out: &mut Vec<Value>) {
    let flush = |blocks: &[ContentBlock], out: &mut Vec<Value>| {
        let text = joined_text(blocks);
        if !text.is_empty() {
            out.push(json!({"role": "assistant", "content": text}));
        }
        out.extend(blocks.iter().filter_map(call_item));
    };
    let mut start = 0;
    for (index, block) in content.iter().enumerate() {
        let ContentBlock::Opaque { value } = block else {
            continue;
        };
        // A reasoning item with nothing after it, as when a reply was cut off, is refused.
        let leads = content[index + 1..].iter().any(|next| {
            matches!(
                next,
                ContentBlock::Text { .. } | ContentBlock::ToolUse { .. }
            )
        });
        if reasoning && leads && block.is_reasoning_item() {
            flush(&content[start..index], out);
            out.push(value.clone());
            start = index + 1;
        }
    }
    flush(&content[start..], out);
}

/// The `function_call` item for a tool call.
fn call_item(block: &ContentBlock) -> Option<Value> {
    let ContentBlock::ToolUse {
        id,
        name,
        input,
        input_error,
    } = block
    else {
        return None;
    };
    let arguments = if input_error.is_some() {
        "{}".to_owned()
    } else {
        input.to_string()
    };
    Some(json!({
        "type": "function_call",
        "call_id": normalize_call_id(id),
        "name": name,
        "arguments": arguments,
    }))
}

/// Which part of an output item a block holds.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Part {
    Text(u64),
    Summary(u64),
    Reasoning(u64),
    Call,
}

/// Decodes a Responses event stream.
#[derive(Debug, Default)]
pub struct Decoder {
    id: Option<String>,
    model: Option<String>,
    blocks: Blocks,
    /// Output index and part to block position.
    open: Vec<(u64, Part, usize)>,
    /// Function calls whose arguments arrived as deltas.
    streamed: Vec<usize>,
    calls: usize,
    /// `completed` or `incomplete`, once the response ended.
    status: Option<String>,
    incomplete: Option<String>,
    usage: Usage,
}

impl Decoder {
    fn started(&mut self, response: &Value, emit: &mut dyn FnMut(StreamEvent)) {
        if self.id.is_none() {
            self.id = response["id"].as_str().map(str::to_owned);
        }
        if self.model.is_none()
            && let Some(model) = response["model"].as_str().filter(|model| !model.is_empty())
        {
            emit(StreamEvent::Started {
                model: model.to_owned(),
            });
            self.model = Some(model.to_owned());
        }
    }

    fn block(&self, output: u64, part: Part) -> Option<usize> {
        self.open
            .iter()
            .find_map(|&(index, known, block)| (index == output && known == part).then_some(block))
    }

    /// Appends `delta` to the text or thinking block for `part`, opening it first.
    fn append(
        &mut self,
        output: u64,
        part: Part,
        delta: &str,
        emit: &mut dyn FnMut(StreamEvent),
    ) -> Result<(), Error> {
        let index = if let Some(index) = self.block(output, part) {
            index
        } else {
            let partial = match part {
                Part::Text(_) => Partial::Text(String::new()),
                _ => Partial::Thinking {
                    text: String::new(),
                    signature: None,
                },
            };
            let index = self.blocks.open(partial, emit);
            self.open.push((output, part, index));
            index
        };
        match part {
            Part::Text(_) => self.blocks.text(index, delta, emit),
            _ => self.blocks.thinking(index, delta, emit),
        }
    }

    fn item_added(&mut self, output: u64, item: &Value, emit: &mut dyn FnMut(StreamEvent)) {
        if item["type"] != "function_call" {
            return;
        }
        let index = self.blocks.open(
            Partial::ToolUse {
                id: item["call_id"]
                    .as_str()
                    .map_or_else(|| format!("call_{output}"), str::to_owned),
                name: item["name"].as_str().unwrap_or("").to_owned(),
                json: String::new(),
                initial: json!({}),
            },
            emit,
        );
        self.open.push((output, Part::Call, index));
        self.calls += 1;
    }

    /// Closes the blocks of output item `output`. A function call whose arguments never came
    /// as deltas gets them from the finished item.
    fn item_done(
        &mut self,
        output: u64,
        item: &Value,
        emit: &mut dyn FnMut(StreamEvent),
    ) -> Result<(), Error> {
        if let Some(index) = self.block(output, Part::Call)
            && !self.streamed.contains(&index)
            && let Some(arguments) = item["arguments"].as_str().filter(|a| !a.is_empty())
        {
            self.blocks.tool_json(index, arguments, emit)?;
        }
        let (done, open): (Vec<_>, Vec<_>) = self
            .open
            .drain(..)
            .partition(|&(index, ..)| index == output);
        self.open = open;
        for (.., block) in done {
            self.blocks.close(block, emit)?;
        }
        // Kept whole, after the summary's block: it goes back exactly as it came.
        if item["type"] == "reasoning" && item["encrypted_content"].is_string() {
            let block = self.blocks.open(
                Partial::Opaque {
                    value: item.clone(),
                    json: String::new(),
                },
                emit,
            );
            self.blocks.close(block, emit)?;
        }
        Ok(())
    }

    fn ended(&mut self, response: &Value) {
        self.status = response["status"].as_str().map(str::to_owned);
        self.incomplete = response["incomplete_details"]["reason"]
            .as_str()
            .map(str::to_owned);
        let usage = &response["usage"];
        let cached = usage["input_tokens_details"]["cached_tokens"]
            .as_u64()
            .unwrap_or(0);
        self.usage = Usage {
            input: usage["input_tokens"]
                .as_u64()
                .unwrap_or(0)
                .saturating_sub(cached),
            output: usage["output_tokens"].as_u64().unwrap_or(0),
            cache_read: cached,
            cache_write: 0,
        };
    }
}

/// A provider error, with OpenAI's codes named as the retry logic knows them.
fn stream_error(error: &Value) -> Error {
    let code = error["code"]
        .as_str()
        .or_else(|| error["type"].as_str())
        .unwrap_or("error");
    let kind = match code {
        "server_error" | "internal_error" => "api_error",
        "rate_limit_exceeded" => "rate_limit_error",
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
        let data = event.data.trim();
        if data == "[DONE]" {
            return Ok(true);
        }
        let value: Value = serde_json::from_str(data)
            .map_err(|error| Error::Protocol(format!("cannot parse an event: {error}")))?;
        let output = value["output_index"].as_u64().unwrap_or(0);
        let delta = value["delta"].as_str().unwrap_or("");
        match value["type"].as_str().unwrap_or("") {
            "response.created" | "response.in_progress" => self.started(&value["response"], emit),
            "response.output_item.added" => self.item_added(output, &value["item"], emit),
            "response.output_text.delta" | "response.refusal.delta" if !delta.is_empty() => {
                let part = Part::Text(value["content_index"].as_u64().unwrap_or(0));
                self.append(output, part, delta, emit)?;
            }
            "response.reasoning_summary_text.delta" if !delta.is_empty() => {
                let part = Part::Summary(value["summary_index"].as_u64().unwrap_or(0));
                self.append(output, part, delta, emit)?;
            }
            "response.reasoning_text.delta" if !delta.is_empty() => {
                let part = Part::Reasoning(value["content_index"].as_u64().unwrap_or(0));
                self.append(output, part, delta, emit)?;
            }
            "response.function_call_arguments.delta" if !delta.is_empty() => {
                if let Some(index) = self.block(output, Part::Call) {
                    self.blocks.tool_json(index, delta, emit)?;
                    if !self.streamed.contains(&index) {
                        self.streamed.push(index);
                    }
                }
            }
            "response.output_item.done" => self.item_done(output, &value["item"], emit)?,
            "response.completed" | "response.incomplete" => {
                self.started(&value["response"], emit);
                self.ended(&value["response"]);
                return Ok(true);
            }
            "response.failed" => return Err(stream_error(&value["response"]["error"])),
            "error" => return Err(stream_error(value.get("error").unwrap_or(&value))),
            _ => {}
        }
        Ok(false)
    }

    fn finish(self, complete: bool, emit: &mut dyn FnMut(StreamEvent)) -> Result<Response, Error> {
        if !complete || self.status.is_none() {
            return Err(Error::Truncated(
                "the connection closed before `response.completed`".to_owned(),
            ));
        }
        let stop_reason = match (self.status.as_deref(), self.incomplete.as_deref()) {
            (Some("incomplete"), Some("max_output_tokens")) => StopReason::MaxTokens,
            (Some("incomplete"), Some("content_filter")) => StopReason::ContentFilter,
            (Some("incomplete"), other) => {
                StopReason::Other(other.unwrap_or("incomplete").to_owned())
            }
            _ if self.calls > 0 => StopReason::ToolUse,
            _ => StopReason::EndTurn,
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

    fn events(lines: &[Value]) -> String {
        lines
            .iter()
            .map(|line| {
                format!(
                    "event: {}\ndata: {line}\n\n",
                    line["type"].as_str().unwrap_or("")
                )
            })
            .collect::<Vec<_>>()
            .concat()
    }

    #[test]
    fn a_reasoning_item_is_kept_and_sent_back_before_the_call_it_led_to() {
        let item =
            json!({"type": "reasoning", "id": "rs_1", "summary": [], "encrypted_content": "x"});
        let stream = events(&[
            json!({"type": "response.output_item.added", "output_index": 0,
                "item": {"type": "reasoning", "id": "rs_1"}}),
            json!({"type": "response.output_item.done", "output_index": 0, "item": item}),
            json!({"type": "response.output_item.added", "output_index": 1,
                "item": {"type": "function_call", "call_id": "c1", "name": "read"}}),
            json!({"type": "response.output_item.done", "output_index": 1,
                "item": {"type": "function_call", "arguments": "{}"}}),
            json!({"type": "response.completed", "response": {"status": "completed"}}),
        ]);
        let reply = decode(Decoder::default(), stream.as_bytes(), &mut |_| {}).expect("a reply");
        let request = |content| Request {
            messages: vec![Message::Assistant { content }],
            ..Request::default()
        };
        let kinds = |request: &Request, replay| -> Vec<String> {
            input(request, &HashMap::new(), replay)
                .iter()
                .map(|item| item["type"].as_str().unwrap_or("message").to_owned())
                .collect()
        };
        let whole = request(reply.content.clone());
        assert_eq!(kinds(&whole, true), ["reasoning", "function_call"]);
        assert_eq!(input(&whole, &HashMap::new(), true)[0], item);
        assert_eq!(kinds(&whole, false), ["function_call"]);
        // No other API is sent the item, as after a switch of model.
        let claude = crate::anthropic::Client::new(
            reqwest::Client::new(),
            crate::anthropic::Config::new("key", None),
        );
        for body in [
            claude.body(&whole),
            crate::openai::Client::body(&whole, None),
        ] {
            assert!(!body.to_string().contains("rs_1"), "{body}");
        }
        // A reply cut off after its reasoning leaves nothing for the item to lead to.
        let cut = request(reply.content[..1].to_vec());
        assert_eq!(kinds(&cut, true), [] as [String; 0]);
    }

    #[test]
    fn only_openais_own_endpoints_are_sent_their_reasoning_back_unasked() {
        let replays = |url: &str| Config::new(url, None).replay_reasoning_items;
        assert!(replays("https://api.openai.com/v1"));
        assert!(replays("https://chatgpt.com/backend-api/codex"));
        assert!(!replays("https://api.x.ai/v1"));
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
        let body = body_with_options(&request, None, false, false, false, &uploads);
        assert_eq!(
            body["input"][0]["content"][1],
            json!({"type": "input_image", "file_id": "img_abc"})
        );
    }

    #[test]
    fn reasoning_text_and_a_call_decode_in_order() {
        let stream = events(&[
            json!({"type": "response.created", "response": {"id": "resp_1", "model": "gpt-5.2", "status": "in_progress"}}),
            json!({"type": "response.output_item.added", "output_index": 0, "item": {"type": "reasoning", "id": "rs_1"}}),
            json!({"type": "response.reasoning_summary_text.delta", "output_index": 0, "summary_index": 0, "delta": "Check the "}),
            json!({"type": "response.reasoning_summary_text.delta", "output_index": 0, "summary_index": 0, "delta": "file."}),
            json!({"type": "response.output_item.done", "output_index": 0, "item": {"type": "reasoning"}}),
            json!({"type": "response.output_item.added", "output_index": 1, "item": {"type": "message", "id": "msg_1"}}),
            json!({"type": "response.output_text.delta", "output_index": 1, "content_index": 0, "delta": "Reading it."}),
            json!({"type": "response.output_item.done", "output_index": 1, "item": {"type": "message"}}),
            json!({"type": "response.output_item.added", "output_index": 2, "item": {"type": "function_call", "call_id": "call_9", "name": "read", "arguments": ""}}),
            json!({"type": "response.function_call_arguments.delta", "output_index": 2, "delta": "{\"path\":"}),
            json!({"type": "response.function_call_arguments.delta", "output_index": 2, "delta": "\"a.rs\"}"}),
            json!({"type": "response.output_item.done", "output_index": 2, "item": {"type": "function_call", "arguments": "{\"path\":\"a.rs\"}"}}),
            json!({"type": "response.completed", "response": {"id": "resp_1", "status": "completed", "usage": {"input_tokens": 120, "input_tokens_details": {"cached_tokens": 100}, "output_tokens": 30}}}),
        ]);
        let response = decode(Decoder::default(), stream.as_bytes(), &mut |_| {}).expect("reply");
        assert_eq!(response.model, "gpt-5.2");
        assert_eq!(response.stop_reason, StopReason::ToolUse);
        assert_eq!(
            response.usage,
            Usage {
                input: 20,
                output: 30,
                cache_read: 100,
                cache_write: 0
            }
        );
        assert_eq!(
            response.content,
            [
                ContentBlock::Thinking {
                    thinking: "Check the file.".to_owned(),
                    signature: None
                },
                ContentBlock::Text {
                    text: "Reading it.".to_owned()
                },
                ContentBlock::ToolUse {
                    id: "call_9".to_owned(),
                    name: "read".to_owned(),
                    input: json!({"path": "a.rs"}),
                    input_error: None
                },
            ]
        );
    }

    #[test]
    fn running_out_of_tokens_and_failures_are_reported() {
        let cut = events(&[
            json!({"type": "response.created", "response": {"id": "r", "model": "m"}}),
            json!({"type": "response.output_text.delta", "output_index": 0, "content_index": 0, "delta": "Half"}),
            json!({"type": "response.incomplete", "response": {"status": "incomplete", "incomplete_details": {"reason": "max_output_tokens"}, "usage": {}}}),
        ]);
        let response = decode(Decoder::default(), cut.as_bytes(), &mut |_| {}).expect("reply");
        assert_eq!(response.stop_reason, StopReason::MaxTokens);
        assert_eq!(response.text(), "Half");

        let failed = events(&[
            json!({"type": "response.failed", "response": {"status": "failed", "error": {"code": "server_error", "message": "boom"}}}),
        ]);
        let error = decode(Decoder::default(), failed.as_bytes(), &mut |_| {}).expect_err("failed");
        assert!(error.is_retryable(), "{error}");

        let truncated = events(&[json!({"type": "response.created", "response": {"id": "r"}})]);
        assert!(matches!(
            decode(Decoder::default(), truncated.as_bytes(), &mut |_| {}),
            Err(Error::Truncated(_))
        ));
    }

    #[test]
    fn the_request_carries_instructions_items_and_tools() {
        let request = Request {
            model: "gpt-5.2".to_owned(),
            system: vec!["rules".to_owned()],
            messages: vec![
                Message::user_text("Read a.rs."),
                Message::Assistant {
                    content: vec![
                        ContentBlock::Thinking {
                            thinking: "hm".to_owned(),
                            signature: None,
                        },
                        ContentBlock::ToolUse {
                            id: "call_1".to_owned(),
                            name: "read".to_owned(),
                            input: json!({"path": "a.rs"}),
                            input_error: None,
                        },
                    ],
                },
                Message::User {
                    content: vec![ContentBlock::ToolResult {
                        tool_use_id: "call_1".to_owned(),
                        content: "no such file".to_owned(),
                        is_error: true,
                    }],
                },
            ],
            tools: vec![ToolSpec {
                name: "read".to_owned(),
                description: "Read a file.".to_owned(),
                input_schema: json!({"type": "object"}),
            }],
            max_tokens: Some(1000),
            default_max_tokens: None,
        };
        let body = Client::body(&request, Some(crate::effort::Effort::High));
        assert_eq!(body["instructions"], "rules");
        assert_eq!(
            body["reasoning"],
            json!({"effort": "high", "summary": "auto"}),
            "the level goes out as the Responses API spells it"
        );
        assert_eq!(body["store"], false);
        assert_eq!(body["max_output_tokens"], 1000);
        assert_eq!(
            body["input"],
            json!([
                {"role": "user", "content": "Read a.rs."},
                {"type": "function_call", "call_id": "call_1", "name": "read", "arguments": "{\"path\":\"a.rs\"}"},
                {"type": "function_call_output", "call_id": "call_1", "output": "Error: no such file"},
            ])
        );
        assert_eq!(body["tools"][0]["name"], "read");
        assert_eq!(body["tools"][0]["type"], "function");
    }
}
