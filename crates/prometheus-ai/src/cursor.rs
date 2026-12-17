//! Cursor subscription adapter (`agent.v1.AgentService/Run` over Connect-RPC + HTTP/2).
//!
//! Cursor's subscription backend runs at `https://agentn.global.api5.cursor.sh` (or
//! `https://agent.api5.cursor.sh`) over HTTP/2 Connect-RPC:
//! - Streaming turns use `POST /agent.v1.AgentService/Run` with
//!   `Content-Type: application/connect+proto` and 5-byte Connect framing
//!   (`[1-byte flags][4-byte big-endian length][payload]`, where flag `0x01` is gzip and `0x02`
//!   is the end-of-stream JSON trailer).
//! - The request body is a paced stream of Connect frames: frame 0 (`RunRequest`), frame 1
//!   (environment context), marker frames, and periodic 5-second heartbeat frames (`f7: ""`)
//!   that keep the request stream open while the server streams back deltas.
//! - Assistant answer deltas arrive as `f1.f1.f1`, reasoning deltas as `f1.f4.f1`, and native
//!   MCP tool calls as `f2.f11` (`ExecServerMessage.mcp_args`).
//! - Live account model discovery uses unary `POST /agent.v1.AgentService/GetUsableModels` with
//!   `Content-Type: application/proto` and the Jyh-cipher `x-cursor-checksum` header.

use std::fmt;
use std::io::Read as _;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use bytes::Bytes;
use serde_json::{Map, Value};
use tokio::sync::{mpsc, oneshot};

use crate::blocks::{Blocks, Partial};
use crate::http::RetryPolicy;
use crate::{
    ApiError, ContentBlock, Error, Message, Request, Response, StopReason, StreamEvent, ToolSpec,
    Usage, note_text,
};

/// Default Cursor `AgentService` base URL.
pub const API_URL: &str = "https://agentn.global.api5.cursor.sh";
/// Path for streaming agent turns.
pub const RUN_PATH: &str = "/agent.v1.AgentService/Run";
/// Path for listing the account's usable models.
pub const MODELS_PATH: &str = "/agent.v1.AgentService/GetUsableModels";
/// Default CLI client version presented to Cursor's `AgentService`, including `GetUsableModels`.
pub const CLI_VERSION: &str = "cli-2026.08.11-0c04a8a";

/// The client version `Run` and `GetUsableModels` advertise.
fn client_version() -> String {
    std::env::var("PROMETHEUS_CURSOR_CLIENT_VERSION")
        .ok()
        .filter(|version| !version.trim().is_empty())
        .unwrap_or_else(|| CLI_VERSION.to_owned())
}

/// Why listing Cursor models failed.
#[derive(Debug)]
pub enum ModelsError {
    /// Cursor rejected the access token.
    Unauthorized,
    /// The request failed for another reason.
    Other(String),
}

const FLAG_GZIP: u8 = 0x01;
const FLAG_END: u8 = 0x02;
const MAX_FRAME_LEN: usize = 64 * 1024 * 1024;
const MAX_PROTOBUF_DEPTH: usize = 64;
const HEARTBEAT_INTERVAL: Duration = Duration::from_secs(5);
const FIRST_BYTE_TIMEOUT: Duration = Duration::from_secs(60);
const IDLE_TIMEOUT: Duration = Duration::from_secs(4);

/// Configuration for the Cursor `AgentService` client.
#[derive(Clone)]
pub struct Config {
    /// `AgentService` base URL (`https://agentn.global.api5.cursor.sh`).
    pub base_url: String,
    /// Cursor access token (`WorkOS` JWT).
    pub access_token: String,
    /// Machine ID for `x-cursor-checksum`.
    pub machine_id: String,
    /// Advertised CLI version.
    pub client_version: String,
    /// Retry policy for failed requests before output.
    pub retry: RetryPolicy,
}

impl Config {
    /// Creates a Cursor configuration for `access_token`.
    #[must_use]
    pub fn new(
        access_token: impl Into<String>,
        base_url: Option<String>,
        machine_id: Option<String>,
    ) -> Self {
        let raw_token = access_token.into();
        let clean = raw_token
            .split_once("::")
            .map_or(raw_token.as_str(), |(_, jwt)| jwt)
            .to_owned();
        let machine_id = machine_id.unwrap_or_else(|| {
            blake3::hash(format!("cursor-machine:{clean}").as_bytes())
                .to_hex()
                .to_string()
        });
        Self {
            base_url: base_url.unwrap_or_else(|| API_URL.to_owned()),
            access_token: clean,
            machine_id,
            client_version: client_version(),
            retry: RetryPolicy::default(),
        }
    }
}

impl fmt::Debug for Config {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Config")
            .field("base_url", &self.base_url)
            .field("access_token", &"<redacted>")
            .field("machine_id", &self.machine_id)
            .field("client_version", &self.client_version)
            .finish_non_exhaustive()
    }
}

/// A Cursor `AgentService` client.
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

    /// Creates a client for `config`.
    #[must_use]
    pub const fn new(http: reqwest::Client, config: Config) -> Self {
        Self { http, config }
    }

    /// Streams one reply over Cursor's Connect-RPC protocol, trying again, as the other
    /// providers do, when the request fails with an error a retry could fix before any output
    /// reached the caller.
    ///
    /// # Errors
    ///
    /// Returns the transport, API or protocol error that ended the turn.
    pub async fn stream(
        &self,
        request: &Request,
        on_event: &mut (dyn FnMut(StreamEvent) + Send),
    ) -> Result<Response, Error> {
        let output = std::sync::atomic::AtomicBool::new(false);
        let mut retries = 0;
        loop {
            let mut forward = |event: StreamEvent| {
                if !matches!(event, StreamEvent::Started { .. }) && !event.is_meta() {
                    output.store(true, Ordering::Relaxed);
                }
                on_event(event);
            };
            match self.stream_once(request, &mut forward).await {
                Err(error)
                    if !output.load(Ordering::Relaxed)
                        && retries < self.config.retry.max_retries
                        && error.is_retryable() =>
                {
                    let delay = self.config.retry.delay(retries, error.retry_after());
                    tracing::info!(
                        kind = "retry",
                        attempt = retries + 1,
                        of = self.config.retry.max_retries,
                        delay_ms = u64::try_from(delay.as_millis()).unwrap_or(u64::MAX),
                        reason = %crate::http::retry_reason(&error),
                    );
                    on_event(StreamEvent::Retrying {
                        attempt: retries + 1,
                        of: self.config.retry.max_retries,
                        delay,
                        reason: crate::http::retry_reason(&error),
                    });
                    tokio::time::sleep(delay).await;
                    retries += 1;
                }
                done => return done,
            }
        }
    }

    /// One attempt at [`Client::stream`].
    async fn stream_once(
        &self,
        request: &Request,
        on_event: &mut (dyn FnMut(StreamEvent) + Send),
    ) -> Result<Response, Error> {
        let (stop_tx, body) = paced_request_body(build_run_frames(request));
        let request_id = new_uuid();
        let url = format!("{}{RUN_PATH}", self.config.base_url.trim_end_matches('/'));
        let response = self
            .http
            .post(&url)
            .bearer_auth(&self.config.access_token)
            .header("connect-accept-encoding", "gzip")
            .header("connect-protocol-version", "1")
            .header("content-type", "application/connect+proto")
            .header("user-agent", "connect-es/1.6.1")
            .header("x-cursor-client-type", "cli")
            .header("x-cursor-client-version", &self.config.client_version)
            .header(
                "x-cursor-checksum",
                generate_checksum(&self.config.machine_id),
            )
            .header("x-ghost-mode", "true")
            .header("x-request-id", &request_id)
            .header("x-original-request-id", &request_id)
            .body(body)
            .send()
            .await
            .map_err(Error::Transport)?;

        if !response.status().is_success() {
            stop_tx.send(()).ok();
            let status = response.status().as_u16();
            let quota = crate::http::quota_from(response.headers());
            let text = response.text().await.unwrap_or_default();
            return Err(Error::Api(ApiError {
                status,
                kind: Some("cursor_error".to_owned()),
                message: if text.trim().is_empty() {
                    format!("Cursor AgentService returned HTTP {status}")
                } else {
                    text
                },
                request_id: Some(request_id),
                retry_after: None,
                quota: quota.map(Box::new),
            }));
        }

        if let Some(quota) = crate::http::quota_from(response.headers()) {
            on_event(StreamEvent::Quota(quota));
        }
        on_event(StreamEvent::Started {
            model: request.model.clone(),
        });
        read_connect_stream(response, request.model.clone(), stop_tx, on_event).await
    }
}

fn paced_request_body(frames: Vec<Bytes>) -> (oneshot::Sender<()>, reqwest::Body) {
    let (tx, rx) = mpsc::channel::<Result<Bytes, std::io::Error>>(16);
    let (stop_tx, mut stop_rx) = oneshot::channel::<()>();
    tokio::spawn(async move {
        for (idx, frame) in frames.into_iter().enumerate() {
            if tx.send(Ok(frame)).await.is_err() {
                return;
            }
            let pace = match idx {
                0 => Duration::from_millis(1200),
                1 => Duration::from_millis(600),
                _ => Duration::from_millis(300),
            };
            tokio::select! {
                _ = &mut stop_rx => return,
                () = tokio::time::sleep(pace) => {}
            }
        }
        let mut ticker = tokio::time::interval_at(
            tokio::time::Instant::now() + HEARTBEAT_INTERVAL,
            HEARTBEAT_INTERVAL,
        );
        loop {
            tokio::select! {
                _ = &mut stop_rx => return,
                _ = ticker.tick() => {
                    if tx.send(Ok(heartbeat_frame())).await.is_err() {
                        return;
                    }
                }
            }
        }
    });
    let body = reqwest::Body::wrap_stream(futures_util::stream::unfold(rx, |mut rx| async move {
        rx.recv().await.map(|item| (item, rx))
    }));
    (stop_tx, body)
}

async fn read_connect_stream(
    mut response: reqwest::Response,
    model: String,
    stop_tx: oneshot::Sender<()>,
    on_event: &mut (dyn FnMut(StreamEvent) + Send),
) -> Result<Response, Error> {
    let mut decoder = StreamDecoder::new(model);
    let mut got_output = false;
    loop {
        let budget = if got_output {
            IDLE_TIMEOUT
        } else {
            FIRST_BYTE_TIMEOUT
        };
        match tokio::time::timeout(budget, response.chunk()).await {
            Ok(Ok(Some(chunk))) => {
                if decoder.push(&chunk, on_event, &mut got_output)? {
                    break;
                }
            }
            Ok(Ok(None)) => break,
            Ok(Err(err)) => {
                stop_tx.send(()).ok();
                return Err(Error::Transport(err));
            }
            Err(_) => {
                if !got_output {
                    stop_tx.send(()).ok();
                    return Err(Error::Protocol(
                        "Cursor AgentService timed out before sending any output".to_owned(),
                    ));
                }
                break;
            }
        }
    }
    stop_tx.send(()).ok();
    // A stall or a close with no end marker and no tool call: the text received is kept and says
    // it may be cut off; nothing received is an error a retry could fix. Not an error with text,
    // because Cursor may not always send the marker.
    if !decoder.complete() {
        decoder.cut_off(on_event)?;
    }
    decoder.finish(on_event)
}

/// Fetches the authenticated account's usable models from `GetUsableModels`.
///
/// The client version is the same one [`Config`] sends on `Run`.
///
/// # Errors
///
/// Returns [`ModelsError::Unauthorized`] when Cursor rejects the token, and
/// [`ModelsError::Other`] when the request fails some other way.
pub async fn fetch_usable_models(
    http: &reqwest::Client,
    base_url: &str,
    access_token: &str,
    machine_id: &str,
) -> Result<Vec<String>, ModelsError> {
    use sha2::{Digest as _, Sha256};
    let clean = access_token
        .split_once("::")
        .map_or(access_token, |(_, jwt)| jwt);
    let url = format!("{}{MODELS_PATH}", base_url.trim_end_matches('/'));
    let mut client_key = String::with_capacity(64);
    for b in Sha256::digest(clean.as_bytes()) {
        use std::fmt::Write as _;
        let _ = write!(client_key, "{b:02x}");
    }
    let resp = http
        .post(&url)
        .bearer_auth(clean)
        .header("accept", "application/proto")
        .header("content-type", "application/proto")
        .header("user-agent", "connect-es/1.6.1")
        .header("x-client-key", client_key)
        .header("x-cursor-checksum", generate_checksum(machine_id))
        .header("x-cursor-client-version", client_version())
        .header("x-cursor-client-type", "cli")
        .header("x-cursor-client-os", std::env::consts::OS)
        .header(
            "x-cursor-client-arch",
            if cfg!(target_arch = "aarch64") {
                "aarch64"
            } else {
                "x64"
            },
        )
        .header("x-cursor-client-device-type", "desktop")
        .header("x-ghost-mode", "true")
        .header("x-request-id", new_uuid())
        .body(Vec::<u8>::new())
        .send()
        .await
        .map_err(|e| ModelsError::Other(format!("Cursor GetUsableModels failed: {e}")))?;
    if resp.status().as_u16() == 401 {
        return Err(ModelsError::Unauthorized);
    }
    if !resp.status().is_success() {
        return Err(ModelsError::Other(format!(
            "Cursor GetUsableModels returned HTTP {}",
            resp.status()
        )));
    }
    let bytes = resp
        .bytes()
        .await
        .map_err(|e| ModelsError::Other(e.to_string()))?;
    Ok(parse_usable_models(&bytes))
}

/// Parses `agent.v1.GetUsableModelsResponse` protobuf bytes into model IDs.
#[must_use]
pub fn parse_usable_models(payload: &[u8]) -> Vec<String> {
    let mut models = Vec::new();
    let mut seen = std::collections::HashSet::new();
    for entry in iter_fields(payload) {
        if entry.field != 1 || entry.wire != 2 {
            continue;
        }
        for detail in iter_fields(entry.data) {
            if detail.field == 1
                && detail.wire == 2
                && let Ok(id) = std::str::from_utf8(detail.data)
            {
                let id = id.trim();
                if !id.is_empty() && seen.insert(id.to_owned()) {
                    models.push(id.to_owned());
                }
            }
        }
    }
    models
}

/// Generates Cursor's Jyh-cipher `x-cursor-checksum` header from the current timestamp and
/// `machine_id`.
#[must_use]
pub fn generate_checksum(machine_id: &str) -> String {
    const ALPHABET: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_";
    let timestamp = SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| {
        u64::try_from(d.as_millis()).unwrap_or(u64::MAX) / 1_000_000
    });
    let mut bytes = [
        u8::try_from((timestamp >> 40) & 0xff).unwrap_or(0),
        u8::try_from((timestamp >> 32) & 0xff).unwrap_or(0),
        u8::try_from((timestamp >> 24) & 0xff).unwrap_or(0),
        u8::try_from((timestamp >> 16) & 0xff).unwrap_or(0),
        u8::try_from((timestamp >> 8) & 0xff).unwrap_or(0),
        u8::try_from(timestamp & 0xff).unwrap_or(0),
    ];
    let mut key: u8 = 165;
    for (i, byte) in bytes.iter_mut().enumerate() {
        *byte = (*byte ^ key).wrapping_add(u8::try_from(i).unwrap_or(u8::MAX));
        key = *byte;
    }
    let mut encoded = String::with_capacity(8 + machine_id.len());
    for chunk in bytes.chunks(3) {
        let a = chunk[0];
        let b = *chunk.get(1).unwrap_or(&0);
        let c = *chunk.get(2).unwrap_or(&0);
        encoded.push(char::from(ALPHABET[(a >> 2) as usize]));
        encoded.push(char::from(ALPHABET[(((a & 3) << 4) | (b >> 4)) as usize]));
        if chunk.len() > 1 {
            encoded.push(char::from(ALPHABET[(((b & 15) << 2) | (c >> 6)) as usize]));
        }
        if chunk.len() > 2 {
            encoded.push(char::from(ALPHABET[(c & 63) as usize]));
        }
    }
    encoded.push_str(machine_id);
    encoded
}

struct StreamDecoder {
    model: String,
    buffer: Vec<u8>,
    blocks: Blocks,
    thinking_block: Option<usize>,
    text_block: Option<usize>,
    calls: usize,
    call_counter: usize,
    /// Whether the end-of-stream frame arrived. A reply ends with it, or with a tool call (which
    /// stops the stream by itself); one that ends otherwise was cut off.
    trailer_seen: bool,
}

/// What a reply that ended without its end marker says, in its own text, so the reader does not
/// take it for whole.
const CUT_OFF: &str = "\n\n[the stream ended without its end marker; this reply may be cut off]";

impl StreamDecoder {
    fn new(model: String) -> Self {
        Self {
            model,
            buffer: Vec::new(),
            blocks: Blocks::default(),
            thinking_block: None,
            text_block: None,
            calls: 0,
            call_counter: 0,
            trailer_seen: false,
        }
    }

    /// Whether the reply ended the way Cursor ends one.
    const fn complete(&self) -> bool {
        self.trailer_seen || self.calls > 0
    }

    /// Ends a stream that stopped without its marker: with nothing received it is an error a
    /// retry could fix; with text received the text is kept, and says that it may be cut off.
    fn cut_off(&mut self, emit: &mut dyn FnMut(StreamEvent)) -> Result<(), Error> {
        let Some(idx) = self.text_block else {
            return Err(Error::Truncated(
                "Cursor's stream ended without a reply or its end marker".to_owned(),
            ));
        };
        self.blocks.text(idx, CUT_OFF, emit)
    }

    fn push(
        &mut self,
        chunk: &[u8],
        emit: &mut dyn FnMut(StreamEvent),
        got_output: &mut bool,
    ) -> Result<bool, Error> {
        self.buffer.extend_from_slice(chunk);
        while self.buffer.len() >= 5 {
            let flags = self.buffer[0];
            let len = u32::from_be_bytes([
                self.buffer[1],
                self.buffer[2],
                self.buffer[3],
                self.buffer[4],
            ]) as usize;
            if len > MAX_FRAME_LEN {
                return Err(Error::Protocol(format!(
                    "Cursor Connect frame exceeds limit ({len} bytes)"
                )));
            }
            if self.buffer.len() < 5 + len {
                break;
            }
            let raw_payload: Vec<u8> = self.buffer.drain(..5 + len).skip(5).collect();
            let payload = if flags & FLAG_GZIP != 0 {
                gunzip(&raw_payload)?
            } else {
                raw_payload
            };
            if flags & FLAG_END != 0 {
                self.trailer_seen = true;
                if let Some(err) = parse_connect_trailer_error(&payload) {
                    return Err(err);
                }
                return Ok(true);
            }
            if let Some((name, input_json)) = extract_tool_call(&payload) {
                *got_output = true;
                if let Some(idx) = self.thinking_block.take() {
                    self.blocks.close(idx, emit)?;
                }
                if let Some(idx) = self.text_block.take() {
                    self.blocks.close(idx, emit)?;
                }
                self.call_counter += 1;
                let id = format!("cursor_call_{}", self.call_counter);
                let idx = self.blocks.open(
                    Partial::ToolUse {
                        id,
                        name,
                        json: String::new(),
                        initial: serde_json::json!({}),
                    },
                    emit,
                );
                self.blocks.tool_json(idx, &input_json, emit)?;
                self.blocks.close(idx, emit)?;
                self.calls += 1;
                // One call a turn, as the stream is built: its results go back as the next
                // request's prompt (`<tool_result>` in `flatten_prompt_and_images`), so the
                // reply ends here and any frame behind it in the chunk is not read.
                return Ok(true);
            }
            if let Some(thinking) = extract_reasoning_text(&payload) {
                *got_output = true;
                let idx = *self.thinking_block.get_or_insert_with(|| {
                    self.blocks.open(
                        Partial::Thinking {
                            text: String::new(),
                            signature: None,
                        },
                        emit,
                    )
                });
                self.blocks.thinking(idx, &thinking, emit)?;
            }
            if let Some(text) = extract_answer_text(&payload) {
                *got_output = true;
                if let Some(thinking_idx) = self.thinking_block.take() {
                    self.blocks.close(thinking_idx, emit)?;
                }
                let idx = *self
                    .text_block
                    .get_or_insert_with(|| self.blocks.open(Partial::Text(String::new()), emit));
                self.blocks.text(idx, &text, emit)?;
            }
        }
        Ok(false)
    }

    fn finish(self, emit: &mut dyn FnMut(StreamEvent)) -> Result<Response, Error> {
        let model = self.model;
        let calls = self.calls;
        let content = self.blocks.finish(emit)?;
        let stop_reason = if calls > 0 {
            StopReason::ToolUse
        } else {
            StopReason::EndTurn
        };
        Ok(Response {
            provider: None,
            id: None,
            model,
            content,
            stop_reason,
            usage: Usage::default(),
        })
    }
}

fn gunzip(data: &[u8]) -> Result<Vec<u8>, Error> {
    if data.starts_with(b"{\"error\"") {
        return Ok(data.to_vec());
    }
    let mut decoder = flate2::read::GzDecoder::new(data);
    let mut out = Vec::new();
    if decoder.read_to_end(&mut out).is_ok() {
        return Ok(out);
    }
    let mut zlib = flate2::read::ZlibDecoder::new(data);
    out.clear();
    if zlib.read_to_end(&mut out).is_ok() {
        return Ok(out);
    }
    Err(Error::Protocol(
        "cannot decompress Cursor Connect frame".to_owned(),
    ))
}

fn parse_connect_trailer_error(payload: &[u8]) -> Option<Error> {
    let val: Value = serde_json::from_slice(payload).ok()?;
    let err = val.get("error")?;
    let code = err["code"].as_str().unwrap_or("internal");
    let message = err["message"]
        .as_str()
        .unwrap_or("Cursor AgentService error");
    let status = match code {
        "unauthenticated" => 401,
        "permission_denied" => 403,
        "not_found" => 404,
        "resource_exhausted" => 429,
        "invalid_argument" => 400,
        _ => 502,
    };
    Some(Error::Api(ApiError {
        status,
        kind: Some(code.to_owned()),
        message: message.to_owned(),
        request_id: None,
        retry_after: None,
        quota: None,
    }))
}

/// Builds the Connect-RPC frames for a Cursor `AgentService/Run` turn.
#[must_use]
pub fn build_run_frames(request: &Request) -> Vec<Bytes> {
    let (prompt, images) = flatten_prompt_and_images(request);
    let conv = new_uuid();
    let msg = new_uuid();

    let mut inner = field_str(1, &prompt);
    inner.extend(field_str(2, &msg));
    if images.is_empty() {
        inner.extend(field_str(3, ""));
    } else {
        inner.extend(field_ld(3, &encode_selected_context(&images)));
    }
    inner.extend(field_varint(4, 1)); // AgentMode = AGENT (1)
    let messages = field_ld(2, &field_ld(1, &field_ld(1, &inner)));

    let mut req = field_str(1, "");
    req.extend(messages);
    req.extend(field_ld(4, &encode_mcp_tools(&request.tools)));
    req.extend(field_str(5, &conv));
    // Field 9 is `requested_model`. The catalog slug already names the variant
    // (`grok-4.7-high`, `composer-2.5-fast`); a `fast` or effort parameter beside it is
    // rejected with Connect `not_found`. Field 14 is `selected_subagent_models`.
    req.extend(field_ld(9, &encode_requested_model(&request.model)));
    req.extend(field_varint(12, 0));
    req.extend(field_ld(14, &encode_requested_model("default")));
    req.extend(field_ld(14, &encode_requested_model(&request.model)));
    req.extend(field_str(16, &conv));
    let run_request = connect_frame(&field_ld(1, &req), 0);

    let cwd = "/workspace";
    let mut env = field_str(1, std::env::consts::OS);
    env.extend(field_str(2, cwd));
    env.extend(field_str(3, "bash"));
    env.extend(field_str(10, "UTC"));
    env.extend(field_str(11, cwd));
    env.extend(field_varint(14, 1));
    env.extend(field_varint(16, 1));
    env.extend(field_varint(19, 0));
    env.extend(field_varint(20, 0));
    env.extend(field_str(21, cwd));
    env.extend(field_varint(22, 0));
    let ctx = field_ld(
        2,
        &field_ld(10, &field_ld(1, &field_ld(1, &field_ld(4, &env)))),
    );
    let environment = connect_frame(&ctx, 0);

    let mut out = vec![run_request, environment];
    out.push(connect_frame(&field_ld(5, &field_str(1, "")), 0));
    out.push(connect_frame(&field_ld(3, &field_str(3, "")), 0));
    for n in 1..=8_u64 {
        let mut m = field_varint(1, n);
        m.extend(field_str(3, ""));
        out.push(connect_frame(&field_ld(3, &m), 0));
    }
    out
}

fn flatten_prompt_and_images(request: &Request) -> (String, Vec<(String, Vec<u8>)>) {
    let mut sections = Vec::new();
    let mut images = Vec::new();
    if !request.system.is_empty() {
        sections.push(format!(
            "<system_instructions>\n{}\n</system_instructions>",
            request.system.join("\n\n")
        ));
    }
    for message in &request.messages {
        match message {
            Message::User { content } => {
                let mut parts = Vec::new();
                for block in content {
                    match block {
                        ContentBlock::Text { text } => parts.push(text.clone()),
                        ContentBlock::Note { source, text, .. } => {
                            parts.push(note_text(source, text));
                        }
                        ContentBlock::ToolResult {
                            tool_use_id,
                            content,
                            is_error,
                        } => {
                            let status = if *is_error { "error" } else { "ok" };
                            parts.push(format!(
                                "<tool_result id=\"{tool_use_id}\" status=\"{status}\">\n{content}\n</tool_result>"
                            ));
                        }
                        ContentBlock::Image { media_type, data } => {
                            if let Some(raw) = decode_base64(data) {
                                images.push((media_type.clone(), raw));
                            }
                        }
                        _ => {}
                    }
                }
                if !parts.is_empty() {
                    sections.push(format!("User:\n{}", parts.join("\n")));
                }
            }
            Message::Assistant { content } => {
                let mut parts = Vec::new();
                for block in content {
                    match block {
                        ContentBlock::Text { text } => parts.push(text.clone()),
                        ContentBlock::ToolUse {
                            id, name, input, ..
                        } => {
                            parts.push(format!(
                                "<tool_call id=\"{id}\" name=\"{name}\">{input}</tool_call>"
                            ));
                        }
                        _ => {}
                    }
                }
                if !parts.is_empty() {
                    sections.push(format!("Assistant:\n{}", parts.join("\n")));
                }
            }
        }
    }
    let prompt = if sections.is_empty() {
        "Continue.".to_owned()
    } else {
        sections.join("\n\n")
    };
    (prompt, images)
}

fn decode_base64(input: &str) -> Option<Vec<u8>> {
    let mut out = Vec::with_capacity(input.len() * 3 / 4);
    let mut buf = 0_u32;
    let mut bits = 0_u32;
    for ch in input.trim().bytes() {
        if ch == b'=' {
            break;
        }
        let val = match ch {
            b'A'..=b'Z' => ch - b'A',
            b'a'..=b'z' => ch - b'a' + 26,
            b'0'..=b'9' => ch - b'0' + 52,
            b'+' | b'-' => 62,
            b'/' | b'_' => 63,
            b'\n' | b'\r' | b' ' | b'\t' => continue,
            _ => return None,
        };
        buf = (buf << 6) | u32::from(val);
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push(u8::try_from(buf >> bits).unwrap_or(0));
            buf &= (1 << bits) - 1;
        }
    }
    Some(out)
}

fn heartbeat_frame() -> Bytes {
    connect_frame(&field_ld(7, &[]), 0)
}

/// Wraps `payload` in a 5-byte Connect-RPC frame.
#[must_use]
pub fn connect_frame(payload: &[u8], flags: u8) -> Bytes {
    let mut frame = Vec::with_capacity(5 + payload.len());
    frame.push(flags);
    let len = u32::try_from(payload.len()).unwrap_or(u32::MAX);
    frame.extend_from_slice(&len.to_be_bytes());
    frame.extend_from_slice(payload);
    Bytes::from(frame)
}

fn encode_varint(mut value: u64, out: &mut Vec<u8>) {
    while value >= 0x80 {
        out.push(u8::try_from(value & 0x7f).unwrap_or(0) | 0x80);
        value >>= 7;
    }
    out.push(u8::try_from(value).unwrap_or(0));
}

pub(crate) fn field_ld(field: u64, data: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(data.len() + 4);
    encode_varint((field << 3) | 2, &mut out);
    encode_varint(data.len() as u64, &mut out);
    out.extend_from_slice(data);
    out
}

pub(crate) fn field_varint(field: u64, value: u64) -> Vec<u8> {
    let mut out = Vec::new();
    encode_varint(field << 3, &mut out);
    encode_varint(value, &mut out);
    out
}

pub(crate) fn field_str(field: u64, s: &str) -> Vec<u8> {
    field_ld(field, s.as_bytes())
}

fn field_double(field: u64, value: f64) -> Vec<u8> {
    let mut out = Vec::with_capacity(9);
    encode_varint((field << 3) | 1, &mut out);
    out.extend_from_slice(&value.to_le_bytes());
    out
}

/// Encodes a JSON value as a `google.protobuf.Value`.
#[must_use]
pub fn encode_protobuf_value(value: &Value) -> Vec<u8> {
    match value {
        Value::Null => field_varint(1, 0),
        Value::Bool(b) => field_varint(4, u64::from(*b)),
        Value::Number(n) => field_double(2, n.as_f64().unwrap_or(0.0)),
        Value::String(s) => field_str(3, s),
        Value::Array(items) => {
            let mut list = Vec::new();
            for item in items {
                list.extend(field_ld(1, &encode_protobuf_value(item)));
            }
            field_ld(6, &list)
        }
        Value::Object(map) => {
            let mut fields = Vec::new();
            for (k, v) in map {
                let mut entry = field_str(1, k);
                entry.extend(field_ld(2, &encode_protobuf_value(v)));
                fields.extend(field_ld(1, &entry));
            }
            field_ld(5, &fields)
        }
    }
}

fn encode_mcp_tool_def(tool: &ToolSpec) -> Vec<u8> {
    let mut out = field_str(1, &tool.name);
    out.extend(field_str(2, &tool.description));
    out.extend(field_ld(3, &encode_protobuf_value(&tool.input_schema)));
    out.extend(field_str(4, "prometheus"));
    out.extend(field_str(5, &tool.name));
    out
}

fn encode_mcp_tools(tools: &[ToolSpec]) -> Vec<u8> {
    let mut out = Vec::new();
    for tool in tools {
        out.extend(field_ld(1, &encode_mcp_tool_def(tool)));
    }
    out
}

/// `RequestedModel` with only the published catalog slug in `model_id`.
///
/// `GetUsableModels` ids such as `grok-4.7-high` already encode effort and speed. Sending
/// `parameters` (`fast`, `reasoning_effort`, `context`) next to that slug makes
/// `AgentService/Run` answer Connect `not_found`.
fn encode_requested_model(model_id: &str) -> Vec<u8> {
    field_str(1, model_id)
}

fn encode_selected_context(images: &[(String, Vec<u8>)]) -> Vec<u8> {
    let mut out = Vec::new();
    for (idx, (mime, data)) in images.iter().enumerate() {
        let mut img = field_str(2, &new_uuid());
        img.extend(field_str(3, &format!("image-{}.png", idx + 1)));
        img.extend(field_str(7, mime));
        img.extend(field_ld(8, data));
        out.extend(field_ld(1, &img));
    }
    out
}

struct PbField<'a> {
    field: u64,
    wire: u8,
    data: &'a [u8],
}

fn iter_fields(mut buf: &[u8]) -> impl Iterator<Item = PbField<'_>> {
    std::iter::from_fn(move || {
        if buf.is_empty() {
            return None;
        }
        let (tag, rest) = read_varint(buf)?;
        let field = tag >> 3;
        let wire = (tag & 7) as u8;
        buf = rest;
        match wire {
            0 => {
                let (_, rest) = read_varint(buf)?;
                buf = rest;
                Some(PbField {
                    field,
                    wire,
                    data: &[],
                })
            }
            2 => {
                let (len, rest) = read_varint(buf)?;
                let len = usize::try_from(len).ok()?;
                if rest.len() < len {
                    return None;
                }
                let data = &rest[..len];
                buf = &rest[len..];
                Some(PbField { field, wire, data })
            }
            5 => {
                if buf.len() < 4 {
                    return None;
                }
                buf = &buf[4..];
                Some(PbField {
                    field,
                    wire,
                    data: &[],
                })
            }
            1 => {
                if buf.len() < 8 {
                    return None;
                }
                buf = &buf[8..];
                Some(PbField {
                    field,
                    wire,
                    data: &[],
                })
            }
            _ => None,
        }
    })
}

fn read_varint(buf: &[u8]) -> Option<(u64, &[u8])> {
    let mut result = 0_u64;
    let mut shift = 0_u32;
    for (i, &byte) in buf.iter().enumerate() {
        result |= u64::from(byte & 0x7f) << shift;
        if byte & 0x80 == 0 {
            return Some((result, &buf[i + 1..]));
        }
        shift += 7;
        if shift >= 64 {
            return None;
        }
    }
    None
}

fn extract_nested_text(payload: &[u8], inner: u64) -> Option<String> {
    for f1 in iter_fields(payload) {
        if f1.field != 1 || f1.wire != 2 {
            continue;
        }
        for mid in iter_fields(f1.data) {
            if mid.field != inner || mid.wire != 2 {
                continue;
            }
            for leaf in iter_fields(mid.data) {
                if leaf.field == 1
                    && leaf.wire == 2
                    && let Ok(text) = std::str::from_utf8(leaf.data)
                    && !text.is_empty()
                {
                    return Some(text.to_owned());
                }
            }
        }
    }
    None
}

#[must_use]
pub fn extract_answer_text(payload: &[u8]) -> Option<String> {
    extract_nested_text(payload, 1)
}

#[must_use]
pub fn extract_reasoning_text(payload: &[u8]) -> Option<String> {
    extract_nested_text(payload, 4)
}

#[must_use]
pub fn extract_tool_call(payload: &[u8]) -> Option<(String, String)> {
    for esm in iter_fields(payload) {
        if esm.field != 2 || esm.wire != 2 {
            continue;
        }
        for args in iter_fields(esm.data) {
            if args.field == 11
                && args.wire == 2
                && let Some(call) = decode_mcp_args(args.data)
            {
                return Some(call);
            }
        }
    }
    None
}

fn decode_mcp_args(buf: &[u8]) -> Option<(String, String)> {
    let mut name: Option<String> = None;
    let mut tool_name: Option<String> = None;
    let mut args = Map::new();
    for field in iter_fields(buf) {
        if field.wire != 2 {
            continue;
        }
        match field.field {
            1 => name = std::str::from_utf8(field.data).ok().map(str::to_owned),
            5 => tool_name = std::str::from_utf8(field.data).ok().map(str::to_owned),
            2 => {
                let mut key: Option<String> = None;
                let mut value: Option<&[u8]> = None;
                for entry in iter_fields(field.data) {
                    match (entry.field, entry.wire) {
                        (1, 2) => key = std::str::from_utf8(entry.data).ok().map(str::to_owned),
                        (2, 2) => value = Some(entry.data),
                        _ => {}
                    }
                }
                if let (Some(k), Some(v)) = (key, value) {
                    args.insert(k, decode_protobuf_value(v));
                }
            }
            _ => {}
        }
    }
    let chosen = tool_name.or(name)?;
    let input_json = serde_json::to_string(&Value::Object(args)).ok()?;
    Some((chosen, input_json))
}

#[must_use]
pub fn decode_protobuf_value(buf: &[u8]) -> Value {
    decode_protobuf_value_at(buf, 0)
}

fn decode_protobuf_value_at(buf: &[u8], depth: usize) -> Value {
    if depth >= MAX_PROTOBUF_DEPTH {
        return Value::Null;
    }
    let Some((tag, rest)) = read_varint(buf) else {
        return Value::Null;
    };
    let field = tag >> 3;
    let wire = (tag & 7) as u8;
    match (field, wire) {
        (2, 1) => rest
            .get(..8)
            .and_then(|b| b.try_into().ok())
            .map(f64::from_le_bytes)
            .and_then(serde_json::Number::from_f64)
            .map_or(Value::Null, Value::Number),
        (3, 2) => read_varint(rest)
            .and_then(|(len, body)| body.get(..usize::try_from(len).ok()?))
            .map_or(Value::Null, |s| {
                Value::String(String::from_utf8_lossy(s).into_owned())
            }),
        (4, 0) => read_varint(rest).map_or(Value::Null, |(v, _)| Value::Bool(v != 0)),
        (5, 2) => read_varint(rest)
            .and_then(|(len, body)| body.get(..usize::try_from(len).ok()?))
            .map_or(Value::Null, |body| {
                decode_protobuf_struct_at(body, depth + 1)
            }),
        (6, 2) => read_varint(rest)
            .and_then(|(len, body)| body.get(..usize::try_from(len).ok()?))
            .map_or(Value::Null, |body| decode_protobuf_list_at(body, depth + 1)),
        _ => Value::Null,
    }
}

fn decode_protobuf_struct_at(buf: &[u8], depth: usize) -> Value {
    let mut map = Map::new();
    for field in iter_fields(buf) {
        if field.field != 1 || field.wire != 2 {
            continue;
        }
        let mut key: Option<String> = None;
        let mut value: Option<&[u8]> = None;
        for entry in iter_fields(field.data) {
            match (entry.field, entry.wire) {
                (1, 2) => key = std::str::from_utf8(entry.data).ok().map(str::to_owned),
                (2, 2) => value = Some(entry.data),
                _ => {}
            }
        }
        if let (Some(k), Some(v)) = (key, value) {
            map.insert(k, decode_protobuf_value_at(v, depth));
        }
    }
    Value::Object(map)
}

fn decode_protobuf_list_at(buf: &[u8], depth: usize) -> Value {
    let mut items = Vec::new();
    for field in iter_fields(buf) {
        if field.field == 1 && field.wire == 2 {
            items.push(decode_protobuf_value_at(field.data, depth));
        }
    }
    Value::Array(items)
}

fn new_uuid() -> String {
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    let mut hasher = blake3::Hasher::new();
    hasher.update(&nanos.to_le_bytes());
    hasher.update(&std::process::id().to_le_bytes());
    hasher.update(&COUNTER.fetch_add(1, Ordering::Relaxed).to_le_bytes());
    let mut b = [0_u8; 16];
    b.copy_from_slice(&hasher.finalize().as_bytes()[..16]);
    b[6] = (b[6] & 0x0f) | 0x40;
    b[8] = (b[8] & 0x3f) | 0x80;
    format!(
        "{:02x}{:02x}{:02x}{:02x}-{:02x}{:02x}-{:02x}{:02x}-{:02x}{:02x}-{:02x}{:02x}{:02x}{:02x}{:02x}{:02x}",
        b[0],
        b[1],
        b[2],
        b[3],
        b[4],
        b[5],
        b[6],
        b[7],
        b[8],
        b[9],
        b[10],
        b[11],
        b[12],
        b[13],
        b[14],
        b[15]
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn protobuf_value_and_mcp_args_round_trip() {
        let value = json!({
            "path": "src/main.rs",
            "offset": 10,
            "flags": [true, null, "fast"],
        });
        let decoded = decode_protobuf_value(&encode_protobuf_value(&value));
        assert_eq!(decoded["path"], "src/main.rs");
        assert_eq!(decoded["offset"].as_f64(), Some(10.0));
        assert_eq!(decoded["flags"][0], true);
        assert!(decoded["flags"][1].is_null());
        assert_eq!(decoded["flags"][2], "fast");

        let mut mcp_args = field_str(5, "read");
        let mut entry = field_str(1, "path");
        entry.extend(field_ld(2, &encode_protobuf_value(&json!("Cargo.toml"))));
        mcp_args.extend(field_ld(2, &entry));
        let payload = field_ld(2, &field_ld(11, &mcp_args));
        let (name, input_json) = extract_tool_call(&payload).expect("tool call");
        assert_eq!(name, "read");
        assert_eq!(
            serde_json::from_str::<Value>(&input_json).expect("json")["path"],
            "Cargo.toml"
        );
    }

    #[test]
    fn checksum_and_usable_models_decode() {
        let checksum = generate_checksum("machine-abc");
        assert!(checksum.ends_with("machine-abc"));
        assert!(checksum.len() > "machine-abc".len() + 6);

        let mut payload = Vec::new();
        payload.extend(field_ld(1, &field_str(1, "claude-opus-5-5")));
        payload.extend(field_ld(1, &field_str(1, "gpt-5.6-sol")));
        payload.extend(field_ld(1, &field_str(1, "claude-opus-5-5")));
        assert_eq!(
            parse_usable_models(&payload),
            ["claude-opus-5-5", "gpt-5.6-sol"]
        );
    }

    #[test]
    fn run_request_sends_the_catalog_slug_without_parameters() {
        use crate::{Message, Request};

        let request = Request {
            model: "grok-4.7-high".to_owned(),
            messages: vec![Message::user_text("hey")],
            ..Request::default()
        };
        let frames = build_run_frames(&request);
        let payload = &frames[0][5..];
        let run = iter_fields(payload)
            .find(|field| field.field == 1 && field.wire == 2)
            .expect("AgentClientMessage.run_request")
            .data;
        let mut ids = Vec::new();
        for field in iter_fields(run) {
            if field.field != 9 && field.field != 14 {
                continue;
            }
            let mut saw_parameter = false;
            for inner in iter_fields(field.data) {
                if inner.field == 1 && inner.wire == 2 {
                    ids.push(
                        std::str::from_utf8(inner.data)
                            .expect("model id")
                            .to_owned(),
                    );
                }
                if inner.field == 3 {
                    saw_parameter = true;
                }
            }
            assert!(
                !saw_parameter,
                "field {} carries a variant parameter",
                field.field
            );
        }
        assert_eq!(
            ids,
            [
                "grok-4.7-high".to_owned(),
                "default".to_owned(),
                "grok-4.7-high".to_owned()
            ]
        );
    }

    /// A Connect frame: its flags, its length, its payload.
    fn frame(flags: u8, payload: &[u8]) -> Vec<u8> {
        let mut out = vec![flags];
        out.extend(u32::try_from(payload.len()).expect("small").to_be_bytes());
        out.extend(payload);
        out
    }

    /// A frame carrying `text` as part of the answer.
    fn answer(text: &str) -> Vec<u8> {
        frame(0, &field_ld(1, &field_ld(1, &field_str(1, text))))
    }

    /// Feeds `chunks` to a decoder as the stream does and ends it as `read_connect_stream`
    /// does, returning what the end made of it.
    fn decoded(chunks: &[Vec<u8>]) -> Result<Response, Error> {
        let mut decoder = StreamDecoder::new("m".to_owned());
        let mut got_output = false;
        let mut ignore = |_: StreamEvent| {};
        for chunk in chunks {
            if decoder.push(chunk, &mut ignore, &mut got_output)? {
                break;
            }
        }
        if !decoder.complete() {
            decoder.cut_off(&mut ignore)?;
        }
        decoder.finish(&mut ignore)
    }

    #[test]
    fn a_reply_ended_by_its_marker_is_whole_and_one_without_it_says_it_may_be_cut_off() {
        let whole = decoded(&[answer("Hello there."), frame(FLAG_END, b"{}")]).expect("whole");
        assert_eq!(whole.text(), "Hello there.");

        let cut = decoded(&[answer("Hello th")]).expect("kept");
        assert!(cut.text().starts_with("Hello th"), "{}", cut.text());
        assert!(cut.text().contains("may be cut off"), "{}", cut.text());
    }

    #[test]
    fn a_stream_that_ends_with_nothing_is_an_error_a_retry_can_fix() {
        let error = decoded(&[]).expect_err("nothing was said");
        assert!(matches!(error, Error::Truncated(_)), "{error}");
        assert!(error.is_retryable());
    }
}
