//! Google Antigravity subscription adapter (`v1internal:streamGenerateContent?alt=sse`).
//!
//! Antigravity speaks a Gemini-shaped `v1internal` envelope against
//! `https://daily-cloudcode-pa.googleapis.com`. Every request wraps the inner Gemini body inside
//! `{ project, requestId, model, userAgent: "antigravity", requestType: "agent", request: { ... } }`,
//! and SSE chunks may wrap the `GenerateContentResponse` under a `"response"` field.

use std::fmt;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{SystemTime, UNIX_EPOCH};

use serde_json::{Map, Value};

use crate::gemini;
use crate::http::{self, Decode, RetryPolicy};
use crate::{Error, Request, Response, StreamEvent, sse};

/// Daily Cloud Code PA endpoint.
pub const API_URL: &str = "https://daily-cloudcode-pa.googleapis.com";
/// The version of Google's `agy` CLI whose identity [`user_agent`] presents.
///
/// Cloud Code decides which models an account is offered from the client it believes it is
/// talking to: the old `antigravity/1.104.0` string got the Gemini 3 era list and a 404 for
/// `gemini-4-hydrogen-*`, while `agy`'s own string gets the current one.
const AGY_VERSION: &str = "1.5.13";
/// The changelist `agy` 1.5.13 reports in its User-Agent.
const AGY_CHANGELIST: &str = "1025641825";
/// The consumer session fingerprint captured from `agy` 1.5.13 (the FNV-1a 64-bit offset basis).
const AGY_SESSION_ID: &str = "-3750763034362895579";

/// The User-Agent every Antigravity request presents: `agy`'s own, as
/// `antigravity/cli/<version> (aidev_client; os_type=…; arch=…; cl=…; auth_method=consumer)`.
#[must_use]
pub fn user_agent() -> &'static str {
    static AGENT: std::sync::OnceLock<String> = std::sync::OnceLock::new();
    AGENT.get_or_init(|| {
        let arch = match std::env::consts::ARCH {
            "x86_64" => "amd64",
            "aarch64" => "arm64",
            other => other,
        };
        format!(
            "antigravity/cli/{AGY_VERSION} (aidev_client; os_type={}; arch={arch}; \
             cl={AGY_CHANGELIST}; auth_method=consumer)",
            std::env::consts::OS,
        )
    })
}

/// Configuration for the Google Antigravity client.
#[derive(Clone)]
pub struct Config {
    /// Base URL (`https://daily-cloudcode-pa.googleapis.com`).
    pub base_url: String,
    /// Google OAuth access token.
    pub access_token: String,
    /// Cloud AI Companion project ID.
    pub project_id: String,
    /// Reasoning effort.
    pub effort: Option<crate::effort::Effort>,
    /// Retry policy.
    pub retry: RetryPolicy,
}

impl Config {
    /// Creates an Antigravity configuration.
    #[must_use]
    pub fn new(
        access_token: impl Into<String>,
        project_id: impl Into<String>,
        base_url: Option<String>,
    ) -> Self {
        Self {
            base_url: base_url.unwrap_or_else(|| API_URL.to_owned()),
            access_token: access_token.into(),
            project_id: project_id.into(),
            effort: None,
            retry: RetryPolicy::default(),
        }
    }
}

impl fmt::Debug for Config {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Config")
            .field("base_url", &self.base_url)
            .field("access_token", &"<redacted>")
            .field("project_id", &self.project_id)
            .field("effort", &self.effort)
            .finish_non_exhaustive()
    }
}

/// A Google Antigravity client.
#[derive(Debug, Clone)]
pub struct Client {
    http: reqwest::Client,
    config: Config,
    cascade_id: String,
    trajectory_id: String,
    last_execution_id: Arc<Mutex<Option<String>>>,
}

impl Client {
    /// At most `retries` retries after a failed attempt.
    pub(crate) const fn set_max_retries(&mut self, retries: u32) {
        self.config.retry.max_retries = retries;
    }

    /// Creates a client for `config`, with the stable conversation identity `agy` uses.
    #[must_use]
    pub fn new(http: reqwest::Client, config: Config) -> Self {
        Self {
            http,
            config,
            cascade_id: new_uuid(),
            trajectory_id: new_uuid(),
            last_execution_id: Arc::new(Mutex::new(None)),
        }
    }

    /// Streams one reply from Antigravity's `v1internal:streamGenerateContent?alt=sse`.
    ///
    /// # Errors
    ///
    /// Returns the transport, API or protocol error that ended the turn.
    pub async fn stream(
        &self,
        request: &Request,
        on_event: &mut (dyn FnMut(StreamEvent) + Send),
    ) -> Result<Response, Error> {
        let origin = origin(request);
        let result = match self
            .send(
                request,
                gemini::Signatures::From(&origin),
                &origin,
                on_event,
            )
            .await
        {
            Err(error) if gemini::refused_signature(&error) => {
                tracing::warn!(kind = "signatures_stripped", model = %request.model);
                self.send(request, gemini::Signatures::Strip, &origin, on_event)
                    .await
            }
            other => other,
        };
        if let Ok(response) = &result
            && let Some(id) = response.id.as_deref()
            && let Ok(mut last) = self.last_execution_id.lock()
        {
            *last = Some(id.to_owned());
        }
        result
    }

    async fn send(
        &self,
        request: &Request,
        signatures: gemini::Signatures<'_>,
        origin: &str,
        on_event: &mut (dyn FnMut(StreamEvent) + Send),
    ) -> Result<Response, Error> {
        let body = serde_json::to_vec(&self.body_with(request, signatures))
            .map_err(|error| Error::Encode(error.to_string()))?;
        let url = format!(
            "{}/v1internal:streamGenerateContent?alt=sse",
            self.config.base_url.trim_end_matches('/')
        );
        let build = || {
            self.http
                .post(&url)
                .bearer_auth(&self.config.access_token)
                .header("content-type", "application/json")
                .header("user-agent", user_agent())
                .body(body.clone())
        };
        http::stream(
            self.config.retry,
            build,
            || Decoder::for_origin(origin),
            on_event,
        )
        .await
    }

    /// Builds the `v1internal` request envelope for `request`.
    #[must_use]
    pub fn body(&self, request: &Request) -> Value {
        self.body_with(request, gemini::Signatures::From(&origin(request)))
    }

    fn body_with(&self, request: &Request, signatures: gemini::Signatures<'_>) -> Value {
        let model = request.model.trim_start_matches("models/");
        let mut inner = gemini::Client::body_with(request, self.config.effort, signatures);
        if let Some(level) = baked_thinking_level(model) {
            // The model id carries the level (`gemini-4-hydrogen-high`): the id is what the
            // account is entitled to, so the level in the body is the id's, not `/effort`'s.
            inner["generationConfig"]["thinkingConfig"]["includeThoughts"] = true.into();
            inner["generationConfig"]["thinkingConfig"]["thinkingLevel"] = level;
        }
        native_tool_schemas(&mut inner);

        let step = request.messages.len();
        let turn = request
            .messages
            .iter()
            .filter(|message| matches!(message, crate::Message::Assistant { .. }))
            .count();
        let is_claude = model.starts_with("claude-");
        let mut labels = Map::new();
        labels.insert("cascade_id".to_owned(), self.cascade_id.clone().into());
        if let Ok(last) = self.last_execution_id.lock()
            && let Some(id) = last.as_deref()
        {
            labels.insert("last_execution_id".to_owned(), id.into());
        }
        labels.insert(
            "last_step_index".to_owned(),
            step.saturating_sub(1).to_string().into(),
        );
        if let Some(enumeration) = model_enum(model) {
            labels.insert("model_enum".to_owned(), enumeration.into());
        }
        labels.insert(
            "request_id".to_owned(),
            format!("{}-{turn}", self.trajectory_id).into(),
        );
        labels.insert("root_cascade_id".to_owned(), self.cascade_id.clone().into());
        labels.insert(
            "trajectory_id".to_owned(),
            self.trajectory_id.clone().into(),
        );
        labels.insert("used_claude".to_owned(), is_claude.to_string().into());
        labels.insert(
            "used_claude_conservative".to_owned(),
            is_claude.to_string().into(),
        );
        labels.insert(
            "used_non_gemini_model".to_owned(),
            (!model.starts_with("gemini-")).to_string().into(),
        );

        if let Some(obj) = inner.as_object_mut() {
            obj.insert("labels".to_owned(), Value::Object(labels));
            obj.insert("sessionId".to_owned(), AGY_SESSION_ID.into());
            if let Some(system) = obj
                .get_mut("systemInstruction")
                .and_then(Value::as_object_mut)
            {
                system.insert("role".to_owned(), "user".into());
            }
        }
        let mut envelope = Map::new();
        envelope.insert("project".to_owned(), self.config.project_id.clone().into());
        envelope.insert(
            "requestId".to_owned(),
            format!(
                "agent/{}/{}/{}/{step}",
                self.cascade_id,
                now_millis(),
                self.trajectory_id
            )
            .into(),
        );
        envelope.insert("model".to_owned(), model.into());
        envelope.insert("userAgent".to_owned(), "antigravity".into());
        envelope.insert("requestType".to_owned(), "agent".into());
        envelope.insert("request".to_owned(), inner);
        Value::Object(envelope)
    }
}

/// Decodes Antigravity SSE events, unwrapping `{ "response": { ... } }` when present before
/// delegating to [`gemini::Decoder`].
#[derive(Debug, Default)]
pub struct Decoder {
    inner: gemini::Decoder,
}

impl Decoder {
    /// A decoder whose thought signatures are tagged as `origin`'s (see [`origin`]).
    #[must_use]
    pub fn for_origin(origin: &str) -> Self {
        Self {
            inner: gemini::Decoder::for_origin(origin),
        }
    }
}

/// Who makes the thought signatures of a reply to `request`: Antigravity's model, which is not
/// the Gemini API's model of the same name.
fn origin(request: &Request) -> String {
    format!(
        "antigravity/{}",
        request.model.trim_start_matches("models/")
    )
}

impl Decode for Decoder {
    fn event(
        &mut self,
        mut event: sse::Event,
        emit: &mut dyn FnMut(StreamEvent),
    ) -> Result<bool, Error> {
        if let Ok(parsed) = serde_json::from_str::<Value>(event.data.trim())
            && let Some(inner_resp) = parsed.get("response")
            && inner_resp.is_object()
        {
            event.data = inner_resp.to_string();
        }
        self.inner.event(event, emit)
    }

    fn finish(self, complete: bool, emit: &mut dyn FnMut(StreamEvent)) -> Result<Response, Error> {
        self.inner.finish(complete, emit)
    }
}

/// The `thinkingLevel` a Gemini 4 model id carries in its suffix, as `agy` sends it: a name for
/// low, medium and high, and the enum number for `xhigh`.
fn baked_thinking_level(model: &str) -> Option<Value> {
    let model = model.trim_start_matches("models/");
    if !model.starts_with("gemini-4-") {
        return None;
    }
    match model.rsplit('-').next()? {
        "low" => Some("LOW".into()),
        "medium" => Some("MEDIUM".into()),
        "high" => Some("HIGH".into()),
        "xhigh" => Some(100.into()),
        _ => None,
    }
}

/// Converts Gemini's JSON-schema tool declarations to the `OpenAPI` form native `agy` sends.
fn native_tool_schemas(body: &mut Value) {
    for declaration in body
        .get_mut("tools")
        .and_then(Value::as_array_mut)
        .into_iter()
        .flatten()
        .filter_map(|tool| tool.get_mut("functionDeclarations"))
        .filter_map(Value::as_array_mut)
        .flatten()
        .filter_map(Value::as_object_mut)
    {
        if let Some(schema) = declaration.remove("parametersJsonSchema") {
            declaration.insert("parameters".to_owned(), native_schema(&schema));
        }
    }
}

fn native_schema(schema: &Value) -> Value {
    match schema {
        Value::Object(map) => map
            .iter()
            .map(|(key, value)| {
                let value = if key == "type" {
                    native_schema_type(value)
                } else {
                    native_schema(value)
                };
                (key.clone(), value)
            })
            .collect::<Map<_, _>>()
            .into(),
        Value::Array(items) => items.iter().map(native_schema).collect::<Vec<_>>().into(),
        _ => schema.clone(),
    }
}

fn native_schema_type(value: &Value) -> Value {
    match value {
        Value::String(kind) => kind.to_ascii_uppercase().into(),
        Value::Array(kinds) => kinds
            .iter()
            .map(native_schema_type)
            .collect::<Vec<_>>()
            .into(),
        _ => value.clone(),
    }
}

/// The model enumeration `agy` puts in `request.labels.model_enum`.
fn model_enum(model: &str) -> Option<&'static str> {
    let enumeration = match model {
        "gemini-4-neon-high" => "MODEL_PLACEHOLDER_M532",
        "gemini-4-neon-medium" => "MODEL_PLACEHOLDER_M533",
        "gemini-4-neon" | "gemini-4-neon-low" => "MODEL_PLACEHOLDER_M534",
        "gemini-4-neon-xhigh" => "MODEL_PLACEHOLDER_M535",
        "gemini-4-argon-high" => "MODEL_PLACEHOLDER_M417",
        "gemini-4-argon-medium" => "MODEL_PLACEHOLDER_M418",
        "gemini-4-argon" | "gemini-4-argon-low" => "MODEL_PLACEHOLDER_M419",
        "gemini-4-carbon" | "gemini-4-carbon-high" => "MODEL_PLACEHOLDER_M427",
        "gemini-4-carbon-medium" => "MODEL_PLACEHOLDER_M437",
        "gemini-4-carbon-low" => "MODEL_PLACEHOLDER_M438",
        "gemini-4-hydrogen-high" => "MODEL_PLACEHOLDER_M525",
        "gemini-4-hydrogen-medium" => "MODEL_PLACEHOLDER_M526",
        "gemini-4-hydrogen" | "gemini-4-hydrogen-low" => "MODEL_PLACEHOLDER_M527",
        "gemini-4-hydrogen-xhigh" => "MODEL_PLACEHOLDER_M528",
        "gemini-4-hydrogen-tiered-high" => "MODEL_PLACEHOLDER_M530",
        "gemini-4-hydrogen-tiered-xhigh" => "MODEL_PLACEHOLDER_M531",
        "gemini-4-hydrogen-sonar" => "MODEL_PLACEHOLDER_M578",
        "claude-opus-5-5" | "claude-opus-5-5-low" => "MODEL_PLACEHOLDER_M400",
        "claude-opus-5-5-medium" => "MODEL_PLACEHOLDER_M401",
        "claude-opus-5-5-high" => "MODEL_PLACEHOLDER_M402",
        "claude-sonnet-5-5" | "claude-sonnet-5-5-low" => "MODEL_PLACEHOLDER_M403",
        "claude-sonnet-5-5-medium" => "MODEL_PLACEHOLDER_M404",
        "claude-sonnet-5-5-high" => "MODEL_PLACEHOLDER_M405",
        "gemini-3.8-flash" | "gemini-3.8-flash-high" => "MODEL_PLACEHOLDER_M318",
        "gemini-3.8-flash-medium" => "MODEL_PLACEHOLDER_M319",
        "gemini-3.8-flash-low" => "MODEL_PLACEHOLDER_M320",
        "gemini-3.8-flash-tiered" => "MODEL_PLACEHOLDER_M322",
        "gemini-3.7-flash" | "gemini-3.7-flash-high" => "MODEL_PLACEHOLDER_M298",
        "gemini-3.7-flash-medium" => "MODEL_PLACEHOLDER_M299",
        "gemini-3.7-flash-low" => "MODEL_PLACEHOLDER_M300",
        "gemini-3.7-flash-tiered" => "MODEL_PLACEHOLDER_M301",
        "gemini-3.6-flash" | "gemini-3.6-flash-high" => "MODEL_PLACEHOLDER_M71",
        "gemini-3.6-flash-medium" => "MODEL_PLACEHOLDER_M72",
        "gemini-3.6-flash-low" => "MODEL_PLACEHOLDER_M73",
        "gemini-3.6-flash-tiered" => "MODEL_PLACEHOLDER_M196",
        "gemini-3.5-flash" | "gemini-3.5-flash-low" => "MODEL_PLACEHOLDER_M20",
        "gemini-3.5-flash-extra-low" => "MODEL_PLACEHOLDER_M187",
        "gemini-3-flash-agent" => "MODEL_PLACEHOLDER_M84",
        "gemini-3.1-pro" | "gemini-3.1-pro-low" => "MODEL_PLACEHOLDER_M36",
        "gemini-3.1-pro-high" => "MODEL_PLACEHOLDER_M37",
        "gemini-pro-agent" => "MODEL_PLACEHOLDER_M16",
        "claude-sonnet-4-6" => "MODEL_PLACEHOLDER_M35",
        "claude-opus-4-6" | "claude-opus-4-6-thinking" => "MODEL_PLACEHOLDER_M26",
        "gpt-oss-120b" | "gpt-oss-120b-medium" => "MODEL_OPENAI_GPT_OSS_120B_MEDIUM",
        _ => return None,
    };
    Some(enumeration)
}

fn now_millis() -> u128 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |duration| duration.as_millis())
}

fn new_uuid() -> String {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |duration| duration.as_nanos());
    let mut hasher = blake3::Hasher::new();
    hasher.update(&nanos.to_le_bytes());
    hasher.update(&std::process::id().to_le_bytes());
    hasher.update(&NEXT.fetch_add(1, Ordering::Relaxed).to_le_bytes());
    let mut bytes = [0_u8; 16];
    bytes.copy_from_slice(&hasher.finalize().as_bytes()[..16]);
    bytes[6] = (bytes[6] & 0x0f) | 0x40;
    bytes[8] = (bytes[8] & 0x3f) | 0x80;
    format!(
        "{:02x}{:02x}{:02x}{:02x}-{:02x}{:02x}-{:02x}{:02x}-{:02x}{:02x}-{:02x}{:02x}{:02x}{:02x}{:02x}{:02x}",
        bytes[0],
        bytes[1],
        bytes[2],
        bytes[3],
        bytes[4],
        bytes[5],
        bytes[6],
        bytes[7],
        bytes[8],
        bytes[9],
        bytes[10],
        bytes[11],
        bytes[12],
        bytes[13],
        bytes[14],
        bytes[15]
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Message, ToolSpec};
    use serde_json::json;

    #[test]
    fn builds_agys_native_v1internal_envelope() {
        let client = Client::new(reqwest::Client::new(), Config::new("tok", "proj-123", None));
        let req = Request {
            model: "gemini-4-hydrogen-high".to_owned(),
            system: vec!["Be concise.".to_owned()],
            messages: vec![Message::user_text("Hello")],
            tools: vec![ToolSpec {
                name: "read".to_owned(),
                description: "Read file".to_owned(),
                input_schema: json!({
                    "type": "object",
                    "properties": {
                        "path": {"type": "string"},
                        "modes": {"type": "array", "items": {"type": ["string", "null"]}}
                    }
                }),
            }],
            max_tokens: Some(4096),
            default_max_tokens: None,
        };
        let body = client.body(&req);
        assert_eq!(body["project"], "proj-123");
        assert_eq!(body["userAgent"], "antigravity");
        assert_eq!(body["requestType"], "agent");
        assert!(body["request"]["toolConfig"].is_null());
        assert_eq!(body["request"]["sessionId"], AGY_SESSION_ID);
        assert_eq!(body["request"]["systemInstruction"]["role"], "user");
        assert_eq!(
            body["request"]["tools"][0]["functionDeclarations"][0]["parameters"]["type"],
            "OBJECT"
        );
        assert_eq!(
            body["request"]["tools"][0]["functionDeclarations"][0]["parameters"]["properties"]["path"]
                ["type"],
            "STRING"
        );
        assert_eq!(
            body["request"]["tools"][0]["functionDeclarations"][0]["parameters"]["properties"]["modes"]
                ["items"]["type"],
            json!(["STRING", "NULL"])
        );
        assert!(
            body["request"]["tools"][0]["functionDeclarations"][0]["parametersJsonSchema"]
                .is_null()
        );

        let labels = &body["request"]["labels"];
        assert_eq!(labels["last_step_index"], "0");
        assert_eq!(labels["model_enum"], "MODEL_PLACEHOLDER_M525");
        assert_eq!(labels["used_claude"], "false");
        assert_eq!(labels["used_claude_conservative"], "false");
        assert_eq!(labels["used_non_gemini_model"], "false");
        assert_eq!(labels["cascade_id"], labels["root_cascade_id"]);
        assert_eq!(
            labels["request_id"],
            format!(
                "{}-0",
                labels["trajectory_id"].as_str().expect("trajectory")
            )
        );
        let request_id = body["requestId"].as_str().expect("request id");
        let segments = request_id.split('/').collect::<Vec<_>>();
        assert_eq!(segments.len(), 5, "{request_id}");
        assert_eq!(segments[0], "agent");
        assert_eq!(segments[1], labels["cascade_id"].as_str().expect("cascade"));
        assert!(segments[2].parse::<u128>().is_ok(), "{request_id}");
        assert_eq!(
            segments[3],
            labels["trajectory_id"].as_str().expect("trajectory")
        );
        assert_eq!(segments[4], "1");
    }

    #[test]
    fn conversation_identity_progresses_like_agys() {
        let client = Client::new(reqwest::Client::new(), Config::new("tok", "proj-123", None));
        let first = client.body(&Request {
            model: "gemini-4-hydrogen-high".to_owned(),
            messages: vec![Message::user_text("Hello")],
            ..Request::default()
        });
        let next = client.body(&Request {
            model: "gemini-4-hydrogen-high".to_owned(),
            messages: vec![
                Message::user_text("Hello"),
                Message::Assistant {
                    content: Vec::new(),
                },
                Message::user_text("Continue"),
            ],
            ..Request::default()
        });
        *client.last_execution_id.lock().expect("execution id") = Some("execution-1".to_owned());
        let with_execution = client.body(&Request {
            model: "gemini-4-hydrogen-high".to_owned(),
            messages: vec![Message::user_text("Hello")],
            ..Request::default()
        });

        assert_eq!(next["request"]["labels"]["last_step_index"], "2");
        assert_eq!(
            next["request"]["labels"]["request_id"],
            format!(
                "{}-1",
                first["request"]["labels"]["trajectory_id"]
                    .as_str()
                    .expect("trajectory")
            )
        );
        assert!(
            next["requestId"]
                .as_str()
                .expect("next request id")
                .ends_with("/3")
        );
        assert_eq!(
            next["request"]["labels"]["cascade_id"],
            first["request"]["labels"]["cascade_id"]
        );
        assert_eq!(
            next["request"]["labels"]["trajectory_id"],
            first["request"]["labels"]["trajectory_id"]
        );
        assert_eq!(
            with_execution["request"]["labels"]["last_execution_id"],
            "execution-1"
        );
    }

    #[test]
    fn a_gemini_4_id_carries_its_thinking_level() {
        let client = Client::new(reqwest::Client::new(), Config::new("tok", "proj", None));
        let request = |model: &str| Request {
            model: model.to_owned(),
            system: Vec::new(),
            messages: vec![Message::user_text("Hello")],
            tools: Vec::new(),
            max_tokens: None,
            default_max_tokens: None,
        };
        let level = |model: &str| {
            client.body(&request(model))["request"]["generationConfig"]["thinkingConfig"]
                ["thinkingLevel"]
                .clone()
        };
        assert_eq!(level("gemini-4-hydrogen-high"), "HIGH");
        assert_eq!(level("gemini-4-hydrogen-low"), "LOW");
        assert_eq!(level("gemini-4-hydrogen-medium"), "MEDIUM");
        assert_eq!(level("gemini-4-hydrogen-xhigh"), 100);
        // A name with no level in it keeps what `/effort` asked for, which here is nothing.
        assert!(level("gemini-4-hydrogen-sonar").is_null());
    }

    #[test]
    fn the_user_agent_is_agys() {
        let agent = user_agent();
        assert!(agent.starts_with("antigravity/cli/1.5.13 (aidev_client; os_type="));
        assert!(agent.ends_with("auth_method=consumer)"));
    }
}
