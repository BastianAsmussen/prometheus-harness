//! Provider-neutral LLM streaming for Prometheus.
//!
//! A [`Model`] streams one reply for a [`Request`]. Progress arrives as [`StreamEvent`]s the
//! moment the provider sends it, with nothing buffered in between, and the call returns the
//! complete [`Response`]. Failures before any output are retried; failures after it are returned,
//! so a retry never duplicates output.
//!
//! Adapters: [`anthropic`] (the Messages API), [`openai`] (Chat Completions, which also covers
//! `llama.cpp`, Ollama, vLLM and OpenRouter), [`responses`] (OpenAI's Responses API), [`gemini`],
//! [`cursor`] (Cursor's Connect-RPC agent service) and [`antigravity`] (Google's Cloud Code PA).
//! They share [`sse`] for event streams and the retry client in `http`.
//!
//! Around the adapters: [`failover`] tries other models when one is down, [`rotation`] moves to
//! another key when one is refused, [`quota`] reads what a provider says about its limits,
//! [`price`] turns usage into money, [`effort`] and [`speed`] map the reasoning and speed settings
//! onto each provider's parameters, [`family`] places a model by its id, and [`image`] encodes
//! attachments. [`scripted`] replays prepared replies for tests.

pub mod anthropic;
pub mod antigravity;
mod blocks;
pub mod copilot_auto;
pub mod cursor;
pub mod effort;
mod error;
pub mod failover;
pub mod family;
pub mod gemini;
mod http;
pub mod image;
mod message;
pub mod openai;
pub mod price;
pub mod quota;
pub mod refusal;
pub mod replay;
pub mod responses;
pub mod rotation;
pub mod scripted;
pub mod speed;
pub mod sse;
pub(crate) mod upload;

use futures_util::future::BoxFuture;

pub use error::{ApiError, Error};
pub use http::{Decode, Feed, RetryPolicy, client, decode};
pub use message::{
    BlockKind, ContentBlock, Message, Refusal, Request, Response, StopReason, StreamEvent,
    ToolCall, ToolSpec, Usage, fallback_boundary, note_text,
};
pub use quota::{Quota, Window, WindowKind};

/// Milliseconds since the Unix epoch: zero before it, saturating at `u64::MAX`.
///
/// The one clock the workspace's records, caches and ledgers stamp with.
#[must_use]
pub fn now_ms() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |elapsed| {
            u64::try_from(elapsed.as_millis()).unwrap_or(u64::MAX)
        })
}

/// Something that answers requests with streamed replies.
pub trait Model: Send + Sync {
    /// Streams one reply for `request`, reporting progress to `on_event` as it arrives.
    fn stream<'a>(
        &'a self,
        request: &'a Request,
        on_event: &'a mut (dyn FnMut(StreamEvent) + Send),
    ) -> BoxFuture<'a, Result<Response, Error>>;
}

/// A configured model provider.
#[derive(Debug, Clone)]
pub enum Provider {
    /// The Anthropic Messages API.
    Anthropic(anthropic::Client),
    /// An OpenAI Chat Completions server.
    OpenAi(openai::Client),
    /// The OpenAI Responses API.
    Responses(responses::Client),
    /// Google's Gemini API.
    Gemini(gemini::Client),
    /// Cursor's `AgentService` over Connect-RPC / HTTP/2.
    Cursor(cursor::Client),
    /// Google Antigravity (`v1internal` Cloud Code PA).
    Antigravity(antigravity::Client),
}

impl Provider {
    /// This client with at most `retries` retries after a failed attempt: a candidate that has
    /// another to hand over to should not spend minutes retrying before it does.
    #[must_use]
    pub const fn with_max_retries(mut self, retries: u32) -> Self {
        match &mut self {
            Self::Anthropic(client) => client.set_max_retries(retries),
            Self::OpenAi(client) => client.set_max_retries(retries),
            Self::Responses(client) => client.set_max_retries(retries),
            Self::Gemini(client) => client.set_max_retries(retries),
            Self::Cursor(client) => client.set_max_retries(retries),
            Self::Antigravity(client) => client.set_max_retries(retries),
        }
        self
    }
}

impl Model for Provider {
    fn stream<'a>(
        &'a self,
        request: &'a Request,
        on_event: &'a mut (dyn FnMut(StreamEvent) + Send),
    ) -> BoxFuture<'a, Result<Response, Error>> {
        Box::pin(async move {
            match self {
                Self::Anthropic(client) => client.stream(request, on_event).await,
                Self::OpenAi(client) => client.stream(request, on_event).await,
                Self::Responses(client) => client.stream(request, on_event).await,
                Self::Gemini(client) => client.stream(request, on_event).await,
                Self::Cursor(client) => client.stream(request, on_event).await,
                Self::Antigravity(client) => client.stream(request, on_event).await,
            }
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_candidate_with_a_successor_retries_less_and_the_last_keeps_the_full_policy() {
        let http = client().expect("a client");
        let config = || openai::Config::new("http://127.0.0.1:1".to_owned(), None);
        let last = Provider::OpenAi(openai::Client::new(http.clone(), config()));
        let first = Provider::OpenAi(openai::Client::new(http, config())).with_max_retries(3);
        let retries = |provider: &Provider| match provider {
            Provider::OpenAi(client) => client.max_retries(),
            _ => unreachable!("built as OpenAI"),
        };
        assert_eq!(retries(&first), 3);
        assert_eq!(retries(&last), RetryPolicy::default().max_retries);
    }
}
