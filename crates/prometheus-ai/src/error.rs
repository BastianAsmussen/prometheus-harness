//! Errors from model providers.

use std::fmt;
use std::time::Duration;

/// A failed model request.
#[derive(Debug)]
pub enum Error {
    /// The provider answered with an error status.
    Api(ApiError),
    /// The provider reported an error in the middle of the stream.
    Stream {
        /// The provider's error type, such as `overloaded_error`.
        kind: String,
        /// The provider's message.
        message: String,
    },
    /// The connection failed or timed out.
    Transport(reqwest::Error),
    /// The stream ended before the reply was complete.
    Truncated(String),
    /// The stream broke the protocol: invalid UTF-8, invalid JSON, or out-of-order events.
    Protocol(String),
    /// The request could not be built: a message or tool the adapter cannot encode.
    Encode(String),
    /// The client could not be set up.
    Config(String),
}

/// An error status from a provider.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ApiError {
    /// The HTTP status.
    pub status: u16,
    /// The provider's error type, such as `invalid_request_error`.
    pub kind: Option<String>,
    /// The provider's message, or the start of the body when it sent no structured error.
    pub message: String,
    /// The provider's request id, for support requests.
    pub request_id: Option<String>,
    /// How long the provider asked the client to wait before retrying.
    pub retry_after: Option<Duration>,
    /// What the error's headers said about limits: a refused request names the window that ran
    /// out and when it resets.
    pub quota: Option<Box<crate::quota::Quota>>,
}

impl Error {
    /// Whether retrying the same request can succeed: rate limits, overload, server errors, and
    /// broken connections. The client retries these itself, but only before any output reached
    /// the caller.
    ///
    /// A connection that was refused or whose host cannot be resolved is not retried: nothing
    /// about the request changes by waiting, and a wrong `--base-url` would otherwise sit through
    /// the whole backoff before saying so.
    #[must_use]
    pub fn is_retryable(&self) -> bool {
        match self {
            Self::Api(error) => {
                // A spent quota is a 429 too, but waiting does not refill it: the retries would
                // only delay the next key, or the error.
                let spent = error.kind.as_deref() == Some("insufficient_quota");
                (matches!(error.status, 408 | 409 | 429 | 500..=599) && !spent)
                    || error.kind.as_deref() == Some("overloaded_error")
            }
            Self::Stream { kind, .. } => matches!(
                kind.as_str(),
                "overloaded_error" | "api_error" | "rate_limit_error"
            ),
            Self::Transport(error) => !refused(error),
            Self::Truncated(_) => true,
            Self::Protocol(_) | Self::Encode(_) | Self::Config(_) => false,
        }
    }

    /// Whether the stream broke in the middle of a reply in a way that asking again can mend:
    /// it ended early, the provider reported a transient error as an event (`api_error`,
    /// `overloaded_error`, a rate limit), or the connection dropped. Not a refusal at the start
    /// of the request, which the client has already retried, nor an error asking again cannot
    /// change.
    #[must_use]
    pub fn is_cut_stream(&self) -> bool {
        matches!(
            self,
            Self::Truncated(_) | Self::Stream { .. } | Self::Transport(_)
        ) && self.is_retryable()
    }

    /// Whether the provider refused the key itself: out of quota or rate limited (429), payment
    /// needed (402), revoked or not allowed (401, 403). Another key for the same provider may be
    /// accepted where this one is not, which is what key rotation is for.
    #[must_use]
    pub fn is_key_refused(&self) -> bool {
        matches!(self, Self::Api(error) if matches!(error.status, 401 | 402 | 403 | 429))
            || matches!(
                self,
                Self::Stream { kind, .. } if kind == "rate_limit_error" || kind == "insufficient_quota"
            )
    }

    /// Whether the request was refused because the conversation does not fit the model's
    /// context window. Retrying it unchanged would fail the same way; compacting can help.
    ///
    /// Providers have no shared code for this, so it reads their wording: Anthropic's "prompt is
    /// too long", OpenAI-compatible servers' `context_length_exceeded` and "maximum context
    /// length", Gemini's "input token count exceeds the maximum", and a bare 413.
    #[must_use]
    pub fn is_context_overflow(&self) -> bool {
        let (status, kind, message) = match self {
            Self::Api(error) => (
                Some(error.status),
                error.kind.as_deref().unwrap_or_default(),
                error.message.as_str(),
            ),
            Self::Stream { kind, message } => (None, kind.as_str(), message.as_str()),
            _ => return false,
        };
        if kind == "context_length_exceeded" {
            return true;
        }
        if status == Some(413) {
            // Too large for the window, unless the provider says it is a rate: some answer 413
            // to a tokens-per-minute limit, which waiting fixes and a summary does not.
            let rated = message.to_ascii_lowercase();
            return !["per minute", "per min", "tpm", "rate limit"]
                .iter()
                .any(|phrase| rated.contains(phrase));
        }
        // A rate limit or an outage is not about size, whatever its message mentions.
        if status.is_some_and(|status| !matches!(status, 400 | 422)) && status != Some(413) {
            return false;
        }
        let message = message.to_ascii_lowercase();
        [
            "prompt is too long",
            "context_length_exceeded",
            "maximum context length",
            "context length",
            "context window",
            "input token count",
            "too many tokens",
            "request too large",
            "exceeds the maximum number of tokens",
        ]
        .iter()
        .any(|phrase| message.contains(phrase))
    }

    /// Whether the request was refused for its size in bytes: HTTP 413, or wording like
    /// `FUNCTION_PAYLOAD_TOO_LARGE` and "Request Entity Too Large", unless the provider says it
    /// is a rate. The token count can be small, so what helps is a smaller body (images are most
    /// of one), not a summary. Such a refusal is also [`Error::is_context_overflow`].
    #[must_use]
    pub fn is_payload_too_large(&self) -> bool {
        let (status, kind, message) = match self {
            Self::Api(error) => (
                Some(error.status),
                error.kind.as_deref().unwrap_or_default(),
                error.message.as_str(),
            ),
            Self::Stream { kind, message } => (None, kind.as_str(), message.as_str()),
            _ => return false,
        };
        let text = format!("{kind} {message}").to_ascii_lowercase();
        if ["per minute", "per min", "tpm", "rate limit"]
            .iter()
            .any(|phrase| text.contains(phrase))
        {
            return false;
        }
        status == Some(413)
            || [
                "payload_too_large",
                "payload too large",
                "entity too large",
                "request_too_large",
            ]
            .iter()
            .any(|phrase| text.contains(phrase))
    }

    /// Whether the request was refused over the output limit it carried: a 400 or 422 that names
    /// `max_tokens` or its kin, or says the completion does not fit. Asked again without the
    /// limit, it can succeed, which is what an output budget the harness added on its own does.
    ///
    /// Checked before [`Error::is_context_overflow`], whose wording ("maximum context length")
    /// such a refusal can share while compacting would not help.
    #[must_use]
    pub fn is_output_limit_refusal(&self) -> bool {
        let Self::Api(error) = self else {
            return false;
        };
        if !matches!(error.status, 400 | 422) {
            return false;
        }
        let message = error.message.to_ascii_lowercase();
        [
            "max_tokens",
            "max_completion_tokens",
            "max_output_tokens",
            "maxoutputtokens",
            "output token",
            "completion token",
            "in the completion",
        ]
        .iter()
        .any(|phrase| message.contains(phrase))
    }

    /// How long the provider asked the client to wait, when it said.
    #[must_use]
    pub const fn retry_after(&self) -> Option<Duration> {
        match self {
            Self::Api(error) => error.retry_after,
            _ => None,
        }
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Api(error) => error.fmt(f),
            Self::Stream { kind, message } => {
                write!(f, "the provider reported `{kind}` mid-stream: {message}")
            }
            Self::Transport(error) => write!(f, "connection failed: {}", with_causes(error)),
            Self::Truncated(detail) => write!(f, "the stream ended early: {detail}"),
            Self::Protocol(detail) => write!(f, "invalid response stream: {detail}"),
            Self::Encode(detail) => write!(f, "cannot encode the request: {detail}"),
            Self::Config(detail) => f.write_str(detail),
        }
    }
}

/// Whether a failed connection is one no retry can fix: refused, or a host that does not resolve.
/// A connect timeout or a connection dropped mid-request is another matter, and is retried.
fn refused(error: &reqwest::Error) -> bool {
    let text = with_causes(error);
    error.is_connect()
        && [
            "Connection refused",
            "dns error",
            "Name or service not known",
        ]
        .iter()
        .any(|needle| text.contains(needle))
}

/// `error` followed by each of its causes, separated by `: `. Library errors such as
/// `reqwest`'s keep the useful part ("Connection refused") in their causes.
pub fn with_causes(error: &dyn std::error::Error) -> String {
    let mut text = error.to_string();
    let mut source = error.source();
    while let Some(cause) = source {
        text.push_str(": ");
        text.push_str(&cause.to_string());
        source = cause.source();
    }
    text
}

impl std::error::Error for Error {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Transport(error) => Some(error),
            _ => None,
        }
    }
}

impl fmt::Display for ApiError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "HTTP {}", self.status)?;
        if let Some(kind) = &self.kind {
            write!(f, " {kind}")?;
        }
        write!(f, ": {}", self.message)?;
        if let Some(id) = &self.request_id {
            write!(f, " (request {id})")?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_stream_cut_in_the_middle_of_a_reply_is_told_from_one_asking_cannot_mend() {
        let event = |kind: &str| Error::Stream {
            kind: kind.to_owned(),
            message: "The stream ended before completion.".to_owned(),
        };
        // Cut, or a transient error event: the same request may succeed.
        assert!(Error::Truncated("nothing for 180 s".to_owned()).is_cut_stream());
        for kind in ["api_error", "overloaded_error", "rate_limit_error"] {
            assert!(event(kind).is_cut_stream(), "{kind}");
        }
        // An error asking again cannot change, and a refusal at the start of the request, which
        // the client has already retried.
        assert!(!event("invalid_request_error").is_cut_stream());
        assert!(!Error::Protocol("bad json".to_owned()).is_cut_stream());
        assert!(!Error::Encode("cannot encode".to_owned()).is_cut_stream());
        let overloaded = Error::Api(ApiError {
            status: 529,
            kind: Some("overloaded_error".to_owned()),
            message: String::new(),
            request_id: None,
            retry_after: None,
            quota: None,
        });
        assert!(overloaded.is_retryable() && !overloaded.is_cut_stream());
    }

    fn api(status: u16, kind: Option<&str>, message: &str) -> Error {
        Error::Api(ApiError {
            status,
            kind: kind.map(str::to_owned),
            message: message.to_owned(),
            request_id: None,
            retry_after: None,
            quota: None,
        })
    }

    #[test]
    fn a_refused_output_limit_is_told_from_other_errors() {
        for error in [
            api(
                400,
                None,
                "max_tokens is too large: 32000. This model supports at most 16384",
            ),
            api(
                400,
                Some("invalid_request_error"),
                "This model's maximum context length is 8192 tokens. However, you requested 40000 \
                 tokens (8000 in the messages, 32000 in the completion).",
            ),
            api(422, None, "max_completion_tokens must be at most 4096"),
        ] {
            assert!(error.is_output_limit_refusal(), "{error}");
        }
        for error in [
            api(
                400,
                None,
                "prompt is too long: 213461 tokens > 200000 maximum",
            ),
            api(429, None, "rate limit: too many output tokens per minute"),
            api(500, None, "max_tokens"),
            Error::Truncated("max_tokens".to_owned()),
        ] {
            assert!(!error.is_output_limit_refusal(), "{error}");
        }
    }

    #[test]
    fn providers_wording_for_a_full_context_is_recognized() {
        for error in [
            api(
                400,
                Some("invalid_request_error"),
                "prompt is too long: 213461 tokens > 200000 maximum",
            ),
            api(
                400,
                Some("invalid_request_error"),
                "This model's maximum context length is 131072 tokens.",
            ),
            api(400, Some("context_length_exceeded"), "anything"),
            api(
                400,
                None,
                "The input token count (1100000) exceeds the maximum number of tokens allowed",
            ),
            api(413, None, "payload"),
        ] {
            assert!(error.is_context_overflow(), "{error}");
        }
    }

    #[test]
    fn a_413_that_is_a_rate_is_not_a_full_context() {
        assert!(
            !api(
                413,
                None,
                "Request too large: limit 30000 tokens per minute (TPM)"
            )
            .is_context_overflow()
        );
        assert!(api(413, None, "Request Entity Too Large").is_context_overflow());
    }

    #[test]
    fn a_refusal_for_bytes_is_told_from_one_for_tokens() {
        for error in [
            api(413, None, "Request Entity Too Large"),
            api(413, Some("FUNCTION_PAYLOAD_TOO_LARGE"), "anything"),
            api(400, None, "payload too large for this function"),
            api(
                413,
                Some("request_too_large"),
                "Request exceeds the maximum size",
            ),
        ] {
            assert!(error.is_payload_too_large(), "{error}");
        }
        for error in [
            api(
                400,
                Some("invalid_request_error"),
                "prompt is too long: 213461 tokens > 200000 maximum",
            ),
            api(400, Some("context_length_exceeded"), "anything"),
            api(413, None, "limit 30000 tokens per minute (TPM)"),
            api(429, None, "slow down"),
        ] {
            assert!(!error.is_payload_too_large(), "{error}");
        }
        assert!(
            api(413, None, "Request Entity Too Large").is_context_overflow(),
            "a refusal for bytes still takes the ladder"
        );
    }

    #[test]
    fn an_unencodable_request_says_so_and_is_not_retried() {
        let error = Error::Encode("tool schema is not an object".to_owned());
        assert_eq!(
            error.to_string(),
            "cannot encode the request: tool schema is not an object"
        );
        assert!(!error.is_retryable());
        assert!(!error.is_context_overflow());
    }

    #[test]
    fn other_failures_are_not_overflow() {
        for error in [
            api(
                429,
                Some("rate_limit_error"),
                "context window quota exceeded",
            ),
            api(500, None, "context length"),
            api(
                400,
                Some("invalid_request_error"),
                "messages.0.role is invalid",
            ),
            Error::Truncated("context length".to_owned()),
        ] {
            assert!(!error.is_context_overflow(), "{error}");
        }
    }
}
