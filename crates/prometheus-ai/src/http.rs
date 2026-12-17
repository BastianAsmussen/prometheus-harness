//! Streaming over HTTP: request retries, error statuses, and SSE decoding.

use std::fmt::Write as _;
use std::sync::OnceLock;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use serde::Deserialize;

use crate::error::with_causes;
use crate::{ApiError, Error, Response, StreamEvent, sse};

/// Turns one provider's event stream into neutral events and a final [`Response`].
pub trait Decode: Send {
    /// Handles one event. Returns `true` once the reply is complete.
    ///
    /// # Errors
    ///
    /// Returns an error when the event is malformed or reports a provider error.
    fn event(
        &mut self,
        event: sse::Event,
        emit: &mut dyn FnMut(StreamEvent),
    ) -> Result<bool, Error>;

    /// Ends decoding. `complete` says whether the provider marked the reply as finished.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Truncated`] when the stream ended before the reply was complete.
    fn finish(self, complete: bool, emit: &mut dyn FnMut(StreamEvent)) -> Result<Response, Error>
    where
        Self: Sized;
}

/// Incremental decoding of raw stream bytes, as they arrive.
#[derive(Debug, Default)]
pub struct Feed<D> {
    parser: sse::Parser,
    decoder: D,
    events: Vec<sse::Event>,
    complete: bool,
}

impl<D: Decode> Feed<D> {
    /// Starts decoding with `decoder`.
    #[must_use]
    pub fn new(decoder: D) -> Self {
        Self {
            parser: sse::Parser::default(),
            decoder,
            events: Vec::new(),
            complete: false,
        }
    }

    /// Decodes the next chunk of bytes. Returns `true` once the reply is complete; later bytes
    /// are ignored.
    ///
    /// # Errors
    ///
    /// Returns an error when the stream is malformed or reports a provider error.
    pub fn push(&mut self, bytes: &[u8], emit: &mut dyn FnMut(StreamEvent)) -> Result<bool, Error> {
        if self.complete {
            return Ok(true);
        }
        self.parser.feed(bytes, &mut self.events)?;
        self.drain(emit)?;
        Ok(self.complete)
    }

    /// Ends the stream and returns the reply.
    ///
    /// # Errors
    ///
    /// Returns an error when the stream is malformed or ended before the reply was complete.
    pub fn finish(mut self, emit: &mut dyn FnMut(StreamEvent)) -> Result<Response, Error> {
        if !self.complete {
            self.parser.finish(&mut self.events)?;
            self.drain(emit)?;
        }
        self.decoder.finish(self.complete, emit)
    }

    fn drain(&mut self, emit: &mut dyn FnMut(StreamEvent)) -> Result<(), Error> {
        for event in self.events.drain(..) {
            if self.decoder.event(event, emit)? {
                self.complete = true;
                break;
            }
        }
        Ok(())
    }
}

/// Decodes a complete recorded stream, such as a test fixture.
///
/// # Errors
///
/// Returns an error when the stream is malformed, reports a provider error, or is incomplete.
pub fn decode<D: Decode>(
    decoder: D,
    bytes: &[u8],
    emit: &mut dyn FnMut(StreamEvent),
) -> Result<Response, Error> {
    let mut feed = Feed::new(decoder);
    feed.push(bytes, emit)?;
    feed.finish(emit)
}

/// When to retry a failed request.
///
/// Retries happen only while no block has reached the caller, so a retry never duplicates
/// output. A provider's `retry-after` header overrides the backoff. However many retries are
/// left, none starts once `budget` has passed since the request began.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RetryPolicy {
    /// Retries after the first attempt: ten by default.
    pub max_retries: u32,
    /// The first backoff; each retry doubles it, up to 30 seconds.
    pub base_delay: Duration,
    /// How long a reply that has started may go without making progress before it counts as
    /// stalled. Keep-alive comments and pings are not progress.
    pub stall: Duration,
    /// How long a remote server may send only keep-alives, and no reply, before the attempt is
    /// abandoned and retried. A queueing server or proxy sends those while it holds a request
    /// that nothing is working on, and closes the connection only after ten minutes or more.
    pub first_event: Duration,
    /// How long all attempts together may take before a retryable failure is returned instead
    /// of retried: without it every attempt could wait out its own timeout, ten times over.
    pub budget: Duration,
}

impl Default for RetryPolicy {
    fn default() -> Self {
        Self {
            max_retries: 10,
            base_delay: Duration::from_millis(500),
            stall: STALL,
            first_event: FIRST_EVENT,
            budget: BUDGET,
        }
    }
}

impl RetryPolicy {
    pub(crate) fn delay(&self, retry: u32, retry_after: Option<Duration>) -> Duration {
        /// The longest backoff the client picks for itself.
        const BACKOFF_CAP: Duration = Duration::from_secs(30);
        /// The longest wait the provider can ask for. A rate limit that says to wait a minute is
        /// obeyed, not cut short to retry into the same refusal.
        const ASKED_CAP: Duration = Duration::from_secs(120);
        let backoff = self.base_delay.saturating_mul(1_u32 << retry.min(6));
        let wait =
            retry_after.map_or_else(|| backoff.min(BACKOFF_CAP), |asked| asked.min(ASKED_CAP));
        // Up to a quarter on top, so clients that failed together do not retry together.
        let thousandths = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |now| now.subsec_nanos() % 1000);
        wait + wait / 4 * thousandths / 1000
    }
}

/// The HTTP client every provider shares.
///
/// It sends a `prometheus/<version>` user agent, gives up connecting after 30 seconds, and
/// allows 10 minutes of silence before the first chunk: a local server can take that long to
/// process a large prompt before the first token. TCP and HTTP/2 keep-alive probes find a dead
/// connection long before that. Once chunks flow, [`RetryPolicy::stall`] and
/// [`RetryPolicy::first_event`] judge the silence, by events and not by bytes.
///
/// TLS trusts the system's CA certificates, the same set the rest of the system uses.
///
/// # Errors
///
/// Returns [`Error::Config`] when TLS cannot be set up, most often because the system has no CA
/// certificates.
pub fn client() -> Result<reqwest::Client, Error> {
    // Built once: parsing the system's CA bundle for the TLS roots takes milliseconds, and a
    // client is a handle to a shared connection pool, so every caller can hold a clone.
    static CLIENT: OnceLock<Result<reqwest::Client, String>> = OnceLock::new();
    CLIENT
        .get_or_init(build_client)
        .clone()
        .map_err(Error::Config)
}

fn build_client() -> Result<reqwest::Client, String> {
    reqwest::Client::builder()
        .user_agent(concat!("prometheus/", env!("CARGO_PKG_VERSION")))
        .connect_timeout(Duration::from_secs(30))
        .read_timeout(Duration::from_secs(600))
        // A pooled connection that died while idle (a laptop that slept, a NAT that forgot it)
        // is found by probes within a minute, not by the ten minutes of read timeout.
        .tcp_keepalive(Duration::from_secs(30))
        .http2_keep_alive_interval(Duration::from_secs(30))
        .http2_keep_alive_timeout(Duration::from_secs(20))
        .http2_keep_alive_while_idle(true)
        .build()
        .map_err(|error| {
            let mut message = format!("cannot create the HTTP client: {}", with_causes(&error));
            if message.contains("CA certificates") {
                message.push_str(
                    "; install your distribution's CA certificates, or point SSL_CERT_FILE at a \
                     certificate bundle",
                );
            }
            message
        })
}

/// Sends a request built by `build`, retrying per `retry`, and streams the reply to `on_event`.
pub async fn stream<D: Decode>(
    retry: RetryPolicy,
    build: impl Fn() -> reqwest::RequestBuilder + Send + Sync,
    new_decoder: impl Fn() -> D + Send + Sync,
    on_event: &mut (dyn FnMut(StreamEvent) + Send),
) -> Result<Response, Error> {
    let mut retries = 0;
    let began = std::time::Instant::now();
    loop {
        let mut emitted = false;
        let result = attempt(
            build(),
            new_decoder(),
            (retry.stall, retry.first_event),
            on_event,
            &mut emitted,
        )
        .await;
        match result {
            Err(error)
                if !emitted
                    && retries < retry.max_retries
                    && began.elapsed() < retry.budget
                    && error.is_retryable() =>
            {
                if let Error::Api(api) = &error
                    && let Some(quota) = api.quota.as_deref()
                {
                    on_event(StreamEvent::Quota(quota.clone()));
                }
                let delay = retry.delay(retries, error.retry_after());
                tracing::info!(
                    kind = "retry",
                    attempt = retries + 1,
                    of = retry.max_retries,
                    delay_ms = u64::try_from(delay.as_millis()).unwrap_or(u64::MAX),
                    reason = %retry_reason(&error),
                );
                on_event(StreamEvent::Retrying {
                    attempt: retries + 1,
                    of: retry.max_retries,
                    delay,
                    reason: retry_reason(&error),
                });
                tokio::time::sleep(delay).await;
                retries += 1;
            }
            done => return done,
        }
    }
}

/// A failure in a few words, for the retry line: `HTTP 429 rate_limit_error`.
pub fn retry_reason(error: &Error) -> String {
    match error {
        Error::Api(api) => api.kind.as_ref().map_or_else(
            || format!("HTTP {}", api.status),
            |kind| format!("HTTP {} {kind}", api.status),
        ),
        Error::Stream { kind, .. } => kind.clone(),
        Error::Transport(_) => "connection failed".to_owned(),
        Error::Truncated(_) => "the stream ended early".to_owned(),
        Error::Protocol(_) | Error::Encode(_) | Error::Config(_) => "error".to_owned(),
    }
}

/// What `headers` say about limits.
pub fn quota_from(headers: &reqwest::header::HeaderMap) -> Option<crate::quota::Quota> {
    crate::quota::from_headers(&|name| {
        headers
            .get(name)
            .and_then(|value| value.to_str().ok())
            .map(str::to_owned)
    })
}

async fn attempt<D: Decode>(
    request: reqwest::RequestBuilder,
    decoder: D,
    (stall, first_event): (Duration, Duration),
    on_event: &mut (dyn FnMut(StreamEvent) + Send),
    emitted: &mut bool,
) -> Result<Response, Error> {
    let trace = std::env::var_os(TRACE_ENV).map(std::path::PathBuf::from);
    let stem = Tape::stem();
    if let Some(dir) = &trace {
        trace_request(dir, &stem, &request);
    }
    let mut response = request.send().await.map_err(Error::Transport)?;
    if !response.status().is_success() {
        return Err(Error::Api(api_error(response).await));
    }
    if let Some(quota) = quota_from(response.headers()) {
        on_event(StreamEvent::Quota(quota));
    }
    // Set by every event the decoder produced for the caller. A chunk that only held an SSE
    // comment (`: keep-alive`), a ping or a blank line makes none: a queueing server or proxy
    // sends those while nothing is being generated, so they are bytes but not progress.
    let progressed = std::sync::atomic::AtomicBool::new(false);
    let mut emit = |event: StreamEvent| {
        *emitted |= matches!(event, StreamEvent::BlockStarted { .. });
        if !event.is_meta() {
            progressed.store(true, std::sync::atomic::Ordering::Relaxed);
        }
        on_event(event);
    };
    let first_event = (!is_local(response.url())).then_some(first_event);
    let mut feed = Feed::new(decoder);
    let recording = trace.or_else(|| std::env::var_os(RECORD_ENV).map(std::path::PathBuf::from));
    let mut tape = Tape::open_as(recording.as_deref(), &stem);
    let mut watch = Watch::new(stall, first_event);
    loop {
        // With no chunk at all, a local server may be reading a large prompt and a model may be
        // thinking without saying so, which the client's own read timeout allows for. Once bytes
        // flow, silence that makes no progress is a stalled stream: say so, instead of leaving the
        // operator waiting out ten minutes, or for as long as a server keeps sending keep-alives.
        let next = match watch.limit() {
            Some(limit) => match tokio::time::timeout(limit, response.chunk()).await {
                Ok(next) => next,
                Err(_) => return Err(watch.stalled()),
            },
            None => response.chunk().await,
        };
        let Some(chunk) = next.map_err(Error::Transport)? else {
            break;
        };
        tape.write(&chunk);
        let done = feed.push(&chunk, &mut emit)?;
        watch.chunk(progressed.swap(false, std::sync::atomic::Ordering::Relaxed));
        if done {
            break;
        }
    }
    feed.finish(&mut emit)
}

/// How a reply's silence is judged: by progress, not by bytes.
///
/// A chunk that carried no event restarts nothing. Before the first chunk there is no limit here,
/// only the client's read timeout. Once chunks arrive the limit is `stall` from the last event,
/// or from the first chunk while there is no event yet; a remote server gets `first_event`
/// instead for that first wait, since a model may think before its first token.
struct Watch {
    stall: Duration,
    first_event: Option<Duration>,
    /// Whether any chunk has arrived.
    bytes: bool,
    /// Whether any event has.
    events: bool,
    /// When the reply last made progress, or when the first chunk arrived.
    since: Option<std::time::Instant>,
}

impl Watch {
    const fn new(stall: Duration, first_event: Option<Duration>) -> Self {
        Self {
            stall,
            first_event,
            bytes: false,
            events: false,
            since: None,
        }
    }

    /// Notes a chunk, and whether decoding it produced an event.
    fn chunk(&mut self, progressed: bool) {
        let now = std::time::Instant::now();
        if progressed {
            self.events = true;
            self.since = Some(now);
        } else if !self.bytes {
            self.since = Some(now);
        }
        self.bytes = true;
    }

    /// How much longer to wait for the next chunk, or `None` to leave it to the client's read
    /// timeout.
    fn limit(&self) -> Option<Duration> {
        if !self.bytes {
            return None;
        }
        let allowed = if self.events {
            self.stall
        } else {
            self.first_event.unwrap_or(self.stall)
        };
        Some(allowed.saturating_sub(self.since.map_or(Duration::ZERO, |since| since.elapsed())))
    }

    fn stalled(&self) -> Error {
        match self.first_event {
            Some(allowed) if !self.events => Error::Truncated(format!(
                "the provider sent only keep-alives for {} s, and no reply",
                allowed.as_secs_f32()
            )),
            _ => Error::Truncated(format!(
                "the provider sent nothing for {} s mid-reply",
                self.stall.as_secs_f32()
            )),
        }
    }
}

/// Whether a server sits on this machine or its own network, where a long wait for the first
/// token means a large prompt being read, not a queue somewhere else.
fn is_local(url: &reqwest::Url) -> bool {
    let Some(host) = url.host_str() else {
        return false;
    };
    let host = host.trim_start_matches('[').trim_end_matches(']');
    host.parse::<std::net::IpAddr>().map_or_else(
        |_| {
            let name = host.to_ascii_lowercase();
            name == "localhost"
                || name
                    .rsplit_once('.')
                    .is_some_and(|(_, tld)| tld == "localhost" || tld == "local")
        },
        is_private,
    )
}

fn is_private(ip: std::net::IpAddr) -> bool {
    match ip {
        // 100.64.0.0/10 is the carrier-grade range tailscale and friends use.
        std::net::IpAddr::V4(ip) => {
            ip.is_loopback()
                || ip.is_private()
                || ip.is_link_local()
                || (ip.octets()[0] == 100 && ip.octets()[1] & 0b1100_0000 == 0b0100_0000)
        }
        std::net::IpAddr::V6(ip) => {
            ip.is_loopback()
                || ip.segments()[0] & 0xfe00 == 0xfc00
                || ip.to_ipv4_mapped().is_some_and(|v4| is_private(v4.into()))
        }
    }
}

/// The environment variable naming a directory to record each reply's raw stream into.
pub const RECORD_ENV: &str = "PROMETHEUS_RECORD";

/// A reply's raw stream, copied to a file as it arrives, when the operator asked for it.
///
/// A reply that went wrong in real use is hard to reproduce: the provider will not say the same
/// thing twice. With `PROMETHEUS_RECORD=dir` set, every reply is written to
/// `dir/<unix-ms>-<n>.sse` exactly as the server sent it, ready to become a fixture for the
/// decoder tests in `tests/fixtures`. Recording never fails a request: a file that cannot be
/// written ends the recording, silently.
struct Tape(Option<std::fs::File>);

impl Tape {
    #[cfg(test)]
    fn open(dir: Option<&std::path::Path>) -> Self {
        Self::open_as(dir, &Self::stem())
    }

    /// The name a request and its reply share: `<unix-ms>-<n>`.
    fn stem() -> String {
        static COUNT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let millis = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |now| now.as_millis());
        let n = COUNT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        format!("{millis}-{n}")
    }

    fn open_as(dir: Option<&std::path::Path>, stem: &str) -> Self {
        let Some(dir) = dir else {
            return Self(None);
        };
        let file = std::fs::create_dir_all(dir)
            .and_then(|()| std::fs::File::create(dir.join(format!("{stem}.sse"))))
            .ok();
        Self(file)
    }

    fn write(&mut self, chunk: &[u8]) {
        use std::io::Write as _;
        if let Some(file) = &mut self.0
            && file.write_all(chunk).is_err()
        {
            self.0 = None;
        }
    }
}

/// The environment variable naming a directory to trace into: each request as `<stem>.req.json`
/// beside its reply `<stem>.sse`. Unlike [`RECORD_ENV`] it keeps the request, which holds the
/// prompt, so it is for a developer debugging on purpose and never on by default.
pub const TRACE_ENV: &str = "PROMETHEUS_TRACE";

/// Writes what `request` sends to `dir/<stem>.req.json`, without anything that authenticates it:
/// no header whose name mentions a key, token, secret, auth or cookie, and no query string in
/// the URL. Tracing never fails a request: what cannot be written is dropped.
fn trace_request(dir: &std::path::Path, stem: &str, request: &reqwest::RequestBuilder) {
    let Some(built) = request.try_clone().and_then(|clone| clone.build().ok()) else {
        return;
    };
    let mut url = built.url().clone();
    url.set_query(None);
    let headers: serde_json::Map<String, serde_json::Value> = built
        .headers()
        .iter()
        .filter(|(name, _)| {
            let name = name.as_str();
            !["key", "token", "secret", "auth", "cookie"]
                .iter()
                .any(|word| name.contains(word))
        })
        .map(|(name, value)| {
            (
                name.as_str().to_owned(),
                serde_json::Value::String(String::from_utf8_lossy(value.as_bytes()).into_owned()),
            )
        })
        .collect();
    let body =
        built
            .body()
            .and_then(|body| body.as_bytes())
            .map_or(serde_json::Value::Null, |bytes| {
                serde_json::from_slice(bytes).unwrap_or_else(|_| {
                    serde_json::Value::String(String::from_utf8_lossy(bytes).into_owned())
                })
            });
    let record = serde_json::json!({
        "url": url.as_str(),
        "method": built.method().as_str(),
        "headers": headers,
        "body": body,
    });
    std::fs::create_dir_all(dir)
        .and_then(|()| {
            std::fs::write(
                dir.join(format!("{stem}.req.json")),
                serde_json::to_vec_pretty(&record).unwrap_or_default(),
            )
        })
        .ok();
}

/// How long a reply that has started may go without making progress before it counts as stalled.
const STALL: Duration = Duration::from_secs(180);

/// How long a remote server may send only keep-alives before the attempt is abandoned. Longer
/// than [`STALL`]: a model can think a while before its first token, behind a proxy that keeps
/// the connection warm meanwhile.
const FIRST_EVENT: Duration = Duration::from_secs(300);

/// How long all of a request's attempts may take before a retryable failure is returned.
const BUDGET: Duration = Duration::from_secs(600);

/// Reads an error response. Anthropic and OpenAI-compatible servers both send
/// `{"error": {"type": …, "message": …}}`; anything else is quoted.
pub async fn api_error(response: reqwest::Response) -> ApiError {
    #[derive(Deserialize)]
    struct Envelope {
        error: Option<Body>,
        request_id: Option<String>,
    }
    #[derive(Deserialize)]
    struct Body {
        #[serde(rename = "type")]
        kind: Option<String>,
        message: Option<String>,
        param: Option<String>,
    }

    let status = response.status();
    let header = |name: &str| {
        response
            .headers()
            .get(name)
            .and_then(|value| value.to_str().ok())
            .map(str::to_owned)
    };
    let retry_after = header("retry-after")
        .and_then(|value| value.trim().parse::<f64>().ok())
        .and_then(|seconds| Duration::try_from_secs_f64(seconds).ok());
    let header_request_id = header("request-id").or_else(|| header("x-request-id"));
    let quota = quota_from(response.headers());
    let body = response.text().await.unwrap_or_default();

    let envelope = serde_json::from_str::<Envelope>(&body).ok();
    let request_id = envelope
        .as_ref()
        .and_then(|envelope| envelope.request_id.clone())
        .or(header_request_id);
    let error = envelope.and_then(|envelope| envelope.error);
    let kind = error.as_ref().and_then(|error| error.kind.clone());
    let mut message = error
        .as_ref()
        .and_then(|error| error.message.clone())
        .unwrap_or_else(|| quote_body(&body, status));
    if let Some(param) = error.and_then(|error| error.param)
        && !param.trim().is_empty()
        && !message.contains(&param)
    {
        let _ = write!(message, " (parameter: {param})");
    }
    ApiError {
        status: status.as_u16(),
        kind,
        message,
        request_id,
        retry_after,
        quota: quota.map(Box::new),
    }
}

fn quote_body(body: &str, status: reqwest::StatusCode) -> String {
    const LIMIT: usize = 300;
    let body = body.trim();
    if body.is_empty() {
        return status
            .canonical_reason()
            .unwrap_or("no error message")
            .to_owned();
    }
    match body.char_indices().nth(LIMIT) {
        Some((end, _)) => format!("{}…", &body[..end]),
        None => body.to_owned(),
    }
}

#[cfg(test)]
mod watch_tests {
    use super::*;

    const STALL_FOR: Duration = Duration::from_secs(180);
    const FIRST_FOR: Duration = Duration::from_secs(300);

    #[test]
    fn nothing_is_limited_here_before_the_first_chunk() {
        assert_eq!(Watch::new(STALL_FOR, Some(FIRST_FOR)).limit(), None);
    }

    #[test]
    fn a_remote_server_gets_the_longer_wait_for_its_first_event() {
        let mut watch = Watch::new(STALL_FOR, Some(FIRST_FOR));
        watch.chunk(false);
        let limit = watch.limit().expect("armed by the first chunk");
        assert!(limit > STALL_FOR && limit <= FIRST_FOR, "{limit:?}");
    }

    #[test]
    fn a_local_server_gets_the_stall_limit_from_its_first_chunk() {
        let mut watch = Watch::new(STALL_FOR, None);
        watch.chunk(false);
        let limit = watch.limit().expect("armed");
        assert!(limit <= STALL_FOR, "{limit:?}");
    }

    #[test]
    fn a_chunk_without_an_event_does_not_restart_the_clock() {
        let mut watch = Watch::new(Duration::from_millis(50), None);
        watch.chunk(true);
        std::thread::sleep(Duration::from_millis(60));
        watch.chunk(false);
        assert_eq!(watch.limit(), Some(Duration::ZERO));
        watch.chunk(true);
        assert!(watch.limit().is_some_and(|left| left > Duration::ZERO));
    }

    #[test]
    fn the_stall_error_says_what_kind_of_silence_it_was() {
        let mut watch = Watch::new(STALL_FOR, Some(FIRST_FOR));
        watch.chunk(false);
        assert!(watch.stalled().to_string().contains("only keep-alives"));
        watch.chunk(true);
        assert!(watch.stalled().to_string().contains("sent nothing for"));
    }

    #[test]
    fn servers_on_this_machine_or_its_network_are_local() {
        for url in [
            "http://localhost:8080/v1",
            "http://127.0.0.1:11434",
            "http://[::1]:8080",
            "http://192.168.1.20:8000",
            "http://10.0.0.5",
            "http://100.101.102.103:8000",
            "http://box.local/v1",
        ] {
            assert!(is_local(&url.parse().expect("url")), "{url}");
        }
        for url in [
            "https://api.cheaperinference.com/v1",
            "https://api.anthropic.com",
            "http://8.8.8.8",
            "http://100.128.0.1",
        ] {
            assert!(!is_local(&url.parse().expect("url")), "{url}");
        }
    }
}

#[cfg(test)]
mod tape_tests {
    use super::*;

    #[test]
    fn a_reply_is_copied_to_a_file_exactly_as_it_arrived_when_asked_for() {
        let dir = std::env::temp_dir().join(format!("prometheus-tape-{}", std::process::id()));
        let mut tape = Tape::open(Some(&dir));
        tape.write(b"event: ping\n");
        tape.write(b"data: {}\n\n");
        drop(tape);
        let files: Vec<_> = std::fs::read_dir(&dir)
            .expect("the directory is made")
            .map(|entry| entry.expect("entry").path())
            .collect();
        assert_eq!(files.len(), 1);
        assert_eq!(files[0].extension().and_then(|e| e.to_str()), Some("sse"));
        assert_eq!(
            std::fs::read_to_string(&files[0]).expect("read"),
            "event: ping\ndata: {}\n\n"
        );
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn a_traced_request_keeps_the_body_and_nothing_that_authenticates_it() {
        let dir = std::env::temp_dir().join(format!("prometheus-trace-{}", std::process::id()));
        let request = reqwest::Client::new()
            .post("http://127.0.0.1:9/v1/messages?key=SECRET-IN-QUERY")
            .header("x-api-key", "SECRET-IN-HEADER")
            .header("authorization", "Bearer SECRET-IN-BEARER")
            .header("anthropic-version", "2023-06-01")
            .json(&serde_json::json!({"model": "m", "messages": [{"role": "user"}]}));
        trace_request(&dir, "7-0", &request);
        let text = std::fs::read_to_string(dir.join("7-0.req.json")).expect("the request is kept");
        std::fs::remove_dir_all(&dir).ok();
        assert!(!text.contains("SECRET"), "{text}");
        let record: serde_json::Value = serde_json::from_str(&text).expect("json");
        assert_eq!(record["url"], "http://127.0.0.1:9/v1/messages");
        assert_eq!(record["headers"]["anthropic-version"], "2023-06-01");
        assert_eq!(record["body"]["model"], "m");
        assert_eq!(record["method"], "POST");
    }

    #[test]
    fn without_a_directory_nothing_is_recorded_and_nothing_fails() {
        let mut tape = Tape::open(None);
        tape.write(b"ignored");
        assert!(tape.0.is_none());
        // A directory that cannot be made ends the recording quietly.
        let mut broken = Tape::open(Some(std::path::Path::new("/proc/prometheus-no-such/dir")));
        broken.write(b"ignored");
        assert!(broken.0.is_none());
    }
}
