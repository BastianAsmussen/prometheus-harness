//! Serves a trace directory back, so a failure seen once can be run again offline.
//!
//! A directory written with `PROMETHEUS_TRACE` holds, per request, `<stem>.req.json` (what was
//! sent, without credentials) and `<stem>.sse` (what the provider answered, byte for byte). A
//! [`Replay`] listens on a local port and answers the Nth request it receives with the Nth
//! recorded reply, and says where the request differs from the recorded one. Point the harness at
//! [`Replay::base_url`] (`--base-url`) and the same conversation unfolds without the provider.
//!
//! Attempts that got no reply (an HTTP error, a dropped connection) leave a request and no
//! `.sse`; they are skipped, since the harness's own retry is what would meet them again. When
//! the harness sends more requests than were recorded, the connection is refused: that is the
//! divergence.

use std::collections::BTreeSet;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::path::Path;
use std::sync::mpsc::{Receiver, channel};
use std::thread::JoinHandle;

use serde_json::Value;

/// One recorded exchange: the request that was sent, when it was kept, and the reply.
struct Exchange {
    stem: String,
    request: Option<Value>,
    reply: Vec<u8>,
}

/// How one request met its recording.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Report {
    /// Which request this was, from 1; `0` for one that was not a prompt (a `GET` for the models,
    /// say), which got a 404 and used up no recording.
    pub n: usize,
    /// The recording it was answered from.
    pub stem: String,
    /// Where the request first differs from the recorded one, or `None` when it matches (or
    /// nothing was recorded to compare with).
    pub difference: Option<String>,
}

/// A running replay of a trace directory.
#[derive(Debug)]
pub struct Replay {
    addr: SocketAddr,
    total: usize,
    reports: Receiver<Report>,
    thread: Option<JoinHandle<()>>,
}

impl Replay {
    /// Loads `dir` and starts answering on a free local port.
    ///
    /// # Errors
    ///
    /// Returns an error when `dir` cannot be read, holds no recorded reply, or no port can be
    /// bound.
    pub fn start(dir: &Path) -> std::io::Result<Self> {
        let exchanges = load(dir)?;
        if exchanges.is_empty() {
            return Err(std::io::Error::new(
                std::io::ErrorKind::NotFound,
                format!("no recorded reply (*.sse) in {}", dir.display()),
            ));
        }
        let listener = TcpListener::bind(("127.0.0.1", 0))?;
        let addr = listener.local_addr()?;
        let total = exchanges.len();
        let (send, reports) = channel();
        let thread = std::thread::spawn(move || {
            for (index, exchange) in exchanges.into_iter().enumerate() {
                let report = loop {
                    let Ok((stream, _)) = listener.accept() else {
                        return;
                    };
                    let incoming = read_request(&stream);
                    if incoming.is_prompt() {
                        let difference = answer(stream, &incoming, &exchange);
                        break Report {
                            n: index + 1,
                            stem: exchange.stem,
                            difference,
                        };
                    }
                    // Not a prompt: say so, answer 404, and keep the recording for the next one.
                    refuse(stream);
                    let skipped = Report {
                        n: 0,
                        stem: String::new(),
                        difference: Some(format!(
                            "{}: not a prompt, answered 404 and not counted",
                            incoming.line
                        )),
                    };
                    if send.send(skipped).is_err() {
                        return;
                    }
                };
                if send.send(report).is_err() {
                    return;
                }
            }
        });
        Ok(Self {
            addr,
            total,
            reports,
            thread: Some(thread),
        })
    }

    /// Where to point the harness: an OpenAI-compatible or Anthropic base URL both end here.
    #[must_use]
    pub fn base_url(&self) -> String {
        format!("http://{}", self.addr)
    }

    /// How many replies are recorded.
    #[must_use]
    pub const fn total(&self) -> usize {
        self.total
    }

    /// Waits for the next request to be answered. `None` once every recorded reply was served.
    #[must_use]
    pub fn next(&self) -> Option<Report> {
        self.reports.recv().ok()
    }
}

impl Drop for Replay {
    fn drop(&mut self) {
        // The thread ends when every reply was served; one still waiting for a connection is
        // left to end with the process rather than waited for.
        if let Some(thread) = self.thread.take()
            && thread.is_finished()
        {
            thread.join().ok();
        }
    }
}

/// The recorded exchanges of `dir`, in the order they were made.
fn load(dir: &Path) -> std::io::Result<Vec<Exchange>> {
    let mut stems: Vec<String> = std::fs::read_dir(dir)?
        .flatten()
        .filter_map(|entry| {
            let name = entry.file_name().into_string().ok()?;
            name.strip_suffix(".sse").map(str::to_owned)
        })
        .collect();
    stems.sort_by_key(|stem| order(stem));
    stems
        .into_iter()
        .map(|stem| {
            let reply = std::fs::read(dir.join(format!("{stem}.sse")))?;
            let request = std::fs::read(dir.join(format!("{stem}.req.json")))
                .ok()
                .and_then(|bytes| serde_json::from_slice::<Value>(&bytes).ok())
                .map(|record| record["body"].clone());
            Ok(Exchange {
                stem,
                request,
                reply,
            })
        })
        .collect()
}

/// The stems of every request kept in `dir` (`<stem>.req.json`), in the order they were sent.
///
/// # Errors
///
/// Returns an error when `dir` cannot be read.
pub fn requests(dir: &Path) -> std::io::Result<Vec<String>> {
    let mut stems: Vec<String> = std::fs::read_dir(dir)?
        .flatten()
        .filter_map(|entry| {
            let name = entry.file_name().into_string().ok()?;
            name.strip_suffix(".req.json").map(str::to_owned)
        })
        .collect();
    stems.sort_by_key(|stem| order(stem));
    Ok(stems)
}

/// `<unix-ms>-<n>` as numbers, so `9-1` sorts before `10-0`.
fn order(stem: &str) -> (u128, u64, String) {
    let (millis, n) = stem.split_once('-').unwrap_or((stem, "0"));
    (
        millis.parse().unwrap_or(0),
        n.parse().unwrap_or(0),
        stem.to_owned(),
    )
}

/// What one request on a connection was: its first line, and its body.
struct Incoming {
    line: String,
    body: Vec<u8>,
}

impl Incoming {
    /// Whether it can be answered with a recorded reply: a `POST`, which is what sends a prompt.
    /// A harness may also ask a server about its models or limits, and those are not in the
    /// recording.
    fn is_prompt(&self) -> bool {
        self.line.starts_with("POST ")
    }
}

/// Answers a request that is not a prompt with a 404, leaving the recording untouched.
fn refuse(mut stream: TcpStream) {
    stream
        .write_all(b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")
        .and_then(|()| stream.flush())
        .ok();
}

/// Answers the prompt in `incoming` with the recorded reply, and says where it differs from the
/// recorded request.
fn answer(mut stream: TcpStream, incoming: &Incoming, exchange: &Exchange) -> Option<String> {
    let difference = match (
        &exchange.request,
        serde_json::from_slice::<Value>(&incoming.body),
    ) {
        (Some(recorded), Ok(sent)) => first_difference(recorded, &sent, "body"),
        (Some(_), Err(error)) => Some(format!("body: the request was not JSON ({error})")),
        (None, _) => None,
    };
    let head = format!(
        "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        exchange.reply.len()
    );
    stream
        .write_all(head.as_bytes())
        .and_then(|()| stream.write_all(&exchange.reply))
        .and_then(|()| stream.flush())
        .ok();
    difference
}

/// Reads the request on `stream`: its first line, and its body by `Content-Length` or chunk by
/// chunk.
fn read_request(stream: &TcpStream) -> Incoming {
    let mut reader = BufReader::new(stream);
    let mut line = String::new();
    reader.read_line(&mut line).ok();
    let line = line.trim_end().to_owned();
    let mut length = 0_usize;
    let mut chunked = false;
    loop {
        let mut header = String::new();
        if reader.read_line(&mut header).unwrap_or(0) == 0 || header == "\r\n" || header == "\n" {
            break;
        }
        if let Some((name, value)) = header.split_once(':') {
            if name.eq_ignore_ascii_case("content-length") {
                length = value.trim().parse().unwrap_or(0);
            } else if name.eq_ignore_ascii_case("transfer-encoding")
                && value.to_ascii_lowercase().contains("chunked")
            {
                chunked = true;
            }
        }
    }
    let mut body = Vec::new();
    if chunked {
        loop {
            let mut size = String::new();
            if reader.read_line(&mut size).unwrap_or(0) == 0 {
                break;
            }
            let size =
                usize::from_str_radix(size.trim().split(';').next().unwrap_or(""), 16).unwrap_or(0);
            if size == 0 {
                break;
            }
            let mut chunk = vec![0; size];
            if reader.read_exact(&mut chunk).is_err() {
                break;
            }
            body.extend_from_slice(&chunk);
            let mut end = String::new();
            reader.read_line(&mut end).ok();
        }
    } else {
        body.resize(length, 0);
        reader.read_exact(&mut body).ok();
    }
    Incoming { line, body }
}

/// Where `sent` first differs from `recorded`, as a path and what each held, or `None`.
#[must_use]
pub fn first_difference(recorded: &Value, sent: &Value, path: &str) -> Option<String> {
    match (recorded, sent) {
        (Value::Object(a), Value::Object(b)) => {
            let keys: BTreeSet<&String> = a.keys().chain(b.keys()).collect();
            keys.into_iter().find_map(|key| {
                let here = format!("{path}.{key}");
                match (a.get(key), b.get(key)) {
                    (Some(a), Some(b)) => first_difference(a, b, &here),
                    (Some(_), None) => Some(format!("{here}: recorded, not sent")),
                    (None, _) => Some(format!("{here}: sent, not recorded")),
                }
            })
        }
        (Value::Array(a), Value::Array(b)) => {
            if a.len() != b.len() {
                return Some(format!(
                    "{path}: {} items recorded, {} sent",
                    a.len(),
                    b.len()
                ));
            }
            a.iter()
                .zip(b)
                .enumerate()
                .find_map(|(index, (a, b))| first_difference(a, b, &format!("{path}[{index}]")))
        }
        _ if recorded == sent => None,
        (Value::String(a), Value::String(b)) => Some(format!(
            "{path}: first differs at character {}: recorded {}, sent {}",
            common_prefix(a, b),
            around(a, common_prefix(a, b)),
            around(b, common_prefix(a, b)),
        )),
        _ => Some(format!(
            "{path}: recorded {}, sent {}",
            brief(recorded),
            brief(sent)
        )),
    }
}

/// How many characters `a` and `b` start with in common.
fn common_prefix(a: &str, b: &str) -> usize {
    a.chars().zip(b.chars()).take_while(|(a, b)| a == b).count()
}

/// The text around the `at`th character of `text`, as a JSON string: a few characters before and
/// a line's worth after.
fn around(text: &str, at: usize) -> String {
    let start = at.saturating_sub(20);
    let shown: String = text.chars().skip(start).take(80).collect();
    let more = if text.chars().count() > start + 80 {
        "…"
    } else {
        ""
    };
    let before = if start > 0 { "…" } else { "" };
    format!("{before}{}{more}", Value::String(shown))
}

/// `value` as JSON, cut to a line's worth.
fn brief(value: &Value) -> String {
    let text = value.to_string();
    if text.chars().count() <= 100 {
        return text;
    }
    let cut: String = text.chars().take(100).collect();
    format!("{cut}…")
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn the_first_difference_is_named_by_path() {
        let recorded = json!({"model": "m", "messages": [{"role": "user", "content": "a"}]});
        let sent = json!({"model": "m", "messages": [{"role": "user", "content": "b"}]});
        assert_eq!(
            first_difference(&recorded, &sent, "body").as_deref(),
            Some(
                "body.messages[0].content: first differs at character 0: recorded \"a\", sent \"b\""
            )
        );
        assert_eq!(first_difference(&recorded, &recorded, "body"), None);
        let long = json!({"s": format!("{}A tail", "x".repeat(300))});
        let other = json!({"s": format!("{}B tail", "x".repeat(300))});
        let found = first_difference(&long, &other, "body").expect("a difference");
        assert!(found.contains("first differs at character 300"), "{found}");
        assert!(
            found.contains("A tail") && found.contains("B tail"),
            "{found}"
        );
        let longer = json!({"model": "m", "messages": []});
        assert_eq!(
            first_difference(&recorded, &longer, "body").as_deref(),
            Some("body.messages: 1 items recorded, 0 sent")
        );
    }

    #[test]
    fn stems_sort_by_number_not_text() {
        let mut stems = vec!["10-0".to_owned(), "9-1".to_owned(), "9-0".to_owned()];
        stems.sort_by_key(|stem| order(stem));
        assert_eq!(stems, ["9-0", "9-1", "10-0"]);
    }

    #[test]
    fn serves_the_recorded_reply_and_reports_the_difference() {
        let dir = std::env::temp_dir().join(format!("prometheus-replay-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("temp dir");
        std::fs::write(dir.join("1-0.sse"), b"data: hello\n\n").expect("write sse");
        std::fs::write(
            dir.join("1-0.req.json"),
            serde_json::to_vec(&json!({"body": {"q": "recorded"}})).expect("json"),
        )
        .expect("write req");
        let replay = Replay::start(&dir).expect("start");
        assert_eq!(replay.total(), 1);

        // A question about the models is not a prompt: it gets a 404 and uses up no recording.
        let mut probe = TcpStream::connect(replay.addr).expect("connect");
        probe
            .write_all(b"GET /v1/models HTTP/1.1\r\nHost: x\r\n\r\n")
            .expect("probe");
        let mut refused = String::new();
        probe.read_to_string(&mut refused).expect("refusal");
        assert!(refused.starts_with("HTTP/1.1 404"), "{refused}");
        let skipped = replay.next().expect("a report of the skipped request");
        assert_eq!(skipped.n, 0);
        assert_eq!(
            skipped.difference.as_deref(),
            Some("GET /v1/models HTTP/1.1: not a prompt, answered 404 and not counted")
        );

        let mut stream = TcpStream::connect(replay.addr).expect("connect");
        let body = br#"{"q":"sent"}"#;
        write!(
            stream,
            "POST /v1/x HTTP/1.1\r\nHost: x\r\nContent-Length: {}\r\n\r\n",
            body.len()
        )
        .expect("head");
        stream.write_all(body).expect("body");
        let mut served = String::new();
        stream.read_to_string(&mut served).expect("reply");
        assert!(served.ends_with("data: hello\n\n"), "{served}");

        let report = replay.next().expect("a report");
        assert_eq!(report.stem, "1-0");
        assert_eq!(
            report.difference.as_deref(),
            Some("body.q: first differs at character 0: recorded \"recorded\", sent \"sent\"")
        );
        assert_eq!(replay.next(), None);
    }
}
