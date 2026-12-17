//! Provider clients against a local HTTP server: request shape, retries, and errors.

use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpListener;
use std::thread::{self, JoinHandle};
use std::time::Duration;

use prometheus_ai::{
    ContentBlock, Error, Message, Request, RetryPolicy, StopReason, StreamEvent, ToolSpec,
    anthropic, antigravity, client, gemini, openai,
};
use serde_json::{Value, json};

/// One request as the server received it.
struct Received {
    head: String,
    body: Value,
}

/// Serves `responses` in order, one per connection, and returns what each request carried.
fn serve(responses: Vec<String>) -> (String, JoinHandle<Vec<Received>>) {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
    let base = format!("http://{}", listener.local_addr().expect("address"));
    let handle = thread::spawn(move || {
        responses
            .into_iter()
            .map(|response| {
                let (stream, _) = listener.accept().expect("accept");
                let mut reader = BufReader::new(stream);
                let mut head = String::new();
                loop {
                    let mut line = String::new();
                    reader.read_line(&mut line).expect("read header");
                    if line == "\r\n" || line.is_empty() {
                        break;
                    }
                    head.push_str(&line);
                }
                let length = head
                    .lines()
                    .find_map(|line| {
                        line.to_ascii_lowercase()
                            .strip_prefix("content-length:")
                            .map(|value| value.trim().parse::<usize>().expect("length"))
                    })
                    .unwrap_or(0);
                let mut body = vec![0; length];
                reader.read_exact(&mut body).expect("read body");
                reader
                    .into_inner()
                    .write_all(response.as_bytes())
                    .expect("write response");
                Received {
                    head,
                    body: serde_json::from_slice(&body).expect("JSON body"),
                }
            })
            .collect()
    });
    (base, handle)
}

fn sse(body: &str) -> String {
    format!("HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\nconnection: close\r\n\r\n{body}")
}

fn status(code: u16, reason: &str, body: &str) -> String {
    format!(
        "HTTP/1.1 {code} {reason}\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{body}",
        body.len()
    )
}

const FAST_RETRY: RetryPolicy = RetryPolicy {
    max_retries: 2,
    base_delay: Duration::from_millis(1),
    stall: Duration::from_secs(180),
    first_event: Duration::from_secs(300),
    budget: Duration::from_secs(600),
};

fn anthropic_client(base: &str) -> anthropic::Client {
    let mut config = anthropic::Config::new("test-key", Some(base.to_owned()));
    config.retry = FAST_RETRY;
    anthropic::Client::new(client().expect("HTTP client"), config)
}

fn hello() -> Request {
    Request {
        model: anthropic::DEFAULT_MODEL.to_owned(),
        messages: vec![Message::user_text("Say hello.")],
        ..Request::default()
    }
}

fn run(
    client: &anthropic::Client,
    request: &Request,
) -> (Vec<StreamEvent>, Result<prometheus_ai::Response, Error>) {
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("runtime");
    let mut events = Vec::new();
    let result = runtime.block_on(client.stream(request, &mut |event| events.push(event)));
    (events, result)
}

#[test]
fn anthropic_request_uses_the_current_api_shape() {
    let (base, server) = serve(vec![sse(include_str!("fixtures/anthropic/text.sse"))]);
    let mut client_config = anthropic::Config::new("test-key", Some(base));
    // These default on only for the first-party URL; force them to check their wire form.
    client_config.server_fallbacks = true;
    client_config.eager_tool_input = true;
    client_config.auto_cache = true;
    let client = anthropic::Client::new(client().expect("HTTP client"), client_config);
    let request = Request {
        system: vec!["core rules".to_owned(), "project rules".to_owned()],
        tools: vec![ToolSpec {
            name: "read".to_owned(),
            description: "Read a file.".to_owned(),
            input_schema: json!({"type": "object", "properties": {"path": {"type": "string"}}}),
        }],
        ..hello()
    };

    let (_, response) = run(&client, &request);
    assert_eq!(response.expect("reply").text(), "Hello, world!");

    let [received] = server
        .join()
        .expect("server")
        .try_into()
        .ok()
        .expect("one request");
    for header in [
        "x-api-key: test-key",
        "anthropic-version: 2026-10-21",
        "anthropic-beta: server-side-fallback-2026-07-01",
        "user-agent: prometheus/",
    ] {
        assert!(
            received.head.contains(header),
            "missing `{header}` in\n{}",
            received.head
        );
    }
    let body = received.body;
    assert_eq!(body["model"], "claude-opus-5-5");
    assert_eq!(body["stream"], true);
    assert_eq!(body["max_tokens"], 64_000);
    assert_eq!(
        body["thinking"],
        json!({"type": "adaptive", "display": "summarized"})
    );
    assert_eq!(body["output_config"], json!({"effort": "high"}));
    assert_eq!(body["fallbacks"], "default");
    assert_eq!(body["cache_control"], json!({"type": "ephemeral"}));
    assert_eq!(
        body["system"][0],
        json!({"type": "text", "text": "core rules"})
    );
    assert_eq!(
        body["system"][1]["cache_control"],
        json!({"type": "ephemeral"}),
        "the last system section is the cache breakpoint"
    );
    assert_eq!(body["tools"][0]["eager_input_streaming"], true);
    assert_eq!(
        body["messages"],
        json!([{"role": "user", "content": [{"type": "text", "text": "Say hello."}]}])
    );
    assert!(body.get("temperature").is_none());
}

fn note(text: &str, turn: bool) -> ContentBlock {
    ContentBlock::Note {
        source: "intuition".to_owned(),
        text: text.to_owned(),
        turn,
    }
}

#[test]
fn notes_that_end_a_turn_become_system_messages_on_models_that_take_them() {
    let (base, server) = serve(vec![sse(include_str!("fixtures/anthropic/text.sse"))]);
    let mut client_config = anthropic::Config::new("test-key", Some(base));
    client_config.system_notes = true;
    let client = anthropic::Client::new(client().expect("HTTP client"), client_config);
    let request = Request {
        messages: vec![
            Message::User {
                content: vec![text("first"), note("an older note", false)],
            },
            Message::Assistant {
                content: vec![text("ok")],
            },
            Message::User {
                content: vec![note("mid-turn", true), text("second")],
            },
            Message::Assistant {
                content: vec![text("ok")],
            },
            Message::User {
                content: vec![text("third"), note("4 edits since the last test run", true)],
            },
        ],
        ..hello()
    };

    let (_, response) = run(&client, &request);
    response.expect("reply");
    let [received] = server
        .join()
        .expect("server")
        .try_into()
        .ok()
        .expect("one request");
    assert!(
        received
            .head
            .contains("anthropic-beta: mid-conversation-system-clear-at-2026-08-21"),
        "{}",
        received.head
    );
    let messages = &received.body["messages"];
    assert_eq!(messages[0]["role"], "user");
    assert_eq!(
        messages[1],
        json!({
            "role": "system",
            "content": "<harness_note source=\"intuition\">\nan older note\n</harness_note>",
        }),
        "a lasting note has no clear_at"
    );
    assert_eq!(
        messages[3]["content"][0]["text"],
        "<harness_note source=\"intuition\">\nmid-turn\n</harness_note>",
        "a note inside a turn stays labeled text"
    );
    assert_eq!(messages[5]["role"], "user");
    // The newest block that can carry it ends the cached prefix; a system note cannot.
    assert_eq!(
        messages[5]["content"],
        json!([{"type": "text", "text": "third", "cache_control": {"type": "ephemeral"}}])
    );
    assert_eq!(messages[6]["role"], "system");
    assert_eq!(messages[6]["clear_at"], "next_user_message");
    assert_eq!(messages.as_array().map(Vec::len), Some(7));
}

#[test]
fn other_models_get_notes_as_labeled_text() {
    let (base, server) = serve(vec![sse(include_str!("fixtures/anthropic/text.sse"))]);
    let mut client_config = anthropic::Config::new("test-key", Some(base));
    client_config.system_notes = true;
    let client = anthropic::Client::new(client().expect("HTTP client"), client_config);
    let request = Request {
        model: "claude-sonnet-5".to_owned(),
        messages: vec![Message::User {
            content: vec![text("hi"), note("remember the goal", true)],
        }],
        ..hello()
    };

    let (_, response) = run(&client, &request);
    response.expect("reply");
    let [received] = server
        .join()
        .expect("server")
        .try_into()
        .ok()
        .expect("one request");
    assert!(!received.head.contains("anthropic-beta"));
    assert_eq!(
        received.body["messages"],
        json!([{"role": "user", "content": [
            {"type": "text", "text": "hi"},
            {"type": "text", "text": "<harness_note source=\"intuition\">\nremember the goal\n</harness_note>",
                "cache_control": {"type": "ephemeral"}},
        ]}])
    );
}

#[test]
fn anthropic_custom_endpoints_get_conservative_defaults() {
    let (base, server) = serve(vec![sse(include_str!("fixtures/anthropic/text.sse"))]);
    let (_, response) = run(&anthropic_client(&base), &hello());
    response.expect("reply");

    let [received] = server
        .join()
        .expect("server")
        .try_into()
        .ok()
        .expect("one request");
    assert!(!received.head.contains("anthropic-beta"));
    assert!(received.body.get("fallbacks").is_none());
    assert!(received.body.get("cache_control").is_none());
}

#[test]
fn overload_before_output_is_retried() {
    let overloaded = status(
        529,
        "Overloaded",
        r#"{"type":"error","error":{"type":"overloaded_error","message":"Overloaded"}}"#,
    );
    let (base, server) = serve(vec![
        overloaded,
        sse(include_str!("fixtures/anthropic/start_only.sse")),
        sse(include_str!("fixtures/anthropic/text.sse")),
    ]);

    let (events, response) = run(&anthropic_client(&base), &hello());

    assert_eq!(
        response.expect("third attempt succeeds").text(),
        "Hello, world!"
    );
    assert_eq!(server.join().expect("server").len(), 3);
    let deltas = events
        .iter()
        .filter(|event| matches!(event, StreamEvent::TextDelta { .. }))
        .count();
    assert_eq!(deltas, 2, "output is delivered once");
}

#[test]
fn the_default_policy_tries_a_busy_server_eleven_times() {
    let busy = status(
        503,
        "Service Unavailable",
        r#"{"type":"error","error":{"type":"api_error","message":"Service Unavailable"}}"#,
    );
    let mut responses = vec![busy; 10];
    responses.push(sse(include_str!("fixtures/anthropic/text.sse")));
    let (base, server) = serve(responses);

    let mut config = anthropic::Config::new("test-key", Some(base));
    config.retry = RetryPolicy {
        base_delay: Duration::ZERO,
        ..RetryPolicy::default()
    };
    let client = anthropic::Client::new(client().expect("HTTP client"), config);

    let (events, response) = run(&client, &hello());

    assert_eq!(
        response.expect("the eleventh attempt succeeds").text(),
        "Hello, world!"
    );
    assert_eq!(
        server.join().expect("server").len(),
        11,
        "ten retries after the first attempt"
    );
    let attempts: Vec<u32> = events
        .iter()
        .filter_map(|event| match event {
            StreamEvent::Retrying { attempt, of, .. } => {
                assert_eq!(*of, 10, "the default policy announces ten retries");
                Some(*attempt)
            }
            _ => None,
        })
        .collect();
    assert_eq!(attempts, (1..=10).collect::<Vec<u32>>());
}

#[test]
fn client_errors_are_reported_and_not_retried() {
    let invalid = status(
        400,
        "Bad Request",
        r#"{"type":"error","error":{"type":"invalid_request_error","message":"max_tokens: too large"},"request_id":"req_123"}"#,
    );
    let (base, server) = serve(vec![invalid]);

    let (_, response) = run(&anthropic_client(&base), &hello());
    let error = response.expect_err("a 400 fails");

    assert_eq!(
        error.to_string(),
        "HTTP 400 invalid_request_error: max_tokens: too large (request req_123)"
    );
    assert!(!error.is_retryable());
    assert_eq!(server.join().expect("server").len(), 1);
}

#[test]
fn a_tool_schema_error_keeps_its_parameter_path_and_is_not_retried() {
    let invalid = status(
        400,
        "Bad Request",
        r#"{"error":{"type":"invalid_request_error","message":"Invalid schema","param":"tools.3.function.parameters.properties.state"}}"#,
    );
    let (base, server) = serve(vec![invalid]);

    let (_, response) = run(&anthropic_client(&base), &hello());
    let error = response.expect_err("a 400 fails");

    assert!(
        error
            .to_string()
            .contains("tools.3.function.parameters.properties.state")
    );
    assert!(!error.is_retryable());
    assert_eq!(server.join().expect("server").len(), 1);
}

#[test]
fn a_stream_cut_after_output_is_not_retried() {
    let (base, server) = serve(vec![sse(include_str!("fixtures/anthropic/truncated.sse"))]);

    let (events, response) = run(&anthropic_client(&base), &hello());

    assert!(matches!(response, Err(Error::Truncated(_))), "{response:?}");
    assert!(events.contains(&StreamEvent::TextDelta {
        index: 0,
        text: "Partial".to_owned()
    }));
    assert_eq!(server.join().expect("server").len(), 1);
}

#[test]
fn a_refused_request_is_returned_not_retried() {
    let (base, server) = serve(vec![sse(include_str!("fixtures/anthropic/refusal.sse"))]);

    let (_, response) = run(&anthropic_client(&base), &hello());

    assert!(matches!(
        response.expect("a refusal is a reply").stop_reason,
        StopReason::Refusal(_)
    ));
    assert_eq!(server.join().expect("server").len(), 1);
}

#[test]
fn openai_request_and_reply() {
    let (base, server) = serve(vec![sse(include_str!(
        "fixtures/openai/text_reasoning.sse"
    ))]);
    let mut config = openai::Config::new(format!("{base}/v1/"), Some("local-key".to_owned()));
    config.retry = FAST_RETRY;
    let client = openai::Client::new(client().expect("HTTP client"), config);
    let request = Request {
        model: "qwen3-8b".to_owned(),
        system: vec!["core rules".to_owned(), "project rules".to_owned()],
        messages: vec![Message::user_text("Say hello.")],
        ..Request::default()
    };

    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("runtime");
    let response = runtime
        .block_on(client.stream(&request, &mut |_| {}))
        .expect("reply");
    assert_eq!(response.text(), "Hello, world!");

    let [received] = server
        .join()
        .expect("server")
        .try_into()
        .ok()
        .expect("one request");
    assert!(
        received.head.starts_with("POST /v1/chat/completions "),
        "{}",
        received.head
    );
    assert!(received.head.contains("authorization: Bearer local-key"));
    assert_eq!(
        received.body["stream_options"],
        json!({"include_usage": true})
    );
    assert_eq!(
        received.body["messages"],
        json!([
            {"role": "system", "content": "core rules\n\nproject rules"},
            {"role": "user", "content": "Say hello."},
        ])
    );
}

fn text(text: &str) -> ContentBlock {
    ContentBlock::Text {
        text: text.to_owned(),
    }
}

#[test]
fn openai_gets_notes_as_labeled_text_after_the_tool_results() {
    let reply = include_str!("fixtures/openai/text_reasoning.sse");
    let (base, server) = serve(vec![sse(reply)]);
    let config = openai::Config::new(format!("{base}/v1/"), Some("local-key".to_owned()));
    let client = openai::Client::new(client().expect("HTTP client"), config);
    let request = Request {
        model: "local".to_owned(),
        messages: vec![
            Message::user_text("Read it."),
            Message::Assistant {
                content: vec![ContentBlock::ToolUse {
                    id: "c1".to_owned(),
                    name: "read".to_owned(),
                    input: json!({"path": "a"}),
                    input_error: None,
                }],
            },
            Message::User {
                content: vec![
                    ContentBlock::ToolResult {
                        tool_use_id: "c1".to_owned(),
                        content: "text".to_owned(),
                        is_error: false,
                    },
                    note("3 files read, none changed", true),
                ],
            },
        ],
        ..Request::default()
    };
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("runtime");
    runtime
        .block_on(client.stream(&request, &mut |_| {}))
        .expect("reply");
    let [received] = server
        .join()
        .expect("server")
        .try_into()
        .ok()
        .expect("one request");
    let messages = &received.body["messages"];
    assert_eq!(messages[2]["role"], "tool");
    assert_eq!(
        messages[3],
        json!({"role": "user", "content":
            "<harness_note source=\"intuition\">\n3 files read, none changed\n</harness_note>"})
    );
}

/// A server that sends `first` and then goes quiet for `quiet`, holding the connection open.
fn serve_then_stall(first: &str, quiet: Duration) -> String {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
    let base = format!("http://{}", listener.local_addr().expect("address"));
    let first = first.to_owned();
    thread::spawn(move || {
        let (stream, _) = listener.accept().expect("accept");
        let mut reader = BufReader::new(stream);
        let mut length = 0;
        loop {
            let mut line = String::new();
            reader.read_line(&mut line).expect("read header");
            if line == "\r\n" || line.is_empty() {
                break;
            }
            if let Some(value) = line.to_ascii_lowercase().strip_prefix("content-length:") {
                length = value.trim().parse().expect("length");
            }
        }
        let mut body = vec![0; length];
        reader.read_exact(&mut body).expect("read body");
        let mut stream = reader.into_inner();
        stream.write_all(first.as_bytes()).expect("write");
        stream.flush().ok();
        thread::sleep(quiet);
    });
    base
}

#[test]
fn a_reply_that_goes_quiet_mid_stream_is_reported_as_stalled_not_waited_out() {
    let first = "HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\n\r\n\
                 event: ping\ndata: {\"type\": \"ping\"}\n\n";
    let base = serve_then_stall(first, Duration::from_secs(4));
    let mut config = anthropic::Config::new("test-key", Some(base));
    config.retry = RetryPolicy {
        max_retries: 0,
        stall: Duration::from_millis(300),
        ..FAST_RETRY
    };
    let client = anthropic::Client::new(client().expect("HTTP client"), config);

    let started = std::time::Instant::now();
    let (_, result) = run(&client, &hello());

    let error = result.expect_err("a stalled stream is an error");
    assert!(
        matches!(&error, Error::Truncated(why) if why.contains("sent nothing for")),
        "{error}"
    );
    assert!(
        started.elapsed() < Duration::from_secs(3),
        "{:?}",
        started.elapsed()
    );
}

/// A server that answers and sends `opening` once, then `comment` every `every` for `count`
/// times, holding the connection open: a queue that keeps the connection warm while nothing is
/// generated.
fn serve_keepalives(opening: &str, comment: &str, every: Duration, count: u32) -> String {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
    let base = format!("http://{}", listener.local_addr().expect("address"));
    let (opening, comment) = (opening.to_owned(), comment.to_owned());
    thread::spawn(move || {
        let (stream, _) = listener.accept().expect("accept");
        let mut reader = BufReader::new(stream);
        let mut length = 0;
        loop {
            let mut line = String::new();
            reader.read_line(&mut line).expect("read header");
            if line == "\r\n" || line.is_empty() {
                break;
            }
            if let Some(value) = line.to_ascii_lowercase().strip_prefix("content-length:") {
                length = value.trim().parse().expect("length");
            }
        }
        let mut body = vec![0; length];
        reader.read_exact(&mut body).expect("read body");
        let mut stream = reader.into_inner();
        stream
            .write_all(b"HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\n\r\n")
            .expect("write");
        stream.write_all(opening.as_bytes()).expect("write");
        for _ in 0..count {
            if stream.write_all(comment.as_bytes()).is_err() || stream.flush().is_err() {
                return;
            }
            thread::sleep(every);
        }
    });
    base
}

#[test]
fn keep_alive_comments_do_not_keep_a_reply_that_says_nothing_alive() {
    // Bytes arrive every 100 ms for 6 s, but none of them is a token: the watchdog must not
    // count them, or a queueing server holds the client for as long as it keeps writing.
    let base = serve_keepalives("", ": keep-alive\n\n", Duration::from_millis(100), 60);
    let mut config = anthropic::Config::new("test-key", Some(base));
    config.retry = RetryPolicy {
        max_retries: 0,
        stall: Duration::from_millis(400),
        ..FAST_RETRY
    };
    let client = anthropic::Client::new(client().expect("HTTP client"), config);

    let started = std::time::Instant::now();
    let (_, result) = run(&client, &hello());

    let error = result.expect_err("a reply of keep-alives alone is an error");
    assert!(matches!(&error, Error::Truncated(_)), "{error}");
    assert!(
        started.elapsed() < Duration::from_secs(3),
        "{:?}",
        started.elapsed()
    );
}

#[test]
fn a_reply_that_keeps_sending_pings_after_its_last_token_is_reported_as_stalled() {
    let first = "event: message_start\n\
                 data: {\"type\":\"message_start\",\"message\":{\"id\":\"m\",\"model\":\"x\",\"usage\":{\"input_tokens\":1,\"output_tokens\":0}}}\n\n\
                 event: content_block_start\n\
                 data: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"text\",\"text\":\"\"}}\n\n";
    let base = serve_keepalives(
        first,
        "event: ping\ndata: {\"type\": \"ping\"}\n\n",
        Duration::from_millis(100),
        60,
    );
    let mut config = anthropic::Config::new("test-key", Some(base));
    config.retry = RetryPolicy {
        max_retries: 0,
        stall: Duration::from_millis(400),
        ..FAST_RETRY
    };
    let client = anthropic::Client::new(client().expect("HTTP client"), config);

    let started = std::time::Instant::now();
    let (_, result) = run(&client, &hello());

    let error = result.expect_err("a stalled stream is an error");
    assert!(
        matches!(&error, Error::Truncated(why) if why.contains("sent nothing for")),
        "{error}"
    );
    assert!(
        started.elapsed() < Duration::from_secs(3),
        "{:?}",
        started.elapsed()
    );
}

#[test]
fn retries_stop_once_the_budget_for_all_attempts_is_spent() {
    // Every attempt stalls after 300 ms; with a 500 ms budget the third is never made, though
    // ten retries are allowed.
    let attempts = std::sync::Arc::new(std::sync::atomic::AtomicU32::new(0));
    let base = {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
        let base = format!("http://{}", listener.local_addr().expect("address"));
        let attempts = std::sync::Arc::clone(&attempts);
        thread::spawn(move || {
            for stream in listener.incoming() {
                let Ok(stream) = stream else { return };
                attempts.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                thread::spawn(move || {
                    let mut reader = BufReader::new(stream);
                    let mut length = 0;
                    loop {
                        let mut line = String::new();
                        if reader.read_line(&mut line).is_err() || line == "\r\n" || line.is_empty()
                        {
                            break;
                        }
                        if let Some(value) =
                            line.to_ascii_lowercase().strip_prefix("content-length:")
                        {
                            length = value.trim().parse().unwrap_or(0);
                        }
                    }
                    let mut body = vec![0; length];
                    reader.read_exact(&mut body).ok();
                    let mut stream = reader.into_inner();
                    stream
                        .write_all(
                            b"HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\n\r\n: hi\n\n",
                        )
                        .ok();
                    thread::sleep(Duration::from_secs(3));
                });
            }
        });
        base
    };
    let mut config = anthropic::Config::new("test-key", Some(base));
    config.retry = RetryPolicy {
        max_retries: 10,
        stall: Duration::from_millis(300),
        budget: Duration::from_millis(500),
        ..FAST_RETRY
    };
    let client = anthropic::Client::new(client().expect("HTTP client"), config);

    let (_, result) = run(&client, &hello());

    assert!(matches!(result, Err(Error::Truncated(_))), "{result:?}");
    let made = attempts.load(std::sync::atomic::Ordering::SeqCst);
    assert!((2..=3).contains(&made), "{made} attempts");
}

#[test]
fn an_output_budget_is_sent_only_where_no_limit_was_asked_for() {
    let sent = |model: &str, max_tokens: Option<u32>, default_max_tokens: Option<u32>| {
        openai::Client::body(
            &Request {
                model: model.to_owned(),
                max_tokens,
                default_max_tokens,
                ..hello()
            },
            None,
        )
    };
    // Nothing asked for and no budget: nothing sent, as before.
    assert!(sent("gpt-4o", None, None).get("max_tokens").is_none());
    // The budget fills in where the operator set none, under the name the model takes.
    assert_eq!(sent("gpt-4o", None, Some(32_000))["max_tokens"], 32_000);
    assert_eq!(
        sent("gpt-5", None, Some(32_000))["max_completion_tokens"],
        32_000
    );
    // An explicit limit wins over the budget.
    assert_eq!(sent("gpt-4o", Some(100), Some(32_000))["max_tokens"], 100);
}

/// A Copilot Auto client at `base`, and a runtime to drive it.
fn copilot_auto_client(base: String) -> openai::Client {
    let mut config = openai::Config::new(base, Some("copilot-token".to_owned()));
    config.omit_model = true;
    config.retry = FAST_RETRY;
    config.extra_headers.push((
        "copilot-integration-id".to_owned(),
        "vscode-chat".to_owned(),
    ));
    openai::Client::new(client().expect("HTTP client"), config)
}

fn ask(client: &openai::Client, prompt: &str) -> Result<prometheus_ai::Response, Error> {
    let request = Request {
        model: "auto".to_owned(),
        messages: vec![Message::user_text(prompt)],
        ..Request::default()
    };
    tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("runtime")
        .block_on(client.stream(&request, &mut |_| {}))
}

#[test]
fn copilot_auto_asks_the_router_and_sends_the_turn_to_the_model_it_picked() {
    let route = json!({
        "tier": "intelligence",
        "session_token": "route-1",
        "selected_model": {"id": "gpt-6-luna", "supported_endpoints": ["/responses"]}
    })
    .to_string();
    let events = [
        json!({"type": "response.created", "response": {"id": "r1", "model": "gpt-6-luna"}}),
        json!({"type": "response.output_text.delta", "output_index": 0, "delta": "done"}),
        json!({"type": "response.completed", "response": {"model": "gpt-6-luna", "status": "completed",
            "usage": {"input_tokens": 3, "output_tokens": 1}, "output": []}}),
    ]
    .map(|event| format!("data: {event}\n\n"))
    .concat();
    let (base, server) = serve(vec![status(200, "OK", &route), sse(&events)]);

    let client = copilot_auto_client(base);
    ask(&client, "fix the build").expect("a reply");

    let [routing, turn] = server
        .join()
        .expect("server")
        .try_into()
        .ok()
        .expect("two requests");
    assert!(routing.head.starts_with("POST /auto "), "{}", routing.head);
    assert_eq!(routing.body["prompt"], "fix the build");
    assert_eq!(routing.body["tier"], "intelligence");
    assert_eq!(routing.body["has_image"], false);
    assert!(turn.head.starts_with("POST /responses "), "{}", turn.head);
    assert!(
        turn.head
            .to_ascii_lowercase()
            .contains("copilot-session-token: route-1"),
        "the route's token goes with the turn: {}",
        turn.head
    );
    assert_eq!(turn.body["model"], "gpt-6-luna");
    // Nobody asked for an effort, and a router-picked reasoning model is not left at its lowest.
    assert_eq!(turn.body["reasoning"]["effort"], "high");
}

#[test]
fn copilot_auto_falls_back_to_the_unnamed_request_when_the_router_cannot_be_asked() {
    let refused = status(400, "Bad Request", r#"{"error":{"message":"no"}}"#);
    let (base, server) = serve(vec![
        refused.clone(),
        refused,
        sse(include_str!("fixtures/openai/text_reasoning.sse")),
    ]);

    let client = copilot_auto_client(base);
    ask(&client, "hello").expect("a reply from the router's own pick");

    let received = server.join().expect("server");
    // `intelligence`, then `balance`, then the request that names no model.
    assert_eq!(received[0].body["tier"], "intelligence");
    assert_eq!(received[1].body["tier"], "balance");
    assert!(
        received[2].head.starts_with("POST /chat/completions "),
        "{}",
        received[2].head
    );
    assert!(received[2].body.get("model").is_none());
}

/// A history whose assistant turn carries a thought signature `model` made.
fn signed_history(model: &str) -> Vec<Message> {
    vec![
        Message::user_text("Say hello."),
        Message::Assistant {
            content: vec![
                ContentBlock::Thinking {
                    thinking: String::new(),
                    signature: Some(format!("gemini:{model}@AAA=")),
                },
                ContentBlock::Text {
                    text: "Hello.".to_owned(),
                },
            ],
        },
        Message::user_text("Again."),
    ]
}

fn signature_refusal() -> String {
    status(
        400,
        "Bad Request",
        r#"{"error":{"code":400,"message":"Corrupted thought signature.","status":"INVALID_ARGUMENT"}}"#,
    )
}

fn gemini_reply() -> String {
    let chunk = json!({"candidates": [{"content": {"role": "model", "parts": [{"text": "Hello again."}]}, "finishReason": "STOP"}]});
    sse(&format!("data: {chunk}\r\n\r\n"))
}

fn signatures_in(body: &Value) -> Vec<&Value> {
    body.pointer("/request/contents")
        .or_else(|| body.get("contents"))
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .flat_map(|content| content["parts"].as_array().into_iter().flatten())
        .filter_map(|part| part.get("thoughtSignature"))
        .collect()
}

fn block_on<T>(future: impl std::future::Future<Output = T>) -> T {
    tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("runtime")
        .block_on(future)
}

#[test]
fn gemini_sends_a_refused_signature_again_without_signatures() {
    let (base, server) = serve(vec![signature_refusal(), gemini_reply()]);
    let mut config = gemini::Config::new("key", Some(base));
    config.retry = FAST_RETRY;
    let client = gemini::Client::new(client().expect("HTTP client"), config);
    let request = Request {
        model: "gemini-3-pro".to_owned(),
        messages: signed_history("gemini-3-pro"),
        ..Request::default()
    };
    let response = block_on(client.stream(&request, &mut |_| {})).expect("the second try works");
    assert_eq!(response.stop_reason, StopReason::EndTurn);
    let seen = server.join().expect("server");
    assert_eq!(signatures_in(&seen[0].body), [&json!("AAA=")]);
    assert!(signatures_in(&seen[1].body).is_empty(), "{}", seen[1].body);
}

#[test]
fn antigravity_uses_agys_minimal_headers_and_remembers_execution_id() {
    let chunk = json!({"response": {
        "responseId": "execution-1",
        "candidates": [{"content": {"role": "model", "parts": [{"text": "first"}]}, "finishReason": "STOP"}]
    }});
    let (base, server) = serve(vec![sse(&format!("data: {chunk}\r\n\r\n")), gemini_reply()]);
    let mut config = antigravity::Config::new("token", "project", Some(base));
    config.retry = FAST_RETRY;
    let agy = antigravity::Client::new(client().expect("HTTP client"), config);
    let request = Request {
        model: "gemini-4-hydrogen-high".to_owned(),
        messages: vec![Message::user_text("Hello")],
        ..Request::default()
    };
    let response = block_on(agy.stream(&request, &mut |_| {})).expect("first reply");
    assert_eq!(response.id.as_deref(), Some("execution-1"));
    block_on(agy.stream(&request, &mut |_| {})).expect("second reply");

    let seen = server.join().expect("server");
    let head = seen[0].head.to_ascii_lowercase();
    assert!(
        !head
            .lines()
            .any(|line| line.starts_with("accept: text/event-stream")),
        "{head}"
    );
    // Reqwest fills its generic default when a request does not name a media type.
    assert!(head.lines().any(|line| line == "accept: */*"), "{head}");
    assert!(
        head.contains("user-agent: antigravity/cli/1.5.13"),
        "{head}"
    );
    assert_eq!(
        seen[1].body["request"]["labels"]["last_execution_id"],
        "execution-1"
    );
}

#[test]
fn antigravity_drops_the_signatures_of_another_model_and_retries_if_refused_anyway() {
    // The history was signed by another model: nothing goes out the first time.
    let (base, server) = serve(vec![gemini_reply()]);
    let mut config = antigravity::Config::new("token", "project", Some(base));
    config.retry = FAST_RETRY;
    let agy = antigravity::Client::new(client().expect("HTTP client"), config);
    let request = Request {
        model: "gemini-4-neon-medium".to_owned(),
        messages: signed_history("gemini-3-pro"),
        ..Request::default()
    };
    block_on(agy.stream(&request, &mut |_| {})).expect("reply");
    let seen = server.join().expect("server");
    assert!(signatures_in(&seen[0].body).is_empty(), "{}", seen[0].body);

    // Its own signatures go back, and a refusal anyway strips them for one more try.
    let (base, server) = serve(vec![signature_refusal(), gemini_reply()]);
    let mut config = antigravity::Config::new("token", "project", Some(base));
    config.retry = FAST_RETRY;
    let agy = antigravity::Client::new(client().expect("HTTP client"), config);
    let request = Request {
        model: "gemini-4-neon-medium".to_owned(),
        messages: signed_history("antigravity/gemini-4-neon-medium"),
        ..Request::default()
    };
    block_on(agy.stream(&request, &mut |_| {})).expect("the second try works");
    let seen = server.join().expect("server");
    assert_eq!(signatures_in(&seen[0].body), [&json!("AAA=")]);
    assert!(signatures_in(&seen[1].body).is_empty(), "{}", seen[1].body);
}
