//! What building a request costs: the body each provider sends for a long conversation.
//!
//! Every turn of a session sends the whole history again, so the body is built and serialized
//! once per model call, however short the reply. The request here is the heavy end of a real
//! session: 200 messages (user text, a reply with a tool call, the tool result, some of them
//! about 2 KB), one user message carrying a 300 KB base64 image, a system prompt of a few
//! kilobytes and a dozen tool specs. A change that copies the image per message, re-walks the
//! history per block, or builds a `Value` tree it then clones shows here.
//!
//! What is measured is `Client::body` (the provider's request to a JSON `Value`) followed by
//! `serde_json::to_vec` (the bytes that go on the wire), the two steps `stream` runs before it
//! opens a connection. It leaves out the HTTP round trip and the per-attempt `body.clone()`.
//! Throughput is in bytes of the serialized body, so the providers compare on the same footing
//! even though their bodies differ in size.

use std::fmt::Write as _;
use std::hint::black_box;

use criterion::{Criterion, Throughput, criterion_group, criterion_main};
use prometheus_ai::{
    ContentBlock, Message, Request, ToolSpec, anthropic, client, gemini, openai, responses,
};
use serde_json::{Value, json};

/// Messages in the history.
const MESSAGES: usize = 200;
/// The size of the image, in base64 characters.
const IMAGE_BYTES: usize = 300_000;
/// Every how many tool results one is about 2 KB (the others are a line or two).
const LONG_RESULT_EVERY: usize = 3;
/// Tools the model is offered.
const TOOLS: usize = 12;

/// A deterministic base64-looking string of `len` characters: no two runs differ, and it is not
/// a run of one byte, which a compressor or a fast path could treat kindly.
fn base64(len: usize) -> String {
    const ALPHABET: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut state = 0x9E37_79B9_7F4A_7C15_u64;
    (0..len)
        .map(|_| {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            char::from(ALPHABET[usize::try_from(state >> 58).unwrap_or(0)])
        })
        .collect()
}

const fn text(text: String) -> ContentBlock {
    ContentBlock::Text { text }
}

/// The conversation: groups of a user text, a reply that calls a tool and its result, then a
/// final exchange, so the history ends on a reply. The image rides in the middle of it.
fn messages() -> Vec<Message> {
    let mut messages = Vec::with_capacity(MESSAGES);
    let mut group = 0_usize;
    while messages.len() + 3 <= MESSAGES - 2 {
        let mut prompt = vec![text(format!(
            "Step {group}: look at module {group} and tell me what it does, then check how it \
             handles an empty input and whether the error path is tested."
        ))];
        if group == 30 {
            prompt.insert(
                0,
                ContentBlock::Image {
                    media_type: "image/png".to_owned(),
                    data: base64(IMAGE_BYTES),
                },
            );
        }
        messages.push(Message::User { content: prompt });
        messages.push(Message::Assistant {
            content: vec![
                text(format!("I will read module {group} first.")),
                ContentBlock::ToolUse {
                    id: format!("call_{group:04}"),
                    name: "read".to_owned(),
                    input: json!({"path": format!("src/module{group}.rs"), "offset": 1, "limit": 200}),
                    input_error: None,
                },
            ],
        });
        let result = if group.is_multiple_of(LONG_RESULT_EVERY) {
            // About 2 KB of source-looking lines.
            (0..40).fold(String::new(), |mut lines, line| {
                writeln!(
                    lines,
                    "{line:>4}  pub fn handle_{group}_{line}(input: &str) -> Result<usize, Error> {{"
                )
                .expect("a string takes text");
                lines
            })
        } else {
            format!("module{group}.rs: 12 lines")
        };
        messages.push(Message::User {
            content: vec![ContentBlock::ToolResult {
                tool_use_id: format!("call_{group:04}"),
                content: result,
                is_error: false,
            }],
        });
        group += 1;
    }
    messages.push(Message::user_text("Now summarize what you found."));
    messages.push(Message::Assistant {
        content: vec![text("Every module checks its input first.".to_owned())],
    });
    assert_eq!(messages.len(), MESSAGES);
    messages
}

fn tools() -> Vec<ToolSpec> {
    (0..TOOLS)
        .map(|n| ToolSpec {
            name: format!("tool_{n}"),
            description: "Does one thing to the workspace and reports what it found. Use it \
                          instead of the shell when the task fits, and pass paths relative to \
                          the workspace root."
                .repeat(3),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "A file or directory."},
                    "pattern": {"type": "string", "description": "What to look for."},
                    "limit": {"type": "integer", "description": "How many results at most."},
                    "options": {
                        "type": "object",
                        "properties": {
                            "case_sensitive": {"type": "boolean"},
                            "hidden": {"type": "boolean"}
                        }
                    }
                },
                "required": ["path"]
            }),
        })
        .collect()
}

/// A few kilobytes of system prompt in four sections.
fn system() -> Vec<String> {
    (0..4)
        .map(|n| {
            format!("Section {n}. ")
                + &"Work in small steps, read before you edit, and say what you changed. "
                    .repeat(14)
        })
        .collect()
}

fn request(model: &str) -> Request {
    Request {
        model: model.to_owned(),
        system: system(),
        messages: messages(),
        tools: tools(),
        max_tokens: None,
        default_max_tokens: Some(32_000),
    }
}

/// Benches `build` over `request` as `request/<provider>`, after checking that the body carries
/// the image and learning its size.
fn provider(c: &mut Criterion, name: &str, request: &Request, build: impl Fn(&Request) -> Value) {
    let size = serde_json::to_vec(&build(request)).expect("a body").len();
    assert!(size > IMAGE_BYTES, "{name}: the body must carry the image");
    let mut group = c.benchmark_group("request");
    group.throughput(Throughput::Bytes(size as u64));
    group.bench_function(name, |b| {
        b.iter(|| {
            let body = build(black_box(request));
            serde_json::to_vec(&body).expect("a body")
        });
    });
    group.finish();
}

fn bodies(c: &mut Criterion) {
    let http = client().expect("HTTP client");
    let claude = anthropic::Client::new(http, anthropic::Config::new("test-key", None));
    provider(
        c,
        "anthropic",
        &request(anthropic::DEFAULT_MODEL),
        |request| claude.body(request),
    );
    provider(c, "openai", &request("gpt-4.1"), |request| {
        openai::Client::body(request, None)
    });
    provider(c, "responses", &request("gpt-5.1"), |request| {
        responses::Client::body(request, None)
    });
    provider(c, "gemini", &request("gemini-2.5-pro"), |request| {
        gemini::Client::body(request, None)
    });
}

criterion_group!(benches, bodies);
criterion_main!(benches);
