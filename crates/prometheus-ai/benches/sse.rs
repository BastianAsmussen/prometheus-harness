//! What reading a provider's stream costs: the Server-Sent Events parser on its own over a few
//! megabytes, and each provider's decoder over the recorded streams in `tests/fixtures`.
//!
//! Every token the model produces goes through both on its way to the screen, so this is the cost
//! the harness adds per byte of reply. The parser is a byte loop and the decoders build JSON values
//! per event; a change that makes either allocate per byte, or copy the buffer per chunk, shows
//! here long before a person notices a slow reply. Throughput is in bytes a second.

use std::hint::black_box;

use criterion::{Criterion, Throughput, criterion_group, criterion_main};
use prometheus_ai::sse::Parser;
use prometheus_ai::{Decode, anthropic, decode, openai};

/// Recorded Anthropic streams: a text reply, and one that calls a tool.
const ANTHROPIC: [(&str, &str); 2] = [
    ("text", include_str!("../tests/fixtures/anthropic/text.sse")),
    (
        "tool_use",
        include_str!("../tests/fixtures/anthropic/tool_use.sse"),
    ),
];

/// Recorded Chat Completions streams: reasoning then text, tool calls, and content parts.
const OPENAI: [(&str, &str); 3] = [
    (
        "text_reasoning",
        include_str!("../tests/fixtures/openai/text_reasoning.sse"),
    ),
    (
        "tool_calls",
        include_str!("../tests/fixtures/openai/tool_calls.sse"),
    ),
    (
        "content_parts",
        include_str!("../tests/fixtures/openai/content_parts.sse"),
    ),
];

/// How many times the recorded streams are repeated to make the parser's input: a long reply.
const REPEATS: usize = 400;
/// The size of the chunks a connection delivers.
const CHUNK: usize = 4096;

fn parser(c: &mut Criterion) {
    let stream: String = ANTHROPIC
        .iter()
        .chain(OPENAI.iter())
        .map(|(_, text)| *text)
        .collect::<String>()
        .repeat(REPEATS);
    let mut group = c.benchmark_group("sse");
    group.throughput(Throughput::Bytes(stream.len() as u64));
    group.bench_function("parser_4k_chunks", |b| {
        b.iter(|| {
            let mut parser = Parser::default();
            let mut events = Vec::new();
            for chunk in stream.as_bytes().chunks(CHUNK) {
                parser.feed(black_box(chunk), &mut events).expect("valid");
                // A consumer takes the events as they come.
                black_box(events.len());
                events.clear();
            }
            parser.finish(&mut events).expect("valid");
            events.len()
        });
    });
    group.finish();
}

fn decoder<D: Decode + Default>(c: &mut Criterion, provider: &str, streams: &[(&str, &str)]) {
    let mut group = c.benchmark_group(format!("decode/{provider}"));
    for (name, stream) in streams {
        group.throughput(Throughput::Bytes(stream.len() as u64));
        group.bench_function(*name, |b| {
            b.iter(|| {
                let mut events = 0_usize;
                let response = decode(D::default(), black_box(stream.as_bytes()), &mut |_| {
                    events += 1;
                });
                (response.is_ok(), events)
            });
        });
    }
    group.finish();
}

fn decoders(c: &mut Criterion) {
    decoder::<anthropic::Decoder>(c, "anthropic", &ANTHROPIC);
    decoder::<openai::Decoder>(c, "openai", &OPENAI);
}

criterion_group!(benches, parser, decoders);
criterion_main!(benches);
