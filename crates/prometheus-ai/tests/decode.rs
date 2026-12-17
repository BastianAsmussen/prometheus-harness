//! Decoding recorded provider streams into events and replies.

use prometheus_ai::{
    BlockKind, ContentBlock, Decode, Error, Feed, Refusal, Response, StopReason, StreamEvent,
    Usage, anthropic, decode, openai,
};
use serde_json::json;

fn run<D: Decode>(decoder: D, stream: &str) -> (Vec<StreamEvent>, Result<Response, Error>) {
    let mut events = Vec::new();
    let result = decode(decoder, stream.as_bytes(), &mut |event| events.push(event));
    (events, result)
}

/// Feeds `stream` in two chunks split at every byte, and checks each gives `expected`.
fn assert_split_invariant<D: Decode + Default>(stream: &str, expected: &Response) {
    let bytes = stream.as_bytes();
    for split in 0..=bytes.len() {
        let mut ignore = |_| {};
        let mut feed = Feed::new(D::default());
        feed.push(&bytes[..split], &mut ignore)
            .expect("first chunk");
        feed.push(&bytes[split..], &mut ignore)
            .expect("second chunk");
        let response = feed.finish(&mut ignore).expect("complete stream");
        assert_eq!(&response, expected, "split at byte {split}");
    }
}

fn text(text: &str) -> ContentBlock {
    ContentBlock::Text {
        text: text.to_owned(),
    }
}

#[test]
fn anthropic_text_streams_deltas_then_a_finished_block() {
    let (events, response) = run(
        anthropic::Decoder::default(),
        include_str!("fixtures/anthropic/text.sse"),
    );
    let response = response.expect("complete reply");

    assert_eq!(
        events,
        [
            StreamEvent::Started {
                model: "claude-opus-5-5".to_owned()
            },
            StreamEvent::BlockStarted {
                index: 0,
                kind: BlockKind::Text
            },
            StreamEvent::TextDelta {
                index: 0,
                text: "Hello".to_owned()
            },
            StreamEvent::TextDelta {
                index: 0,
                text: ", world!".to_owned()
            },
            StreamEvent::BlockFinished {
                index: 0,
                block: text("Hello, world!")
            },
        ]
    );
    assert_eq!(response.text(), "Hello, world!");
    assert_eq!(response.id.as_deref(), Some("msg_01"));
    assert_eq!(response.stop_reason, StopReason::EndTurn);
    assert_eq!(
        response.usage,
        Usage {
            input: 12,
            output: 6,
            cache_read: 0,
            cache_write: 0
        }
    );
}

#[test]
fn anthropic_thinking_text_and_tool_input_assemble_exactly() {
    let stream = include_str!("fixtures/anthropic/tool_use.sse");
    let (events, response) = run(anthropic::Decoder::default(), stream);
    let response = response.expect("complete reply");

    assert_eq!(
        response.content,
        [
            ContentBlock::Thinking {
                thinking: "The user wants the manifest → read it first.".to_owned(),
                signature: Some("EqQBCkgIARABGAIiQL".to_owned()),
            },
            text("Reading `Cargo.toml` — one moment."),
            ContentBlock::ToolUse {
                id: "toolu_01".to_owned(),
                name: "read".to_owned(),
                input: json!({
                    "path": "Cargo.toml",
                    "why": "see the \"workspace\" members — all of them",
                }),
                input_error: None,
            },
        ]
    );
    assert_eq!(response.stop_reason, StopReason::ToolUse);
    assert_eq!(
        response.usage,
        Usage {
            input: 40,
            output: 87,
            cache_read: 3000,
            cache_write: 1200
        }
    );
    // The tool call is reported finished before the reply ends, so it can be scheduled early.
    let tool_finished = events
        .iter()
        .position(|event| matches!(event, StreamEvent::BlockFinished { index: 2, .. }));
    assert_eq!(tool_finished, Some(events.len() - 1));

    assert_split_invariant::<anthropic::Decoder>(stream, &response);
}

#[test]
fn anthropic_invalid_tool_input_is_kept_raw_with_the_reason() {
    let (_, response) = run(
        anthropic::Decoder::default(),
        include_str!("fixtures/anthropic/invalid_tool_input.sse"),
    );
    let response = response.expect("complete reply");
    let [
        ContentBlock::ToolUse {
            input, input_error, ..
        },
    ] = response.content.as_slice()
    else {
        panic!("expected one tool call");
    };

    assert_eq!(input, &json!(r#"{"path": "a.rs", "contents": "say "hi""}"#));
    let reason = input_error.as_deref().expect("input is flagged");
    assert!(reason.contains("not valid JSON"), "{reason}");
}

#[test]
fn anthropic_refusal_reports_category_and_keeps_partial_output() {
    let (_, response) = run(
        anthropic::Decoder::default(),
        include_str!("fixtures/anthropic/refusal.sse"),
    );
    let response = response.expect("a refusal is a complete reply");

    assert_eq!(
        response.stop_reason,
        StopReason::Refusal(Refusal {
            category: Some("cyber".to_owned()),
            explanation: Some("Declined by a safety classifier.".to_owned()),
        })
    );
    assert_eq!(response.text(), "Here is how");
}

#[test]
fn anthropic_fallback_block_is_preserved_and_the_serving_model_reported() {
    let (events, response) = run(
        anthropic::Decoder::default(),
        include_str!("fixtures/anthropic/fallback.sse"),
    );
    let response = response.expect("complete reply");

    assert_eq!(response.model, "claude-opus-5");
    assert_eq!(
        response.content,
        [
            ContentBlock::Opaque {
                value: json!({
                    "type": "fallback",
                    "from": {"model": "claude-opus-5-5"},
                    "to": {"model": "claude-opus-5"},
                }),
            },
            text("Done."),
        ]
    );
    assert!(events.contains(&StreamEvent::BlockStarted {
        index: 0,
        kind: BlockKind::Opaque {
            kind: "fallback".to_owned()
        }
    }));
}

#[test]
fn anthropic_error_event_is_a_retryable_stream_error() {
    let (_, response) = run(
        anthropic::Decoder::default(),
        include_str!("fixtures/anthropic/overloaded.sse"),
    );
    let error = response.expect_err("the stream reported an error");

    assert!(
        matches!(&error, Error::Stream { kind, .. } if kind == "overloaded_error"),
        "{error:?}"
    );
    assert!(error.is_retryable());
}

#[test]
fn anthropic_stream_cut_short_is_truncated() {
    let (events, response) = run(
        anthropic::Decoder::default(),
        include_str!("fixtures/anthropic/truncated.sse"),
    );

    assert!(matches!(response, Err(Error::Truncated(_))), "{response:?}");
    assert!(events.contains(&StreamEvent::TextDelta {
        index: 0,
        text: "Partial".to_owned()
    }));
}

#[test]
fn openai_reasoning_then_text_become_separate_blocks() {
    let stream = include_str!("fixtures/openai/text_reasoning.sse");
    let (events, response) = run(openai::Decoder::default(), stream);
    let response = response.expect("complete reply");

    assert_eq!(
        response.content,
        [
            ContentBlock::Thinking {
                thinking: "Short question; answer directly.".to_owned(),
                signature: None,
            },
            text("Hello, world!"),
        ]
    );
    assert_eq!(response.model, "qwen3-8b");
    assert_eq!(response.stop_reason, StopReason::EndTurn);
    assert_eq!(
        response.usage,
        Usage {
            input: 12,
            output: 9,
            cache_read: 8,
            cache_write: 0
        }
    );
    // Thinking is finished as soon as the text starts.
    let thinking_finished = events
        .iter()
        .position(|event| matches!(event, StreamEvent::BlockFinished { index: 0, .. }));
    let text_started = events.iter().position(|event| {
        matches!(
            event,
            StreamEvent::BlockStarted {
                kind: BlockKind::Text,
                ..
            }
        )
    });
    assert!(thinking_finished < text_started);

    assert_split_invariant::<openai::Decoder>(stream, &response);
}

#[test]
fn openai_parallel_tool_calls_assemble_from_fragments() {
    let (_, response) = run(
        openai::Decoder::default(),
        include_str!("fixtures/openai/tool_calls.sse"),
    );
    let response = response.expect("complete reply");

    let call = |id: &str, path: &str| ContentBlock::ToolUse {
        id: id.to_owned(),
        name: "read".to_owned(),
        input: json!({ "path": path }),
        input_error: None,
    };
    assert_eq!(
        response.content,
        [call("call_a", "a.rs"), call("call_b", "b.rs")]
    );
    assert_eq!(response.stop_reason, StopReason::ToolUse);
    assert_eq!(response.usage, Usage::default());
}

#[test]
fn openai_content_parts_from_a_recorded_proxy_stream() {
    let stream = include_str!("fixtures/openai/content_parts.sse");
    let (_, response) = run(openai::Decoder::default(), stream);
    let response = response.expect("complete reply");

    let [
        ContentBlock::Thinking {
            thinking,
            signature: None,
        },
        ContentBlock::Text { text },
    ] = response.content.as_slice()
    else {
        panic!("expected thinking then text, got {:#?}", response.content);
    };
    assert!(
        thinking.starts_with("We need answer one sentence."),
        "{thinking}"
    );
    // One delta carried the last thinking part and the first text part; both kept their place.
    assert!(thinking.ends_with(" One sentence."), "{thinking}");
    assert!(
        text.starts_with("Landlock is a Linux security module"),
        "{text}"
    );
    assert!(text.ends_with("create sandboxes."), "{text}");
    assert_eq!(response.stop_reason, StopReason::EndTurn);
    assert_eq!(
        response.usage,
        Usage {
            input: 41,
            output: 73,
            cache_read: 0,
            cache_write: 0
        }
    );

    assert_split_invariant::<openai::Decoder>(stream, &response);
}

/// A Chat Completions stream of `lines`, each one `data:` event, ended by `[DONE]`.
fn chat(lines: &[serde_json::Value]) -> String {
    use std::fmt::Write as _;
    let mut stream = String::new();
    for line in lines {
        let _ = write!(stream, "data: {line}\n\n");
    }
    stream.push_str("data: [DONE]\n\n");
    stream
}

fn tool_uses(response: &Response) -> Vec<(String, String, serde_json::Value)> {
    response
        .content
        .iter()
        .filter_map(|block| match block {
            ContentBlock::ToolUse {
                id, name, input, ..
            } => Some((id.clone(), name.clone(), input.clone())),
            _ => None,
        })
        .collect()
}

#[test]
fn openai_tool_calls_without_an_index_are_not_merged_into_one() {
    // Some servers send no `index`: a delta with a new id starts a call, and one without an id
    // goes on with the last.
    let stream = chat(&[
        json!({"id": "c", "model": "m", "choices": [{"delta": {"tool_calls": [
            {"id": "call_a", "function": {"name": "read", "arguments": "{\"path\":"}}]}}]}),
        json!({"choices": [{"delta": {"tool_calls": [
            {"function": {"arguments": "\"a.rs\"}"}}]}}]}),
        json!({"choices": [{"delta": {"tool_calls": [
            {"id": "call_b", "function": {"name": "grep", "arguments": "{\"pattern\":\"x\"}"}}]}}]}),
        json!({"choices": [{"delta": {}, "finish_reason": "tool_calls"}]}),
    ]);

    let (_, response) = run(openai::Decoder::default(), &stream);

    assert_eq!(
        tool_uses(&response.expect("a reply")),
        [
            (
                "call_a".to_owned(),
                "read".to_owned(),
                json!({"path": "a.rs"})
            ),
            (
                "call_b".to_owned(),
                "grep".to_owned(),
                json!({"pattern": "x"})
            ),
        ]
    );
}

#[test]
fn openai_tool_name_sent_after_the_first_delta_is_kept() {
    let stream = chat(&[
        json!({"id": "c", "model": "m", "choices": [{"delta": {"tool_calls": [
            {"index": 0, "id": "call_a", "function": {"arguments": ""}}]}}]}),
        json!({"choices": [{"delta": {"tool_calls": [
            {"index": 0, "function": {"name": "read", "arguments": "{\"path\":\"a\"}"}}]}}]}),
        json!({"choices": [{"delta": {}, "finish_reason": "tool_calls"}]}),
    ]);

    let (_, response) = run(openai::Decoder::default(), &stream);

    assert_eq!(
        tool_uses(&response.expect("a reply")),
        [("call_a".to_owned(), "read".to_owned(), json!({"path": "a"}))]
    );
}

#[test]
fn openai_stream_errors_with_only_a_code_are_known_as_rates_and_outages() {
    let error = |body: serde_json::Value| {
        let (_, result) = run(
            openai::Decoder::default(),
            &chat(&[json!({ "error": body })]),
        );
        result.expect_err("an error")
    };
    assert!(error(json!({"code": "rate_limit_exceeded", "message": "slow"})).is_retryable());
    assert!(error(json!({"code": 502, "message": "bad gateway"})).is_retryable());
    assert!(error(json!({"code": "insufficient_quota", "message": "spent"})).is_key_refused());
    assert!(!error(json!({"type": "invalid_request_error", "message": "no"})).is_retryable());
}

#[test]
fn two_tool_calls_with_one_id_in_a_reply_get_distinct_ids_so_neither_result_is_lost() {
    let stream = chat(&[
        json!({"id": "c", "model": "m", "choices": [{"delta": {"tool_calls": [
            {"index": 0, "id": "call_0", "function": {"name": "write", "arguments": "{\"n\":1}"}},
            {"index": 1, "id": "call_0", "function": {"name": "write", "arguments": "{\"n\":2}"}}]}}]}),
        json!({"choices": [{"delta": {}, "finish_reason": "tool_calls"}]}),
    ]);

    let (_, response) = run(openai::Decoder::default(), &stream);

    let ids: Vec<String> = tool_uses(&response.expect("a reply"))
        .into_iter()
        .map(|(id, _, _)| id)
        .collect();
    assert_eq!(ids, ["call_0", "call_0_2"]);
}
