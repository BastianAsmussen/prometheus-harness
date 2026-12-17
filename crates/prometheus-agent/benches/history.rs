//! What a long conversation costs on every turn, before the model is asked anything.
//!
//! The agent sends the whole history with each request: it merges consecutive turns of one role
//! (a result followed by the next prompt), applies the micro-compaction cut when one is in
//! effect, and hands the model its own copy. `sendable` is private, so this runs the public
//! `Agent::run` over a 200-message history (with one 300 KB base64 image in it) and a scripted
//! model that answers `done` at once, so what is left is the per-turn preparation of the request
//! plus the loop's own fixed cost. The scripted model also clones the request it records, which
//! copies the image once more; `history/one_turn_0_msgs` is the same run with no history, the
//! floor to read the others against.
//!
//! `_micro` turns micro-compaction on: `compact_at` is set and the last prompt size is above
//! the share at which old tool results are cleared, so the run cuts them before the request and
//! `sendable` clones the history and applies the cut as well.
//!
//! Each run gets a fresh agent, built outside the measurement.

use std::fmt::Write as _;
use std::sync::Arc;
use std::time::Duration;

use criterion::{BatchSize, Criterion, criterion_group, criterion_main};
use futures_util::future::BoxFuture;
use prometheus_agent::{Agent, Approval, Approver, Config, Context, Event, Tool, Verdict};
use prometheus_ai::scripted::{Scripted, reply};
use prometheus_ai::{ContentBlock, Message, StopReason};
use prometheus_policy::{Mode, Policy};
use serde_json::json;

/// Messages in the history.
const MESSAGES: usize = 200;
/// The size of the image, in base64 characters.
const IMAGE_BYTES: usize = 300_000;
/// Every how many tool results one is about 2 KB (the others are a line or two).
const LONG_RESULT_EVERY: usize = 3;
/// The prompt size at which the history is compacted, in tokens.
const COMPACT_AT: u64 = 100_000;
/// The share of it at which old tool results are cleared, in percent.
const MICRO_PERCENT: u8 = 50;
/// How many of the latest replies keep their results.
const MICRO_KEEP: usize = 4;

/// Approves everything: nothing here is asked.
struct Yes;

impl Approver for Yes {
    fn approve<'a>(&'a self, _approval: &'a Approval) -> BoxFuture<'a, Verdict> {
        Box::pin(async { Verdict::Allow })
    }
}

/// A deterministic base64-looking string of `len` characters.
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

/// An agent about to answer `done` over `history`, and the workspace it must outlive. With
/// `micro`, old tool results are cleared before the request.
fn agent(history: Vec<Message>, micro: bool) -> (Agent, tempfile::TempDir) {
    let dir = tempfile::tempdir().expect("temporary directory");
    let policy = Policy::new(Mode::WorkspaceWrite, dir.path(), true).expect("policy");
    let context = Context::new(policy, dir.path().join(".output"));
    let config = Config {
        model: "scripted".to_owned(),
        system: vec!["system".to_owned()],
        max_tokens: None,
        tool_deadline: Duration::from_secs(5),
        compact_at: micro.then_some(COMPACT_AT),
        style: None,
        report: None,
    };
    let done = reply(vec![text("done".to_owned())], StopReason::EndTurn);
    let tools: Vec<Arc<dyn Tool>> = Vec::new();
    let mut agent = Agent::new(
        Arc::new(Scripted::new(vec![done])),
        tools,
        Arc::new(Yes),
        context,
        config,
    )
    .with_history(history);
    if micro {
        agent.set_micro_compact(MICRO_PERCENT, MICRO_KEEP);
        // Past the micro share, short of the compaction itself.
        agent = agent.with_prompt_tokens(COMPACT_AT / 100 * u64::from(MICRO_PERCENT) + 10_000);
    }
    (agent, dir)
}

fn histories(c: &mut Criterion) {
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("runtime");
    let history = messages();
    let cases = [
        ("history/one_turn_0_msgs", Vec::new(), false),
        ("history/one_turn_200_msgs", history.clone(), false),
        ("history/one_turn_200_msgs_micro", history, true),
    ];
    for (name, history, micro) in cases {
        c.bench_function(name, |b| {
            b.iter_batched(
                || agent(history.clone(), micro),
                |(mut agent, dir)| {
                    let mut trimmed = 0_usize;
                    let outcome = runtime
                        .block_on(agent.run("Anything else?", &mut |event| {
                            trimmed += usize::from(matches!(event, Event::Trimmed { .. }));
                        }))
                        .expect("a run");
                    assert_eq!(outcome.turns, 1, "the model answered once");
                    assert_eq!(
                        trimmed > 0,
                        micro,
                        "old results are cleared when asked to be"
                    );
                    // Dropped after the measurement: the agent and its workspace.
                    (agent, dir, trimmed)
                },
                BatchSize::LargeInput,
            );
        });
    }
}

criterion_group!(benches, histories);
criterion_main!(benches);
