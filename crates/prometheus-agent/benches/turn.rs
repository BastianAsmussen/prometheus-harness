//! What the agent loop itself costs, with the model and the tools taken out of it.
//!
//! A scripted model answers instantly and the tool does nothing, so what is left is the harness:
//! building the request, the streaming gate, the permission check of each call, scheduling the
//! calls, recording the results and the events. It runs three shapes of work: a reply with no
//! calls, twenty calls in one reply (the read-only ones run together), and twenty replies of one
//! call each (the shape of an agent reading file after file). Real runs spend their time in the
//! model and the tools, so this has to stay small: it is what every call pays on top of them.
//!
//! Each run gets a fresh agent and workspace, built outside the measurement.

use std::sync::Arc;
use std::time::Duration;

use criterion::{BatchSize, Criterion, criterion_group, criterion_main};
use futures_util::future::BoxFuture;
use prometheus_agent::{Agent, Approval, Approver, Config, Context, Outcome, Tool, Verdict};
use prometheus_ai::scripted::{Scripted, reply};
use prometheus_ai::{ContentBlock, Response, StopReason, ToolSpec};
use prometheus_policy::{Access, Mode, Policy};
use serde_json::{Value, json};

/// Calls in the busy shapes.
const CALLS: usize = 20;

/// A read-only tool that returns at once.
struct Look;

impl Tool for Look {
    fn spec(&self) -> ToolSpec {
        ToolSpec {
            name: "look".to_owned(),
            description: "A bench tool.".to_owned(),
            input_schema: json!({"type": "object"}),
        }
    }

    fn is_read_only(&self, _input: &Value) -> bool {
        true
    }

    fn access(&self, _input: &Value, _context: &Context) -> Result<Access, String> {
        Ok(Access::default())
    }

    fn summary(&self, input: &Value) -> String {
        input.to_string()
    }

    fn run<'a>(&'a self, _input: Value, _context: &'a Context) -> BoxFuture<'a, Outcome> {
        Box::pin(async { Outcome::ok("ok".to_owned()) })
    }
}

/// Approves everything: nothing here is asked.
struct Yes;

impl Approver for Yes {
    fn approve<'a>(&'a self, _approval: &'a Approval) -> BoxFuture<'a, Verdict> {
        Box::pin(async { Verdict::Allow })
    }
}

fn call(n: usize) -> ContentBlock {
    ContentBlock::ToolUse {
        id: format!("call-{n}"),
        name: "look".to_owned(),
        input: json!({"path": format!("src/file{n}.rs")}),
        input_error: None,
    }
}

fn finished() -> Response {
    reply(
        vec![ContentBlock::Text {
            text: "Done.".to_owned(),
        }],
        StopReason::EndTurn,
    )
}

/// The replies of each shape of work.
fn shape(name: &str) -> Vec<Response> {
    match name {
        "one_reply" => vec![finished()],
        "parallel_calls" => vec![
            reply((0..CALLS).map(call).collect(), StopReason::ToolUse),
            finished(),
        ],
        _ => (0..CALLS)
            .map(|n| reply(vec![call(n)], StopReason::ToolUse))
            .chain(std::iter::once(finished()))
            .collect(),
    }
}

/// An agent about to run `replies`, and the workspace it must outlive.
fn agent(replies: Vec<Response>) -> (Agent, tempfile::TempDir) {
    let dir = tempfile::tempdir().expect("temporary directory");
    let policy = Policy::new(Mode::WorkspaceWrite, dir.path(), true).expect("policy");
    let context = Context::new(policy, dir.path().join(".output"));
    let config = Config {
        model: "scripted".to_owned(),
        system: vec!["system".to_owned()],
        max_tokens: None,
        tool_deadline: Duration::from_secs(5),
        compact_at: None,
        style: None,
        report: None,
    };
    let tools: Vec<Arc<dyn Tool>> = vec![Arc::new(Look)];
    let agent = Agent::new(
        Arc::new(Scripted::new(replies)),
        tools,
        Arc::new(Yes),
        context,
        config,
    );
    (agent, dir)
}

fn turns(c: &mut Criterion) {
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("runtime");
    for name in ["one_reply", "parallel_calls", "sequential_calls"] {
        c.bench_function(&format!("turn/{name}"), |b| {
            b.iter_batched(
                || agent(shape(name)),
                |(mut agent, dir)| {
                    let mut events = 0_usize;
                    let outcome = runtime
                        .block_on(agent.run("Look around.", &mut |_| events += 1))
                        .expect("a run");
                    // Dropped after the measurement: the agent and its workspace.
                    (agent, dir, outcome.turns, events)
                },
                BatchSize::SmallInput,
            );
        });
    }
}

criterion_group!(benches, turns);
criterion_main!(benches);
