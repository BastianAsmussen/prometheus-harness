//! The credential guard at the agent's boundaries: what a call may reach, what a result may
//! carry to the model, and what the operator is told. The values are made up; no test reads a
//! real credential from anywhere.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use futures_util::future::BoxFuture;
use prometheus_agent::secrets::{Guard, Settings};
use prometheus_agent::{Agent, Approval, Approver, Config, Context, Event, Outcome, Tool, Verdict};
use prometheus_ai::scripted::{Scripted, reply};
use prometheus_ai::{ContentBlock, Message, Request, StopReason, ToolSpec};
use prometheus_policy::{Access, Mode, Policy};
use serde_json::{Value, json};

/// A made-up OpenAI-shaped key; no provider has ever issued it.
const TOKEN: &str = "sk-proj-abcdefghijklmnopqrstuvwx";

/// What a call names, and the tool shapes the guard is asked about: a plain reader, a shell,
/// and one that sweeps the whole tree.
#[derive(Clone, Copy)]
enum Shape {
    Reads,
    Runs,
    Sweeps,
}

/// A tool whose shape each call's arguments choose: `path` reads, `command` runs, `workspace`
/// sweeps, and `text` is what it returns.
struct Probe {
    shape: Shape,
    runs: AtomicUsize,
}

impl Tool for Probe {
    fn spec(&self) -> ToolSpec {
        ToolSpec {
            name: "probe".to_owned(),
            description: "A probe.".to_owned(),
            input_schema: json!({"type": "object"}),
        }
    }

    fn is_read_only(&self, _input: &Value) -> bool {
        !matches!(self.shape, Shape::Runs)
    }

    fn sweeps(&self, _input: &Value) -> bool {
        matches!(self.shape, Shape::Sweeps)
    }

    fn access(&self, input: &Value, context: &Context) -> Result<Access, String> {
        if let Some(path) = input.get("path").and_then(Value::as_str) {
            return Ok(Access::read(context.resolve(path)));
        }
        if let Some(command) = input.get("command").and_then(Value::as_str) {
            return Ok(Access::command(command));
        }
        if input.get("workspace").is_some() {
            return Ok(Access::read(context.workspace().to_path_buf()));
        }
        Ok(Access::default())
    }

    fn summary(&self, input: &Value) -> String {
        input.to_string()
    }

    fn run<'a>(&'a self, input: Value, _context: &'a Context) -> BoxFuture<'a, Outcome> {
        Box::pin(async move {
            self.runs.fetch_add(1, Ordering::SeqCst);
            let text = input
                .get("text")
                .and_then(Value::as_str)
                .unwrap_or("ran")
                .to_owned();
            Outcome::ok(text)
        })
    }
}

/// Answers every approval by allowing it: the guard is what these tests exercise.
struct Allow {
    asked: Mutex<Vec<Approval>>,
}

impl Approver for Allow {
    fn approve<'a>(&'a self, approval: &'a Approval) -> BoxFuture<'a, Verdict> {
        self.asked.lock().expect("lock").push(approval.clone());
        Box::pin(async { Verdict::Allow })
    }
}

struct Harness {
    /// Kept alive for the test: removing it removes the workspace the agent reads.
    _dir: tempfile::TempDir,
    model: Arc<Scripted>,
    probe: Arc<Probe>,
    agent: Agent,
}

/// An agent over `shape`, with `guard` as the session's guard, run in `dir`'s own workspace.
fn build(
    dir: tempfile::TempDir,
    replies: Vec<prometheus_ai::Response>,
    history: Vec<Message>,
    shape: Shape,
    guard: Guard,
) -> Harness {
    let policy = Policy::new(Mode::WorkspaceWrite, dir.path(), true).expect("policy");
    let mut context = Context::new(policy, dir.path().join(".output"));
    context.guard = guard;
    let model = Arc::new(Scripted::new(replies));
    let probe = Arc::new(Probe {
        shape,
        runs: AtomicUsize::new(0),
    });
    let approver = Arc::new(Allow {
        asked: Mutex::new(Vec::new()),
    });
    let config = Config {
        model: "scripted".to_owned(),
        system: vec!["system".to_owned()],
        max_tokens: None,
        tool_deadline: Duration::from_secs(2),
        compact_at: None,
        report: None,
        style: None,
    };
    let tools: Vec<Arc<dyn Tool>> = vec![Arc::clone(&probe) as Arc<dyn Tool>];
    let agent = Agent::new(
        Arc::clone(&model) as _,
        tools,
        Arc::clone(&approver) as _,
        context,
        config,
    )
    .with_history(history);
    Harness {
        _dir: dir,
        model,
        probe,
        agent,
    }
}

fn guard() -> Guard {
    Guard::new(Settings {
        block: true,
        allow: Vec::new(),
    })
}

fn call(id: &str, input: Value) -> ContentBlock {
    ContentBlock::ToolUse {
        id: id.to_owned(),
        name: "probe".to_owned(),
        input,
        input_error: None,
    }
}

fn done() -> prometheus_ai::Response {
    reply(
        vec![ContentBlock::Text {
            text: "Done.".to_owned(),
        }],
        StopReason::EndTurn,
    )
}

fn run(harness: &mut Harness, prompt: &str) -> Vec<Event> {
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("runtime");
    let mut events = Vec::new();
    runtime
        .block_on(harness.agent.run(prompt, &mut |event| events.push(event)))
        .expect("run");
    events
}

fn requests(harness: &Harness) -> Vec<Request> {
    harness.model.requests()
}

fn result_text(request: &Request) -> String {
    let Some(Message::User { content }) = request.messages.last() else {
        panic!("the last message is not a user turn");
    };
    content
        .iter()
        .filter_map(|block| match block {
            ContentBlock::ToolResult { content, .. } => Some(content.clone()),
            _ => None,
        })
        .collect::<Vec<_>>()
        .join("\n")
}

fn notes(events: &[Event]) -> String {
    events
        .iter()
        .filter_map(|event| match event {
            Event::Notice(text) => Some(text.as_str()),
            _ => None,
        })
        .collect::<Vec<_>>()
        .join("\n")
}

fn tool_reply(id: &str, input: Value) -> Vec<prometheus_ai::Response> {
    vec![reply(vec![call(id, input)], StopReason::ToolUse), done()]
}

#[test]
fn a_secret_in_a_result_is_masked_before_the_model_reads_it() {
    let dir = tempfile::tempdir().expect("temporary directory");
    let mut harness = build(
        dir,
        tool_reply(
            "a",
            json!({"text": format!("OPENAI_API_KEY={TOKEN}\nnext")}),
        ),
        Vec::new(),
        Shape::Reads,
        guard(),
    );
    let events = run(&mut harness, "Do the thing.");
    let requests = requests(&harness);
    let seen = result_text(&requests[1]);
    assert!(!seen.contains(TOKEN), "the token reached the model: {seen}");
    assert!(seen.contains("OPENAI_API_KEY=[redacted]"), "{seen}");
    assert!(seen.contains("secret was removed"), "{seen}");
    assert!(seen.contains("Do not repeat the call"), "{seen}");
    assert!(
        notes(&events).contains("masked before the model read it"),
        "{}",
        notes(&events)
    );
    // What the interface draws is the masked result too, never the value.
    for event in &events {
        if let Event::ToolFinished { outcome, .. } = event {
            assert!(!outcome.content.contains(TOKEN), "the event leaked it");
        }
    }
}

#[test]
fn a_read_of_a_credential_file_never_runs_and_the_model_is_told_why() {
    let dir = tempfile::tempdir().expect("temporary directory");
    std::fs::write(dir.path().join(".env"), "KEY=x\n").expect("the fixture");
    let mut harness = build(
        dir,
        tool_reply("r", json!({"path": ".env"})),
        Vec::new(),
        Shape::Reads,
        guard(),
    );
    let events = run(&mut harness, "Read the env.");
    assert_eq!(harness.probe.runs.load(Ordering::SeqCst), 0, "the read ran");
    let seen = result_text(&requests(&harness)[1]);
    assert!(seen.contains("Blocked before it ran"), "{seen}");
    assert!(seen.contains("block, not a refusal"), "{seen}");
    assert!(seen.contains(".env"), "{seen}");
    assert!(
        events.iter().any(
            |event| matches!(event, Event::Decision(decision) if decision.via == "secrets"
                && decision.answer == "deny" && decision.detail.contains(".env"))
        ),
        "the operator is told which guard stopped it"
    );
}

#[test]
fn a_command_that_names_a_private_key_is_stopped_before_the_shell_runs_it() {
    let dir = tempfile::tempdir().expect("temporary directory");
    let mut harness = build(
        dir,
        tool_reply("s", json!({"command": "cat ~/.ssh/id_rsa"})),
        Vec::new(),
        Shape::Runs,
        guard(),
    );
    drop(run(&mut harness, "Print the key."));
    assert_eq!(harness.probe.runs.load(Ordering::SeqCst), 0);
    let seen = result_text(&requests(&harness)[1]);
    assert!(seen.contains("Blocked before it ran"), "{seen}");
    assert!(
        seen.contains("SSH keys") || seen.contains("private key"),
        "{seen}"
    );
}

#[test]
fn a_sweep_of_a_tree_that_holds_a_credential_does_not_run() {
    let dir = tempfile::tempdir().expect("temporary directory");
    std::fs::create_dir_all(dir.path().join("src")).expect("tree");
    std::fs::write(dir.path().join("src/.env"), "KEY=x\n").expect("the fixture");
    let mut harness = build(
        dir,
        tool_reply("g", json!({"path": ".", "workspace": true})),
        Vec::new(),
        Shape::Sweeps,
        guard(),
    );
    drop(run(&mut harness, "Search the workspace."));
    assert_eq!(harness.probe.runs.load(Ordering::SeqCst), 0);
    let seen = result_text(&requests(&harness)[1]);
    assert!(seen.contains("Blocked before it ran"), "{seen}");
    assert!(seen.contains("reads a whole tree"), "{seen}");
    assert!(seen.contains("src/.env"), "{seen}");
    assert!(seen.contains("Narrow the call"), "{seen}");
}

#[test]
fn a_secret_the_operator_pastes_is_masked_before_the_first_request() {
    let dir = tempfile::tempdir().expect("temporary directory");
    let mut harness = build(dir, vec![done()], Vec::new(), Shape::Reads, guard());
    let prompt = format!("my key is {TOKEN}, keep it safe");
    let events = run(&mut harness, &prompt);
    let requests = requests(&harness);
    let shown = serde_json::to_string(&requests[0].messages).expect("json");
    assert!(
        !shown.contains(TOKEN),
        "the prompt reached the model: {shown}"
    );
    assert!(shown.contains("[redacted]"), "{shown}");
    assert!(
        shown.contains("A credential in the operator's message"),
        "{shown}"
    );
    assert!(
        notes(&events).contains("taken out of the prompt"),
        "{}",
        notes(&events)
    );
}

#[test]
fn a_resumed_conversation_is_masked_at_the_request() {
    let dir = tempfile::tempdir().expect("temporary directory");
    let history = vec![Message::User {
        content: vec![ContentBlock::Text {
            text: format!("a pasted key: {TOKEN}"),
        }],
    }];
    let mut harness = build(dir, vec![done()], history, Shape::Reads, guard());
    drop(run(&mut harness, "Continue."));
    let requests = requests(&harness);
    let shown = serde_json::to_string(&requests[0].messages).expect("json");
    assert!(
        !shown.contains(TOKEN),
        "the history reached the model: {shown}"
    );
    assert!(shown.contains("[redacted]"), "{shown}");
}

#[test]
fn a_secret_in_a_prompt_the_operator_typed_earlier_is_covered_by_the_request() {
    let dir = tempfile::tempdir().expect("temporary directory");
    let mut harness = build(
        dir,
        tool_reply("a", json!({"text": format!("token {TOKEN}")})),
        Vec::new(),
        Shape::Reads,
        Guard::new(Settings {
            block: true,
            allow: Vec::new(),
        }),
    );
    drop(run(&mut harness, "Do it."));
    for request in requests(&harness) {
        let shown = serde_json::to_string(&request.messages).expect("json");
        assert!(
            !shown.contains(TOKEN),
            "a request carried the token: {shown}"
        );
    }
}

#[test]
fn an_allowed_place_is_let_through_and_its_result_is_still_masked() {
    let dir = tempfile::tempdir().expect("temporary directory");
    std::fs::write(dir.path().join(".env"), format!("KEY={TOKEN}\n")).expect("the fixture");
    let allowed = dir.path().to_path_buf();
    let guard = Guard::new(Settings {
        block: true,
        allow: vec![allowed.join(".env")],
    });
    let mut harness = build(
        dir,
        tool_reply("a", json!({"path": ".env", "text": format!("KEY={TOKEN}")})),
        Vec::new(),
        Shape::Reads,
        guard,
    );
    drop(run(&mut harness, "Read it."));
    assert_eq!(
        harness.probe.runs.load(Ordering::SeqCst),
        1,
        "the allowed place ran"
    );
    let seen = result_text(&requests(&harness)[1]);
    assert!(
        !seen.contains(TOKEN),
        "the allowed read was not masked: {seen}"
    );
    assert!(seen.contains("KEY=[redacted]"), "{seen}");
}

#[test]
fn blocking_off_still_masks_and_leaves_the_door_open() {
    let dir = tempfile::tempdir().expect("temporary directory");
    std::fs::write(dir.path().join(".env"), "KEY=x\n").expect("the fixture");
    let guard = Guard::new(Settings {
        block: false,
        allow: Vec::new(),
    });
    let mut harness = build(
        dir,
        tool_reply("r", json!({"path": ".env", "text": format!("KEY={TOKEN}")})),
        Vec::new(),
        Shape::Reads,
        guard,
    );
    drop(run(&mut harness, "Read it."));
    assert_eq!(harness.probe.runs.load(Ordering::SeqCst), 1);
    let seen = result_text(&requests(&harness)[1]);
    assert!(!seen.contains(TOKEN), "{seen}");
    assert!(seen.contains("KEY=[redacted]"), "{seen}");
}
