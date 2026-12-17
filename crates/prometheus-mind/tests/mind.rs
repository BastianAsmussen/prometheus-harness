//! The mind inside a real agent loop, against a scripted model.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use futures_util::future::BoxFuture;
use prometheus_agent::{
    Agent, Answer as Given, Answers, Approval, Approver, Config, Context, Event, Mind as _,
    Outcome, Tool, Verdict,
};
use prometheus_ai::scripted::{Scripted, reply};
use prometheus_ai::{ContentBlock, Message, Request, StopReason, ToolSpec};
use prometheus_mind::{Layers, Mind, Report, Settings, Status};
use prometheus_policy::{Access, Mode, Policy};
use serde_json::{Value, json};

/// A stand-in for a real tool: `edit`, `write` and `bash` succeed unless the input has `fail`;
/// `read` is read-only.
struct Fake(&'static str);

impl Tool for Fake {
    fn spec(&self) -> ToolSpec {
        ToolSpec {
            name: self.0.to_owned(),
            description: "A test tool.".to_owned(),
            input_schema: json!({"type": "object"}),
        }
    }

    fn is_read_only(&self, _input: &Value) -> bool {
        self.0 == "read"
    }

    fn access(&self, _input: &Value, _context: &Context) -> Result<Access, String> {
        Ok(Access::default())
    }

    fn summary(&self, input: &Value) -> String {
        input.to_string()
    }

    fn run<'a>(&'a self, input: Value, context: &'a Context) -> BoxFuture<'a, Outcome> {
        Box::pin(async move {
            // Real tools wait on files and processes; this lets background tasks run.
            tokio::task::yield_now().await;
            if input.get("fail").is_some() {
                Outcome::error("failed")
            } else if self.0 == "bash" && context.is_locked() {
                Outcome::ok("ran locked")
            } else {
                Outcome::ok(format!("{} ok", self.0))
            }
        })
    }
}

/// Answers approvals with `verdicts`, and questions with `answers`, in turn; it can be asked
/// only when it has answers to give.
struct Answer {
    verdicts: Mutex<Vec<Verdict>>,
    answers: Mutex<Vec<Answers>>,
}

impl Approver for Answer {
    fn approve<'a>(&'a self, _approval: &'a Approval) -> BoxFuture<'a, Verdict> {
        let verdict = self.verdicts.lock().expect("lock").remove(0);
        Box::pin(async move { verdict })
    }

    fn can_ask(&self) -> bool {
        !self.answers.lock().expect("lock").is_empty()
    }

    fn ask<'a>(&'a self, _questions: &'a [prometheus_agent::Question]) -> BoxFuture<'a, Answers> {
        let answers = self.answers.lock().expect("lock").remove(0);
        Box::pin(async move { answers })
    }
}

struct Harness {
    _dir: tempfile::TempDir,
    model: Arc<Scripted>,
    mind: Arc<Mind>,
    reports: tokio::sync::mpsc::UnboundedReceiver<Report>,
    agent: Agent,
    locked: Arc<AtomicBool>,
}

fn harness(
    layers: Layers,
    replies: Vec<prometheus_ai::Response>,
    verdicts: Vec<Verdict>,
) -> Harness {
    harness_asking(layers, replies, verdicts, Vec::new())
}

/// [`harness`], with someone there to answer the agent's questions with `answers`.
fn harness_asking(
    layers: Layers,
    replies: Vec<prometheus_ai::Response>,
    verdicts: Vec<Verdict>,
    answers: Vec<Answers>,
) -> Harness {
    let dir = tempfile::tempdir().expect("temporary directory");
    let policy = Policy::new(Mode::WorkspaceWrite, dir.path(), true).expect("policy");
    let context = Context::new(policy, dir.path().join(".output"));
    let locked = Arc::clone(&context.locked);
    let model = Arc::new(Scripted::new(replies));
    let approver = Arc::new(Answer {
        verdicts: Mutex::new(verdicts),
        answers: Mutex::new(answers),
    });
    let (mind, reports) = Mind::new(Settings {
        layers,
        approver: Arc::clone(&approver) as _,
        locked: Arc::clone(&locked),
        shell_sandboxed: true,
        compact_at: Some(10_000),
        memory: None,
        packs: Vec::new(),
        spark: None,
        model: Some("anthropic/a".to_owned()),
        workspace: Some("/work".to_owned()),
        constraints: Vec::new(),
    });
    let mind = Arc::new(mind);
    let tools: Vec<Arc<dyn Tool>> = ["read", "edit", "write", "bash"]
        .into_iter()
        .map(|name| Arc::new(Fake(name)) as Arc<dyn Tool>)
        .collect();
    let config = Config {
        model: "scripted".to_owned(),
        system: vec!["system".to_owned()],
        max_tokens: None,
        tool_deadline: Duration::from_secs(5),
        compact_at: None,
        report: None,
        style: None,
    };
    let agent = Agent::new(Arc::clone(&model) as _, tools, approver, context, config)
        .with_mind(Arc::clone(&mind) as _);
    Harness {
        _dir: dir,
        model,
        mind,
        reports,
        agent,
        locked,
    }
}

fn call(id: &str, name: &str, input: Value) -> ContentBlock {
    ContentBlock::ToolUse {
        id: id.to_owned(),
        name: name.to_owned(),
        input,
        input_error: None,
    }
}

fn calls(blocks: Vec<ContentBlock>) -> prometheus_ai::Response {
    reply(blocks, StopReason::ToolUse)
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

/// The result text and error flag of call `id`, as the model received it.
fn result(harness: &Harness, id: &str) -> (String, bool) {
    harness
        .model
        .requests()
        .iter()
        .flat_map(|request| request.messages.iter())
        .find_map(|message| match message {
            Message::User { content } => content.iter().find_map(|block| match block {
                ContentBlock::ToolResult {
                    tool_use_id,
                    content,
                    is_error,
                } if tool_use_id == id => Some((content.clone(), *is_error)),
                _ => None,
            }),
            Message::Assistant { .. } => None,
        })
        .unwrap_or_else(|| panic!("no result for {id}"))
}

fn notes(request: &Request) -> Vec<(String, String)> {
    request
        .messages
        .iter()
        .flat_map(|message| match message {
            Message::User { content } => content.clone(),
            Message::Assistant { .. } => Vec::new(),
        })
        .filter_map(|block| match block {
            ContentBlock::Note { source, text, .. } => Some((source, text)),
            _ => None,
        })
        .collect()
}

fn reports(harness: &mut Harness) -> Vec<Report> {
    let mut all = Vec::new();
    while let Ok(report) = harness.reports.try_recv() {
        all.push(report);
    }
    all
}

#[test]
fn a_goal_is_done_only_after_a_check_passed_since_the_last_edit() {
    let replies = vec![
        calls(vec![call("e", "edit", json!({"path": "src/a.rs"}))]),
        calls(vec![call("d1", "set_goal", json!({"done": true}))]),
        calls(vec![call(
            "t",
            "bash",
            json!({"command": "cargo test", "fail": true}),
        )]),
        calls(vec![call("d2", "set_goal", json!({"done": true}))]),
        calls(vec![call("t2", "bash", json!({"command": "cargo test"}))]),
        calls(vec![call("d3", "set_goal", json!({"done": true}))]),
        done(),
    ];
    let mut harness = harness(Layers::default(), replies, Vec::new());
    run(&mut harness, "Fix the parser.\nIt drops tabs.");

    let (first, refused) = result(&harness, "d1");
    assert!(
        refused && first.contains("src/a.rs changed after the last check"),
        "{first}"
    );
    let (second, refused) = result(&harness, "d2");
    assert!(
        refused && second.contains("the last check failed"),
        "{second}"
    );
    let (third, refused) = result(&harness, "d3");
    assert!(!refused, "{third}");
    let goal = harness.mind.goal().expect("a goal");
    assert_eq!(goal.text, "Fix the parser.");
    assert!(goal.provisional && goal.done);
    assert!(
        reports(&mut harness)
            .iter()
            .any(|report| matches!(report, Report::Goal(Some(goal)) if goal.done))
    );
}

#[test]
fn plan_mode_keeps_files_unchanged_until_the_plan_is_accepted() {
    let replies = vec![
        calls(vec![
            call("r", "read", json!({"path": "a"})),
            call("e", "edit", json!({"path": "a"})),
            call("b", "bash", json!({"command": "ls"})),
        ]),
        calls(vec![call(
            "p1",
            "plan",
            json!({"plan": "# Plan\n1. Edit a"}),
        )]),
        calls(vec![call(
            "p2",
            "plan",
            json!({"plan": "# Plan\n1. Edit a, then test"}),
        )]),
        calls(vec![call("e2", "edit", json!({"path": "a"}))]),
        done(),
    ];
    let verdicts = vec![Verdict::Deny(Some("add a test".to_owned())), Verdict::Allow];
    let mut harness = harness(Layers::default(), replies, verdicts);
    harness.mind.set_plan_mode(true);
    assert!(harness.locked.load(Ordering::SeqCst));
    run(&mut harness, "Plan the change.");

    assert!(!result(&harness, "r").1, "reads run");
    let (edit, refused) = result(&harness, "e");
    assert!(refused && edit.contains("plan mode is on"), "{edit}");
    assert_eq!(
        result(&harness, "b").0,
        "ran locked",
        "the shell runs, locked"
    );
    let (revise, refused) = result(&harness, "p1");
    assert!(refused && revise.contains("add a test"), "{revise}");
    assert!(result(&harness, "p2").0.contains("plan mode is off"));
    assert!(!result(&harness, "e2").1, "after acceptance, edits run");
    assert!(!harness.mind.plan_mode());
    assert!(!harness.locked.load(Ordering::SeqCst));

    let first = &harness.model.requests()[0];
    assert_eq!(
        notes(first)[0].0,
        "plan",
        "the model is told about plan mode"
    );
}

#[test]
fn a_change_carries_a_truthful_verification_footer() {
    let replies = vec![calls(vec![call("1", "edit", json!({"path": "a"}))]), done()];
    let mut harness = self::harness(Layers::default(), replies, Vec::new());
    run(&mut harness, "Change a.");
    let (text, is_error) = result(&harness, "1");
    assert!(!is_error, "{text}");
    assert!(
        text.contains("[verification state]") && text.contains("changed since"),
        "the footer says what is unverified: {text}"
    );
    assert!(
        text.contains("since no check has run this session (a)"),
        "the changed files are set apart from the sentence, not run into it: {text}"
    );
    // A read changes nothing, so it carries no footer.
    let replies = vec![calls(vec![call("1", "read", json!({"path": "a"}))]), done()];
    let mut reader = self::harness(Layers::default(), replies, Vec::new());
    run(&mut reader, "Read a.");
    assert!(!result(&reader, "1").0.contains("[verification state]"));
}

#[test]
fn identical_calls_are_stopped_and_the_user_is_told() {
    let replies = vec![
        calls(vec![call("1", "read", json!({"path": "a"}))]),
        calls(vec![call("2", "read", json!({"path": "a"}))]),
        calls(vec![call("3", "read", json!({"path": "a"}))]),
        done(),
    ];
    let mut harness = harness(Layers::default(), replies, Vec::new());
    run(&mut harness, "Look at a.");

    assert!(!result(&harness, "2").1);
    let (stopped, refused) = result(&harness, "3");
    assert!(
        refused && stopped.contains("already ran 2 times"),
        "{stopped}"
    );
    assert!(
        reports(&mut harness)
            .iter()
            .any(|report| matches!(report, Report::Stopped { tool, .. } if tool == "read"))
    );
}

#[test]
fn a_model_that_keeps_repeating_a_stopped_call_has_its_run_ended() {
    let mut replies: Vec<_> = (1..=8)
        .map(|n| calls(vec![call(&n.to_string(), "read", json!({"path": "a"}))]))
        .collect();
    replies.push(done());
    let mut harness = harness(Layers::default(), replies, Vec::new());
    let events = run(&mut harness, "Look at a.");

    // Two reads ran; the next four were stopped; the run ended before a seventh.
    assert!(
        result_events(&events, "6").1,
        "the fourth stop is still a stop"
    );
    assert_eq!(harness.model.requests().len(), 6);
    assert!(
        events.iter().any(|event| matches!(
            event,
            Event::Notice(text) if text.contains("stopped 4 calls in a row")
        )),
        "the operator is told why the run ended"
    );
}

#[test]
fn intuition_notes_edits_without_a_check_once() {
    let mut replies: Vec<_> = (0..5)
        .map(|n| {
            calls(vec![call(
                &format!("e{n}"),
                "edit",
                json!({"path": format!("src/f{n}.rs")}),
            )])
        })
        .collect();
    replies.push(done());
    let layers = Layers {
        intuition: true,
        ..Layers::default()
    };
    let mut harness = harness(layers, replies, Vec::new());
    run(&mut harness, "Refactor the module.");

    let requests = harness.model.requests();
    let last = notes(requests.last().expect("requests"));
    let tips: Vec<&(String, String)> = last
        .iter()
        .filter(|(source, _)| source == "intuition")
        .collect();
    assert_eq!(tips.len(), 1, "{last:?}");
    assert!(
        tips[0].1.starts_with("4 files changed since a check"),
        "{}",
        tips[0].1
    );

    let mut quiet = self::harness(
        Layers::default(),
        (0..5)
            .map(|n| {
                calls(vec![call(
                    &format!("e{n}"),
                    "edit",
                    json!({"path": format!("f{n}")}),
                )])
            })
            .chain([done()])
            .collect(),
        Vec::new(),
    );
    run(&mut quiet, "Refactor the module.");
    assert!(
        quiet.model.requests().iter().all(|request| notes(request)
            .iter()
            .all(|(source, _)| source != "intuition")),
        "intuition is off by default"
    );
}

#[test]
fn a_pack_adds_its_tools_from_the_next_request() {
    let replies = vec![
        calls(vec![call("c", "capabilities", json!({"enable": "memory"}))]),
        calls(vec![call(
            "m",
            "remember",
            json!({"fact": "Tests need Postgres on port 5433.", "scope": "session"}),
        )]),
        done(),
    ];
    let mut harness = harness(Layers::default(), replies, Vec::new());
    run(
        &mut harness,
        "Remember that the tests need Postgres on 5433.",
    );

    let names = |request: &Request| -> Vec<String> {
        request.tools.iter().map(|tool| tool.name.clone()).collect()
    };
    let requests = harness.model.requests();
    assert!(!names(&requests[0]).contains(&"remember".to_owned()));
    let after = names(&requests[1]);
    assert_eq!(
        after[after.len() - 2..],
        ["remember".to_owned(), "forget".to_owned()],
        "pack tools come last, so the earlier tools keep their place"
    );
    assert!(result(&harness, "c").0.contains("Enabled `memory`"));
    assert_eq!(result(&harness, "m").0, "Remembered as [s1] (session).");
    assert_eq!(harness.mind.facts().len(), 1);
}

#[test]
fn the_operator_enables_disables_and_retries_a_pack() {
    let harness = harness(Layers::default(), Vec::new(), Vec::new());
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("runtime");
    runtime
        .block_on(harness.mind.enable_pack("memory"))
        .expect("enabled");
    assert!(
        harness
            .mind
            .packs()
            .iter()
            .any(|pack| pack.name == "memory" && pack.enabled),
        "the pack is on"
    );
    harness.mind.disable_pack("memory").expect("disabled");
    assert!(
        harness
            .mind
            .packs()
            .iter()
            .all(|pack| pack.name != "memory" || !pack.enabled),
        "and off again"
    );
    assert!(
        harness.mind.disable_pack("nope").is_err(),
        "an unknown name"
    );
    runtime
        .block_on(harness.mind.retry_pack("memory"))
        .expect("retry");
    assert!(
        harness
            .mind
            .packs()
            .iter()
            .any(|pack| pack.name == "memory" && pack.enabled),
        "retry brings it back"
    );
}

#[test]
fn a_matching_request_gets_its_facts_as_one_lasting_note() {
    let replies = vec![
        calls(vec![call(
            "m",
            "remember",
            json!({"fact": "Integration tests need Postgres on port 5433.", "scope": "session"}),
        )]),
        done(),
        done(),
        done(),
    ];
    let layers = Layers {
        packs: false,
        ..Layers::default()
    };
    let mut harness = harness(layers, replies, Vec::new());
    run(&mut harness, "Keep this in mind.");
    run(&mut harness, "Run the integration tests against Postgres.");
    run(&mut harness, "What does the parser return?");

    let requests = harness.model.requests();
    let recalled = notes(&requests[2]);
    assert_eq!(recalled.len(), 1, "{recalled:?}");
    assert_eq!(recalled[0].0, "memory");
    assert!(
        recalled[0]
            .1
            .contains("[s1] Integration tests need Postgres")
    );
    assert_eq!(
        notes(&requests[3]).len(),
        1,
        "an unrelated request recalls nothing"
    );
}

#[test]
fn a_resumed_conversation_rebuilds_the_goal_todos_and_packs() {
    let history = vec![
        Message::user_text("Port the CLI to clap."),
        Message::Assistant {
            content: vec![
                call("g", "set_goal", json!({"goal": "Port the CLI to clap 4."})),
                call(
                    "t",
                    "todo",
                    json!({"items": [
                        {"text": "Replace getopts", "status": "done"},
                        {"text": "Update the tests", "status": "active"}
                    ]}),
                ),
                call("c", "capabilities", json!({"enable": "memory"})),
            ],
        },
    ];
    let mut harness = harness(Layers::default(), Vec::new(), Vec::new());
    harness.mind.load(&history);

    let goal = harness.mind.goal().expect("a goal");
    assert_eq!(goal.text, "Port the CLI to clap 4.");
    assert!(!goal.provisional);
    let todos = harness.mind.todos();
    assert_eq!(todos.len(), 2);
    assert_eq!(todos[1].status, Status::Active);
    let tools: Vec<String> = harness
        .mind
        .tools()
        .iter()
        .map(|tool| tool.spec().name)
        .collect();
    assert!(tools.contains(&"remember".to_owned()), "{tools:?}");
    assert!(matches!(
        reports(&mut harness).as_slice(),
        [Report::Goal(Some(_)), Report::Todos(todos)] if todos.len() == 2
    ));
}

#[test]
fn compaction_carries_the_goal_and_todos_over() {
    let harness = harness(Layers::default(), Vec::new(), Vec::new());
    harness.mind.load(&[
        Message::user_text("Port the CLI."),
        Message::Assistant {
            content: vec![
                call("g", "set_goal", json!({"goal": "Port the CLI to clap."})),
                call(
                    "t",
                    "todo",
                    json!({"items": [{"text": "Update the tests", "status": "active"}]}),
                ),
            ],
        },
    ]);
    harness.mind.observe(&Event::Compacted {
        message: Message::user_text("summary"),
        replaced: 10,
        prompt_tokens: 9_000,
        usage: prometheus_ai::Usage::default(),
    });
    let note = harness.mind.note().expect("a note");
    assert_eq!(note.source, "goal");
    assert!(!note.turn);
    assert!(
        note.text.contains("Goal: Port the CLI to clap."),
        "{}",
        note.text
    );
    assert!(note.text.contains("[>] Update the tests"), "{}", note.text);
}

/// Design rule 3: the mind adds no noticeable delay between turns. It is called inline, so its
/// work per event must stay in the microseconds.
#[test]
fn the_mind_costs_microseconds_per_event() {
    let harness = harness(Layers::all(), Vec::new(), Vec::new());
    let mind = &harness.mind;
    let read = prometheus_ai::ToolCall {
        id: "r".to_owned(),
        name: "read".to_owned(),
        input: json!({"path": "src/lib.rs"}),
        input_error: None,
    };
    let outcome = Outcome::ok("contents");
    let rounds = 2_000;
    let started = Instant::now();
    for round in 0..rounds {
        let call = prometheus_ai::ToolCall {
            input: json!({"path": format!("src/{round}.rs")}),
            ..read.clone()
        };
        mind.guard(&call, true);
        mind.finished(&prometheus_agent::Finished {
            call: &call,
            summary: "",
            ran: true,
            changes_files: false,
            outcome: &outcome,
        });
        mind.observe(&Event::TurnEnded {
            model: "m".to_owned(),
            provider: None,
            stop_reason: StopReason::ToolUse,
            usage: prometheus_ai::Usage::default(),
        });
        mind.note();
    }
    let per_round = started.elapsed() / rounds;
    assert!(
        per_round < Duration::from_micros(500),
        "{per_round:?} per round of guard, finished, observe and note"
    );
}

#[test]
fn a_provisional_goal_is_not_repeated_after_compaction() {
    let harness = harness(Layers::default(), Vec::new(), Vec::new());
    harness.mind.load(&[Message::user_text("Port the CLI.")]);
    harness.mind.observe(&Event::Compacted {
        message: Message::user_text("summary"),
        replaced: 10,
        prompt_tokens: 9_000,
        usage: prometheus_ai::Usage::default(),
    });
    assert_eq!(harness.mind.note(), None, "the summary keeps the request");
}

#[test]
fn a_read_repeated_after_a_compaction_is_not_stopped_but_is_again_after_two_more() {
    let harness = harness(Layers::default(), Vec::new(), Vec::new());
    let mind = &harness.mind;
    let call = prometheus_ai::ToolCall {
        id: "r".to_owned(),
        name: "read".to_owned(),
        input: json!({"path": "src/m01.rs"}),
        input_error: None,
    };
    let outcome = Outcome::ok("contents");
    let read = || {
        let stopped = mind.guard(&call, true);
        mind.finished(&prometheus_agent::Finished {
            call: &call,
            summary: "",
            ran: stopped.is_none(),
            changes_files: false,
            outcome: &outcome,
        });
        stopped
    };
    assert_eq!(read(), None);
    assert_eq!(read(), None);
    let stopped = mind
        .guard(&call, true)
        .expect("two reads in view stop a third");
    assert!(stopped.contains("already ran 2 times"), "{stopped}");
    mind.observe(&Event::Compacted {
        message: Message::user_text("summary"),
        replaced: 10,
        prompt_tokens: 9_000,
        usage: prometheus_ai::Usage::default(),
    });
    assert_eq!(read(), None, "the earlier results went into the summary");
    assert_eq!(read(), None);
    let stopped = mind.guard(&call, true).expect("stopped again");
    assert!(stopped.contains("last compacted"), "{stopped}");
}

/// The note the next request would carry from `source`, if any.
fn next_note(harness: &Harness, source: &str) -> Option<String> {
    harness
        .mind
        .note()
        .filter(|note| note.source == source)
        .map(|note| note.text)
}

#[test]
fn plan_mode_switched_on_and_off_before_a_request_tells_the_model_nothing() {
    let harness = harness(Layers::default(), Vec::new(), Vec::new());
    for on in [true, false, true, false] {
        harness.mind.set_plan_mode(on);
    }
    assert_eq!(next_note(&harness, "plan"), None, "it never left off");
}

#[test]
fn the_model_hears_of_plan_mode_only_when_it_changes_what_it_holds() {
    let harness = harness(Layers::default(), Vec::new(), Vec::new());
    harness.mind.set_plan_mode(true);
    let on = next_note(&harness, "plan").expect("told it is on");
    assert!(on.starts_with("Plan mode is on"), "{on}");
    assert_eq!(next_note(&harness, "plan"), None, "told once");

    // Off and on again between two requests: still on, as the model has it.
    harness.mind.set_plan_mode(false);
    harness.mind.set_plan_mode(true);
    assert_eq!(next_note(&harness, "plan"), None);

    harness.mind.set_plan_mode(false);
    let off = next_note(&harness, "plan").expect("told it is off");
    assert!(off.starts_with("Plan mode is off"), "{off}");
}

#[test]
fn a_picked_up_conversation_is_told_only_where_it_differs() {
    let note = |text: &str| Message::User {
        content: vec![ContentBlock::Note {
            source: "plan".to_owned(),
            text: text.to_owned(),
            turn: false,
        }],
    };
    let history = [
        Message::user_text("Plan the change."),
        note("Plan mode is on: the user wants a plan before any change."),
    ];

    // The conversation left the model in plan mode; the user is not in it now.
    let harness = harness(Layers::default(), Vec::new(), Vec::new());
    harness.mind.load(&history);
    let off = next_note(&harness, "plan").expect("told it is off");
    assert!(off.starts_with("Plan mode is off"), "{off}");

    // In plan mode now too: nothing to say.
    let harness = self::harness(Layers::default(), Vec::new(), Vec::new());
    harness.mind.set_plan_mode(true);
    harness.mind.load(&history);
    assert_eq!(next_note(&harness, "plan"), None);
}

#[test]
fn compaction_tells_the_model_its_plan_mode_again() {
    let harness = harness(Layers::default(), Vec::new(), Vec::new());
    harness.mind.set_plan_mode(true);
    assert!(next_note(&harness, "plan").is_some());
    harness.mind.observe(&Event::Compacted {
        message: Message::user_text("summary"),
        replaced: 10,
        prompt_tokens: 9_000,
        usage: prometheus_ai::Usage::default(),
    });
    assert!(
        next_note(&harness, "plan").is_some(),
        "the note went into the summary"
    );
}

#[test]
fn a_model_switched_away_and_back_tells_the_model_nothing() {
    // The system prompt names anthropic/a.
    let harness = harness(Layers::default(), Vec::new(), Vec::new());
    harness.mind.model_switched("anthropic/b");
    harness.mind.model_switched("anthropic/a");
    assert_eq!(next_note(&harness, "model"), None);

    harness.mind.model_switched("anthropic/b");
    assert_eq!(
        next_note(&harness, "model").as_deref(),
        Some("The operator switched the model to anthropic/b.")
    );
    assert_eq!(next_note(&harness, "model"), None, "told once");

    // A conversation that already says so is not told again.
    let harness = self::harness(Layers::default(), Vec::new(), Vec::new());
    harness.mind.model_switched("anthropic/b");
    harness.mind.load(&[Message::User {
        content: vec![ContentBlock::Note {
            source: "model".to_owned(),
            text: "The operator switched the model to anthropic/b.".to_owned(),
            turn: false,
        }],
    }]);
    assert_eq!(next_note(&harness, "model"), None);
}

#[test]
fn plan_mode_survives_loading_a_session() {
    let replies = vec![calls(vec![call("e", "edit", json!({"path": "a"}))]), done()];
    let mut harness = harness(Layers::default(), replies, Vec::new());
    harness.mind.set_plan_mode(true);
    harness
        .mind
        .load(&[Message::user_text("An earlier request.")]);
    assert!(harness.mind.plan_mode());
    assert!(harness.locked.load(Ordering::SeqCst));
    run(&mut harness, "Change a.");
    let (edit, refused) = result(&harness, "e");
    assert!(refused && edit.contains("plan mode is on"), "{edit}");
}

#[test]
fn a_stuck_run_gets_a_spark_on_a_later_request() {
    let replies = vec![
        calls(vec![call("1", "read", json!({"path": "a"}))]),
        calls(vec![call("2", "read", json!({"path": "a"}))]),
        calls(vec![call("3", "read", json!({"path": "a"}))]),
        calls(vec![call("4", "read", json!({"path": "b"}))]),
        calls(vec![call("5", "read", json!({"path": "c"}))]),
        done(),
    ];
    let dir = tempfile::tempdir().expect("temporary directory");
    let policy = Policy::new(Mode::WorkspaceWrite, dir.path(), true).expect("policy");
    let context = Context::new(policy, dir.path().join(".output"));
    let locked = Arc::clone(&context.locked);
    let model = Arc::new(Scripted::new(replies));
    let ideas = Arc::new(Scripted::new([reply(
        vec![ContentBlock::Text {
            text: "1. Grep for the symbol instead of rereading a.".to_owned(),
        }],
        StopReason::EndTurn,
    )]));
    let approver = Arc::new(Answer {
        verdicts: Mutex::new(Vec::new()),
        answers: Mutex::new(Vec::new()),
    });
    let slot: prometheus_agent::ModelSlot =
        Arc::new(Mutex::new((Arc::clone(&ideas) as _, "ideas".to_owned())));
    let layers = Layers {
        spark: true,
        ..Layers::default()
    };
    let (mind, _reports) = Mind::new(Settings {
        layers,
        approver: Arc::clone(&approver) as _,
        locked,
        shell_sandboxed: true,
        compact_at: None,
        memory: None,
        packs: Vec::new(),
        spark: Some(slot),
        model: None,
        workspace: None,
        constraints: Vec::new(),
    });
    let tools: Vec<Arc<dyn Tool>> = vec![Arc::new(Fake("read"))];
    let config = Config {
        model: "scripted".to_owned(),
        system: vec!["system".to_owned()],
        max_tokens: None,
        tool_deadline: Duration::from_secs(5),
        compact_at: None,
        report: None,
        style: None,
    };
    let mut agent = Agent::new(Arc::clone(&model) as _, tools, approver, context, config)
        .with_mind(Arc::new(mind) as _);
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("runtime");
    runtime
        .block_on(agent.run("Find where `x` is defined.", &mut |_| {}))
        .expect("run");

    let spark = &ideas.requests()[0];
    let asked = match &spark.messages[0] {
        Message::User { content } => format!("{content:?}"),
        Message::Assistant { .. } => String::new(),
    };
    assert!(asked.contains("Find where `x` is defined."), "{asked}");
    assert!(
        asked.contains("Why it looks stuck: Stopped: this exact `read` call"),
        "{asked}"
    );
    let noted = model
        .requests()
        .iter()
        .flat_map(notes)
        .find(|(source, _)| source == "spark")
        .expect("the ideas reach the model");
    assert!(noted.1.contains("Grep for the symbol"), "{}", noted.1);
}

#[test]
fn a_conversation_taken_to_another_workspace_is_told_once() {
    // The system prompt names /work; the conversation began in /old.
    let harness = harness(Layers::default(), Vec::new(), Vec::new());
    assert_eq!(
        next_note(&harness, "workspace"),
        None,
        "never moved: silent"
    );
    harness.mind.came_from(Some("/old"));
    harness
        .mind
        .load(&[Message::user_text("An earlier request, made in /old.")]);
    assert_eq!(
        next_note(&harness, "workspace").as_deref(),
        Some(
            "The operator moved this conversation to /work; what came before happened in /old, \
             so paths from then are relative to it."
        )
    );
    assert_eq!(next_note(&harness, "workspace"), None, "told once");

    // A conversation that already says so is not told again when it is picked up later.
    let harness = self::harness(Layers::default(), Vec::new(), Vec::new());
    harness.mind.came_from(Some("/old"));
    harness.mind.load(&[Message::User {
        content: vec![ContentBlock::Note {
            source: "workspace".to_owned(),
            text: "The operator moved this conversation to /work; what came before happened in \
                   /old, so paths from then are relative to it."
                .to_owned(),
            turn: false,
        }],
    }]);
    assert_eq!(next_note(&harness, "workspace"), None);
}

#[test]
fn the_model_asks_to_plan_first_and_the_answer_decides() {
    // Allowed: plan mode is on, the answer says so, and no note repeats it.
    let replies = vec![calls(vec![call("p", "plan_mode", json!({}))]), done()];
    let mut harness = harness(Layers::default(), replies, vec![Verdict::Allow]);
    run(&mut harness, "Add a feature.");
    let (answer, refused) = result(&harness, "p");
    assert!(!refused && answer.contains("plan mode is on"), "{answer}");
    assert!(harness.mind.plan_mode());
    assert!(
        harness.locked.load(Ordering::SeqCst),
        "the workspace is locked"
    );
    assert_eq!(next_note(&harness, "plan"), None, "the answer told it");

    // Asked again while on: it says so, and asks nobody.
    let replies = vec![calls(vec![call("q", "plan_mode", json!({}))]), done()];
    let mut harness = self::harness(Layers::default(), replies, Vec::new());
    harness.mind.set_plan_mode(true);
    run(&mut harness, "Plan it.");
    assert_eq!(result(&harness, "q").0, "Plan mode is already on.");

    // Declined: it goes ahead, with the user's words.
    let replies = vec![calls(vec![call("d", "plan_mode", json!({}))]), done()];
    let mut harness = self::harness(
        Layers::default(),
        replies,
        vec![Verdict::Deny(Some("just do it".to_owned()))],
    );
    run(&mut harness, "Add a feature.");
    let (answer, refused) = result(&harness, "d");
    assert!(!refused && answer.ends_with("just do it"), "{answer}");
    assert!(!harness.mind.plan_mode());

    // A conversation that holds the allowed answer is picked up with plan mode known as on.
    let harness = self::harness(Layers::default(), Vec::new(), Vec::new());
    harness.mind.set_plan_mode(true);
    harness.mind.load(&[Message::User {
        content: vec![ContentBlock::ToolResult {
            tool_use_id: "p".to_owned(),
            content: answer_of_allowed(),
            is_error: false,
        }],
    }]);
    assert_eq!(next_note(&harness, "plan"), None, "it knows already");
}

/// What `plan_mode` answers when allowed, as the first test above saw it.
fn answer_of_allowed() -> String {
    let replies = vec![calls(vec![call("p", "plan_mode", json!({}))]), done()];
    let mut harness = harness(Layers::default(), replies, vec![Verdict::Allow]);
    run(&mut harness, "Add a feature.");
    result(&harness, "p").0
}

/// A call to `ask` with one single-choice question and one multi-select one.
fn ask_call(id: &str) -> prometheus_ai::Response {
    calls(vec![call(
        id,
        "ask",
        json!({"questions": [
            {"question": "Which approach?", "header": "Approach",
             "options": [{"label": "Cache", "description": "keep diffs"}, {"label": "Rewrite"}]},
            {"question": "Which panels?", "multi_select": true,
             "options": [{"label": "Sidebar"}, {"label": "Full"}, {"label": "Both"}]}
        ]}),
    )])
}

#[test]
fn the_agent_asks_and_hears_the_answers_chosen_or_written() {
    let mut harness = harness_asking(
        Layers::default(),
        vec![ask_call("a"), done()],
        Vec::new(),
        vec![Answers::Given(vec![
            Given::Chose(vec!["Cache".to_owned()]),
            Given::Wrote("only the sidebar for now".to_owned()),
        ])],
    );
    assert!(
        harness
            .mind
            .tools()
            .iter()
            .any(|tool| tool.spec().name == "ask"),
        "offered where someone can answer"
    );
    run(&mut harness, "Speed it up.");
    let (answer, refused) = result(&harness, "a");
    assert!(!refused, "{answer}");
    assert_eq!(
        answer,
        "\"Which approach?\" → Cache\n\"Which panels?\" → in their own words: only the sidebar for now"
    );

    // Dismissed, or nobody there: it goes on from its own judgment.
    let mut harness = harness_asking(
        Layers::default(),
        vec![ask_call("d"), done()],
        Vec::new(),
        vec![Answers::Dismissed],
    );
    run(&mut harness, "Speed it up.");
    assert!(
        result(&harness, "d")
            .0
            .starts_with("The user dismissed the questions")
    );

    // Too many answers to choose from is the agent's mistake to fix.
    let replies = vec![
        calls(vec![call(
            "x",
            "ask",
            json!({"questions": [{"question": "One?", "options": [{"label": "only"}]}]}),
        )]),
        done(),
    ];
    let mut harness = harness_asking(
        Layers::default(),
        replies,
        Vec::new(),
        vec![Answers::Dismissed],
    );
    run(&mut harness, "Ask badly.");
    let (answer, refused) = result(&harness, "x");
    assert!(refused && answer.contains("2 to 4 answers"), "{answer}");

    // Where nobody can answer, the agent is not offered the tool at all.
    let alone = self::harness(Layers::default(), Vec::new(), Vec::new());
    assert!(
        !alone
            .mind
            .tools()
            .iter()
            .any(|tool| tool.spec().name == "ask"),
        "not offered without someone to ask"
    );
}

#[test]
fn the_agent_may_ask_in_plan_mode() {
    let mut harness = harness_asking(
        Layers::default(),
        vec![ask_call("p"), done()],
        Vec::new(),
        vec![Answers::Dismissed],
    );
    harness.mind.set_plan_mode(true);
    run(&mut harness, "Plan it.");
    let (answer, refused) = result(&harness, "p");
    assert!(!refused, "asking changes no file: {answer}");
}

#[test]
fn a_model_switch_is_announced_once_and_reads_back() {
    let harness = harness(Layers::default(), Vec::new(), Vec::new());
    harness.mind.model_switched("openai/model-a");
    let note = next_note(&harness, "model").expect("a switch note");
    assert_eq!(note, "The operator switched the model to openai/model-a.");
    // A conversation that already holds that note is not told again.
    let harness = self::harness(Layers::default(), Vec::new(), Vec::new());
    harness.mind.model_switched("openai/model-a");
    harness.mind.load(&[Message::User {
        content: vec![ContentBlock::Note {
            source: "model".to_owned(),
            text: note,
            turn: false,
        }],
    }]);
    assert_eq!(next_note(&harness, "model"), None);
}

/// A write tool that reports the path it would touch, so a constraint can match it.
struct WriteTo(std::path::PathBuf);

impl Tool for WriteTo {
    fn spec(&self) -> ToolSpec {
        ToolSpec {
            name: "write".to_owned(),
            description: "Write a file.".to_owned(),
            input_schema: json!({"type": "object"}),
        }
    }

    fn is_read_only(&self, _input: &Value) -> bool {
        false
    }

    fn access(&self, _input: &Value, _context: &Context) -> Result<Access, String> {
        Ok(Access::write(self.0.clone()))
    }

    fn summary(&self, _input: &Value) -> String {
        "write".to_owned()
    }

    fn run<'a>(&'a self, _input: Value, _context: &'a Context) -> BoxFuture<'a, Outcome> {
        Box::pin(async { Outcome::ok("wrote") })
    }
}

/// The model faces a constraint the policy enforces: the note tells it so, and the call is
/// blocked before it runs, with the rule's own words.
#[test]
fn a_constraint_is_told_to_the_model_and_enforced_by_the_policy() {
    let dir = tempfile::tempdir().expect("temporary directory");
    let target = dir.path().join("secrets.txt");
    let rule = prometheus_policy::ConstraintRule {
        id: "C1".to_owned(),
        text: "Do not modify secrets.txt.".to_owned(),
        severity: prometheus_policy::Severity::Hard,
        decision: prometheus_policy::ConstraintDecision::Deny,
        paths: vec!["secrets.txt".to_owned()],
        commands: Vec::new(),
    };
    let policy = Policy::new(Mode::WorkspaceWrite, dir.path(), true)
        .expect("policy")
        .with_constraints(vec![rule]);
    let context = Context::new(policy, dir.path().join(".output"));
    let locked = Arc::clone(&context.locked);
    let model = Arc::new(Scripted::new([
        calls(vec![call("w1", "write", json!({}))]),
        done(),
    ]));
    let approver = Arc::new(Answer {
        verdicts: Mutex::new(Vec::new()),
        answers: Mutex::new(Vec::new()),
    });
    let tool: Arc<dyn Tool> = Arc::new(WriteTo(target));
    let (mind, _reports) = Mind::new(Settings {
        layers: Layers::default(),
        approver: Arc::clone(&approver) as _,
        locked,
        shell_sandboxed: true,
        compact_at: None,
        memory: None,
        packs: Vec::new(),
        spark: None,
        model: None,
        workspace: None,
        constraints: vec![prometheus_mind::Constraint {
            text: "Do not modify secrets.txt.".to_owned(),
            id: Some("C1".to_owned()),
            enforced: true,
            hard: true,
        }],
    });
    let config = Config {
        model: "scripted".to_owned(),
        system: vec!["system".to_owned()],
        max_tokens: None,
        tool_deadline: Duration::from_secs(5),
        compact_at: None,
        report: None,
        style: None,
    };
    let mut agent = Agent::new(
        Arc::clone(&model) as _,
        vec![tool],
        approver,
        context,
        config,
    )
    .with_mind(Arc::new(mind) as _);
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("runtime");
    let mut events = Vec::new();
    runtime
        .block_on(agent.run("write the secret", &mut |event| events.push(event)))
        .expect("run");

    let (text, is_error) = result_events(&events, "w1");
    assert!(is_error, "the write must be blocked: {text}");
    assert!(text.contains("Do not modify secrets.txt."), "{text}");
    assert!(text.contains("C1"), "the rule is named: {text}");
}

/// The result of call `id` from `events`, and whether it was an error.
fn result_events(events: &[Event], id: &str) -> (String, bool) {
    for event in events {
        if let Event::ToolFinished {
            id: finished,
            outcome,
            ..
        } = event
            && finished == id
        {
            return (outcome.content.clone(), outcome.is_error);
        }
    }
    panic!("no result for {id}");
}

#[test]
fn the_mind_counts_the_calls_a_guardrail_stopped_and_the_files_left_unchecked() {
    let replies = vec![
        calls(vec![call("1", "read", json!({"path": "a"}))]),
        calls(vec![call("2", "read", json!({"path": "a"}))]),
        calls(vec![call("3", "read", json!({"path": "a"}))]),
        done(),
    ];
    let mut harness = harness(Layers::default(), replies, Vec::new());
    assert_eq!(harness.mind.stops(), 0);
    run(&mut harness, "Look at a.");
    assert_eq!(
        harness.mind.stops(),
        1,
        "the third identical read was stopped"
    );

    let edits: Vec<_> = (0..3)
        .map(|n| {
            calls(vec![call(
                &format!("e{n}"),
                "edit",
                json!({"path": format!("f{n}")}),
            )])
        })
        .chain([done()])
        .collect();
    let mut editing = self::harness(Layers::default(), edits, Vec::new());
    assert_eq!(editing.mind.unverified_files(), 0);
    run(&mut editing, "Change three files.");
    assert_eq!(editing.mind.unverified_files(), 3);
}

#[test]
fn a_stricter_mind_gives_the_unchecked_edits_tip_sooner() {
    let edits = |count: usize| -> Vec<_> {
        (0..count)
            .map(|n| {
                calls(vec![call(
                    &format!("e{n}"),
                    "edit",
                    json!({"path": format!("f{n}")}),
                )])
            })
            .chain([done()])
            .collect()
    };
    let layers = Layers {
        intuition: true,
        ..Layers::default()
    };
    // Two edits: the default waits for four, level 3 speaks at two.
    let mut stricter = harness(layers, edits(2), Vec::new());
    stricter
        .mind
        .set_strictness(prometheus_mind::Strictness::level(3));
    run(&mut stricter, "Change two files.");
    let last = notes(stricter.model.requests().last().expect("requests"));
    assert!(
        last.iter()
            .any(|(source, text)| source == "intuition" && text.starts_with("2 files changed")),
        "{last:?}"
    );

    let mut default = harness(layers, edits(2), Vec::new());
    run(&mut default, "Change two files.");
    assert!(
        default.model.requests().iter().all(|request| notes(request)
            .iter()
            .all(|(source, _)| source != "intuition")),
        "the default stays quiet at two"
    );
}

#[test]
fn loading_a_saved_conversation_keeps_the_strictness_the_session_chose() {
    let edits: Vec<_> = (0..2)
        .map(|n| {
            calls(vec![call(
                &format!("e{n}"),
                "edit",
                json!({"path": format!("f{n}")}),
            )])
        })
        .chain([done()])
        .collect();
    let layers = Layers {
        intuition: true,
        ..Layers::default()
    };
    let mut harness = harness(layers, edits, Vec::new());
    harness
        .mind
        .set_strictness(prometheus_mind::Strictness::level(3));
    // Resuming a session loads its history after the harness has said how strict to be.
    harness.mind.load(&[]);
    run(&mut harness, "Change two files.");
    let last = notes(harness.model.requests().last().expect("requests"));
    assert!(
        last.iter()
            .any(|(source, text)| source == "intuition" && text.starts_with("2 files changed")),
        "{last:?}"
    );
}
