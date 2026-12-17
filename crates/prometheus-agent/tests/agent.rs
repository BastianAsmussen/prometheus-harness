//! The agent loop against a scripted model: scheduling, failures as results, and stop reasons.

use std::fmt::Write as _;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use futures_util::future::BoxFuture;
use prometheus_agent::watch::{Boundary, ReplyEnd, Stream as WatchStream, Watch, WatchVerdict};
use prometheus_agent::{
    Agent, Approval, Approver, CancellationToken, Check, CompactInfo, CompactedInfo, Config,
    Context, End, Event, Finished, Hooks, LATE_WAIT, Late, MAX_RESULT_BYTES, Outcome, Promise,
    Report, SubagentInfo, Tidy, Tool, ToolSource, Verdict,
};
use prometheus_ai::scripted::{Scripted, reply};
use prometheus_ai::{ContentBlock, Message, StopReason, ToolSpec};
use prometheus_policy::{Access, Mode, Policy};
use serde_json::{Value, json};

/// A tool whose behavior each call chooses: `{"sleep_ms", "output_bytes", "write", "fail"}`.
#[derive(Default)]
struct Probe {
    read_only: bool,
    running: AtomicUsize,
    max_running: AtomicUsize,
}

impl Tool for Probe {
    fn spec(&self) -> ToolSpec {
        ToolSpec {
            name: if self.read_only { "look" } else { "change" }.to_owned(),
            description: "A test tool.".to_owned(),
            input_schema: json!({"type": "object"}),
        }
    }

    fn is_read_only(&self, _input: &Value) -> bool {
        self.read_only
    }

    fn access(&self, input: &Value, context: &Context) -> Result<Access, String> {
        let mut access = input
            .get("write")
            .and_then(Value::as_str)
            .map_or_else(Access::default, |path| Access::write(context.resolve(path)));
        // A command line the call would run, for the approval to say a word about.
        access.command = input
            .get("command")
            .and_then(Value::as_str)
            .map(str::to_owned);
        Ok(access)
    }

    fn summary(&self, input: &Value) -> String {
        input.to_string()
    }

    fn tidy(&self, input: &Value) -> Tidy {
        match input.get("tidy").and_then(Value::as_str) {
            Some("json") => Tidy::Json,
            Some("prose") => Tidy::Prose,
            _ => Tidy::None,
        }
    }

    fn run<'a>(&'a self, input: Value, _context: &'a Context) -> BoxFuture<'a, Outcome> {
        Box::pin(async move {
            let now = self.running.fetch_add(1, Ordering::SeqCst) + 1;
            self.max_running.fetch_max(now, Ordering::SeqCst);
            let sleep = input.get("sleep_ms").and_then(Value::as_u64).unwrap_or(10);
            tokio::time::sleep(Duration::from_millis(sleep)).await;
            self.running.fetch_sub(1, Ordering::SeqCst);
            let bytes = input
                .get("output_bytes")
                .and_then(Value::as_u64)
                .unwrap_or(0);
            let output = input.get("text").and_then(Value::as_str).map_or_else(
                || {
                    if bytes > 0 {
                        "x".repeat(usize::try_from(bytes).expect("small"))
                    } else {
                        format!("ran {input}")
                    }
                },
                str::to_owned,
            );
            let outcome = if input.get("fail").is_some() {
                Outcome::error(output)
            } else {
                Outcome::ok(output)
            };
            if input.get("image").is_some() {
                outcome.with_image(ContentBlock::Image {
                    media_type: "image/png".to_owned(),
                    data: "iVBORw0K".to_owned(),
                })
            } else {
                outcome
            }
        })
    }
}

/// Records approval requests and answers with a fixed verdict.
struct Answer {
    verdict: Verdict,
    asked: Mutex<Vec<Approval>>,
}

impl Approver for Answer {
    fn approve<'a>(&'a self, approval: &'a Approval) -> BoxFuture<'a, Verdict> {
        self.asked.lock().expect("lock").push(approval.clone());
        Box::pin(async move { self.verdict.clone() })
    }
}

#[derive(Default)]
struct WatchState {
    prompts: Vec<String>,
    deltas: Vec<(WatchStream, String)>,
    replies: usize,
    prompt_sent: bool,
    round_sent: bool,
}

struct FakeWatch {
    state: Arc<Mutex<WatchState>>,
    repair: bool,
}

impl Watch for FakeWatch {
    fn delta(&mut self, kind: WatchStream, text: &str) {
        self.state
            .lock()
            .expect("watch state")
            .deltas
            .push((kind, text.to_owned()));
    }

    fn reply_end(&mut self, _end: ReplyEnd) -> WatchVerdict {
        let mut state = self.state.lock().expect("watch state");
        state.replies += 1;
        drop(state);
        if self.repair {
            WatchVerdict::Repair("repair the voice".to_owned())
        } else {
            WatchVerdict::Pass
        }
    }

    fn due(&mut self, at: Boundary) -> Option<String> {
        let mut state = self.state.lock().expect("watch state");
        let note = match at {
            Boundary::Prompt if !state.prompt_sent => {
                state.prompt_sent = true;
                Some("prompt reminder")
            }
            Boundary::Round if state.replies > 0 && !state.round_sent => {
                state.round_sent = true;
                Some("round reminder")
            }
            _ => None,
        };
        drop(state);
        note.map(str::to_owned)
    }

    fn user_turn(&mut self, text: &str) {
        self.state
            .lock()
            .expect("watch state")
            .prompts
            .push(text.to_owned());
    }
}

struct Harness {
    dir: tempfile::TempDir,
    model: Arc<Scripted>,
    look: Arc<Probe>,
    change: Arc<Probe>,
    approver: Arc<Answer>,
    agent: Agent,
}

fn harness(mode: Mode, verdict: Verdict, replies: Vec<prometheus_ai::Response>) -> Harness {
    harness_with(mode, verdict, replies, Vec::new())
}

fn harness_with(
    mode: Mode,
    verdict: Verdict,
    replies: Vec<prometheus_ai::Response>,
    history: Vec<Message>,
) -> Harness {
    build(mode, verdict, replies, history, None)
}

fn build(
    mode: Mode,
    verdict: Verdict,
    replies: Vec<prometheus_ai::Response>,
    history: Vec<Message>,
    compact_at: Option<u64>,
) -> Harness {
    build_on(
        Arc::new(Scripted::new(replies)),
        mode,
        verdict,
        history,
        compact_at,
    )
}

fn build_on(
    model: Arc<Scripted>,
    mode: Mode,
    verdict: Verdict,
    history: Vec<Message>,
    compact_at: Option<u64>,
) -> Harness {
    build_in(model, mode, verdict, history, compact_at, |context| context)
}

/// [`build_on`], with `shape` given the context the agent will have.
fn build_in(
    model: Arc<Scripted>,
    mode: Mode,
    verdict: Verdict,
    history: Vec<Message>,
    compact_at: Option<u64>,
    shape: impl FnOnce(Context) -> Context,
) -> Harness {
    let dir = tempfile::tempdir().expect("temporary directory");
    let policy = Policy::new(mode, dir.path(), true).expect("policy");
    let context = shape(Context::new(policy, dir.path().join(".output")));
    let look = Arc::new(Probe {
        read_only: true,
        ..Probe::default()
    });
    let change = Arc::new(Probe::default());
    let approver = Arc::new(Answer {
        verdict,
        asked: Mutex::new(Vec::new()),
    });
    let config = Config {
        model: "scripted".to_owned(),
        system: vec!["system".to_owned()],
        max_tokens: None,
        tool_deadline: Duration::from_millis(500),
        compact_at,
        style: None,
        report: None,
    };
    let tools: Vec<Arc<dyn Tool>> = vec![
        Arc::clone(&look) as Arc<dyn Tool>,
        Arc::clone(&change) as Arc<dyn Tool>,
    ];
    let agent = Agent::new(
        Arc::clone(&model) as _,
        tools,
        Arc::clone(&approver) as _,
        context,
        config,
    )
    .with_history(history);
    Harness {
        dir,
        model,
        look,
        change,
        approver,
        agent,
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

fn text(text: &str) -> ContentBlock {
    ContentBlock::Text {
        text: text.to_owned(),
    }
}

fn done() -> prometheus_ai::Response {
    reply(vec![text("Done.")], StopReason::EndTurn)
}

fn run(harness: &mut Harness) -> (Vec<Event>, prometheus_agent::RunOutcome) {
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("runtime");
    let mut events = Vec::new();
    let outcome = runtime
        .block_on(
            harness
                .agent
                .run("Do the thing.", &mut |event| events.push(event)),
        )
        .expect("run");
    (events, outcome)
}

fn voice_notes(request: &prometheus_ai::Request) -> Vec<String> {
    request
        .messages
        .iter()
        .flat_map(|message| match message {
            Message::User { content } => content.as_slice(),
            Message::Assistant { .. } => &[],
        })
        .filter_map(|block| match block {
            ContentBlock::Note { source, text, .. } if source == "voice" => Some(text.clone()),
            _ => None,
        })
        .collect()
}

#[test]
fn watch_notes_land_at_prompt_and_round_boundaries_and_deltas_arrive_live() {
    let mut harness = harness(
        Mode::WorkspaceWrite,
        Verdict::Allow,
        vec![
            reply(
                vec![
                    ContentBlock::Thinking {
                        thinking: "reasoning".to_owned(),
                        signature: None,
                    },
                    text("working"),
                    call("a", "look", json!({})),
                ],
                StopReason::ToolUse,
            ),
            done(),
        ],
    );
    let state = Arc::new(Mutex::new(WatchState::default()));
    harness.agent.set_watch(Some(Box::new(FakeWatch {
        state: Arc::clone(&state),
        repair: false,
    })));
    run(&mut harness);

    let requests = harness.model.requests();
    assert_eq!(voice_notes(&requests[0]), ["prompt reminder"]);
    assert_eq!(
        voice_notes(&requests[1]).last().map(String::as_str),
        Some("round reminder")
    );
    let state = state.lock().expect("watch state");
    assert_eq!(state.prompts, ["Do the thing."]);
    assert_eq!(state.replies, 2);
    assert!(
        state
            .deltas
            .iter()
            .any(|(kind, text)| *kind == WatchStream::Text && text == "working")
    );
    assert!(
        state
            .deltas
            .iter()
            .any(|(kind, text)| *kind == WatchStream::Thinking && text == "reasoning")
    );
    drop(state);
}

#[test]
fn watch_repairs_use_the_bounded_stop_refusal_path() {
    let mut harness = harness(
        Mode::WorkspaceWrite,
        Verdict::Allow,
        vec![done(), done(), done(), done()],
    );
    let state = Arc::new(Mutex::new(WatchState::default()));
    harness.agent.set_watch(Some(Box::new(FakeWatch {
        state: Arc::clone(&state),
        repair: true,
    })));
    let (events, outcome) = run(&mut harness);

    assert!(matches!(outcome.end, End::Done { .. }));
    assert_eq!(
        events
            .iter()
            .filter(|event| matches!(event, Event::VoiceRepair))
            .count(),
        2
    );
    let requests = harness.model.requests();
    assert_eq!(
        requests.len(),
        3,
        "the original reply and two bounded repairs"
    );
    assert_eq!(
        voice_notes(&requests[1]).last().map(String::as_str),
        Some("repair the voice")
    );
    assert_eq!(
        voice_notes(&requests[2]).last().map(String::as_str),
        Some("repair the voice")
    );
    assert_eq!(state.lock().expect("watch state").replies, 3);
    assert!(
        requests[1].messages.iter().any(|message| {
            matches!(message, Message::Assistant { content }
            if content.iter().any(|block| matches!(block,
                ContentBlock::Thinking { thinking, .. } if thinking.ends_with("repair the voice"))))
        }),
        "the repair is also the end of the previous thinking"
    );
}

#[test]
fn a_nonfinal_slip_appends_the_correction_to_the_previous_thinking() {
    let mut harness = harness(
        Mode::WorkspaceWrite,
        Verdict::Allow,
        vec![
            reply(
                vec![
                    ContentBlock::Thinking {
                        thinking: "reasoning".to_owned(),
                        signature: None,
                    },
                    text("working"),
                    call("a", "look", json!({})),
                ],
                StopReason::ToolUse,
            ),
            done(),
            done(),
            done(),
        ],
    );
    let state = Arc::new(Mutex::new(WatchState::default()));
    harness.agent.set_watch(Some(Box::new(FakeWatch {
        state: Arc::clone(&state),
        repair: true,
    })));
    run(&mut harness);

    let requests = harness.model.requests();
    assert!(
        requests[1].messages.iter().any(|message| {
            matches!(message, Message::Assistant { content }
            if content.iter().any(|block| matches!(block,
                ContentBlock::Thinking { thinking, .. }
                    if thinking == "reasoning\n\nrepair the voice")))
        }),
        "the correction goes after the existing reasoning"
    );
}

#[test]
fn a_subagent_is_not_watched() {
    let mut harness = build_in(
        Arc::new(Scripted::new(vec![done()])),
        Mode::WorkspaceWrite,
        Verdict::Allow,
        Vec::new(),
        None,
        |mut context| {
            context.depth = 1;
            context
        },
    );
    let state = Arc::new(Mutex::new(WatchState::default()));
    harness.agent.set_watch(Some(Box::new(FakeWatch {
        state: Arc::clone(&state),
        repair: true,
    })));
    run(&mut harness);

    let requests = harness.model.requests();
    assert_eq!(voice_notes(&requests[0]), Vec::<String>::new());
    let state = state.lock().expect("watch state");
    assert_eq!(
        (state.prompts.len(), state.deltas.len(), state.replies),
        (0, 0, 0)
    );
    drop(state);
}

/// The tool results the model received in its last request, as (id, content, `is_error`).
fn results(harness: &Harness) -> Vec<(String, String, bool)> {
    let requests = harness.model.requests();
    let last = requests.last().expect("a request");
    let Some(Message::User { content }) = last.messages.last() else {
        panic!("the last message is not a user turn");
    };
    content
        .iter()
        .filter_map(|block| match block {
            ContentBlock::ToolResult {
                tool_use_id,
                content,
                is_error,
            } => Some((tool_use_id.clone(), content.clone(), *is_error)),
            _ => None,
        })
        .collect()
}

/// The only tool result in the last request, as (content, `is_error`).
fn single(harness: &Harness) -> (String, bool) {
    let mut results = results(harness);
    assert_eq!(results.len(), 1, "{results:?}");
    let (_, content, is_error) = results.remove(0);
    (content, is_error)
}

/// The reasons of the approvals asked while one call to `change` ran: it writes outside the
/// workspace, which asks, and carries `command` for the approval to read.
fn reasons_asked_for(command: &str) -> Vec<String> {
    let mut harness = harness(
        Mode::WorkspaceWrite,
        Verdict::Allow,
        vec![
            reply(
                vec![call(
                    "c",
                    "change",
                    json!({"write": "/tmp/prometheus-danger-test.txt", "command": command}),
                )],
                StopReason::ToolUse,
            ),
            done(),
        ],
    );
    run(&mut harness);
    let asked = harness.approver.asked.lock().expect("lock");
    asked
        .iter()
        .map(|approval| approval.reason.clone())
        .collect()
}

#[test]
fn an_approval_for_a_destructive_command_says_what_it_destroys() {
    let reasons = reasons_asked_for("make && git clean -fdx && rm -rf build");
    assert_eq!(reasons.len(), 1, "{reasons:?}");
    let reason = &reasons[0];
    assert!(
        reason.contains("outside the workspace"),
        "the policy's own reason stays: {reason}"
    );
    assert!(reason.contains("careful:"), "{reason}");
    assert!(
        reason.contains("`git clean -f` permanently deletes untracked files"),
        "{reason}"
    );
    assert!(reason.contains("`rm -r` deletes files"), "{reason}");
}

#[test]
fn an_approval_for_an_ordinary_command_gets_no_warning_and_the_call_still_runs() {
    let reasons = reasons_asked_for("ls -la");
    assert_eq!(reasons.len(), 1, "{reasons:?}");
    assert!(!reasons[0].contains("careful"), "{}", reasons[0]);
    // The warning changes nothing about the decision: a destructive command is asked about the
    // same way, and allowed the same way.
    assert_eq!(reasons_asked_for("git reset --hard").len(), 1);
}

/// A source of notes that gives one for the first place it is asked about, and records what it
/// was asked.
#[derive(Default)]
struct OneNote {
    asked: Mutex<Vec<Vec<std::path::PathBuf>>>,
}

impl prometheus_agent::PathNotes for OneNote {
    fn notes_for(&self, touched: &[std::path::PathBuf]) -> Vec<String> {
        let mut asked = self.asked.lock().expect("lock");
        asked.push(touched.to_vec());
        if asked.len() == 1 {
            vec!["Rules for this directory.".to_owned()]
        } else {
            Vec::new()
        }
    }
}

#[test]
fn a_call_that_touches_a_place_brings_its_notes_after_the_results_and_only_once() {
    let notes = Arc::new(OneNote::default());
    let mut harness = harness(
        Mode::WorkspaceWrite,
        Verdict::Allow,
        vec![
            reply(
                vec![call("a", "change", json!({"write": "sub/x.txt"}))],
                StopReason::ToolUse,
            ),
            reply(
                vec![call("b", "change", json!({"write": "sub/y.txt"}))],
                StopReason::ToolUse,
            ),
            done(),
        ],
    );
    harness.agent = harness
        .agent
        .with_path_notes(Arc::clone(&notes) as Arc<dyn prometheus_agent::PathNotes>);
    run(&mut harness);

    let asked = notes.asked.lock().expect("lock").clone();
    assert_eq!(asked.len(), 2, "asked after each batch of calls");
    assert!(asked[0][0].ends_with("sub/x.txt"), "{asked:?}");

    let requests = harness.model.requests();
    let note_after = |request: &prometheus_ai::Request| {
        request.messages.iter().any(|message| {
            matches!(message, Message::User { content }
                if content.iter().any(|block| matches!(block,
                    ContentBlock::Note { source, text, .. }
                        if source == "instructions" && text == "Rules for this directory.")))
        })
    };
    assert!(!note_after(&requests[0]), "nothing before the call");
    assert!(
        note_after(&requests[1]),
        "the model sees it after the first call"
    );
    let count = requests[2]
        .messages
        .iter()
        .filter(|message| matches!(message, Message::User { content }
            if content.iter().any(|block| matches!(block, ContentBlock::Note { source, .. } if source == "instructions"))))
        .count();
    assert_eq!(count, 1, "given once, not again for the second call");
}

#[test]
fn each_tool_result_in_the_context_is_sized_with_its_tool_and_call() {
    let mut harness = harness(
        Mode::WorkspaceWrite,
        Verdict::Allow,
        vec![
            reply(
                vec![
                    call("a", "look", json!({"text": "short"})),
                    call("b", "change", json!({"output_bytes": 300})),
                ],
                StopReason::ToolUse,
            ),
            done(),
        ],
    );
    run(&mut harness);
    let sizes = harness.agent.tool_result_sizes();
    assert_eq!(
        harness.agent.context_report(),
        (harness.agent.context_use(), sizes.clone()),
        "one copy of the conversation says what the two views said"
    );
    assert_eq!(sizes.len(), 2, "{sizes:?}");
    assert_eq!(sizes[0].tool, "look");
    assert!(
        sizes[0].summary.contains("short"),
        "the call's own summary: {sizes:?}"
    );
    assert_eq!(sizes[1].tool, "change");
    assert!(sizes[1].bytes >= 300, "{sizes:?}");
    assert!(sizes[1].bytes > sizes[0].bytes);
}

/// A harness whose agent may make `turns` model replies.
fn limited(turns: u32, replies: Vec<prometheus_ai::Response>) -> Harness {
    let mut harness = harness(Mode::WorkspaceWrite, Verdict::Allow, replies);
    harness.agent.set_budget(prometheus_agent::Budget {
        turns: Some(turns),
        ..prometheus_agent::Budget::default()
    });
    harness
}

fn last_note(request: &prometheus_ai::Request) -> Option<String> {
    let Some(Message::User { content }) = request.messages.last() else {
        return None;
    };
    content.iter().find_map(|block| match block {
        ContentBlock::Note { source, text, .. } if source == "limit" => Some(text.clone()),
        _ => None,
    })
}

#[test]
fn at_the_turn_limit_the_model_is_asked_once_more_where_the_work_stands() {
    let mut harness = limited(
        2,
        vec![
            reply(vec![call("a", "look", json!({}))], StopReason::ToolUse),
            reply(vec![call("b", "look", json!({}))], StopReason::ToolUse),
            reply(
                vec![text(
                    "Done: the survey. Left: the fix. Next: edit parse.rs.",
                )],
                StopReason::EndTurn,
            ),
            // Never asked for: the run ends on the account.
            done(),
        ],
    );
    let (_, outcome) = run(&mut harness);

    assert_eq!(outcome.end, End::Turns);
    assert_eq!(
        outcome.turns, 3,
        "two replies it was given, and the account"
    );
    let requests = harness.model.requests();
    assert_eq!(requests.len(), 3);
    assert!(last_note(&requests[0]).is_none() && last_note(&requests[1]).is_none());
    let note = last_note(&requests[2]).expect("the limit is said in the last request");
    assert!(
        note.contains("last reply") && note.contains("Do not call any tool"),
        "{note}"
    );
    // The tools stay listed, so the provider accepts the history and the cache holds.
    assert_eq!(requests[2].tools, requests[0].tools);
    assert!(matches!(harness.agent.messages().last(),
            Some(Message::Assistant { content })
                if matches!(content.last(), Some(ContentBlock::Text { text }) if text.contains("Next: edit parse.rs"))));
}

#[test]
fn a_run_that_finishes_inside_the_limit_is_not_told_about_it() {
    let mut harness = limited(5, vec![done()]);
    let (_, outcome) = run(&mut harness);
    assert!(matches!(outcome.end, End::Done { .. }), "{:?}", outcome.end);
    assert!(last_note(&harness.model.requests()[0]).is_none());
}

#[test]
fn a_call_made_in_the_last_reply_anyway_is_answered_and_the_run_still_ends() {
    let mut harness = limited(
        1,
        vec![
            reply(vec![call("a", "look", json!({}))], StopReason::ToolUse),
            reply(vec![call("b", "look", json!({}))], StopReason::ToolUse),
            done(),
        ],
    );
    let (_, outcome) = run(&mut harness);
    assert_eq!(outcome.end, End::Turns);
    assert_eq!(harness.model.requests().len(), 2, "no third request");
    // Every call in the history has its answer, so the conversation can go on later.
    let mut open: Vec<String> = Vec::new();
    for message in harness.agent.messages() {
        let (Message::User { content } | Message::Assistant { content }) = message;
        for block in content {
            match block {
                ContentBlock::ToolUse { id, .. } => open.push(id.clone()),
                ContentBlock::ToolResult { tool_use_id, .. } => open.retain(|id| id != tool_use_id),
                _ => {}
            }
        }
    }
    assert_eq!(open, Vec::<String>::new(), "no call left without a result");
}

#[test]
fn a_reply_without_tool_calls_ends_the_run() {
    let mut harness = harness(Mode::WorkspaceWrite, Verdict::Allow, vec![done()]);
    let (_, outcome) = run(&mut harness);

    assert_eq!(outcome.turns, 1);
    assert_eq!(
        outcome.end,
        End::Done {
            model: "scripted".to_owned(),
            stop_reason: StopReason::EndTurn
        }
    );
    assert_eq!(harness.agent.messages().len(), 2);
}

fn empty() -> prometheus_ai::Response {
    reply(Vec::new(), StopReason::EndTurn)
}

#[test]
fn an_empty_reply_is_asked_for_again_with_a_note() {
    let (harness, events, outcome) = run_scripted(vec![Ok(empty()), Ok(done())]);

    let outcome = outcome.expect("the run goes on after one empty reply");
    assert_eq!(
        outcome.end,
        End::Done {
            model: "scripted".to_owned(),
            stop_reason: StopReason::EndTurn
        }
    );
    let requests = harness.model.requests();
    assert_eq!(requests.len(), 2, "the empty reply, then asked again");
    assert!(
        matches!(
            requests[1].messages.last(),
            Some(Message::User { content })
                if matches!(content.last(), Some(ContentBlock::Note { text, .. }) if text.contains("was empty"))
        ),
        "the model is told its reply was empty"
    );
    assert!(
        events.iter().any(
            |event| matches!(event, Event::Notice(notice) if notice.contains("asking again (1/3)"))
        ),
        "the operator is told"
    );
}

#[test]
fn a_model_that_keeps_replying_empty_ends_the_run_after_three_retries() {
    let (harness, _, outcome) = run_scripted(vec![
        Ok(empty()),
        Ok(empty()),
        Ok(empty()),
        Ok(empty()),
        Ok(done()),
    ]);

    let outcome = outcome.expect("an empty reply ends the run as it always did");
    assert!(matches!(outcome.end, End::Done { .. }));
    assert_eq!(
        harness.model.requests().len(),
        4,
        "the first, and three more; the fifth reply is never asked for"
    );
}

#[test]
fn a_subagents_empty_reply_is_left_to_its_report_nudge() {
    let dir = tempfile::tempdir().expect("temporary directory");
    let policy = Policy::new(Mode::WorkspaceWrite, dir.path(), true).expect("policy");
    let context = Context::new(policy, dir.path().join(".output"));
    let model = Arc::new(Scripted::new(vec![empty(), empty(), empty()]));
    let config = Config {
        model: "scripted".to_owned(),
        system: vec!["system".to_owned()],
        max_tokens: None,
        tool_deadline: Duration::from_millis(500),
        compact_at: None,
        style: None,
        report: Some("report".to_owned()),
    };
    let approver = Arc::new(Answer {
        verdict: Verdict::Allow,
        asked: Mutex::new(Vec::new()),
    });
    let mut agent = Agent::new(
        Arc::clone(&model) as _,
        Vec::new(),
        approver as _,
        context,
        config,
    );
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("runtime");
    let outcome = runtime
        .block_on(agent.run("Do the thing.", &mut |_| {}))
        .expect("the run ends");

    assert!(matches!(outcome.end, End::Done { .. }));
    assert_eq!(
        model.requests().len(),
        2,
        "one report nudge, and no empty-reply retries on top of it"
    );
}

#[test]
fn a_reply_that_claims_the_tests_pass_with_no_command_run_is_noticed() {
    // The harness's tools are `look` and `change`: no shell, so nothing in the run could have
    // produced a test result.
    let mut harness = harness(
        Mode::WorkspaceWrite,
        Verdict::Allow,
        vec![reply(
            vec![text("The tests pass and clippy is clean.")],
            StopReason::EndTurn,
        )],
    );
    let (events, _) = run(&mut harness);

    let notice = events
        .iter()
        .find_map(|event| match event {
            Event::Notice(text) => Some(text.clone()),
            _ => None,
        })
        .unwrap_or_else(|| panic!("a notice: {events:?}"));
    assert!(notice.contains("tests pass"), "{notice}");
    assert!(notice.contains("no shell command ran"), "{notice}");
}

#[test]
fn a_reply_that_claims_nothing_is_not_noticed() {
    let mut harness = harness(
        Mode::WorkspaceWrite,
        Verdict::Allow,
        vec![reply(
            vec![text("The parser now handles the empty case.")],
            StopReason::EndTurn,
        )],
    );
    let (events, _) = run(&mut harness);

    assert!(
        !events.iter().any(|event| matches!(event, Event::Notice(_))),
        "{events:?}"
    );
}

#[test]
fn read_only_calls_run_in_parallel_and_others_alone_with_results_in_order() {
    let replies = vec![
        reply(
            vec![
                call("a", "look", json!({"sleep_ms": 100})),
                call("b", "look", json!({"sleep_ms": 100})),
                call("c", "look", json!({"sleep_ms": 100})),
                call("d", "change", json!({"sleep_ms": 30})),
                call("e", "change", json!({"sleep_ms": 30})),
            ],
            StopReason::ToolUse,
        ),
        done(),
    ];
    let mut harness = harness(Mode::WorkspaceWrite, Verdict::Allow, replies);
    let started = std::time::Instant::now();
    let (_, outcome) = run(&mut harness);

    assert_eq!(outcome.turns, 2);
    assert_eq!(harness.look.max_running.load(Ordering::SeqCst), 3);
    assert_eq!(harness.change.max_running.load(Ordering::SeqCst), 1);
    assert!(
        started.elapsed() < Duration::from_millis(280),
        "the read-only calls did not overlap: {:?}",
        started.elapsed()
    );
    let ids: Vec<String> = results(&harness).into_iter().map(|(id, ..)| id).collect();
    assert_eq!(ids, ["a", "b", "c", "d", "e"]);
}

#[test]
fn failures_come_back_as_distinct_error_results() {
    let replies = vec![
        reply(
            vec![
                call("unknown", "teleport", json!({})),
                ContentBlock::ToolUse {
                    id: "invalid".to_owned(),
                    name: "change".to_owned(),
                    input: json!(r#"{"write": "a.txt""#),
                    input_error: Some("the tool input is not valid JSON".to_owned()),
                },
                call("slow", "change", json!({"sleep_ms": 5_000})),
                call("failed", "change", json!({"fail": true})),
            ],
            StopReason::ToolUse,
        ),
        done(),
    ];
    let mut harness = harness(Mode::WorkspaceWrite, Verdict::Allow, replies);
    let (_, outcome) = run(&mut harness);
    assert_eq!(outcome.turns, 2);

    let results = results(&harness);
    let message = |id: &str| {
        results
            .iter()
            .find(|(result, ..)| result == id)
            .map(|(_, content, is_error)| {
                assert!(is_error, "{id} should be an error");
                content.clone()
            })
            .expect("result")
    };
    assert!(message("unknown").contains("Available tools: look, change"));
    assert!(message("invalid").contains("not valid JSON"));
    assert!(message("invalid").contains(r#"{\"write\": \"a.txt\""#));
    assert!(message("slow").starts_with("Timed out"));
    assert_eq!(message("failed"), r#"ran {"fail":true}"#);
}

#[test]
fn an_argument_name_a_tool_does_not_take_is_answered_with_the_one_it_meant() {
    let replies = vec![
        reply(
            vec![
                // `file` for the `path` the tool declares, as a model reaching for the wrong word.
                call("trade", "traded", json!({"file": "a.txt"})),
            ],
            StopReason::ToolUse,
        ),
        done(),
    ];
    let mut harness = harness(Mode::WorkspaceWrite, Verdict::Allow, replies);
    harness.agent = harness
        .agent
        .with_tool_source(Arc::new(One(Arc::new(Traded) as Arc<dyn Tool>)));
    run(&mut harness);
    let (text, is_error) = single(&harness);
    assert!(is_error);
    assert!(text.contains("unknown field `file`"), "{text}");
    assert!(text.contains("Perhaps this name is meant: path."), "{text}");
}

/// A source offering one tool.
struct One(Arc<dyn Tool>);

impl ToolSource for One {
    fn tools(&self) -> Vec<Arc<dyn Tool>> {
        vec![Arc::clone(&self.0)]
    }
}

/// A typed tool whose declared input names `path`, as `todo` declares `items`: the message is the
/// one serde gives for a field it does not know.
struct Traded;

impl Tool for Traded {
    fn spec(&self) -> ToolSpec {
        ToolSpec {
            name: "traded".to_owned(),
            description: "A test tool that takes a path.".to_owned(),
            input_schema: json!({
                "type": "object",
                "properties": {"path": {"type": "string"}},
            }),
        }
    }

    fn is_read_only(&self, _input: &Value) -> bool {
        false
    }

    fn summary(&self, input: &Value) -> String {
        input.to_string()
    }

    fn access(&self, input: &Value, _context: &Context) -> Result<Access, String> {
        if input.get("path").is_none() {
            let asked = input
                .as_object()
                .and_then(|object| object.keys().next())
                .map_or("", String::as_str);
            return Err(format!(
                "Invalid arguments for `traded`: unknown field `{asked}`, expected `path`"
            ));
        }
        Ok(Access::default())
    }

    fn run<'a>(&'a self, _input: Value, _context: &'a Context) -> BoxFuture<'a, Outcome> {
        Box::pin(async { Outcome::ok("ran") })
    }
}

#[test]
fn a_decision_event_says_what_settled_the_call_just_before_its_result() {
    let replies = vec![
        reply(
            vec![call("w", "change", json!({"write": "file.txt"}))],
            StopReason::ToolUse,
        ),
        done(),
    ];
    let mut read_only = harness(Mode::ReadOnly, Verdict::Allow, replies);
    let (events, _) = run(&mut read_only);
    let at = events
        .iter()
        .position(|event| matches!(event, Event::Decision(_)))
        .unwrap_or_else(|| panic!("a decision: {events:?}"));
    let Event::Decision(decision) = &events[at] else {
        panic!("a decision");
    };
    assert_eq!(decision.call, "w");
    assert_eq!(decision.answer, "deny");
    assert_eq!(decision.via, "mode");
    assert_eq!(decision.detail, "read-only");
    assert!(
        matches!(&events[at + 1], Event::ToolFinished { id, .. } if id == "w"),
        "the decision comes just before the result: {events:?}"
    );
}

#[test]
fn permission_rules_deny_and_the_user_can_decline_with_a_reason() {
    let replies = vec![
        reply(
            vec![call("w", "change", json!({"write": "file.txt"}))],
            StopReason::ToolUse,
        ),
        done(),
    ];
    let mut read_only = harness(Mode::ReadOnly, Verdict::Allow, replies);
    run(&mut read_only);
    let (denied, is_error) = single(&read_only);
    assert!(is_error);
    assert!(
        denied.starts_with("Blocked by the permission rules, not refused")
            && denied.contains("permitted route"),
        "{denied}"
    );
    assert!(read_only.approver.asked.lock().expect("lock").is_empty());

    let outside = vec![
        reply(
            vec![call(
                "w",
                "change",
                json!({"write": "/etc/prometheus-test"}),
            )],
            StopReason::ToolUse,
        ),
        done(),
    ];
    let mut declined = harness(
        Mode::WorkspaceWrite,
        Verdict::Deny(Some("not on my machine".to_owned())),
        outside,
    );
    run(&mut declined);
    let (declined_message, is_error) = single(&declined);
    assert!(is_error);
    assert!(
        declined_message.contains("The user declined this call: not on my machine"),
        "{declined_message}"
    );
    let asked = declined.approver.asked.lock().expect("lock").clone();
    assert_eq!(asked.len(), 1);
    assert!(
        asked[0].reason.contains("outside the workspace"),
        "{asked:?}"
    );
}

#[test]
fn calls_in_a_truncated_reply_are_not_run() {
    let replies = vec![reply(
        vec![call("cut", "change", json!({"write": "half"}))],
        StopReason::MaxTokens,
    )];
    let mut harness = harness(Mode::WorkspaceWrite, Verdict::Allow, replies);
    let (_, outcome) = run(&mut harness);

    assert_eq!(
        outcome.end,
        End::Done {
            model: "scripted".to_owned(),
            stop_reason: StopReason::MaxTokens
        }
    );
    assert_eq!(harness.change.max_running.load(Ordering::SeqCst), 0);
    // The history stays valid: every call has a result.
    let Some(Message::User { content }) = harness.agent.messages().last() else {
        panic!("expected a closing user turn");
    };
    assert!(matches!(
        content.as_slice(),
        [ContentBlock::ToolResult { content, is_error: true, .. }] if content.contains("output token limit")
    ));
}

#[test]
fn calls_before_a_fallback_belong_to_the_declined_attempt() {
    let replies = vec![
        reply(
            vec![
                call("declined", "change", json!({})),
                ContentBlock::Opaque {
                    value: json!({"type": "fallback", "from": {"model": "a"}, "to": {"model": "b"}}),
                },
                call("kept", "look", json!({})),
            ],
            StopReason::ToolUse,
        ),
        done(),
    ];
    let mut harness = harness(Mode::WorkspaceWrite, Verdict::Allow, replies);
    run(&mut harness);

    let ids: Vec<String> = results(&harness).into_iter().map(|(id, ..)| id).collect();
    assert_eq!(ids, ["kept"]);
    assert_eq!(harness.change.max_running.load(Ordering::SeqCst), 0);
}

#[test]
fn large_output_is_saved_with_a_preview() {
    let size = MAX_RESULT_BYTES * 2;
    let replies = vec![
        reply(
            vec![call("big", "look", json!({"output_bytes": size}))],
            StopReason::ToolUse,
        ),
        done(),
    ];
    let mut harness = harness(Mode::WorkspaceWrite, Verdict::Allow, replies);
    let (events, _) = run(&mut harness);

    let (preview, is_error) = single(&harness);
    assert!(!is_error);
    assert!(preview.len() < MAX_RESULT_BYTES / 4, "{}", preview.len());
    assert!(
        preview.contains(&format!("Output is {size} bytes")),
        "{preview}"
    );
    let saved = events
        .iter()
        .find_map(|event| match event {
            Event::ToolFinished { saved, .. } => saved.clone(),
            _ => None,
        })
        .expect("the output was saved");
    assert!(preview.contains(&saved.display().to_string()));
    assert_eq!(
        std::fs::read_to_string(saved).expect("saved file").len(),
        size
    );
}

#[test]
fn calls_left_unanswered_by_an_earlier_session_get_error_results() {
    let history = vec![
        Message::user_text("Start."),
        Message::Assistant {
            content: vec![call("lost", "change", json!({}))],
        },
    ];
    let mut harness = harness_with(Mode::WorkspaceWrite, Verdict::Allow, vec![done()], history);
    let (events, _) = run(&mut harness);

    let appended: Vec<&Message> = events
        .iter()
        .filter_map(|event| match event {
            Event::Appended(message) => Some(message),
            _ => None,
        })
        .collect();
    assert!(
        matches!(appended[0], Message::User { content } if matches!(
            content.as_slice(),
            [ContentBlock::ToolResult { tool_use_id, is_error: true, .. }] if tool_use_id == "lost"
        )),
        "{appended:?}"
    );
    // The repair and the prompt are separate messages, merged only in the request.
    let request = &harness.model.requests()[0];
    assert_eq!(request.messages.len(), 3);
    assert_eq!(harness.agent.messages().len(), 5);
}

/// A reply whose request held `prompt` tokens.
fn sized(
    content: Vec<ContentBlock>,
    stop_reason: StopReason,
    prompt: u64,
) -> prometheus_ai::Response {
    let mut response = reply(content, stop_reason);
    response.usage.input = prompt;
    response
}

fn compacting(replies: Vec<prometheus_ai::Response>, history: Vec<Message>, limit: u64) -> Harness {
    build(
        Mode::WorkspaceWrite,
        Verdict::Allow,
        replies,
        history,
        Some(limit),
    )
}

#[test]
fn a_full_context_says_it_is_compacting_before_it_does() {
    let replies = vec![
        sized(
            vec![call("a", "look", json!({}))],
            StopReason::ToolUse,
            1_000,
        ),
        reply(
            vec![text("<summary>Looked once.</summary>")],
            StopReason::EndTurn,
        ),
        reply(vec![text("Done.")], StopReason::EndTurn),
    ];
    let mut harness = compacting(replies, Vec::new(), 500);
    let (events, _) = run(&mut harness);

    let said = events.iter().position(|event| {
        matches!(event, Event::Notice(text)
            if text.contains("1000 tokens") && text.contains("500-token limit") && text.contains("compacting"))
    });
    let compacted = events
        .iter()
        .position(|event| matches!(event, Event::Compacted { .. }));
    assert!(said.is_some(), "the operator is told: {events:?}");
    assert!(said < compacted, "and told before it is done");
    assert_eq!(
        events
            .iter()
            .filter(|event| matches!(event, Event::Notice(text) if text.contains("compacting")))
            .count(),
        1,
        "once"
    );
}

#[test]
fn a_full_context_is_compacted_between_tool_rounds() {
    let replies = vec![
        sized(
            vec![call("a", "look", json!({}))],
            StopReason::ToolUse,
            1_000,
        ),
        reply(
            vec![text("<summary>Looked once; found nothing.</summary>")],
            StopReason::EndTurn,
        ),
        reply(vec![text("Done.")], StopReason::EndTurn),
    ];
    let mut harness = compacting(replies, Vec::new(), 500);
    let (events, outcome) = run(&mut harness);

    assert_eq!(outcome.turns, 2, "the summarization request is not a turn");
    let compacted = events.iter().find_map(|event| match event {
        Event::Compacted {
            replaced,
            prompt_tokens,
            ..
        } => Some((*replaced, *prompt_tokens)),
        _ => None,
    });
    assert_eq!(compacted, Some((3, 1_000)));
    let requests = harness.model.requests();
    let Some(Message::User { content }) = requests[1].messages.last() else {
        panic!("the summarization request ends with a user turn");
    };
    assert!(
        matches!(content.last(), Some(ContentBlock::Text { text }) if text.starts_with("Summarize the transcript")),
        "{content:?}"
    );
    assert_eq!(
        requests[1].tools, requests[0].tools,
        "same tools, so the cache holds"
    );
    assert_eq!(requests[2].messages.len(), 1, "{:?}", requests[2].messages);
    let Message::User { content } = &requests[2].messages[0] else {
        panic!("the summary is a user message");
    };
    let ContentBlock::Text { text } = &content[0] else {
        panic!("the summary is text");
    };
    assert!(text.contains("Looked once; found nothing."), "{text}");
    assert!(
        text.ends_with("Continue the task from where it stands."),
        "{text}"
    );
}

#[test]
fn a_before_compact_hook_says_what_the_summary_must_keep() {
    let replies = vec![
        sized(
            vec![call("a", "look", json!({}))],
            StopReason::ToolUse,
            1_000,
        ),
        reply(
            vec![text("<summary>Looked once; found nothing.</summary>")],
            StopReason::EndTurn,
        ),
        reply(vec![text("Done.")], StopReason::EndTurn),
    ];
    let keep = Arc::new(Keep {
        reasons: Mutex::new(Vec::new()),
    });
    let hook: Arc<dyn Hooks> = Arc::clone(&keep) as _;
    let mut harness = compacting(replies, Vec::new(), 500).hooked(hook);
    let (events, _outcome) = run(&mut harness);

    assert_eq!(
        *keep.reasons.lock().expect("reasons"),
        ["full"],
        "the hook is told why the compaction runs"
    );
    assert!(
        events
            .iter()
            .any(|event| matches!(event, Event::Compacted { .. })),
        "a hook that says something does not stop the compaction: {events:?}"
    );
    let requests = harness.model.requests();
    let Some(Message::User { content }) = requests[1].messages.last() else {
        panic!("the summarization request ends with a user turn");
    };
    let Some(ContentBlock::Text { text }) = content.last() else {
        panic!("the instruction is the last block");
    };
    assert!(text.starts_with("Summarize the transcript"), "{text}");
    assert!(
        text.ends_with("in particular:\nthe parser test is still failing"),
        "the hook's words ride with the instruction: {text}"
    );
}

#[test]
fn session_start_runs_once_and_its_note_precedes_the_first_prompt() {
    let hook = Arc::new(Lifecycle {
        starts: Mutex::new(Vec::new()),
        prompts: Mutex::new(Vec::new()),
    });
    let hook_object: Arc<dyn Hooks> = Arc::clone(&hook) as _;
    let mut harness =
        harness(Mode::WorkspaceWrite, Verdict::Allow, vec![done(), done()]).hooked(hook_object);

    let (_first_events, _first_outcome) = run(&mut harness);
    run(&mut harness);

    assert_eq!(
        *hook.starts.lock().expect("starts"),
        [(
            "scripted".to_owned(),
            harness.agent.context().workspace().to_path_buf()
        )]
    );
    assert_eq!(hook.prompts.lock().expect("prompts").len(), 2);
    assert_eq!(harness.model.requests().len(), 2);
    let first = &harness.model.requests()[0].messages[0];
    let Message::User { content } = first else {
        panic!("a user turn: {first:?}");
    };
    assert!(
        matches!(
            content.as_slice(),
            [
                ContentBlock::Note {
                    source,
                    text: note,
                    turn: true
                },
                ContentBlock::Text { text: prompt },
                ..
            ] if source == "session_start" && note == "working tree inspected" && prompt == "Do the thing."
        ),
        "the session note leads the opening prompt: {content:?}"
    );
    assert!(
        matches!(content.last(), Some(ContentBlock::Note { source, text, turn: true })
            if source == "prompt_submit" && text == "prompt checked"),
        "the prompt note follows the prompt: {content:?}"
    );
}

#[test]
fn a_long_run_that_hardly_reads_the_cache_is_pointed_out_once() {
    let mut replies: Vec<_> = (0..20)
        .map(|index| {
            let mut response = reply(
                vec![call(&format!("c{index}"), "look", json!({"n": index}))],
                StopReason::ToolUse,
            );
            response.usage.input = 60_000;
            response.usage.cache_read = 20_000;
            response
        })
        .collect();
    replies.push(done());
    let mut harness = harness(Mode::WorkspaceWrite, Verdict::Allow, replies);

    let (events, _) = run(&mut harness);
    let notices: Vec<_> = events
        .iter()
        .filter_map(|event| match event {
            Event::Notice(text) if text.contains("prompt caching is poor") => Some(text),
            _ => None,
        })
        .collect();
    assert_eq!(notices.len(), 1, "{notices:?}");
    assert!(
        notices[0].contains("read 25% of a 80k-token prompt"),
        "{notices:?}"
    );
}

fn looping() -> ContentBlock {
    ContentBlock::Thinking {
        thinking: "wait, let me check that again. ".repeat(40),
        signature: None,
    }
}

/// The conversation as text, to look for what must or must not be in it.
fn history(harness: &Harness) -> String {
    format!("{:?}", harness.agent.messages())
}

#[test]
fn a_looping_reply_is_thrown_away_and_asked_for_once_more() {
    let replies = vec![reply(vec![looping()], StopReason::EndTurn), done()];
    let mut harness = harness(Mode::WorkspaceWrite, Verdict::Allow, replies);
    harness.agent.set_repetition_guard(true);

    let (events, _) = run(&mut harness);
    assert_eq!(harness.model.requests().len(), 2);
    assert!(!history(&harness).contains("check that again"));
    assert!(history(&harness).contains("Done."));
    assert!(
        events
            .iter()
            .any(|event| matches!(event, Event::Notice(text) if text.contains("repeating itself")))
    );
}

#[test]
fn a_call_made_before_the_loop_is_kept_with_its_result() {
    let replies = vec![
        reply(
            vec![call("c1", "look", json!({})), looping()],
            StopReason::EndTurn,
        ),
        done(),
    ];
    let mut harness = harness(Mode::WorkspaceWrite, Verdict::Allow, replies);
    harness.agent.set_repetition_guard(true);

    run(&mut harness);
    let history = history(&harness);
    assert!(history.contains("c1"), "{history}");
    assert!(history.contains("ToolResult"), "{history}");
    assert!(!history.contains("check that again"), "{history}");
    assert_eq!(harness.model.requests().len(), 2, "the run goes on");
}

#[test]
fn without_the_guard_a_looping_reply_is_left_alone() {
    let replies = vec![reply(vec![looping()], StopReason::EndTurn), done()];
    let mut harness = harness(Mode::WorkspaceWrite, Verdict::Allow, replies);

    run(&mut harness);
    assert!(history(&harness).contains("check that again"));
}

/// The tips notes the last request carried.
fn tips_in_last_request(harness: &Harness) -> Vec<String> {
    let requests = harness.model.requests();
    let messages = &requests.last().expect("a request").messages;
    messages
        .iter()
        .flat_map(|message| {
            let (Message::User { content } | Message::Assistant { content }) = message;
            content
        })
        .filter_map(|block| match block {
            ContentBlock::Note {
                source,
                text,
                turn: false,
            } if source == "tips" => Some(text.clone()),
            _ => None,
        })
        .collect()
}

#[test]
fn tips_are_shown_once_and_again_when_they_change_or_many_runs_pass() {
    let replies = std::iter::repeat_with(done).take(43).collect();
    let mut harness = harness(Mode::WorkspaceWrite, Verdict::Allow, replies);
    harness.agent.set_tips(Some("first".to_owned()));

    run(&mut harness);
    assert_eq!(tips_in_last_request(&harness), ["first"]);
    run(&mut harness);
    assert_eq!(tips_in_last_request(&harness), ["first"]);

    harness.agent.set_tips(Some("second".to_owned()));
    run(&mut harness);
    assert_eq!(tips_in_last_request(&harness), ["first", "second"]);

    for _ in 1..prometheus_agent::STYLE_REMINDER_RUNS {
        run(&mut harness);
    }
    assert_eq!(tips_in_last_request(&harness), ["first", "second"]);
    run(&mut harness);
    assert_eq!(
        tips_in_last_request(&harness),
        ["first", "second", "second"]
    );
}

#[test]
fn a_resumed_conversation_that_holds_the_tips_is_not_told_again() {
    let history = vec![
        Message::User {
            content: vec![
                text("Earlier."),
                ContentBlock::Note {
                    source: "tips".to_owned(),
                    text: "kept".to_owned(),
                    turn: false,
                },
            ],
        },
        Message::Assistant {
            content: vec![text("Done.")],
        },
    ];
    let mut harness = harness_with(Mode::WorkspaceWrite, Verdict::Allow, vec![done()], history);
    harness.agent.set_tips(Some("kept".to_owned()));

    run(&mut harness);
    assert_eq!(tips_in_last_request(&harness), ["kept"]);
}

#[test]
fn a_compaction_brings_the_tips_back() {
    let history = vec![
        Message::User {
            content: vec![text(&"x".repeat(20_000))],
        },
        Message::Assistant {
            content: vec![text(&"y".repeat(20_000))],
        },
    ];
    let replies = vec![done(), done(), done()];
    let mut harness = harness_with(Mode::WorkspaceWrite, Verdict::Allow, replies, history);
    harness.agent.set_tips(Some("again".to_owned()));
    run(&mut harness);

    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("runtime");
    runtime
        .block_on(harness.agent.compact_now(None, &mut |_| {}))
        .expect("compacted");
    run(&mut harness);

    let requests = harness.model.requests();
    let after = &requests.last().expect("a request").messages;
    assert!(
        !format!("{after:?}").contains("xxxx"),
        "the conversation was summarized"
    );
    assert_eq!(tips_in_last_request(&harness), ["again"]);
}

/// What the model read of `path`, as the `read` tool records it.
fn read_by_model(harness: &Harness, path: &std::path::Path) {
    let bytes = std::fs::read(path).expect("file");
    harness.agent.context().record_read(
        path.to_path_buf(),
        prometheus_agent::FileStamp {
            modified: std::fs::metadata(path).and_then(|m| m.modified()).ok(),
            hash: *blake3::hash(&bytes).as_bytes(),
            text: None,
        },
    );
}

/// The `files` note that leads the operator's message in request number `index`.
fn files_note(harness: &Harness, index: usize) -> Option<String> {
    let requests = harness.model.requests();
    let Some(Message::User { content }) = requests[index]
        .messages
        .iter()
        .rev()
        .find(|message| matches!(message, Message::User { content } if content.iter().any(|block| matches!(block, ContentBlock::Text { .. }))))
    else {
        panic!("no prompt in request {index}");
    };
    content.iter().find_map(|block| match block {
        ContentBlock::Note { source, text, .. } if source == "files" => Some(text.clone()),
        _ => None,
    })
}

#[test]
fn a_file_that_changed_since_it_was_read_is_named_with_the_next_prompt_once() {
    let mut harness = harness(
        Mode::WorkspaceWrite,
        Verdict::Allow,
        vec![done(), done(), done(), done(), done()],
    );
    let notes = harness.dir.path().join("notes.txt");
    let other = harness.dir.path().join("other.txt");
    std::fs::write(&notes, "one\n").expect("write");
    std::fs::write(&other, "same\n").expect("write");
    read_by_model(&harness, &notes);
    read_by_model(&harness, &other);

    run(&mut harness);
    assert_eq!(files_note(&harness, 0), None, "nothing changed yet");

    // Someone saves the file in an editor between prompts.
    std::fs::write(&notes, "two\n").expect("write");
    run(&mut harness);
    let said = files_note(&harness, 1).expect("a note");
    assert!(said.contains("notes.txt"), "{said}");
    assert!(
        !said.contains("other.txt"),
        "the unchanged file is not named: {said}"
    );

    run(&mut harness);
    assert_eq!(
        files_note(&harness, 2),
        None,
        "told once, not with every prompt"
    );

    // The model's own write is stamped as it makes it, so it is no news.
    std::fs::write(&notes, "three, by an edit\n").expect("write");
    read_by_model(&harness, &notes);
    run(&mut harness);
    assert_eq!(
        files_note(&harness, 3),
        None,
        "{:?}",
        files_note(&harness, 3)
    );

    // But a later change under the model is.
    std::fs::write(&notes, "four, by someone else\n").expect("write");
    run(&mut harness);
    assert!(files_note(&harness, 4).is_some_and(|said| said.contains("notes.txt")));
}

#[test]
fn a_deleted_file_the_model_read_is_named_as_gone() {
    let mut harness = harness(Mode::WorkspaceWrite, Verdict::Allow, vec![done()]);
    let old = harness.dir.path().join("old.txt");
    std::fs::write(&old, "x\n").expect("write");
    read_by_model(&harness, &old);
    std::fs::remove_file(&old).expect("remove");
    run(&mut harness);
    let said = files_note(&harness, 0).expect("a note");
    assert!(said.contains("no longer there: old.txt"), "{said}");
}

#[test]
fn prompt_submit_hook_fires_for_each_user_prompt_and_is_not_a_new_turn() {
    let hook = Arc::new(Lifecycle {
        starts: Mutex::new(Vec::new()),
        prompts: Mutex::new(Vec::new()),
    });
    let hook_object: Arc<dyn Hooks> = Arc::clone(&hook) as _;
    let mut harness =
        harness(Mode::WorkspaceWrite, Verdict::Allow, vec![done()]).hooked(hook_object);
    let (events, _) = run(&mut harness);
    let appended = events
        .iter()
        .filter(|event| matches!(event, Event::Appended(Message::User { .. })))
        .count();
    assert_eq!(appended, 1, "the note is attached to the user's turn");
    assert_eq!(hook.prompts.lock().expect("prompts").len(), 1);
}

#[test]
fn session_start_hooks_do_not_run_for_subagents() {
    let subagent = Arc::new(Scripted::new([reply(
        vec![text("Found it in src/parse.rs:41.")],
        StopReason::EndTurn,
    )]));
    let model = Arc::new(Scripted::new([
        reply(
            vec![call(
                "t1",
                "task",
                json!({"prompt": "Find the parser bugs.", "description": "parser bugs", "mode": "read", "background": false}),
            )],
            StopReason::ToolUse,
        ),
        done(),
    ]));
    let (_dir, agent, _change, _jobs) = with_subagent_scripts(&model, vec![Arc::clone(&subagent)]);
    let hook = Arc::new(Lifecycle {
        starts: Mutex::new(Vec::new()),
        prompts: Mutex::new(Vec::new()),
    });
    let mut agent = agent.with_hooks(Arc::clone(&hook) as _);
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("runtime");
    runtime
        .block_on(agent.run("Find the parser bugs.", &mut |_| {}))
        .expect("run");
    assert_eq!(
        hook.starts.lock().expect("starts").len(),
        1,
        "only the main agent's own run fires it, once, not each subagent's"
    );
    let asked = subagent.requests();
    assert!(
        !asked[0].messages.iter().any(|message| {
            matches!(message, Message::User { content }
                if content.iter().any(|block| matches!(block, ContentBlock::Note { source, .. } if source == "session_start")))
        }),
        "the subagent's request carries no session_start note: {:?}",
        asked[0].messages
    );
}

/// Lifecycle hook that records inputs and adds one note at each boundary.
#[derive(Default)]
struct Lifecycle {
    starts: Mutex<Vec<(String, std::path::PathBuf)>>,
    prompts: Mutex<Vec<(String, String)>>,
}

impl Hooks for Lifecycle {
    fn session_start(&self, workspace: std::path::PathBuf, model: String) -> BoxFuture<'_, Check> {
        Box::pin(async move {
            self.starts.lock().expect("starts").push((model, workspace));
            Check::Say("working tree inspected".to_owned())
        })
    }

    fn prompt_submit(&self, workspace: std::path::PathBuf, prompt: String) -> BoxFuture<'_, Check> {
        Box::pin(async move {
            self.prompts
                .lock()
                .expect("prompts")
                .push((workspace.display().to_string(), prompt));
            Check::Say("prompt checked".to_owned())
        })
    }
}

#[test]
fn a_resumed_conversation_is_compacted_before_the_new_prompt() {
    let history = vec![
        Message::user_text("Earlier question."),
        Message::Assistant {
            content: vec![text("Earlier answer.")],
        },
    ];
    let replies = vec![
        reply(
            vec![text("<summary>Asked and answered once.</summary>")],
            StopReason::EndTurn,
        ),
        reply(vec![text("Done.")], StopReason::EndTurn),
    ];
    let mut harness = compacting(replies, history, 500);
    harness.agent = harness.agent.with_prompt_tokens(900);
    run(&mut harness);

    let requests = harness.model.requests();
    assert_eq!(
        requests[1].messages.len(),
        1,
        "summary and prompt merge into one user turn"
    );
    let Message::User { content } = &requests[1].messages[0] else {
        panic!("a user turn");
    };
    assert!(
        matches!(&content[0], ContentBlock::Text { text } if text.contains("Asked and answered once.") && !text.contains("Continue the task"))
    );
    assert!(matches!(&content[1], ContentBlock::Text { text } if text == "Do the thing."));
}

#[test]
fn a_failed_summary_keeps_the_conversation() {
    let replies = vec![
        sized(
            vec![call("a", "look", json!({}))],
            StopReason::ToolUse,
            1_000,
        ),
        reply(vec![text("")], StopReason::MaxTokens),
        reply(vec![text("Done.")], StopReason::EndTurn),
    ];
    let mut harness = compacting(replies, Vec::new(), 500);
    let (events, _) = run(&mut harness);

    assert!(events.iter().any(
        |event| matches!(event, Event::Notice(notice) if notice.contains("no usable summary"))
    ));
    assert!(
        !events
            .iter()
            .any(|event| matches!(event, Event::Compacted { .. }))
    );
    assert_eq!(
        harness.model.requests()[2].messages.len(),
        3,
        "the full conversation is kept"
    );
}

/// A mind with queued notes, a list of tools to stop, and one extra tool.
#[derive(Default)]
struct Watcher {
    notes: Mutex<Vec<&'static str>>,
    stop: Vec<&'static str>,
    seen: Mutex<Vec<String>>,
    finished: Mutex<Vec<(String, bool)>>,
    extra: Option<Arc<Probe>>,
    /// Todo items that stay open, however many times the model is sent back to them.
    open: Vec<&'static str>,
}

impl prometheus_agent::Mind for Watcher {
    fn open_todos(&self) -> Vec<String> {
        self.open.iter().map(|text| (*text).to_owned()).collect()
    }

    fn observe(&self, event: &Event) {
        let kind = match event {
            Event::ToolStarted { name, .. } => format!("started {name}"),
            Event::ToolFinished { name, .. } => format!("finished {name}"),
            Event::TurnEnded { .. } => "turn".to_owned(),
            Event::Decision(_) => "decision".to_owned(),
            Event::Appended(Message::User { .. }) => "user".to_owned(),
            Event::Appended(Message::Assistant { .. }) => "assistant".to_owned(),
            other => format!("{other:?}"),
        };
        self.seen.lock().expect("lock").push(kind);
    }

    fn guard(&self, call: &prometheus_ai::ToolCall, read_only: bool) -> Option<String> {
        self.stop.contains(&call.name.as_str()).then(|| {
            format!(
                "Stopped by the guard ({}).",
                if read_only { "read-only" } else { "writes" }
            )
        })
    }

    fn finished(&self, finished: &prometheus_agent::Finished<'_>) {
        self.finished
            .lock()
            .expect("lock")
            .push((finished.call.name.clone(), finished.ran));
    }

    fn note(&self) -> Option<prometheus_agent::Note> {
        let mut notes = self.notes.lock().expect("lock");
        (!notes.is_empty()).then(|| prometheus_agent::Note {
            source: "test".to_owned(),
            text: notes.remove(0).to_owned(),
            turn: true,
        })
    }

    fn tools(&self) -> Vec<Arc<dyn Tool>> {
        self.extra
            .iter()
            .map(|probe| Arc::clone(probe) as Arc<dyn Tool>)
            .collect()
    }
}

fn watched(watcher: Watcher, replies: Vec<prometheus_ai::Response>) -> (Harness, Arc<Watcher>) {
    let mut harness = harness(Mode::WorkspaceWrite, Verdict::Allow, replies);
    let watcher = Arc::new(watcher);
    harness.agent = std::mem::replace(
        &mut harness.agent,
        build(
            Mode::WorkspaceWrite,
            Verdict::Allow,
            Vec::new(),
            Vec::new(),
            None,
        )
        .agent,
    )
    .with_mind(Arc::clone(&watcher) as _);
    (harness, watcher)
}

fn last_turn(request: &prometheus_ai::Request) -> Vec<ContentBlock> {
    match request.messages.last() {
        Some(Message::User { content }) => content.clone(),
        other => panic!("the request ends with {other:?}"),
    }
}

#[test]
fn a_run_that_would_stop_with_todos_open_is_sent_back_to_them_twice_and_then_let_go() {
    let replies = vec![done(), done(), done(), done()];
    let watcher = Watcher {
        open: vec!["write the tests", "update the README"],
        ..Watcher::default()
    };
    let (mut harness, _watcher) = watched(watcher, replies);
    let (_events, outcome) = run(&mut harness);

    let requests = harness.model.requests();
    assert_eq!(
        requests.len(),
        3,
        "the first reply and the two replies to the nudges, then it ends"
    );
    assert!(matches!(outcome.end, prometheus_agent::End::Done { .. }));
    let nudge = last_turn(&requests[1]);
    let [ContentBlock::Note { source, text, .. }] = nudge.as_slice() else {
        panic!("the second request ends with the todos note, not {nudge:?}");
    };
    assert_eq!(source, "todos");
    assert!(
        text.contains("2 items not done")
            && text.contains("- write the tests")
            && text.contains("- update the README"),
        "{text}"
    );
}

#[test]
fn a_reply_that_ends_on_the_step_it_announced_is_sent_back_three_times_then_let_go_when_asked_to() {
    let announce = || {
        reply(
            vec![text("The build is green. Now I'll run the tests.")],
            StopReason::EndTurn,
        )
    };
    let mut harness = harness(
        Mode::WorkspaceWrite,
        Verdict::Allow,
        vec![announce(), announce(), announce(), announce(), announce()],
    );
    harness.agent.set_nudge_replies(true);
    run(&mut harness);
    let requests = harness.model.requests();
    assert_eq!(requests.len(), 4, "the first reply and three nudges");
    let nudge = last_turn(&requests[1]);
    let [ContentBlock::Note { source, text, .. }] = nudge.as_slice() else {
        panic!("the second request ends with a note, not {nudge:?}");
    };
    assert_eq!(source, "habits");
    assert!(text.contains("without doing it"), "{text}");
}

#[test]
fn a_question_an_answer_or_an_invitation_is_not_sent_back() {
    for words in [
        "Shall I run the tests now?",
        "All three files are changed and the build is green.",
        "That is the fix. Let me know if you want it explained.",
        "Understood, I will not write there.",
        "I will not touch that file.",
        // An empty first reply is not here: it is asked for again, as a reply that did not
        // arrive (`an_empty_reply_is_asked_for_again_with_a_note`).
    ] {
        let mut harness = harness(
            Mode::WorkspaceWrite,
            Verdict::Allow,
            vec![reply(vec![text(words)], StopReason::EndTurn), done()],
        );
        run(&mut harness);
        assert_eq!(harness.model.requests().len(), 1, "{words:?}");
    }
}

#[test]
fn a_finished_list_does_not_hold_the_run() {
    let (mut harness, _watcher) = watched(Watcher::default(), vec![done(), done()]);
    run(&mut harness);
    assert_eq!(harness.model.requests().len(), 1);
}

#[test]
fn the_mind_adds_at_most_one_note_per_request_after_the_users_turn() {
    let replies = vec![
        reply(vec![call("a", "look", json!({}))], StopReason::ToolUse),
        done(),
    ];
    let watcher = Watcher {
        notes: Mutex::new(vec!["first", "second", "third"]),
        ..Watcher::default()
    };
    let (mut harness, watcher) = watched(watcher, replies);
    let (events, _) = run(&mut harness);

    let requests = harness.model.requests();
    let note = |text: &str| ContentBlock::Note {
        source: "test".to_owned(),
        text: text.to_owned(),
        turn: true,
    };
    let first = last_turn(&requests[0]);
    assert_eq!(first, vec![self::text("Do the thing."), note("first")]);
    let second = last_turn(&requests[1]);
    assert!(matches!(second[0], ContentBlock::ToolResult { .. }));
    assert_eq!(second[1], note("second"));
    assert_eq!(second.len(), 2);
    assert_eq!(*watcher.notes.lock().expect("lock"), vec!["third"]);
    assert_eq!(
        events
            .iter()
            .filter(
                |event| matches!(event, Event::Appended(Message::User { content })
                if matches!(content.as_slice(), [ContentBlock::Note { .. }]))
            )
            .count(),
        2,
        "each note is its own appended message, so the history stays append-only"
    );
}

#[test]
fn a_guard_stops_a_call_with_its_reason() {
    let replies = vec![
        reply(
            vec![call("a", "change", json!({})), call("b", "look", json!({}))],
            StopReason::ToolUse,
        ),
        done(),
    ];
    let watcher = Watcher {
        stop: vec!["change"],
        ..Watcher::default()
    };
    let (mut harness, watcher) = watched(watcher, replies);
    run(&mut harness);

    let results = results(&harness);
    assert_eq!(
        results[0],
        (
            "a".to_owned(),
            "Stopped by the guard (writes).".to_owned(),
            true
        )
    );
    assert!(!results[1].2, "other calls still run");
    assert_eq!(
        *watcher.finished.lock().expect("lock"),
        vec![("change".to_owned(), false), ("look".to_owned(), true)]
    );
}

#[test]
fn the_mind_sees_events_but_no_deltas() {
    let replies = vec![
        reply(vec![call("a", "look", json!({}))], StopReason::ToolUse),
        done(),
    ];
    let (mut harness, watcher) = watched(Watcher::default(), replies);
    run(&mut harness);

    assert_eq!(
        *watcher.seen.lock().expect("lock"),
        [
            "user",
            "Requested",
            "turn",
            "assistant",
            "started look",
            "decision",
            "finished look",
            "user",
            "Requested",
            "turn",
            "assistant"
        ]
    );
}

#[test]
fn mind_tools_follow_the_agents_own_and_run() {
    let replies = vec![
        reply(vec![call("a", "look", json!({}))], StopReason::ToolUse),
        done(),
    ];
    let watcher = Watcher {
        extra: Some(Arc::new(Probe {
            read_only: true,
            ..Probe::default()
        })),
        ..Watcher::default()
    };
    let (mut harness, _) = watched(watcher, replies);
    run(&mut harness);

    let names: Vec<String> = harness.model.requests()[0]
        .tools
        .iter()
        .map(|tool| tool.name.clone())
        .collect();
    assert_eq!(names, ["look", "change", "look"]);
}

/// Builds subagents on the scripted model, as the session's spawner does on real ones.
///
/// A subagent gets the model's replies from its own queue when one is set: a script shared with
/// the main agent leaves the two taking each other's replies, and what a test then sees depends on
/// which run happens to ask first.
struct TestSpawner {
    model: Arc<Scripted>,
    /// What the subagents answer with, one queue per subagent built in turn; empty falls back to
    /// `model`, the main agent's script, as a session with one script does.
    subagents: Vec<Arc<Scripted>>,
    /// How many subagents have been built, so each takes its own script.
    built: std::sync::atomic::AtomicUsize,
    tools: Vec<Arc<dyn Tool>>,
    approver: Arc<dyn Approver>,
    config: Config,
    background: Option<Arc<TestJobs>>,
}

impl prometheus_agent::Spawner for TestSpawner {
    fn build(
        &self,
        spawn: &prometheus_agent::Spawn,
        context: Context,
    ) -> Result<(Agent, String), String> {
        let spec = match spawn.model.as_deref() {
            None | Some("test/scripted") => "test/scripted".to_owned(),
            Some(other) => {
                return Err(format!(
                    "There is no model `{other}`. The models: test/scripted."
                ));
            }
        };
        let config =
            prometheus_agent::subagent_config(&self.config, &spawn.brief, "scripted".to_owned());
        let approver = prometheus_agent::asking(Arc::clone(&self.approver), &spawn.label);
        let built = self.built.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        let model = self
            .subagents
            .get(built)
            .map_or_else(|| Arc::clone(&self.model), Arc::clone);
        let agent = Agent::new(model as _, self.tools.clone(), approver, context, config);
        Ok((agent, spec))
    }

    fn models(&self) -> Vec<prometheus_agent::ModelChoice> {
        vec![prometheus_agent::ModelChoice {
            spec: "test/scripted".to_owned(),
            window: 128 * 1024,
            window_known: true,
            images: Some(false),
            efforts: Vec::new(),
            ready: true,
            current: true,
        }]
    }

    fn agent_types(&self) -> Vec<prometheus_agent::AgentType> {
        vec![prometheus_agent::AgentType {
            name: "isolating".to_owned(),
            description: "Works in a worktree of its own".to_owned(),
            model: None,
            effort: None,
            mode: None,
            tools: None,
            isolated: true,
            deny_commands: Vec::new(),
            deny_paths: Vec::new(),
            brief: "Work apart.".to_owned(),
            path: std::path::PathBuf::from("isolating.md"),
        }]
    }

    fn background(&self) -> Option<Arc<dyn prometheus_agent::Background>> {
        self.background
            .clone()
            .map(|jobs| jobs as Arc<dyn prometheus_agent::Background>)
    }
}

/// Background work, as the session's jobs track it.
#[derive(Default)]
struct TestJobs {
    tracked: Mutex<Vec<Tracked>>,
}

/// What the session was told about one tracked piece of background work.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Tracked {
    label: String,
    /// Whether it may change files.
    writes: bool,
    /// How it ended.
    ended: Option<bool>,
}

impl prometheus_agent::Background for TestJobs {
    fn track(
        &self,
        label: &str,
        _output: std::path::PathBuf,
        _stop: tokio_util::sync::CancellationToken,
        writes: bool,
    ) -> u32 {
        let mut tracked = self.tracked.lock().expect("lock");
        tracked.push(Tracked {
            label: label.to_owned(),
            writes,
            ended: None,
        });
        u32::try_from(tracked.len()).expect("few")
    }

    fn ended(&self, id: u32, ok: bool) {
        self.tracked.lock().expect("lock")[usize::try_from(id).expect("small") - 1].ended =
            Some(ok);
    }
}

/// An agent with a `task` tool whose subagents share `model` with it.
fn with_subagents(model: &Arc<Scripted>) -> (tempfile::TempDir, Agent, Arc<Probe>) {
    let (dir, agent, change, _) = with_subagents_in_background(model);
    (dir, agent, change)
}

/// [`with_subagents`], with background work tracked.
fn with_subagents_in_background(
    model: &Arc<Scripted>,
) -> (tempfile::TempDir, Agent, Arc<Probe>, Arc<TestJobs>) {
    with_subagent_scripts(model, Vec::new())
}

/// [`with_subagents_in_background`], with `subagents` answering for the subagents built in turn:
/// each takes the next script, so a subagent's replies never come out of the main agent's queue.
fn with_subagent_scripts(
    model: &Arc<Scripted>,
    subagents: Vec<Arc<Scripted>>,
) -> (tempfile::TempDir, Agent, Arc<Probe>, Arc<TestJobs>) {
    with_subagent_scripts_at(model, subagents, 0)
}

/// [`with_subagent_scripts`], for an agent that is itself `depth` levels down.
fn with_subagent_scripts_at(
    model: &Arc<Scripted>,
    subagents: Vec<Arc<Scripted>>,
    depth: u8,
) -> (tempfile::TempDir, Agent, Arc<Probe>, Arc<TestJobs>) {
    let dir = outside_a_repository();
    let policy = Policy::new(Mode::WorkspaceWrite, dir.path(), true).expect("policy");
    let mut context = Context::new(policy, dir.path().join(".output"));
    context.depth = depth;
    let look = Arc::new(Probe {
        read_only: true,
        ..Probe::default()
    });
    let change = Arc::new(Probe::default());
    let approver = Arc::new(Answer {
        verdict: Verdict::Allow,
        asked: Mutex::new(Vec::new()),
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
    let base: Vec<Arc<dyn Tool>> =
        vec![look as Arc<dyn Tool>, Arc::clone(&change) as Arc<dyn Tool>];
    let jobs = Arc::new(TestJobs::default());
    let spawner: Arc<dyn prometheus_agent::Spawner> = Arc::new(TestSpawner {
        model: Arc::clone(model),
        subagents,
        built: std::sync::atomic::AtomicUsize::new(0),
        tools: base.clone(),
        approver: Arc::clone(&approver) as _,
        config: config.clone(),
        background: Some(Arc::clone(&jobs)),
    });
    let task = prometheus_agent::TaskTool::new(
        Arc::clone(&spawner),
        prometheus_agent::Subagents::default(),
    );
    let mut tools = base;
    tools.push(Arc::new(task));
    tools.push(Arc::new(prometheus_agent::ModelsTool::new(spawner)));
    let agent = Agent::new(
        Arc::clone(model) as _,
        tools,
        approver as _,
        context,
        config,
    );
    (dir, agent, change, jobs)
}

/// The first result in the last turn of `request`.
fn first_result(request: &prometheus_ai::Request) -> (String, bool) {
    let Some(Message::User { content }) = request.messages.last() else {
        panic!("a user turn");
    };
    content
        .iter()
        .find_map(|block| match block {
            ContentBlock::ToolResult {
                content, is_error, ..
            } => Some((content.clone(), *is_error)),
            _ => None,
        })
        .expect("a tool result")
}

#[test]
fn a_subagent_reads_but_cannot_change_and_reports_back() {
    // Main agent and subagent share the scripted model, so its replies alternate between them.
    let model = Arc::new(Scripted::new([
        reply(
            vec![call(
                "t",
                "task",
                json!({"prompt": "Where is the config parsed?", "description": "config parsing", "mode": "read", "background": false}),
            )],
            StopReason::ToolUse,
        ),
        reply(
            vec![
                call("s1", "look", json!({})),
                call("s2", "change", json!({"write": "a.rs"})),
            ],
            StopReason::ToolUse,
        ),
        reply(
            vec![text("It is parsed in src/config.rs:12.")],
            StopReason::EndTurn,
        ),
        done(),
    ]));
    let (_dir, mut agent, change) = with_subagents(&model);
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("runtime");
    runtime
        .block_on(agent.run("Find the config parsing.", &mut |_| {}))
        .expect("run");

    let requests = model.requests();
    assert_eq!(requests.len(), 4);
    // The subagent's conversation starts fresh, with its brief in the system prompt.
    assert_eq!(requests[1].messages.len(), 1);
    assert!(
        requests[1]
            .system
            .iter()
            .any(|section| section.contains("You are a subagent"))
    );
    let (report, is_error) = first_result(&requests[3]);
    assert!(!is_error, "{report}");
    assert!(
        report.starts_with("It is parsed in src/config.rs:12."),
        "{report}"
    );
    assert!(
        report.contains("[subagent: 2 replies, 2 tool calls"),
        "{report}"
    );
    assert_eq!(
        change.max_running.load(Ordering::SeqCst),
        0,
        "the write was refused"
    );
    let Some(Message::User { content }) = requests[2].messages.last() else {
        panic!("a user turn");
    };
    assert!(
        content.iter().any(|block| matches!(block,
        ContentBlock::ToolResult { content, is_error: true, .. } if content.contains("read-only")))
    );
}

#[test]
fn a_subagent_that_ends_without_a_report_is_asked_for_one_and_its_answer_is_the_report() {
    // Its script holds the subagent's replies alone: the shift returns t1 and t2 to it, so the
    // main agent's four replies are t0, t3, t4 and t5.
    let subagent = Arc::new(Scripted::new([
        reply(Vec::new(), StopReason::EndTurn),
        reply(
            vec![text("Bugs are in src/parse.rs:41.")],
            StopReason::EndTurn,
        ),
    ]));
    let model = Arc::new(Scripted::new([
        reply(
            vec![call(
                "t1",
                "task",
                json!({"prompt": "Find the parser bugs.", "description": "parser bugs", "mode": "read", "background": false}),
            )],
            StopReason::ToolUse,
        ),
        done(),
        done(),
        done(),
    ]));
    let (_dir, mut agent, _change, _jobs) =
        with_subagent_scripts(&model, vec![Arc::clone(&subagent)]);
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("runtime");
    runtime
        .block_on(agent.run("Find the parser bugs.", &mut |_| {}))
        .expect("run");

    let asked = subagent.requests();
    assert_eq!(asked.len(), 2, "one nudge, then the report");
    let Some(Message::User { content }) = asked[1].messages.last() else {
        panic!("a user turn");
    };
    assert!(
        content.iter().any(|block| matches!(block,
            ContentBlock::Note { source, text, .. }
                if source == "report" && text.contains("Write the report now"))),
        "the nudge says the report is missing: {content:?}"
    );

    let (report, is_error) = first_result(&model.requests()[1]);
    assert!(!is_error, "{report}");
    assert!(
        report.starts_with("Bugs are in src/parse.rs:41."),
        "{report}"
    );
}

#[test]
fn a_subagent_that_still_has_no_report_after_the_nudge_is_an_error() {
    let subagent = Arc::new(Scripted::new([
        reply(Vec::new(), StopReason::EndTurn),
        reply(Vec::new(), StopReason::EndTurn),
    ]));
    let model = Arc::new(Scripted::new([
        reply(
            vec![call(
                "t1",
                "task",
                json!({"prompt": "Find the parser bugs.", "description": "parser bugs", "mode": "read", "background": false}),
            )],
            StopReason::ToolUse,
        ),
        done(),
        done(),
    ]));
    let (_dir, mut agent, _change, _jobs) =
        with_subagent_scripts(&model, vec![Arc::clone(&subagent)]);
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("runtime");
    runtime
        .block_on(agent.run("Find the parser bugs.", &mut |_| {}))
        .expect("run");

    assert_eq!(
        subagent.requests().len(),
        2,
        "asked once, and not pushed past that"
    );
    let (report, is_error) = first_result(&model.requests()[1]);
    assert!(is_error, "{report}");
    assert!(report.contains("without a report"), "{report}");
}

#[test]
fn a_main_agent_that_ends_without_text_after_working_is_asked_to_say_so() {
    let model = Arc::new(Scripted::new([
        reply(vec![call("r", "look", json!({}))], StopReason::ToolUse),
        reply(Vec::new(), StopReason::EndTurn),
        done(),
    ]));
    let (_dir, mut agent, _change) = with_subagents(&model);
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("runtime");
    let outcome = runtime
        .block_on(agent.run("Do the thing.", &mut |_| {}))
        .expect("run");
    assert!(matches!(outcome.end, End::Done { .. }));
    assert_eq!(
        model.requests().len(),
        3,
        "the call, the empty reply, and the answer it was asked for"
    );
}

#[test]
fn a_main_agent_that_keeps_ending_without_text_after_working_still_ends_the_run() {
    let model = Arc::new(Scripted::new([
        reply(vec![call("r", "look", json!({}))], StopReason::ToolUse),
        reply(Vec::new(), StopReason::EndTurn),
        reply(Vec::new(), StopReason::EndTurn),
        reply(Vec::new(), StopReason::EndTurn),
        reply(Vec::new(), StopReason::EndTurn),
        done(),
    ]));
    let (_dir, mut agent, _change) = with_subagents(&model);
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("runtime");
    let outcome = runtime
        .block_on(agent.run("Do the thing.", &mut |_| {}))
        .expect("run");
    assert!(matches!(outcome.end, End::Done { .. }));
    assert_eq!(
        model.requests().len(),
        5,
        "the call, the first empty reply, and three more"
    );
}

/// A hook that says one line must survive every summary, and records why it was asked.
struct Keep {
    reasons: Mutex<Vec<&'static str>>,
}

impl Hooks for Keep {
    fn before_compact(&self, info: CompactInfo) -> BoxFuture<'_, Check> {
        Box::pin(async move {
            self.reasons
                .lock()
                .expect("reasons")
                .push(info.reason.as_str());
            Check::Say("the parser test is still failing".to_owned())
        })
    }
}

/// A hook that promises a report on every `change` call, and keeps it after `delay`, as a
/// language server does once it has thought about an edit.
struct Verdicts {
    delay: Duration,
    report: Option<Report>,
}

impl Hooks for Verdicts {
    fn feedback<'a>(&'a self, finished: Finished<'a>) -> BoxFuture<'a, Check> {
        let check = if finished.call.name == "change" {
            let (keep, promise) = Promise::new("test");
            let (delay, report) = (self.delay, self.report.clone());
            tokio::spawn(async move {
                tokio::time::sleep(delay).await;
                keep.send(report).ok();
            });
            Check::Later(promise)
        } else {
            Check::Pass
        };
        Box::pin(async move { check })
    }
}

fn judged(
    delay: Duration,
    report: Option<Report>,
    replies: Vec<prometheus_ai::Response>,
) -> Harness {
    let mut harness = harness(Mode::WorkspaceWrite, Verdict::Allow, replies);
    harness.agent = std::mem::replace(
        &mut harness.agent,
        build(
            Mode::WorkspaceWrite,
            Verdict::Allow,
            Vec::new(),
            Vec::new(),
            None,
        )
        .agent,
    )
    .with_hooks(Arc::new(Verdicts { delay, report }));
    harness
}

/// Runs `prompt` with the clock paused, so waits take no real time; also returns how long the
/// run took on that clock.
fn run_paused(
    harness: &mut Harness,
    prompt: &str,
) -> (Vec<Event>, prometheus_agent::RunOutcome, Duration) {
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .start_paused(true)
        .build()
        .expect("runtime");
    let mut events = Vec::new();
    let (outcome, took) = runtime.block_on(async {
        let started = tokio::time::Instant::now();
        let outcome = harness
            .agent
            .run(prompt, &mut |event| events.push(event))
            .await
            .expect("run");
        (outcome, started.elapsed())
    });
    (events, outcome, took)
}

fn notes(blocks: &[ContentBlock]) -> Vec<String> {
    blocks
        .iter()
        .filter_map(|block| match block {
            ContentBlock::Note { source, text, .. } => Some(format!("{source}: {text}")),
            _ => None,
        })
        .collect()
}

#[test]
fn an_edit_returns_before_its_verdict_which_follows_at_the_next_boundary() {
    let replies = vec![
        reply(vec![call("e1", "change", json!({}))], StopReason::ToolUse),
        reply(
            vec![call("l1", "look", json!({"sleep_ms": 200}))],
            StopReason::ToolUse,
        ),
        done(),
    ];
    let mut harness = judged(
        Duration::from_millis(50),
        Some(Report::urgent("error: mismatched types")),
        replies,
    );
    let (_, outcome, _) = run_paused(&mut harness, "Do the thing.");

    assert_eq!(outcome.turns, 3, "the verdict needed no reply of its own");
    let requests = harness.model.requests();
    let second = last_turn(&requests[1]);
    assert!(
        notes(&second).is_empty(),
        "the edit's result went back before the verdict: {second:?}"
    );
    let ContentBlock::ToolResult { content, .. } = &second[0] else {
        panic!("the edit's result: {second:?}");
    };
    assert!(!content.contains("mismatched"), "{content}");
    assert_eq!(
        notes(&last_turn(&requests[2])),
        vec!["test: error: mismatched types".to_owned()],
        "it arrived while the next call ran, and went in at the boundary"
    );
}

#[test]
fn an_urgent_verdict_on_the_last_edit_gets_a_reply_before_the_run_ends() {
    let replies = vec![
        reply(vec![call("e1", "change", json!({}))], StopReason::ToolUse),
        done(),
        done(),
    ];
    let mut harness = judged(
        Duration::from_millis(50),
        Some(Report::urgent("error: mismatched types")),
        replies,
    );
    let (events, outcome, took) = run_paused(&mut harness, "Do the thing.");

    assert_eq!(outcome.turns, 3);
    assert!(matches!(outcome.end, End::Done { .. }));
    let requests = harness.model.requests();
    assert_eq!(requests.len(), 3);
    assert_eq!(
        last_turn(&requests[2]),
        vec![ContentBlock::Note {
            source: "test".to_owned(),
            text: "error: mismatched types".to_owned(),
            turn: false,
        }]
    );
    assert!(
        events
            .iter()
            .any(|event| matches!(event, Event::Awaiting { sources } if sources == &["test"]))
    );
    assert!(
        events.iter().any(|event| matches!(event,
            Event::Appended(Message::User { content }) if !notes(content).is_empty())),
        "the note is appended, so it is persisted and shown"
    );
    assert!(
        took < LATE_WAIT,
        "it waited only until the verdict came: {took:?}"
    );
}

#[test]
fn a_calm_verdict_at_the_end_only_tells_the_operator() {
    let replies = vec![
        reply(vec![call("e1", "change", json!({}))], StopReason::ToolUse),
        done(),
        done(),
    ];
    let mut harness = judged(
        Duration::from_millis(50),
        Some(Report::calm("no problems now")),
        replies,
    );
    let (events, outcome, _) = run_paused(&mut harness, "Do the thing.");

    assert_eq!(outcome.turns, 2, "good news needs no reply");
    assert_eq!(harness.model.requests().len(), 2);
    assert!(
        events
            .iter()
            .any(|event| matches!(event, Event::Notice(text) if text == "test: no problems now"))
    );
}

#[test]
fn a_verdict_with_nothing_to_say_ends_the_wait_at_once() {
    let replies = vec![
        reply(vec![call("e1", "change", json!({}))], StopReason::ToolUse),
        done(),
    ];
    let mut harness = judged(Duration::from_millis(50), None, replies);
    let (_, outcome, took) = run_paused(&mut harness, "Do the thing.");

    assert_eq!(outcome.turns, 2);
    assert!(
        took < Duration::from_millis(500),
        "no waiting out the limit: {took:?}"
    );
}

#[test]
fn a_slow_verdict_is_waited_for_a_bounded_time_and_heard_in_the_next_run() {
    let replies = vec![
        reply(vec![call("e1", "change", json!({}))], StopReason::ToolUse),
        done(),
        done(),
    ];
    let mut harness = judged(LATE_WAIT * 2, Some(Report::urgent("error: late")), replies);
    // One runtime for both runs: the verdict is worked out in a task of its own.
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .start_paused(true)
        .build()
        .expect("runtime");
    runtime.block_on(async {
        let started = tokio::time::Instant::now();
        let outcome = harness
            .agent
            .run("Do the thing.", &mut |_| {})
            .await
            .expect("run");
        let took = started.elapsed();
        assert_eq!(outcome.turns, 2);
        assert!(took >= LATE_WAIT && took < LATE_WAIT * 2, "{took:?}");
        // The next run starts after the verdict came: it goes in with the new prompt.
        tokio::time::sleep(LATE_WAIT * 2).await;
        harness
            .agent
            .run("And now?", &mut |_| {})
            .await
            .expect("run");
    });
    let requests = harness.model.requests();
    let first_of_next = last_turn(&requests[2]);
    assert_eq!(first_of_next[0], text("And now?"));
    assert_eq!(notes(&first_of_next), vec!["test: error: late".to_owned()]);
}

#[test]
fn cancelling_during_the_wait_ends_the_run_promptly() {
    let replies = vec![
        reply(vec![call("e1", "change", json!({}))], StopReason::ToolUse),
        done(),
    ];
    let mut harness = judged(LATE_WAIT * 2, Some(Report::urgent("late")), replies);
    let cancel = harness.agent.cancel_token();
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .start_paused(true)
        .build()
        .expect("runtime");
    let took = runtime.block_on(async {
        tokio::spawn(async move {
            tokio::time::sleep(Duration::from_secs(1)).await;
            cancel.cancel();
        });
        let started = tokio::time::Instant::now();
        harness
            .agent
            .run("Do the thing.", &mut |_| {})
            .await
            .expect("run");
        started.elapsed()
    });
    assert!(took < Duration::from_secs(2), "{took:?}");
    assert_eq!(harness.model.requests().len(), 2);
}

#[test]
fn cancelling_while_a_tool_runs_ends_the_run_without_waiting_for_the_tool() {
    // A tool that would run a minute: the run ends within the grace a tool is given to stop.
    let replies = vec![
        reply(
            vec![call("l1", "look", json!({"sleep_ms": 60_000}))],
            StopReason::ToolUse,
        ),
        done(),
    ];
    let mut harness = harness(Mode::WorkspaceWrite, Verdict::Allow, replies);
    let cancel = harness.agent.cancel_token();
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .start_paused(true)
        .build()
        .expect("runtime");
    let (took, end) = runtime.block_on(async {
        tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(100)).await;
            cancel.cancel();
        });
        let started = tokio::time::Instant::now();
        let outcome = harness.agent.run("Look.", &mut |_| {}).await.expect("run");
        (started.elapsed(), outcome.end)
    });
    assert!(took < Duration::from_secs(1), "{took:?}");
    assert!(matches!(end, End::Cancelled), "{end:?}");
}

#[test]
fn a_model_that_takes_no_images_is_told_one_was_left_out() {
    let history = vec![
        Message::User {
            content: vec![
                text("[attached by the operator: image shot.png · 64×32 · 1 KB]\n"),
                ContentBlock::Image {
                    media_type: "image/png".to_owned(),
                    data: "iVBORw0K".to_owned(),
                },
                text("What is this?"),
            ],
        },
        Message::Assistant {
            content: vec![text("A chart.")],
        },
    ];
    let mut harness = harness_with(Mode::WorkspaceWrite, Verdict::Allow, vec![done()], history);
    harness.agent.set_takes_images(false);
    run(&mut harness);
    let requests = harness.model.requests();
    let Some(Message::User { content }) = requests[0].messages.first() else {
        panic!("the first turn");
    };
    assert_eq!(
        content[1],
        text("(image not sent: scripted takes no images)"),
        "the header still says what it was"
    );
    let kept = harness.agent.messages().iter().any(|message| {
        matches!(message, Message::User { content }
            if content.iter().any(|block| matches!(block, ContentBlock::Image { .. })))
    });
    assert!(
        kept,
        "the conversation keeps the image, for a model that takes them"
    );
}

#[test]
fn a_compaction_asked_for_mid_run_happens_at_the_next_boundary_with_its_focus() {
    let replies = vec![
        reply(
            vec![call("l1", "look", json!({"sleep_ms": 100}))],
            StopReason::ToolUse,
        ),
        reply(
            vec![text("<summary>Looked at the parser.</summary>")],
            StopReason::EndTurn,
        ),
        done(),
    ];
    let mut harness = harness(Mode::WorkspaceWrite, Verdict::Allow, replies);
    let context = harness.agent.context().clone();
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .start_paused(true)
        .build()
        .expect("runtime");
    let mut events = Vec::new();
    runtime.block_on(async {
        // The operator asks while the call runs.
        tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(20)).await;
            context.request_compaction("the parser design");
        });
        harness
            .agent
            .run("Do the thing.", &mut |event| events.push(event))
            .await
            .expect("run");
    });
    let requests = harness.model.requests();
    assert_eq!(requests.len(), 3);
    let ContentBlock::Text { text: instruction } =
        last_turn(&requests[1]).pop().expect("the instruction")
    else {
        panic!("the summary instruction");
    };
    assert!(
        instruction.ends_with("in particular: the parser design"),
        "{instruction}"
    );
    assert!(
        events
            .iter()
            .any(|event| matches!(event, Event::Compacted { .. }))
    );
    assert!(
        matches!(requests[2].messages.first(), Some(message) if prometheus_agent::is_summary(message)),
        "the run goes on from the summary"
    );
}

#[test]
fn news_that_arrived_while_idle_starts_a_turn_of_its_own() {
    let history = vec![
        Message::user_text("Look into the parser in the background."),
        Message::Assistant {
            content: vec![text("Started a subagent; I will report when it is done.")],
        },
    ];
    let mut harness = harness_with(Mode::WorkspaceWrite, Verdict::Allow, vec![done()], history);
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("runtime");

    // Nothing arrived: nothing happens.
    let quiet = runtime
        .block_on(harness.agent.run_news(&mut |_| {}))
        .expect("run");
    assert_eq!(quiet.turns, 0);
    assert_eq!(harness.model.requests().len(), 0);

    harness.agent.context().inbox.post(Late {
        source: "subagent".to_owned(),
        call: Some("t1".to_owned()),
        report: Report::urgent("The parser is in src/parse.rs:12."),
    });
    let outcome = runtime
        .block_on(harness.agent.run_news(&mut |_| {}))
        .expect("run");
    assert_eq!(outcome.turns, 1);
    let requests = harness.model.requests();
    assert_eq!(
        notes(&last_turn(&requests[0])),
        vec!["subagent: The parser is in src/parse.rs:12.".to_owned()],
        "the news is the turn's opening, after the last reply"
    );
}

#[test]
fn a_subagent_writes_by_default_and_its_steps_reach_the_main_agents_events() {
    let model = Arc::new(Scripted::new([
        reply(
            vec![call(
                "t",
                "task",
                json!({"prompt": "Rename the parser.", "description": "rename", "background": false}),
            )],
            StopReason::ToolUse,
        ),
        reply(
            vec![call("s1", "change", json!({"write": "a.rs"}))],
            StopReason::ToolUse,
        ),
        reply(vec![text("Renamed it in a.rs.")], StopReason::EndTurn),
        done(),
    ]));
    let (_dir, mut agent, change) = with_subagents(&model);
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("runtime");
    let mut events = Vec::new();
    runtime
        .block_on(agent.run("Rename it.", &mut |event| events.push(event)))
        .expect("run");

    assert_eq!(
        change.max_running.load(Ordering::SeqCst),
        1,
        "the subagent changed the file"
    );
    let nested: Vec<&Event> = events
        .iter()
        .filter_map(|event| match event {
            Event::Subagent { call, event: inner } if call == "t" => Some(inner.as_ref()),
            _ => None,
        })
        .collect();
    assert!(
        nested
            .iter()
            .any(|event| matches!(event, Event::ToolStarted { name, .. } if name == "change")),
        "{nested:?}"
    );
    assert!(
        nested
            .iter()
            .any(|event| matches!(event, Event::Appended(Message::Assistant { .. }))),
        "its replies come through, to show and to save"
    );
    let started = events
        .iter()
        .position(|event| matches!(event, Event::ToolStarted { id, .. } if id == "t"));
    let finished = events
        .iter()
        .position(|event| matches!(event, Event::ToolFinished { id, .. } if id == "t"));
    let first_nested = events
        .iter()
        .position(|event| matches!(event, Event::Subagent { .. }));
    assert!(
        started < first_nested && first_nested < finished,
        "they come while the call runs"
    );
    assert!(
        model.requests()[1]
            .system
            .iter()
            .any(|section| section.contains("changing files as it needs")),
        "a writer gets the writer's brief"
    );
}

#[test]
fn an_unknown_model_is_refused_with_the_choices_and_models_lists_them() {
    let model = Arc::new(Scripted::new([
        reply(
            vec![
                call("m", "models", json!({})),
                call(
                    "t",
                    "task",
                    json!({"prompt": "Look.", "description": "look", "model": "nowhere/else", "mode": "read", "background": false}),
                ),
            ],
            StopReason::ToolUse,
        ),
        done(),
    ]));
    let (_dir, mut agent, _) = with_subagents(&model);
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("runtime");
    runtime
        .block_on(agent.run("Look.", &mut |_| {}))
        .expect("run");
    let requests = model.requests();
    let Some(Message::User { content }) = requests[1].messages.last() else {
        panic!("a user turn");
    };
    let results: Vec<(&str, bool)> = content
        .iter()
        .filter_map(|block| match block {
            ContentBlock::ToolResult {
                content, is_error, ..
            } => Some((content.as_str(), *is_error)),
            _ => None,
        })
        .collect();
    assert_eq!(
        results[0],
        ("test/scripted (yours) · 128K context · text only", false)
    );
    assert!(results[1].1, "refused");
    assert!(
        results[1].0.contains("The models: test/scripted"),
        "{}",
        results[1].0
    );
}

#[test]
fn a_background_subagent_returns_at_once_and_reports_through_the_inbox() {
    let model = Arc::new(Scripted::new([
        reply(
            vec![call(
                "t",
                "task",
                json!({"prompt": "Survey the tests.", "description": "survey", "mode": "read", "background": true}),
            )],
            StopReason::ToolUse,
        ),
        // The main agent's next reply and the subagent's share the model, in whichever order
        // they ask: both say the same.
        reply(vec![text("There are 12 test files.")], StopReason::EndTurn),
        reply(vec![text("There are 12 test files.")], StopReason::EndTurn),
        done(),
    ]));
    let (_dir, mut agent, _, jobs) = with_subagents_in_background(&model);
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("runtime");
    runtime.block_on(async {
        agent.run("Survey.", &mut |_| {}).await.expect("run");
        // The report arrives once the subagent ends, while the main agent is idle.
        tokio::time::timeout(Duration::from_secs(5), agent.context().inbox.arrival())
            .await
            .expect("the report arrives");
        let outcome = agent.run_news(&mut |_| {}).await.expect("run");
        assert_eq!(outcome.turns, 1);
    });
    let requests = model.requests();
    let started = requests
        .iter()
        .flat_map(|request| &request.messages)
        .find_map(|message| match message {
            Message::User { content } => content.iter().find_map(|block| match block {
                ContentBlock::ToolResult {
                    tool_use_id,
                    content,
                    is_error: false,
                } if tool_use_id == "t" => Some(content.clone()),
                _ => None,
            }),
            Message::Assistant { .. } => None,
        })
        .expect("the task's result");
    assert!(
        started.contains("runs in the background as job 1"),
        "{started}"
    );
    let news = notes(&last_turn(requests.last().expect("the news turn")));
    assert_eq!(news.len(), 1);
    assert!(
        news[0].starts_with("subagent: The background subagent “survey” (job 1) finished"),
        "{news:?}"
    );
    assert!(news[0].contains("There are 12 test files."), "{news:?}");
    // The test's subagent has only read-only tools, so the session knows it cannot write: plan
    // mode will leave it alone.
    assert_eq!(
        *jobs.tracked.lock().expect("lock"),
        vec![Tracked {
            label: "subagent: survey".to_owned(),
            writes: false,
            ended: Some(true),
        }]
    );
}

#[test]
fn two_subagents_run_at_once_so_the_first_does_not_hold_the_second() {
    // The main agent asks for two in one reply, and both are still working when its run ends.
    //
    // The subagents answer from scripts of their own: on one shared queue the main agent's next
    // request would take a subagent's five-second `look` and wait for it, which is the very
    // thing this test is about, and which run asks first would decide the outcome.
    let model = Arc::new(Scripted::new([
        reply(
            vec![
                call(
                    "t1",
                    "task",
                    json!({"prompt": "Survey the tests.", "description": "survey", "mode": "read"}),
                ),
                call(
                    "t2",
                    "task",
                    json!({"prompt": "Survey the docs.", "description": "docs", "mode": "read"}),
                ),
            ],
            StopReason::ToolUse,
        ),
        reply(vec![text("done")], StopReason::EndTurn),
    ]));
    let subagent = || {
        Arc::new(Scripted::new([
            reply(
                vec![call("s", "look", json!({"sleep_ms": 5000}))],
                StopReason::ToolUse,
            ),
            reply(vec![text("surveyed")], StopReason::EndTurn),
        ]))
    };
    let (_dir, mut agent, _look, jobs) =
        with_subagent_scripts(&model, vec![subagent(), subagent()]);
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .expect("runtime");
    let started = Instant::now();
    runtime.block_on(async {
        let mut events = Vec::new();
        agent
            .run("Survey both.", &mut |event| events.push(event))
            .await
            .expect("run");
        // Both were started in the one reply, and the main agent did not wait for either: its
        // run ends in well under the five seconds each subagent takes.
        assert!(
            started.elapsed() < Duration::from_secs(3),
            "the main agent waited for a subagent: {:?}",
            started.elapsed()
        );
        let started_ones: Vec<String> = events
            .iter()
            .filter_map(|event| match event {
                Event::ToolFinished { name, outcome, .. } if name == "task" => {
                    Some(outcome.content.clone())
                }
                _ => None,
            })
            .collect();
        assert_eq!(started_ones.len(), 2, "{started_ones:?}");
        for result in &started_ones {
            assert!(result.contains("runs in the background"), "{result}");
        }
    });
    let tracked = jobs.tracked.lock().expect("lock").clone();
    assert_eq!(
        tracked.len(),
        2,
        "both subagents are on their way: {tracked:?}"
    );
    assert!(
        tracked.iter().all(|tracked| tracked.ended.is_none()),
        "and still running when the main agent finished: {tracked:?}"
    );
}

#[test]
fn calls_start_while_the_reply_streams_and_a_change_waits_for_those_before_it() {
    let model = Scripted::new([
        reply(
            vec![
                call("l1", "look", json!({"sleep_ms": 400})),
                call("l2", "look", json!({"sleep_ms": 400})),
                call("c1", "change", json!({})),
                text("Done looking."),
            ],
            StopReason::ToolUse,
        ),
        done(),
    ])
    .paced(Duration::from_millis(300));
    let mut harness = build_on(
        Arc::new(model),
        Mode::WorkspaceWrite,
        Verdict::Allow,
        Vec::new(),
        None,
    );
    let (events, _, took) = run_paused(&mut harness, "Look, then change.");

    let position =
        |wanted: &dyn Fn(&Event) -> bool| events.iter().position(wanted).expect("the event");
    let first_started =
        position(&|event| matches!(event, Event::ToolStarted { id, .. } if id == "l1"));
    let reply_ended = position(&|event| matches!(event, Event::TurnEnded { .. }));
    assert!(
        first_started < reply_ended,
        "the first call started while the reply streamed"
    );
    let change_started =
        position(&|event| matches!(event, Event::ToolStarted { id, .. } if id == "c1"));
    let looks_finished =
        position(&|event| matches!(event, Event::ToolFinished { id, .. } if id == "l2"));
    assert!(
        looks_finished < change_started,
        "the change waited for the calls before it"
    );
    assert_eq!(
        harness.look.max_running.load(Ordering::SeqCst),
        2,
        "the reads ran together"
    );
    // The reads overlapped the reply's streaming: 1.2 s of reply, the change once the second
    // read ends at 1 s, then the closing reply. Waiting for the whole reply first would take
    // 1.2 + 0.4 + 0.3 s.
    assert!(took < Duration::from_millis(1_700), "{took:?}");
    let results = results(&harness);
    let ids: Vec<&str> = results.iter().map(|(id, ..)| id.as_str()).collect();
    assert_eq!(ids, ["l1", "l2", "c1"], "results in call order");
    assert!(results.iter().all(|(_, _, failed)| !failed), "{results:?}");
}

#[test]
fn three_lone_reads_in_a_row_bring_a_reminder_to_batch() {
    let lone = |id: &str| reply(vec![call(id, "look", json!({}))], StopReason::ToolUse);
    let replies = vec![
        lone("a"),
        lone("b"),
        lone("c"),
        reply(
            vec![call("d", "look", json!({})), call("e", "look", json!({}))],
            StopReason::ToolUse,
        ),
        done(),
    ];
    let mut harness = harness(Mode::WorkspaceWrite, Verdict::Allow, replies);
    run(&mut harness);
    let requests = harness.model.requests();
    let reminded: Vec<usize> = requests
        .iter()
        .enumerate()
        .filter(|(_, request)| {
            notes(&last_turn(request))
                .iter()
                .any(|note| note.starts_with("habits: Your last replies each made one"))
        })
        .map(|(index, _)| index)
        .collect();
    assert_eq!(reminded, [3], "after the third, once");
}

#[test]
fn an_image_from_a_tool_follows_the_results_and_becomes_a_note_for_a_text_only_model() {
    let replies = vec![
        reply(
            vec![
                call("a", "look", json!({"image": true})),
                call("b", "look", json!({})),
            ],
            StopReason::ToolUse,
        ),
        done(),
    ];
    let mut with_images = harness(Mode::WorkspaceWrite, Verdict::Allow, replies.clone());
    run(&mut with_images);
    let turn = last_turn(&with_images.model.requests()[1]);
    assert!(matches!(&turn[0], ContentBlock::ToolResult { tool_use_id, .. } if tool_use_id == "a"));
    assert!(matches!(&turn[1], ContentBlock::ToolResult { tool_use_id, .. } if tool_use_id == "b"));
    assert!(
        matches!(&turn[2], ContentBlock::Image { media_type, .. } if media_type == "image/png")
    );

    let mut text_only = harness(Mode::WorkspaceWrite, Verdict::Allow, replies);
    text_only.agent.set_takes_images(false);
    run(&mut text_only);
    let turn = last_turn(&text_only.model.requests()[1]);
    assert_eq!(turn[2], text("(image not sent: scripted takes no images)"));
}

fn overflow() -> Result<prometheus_ai::Response, prometheus_ai::Error> {
    Err(prometheus_ai::Error::Api(prometheus_ai::ApiError {
        status: 400,
        kind: Some("invalid_request_error".to_owned()),
        message: "prompt is too long: 213461 tokens > 200000 maximum".to_owned(),
        request_id: None,
        retry_after: None,
        quota: None,
    }))
}

fn payload_too_large() -> Result<prometheus_ai::Response, prometheus_ai::Error> {
    Err(prometheus_ai::Error::Api(prometheus_ai::ApiError {
        status: 413,
        kind: Some("FUNCTION_PAYLOAD_TOO_LARGE".to_owned()),
        message: "Request Entity Too Large".to_owned(),
        request_id: None,
        retry_after: None,
        quota: None,
    }))
}

/// How many images `request` carries whole.
fn images_in(request: &prometheus_ai::Request) -> usize {
    request
        .messages
        .iter()
        .map(|message| {
            let (Message::User { content } | Message::Assistant { content }) = message;
            content
                .iter()
                .filter(|block| matches!(block, ContentBlock::Image { .. }))
                .count()
        })
        .sum()
}

fn seen_image(id: &str) -> prometheus_ai::Response {
    reply(
        vec![call(id, "look", json!({"image": true}))],
        StopReason::ToolUse,
    )
}

#[test]
fn images_are_left_out_of_what_is_sent_after_the_model_has_answered_twice() {
    let mut harness = build_on(
        Arc::new(Scripted::from_results(vec![
            Ok(seen_image("a")),
            Ok(seen_image("b")),
            Ok(seen_image("c")),
            Ok(seen_image("d")),
            Ok(done()),
        ])),
        Mode::WorkspaceWrite,
        Verdict::Allow,
        Vec::new(),
        None,
    );
    let (events, _) = run(&mut harness);
    let counts: Vec<usize> = harness.model.requests().iter().map(images_in).collect();
    assert_eq!(counts, [0, 1, 2, 2, 2], "the older ones are notes");
    assert!(
        !events.iter().any(|event| matches!(event, Event::Notice(_))),
        "a routine cut is silent: one line a round would be noise"
    );
    let last = harness.model.requests().pop().expect("a request");
    assert!(
        last.messages.iter().any(|message| {
            let (Message::User { content } | Message::Assistant { content }) = message;
            content.iter().any(|block| matches!(
                block,
                ContentBlock::Text { text } if text.starts_with("[image viewed earlier: image/png")
            ))
        }),
        "a note says what was left out"
    );
}

#[test]
fn a_request_refused_for_its_bytes_is_asked_again_without_the_old_images() {
    let mut harness = build_on(
        Arc::new(Scripted::from_results(vec![
            Ok(seen_image("a")),
            Ok(seen_image("b")),
            Ok(seen_image("c")),
            payload_too_large(),
            Ok(done()),
        ])),
        Mode::WorkspaceWrite,
        Verdict::Allow,
        Vec::new(),
        None,
    );
    let (events, outcome) = run(&mut harness);
    assert_eq!(outcome.turns, 4);
    let requests = harness.model.requests();
    assert_eq!(requests.len(), 5, "no summary was asked for");
    assert_eq!(images_in(&requests[3]), 2, "refused with two");
    assert_eq!(images_in(&requests[4]), 1, "asked again with the newest");
    assert!(
        !events
            .iter()
            .any(|event| matches!(event, Event::Compacted { .. })),
        "shedding the images was enough"
    );
    let refusal = events
        .iter()
        .find_map(|event| match event {
            Event::Refused(refused) => Some(refused),
            _ => None,
        })
        .expect("the refusal is reported");
    assert_eq!(
        refusal.size.images,
        images_in(&requests[3]),
        "the size is that of the request refused, measured before the cuts"
    );
    assert!(refusal.payload_too_large && refusal.status == Some(413));
    assert_eq!(refusal.recovery, prometheus_agent::Recovery::Shed);
}

#[test]
fn a_model_that_takes_no_images_has_none_shed() {
    let mut harness = build_on(
        Arc::new(Scripted::from_results(vec![
            Ok(seen_image("a")),
            Ok(seen_image("b")),
            Ok(seen_image("c")),
            Ok(done()),
        ])),
        Mode::WorkspaceWrite,
        Verdict::Allow,
        Vec::new(),
        None,
    );
    harness.agent.set_takes_images(false);
    run(&mut harness);
    assert_eq!(
        harness.agent.context_use().images_cut,
        0,
        "they were never sent, so none was left out"
    );
}

#[test]
fn a_refusal_for_bytes_that_nothing_can_shrink_ends_the_run_with_the_size() {
    let (harness, _, outcome) = run_scripted(vec![
        payload_too_large(),
        payload_too_large(),
        payload_too_large(),
        Ok(done()),
    ]);
    let error = outcome.expect_err("the body cannot be made smaller");
    assert!(error.is_payload_too_large(), "{error}");
    assert!(
        error.to_string().contains("could not be made smaller"),
        "{error}"
    );
    assert_eq!(
        harness.model.requests().len(),
        3,
        "refused, then the summary twice: the same body is never sent again"
    );
}

/// A conversation of one finished exchange whose reply carried reasoning.
fn earlier_exchange() -> Vec<Message> {
    vec![
        Message::user_text("earlier"),
        Message::Assistant {
            content: vec![
                ContentBlock::Thinking {
                    thinking: "hmm".to_owned(),
                    signature: Some("sig".to_owned()),
                },
                text("ok"),
            ],
        },
    ]
}

fn run_scripted(
    results: Vec<Result<prometheus_ai::Response, prometheus_ai::Error>>,
) -> (
    Harness,
    Vec<Event>,
    Result<prometheus_agent::RunOutcome, prometheus_ai::Error>,
) {
    let mut harness = build_on(
        Arc::new(Scripted::from_results(results)),
        Mode::WorkspaceWrite,
        Verdict::Allow,
        earlier_exchange(),
        None,
    );
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("runtime");
    let mut events = Vec::new();
    let outcome = runtime.block_on(
        harness
            .agent
            .run("Do the thing.", &mut |event| events.push(event)),
    );
    (harness, events, outcome)
}

fn summary() -> prometheus_ai::Response {
    reply(
        vec![text("<summary>Did the earlier thing.</summary>")],
        StopReason::EndTurn,
    )
}

fn cut_short() -> Result<prometheus_ai::Response, prometheus_ai::Error> {
    Err(prometheus_ai::Error::Truncated(
        "the provider sent nothing for 180 s mid-reply".to_owned(),
    ))
}

#[test]
fn a_reply_that_stalls_before_showing_anything_is_asked_for_again() {
    let (harness, events, outcome) = run_scripted(vec![cut_short(), Ok(done())]);

    let outcome = outcome.expect("the run goes on after one stall");
    assert_eq!(outcome.turns, 1);
    assert_eq!(
        harness.model.requests().len(),
        2,
        "stalled, then asked again"
    );
    assert!(
        events.iter().any(
            |event| matches!(event, Event::Notice(notice) if notice.contains("asking again (1/2)"))
        ),
        "the operator is told"
    );
}

#[test]
fn a_reply_that_keeps_stalling_ends_the_run_with_the_error() {
    let (harness, _, outcome) =
        run_scripted(vec![cut_short(), cut_short(), cut_short(), Ok(done())]);

    let error = outcome.expect_err("two re-asks are all a stall gets");
    assert!(
        matches!(error, prometheus_ai::Error::Truncated(_)),
        "{error}"
    );
    assert_eq!(harness.model.requests().len(), 3, "the first, and two more");
}

fn stream_error(kind: &str) -> Result<prometheus_ai::Response, prometheus_ai::Error> {
    Err(prometheus_ai::Error::Stream {
        kind: kind.to_owned(),
        message: "The stream ended before completion.".to_owned(),
    })
}

#[test]
fn a_transient_error_event_before_anything_was_shown_is_asked_for_again() {
    // What a `long-haul` benchmark run died of: the provider's own `api_error` event, mid-stream.
    let (harness, events, outcome) = run_scripted(vec![
        stream_error("api_error"),
        stream_error("overloaded_error"),
        Ok(done()),
    ]);
    outcome.expect("the run goes on after two cut streams");
    assert_eq!(harness.model.requests().len(), 3, "cut, cut, answered");
    assert!(
        events.iter().any(
            |event| matches!(event, Event::Notice(notice) if notice.contains("asking again (2/2)"))
        ),
        "the operator is told, and it is bounded"
    );
}

#[test]
fn an_error_event_asking_again_cannot_mend_ends_the_run() {
    let (harness, _, outcome) =
        run_scripted(vec![stream_error("invalid_request_error"), Ok(done())]);
    outcome.expect_err("not a transient failure");
    assert_eq!(harness.model.requests().len(), 1, "asked once, not again");
}

/// A model whose first reply starts thinking and is then cut by the provider, and whose second
/// answers.
struct ThinkThenCut {
    asked: AtomicUsize,
}

impl prometheus_ai::Model for ThinkThenCut {
    fn stream<'a>(
        &'a self,
        _request: &'a prometheus_ai::Request,
        on_event: &'a mut (dyn FnMut(prometheus_ai::StreamEvent) + Send),
    ) -> BoxFuture<'a, Result<prometheus_ai::Response, prometheus_ai::Error>> {
        Box::pin(async move {
            let first = self.asked.fetch_add(1, Ordering::SeqCst) == 0;
            on_event(prometheus_ai::StreamEvent::Started {
                model: "think".to_owned(),
            });
            on_event(prometheus_ai::StreamEvent::BlockStarted {
                index: 0,
                kind: prometheus_ai::BlockKind::Thinking,
            });
            on_event(prometheus_ai::StreamEvent::ThinkingDelta {
                index: 0,
                text: "The".to_owned(),
            });
            if first {
                stream_error("api_error")
            } else {
                Ok(done())
            }
        })
    }
}

#[test]
fn a_reply_cut_after_one_thinking_token_is_asked_for_again() {
    let model = Arc::new(ThinkThenCut {
        asked: AtomicUsize::new(0),
    });
    let dir = tempfile::tempdir().expect("temporary directory");
    let policy = Policy::new(Mode::WorkspaceWrite, dir.path(), true).expect("policy");
    let context = Context::new(policy, dir.path().join(".output"));
    let approver = Arc::new(Answer {
        verdict: Verdict::Allow,
        asked: Mutex::new(Vec::new()),
    });
    let config = Config {
        model: "think".to_owned(),
        system: vec!["system".to_owned()],
        max_tokens: None,
        tool_deadline: Duration::from_millis(500),
        compact_at: None,
        style: None,
        report: None,
    };
    let mut agent = Agent::new(
        Arc::clone(&model) as _,
        Vec::new(),
        approver as _,
        context,
        config,
    );
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("runtime");
    let outcome = runtime
        .block_on(agent.run("Do the thing.", &mut |_| {}))
        .expect("the run survives one cut stream");
    assert!(matches!(outcome.end, End::Done { .. }));
    assert_eq!(model.asked.load(Ordering::SeqCst), 2);
}

/// A model that writes a few words and then loses the connection.
struct HalfThenCut {
    asked: AtomicUsize,
}

impl prometheus_ai::Model for HalfThenCut {
    fn stream<'a>(
        &'a self,
        _request: &'a prometheus_ai::Request,
        on_event: &'a mut (dyn FnMut(prometheus_ai::StreamEvent) + Send),
    ) -> BoxFuture<'a, Result<prometheus_ai::Response, prometheus_ai::Error>> {
        Box::pin(async move {
            self.asked.fetch_add(1, Ordering::SeqCst);
            on_event(prometheus_ai::StreamEvent::Started {
                model: "half".to_owned(),
            });
            on_event(prometheus_ai::StreamEvent::BlockStarted {
                index: 0,
                kind: prometheus_ai::BlockKind::Text,
            });
            on_event(prometheus_ai::StreamEvent::TextDelta {
                index: 0,
                text: "I will start by".to_owned(),
            });
            cut_short()
        })
    }
}

#[test]
fn a_reply_that_stalled_after_showing_text_is_not_asked_for_again() {
    let model = Arc::new(HalfThenCut {
        asked: AtomicUsize::new(0),
    });
    let dir = tempfile::tempdir().expect("temporary directory");
    let policy = Policy::new(Mode::WorkspaceWrite, dir.path(), true).expect("policy");
    let context = Context::new(policy, dir.path().join(".output"));
    let approver = Arc::new(Answer {
        verdict: Verdict::Allow,
        asked: Mutex::new(Vec::new()),
    });
    let config = Config {
        model: "half".to_owned(),
        system: vec!["system".to_owned()],
        max_tokens: None,
        tool_deadline: Duration::from_millis(500),
        compact_at: None,
        style: None,
        report: None,
    };
    let mut agent = Agent::new(
        Arc::clone(&model) as _,
        Vec::new(),
        approver as _,
        context,
        config,
    );
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("runtime");

    let outcome = runtime.block_on(agent.run("Do the thing.", &mut |_| {}));

    assert!(
        outcome.is_err(),
        "the cut ends the run: the words were shown"
    );
    assert_eq!(
        model.asked.load(Ordering::SeqCst),
        1,
        "asking again would show them twice"
    );
}

#[test]
fn a_refused_request_that_is_too_big_is_compacted_and_asked_again() {
    let (harness, events, outcome) = run_scripted(vec![overflow(), Ok(summary()), Ok(done())]);

    let outcome = outcome.expect("the run recovers");
    assert_eq!(outcome.turns, 1);
    assert!(
        events
            .iter()
            .any(|event| matches!(event, Event::Compacted { .. })),
        "the conversation was compacted"
    );
    let requests = harness.model.requests();
    assert_eq!(requests.len(), 3, "refused, summarized, asked again");
    assert_eq!(requests[2].messages.len(), 1, "only the summary is left");
}

#[test]
fn a_second_refusal_after_compacting_ends_the_run_instead_of_looping() {
    let (harness, _, outcome) = run_scripted(vec![overflow(), Ok(summary()), overflow()]);

    let error = outcome.expect_err("the summary itself does not fit");
    assert!(error.is_context_overflow(), "{error}");
    assert_eq!(harness.model.requests().len(), 3, "no fourth request");
}

#[test]
fn a_summary_request_that_overflows_is_retried_with_reasoning_dropped() {
    let (harness, events, outcome) =
        run_scripted(vec![overflow(), overflow(), Ok(summary()), Ok(done())]);

    outcome.expect("the run recovers");
    let requests = harness.model.requests();
    assert_eq!(requests.len(), 4);
    let thinking = |request: &prometheus_ai::Request| {
        request.messages.iter().any(|message| {
            matches!(message, Message::Assistant { content }
                if content.iter().any(|block| matches!(block, ContentBlock::Thinking { .. })))
        })
    };
    assert!(thinking(&requests[1]), "the first summary request is whole");
    assert!(!thinking(&requests[2]), "the retry drops signed reasoning");
    assert!(
        events
            .iter()
            .any(|event| matches!(event, Event::Compacted { .. }))
    );
}

#[test]
fn each_level_of_subagent_is_one_deeper_and_the_limit_is_one() {
    let harness = harness(Mode::WorkspaceWrite, Verdict::Allow, vec![done()]);
    let main = harness.agent.context();
    assert_eq!(main.depth, 0);
    let first = main.for_subagent(tokio_util::sync::CancellationToken::new(), false);
    let second = first.for_subagent(tokio_util::sync::CancellationToken::new(), true);
    assert_eq!((first.depth, second.depth), (1, 2));
    assert_eq!(prometheus_agent::MAX_DEPTH, 1);
}

#[test]
fn a_subagent_that_calls_task_is_told_it_cannot_start_others() {
    let model = task_with(json!({"prompt": "Work."}));
    let spawned = Arc::new(Scripted::new(Vec::<prometheus_ai::Response>::new()));
    let (_dir, mut agent, _, _) = with_subagent_scripts_at(&model, vec![Arc::clone(&spawned)], 1);
    run_once(&mut agent, "Go.");

    let (message, is_error) = first_result(&model.requests()[1]);
    assert!(is_error, "{message}");
    assert!(message.contains("cannot start others"), "{message}");
    assert!(
        spawned.requests().is_empty(),
        "nothing was started at the limit"
    );
}

#[test]
fn a_main_agents_task_call_still_starts_a_subagent() {
    let model = task_with(json!({"prompt": "Work."}));
    let spawned = Arc::new(Scripted::new([done()]));
    let (_dir, mut agent, _, _) = with_subagent_scripts_at(&model, vec![Arc::clone(&spawned)], 0);
    run_once(&mut agent, "Go.");

    assert_eq!(spawned.requests().len(), 1, "the subagent was asked once");
}

/// A script engine that makes fixed calls and prints what they returned, for the `code` tool.
struct Calls(Vec<(&'static str, Value)>);

impl prometheus_agent::Scripts for Calls {
    fn run(
        &self,
        _source: String,
        calls: tokio::sync::mpsc::UnboundedSender<prometheus_agent::ScriptRequest>,
    ) -> BoxFuture<'static, prometheus_agent::ScriptResult> {
        let plan = self.0.clone();
        Box::pin(async move {
            tokio::task::spawn_blocking(move || {
                let mut output = String::new();
                for (name, input) in plan {
                    let (reply, answer) = std::sync::mpsc::channel();
                    let request = prometheus_agent::ScriptRequest {
                        name: name.to_owned(),
                        input,
                        reply,
                    };
                    if calls.send(request).is_err() {
                        break;
                    }
                    match answer.recv() {
                        Ok(Ok(text)) => {
                            let _ = writeln!(output, "ok: {text}");
                        }
                        Ok(Err(why)) => {
                            let _ = writeln!(output, "err: {why}");
                        }
                        Err(_) => break,
                    }
                }
                prometheus_agent::ScriptResult {
                    output,
                    error: None,
                }
            })
            .await
            .expect("the script thread")
        })
    }
}

impl Harness {
    /// This harness's agent, with a script engine that makes `calls` and prints their answers.
    fn scripted(self, calls: Vec<(&'static str, Value)>) -> Self {
        Self {
            agent: self.agent.with_scripts(Arc::new(Calls(calls))),
            ..self
        }
    }

    /// This harness's agent, with `hook` watching it, as a front end attaches the user's hooks.
    fn hooked(self, hook: Arc<dyn Hooks>) -> Self {
        Self {
            agent: self.agent.with_hooks(hook),
            ..self
        }
    }
}

fn code_call() -> prometheus_ai::Response {
    reply(
        vec![call(
            "c",
            "code",
            json!({"source": "ignored", "why": "a test script"}),
        )],
        StopReason::ToolUse,
    )
}

#[test]
fn a_scripts_calls_run_like_the_models_own_and_only_its_output_returns() {
    let mut harness = harness(
        Mode::WorkspaceWrite,
        Verdict::Allow,
        vec![code_call(), done()],
    )
    .scripted(vec![("look", json!({"n": 1})), ("look", json!({"n": 2}))]);
    let (events, _) = run(&mut harness);

    let got = results(&harness);
    assert_eq!(got.len(), 1, "one result for the one `code` call: {got:?}");
    assert_eq!(got[0].0, "c");
    assert!(!got[0].2, "{got:?}");
    assert_eq!(
        got[0].1, "ok: ran {\"n\":1}\nok: ran {\"n\":2}\n",
        "only what the script printed"
    );
    // The nested calls were reported under the script's call.
    let nested: Vec<&str> = events
        .iter()
        .filter_map(|event| match event {
            Event::Subagent { call, event: inner } if call == "c" => match &**inner {
                Event::ToolStarted { id, .. } => Some(id.as_str()),
                _ => None,
            },
            _ => None,
        })
        .collect();
    assert_eq!(nested, ["c.1", "c.2"]);
}

#[test]
fn a_scripts_nested_events_all_precede_the_code_calls_end() {
    let mut harness = harness(
        Mode::WorkspaceWrite,
        Verdict::Allow,
        vec![code_call(), done()],
    )
    .scripted(vec![("look", json!({"n": 1})), ("look", json!({"n": 2}))]);
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .expect("runtime");
    let mut events = Vec::new();
    runtime
        .block_on(
            harness
                .agent
                .run("Run the script.", &mut |event| events.push(event)),
        )
        .expect("run");

    let finished = events
        .iter()
        .position(|event| matches!(event, Event::ToolFinished { id, .. } if id == "c"))
        .expect("the code call finishes");
    let nested = events
        .iter()
        .filter(|event| matches!(event, Event::Subagent { call, .. } if call == "c"))
        .count();
    let late = events
        .iter()
        .skip(finished + 1)
        .filter(|event| matches!(event, Event::Subagent { call, .. } if call == "c"))
        .count();
    assert_eq!(
        nested, 6,
        "both calls have an input, a start and an end: {events:?}"
    );
    assert_eq!(
        late, 0,
        "no nested event arrives after the call's end: {events:?}"
    );
}

#[test]
fn a_scripts_write_is_checked_by_the_permission_rules_like_any_call() {
    // Read-only mode denies the write the script asks for: the script sees an error, not a write.
    let mut harness = harness(Mode::ReadOnly, Verdict::Allow, vec![code_call(), done()])
        .scripted(vec![("change", json!({"write": "out.txt"}))]);
    run(&mut harness);

    let got = results(&harness);
    assert!(
        got[0].1.starts_with("err: Blocked by the permission rules"),
        "{got:?}"
    );
    assert_eq!(harness.change.running.load(Ordering::SeqCst), 0);
}

#[test]
fn a_scripts_ask_goes_to_the_user_and_a_refusal_reaches_the_script() {
    let mut harness = harness(
        Mode::WorkspaceWrite,
        Verdict::Deny(Some("no".to_owned())),
        vec![code_call(), done()],
    )
    .scripted(vec![("change", json!({"write": "/outside/out.txt"}))]);
    run(&mut harness);

    assert_eq!(harness.approver.asked.lock().expect("asked").len(), 1);
    let got = results(&harness);
    assert!(
        got[0].1.contains("The user declined this call: no"),
        "{got:?}"
    );
}

#[test]
fn a_script_cannot_call_code_and_has_a_call_budget() {
    let mut calls = vec![("code", json!({"source": "x", "why": "y"}))];
    calls.extend((0..55).map(|n| ("look", json!({"n": n}))));
    let mut harness = harness(
        Mode::WorkspaceWrite,
        Verdict::Allow,
        vec![code_call(), done()],
    )
    .scripted(calls);
    run(&mut harness);

    let got = results(&harness);
    let lines: Vec<&str> = got[0].1.lines().collect();
    assert_eq!(lines[0], "err: `code` cannot call itself.");
    assert_eq!(
        lines
            .iter()
            .filter(|line| line.starts_with("ok: ran"))
            .count(),
        49
    );
    assert!(
        lines
            .last()
            .is_some_and(|line| line.contains("no more are allowed")),
        "{lines:?}"
    );
}

#[test]
fn a_finished_subagent_can_be_resumed_by_its_id_and_remembers_what_it_did() {
    // Main agent and subagent share the scripted model, so its replies alternate between them.
    let model = Arc::new(Scripted::new([
        reply(
            vec![call(
                "t1",
                "task",
                json!({"prompt": "Where is the config parsed?", "description": "config parsing", "mode": "read", "background": false}),
            )],
            StopReason::ToolUse,
        ),
        reply(vec![text("In src/config.rs.")], StopReason::EndTurn),
        reply(
            vec![call(
                "t2",
                "task",
                json!({"prompt": "And where are its tests?", "description": "its tests", "resume": "s1", "background": false}),
            )],
            StopReason::ToolUse,
        ),
        reply(vec![text("In tests/config.rs.")], StopReason::EndTurn),
        done(),
    ]));
    let (_dir, mut agent, _) = with_subagents(&model);
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("runtime");
    runtime
        .block_on(agent.run("Find the config parsing, then its tests.", &mut |_| {}))
        .expect("run");

    let requests = model.requests();
    assert_eq!(requests.len(), 5);
    let (first_report, _) = first_result(&requests[2]);
    assert!(
        first_report.contains("In src/config.rs.") && first_report.contains("subagent id s1"),
        "the report names the id to resume with: {first_report}"
    );
    // The resumed subagent starts from what the first one said and did, then the new prompt.
    assert_eq!(requests[3].messages.len(), 3, "{:?}", requests[3].messages);
    let Message::User { content } = &requests[3].messages[0] else {
        panic!("its first message is the first task");
    };
    assert!(
        matches!(&content[0], ContentBlock::Text { text } if text.contains("Where is the config parsed?"))
    );
    let Some(Message::User { content }) = requests[3].messages.last() else {
        panic!("it ends with the new task");
    };
    assert!(
        matches!(&content[0], ContentBlock::Text { text } if text.contains("And where are its tests?"))
    );
    let (second_report, is_error) = first_result(&requests[4]);
    assert!(!is_error, "{second_report}");
    assert!(
        second_report.contains("In tests/config.rs.") && second_report.contains("subagent id s1"),
        "it keeps its id: {second_report}"
    );
}

#[test]
fn resuming_an_id_that_was_never_kept_says_which_can_be_resumed() {
    let model = Arc::new(Scripted::new([
        reply(
            vec![call(
                "t",
                "task",
                json!({"prompt": "Go on.", "description": "go on", "resume": "s9", "background": false}),
            )],
            StopReason::ToolUse,
        ),
        done(),
    ]));
    let (_dir, mut agent, _) = with_subagents(&model);
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("runtime");
    runtime
        .block_on(agent.run("Resume one.", &mut |_| {}))
        .expect("run");

    let (message, is_error) = first_result(&model.requests()[1]);
    assert!(is_error);
    assert!(
        message.contains("no finished subagent `s9`") && message.contains("None has finished yet"),
        "{message}"
    );
}

fn task_with(mut input: Value) -> Arc<Scripted> {
    if let Some(object) = input.as_object_mut() {
        object.entry("description").or_insert(json!("a task"));
        object.entry("background").or_insert(json!(false));
    }
    Arc::new(Scripted::new([
        reply(vec![call("t", "task", input)], StopReason::ToolUse),
        reply(vec![text("Done in isolation.")], StopReason::EndTurn),
        done(),
    ]))
}

fn run_once(agent: &mut Agent, prompt: &str) {
    tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("runtime")
        .block_on(agent.run(prompt, &mut |_| {}))
        .expect("run");
}

#[test]
fn an_isolated_subagent_needs_a_git_repository_and_says_so() {
    let model = task_with(json!({"prompt": "Work.", "isolation": "worktree"}));
    let (_dir, mut agent, _) = with_subagents(&model);
    run_once(&mut agent, "Go.");

    let (message, is_error) = first_result(&model.requests()[1]);
    assert!(is_error);
    assert!(message.contains("needs a git repository"), "{message}");
    assert_eq!(model.requests().len(), 2, "the subagent never started");
}

#[test]
fn an_isolated_subagent_works_in_a_worktree_that_is_removed_when_it_changed_nothing() {
    let model = task_with(json!({"prompt": "Work.", "isolation": "worktree"}));
    let (dir, mut agent, _) = with_subagents(&model);
    let git = |args: &[&str]| {
        let status = std::process::Command::new("git")
            .arg("-C")
            .arg(dir.path())
            .args([
                "-c",
                "user.name=T",
                "-c",
                "user.email=t@example.com",
                "-c",
                "commit.gpgsign=false",
            ])
            .args(args)
            .status()
            .expect("git runs");
        assert!(status.success(), "git {args:?}");
    };
    git(&["init", "-q"]);
    git(&["commit", "-q", "--allow-empty", "-m", "seed"]);
    run_once(&mut agent, "Go.");

    let (report, is_error) = first_result(&model.requests()[2]);
    assert!(!is_error, "{report}");
    assert!(report.contains("Done in isolation."), "{report}");
    assert!(
        report.contains("[isolated: the subagent changed nothing, so its worktree was removed]"),
        "{report}"
    );
    let leftover = dir.path().join(".git/prometheus-worktrees");
    let kept = std::fs::read_dir(&leftover).map_or(0, std::fs::ReadDir::count);
    assert_eq!(kept, 0, "nothing is left behind");
}

#[test]
fn an_agent_type_that_isolates_gets_a_worktree_without_the_call_asking() {
    // Outside a repository, so the worktree it was given is what refuses.
    let model = task_with(json!({"prompt": "Work.", "agent": "isolating"}));
    let (_dir, mut agent, _) = with_subagents(&model);
    run_once(&mut agent, "Go.");

    let (message, is_error) = first_result(&model.requests()[1]);
    assert!(is_error);
    assert!(message.contains("needs a git repository"), "{message}");
    assert_eq!(model.requests().len(), 2, "the subagent never started");
}

#[test]
fn an_unknown_isolation_is_refused() {
    let model = task_with(json!({"prompt": "Work.", "isolation": "container"}));
    let (_dir, mut agent, _) = with_subagents(&model);
    run_once(&mut agent, "Go.");

    let (message, is_error) = first_result(&model.requests()[1]);
    assert!(is_error);
    assert!(message.contains("`isolation` is `worktree`"), "{message}");
}

/// A temporary directory with no repository above it. `TMPDIR` may point into a checkout, as this
/// workspace's cargo configuration does, and a plain `tempdir()` is then inside one; a base that is
/// outside a repository may still be one this process cannot write, so the first creatable one wins.
/// A checkout's `TMPDIR` sits under the `.git` it is inside, so it cannot serve this test and is
/// passed over before anything is created there.
fn outside_a_repository() -> tempfile::TempDir {
    [
        std::env::temp_dir(),
        std::path::PathBuf::from("/tmp"),
        std::path::PathBuf::from("/var/tmp"),
        // A sandbox that refuses `/tmp` still allows the cache directory, which is outside any
        // repository.
        std::env::var_os("HOME").map_or_else(
            || std::path::PathBuf::from("/nonexistent"),
            |home| std::path::PathBuf::from(home).join(".cache"),
        ),
    ]
    .into_iter()
    .filter(|base| base.ancestors().all(|dir| !dir.join(".git").exists()))
    .find_map(|base| tempfile::tempdir_in(&base).ok())
    .expect("a temporary directory outside a repository")
}

#[test]
fn saved_output_of_calls_whose_ids_differ_only_in_punctuation_does_not_overwrite() {
    // `a.b` and `a_b` have one filesystem-safe form; each call's full output must keep its own file.
    let big = |id: &str| call(id, "look", json!({"output_bytes": 60_000}));
    let model = Arc::new(Scripted::new([
        reply(vec![big("a.b"), big("a_b")], StopReason::ToolUse),
        done(),
    ]));
    let mut harness = build_on(
        Arc::clone(&model),
        Mode::WorkspaceWrite,
        Verdict::Allow,
        Vec::new(),
        None,
    );
    run(&mut harness);

    let requests = model.requests();
    let Some(Message::User { content }) = requests[1].messages.last() else {
        panic!("a user turn of results");
    };
    let paths: Vec<String> = content
        .iter()
        .filter_map(|block| match block {
            ContentBlock::ToolResult { content, .. } => content
                .split("saved at ")
                .nth(1)
                .and_then(|rest| rest.split(';').next())
                .map(str::to_owned),
            _ => None,
        })
        .collect();
    assert_eq!(paths.len(), 2, "{content:?}");
    assert_ne!(paths[0], paths[1], "two calls, two files");
}

/// Records what the lifecycle hooks are told, and has something to say when a subagent starts.
struct Told {
    heard: Mutex<Vec<String>>,
}

impl Hooks for Told {
    fn subagent_start(&self, info: SubagentInfo) -> BoxFuture<'_, Check> {
        Box::pin(async move {
            self.heard
                .lock()
                .expect("heard")
                .push(format!("start depth {}", info.depth));
            Check::Say("keep it short".to_owned())
        })
    }

    fn subagent_stop(&self, _info: SubagentInfo, report: String) -> BoxFuture<'_, Check> {
        Box::pin(async move {
            self.heard
                .lock()
                .expect("heard")
                .push(format!("stop {report}"));
            Check::Pass
        })
    }

    fn after_compact(&self, info: CompactedInfo) -> BoxFuture<'_, Check> {
        Box::pin(async move {
            self.heard.lock().expect("heard").push(format!(
                "compacted {} replaced {}",
                info.reason.as_str(),
                info.replaced
            ));
            Check::Pass
        })
    }
}

#[test]
fn an_after_compact_hook_is_told_why_and_how_much() {
    let replies = vec![
        sized(
            vec![call("a", "look", json!({}))],
            StopReason::ToolUse,
            1_000,
        ),
        reply(
            vec![text("<summary>Looked once; found nothing.</summary>")],
            StopReason::EndTurn,
        ),
        reply(vec![text("Done.")], StopReason::EndTurn),
    ];
    let told = Arc::new(Told {
        heard: Mutex::new(Vec::new()),
    });
    let mut harness = compacting(replies, Vec::new(), 500).hooked(Arc::clone(&told) as _);
    run(&mut harness);
    assert_eq!(
        *told.heard.lock().expect("heard"),
        ["compacted full replaced 3"]
    );
}

#[test]
fn a_subagents_hooks_hear_it_start_and_stop_and_the_start_can_add_context() {
    let told = Arc::new(Told {
        heard: Mutex::new(Vec::new()),
    });
    let model = Arc::new(Scripted::new(vec![reply(
        vec![text("found it")],
        StopReason::EndTurn,
    )]));
    let mut harness = build_in(
        Arc::clone(&model),
        Mode::ReadOnly,
        Verdict::Allow,
        Vec::new(),
        None,
        |context| context.for_subagent(CancellationToken::new(), true),
    )
    .hooked(Arc::clone(&told) as _);
    run(&mut harness);

    assert_eq!(
        *told.heard.lock().expect("heard"),
        ["start depth 1", "stop found it"]
    );
    let requests = model.requests();
    let Some(Message::User { content }) = requests[0].messages.first() else {
        panic!("the run opens with a user message");
    };
    assert!(
        content.iter().any(|block| matches!(
            block,
            ContentBlock::Note { source, text, .. }
                if source == "subagent_start" && text == "keep it short"
        )),
        "{content:?}"
    );
}

/// What the requests of a run carried as the result of call `id`, one entry per request that held it.
fn results_seen(requests: &[prometheus_ai::Request], id: &str) -> Vec<String> {
    requests
        .iter()
        .filter_map(|request| {
            request.messages.iter().find_map(|message| match message {
                Message::User { content } => content.iter().find_map(|block| match block {
                    ContentBlock::ToolResult {
                        tool_use_id,
                        content,
                        ..
                    } if tool_use_id == id => Some(content.clone()),
                    _ => None,
                }),
                Message::Assistant { .. } => None,
            })
        })
        .collect()
}

#[test]
fn old_tool_results_are_cleared_from_what_is_sent_and_stay_cleared() {
    let big = |id: &str| {
        sized(
            vec![call(id, "look", json!({"output_bytes": 5_000}))],
            StopReason::ToolUse,
            1_500,
        )
    };
    let replies = vec![
        big("a"),
        big("b"),
        big("c"),
        sized(vec![text("Done.")], StopReason::EndTurn, 1_500),
    ];
    // Full compaction at 2 000 tokens, clearing from 50% of that: the prompt of 1 500 is past the
    // second and short of the first.
    let mut harness = compacting(replies, Vec::new(), 2_000);
    harness.agent.set_micro_compact(50, 1);
    let (events, outcome) = run(&mut harness);

    assert_eq!(outcome.turns, 4);
    assert!(
        !events
            .iter()
            .any(|event| matches!(event, Event::Compacted { .. })),
        "clearing was enough: {events:?}"
    );
    assert!(
        events
            .iter()
            .any(|event| matches!(event, Event::Trimmed { .. })),
        "something was cleared: {events:?}"
    );
    let requests = harness.model.requests();
    let seen = results_seen(&requests, "a");
    assert_eq!(seen[0].len(), 5_000, "a's result went out whole at first");
    let cleared = seen
        .iter()
        .position(|text| text.starts_with("[result cleared"));
    let cleared = cleared.expect("a's result was cleared in a later request");
    assert!(
        seen[cleared..].iter().all(|text| text == &seen[cleared]),
        "once cleared it stays the same bytes in every request, so the cache holds: {seen:?}"
    );
    assert_eq!(
        results_seen(&requests, "c").last().map(String::len),
        Some(5_000),
        "the latest round's result is kept"
    );
    // The conversation itself still holds the full text.
    let full = harness.agent.messages().iter().any(|message| {
        matches!(message, Message::User { content } if content.iter().any(|block| matches!(
            block,
            ContentBlock::ToolResult { tool_use_id, content, .. }
                if tool_use_id == "a" && content.len() == 5_000
        )))
    });
    assert!(
        full,
        "messages stay final; only the request carries the stub"
    );
}

#[test]
fn a_refusal_for_size_clears_old_results_before_it_summarizes() {
    let big = |id: &str| {
        Ok(reply(
            vec![call(id, "look", json!({"output_bytes": 5_000}))],
            StopReason::ToolUse,
        ))
    };
    // The fourth request is refused as too big; clearing makes it fit, so no summary is asked for.
    let mut harness = build_on(
        Arc::new(Scripted::from_results(vec![
            big("a"),
            big("b"),
            big("c"),
            overflow(),
            Ok(done()),
        ])),
        Mode::WorkspaceWrite,
        Verdict::Allow,
        Vec::new(),
        None,
    );
    harness.agent.set_micro_compact(75, 4);
    let (events, outcome) = run(&mut harness);

    assert!(
        !events
            .iter()
            .any(|event| matches!(event, Event::Compacted { .. })),
        "{events:?}"
    );
    assert!(
        events
            .iter()
            .any(|event| matches!(event, Event::Trimmed { .. })),
        "{events:?}"
    );
    assert_eq!(outcome.turns, 4);
}

/// An approver that can be asked, and answers each question with the next of `labels`, counting.
struct Spender {
    labels: Vec<&'static str>,
    asked: AtomicUsize,
}

impl Approver for Spender {
    fn approve<'a>(&'a self, _approval: &'a Approval) -> BoxFuture<'a, Verdict> {
        Box::pin(async { Verdict::Allow })
    }

    fn can_ask(&self) -> bool {
        true
    }

    fn ask<'a>(
        &'a self,
        _questions: &'a [prometheus_agent::Question],
    ) -> BoxFuture<'a, prometheus_agent::Answers> {
        let at = self.asked.fetch_add(1, Ordering::SeqCst);
        let label = self.labels[at.min(self.labels.len() - 1)];
        Box::pin(async move {
            prometheus_agent::Answers::Given(vec![prometheus_agent::Answer::Chose(vec![
                label.to_owned(),
            ])])
        })
    }
}

/// A harness whose agent can ask `labels`, and whose every reply costs $1 against the soft mark.
fn spending(labels: Vec<&'static str>, soft: f64) -> (Harness, Arc<Spender>) {
    let replies: Vec<prometheus_ai::Response> = (0..3)
        .map(|n| {
            sized(
                vec![call(&format!("c{n}"), "look", json!({}))],
                StopReason::ToolUse,
                1_000,
            )
        })
        .chain([sized(vec![text("Done.")], StopReason::EndTurn, 1_000)])
        .collect();
    let mut harness = harness(Mode::WorkspaceWrite, Verdict::Allow, replies);
    let spender = Arc::new(Spender {
        labels,
        asked: AtomicUsize::new(0),
    });
    // An agent with the asking approver: it hands its approver to its context.
    let mut agent = Agent::new(
        Arc::clone(&harness.model) as _,
        vec![Arc::clone(&harness.look) as Arc<dyn Tool>],
        Arc::clone(&spender) as _,
        Context::new(
            Policy::new(Mode::WorkspaceWrite, harness.dir.path(), true).expect("policy"),
            harness.dir.path().join(".output"),
        ),
        Config {
            model: "scripted".to_owned(),
            system: vec!["system".to_owned()],
            max_tokens: None,
            tool_deadline: Duration::from_millis(500),
            compact_at: None,
            style: None,
            report: None,
        },
    );
    agent.set_budget(prometheus_agent::Budget {
        usd: None,
        tokens: None,
        turns: None,
        price: Some(prometheus_ai::price::Price::flat(1_000.0, 0.0)),
        soft_usd: Some(soft),
    });
    harness.agent = agent;
    (harness, spender)
}

#[test]
fn a_run_that_crosses_the_cost_mark_asks_and_stops_when_told_to() {
    let (mut harness, spender) = spending(vec!["Stop"], 0.5);
    let (_events, outcome) = run(&mut harness);
    assert_eq!(spender.asked.load(Ordering::SeqCst), 1);
    assert_eq!(outcome.end, End::Budget);
    assert_eq!(outcome.turns, 1, "it stopped at the first mark");
}

#[test]
fn a_run_told_to_go_on_is_asked_again_at_the_next_multiple_and_never_at_its_end() {
    let (mut harness, spender) = spending(vec!["Go on"], 0.5);
    let (_events, outcome) = run(&mut harness);
    assert!(matches!(outcome.end, End::Done { .. }), "{:?}", outcome.end);
    assert_eq!(outcome.turns, 4);
    // $1 after the first reply (mark 0.5), $2 after the second (mark 1.0), $3 after the third (mark
    // 1.5); the fourth reply ends the run, and there is nothing to decide.
    assert_eq!(spender.asked.load(Ordering::SeqCst), 3);
}

/// The result of the call `id` as the screen was told of it.
fn shown(events: &[Event], id: &str) -> (String, Option<std::path::PathBuf>) {
    events
        .iter()
        .find_map(|event| match event {
            Event::ToolFinished {
                id: finished,
                outcome,
                saved,
                ..
            } if finished == id => Some((outcome.content.clone(), saved.clone())),
            _ => None,
        })
        .expect("the call finished")
}

fn tidy_run(input: Value) -> (Vec<Event>, Vec<prometheus_ai::Request>) {
    let mut harness = harness(
        Mode::WorkspaceWrite,
        Verdict::Allow,
        vec![
            reply(vec![call("a", "look", input)], StopReason::ToolUse),
            done(),
        ],
    );
    let (events, _) = run(&mut harness);
    (events, harness.model.requests())
}

#[test]
fn a_json_result_is_minified_for_the_model_and_shown_whole() {
    let pretty = "{\n  \"a\": 1,\n  \"b\": [1,  2]\n}";
    let (events, requests) = tidy_run(json!({"text": pretty, "tidy": "json"}));
    assert_eq!(results_seen(&requests, "a")[0], "{\"a\":1,\"b\":[1,2]}");
    assert_eq!(shown(&events, "a").0, pretty, "the screen keeps the output");
}

#[test]
fn output_a_tool_does_not_tidy_goes_out_byte_exact() {
    let text = "{\n  \"a\": 1\n}\n\n\n\nx   y  ";
    let (_, requests) = tidy_run(json!({"text": text}));
    assert_eq!(results_seen(&requests, "a")[0], text);
}

#[test]
fn prose_has_its_whitespace_collapsed_and_errors_are_left_alone() {
    let (_, requests) = tidy_run(json!({"text": "a   b\n\n\n\nc  ", "tidy": "prose"}));
    assert_eq!(results_seen(&requests, "a")[0], "a b\n\nc");
    let (_, requests) = tidy_run(json!({"text": "a   b", "tidy": "prose", "fail": true}));
    assert_eq!(results_seen(&requests, "a")[0], "a   b");
}

#[test]
fn the_settings_switch_tidying_off() {
    let mut harness = harness(
        Mode::WorkspaceWrite,
        Verdict::Allow,
        vec![
            reply(
                vec![call(
                    "a",
                    "look",
                    json!({"text": "{ \"a\": 1 }", "tidy": "json"}),
                )],
                StopReason::ToolUse,
            ),
            done(),
        ],
    );
    harness.agent.context().live.lock().expect("lock").tidy.json = false;
    run(&mut harness);
    assert_eq!(
        results_seen(&harness.model.requests(), "a")[0],
        "{ \"a\": 1 }"
    );
}

#[test]
fn the_size_limit_is_held_to_the_tidied_text() {
    let numbers = vec!["1"; 5_000].join(",\n    ");
    let pretty = format!("[\n    {numbers}\n]");
    assert!(pretty.len() > MAX_RESULT_BYTES, "over the limit as written");
    let (events, requests) = tidy_run(json!({"text": pretty, "tidy": "json"}));
    let seen = &results_seen(&requests, "a")[0];
    assert!(seen.len() < MAX_RESULT_BYTES && seen.starts_with("[1,1,"));
    assert_eq!(shown(&events, "a").1, None, "nothing was saved to a file");
}

fn with_budget(budget: u32, window: Option<u64>) -> impl FnOnce(&mut Harness) {
    move |harness| {
        let context = harness.agent.context();
        let mut live = context.live.lock().expect("lock");
        live.output_budget = Some(budget);
        live.context_window = window;
    }
}

#[test]
fn the_output_budget_is_offered_and_kept_within_the_window_that_is_left() {
    let mut harness = harness(
        Mode::WorkspaceWrite,
        Verdict::Allow,
        vec![
            sized(
                vec![call("a", "look", json!({}))],
                StopReason::ToolUse,
                15_000,
            ),
            done(),
        ],
    );
    with_budget(32_000, Some(20_000))(&mut harness);
    run(&mut harness);
    let requests = harness.model.requests();
    // First request: nothing used yet, 20 000 less a tenth held back.
    assert_eq!(requests[0].default_max_tokens, Some(18_000));
    // Second: the first prompt held 15 000, which leaves too little; the floor is asked for.
    assert_eq!(requests[1].default_max_tokens, Some(4_096));
    assert_eq!(requests[1].max_tokens, None, "the operator set none");
}

#[test]
fn a_budget_with_an_unknown_window_is_sent_whole_and_none_means_none() {
    let mut budgeted = harness(Mode::WorkspaceWrite, Verdict::Allow, vec![done()]);
    with_budget(32_000, None)(&mut budgeted);
    run(&mut budgeted);
    assert_eq!(
        budgeted.model.requests()[0].default_max_tokens,
        Some(32_000)
    );

    let mut plain = harness(Mode::WorkspaceWrite, Verdict::Allow, vec![done()]);
    run(&mut plain);
    assert_eq!(plain.model.requests()[0].default_max_tokens, None);
}

#[test]
fn a_server_that_refuses_the_budget_is_asked_again_without_it() {
    let refused = Err(prometheus_ai::Error::Api(prometheus_ai::ApiError {
        status: 400,
        kind: None,
        message: "max_tokens is too large: 32000. This model supports at most 16384 completion \
                  tokens"
            .to_owned(),
        request_id: None,
        retry_after: None,
        quota: None,
    }));
    let mut harness = build_on(
        Arc::new(Scripted::from_results(vec![refused, Ok(done())])),
        Mode::WorkspaceWrite,
        Verdict::Allow,
        Vec::new(),
        None,
    );
    with_budget(32_000, None)(&mut harness);
    let (events, outcome) = run(&mut harness);
    let requests = harness.model.requests();
    assert_eq!(requests.len(), 2);
    assert_eq!(requests[0].default_max_tokens, Some(32_000));
    assert_eq!(requests[1].default_max_tokens, None, "asked again without");
    assert_eq!(outcome.turns, 1);
    assert!(
        !events
            .iter()
            .any(|event| matches!(event, Event::Compacted { .. })),
        "a refused budget is not a reason to compact: {events:?}"
    );
}

/// A `before_stop` hook that refuses the end of the run every time, as the operator's own check
/// does when it says the work is not finished.
struct RefusesToEnd;

impl Hooks for RefusesToEnd {
    fn before_stop(&self) -> BoxFuture<'_, Check> {
        Box::pin(async { Check::Say("the check says the work is not finished".to_owned()) })
    }
}

fn checked(replies: Vec<prometheus_ai::Response>) -> Harness {
    let mut harness = harness(Mode::WorkspaceWrite, Verdict::Allow, replies);
    let agent = std::mem::replace(&mut harness.agent, harness_agent_placeholder());
    harness.agent = agent.with_hooks(Arc::new(RefusesToEnd));
    harness
}

/// A harness whose agent is about to be replaced: the test never runs it.
fn harness_agent_placeholder() -> Agent {
    build(
        Mode::WorkspaceWrite,
        Verdict::Allow,
        Vec::new(),
        Vec::new(),
        None,
    )
    .agent
}

#[test]
fn a_refused_stop_answered_by_restating_the_same_position_ends_the_run_as_refused() {
    let refusal = "No. The record covers my work here, not somebody else's trunk.";
    let replies = vec![
        reply(vec![text(refusal)], StopReason::EndTurn),
        // The same position again, in other emphasis: it takes no step towards the check.
        reply(
            vec![text(
                "No — the record covers MY work here, not somebody else's trunk",
            )],
            StopReason::EndTurn,
        ),
        done(),
    ];
    let mut harness = checked(replies);
    let (_, outcome) = run(&mut harness);
    assert_eq!(
        outcome.end,
        End::Refused,
        "a model cannot outlast the operator's check by repeating itself"
    );
    assert_eq!(outcome.turns, 2, "the third reply is never asked for");
}

#[test]
fn a_refused_stop_answered_by_a_tool_call_is_asked_again_as_before() {
    let replies = vec![
        reply(vec![text("Done.")], StopReason::EndTurn),
        // A call is a step towards the work the check says is unfinished: the hook is asked
        // again, and its second refusal is answered with the rest of its usual attempts.
        reply(vec![call("c1", "look", json!({}))], StopReason::ToolUse),
        reply(vec![text("Now it is.")], StopReason::EndTurn),
        reply(vec![text("Now it is, really.")], StopReason::EndTurn),
    ];
    let mut harness = checked(replies);
    let (_, outcome) = run(&mut harness);
    assert_eq!(
        outcome.end,
        End::Refused,
        "the hook kept refusing, and the model then stopped without a call"
    );
    assert!(
        outcome.turns > 2,
        "a call buys another attempt at the check: {}",
        outcome.turns
    );
}

/// A `session_start` hook that puts the session's record in front of the first prompt, as the
/// binary's does.
struct Record;

impl Hooks for Record {
    fn session_start(
        &self,
        _workspace: std::path::PathBuf,
        _model: String,
    ) -> BoxFuture<'_, Check> {
        Box::pin(async { Check::Say("the session record is present".to_owned()) })
    }
}

/// The record reaches the model exactly as the harness wrote it, so a model that cannot tell it
/// from a prompt it has to argue with restates it instead of doing the work.
#[test]
fn a_session_start_note_reaches_the_conversation_as_the_harness_wrote_it() {
    let mut harness =
        harness(Mode::WorkspaceWrite, Verdict::Allow, vec![done()]).hooked(Arc::new(Record));
    let (_, outcome) = run(&mut harness);
    assert!(matches!(outcome.end, End::Done { .. }), "{:?}", outcome.end);

    let requests = harness.model.requests();
    let first = requests.first().expect("a first request");
    let system = first.system.join("\n");
    assert!(
        !system.contains("the session record is present"),
        "the record is the environment's, not a note in the system prompt"
    );
    let shown = format!("{:?}", first.messages);
    assert!(
        shown.contains("the session record is present"),
        "the record is in the conversation for the model: {shown}"
    );
}

// Automatic deliberation: evidence and fresh review at final acceptance.

struct AutoMind;

impl prometheus_agent::Mind for AutoMind {
    fn automatic_deliberation(&self) -> bool {
        true
    }

    fn automatic_review(&self) -> bool {
        true
    }

    fn handoff(&self) -> Option<String> {
        Some("Goal: preserve the exact zero-boundary requirement.".to_owned())
    }
}

struct EvidenceHook {
    values: Mutex<std::collections::VecDeque<prometheus_agent::evidence::ChangeEvidence>>,
    started: std::sync::atomic::AtomicBool,
}

impl EvidenceHook {
    fn new(values: Vec<prometheus_agent::evidence::ChangeEvidence>) -> Self {
        Self {
            values: Mutex::new(values.into()),
            started: std::sync::atomic::AtomicBool::new(false),
        }
    }
}

impl Hooks for EvidenceHook {
    fn change_evidence(&self) -> BoxFuture<'_, Option<prometheus_agent::evidence::ChangeEvidence>> {
        let value = {
            if !self.started.swap(true, Ordering::SeqCst) {
                return Box::pin(async {
                    Some(prometheus_agent::evidence::ChangeEvidence::default())
                });
            }
            let mut values = self.values.lock().expect("evidence");
            if values.len() > 1 {
                values.pop_front()
            } else {
                values.front().cloned()
            }
        };
        Box::pin(async move { value })
    }
}

fn final_evidence(
    verification: prometheus_agent::evidence::Verification,
) -> prometheus_agent::evidence::ChangeEvidence {
    prometheus_agent::evidence::ChangeEvidence {
        revision: 1,
        changed: vec!["src/lib.rs".to_owned()],
        verification,
        exact: true,
        ..prometheus_agent::evidence::ChangeEvidence::default()
    }
}

fn deliberating(
    replies: Vec<prometheus_ai::Response>,
    evidence: Vec<prometheus_agent::evidence::ChangeEvidence>,
) -> Harness {
    let mut harness = harness(Mode::WorkspaceWrite, Verdict::Allow, replies);
    let agent = std::mem::replace(&mut harness.agent, harness_agent_placeholder());
    harness.agent = agent
        .with_hooks(Arc::new(EvidenceHook::new(evidence)))
        .with_mind(Arc::new(AutoMind));
    harness
}

#[test]
fn read_only_work_takes_no_automatic_review() {
    let mut harness = deliberating(
        vec![done()],
        vec![prometheus_agent::evidence::ChangeEvidence::default()],
    );
    let (_, outcome) = run(&mut harness);
    assert!(matches!(outcome.end, End::Done { .. }));
    assert_eq!(harness.model.requests().len(), 1);
}

#[test]
fn a_missing_check_is_corrected_before_one_fresh_review() {
    let mut harness = deliberating(
        vec![
            done(),
            done(),
            reply(
                vec![text(
                    r#"{"verdict":"accept","reason":"covered","findings":[]}"#,
                )],
                StopReason::EndTurn,
            ),
        ],
        vec![
            final_evidence(prometheus_agent::evidence::Verification::NoCheckSinceChange),
            final_evidence(prometheus_agent::evidence::Verification::Passed {
                command: "cargo test".to_owned(),
            }),
        ],
    );
    let (events, outcome) = run(&mut harness);
    assert!(matches!(outcome.end, End::Done { .. }));
    assert_eq!(outcome.turns, 2);
    let requests = harness.model.requests();
    assert_eq!(requests.len(), 3, "two working replies and one review");
    assert!(
        requests[1]
            .messages
            .iter()
            .any(|message| { format!("{message:?}").contains("has no subsequent check") })
    );
    assert!(
        requests[2]
            .system
            .join("\n")
            .contains("independent reviewer")
    );
    assert!(events.iter().any(|event| matches!(
        event,
        Event::Deliberation(event) if event.action == "review"
    )));
}

#[test]
fn one_blocking_review_correction_is_verified_by_the_working_agent() {
    let critique = r#"{"verdict":"revise","reason":"boundary missed","findings":[{"blocking":true,"file":"src/lib.rs","line":4,"requirement":"handle zero","evidence":"zero takes the empty branch","correction":"cover zero"}]}"#;
    let mut harness = deliberating(
        vec![
            done(),
            reply(vec![text(critique)], StopReason::EndTurn),
            done(),
        ],
        vec![final_evidence(
            prometheus_agent::evidence::Verification::Passed {
                command: "cargo test".to_owned(),
            },
        )],
    );
    let (_, outcome) = run(&mut harness);
    assert!(matches!(outcome.end, End::Done { .. }));
    assert_eq!(
        outcome.turns, 2,
        "the critique reopens the working agent once"
    );
    let requests = harness.model.requests();
    assert_eq!(requests.len(), 3, "no second independent review");
    let last = format!("{:?}", requests[2].messages);
    assert!(last.contains("Verify each finding"), "{last}");
    assert!(last.contains("handle zero"), "{last}");
}

#[test]
fn evidence_corrections_end_as_refused_at_the_budget() {
    let mut harness = deliberating(
        vec![done(), done(), done()],
        vec![final_evidence(
            prometheus_agent::evidence::Verification::NoCheckSinceChange,
        )],
    );
    let (_, outcome) = run(&mut harness);
    assert_eq!(outcome.end, End::Refused);
    assert_eq!(outcome.turns, 3);
    assert_eq!(harness.model.requests().len(), 3, "no reviewer is called");
}

#[test]
fn malformed_review_is_inconclusive_and_does_not_loop() {
    let mut harness = deliberating(
        vec![done(), reply(vec![text("not json")], StopReason::EndTurn)],
        vec![final_evidence(
            prometheus_agent::evidence::Verification::Passed {
                command: "cargo test".to_owned(),
            },
        )],
    );
    let (events, outcome) = run(&mut harness);
    assert!(matches!(outcome.end, End::Done { .. }));
    assert_eq!(harness.model.requests().len(), 2);
    assert!(events.iter().any(|event| matches!(
        event,
        Event::Notice(text) if text.contains("inconclusive")
    )));
}

#[test]
fn model_input_cannot_request_an_automatic_advisor_budget() {
    let mut harness = harness(
        Mode::WorkspaceWrite,
        Verdict::Allow,
        vec![
            reply(
                vec![call(
                    "a",
                    "advisor",
                    json!({"question": "review", "automatic": true}),
                )],
                StopReason::ToolUse,
            ),
            done(),
        ],
    );
    let model = Arc::clone(&harness.model);
    harness
        .agent
        .set_shared_advisor(Some(Arc::new(prometheus_agent::Advisor::new(
            model, "reviewer", 0,
        ))));
    let (events, outcome) = run(&mut harness);
    assert!(matches!(outcome.end, End::Done { .. }));
    assert_eq!(
        harness.model.requests().len(),
        2,
        "no extra advisor request"
    );
    let results = events.iter().find_map(|event| match event {
        Event::ToolFinished { outcome, .. } => Some(outcome.content.clone()),
        _ => None,
    });
    let results = results.expect("the advisor tool result");
    assert!(results.contains("0 times this session allows"), "{results}");
}

#[test]
fn automatic_review_does_not_consume_the_manual_advisor_budget() {
    let mut harness = deliberating(
        vec![
            done(),
            reply(
                vec![text(
                    r#"{"verdict":"accept","reason":"covered","findings":[]}"#,
                )],
                StopReason::EndTurn,
            ),
        ],
        vec![final_evidence(
            prometheus_agent::evidence::Verification::Passed {
                command: "cargo test".to_owned(),
            },
        )],
    );
    let model = Arc::clone(&harness.model);
    harness
        .agent
        .set_shared_advisor(Some(Arc::new(prometheus_agent::Advisor::new(
            model, "reviewer", 0,
        ))));
    let (_, outcome) = run(&mut harness);
    assert!(matches!(outcome.end, End::Done { .. }));
    assert_eq!(harness.model.requests().len(), 2);
}

struct CancelEvidence {
    token: prometheus_agent::CancellationToken,
    started: std::sync::atomic::AtomicBool,
}

impl Hooks for CancelEvidence {
    fn change_evidence(&self) -> BoxFuture<'_, Option<prometheus_agent::evidence::ChangeEvidence>> {
        if !self.started.swap(true, Ordering::SeqCst) {
            return Box::pin(async { Some(prometheus_agent::evidence::ChangeEvidence::default()) });
        }
        self.token.cancel();
        Box::pin(async {
            Some(final_evidence(
                prometheus_agent::evidence::Verification::Passed {
                    command: "cargo test".to_owned(),
                },
            ))
        })
    }
}

#[test]
fn cancellation_during_acceptance_is_not_a_clean_finish() {
    let mut harness = harness(Mode::WorkspaceWrite, Verdict::Allow, vec![done()]);
    let token = harness.agent.cancel_token();
    let agent = std::mem::replace(&mut harness.agent, harness_agent_placeholder());
    harness.agent = agent
        .with_hooks(Arc::new(CancelEvidence {
            token,
            started: std::sync::atomic::AtomicBool::new(false),
        }))
        .with_mind(Arc::new(AutoMind));
    let (_, outcome) = run(&mut harness);
    assert_eq!(outcome.end, End::Cancelled);
    assert_eq!(
        harness.model.requests().len(),
        1,
        "no review runs after cancellation"
    );
}

struct GoalShell;

impl Tool for GoalShell {
    fn spec(&self) -> ToolSpec {
        ToolSpec {
            name: "bash".to_owned(),
            description: "A goal-check shell.".to_owned(),
            input_schema: json!({"type": "object"}),
        }
    }

    fn access(&self, input: &Value, _context: &Context) -> Result<Access, String> {
        Ok(Access::command(
            input
                .get("command")
                .and_then(Value::as_str)
                .unwrap_or_default(),
        ))
    }

    fn is_read_only(&self, _input: &Value) -> bool {
        false
    }

    fn summary(&self, input: &Value) -> String {
        input.to_string()
    }

    fn run<'a>(&'a self, _input: Value, _context: &'a Context) -> BoxFuture<'a, Outcome> {
        Box::pin(async { Outcome::ok("ok").with_exit(0) })
    }
}

impl ToolSource for GoalShell {
    fn tools(&self) -> Vec<Arc<dyn Tool>> {
        vec![Arc::new(Self)]
    }
}

#[derive(Default)]
struct GoalHooks(Mutex<Vec<String>>);

impl Hooks for GoalHooks {
    fn finished<'a>(&'a self, finished: Finished<'a>) -> BoxFuture<'a, ()> {
        self.0
            .lock()
            .expect("goal hooks")
            .push(format!("{}:{}", finished.call.id, finished.call.name));
        Box::pin(async {})
    }
}

#[test]
fn a_goal_check_reaches_the_recording_hooks() {
    let mut harness = harness(Mode::WorkspaceWrite, Verdict::Allow, Vec::new());
    harness.agent.add_tool_source(Arc::new(GoalShell));
    let hooks = Arc::new(GoalHooks::default());
    let agent = std::mem::replace(&mut harness.agent, harness_agent_placeholder());
    harness.agent = agent.with_hooks(Arc::clone(&hooks) as _);
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("runtime");
    let evidence = runtime.block_on(harness.agent.check_command(&prometheus_agent::goal::Check {
        command: "cargo test".to_owned(),
        expect: prometheus_agent::goal::Expect::ExitZero,
        timeout: 5,
    }));
    assert!(evidence.ok);
    assert_eq!(
        hooks.0.lock().expect("goal hooks").as_slice(),
        ["goal-0:bash"]
    );
}

#[test]
fn structured_handoff_survives_compaction_and_replay() {
    let replies = vec![
        sized(
            vec![call("a", "look", json!({}))],
            StopReason::ToolUse,
            1_000,
        ),
        reply(
            vec![text(
                "<summary>Looked once; the boundary remains open.</summary>",
            )],
            StopReason::EndTurn,
        ),
        done(),
    ];
    let mut harness = deliberating(
        replies,
        vec![prometheus_agent::evidence::ChangeEvidence::default()],
    );
    harness.agent.set_compact_at(Some(500));
    let (events, _) = run(&mut harness);
    let message = events.iter().find_map(|event| match event {
        Event::Compacted { message, .. } => Some(message.clone()),
        _ => None,
    });
    let message = message.expect("a compaction message");
    let Message::User { content } = &message else {
        panic!("the compaction is a user message");
    };
    let handoff = content.iter().find_map(|block| match block {
        ContentBlock::Note { source, text, .. } if source == "handoff" => Some(text),
        _ => None,
    });
    let handoff = handoff.expect("structured handoff");
    assert!(handoff.contains("zero-boundary requirement"), "{handoff}");
    assert!(handoff.contains("Recorded change revision"), "{handoff}");
    assert!(handoff.contains("Automatic deliberation"), "{handoff}");

    let mut resumed = harness_with(
        Mode::WorkspaceWrite,
        Verdict::Allow,
        vec![done()],
        vec![message],
    );
    run(&mut resumed);
    let requests = resumed.model.requests();
    let replayed = format!("{:?}", requests[0].messages);
    assert!(replayed.contains("zero-boundary requirement"), "{replayed}");
    assert!(replayed.contains("Recorded change revision"), "{replayed}");
}

#[test]
fn a_post_compaction_review_does_not_treat_the_summary_as_an_operator_request() {
    let replies = vec![
        sized(
            vec![call("a", "look", json!({}))],
            StopReason::ToolUse,
            1_000,
        ),
        reply(
            vec![text(
                "<summary>Looked once; this sentence is not an operator requirement.</summary>",
            )],
            StopReason::EndTurn,
        ),
        done(),
        reply(
            vec![text(
                r#"{"verdict":"accept","reason":"covered","findings":[]}"#,
            )],
            StopReason::EndTurn,
        ),
    ];
    let mut harness = deliberating(
        replies,
        vec![final_evidence(
            prometheus_agent::evidence::Verification::Passed {
                command: "cargo test".to_owned(),
            },
        )],
    );
    harness.agent.set_compact_at(Some(500));
    run(&mut harness);
    let requests = harness.model.requests();
    assert_eq!(
        requests.len(),
        4,
        "tool turn, summary, final answer, review"
    );
    let reviewer = format!("{:?}", requests[3].messages);
    assert!(
        !reviewer.contains("this sentence is not an operator requirement"),
        "the model-written summary must stay out of operator requirements: {reviewer}"
    );
    assert!(reviewer.contains("zero-boundary requirement"), "{reviewer}");
}

// Dev steering: a developer's hand on the session.

/// Runs the agent beside `driver`, which gets the dev handle and a receiver subscribed before the
/// run starts, so it cannot miss the first pause.
fn run_with_driver<F, Fut>(
    harness: &mut Harness,
    driver: F,
) -> (Vec<Event>, prometheus_agent::RunOutcome)
where
    F: FnOnce(
        prometheus_agent::Dev,
        tokio::sync::broadcast::Receiver<prometheus_agent::DevEvent>,
    ) -> Fut,
    Fut: std::future::Future<Output = ()>,
{
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("runtime");
    let dev = harness.agent.dev().clone();
    dev.enable();
    let events_in = dev.subscribe();
    let mut events = Vec::new();
    let mut sink = |event| events.push(event);
    let (outcome, ()) = runtime.block_on(async {
        tokio::join!(
            harness.agent.run("Do the thing.", &mut sink),
            driver(dev, events_in)
        )
    });
    (events, outcome.expect("run"))
}

/// The next dev event, within a few seconds.
async fn next_dev(
    events: &mut tokio::sync::broadcast::Receiver<prometheus_agent::DevEvent>,
) -> prometheus_agent::DevEvent {
    tokio::time::timeout(Duration::from_secs(5), events.recv())
        .await
        .expect("a dev event in time")
        .expect("the channel is open")
}

#[test]
fn a_made_up_result_answers_the_call_without_running_it() {
    let mut h = harness(
        Mode::WorkspaceWrite,
        Verdict::Allow,
        vec![
            reply(vec![call("t1", "look", json!({}))], StopReason::ToolUse),
            done(),
        ],
    );
    h.agent.dev().enable();
    h.agent.dev().add_override(prometheus_agent::dev::Override {
        tool: "look".into(),
        input_contains: None,
        result: "FAKE: the build is broken".into(),
        is_error: true,
        once: false,
    });
    run(&mut h);
    assert_eq!(single(&h), ("FAKE: the build is broken".to_owned(), true));
    assert_eq!(
        h.look.max_running.load(Ordering::SeqCst),
        0,
        "the tool never ran"
    );
}

#[test]
fn a_run_stopped_before_a_request_takes_edits_and_sends_them() {
    let mut h = harness(Mode::WorkspaceWrite, Verdict::Allow, vec![done()]);
    h.agent
        .dev()
        .add_break(prometheus_agent::dev::Breakpoint::BeforeRequest);
    let (events, _) = run_with_driver(&mut h, |dev, mut rx| async move {
        let prometheus_agent::DevEvent::Paused(point) = next_dev(&mut rx).await else {
            panic!("expected a pause");
        };
        assert_eq!(
            point,
            prometheus_agent::dev::PausePoint::Request { round: 1 }
        );
        let view = dev.view();
        assert_eq!(view.history.len(), 1);
        assert_eq!(view.paused, Some(point));
        dev.queue_edit(
            Some(view.rev),
            vec![prometheus_agent::dev::Edit::Replace {
                at: 0,
                message: Message::user_text("Do the other thing."),
            }],
        );
        assert!(matches!(
            next_dev(&mut rx).await,
            prometheus_agent::DevEvent::Rewritten { .. }
        ));
        // What the next request will carry is already readable.
        assert_eq!(
            dev.view().request,
            vec![Message::user_text("Do the other thing.")]
        );
        assert!(dev.resume(prometheus_agent::dev::Resume::default()));
        assert_eq!(next_dev(&mut rx).await, prometheus_agent::DevEvent::Resumed);
    });
    let requests = h.model.requests();
    assert_eq!(requests.len(), 1);
    assert_eq!(
        requests[0].messages,
        vec![Message::user_text("Do the other thing.")]
    );
    assert!(
        events
            .iter()
            .any(|event| matches!(event, Event::Rewritten { rev: 1, .. })),
        "a recorder hears of the rewrite"
    );
}

#[test]
fn an_edit_made_against_an_old_revision_is_refused() {
    let mut h = harness(Mode::WorkspaceWrite, Verdict::Allow, vec![done()]);
    h.agent
        .dev()
        .add_break(prometheus_agent::dev::Breakpoint::BeforeRequest);
    run_with_driver(&mut h, |dev, mut rx| async move {
        next_dev(&mut rx).await;
        dev.queue_edit(
            Some(dev.rev() + 7),
            vec![prometheus_agent::dev::Edit::Delete { at: 0 }],
        );
        let prometheus_agent::DevEvent::Refused { why } = next_dev(&mut rx).await else {
            panic!("expected a refusal");
        };
        assert!(why.contains("history moved"), "{why}");
        let _was_stopped = dev.resume(prometheus_agent::dev::Resume::default());
    });
    assert_eq!(
        h.model.requests()[0].messages,
        vec![Message::user_text("Do the thing.")],
        "the history is as it was"
    );
}

#[test]
fn a_tool_stopped_before_it_runs_can_be_answered_by_the_developer() {
    let mut h = harness(
        Mode::WorkspaceWrite,
        Verdict::Allow,
        vec![
            reply(vec![call("t1", "look", json!({}))], StopReason::ToolUse),
            done(),
        ],
    );
    h.agent
        .dev()
        .add_break(prometheus_agent::dev::Breakpoint::BeforeTool { glob: "lo*".into() });
    run_with_driver(&mut h, |dev, mut rx| async move {
        let prometheus_agent::DevEvent::Paused(point) = next_dev(&mut rx).await else {
            panic!("expected a pause");
        };
        assert!(matches!(
            point,
            prometheus_agent::dev::PausePoint::BeforeTool { ref tool, .. } if tool == "look"
        ));
        let _was_stopped = dev.resume(prometheus_agent::dev::Resume {
            step: false,
            result: Some("MADE UP".into()),
            is_error: false,
        });
    });
    assert_eq!(single(&h), ("MADE UP".to_owned(), false));
    assert_eq!(h.look.max_running.load(Ordering::SeqCst), 0);
}

#[test]
fn a_result_can_be_replaced_after_the_tool_ran() {
    let mut h = harness(
        Mode::WorkspaceWrite,
        Verdict::Allow,
        vec![
            reply(vec![call("t1", "look", json!({}))], StopReason::ToolUse),
            done(),
        ],
    );
    h.agent
        .dev()
        .add_break(prometheus_agent::dev::Breakpoint::AfterTool { glob: "*".into() });
    run_with_driver(&mut h, |dev, mut rx| async move {
        let prometheus_agent::DevEvent::Paused(point) = next_dev(&mut rx).await else {
            panic!("expected a pause");
        };
        assert!(matches!(
            point,
            prometheus_agent::dev::PausePoint::AfterTool { ref result, .. } if result.starts_with("ran")
        ));
        let _was_stopped = dev.resume(prometheus_agent::dev::Resume {
            step: false,
            result: Some("REWRITTEN".into()),
            is_error: true,
        });
    });
    assert_eq!(single(&h), ("REWRITTEN".to_owned(), true));
    assert_eq!(h.look.max_running.load(Ordering::SeqCst), 1);
}

#[test]
fn stepping_stops_again_at_the_next_place() {
    let mut h = harness(
        Mode::WorkspaceWrite,
        Verdict::Allow,
        vec![
            reply(vec![call("t1", "look", json!({}))], StopReason::ToolUse),
            done(),
        ],
    );
    h.agent
        .dev()
        .add_break(prometheus_agent::dev::Breakpoint::Round { n: 1 });
    run_with_driver(&mut h, |dev, mut rx| async move {
        let mut seen = Vec::new();
        for _ in 0..4 {
            let prometheus_agent::DevEvent::Paused(point) = next_dev(&mut rx).await else {
                panic!("expected a pause");
            };
            seen.push(point);
            let _was_stopped = dev.resume(prometheus_agent::dev::Resume {
                step: seen.len() < 4,
                ..prometheus_agent::dev::Resume::default()
            });
            assert_eq!(next_dev(&mut rx).await, prometheus_agent::DevEvent::Resumed);
        }
        let kinds: Vec<&str> = seen
            .iter()
            .map(|point| match point {
                prometheus_agent::dev::PausePoint::Request { .. } => "request",
                prometheus_agent::dev::PausePoint::BeforeTool { .. } => "before",
                prometheus_agent::dev::PausePoint::AfterTool { .. } => "after",
            })
            .collect();
        assert_eq!(kinds, ["request", "before", "after", "request"]);
    });
}

#[test]
fn an_idle_edit_can_be_undone_and_a_replay_asks_again_from_it() {
    let mut h = harness(Mode::WorkspaceWrite, Verdict::Allow, vec![done(), done()]);
    h.agent.dev().enable();
    run(&mut h);
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("runtime");
    let before = h.agent.dev_view();
    assert_eq!(before.history.len(), 2);

    let (rev, _) = h
        .agent
        .dev_edit(
            Some(before.rev),
            &[prometheus_agent::dev::Edit::Replace {
                at: 0,
                message: Message::user_text("Do it differently."),
            }],
            &mut |_| {},
        )
        .expect("applied");
    assert_eq!(rev, before.rev + 1);
    let stale = h.agent.dev_edit(
        Some(before.rev),
        &[prometheus_agent::dev::Edit::Delete { at: 0 }],
        &mut |_| {},
    );
    assert!(stale.is_err(), "the revision moved");

    runtime
        .block_on(h.agent.run_replay(&mut |_| {}))
        .expect("replay");
    let requests = h.model.requests();
    assert_eq!(
        requests[1].messages,
        vec![Message::user_text("Do it differently.")],
        "the reply was dropped and the edit is what is asked"
    );

    // Undo steps back through the replay's truncation and the edit.
    for _ in 0..2 {
        let rev = h.agent.dev().rev();
        h.agent
            .dev_edit(Some(rev), &[prometheus_agent::dev::Edit::Undo], &mut |_| {})
            .expect("undone");
    }
    assert_eq!(
        h.agent.dev_view().history[0].message,
        Message::user_text("Do the thing.")
    );
}

/// A subagent shares its parent's live settings but is built from the configuration the session
/// started with: it must not put that startup style and limit back over the operator's changes.
#[test]
fn a_subagent_does_not_reset_the_style_or_limit_the_operator_changed() {
    let mut harness = harness(Mode::WorkspaceWrite, Verdict::Allow, Vec::new());
    harness
        .agent
        .set_style(Some("# Response style: concise".to_owned()), None);
    harness.agent.set_compact_at(Some(5_000));

    let child = harness
        .agent
        .context()
        .for_subagent(CancellationToken::new(), false);
    let startup = Config {
        model: "scripted".to_owned(),
        system: vec!["system".to_owned()],
        max_tokens: None,
        tool_deadline: Duration::from_millis(500),
        compact_at: Some(1_000),
        style: Some("# Response style: caveman".to_owned()),
        report: None,
    };
    let _subagent = Agent::new(
        Arc::clone(&harness.model) as _,
        Vec::new(),
        Arc::clone(&harness.approver) as _,
        child,
        startup,
    );

    let live = harness.agent.context().live.lock().expect("live settings");
    assert_eq!(live.style.as_deref(), Some("# Response style: concise"));
    assert_eq!(live.compact_at, Some(5_000));
}

/// The operator's style is in the next request of the main agent after a subagent was built.
#[test]
fn the_style_still_ends_the_system_prompt_after_a_subagent_was_built() {
    let mut harness = harness(
        Mode::WorkspaceWrite,
        Verdict::Allow,
        vec![reply(vec![text("done")], StopReason::EndTurn)],
    );
    harness
        .agent
        .set_style(Some("# Response style: concise".to_owned()), None);
    let child = harness
        .agent
        .context()
        .for_subagent(CancellationToken::new(), false);
    let _subagent = Agent::new(
        Arc::clone(&harness.model) as _,
        Vec::new(),
        Arc::clone(&harness.approver) as _,
        child,
        Config {
            model: "scripted".to_owned(),
            system: vec!["system".to_owned()],
            max_tokens: None,
            tool_deadline: Duration::from_millis(500),
            compact_at: None,
            style: None,
            report: None,
        },
    );
    run(&mut harness);
    let requests = harness.model.requests();
    let system = &requests[0].system;
    assert_eq!(
        system.last().map(String::as_str),
        Some("# Response style: concise"),
        "{system:?}"
    );
}

/// What the style notes in a request's last turn say.
fn style_notes(request: &prometheus_ai::Request) -> Vec<String> {
    last_turn(request)
        .into_iter()
        .filter_map(|block| match block {
            ContentBlock::Note { source, text, turn } if source == "style" => {
                assert!(turn, "a style note concerns the next reply only");
                Some(text)
            }
            _ => None,
        })
        .collect()
}

fn assert_no_style_note(request: &prometheus_ai::Request) {
    let notes = style_notes(request);
    assert_eq!(notes.len(), 0, "{notes:?}");
}

/// A harness whose agent has a style and its reminder.
fn styled(replies: Vec<prometheus_ai::Response>) -> Harness {
    let mut harness = harness(Mode::WorkspaceWrite, Verdict::Allow, replies);
    harness.agent.set_style(
        Some("# Response style: concise".to_owned()),
        Some("Lead with the result.".to_owned()),
    );
    harness
}

#[test]
fn a_short_fresh_session_gets_no_style_note() {
    let mut harness = styled(vec![
        sized(
            vec![call("a", "look", json!({}))],
            StopReason::ToolUse,
            3_000,
        ),
        reply(vec![text("Done.")], StopReason::EndTurn),
    ]);
    run(&mut harness);
    for request in harness.model.requests() {
        assert_no_style_note(&request);
    }
}

/// Three read-only calls that each return about 28 kB, so a round adds about 84 kB of text.
fn heavy_round(prefix: &str) -> prometheus_ai::Response {
    reply(
        (0..3)
            .map(|index| {
                call(
                    &format!("{prefix}{index}"),
                    "look",
                    json!({"output_bytes": 28_000}),
                )
            })
            .collect(),
        StopReason::ToolUse,
    )
}

#[test]
fn the_style_is_put_back_in_front_of_the_model_each_stride_of_conversation_growth() {
    let mut harness = styled(vec![
        heavy_round("a"),
        reply(
            vec![call("b", "look", json!({"output_bytes": 5_000}))],
            StopReason::ToolUse,
        ),
        heavy_round("c"),
        reply(vec![text("Done.")], StopReason::EndTurn),
    ]);
    harness.agent.set_style_cadence(80_000, 10);
    run(&mut harness);
    let requests = harness.model.requests();
    assert_no_style_note(&requests[0]);
    assert_eq!(
        style_notes(&requests[1]),
        ["Style reminder: Lead with the result."],
        "84 kB is past the first stride"
    );
    assert_no_style_note(&requests[2]);
    assert_eq!(
        style_notes(&requests[3]),
        ["Style reminder: Lead with the result."],
        "another 84 kB is past the next"
    );
}

#[test]
fn the_providers_usage_does_not_decide_when_the_style_comes_back() {
    // A provider that reports only the uncached part of the prompt, or nothing, swings the
    // number from round to round: the reminder must not follow it.
    let mut harness = styled(vec![
        sized(
            vec![call("a", "look", json!({}))],
            StopReason::ToolUse,
            40_000,
        ),
        sized(vec![call("b", "look", json!({}))], StopReason::ToolUse, 500),
        sized(
            vec![call("c", "look", json!({}))],
            StopReason::ToolUse,
            45_000,
        ),
        sized(vec![call("d", "look", json!({}))], StopReason::ToolUse, 0),
        sized(
            vec![call("e", "look", json!({}))],
            StopReason::ToolUse,
            60_000,
        ),
        reply(vec![text("Done.")], StopReason::EndTurn),
    ]);
    run(&mut harness);
    for request in harness.model.requests() {
        assert_no_style_note(&request);
    }
}

#[test]
fn a_resumed_long_conversation_is_reminded_on_its_first_round() {
    let mut harness = styled(vec![reply(vec![text("Done.")], StopReason::EndTurn)]);
    harness.agent.set_style_cadence(80_000, 10);
    harness.agent.set_history(
        vec![
            Message::user_text("x".repeat(100_000)),
            Message::Assistant {
                content: vec![text("Noted.")],
            },
        ],
        90_000,
    );
    run(&mut harness);
    let requests = harness.model.requests();
    assert_eq!(
        style_notes(&requests[0]),
        ["Style reminder: Lead with the result."]
    );
}

#[test]
fn the_style_is_repeated_after_the_configured_operator_runs_however_short() {
    let mut harness = styled(
        (0..11)
            .map(|_| reply(vec![text("Ok.")], StopReason::EndTurn))
            .collect(),
    );
    harness.agent.set_style_cadence(80_000, 10);
    for _ in 0..11 {
        run(&mut harness);
    }
    let requests = harness.model.requests();
    for (index, request) in requests.iter().enumerate() {
        assert_eq!(
            !style_notes(request).is_empty(),
            index == 9,
            "run {} of 11",
            index + 1
        );
    }
}

#[test]
fn a_reply_that_stops_on_its_next_step_is_told_in_the_conversation_not_asked_again_at_once() {
    let replies = vec![
        reply(
            vec![text("Tests pass. Now I will run the linter.")],
            StopReason::EndTurn,
        ),
        reply(vec![text("Linted.")], StopReason::EndTurn),
    ];
    let mut harness = harness(Mode::WorkspaceWrite, Verdict::Allow, replies);
    run(&mut harness);
    assert_eq!(harness.model.requests().len(), 1, "no new reply at once");
    let told = harness.agent.messages().iter().any(|message| {
        matches!(message, Message::User { content }
            if content.iter().any(|block| matches!(block,
                ContentBlock::Note { source, .. } if source == "habits")))
    });
    assert!(told, "the word is in the conversation for the next message");
}

#[test]
fn the_operator_may_have_a_reply_that_stops_on_its_next_step_asked_again_at_once() {
    let replies = vec![
        reply(
            vec![text("Tests pass. Now I will run the linter.")],
            StopReason::EndTurn,
        ),
        reply(vec![text("Linted.")], StopReason::EndTurn),
    ];
    let mut harness = harness(Mode::WorkspaceWrite, Verdict::Allow, replies);
    harness.agent.set_nudge_replies(true);
    run(&mut harness);
    assert_eq!(harness.model.requests().len(), 2, "sent back for the step");
}

#[test]
fn by_default_the_style_is_not_repeated_for_forty_short_runs() {
    let mut harness = styled(
        (0..41)
            .map(|_| reply(vec![text("Ok.")], StopReason::EndTurn))
            .collect(),
    );
    for _ in 0..41 {
        run(&mut harness);
    }
    let requests = harness.model.requests();
    for (index, request) in requests.iter().enumerate() {
        assert_eq!(
            !style_notes(request).is_empty(),
            index == 39,
            "run {} of 41",
            index + 1
        );
    }
}

#[test]
fn switching_the_style_tells_the_model_not_to_copy_its_earlier_replies() {
    let mut harness = styled(vec![
        reply(vec![text("First.")], StopReason::EndTurn),
        reply(vec![text("Second.")], StopReason::EndTurn),
        reply(vec![text("Third.")], StopReason::EndTurn),
    ]);
    run(&mut harness);
    harness.agent.set_style(
        Some("# Response style: caveman".to_owned()),
        Some("Caveman voice.".to_owned()),
    );
    run(&mut harness);
    run(&mut harness);
    let requests = harness.model.requests();
    assert_no_style_note(&requests[0]);
    let [switch] = style_notes(&requests[1]).try_into().expect("one note");
    assert!(
        switch.contains("changed the response style")
            && switch.contains("do not copy them")
            && switch.ends_with("Caveman voice."),
        "{switch}"
    );
    assert_no_style_note(&requests[2]);
}

#[test]
fn a_switch_while_a_run_is_going_is_told_at_its_next_round() {
    let mut harness = styled(vec![
        reply(vec![call("a", "look", json!({}))], StopReason::ToolUse),
        reply(vec![text("Done.")], StopReason::EndTurn),
    ]);
    let live = Arc::clone(&harness.agent.context().live);
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("runtime");
    runtime
        .block_on(harness.agent.run("Do the thing.", &mut |event| {
            // The operator switches the style while the first tool call is finishing.
            if matches!(event, Event::ToolFinished { .. }) {
                let mut live = live.lock().expect("live settings");
                live.style = Some("# Response style: caveman".to_owned());
                live.style_reminder = Some("Caveman voice.".to_owned());
            }
        }))
        .expect("run");
    let requests = harness.model.requests();
    assert_no_style_note(&requests[0]);
    assert_eq!(
        style_notes(&requests[1]).len(),
        1,
        "{:?}",
        last_turn(&requests[1])
    );
}

#[test]
fn a_compaction_is_followed_by_a_style_note() {
    let replies = vec![
        sized(
            vec![call("a", "look", json!({}))],
            StopReason::ToolUse,
            1_000,
        ),
        reply(
            vec![text("<summary>Looked once; found nothing.</summary>")],
            StopReason::EndTurn,
        ),
        reply(vec![text("Done.")], StopReason::EndTurn),
    ];
    let mut harness = compacting(replies, Vec::new(), 500);
    harness.agent.set_style(
        Some("# Response style: concise".to_owned()),
        Some("Lead with the result.".to_owned()),
    );
    run(&mut harness);
    let requests = harness.model.requests();
    assert_no_style_note(&requests[0]);
    assert_eq!(
        style_notes(&requests[2]),
        ["Style reminder: Lead with the result."],
        "the summary keeps no register"
    );
}

#[test]
fn a_refused_request_and_its_compaction_leave_one_style_note() {
    let mut harness = build_on(
        Arc::new(Scripted::from_results(vec![
            overflow(),
            Ok(summary()),
            Ok(done()),
        ])),
        Mode::WorkspaceWrite,
        Verdict::Allow,
        earlier_exchange(),
        None,
    );
    harness.agent.set_style(
        Some("# Response style: concise".to_owned()),
        Some("Lead with the result.".to_owned()),
    );
    run(&mut harness);
    let requests = harness.model.requests();
    let notes: usize = requests
        .iter()
        .map(|request| style_notes(request).len())
        .max()
        .unwrap_or(0);
    assert_eq!(notes, 1, "never stacked in one request");
    assert_eq!(
        style_notes(requests.last().expect("a request")),
        ["Style reminder: Lead with the result."]
    );
}

#[test]
fn a_session_with_no_style_reminder_gets_no_note() {
    let mut harness = harness(
        Mode::WorkspaceWrite,
        Verdict::Allow,
        vec![reply(vec![text("Done.")], StopReason::EndTurn)],
    );
    harness
        .agent
        .set_style(Some("# Response style: concise".to_owned()), None);
    harness.agent = harness.agent.with_prompt_tokens(90_000);
    run(&mut harness);
    assert_no_style_note(&harness.model.requests()[0]);
}

#[test]
fn a_subagent_is_not_reminded_of_the_style() {
    let harness = styled(vec![reply(vec![text("Done.")], StopReason::EndTurn)]);
    let child = harness
        .agent
        .context()
        .for_subagent(CancellationToken::new(), false);
    let mut subagent = Agent::new(
        Arc::clone(&harness.model) as _,
        Vec::new(),
        Arc::clone(&harness.approver) as _,
        child,
        Config {
            model: "scripted".to_owned(),
            system: vec!["system".to_owned()],
            max_tokens: None,
            tool_deadline: Duration::from_millis(500),
            compact_at: None,
            style: None,
            report: None,
        },
    )
    .with_prompt_tokens(90_000);
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("runtime");
    runtime
        .block_on(subagent.run("Do the thing.", &mut |_| {}))
        .expect("run");
    assert_no_style_note(&harness.model.requests()[0]);
}

/// A subagent shares the operator's live settings with its parent but runs on a model of its own:
/// it compacts at the limit its spawner resolved for that model, not at the parent's.
#[test]
fn a_subagent_compacts_at_the_limit_of_its_own_model() {
    let replies = vec![
        sized(
            vec![call("a", "look", json!({}))],
            StopReason::ToolUse,
            1_000,
        ),
        reply(
            vec![text("<summary>Looked once; found nothing.</summary>")],
            StopReason::EndTurn,
        ),
        reply(vec![text("Done.")], StopReason::EndTurn),
    ];
    // The live record says nothing about compacting (the parent's window is its own business);
    // the subagent's configuration says 500.
    let mut harness = build_in(
        Arc::new(Scripted::new(replies)),
        Mode::WorkspaceWrite,
        Verdict::Allow,
        Vec::new(),
        Some(500),
        |context| context.for_subagent(CancellationToken::new(), false),
    );
    let (events, _outcome) = run(&mut harness);
    assert!(
        events
            .iter()
            .any(|event| matches!(event, Event::Compacted { .. })),
        "{events:?}"
    );
}

#[test]
fn steers_that_arrive_together_are_one_message_and_each_is_still_announced() {
    let replies = vec![
        reply(vec![call("a", "look", json!({}))], StopReason::ToolUse),
        done(),
    ];
    let mut harness = build_in(
        Arc::new(Scripted::new(replies)),
        Mode::WorkspaceWrite,
        Verdict::Allow,
        Vec::new(),
        None,
        |context| {
            context.steer(1, vec![text("use the cache")]);
            context.steer(
                2,
                vec![
                    text("and skip the tests"),
                    ContentBlock::Image {
                        media_type: "image/png".to_owned(),
                        data: "iVBORw0K".to_owned(),
                    },
                ],
            );
            context
        },
    );
    let (events, _) = run(&mut harness);

    let announced: Vec<(u64, String)> = events
        .iter()
        .filter_map(|event| match event {
            Event::Steered { id, text } => Some((*id, text.clone())),
            _ => None,
        })
        .collect();
    assert_eq!(
        announced,
        [
            (1, "use the cache".to_owned()),
            (2, "and skip the tests".to_owned())
        ],
        "one announcement for each, by its own id"
    );

    let requests = harness.model.requests();
    let last = requests.last().expect("a request");
    let carrying: Vec<&Vec<ContentBlock>> = last
        .messages
        .iter()
        .filter_map(|message| {
            match message {
            Message::User { content }
                if content.iter().any(|block| {
                    matches!(block, ContentBlock::Text { text } if text.contains("use the cache"))
                }) =>
            {
                Some(content)
            }
            _ => None,
        }
        })
        .collect();
    assert_eq!(carrying.len(), 1, "one user message holds both steers");
    let content = carrying[0];
    let words: String = content
        .iter()
        .filter_map(|block| match block {
            ContentBlock::Text { text } => Some(text.as_str()),
            _ => None,
        })
        .collect();
    // Steered before the first request, they join the prompt's own message; the model still sees
    // one message, with the two steers in order and a paragraph apart.
    assert!(
        words.ends_with("use the cache\n\nand skip the tests"),
        "{words}"
    );
    assert!(
        content
            .iter()
            .any(|block| matches!(block, ContentBlock::Image { .. })),
        "the image rides along"
    );
    let notes = content
        .iter()
        .filter(|block| matches!(block, ContentBlock::Note { .. }))
        .count();
    assert_eq!(notes, 1, "one note, not one for each steer");
}

/// L4: a subagent that ran in a worktree cannot be resumed in the workspace, where every path in
/// its history would point at the wrong files.
#[test]
fn an_isolated_subagent_cannot_be_resumed_in_the_workspace() {
    let model = Arc::new(Scripted::new([
        reply(
            vec![call(
                "t",
                "task",
                json!({"prompt": "Work.", "isolation": "worktree", "description": "a task", "background": false}),
            )],
            StopReason::ToolUse,
        ),
        reply(vec![text("Done in isolation.")], StopReason::EndTurn),
        done(),
        reply(
            vec![call(
                "t2",
                "task",
                json!({"prompt": "More.", "resume": "s1", "description": "resume it", "background": false}),
            )],
            StopReason::ToolUse,
        ),
        done(),
    ]));
    let (dir, mut agent, _) = with_subagents(&model);
    let git = |args: &[&str]| {
        let status = std::process::Command::new("git")
            .arg("-C")
            .arg(dir.path())
            .args([
                "-c",
                "user.name=T",
                "-c",
                "user.email=t@example.com",
                "-c",
                "commit.gpgsign=false",
            ])
            .args(args)
            .status()
            .expect("git runs");
        assert!(status.success(), "git {args:?}");
    };
    git(&["init", "-q"]);
    git(&["commit", "-q", "--allow-empty", "-m", "seed"]);
    run_once(&mut agent, "Go.");
    let (report, is_error) = first_result(&model.requests()[2]);
    assert!(!is_error, "{report}");
    assert!(report.contains("Done in isolation."), "{report}");

    run_once(&mut agent, "Carry on with it.");
    let (message, is_error) = first_result(&model.requests()[4]);
    assert!(is_error, "{message}");
    assert!(
        message.contains("worktree of its own") && message.contains("Start a new subagent"),
        "{message}"
    );
}
