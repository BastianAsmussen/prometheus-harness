//! The `advisor` tool against scripted models: what the advisor is sent, what it may read, what
//! comes back, and what bounds it.

use std::sync::{Arc, Mutex};
use std::time::Duration;

use futures_util::future::BoxFuture;
use prometheus_agent::{
    Advisor, Agent, Approval, Approver, Config, Context, Event, Outcome, Tool, Verdict,
};
use prometheus_ai::scripted::{Scripted, reply};
use prometheus_ai::{ContentBlock, Message, StopReason, ToolSpec};
use prometheus_policy::{Access, Mode, Policy};
use serde_json::{Value, json};

/// A `read` that answers with the path it was asked for, and counts its calls.
#[derive(Default)]
struct Reader {
    calls: Mutex<Vec<Value>>,
    /// What happened and in which order, shared with the advisor's model.
    log: Arc<Mutex<Vec<String>>>,
}

/// An advisor model that notes in the shared log when it is first asked, then plays its script.
struct Logged {
    inner: Arc<Scripted>,
    log: Arc<Mutex<Vec<String>>>,
}

impl prometheus_ai::Model for Logged {
    fn stream<'a>(
        &'a self,
        request: &'a prometheus_ai::Request,
        on_event: &'a mut (dyn FnMut(prometheus_ai::StreamEvent) + Send),
    ) -> BoxFuture<'a, Result<prometheus_ai::Response, prometheus_ai::Error>> {
        self.log
            .lock()
            .expect("lock")
            .push("advisor started".to_owned());
        self.inner.stream(request, on_event)
    }
}

impl Tool for Reader {
    fn spec(&self) -> ToolSpec {
        ToolSpec {
            name: "read".to_owned(),
            description: "Reads a file.".to_owned(),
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

    fn run<'a>(&'a self, input: Value, _context: &'a Context) -> BoxFuture<'a, Outcome> {
        Box::pin(async move {
            self.calls.lock().expect("lock").push(input.clone());
            self.log
                .lock()
                .expect("lock")
                .push("read started".to_owned());
            if let Some(ms) = input["sleep_ms"].as_u64() {
                tokio::time::sleep(Duration::from_millis(ms)).await;
            }
            self.log
                .lock()
                .expect("lock")
                .push("read finished".to_owned());
            Outcome::ok(format!(
                "contents of {}",
                input["path"].as_str().unwrap_or("?")
            ))
        })
    }
}

/// A tool that must never be run for the advisor.
#[derive(Default)]
struct Writer {
    ran: Mutex<bool>,
}

impl Tool for Writer {
    fn spec(&self) -> ToolSpec {
        ToolSpec {
            name: "write".to_owned(),
            description: "Writes a file.".to_owned(),
            input_schema: json!({"type": "object"}),
        }
    }

    fn is_read_only(&self, _input: &Value) -> bool {
        false
    }

    fn access(&self, _input: &Value, _context: &Context) -> Result<Access, String> {
        Ok(Access::default())
    }

    fn summary(&self, _input: &Value) -> String {
        String::new()
    }

    fn run<'a>(&'a self, _input: Value, _context: &'a Context) -> BoxFuture<'a, Outcome> {
        Box::pin(async move {
            *self.ran.lock().expect("lock") = true;
            Outcome::ok("written")
        })
    }
}

struct Allow;

impl Approver for Allow {
    fn approve<'a>(&'a self, _approval: &'a Approval) -> BoxFuture<'a, Verdict> {
        Box::pin(async { Verdict::Allow })
    }
}

struct Setup {
    _dir: tempfile::TempDir,
    main: Arc<Scripted>,
    advisor: Arc<Scripted>,
    reader: Arc<Reader>,
    writer: Arc<Writer>,
    agent: Agent,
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

fn consult(id: &str, input: Value) -> prometheus_ai::Response {
    reply(vec![call(id, "advisor", input)], StopReason::ToolUse)
}

fn done() -> prometheus_ai::Response {
    reply(vec![text("Done.")], StopReason::EndTurn)
}

/// An agent whose model plays `main` and whose advisor plays `advisor`, allowed `calls`
/// consultations, in a workspace opened in `mode`.
fn setup(
    mode: Mode,
    main: Vec<prometheus_ai::Response>,
    advisor: Vec<prometheus_ai::Response>,
    calls: u32,
) -> Setup {
    let dir = tempfile::tempdir().expect("temporary directory");
    let policy = Policy::new(mode, dir.path(), true).expect("policy");
    let context = Context::new(policy, dir.path().join(".output"));
    let main_model = Arc::new(Scripted::new(main));
    let advisor_model = Arc::new(Scripted::new(advisor));
    let reader = Arc::new(Reader::default());
    let writer = Arc::new(Writer::default());
    let tools: Vec<Arc<dyn Tool>> = vec![
        Arc::clone(&reader) as Arc<dyn Tool>,
        Arc::clone(&writer) as Arc<dyn Tool>,
    ];
    let config = Config {
        model: "main-model".to_owned(),
        system: vec!["Follow the user's constraints.".to_owned()],
        max_tokens: None,
        tool_deadline: Duration::from_millis(500),
        compact_at: None,
        report: None,
        style: None,
    };
    let agent = Agent::new(
        Arc::clone(&main_model) as _,
        tools,
        Arc::new(Allow),
        context,
        config,
    )
    .with_advisor(Advisor::new(
        Arc::new(Logged {
            inner: Arc::clone(&advisor_model),
            log: Arc::clone(&reader.log),
        }),
        "advisor-model",
        calls,
    ));
    Setup {
        _dir: dir,
        main: main_model,
        advisor: advisor_model,
        reader,
        writer,
        agent,
    }
}

fn run(setup: &mut Setup) -> Vec<Event> {
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("runtime");
    let mut events = Vec::new();
    runtime
        .block_on(
            setup
                .agent
                .run("Rename the module.", &mut |event| events.push(event)),
        )
        .expect("run");
    events
}

/// The tool results the main model got in its last request, as (id, content, `is_error`).
fn results(setup: &Setup) -> Vec<(String, String, bool)> {
    let requests = setup.main.requests();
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

fn first_text(message: &Message) -> String {
    let (Message::User { content } | Message::Assistant { content }) = message;
    content
        .iter()
        .filter_map(|block| match block {
            ContentBlock::Text { text } => Some(text.as_str()),
            _ => None,
        })
        .collect::<Vec<_>>()
        .join("\n")
}

#[test]
fn the_advisor_is_sent_the_conversation_and_the_question_and_its_answer_is_the_calls_result() {
    let mut setup = setup(
        Mode::WorkspaceWrite,
        vec![
            consult(
                "adv",
                json!({"kind": "plan", "question": "Rename it in place or add a shim?"}),
            ),
            done(),
        ],
        vec![reply(
            vec![text(
                "Verdict: proceed. Rename in place.\nNext: grep for users.",
            )],
            StopReason::EndTurn,
        )],
        3,
    );

    run(&mut setup);

    // What the advisor was asked.
    let asked = setup.advisor.requests();
    assert_eq!(asked.len(), 1);
    let request = &asked[0];
    assert_eq!(request.model, "advisor-model");
    assert!(request.system[0].contains("advisor of a coding agent"));
    assert_eq!(
        request.messages.len(),
        1,
        "one flattened transcript, ending on a user turn"
    );
    let sent = first_text(&request.messages[0]);
    assert!(
        sent.contains("Follow the user's constraints."),
        "the agent's own instructions"
    );
    assert!(
        sent.contains("Rename the module."),
        "the conversation so far"
    );
    assert!(
        sent.contains("Rename it in place or add a shim?"),
        "the question"
    );
    assert!(
        sent.contains("1 of 3") && sent.contains("Judge the plan"),
        "{sent}"
    );
    let offered: Vec<&str> = request
        .tools
        .iter()
        .map(|tool| tool.name.as_str())
        .collect();
    assert_eq!(offered, ["read"], "only what reads");

    // What the agent got back.
    let got = results(&setup);
    assert_eq!(got.len(), 1);
    assert_eq!(got[0].0, "adv");
    assert!(!got[0].2, "{got:?}");
    assert!(got[0].1.starts_with("Verdict: proceed."), "{}", got[0].1);
    assert!(
        got[0]
            .1
            .contains("[advisor advisor-model · consultation 1 of 3]"),
        "{}",
        got[0].1
    );
}

#[test]
fn the_advisor_may_read_to_check_and_its_reads_show_under_its_call_but_it_may_not_change_anything()
{
    let mut setup = setup(
        Mode::WorkspaceWrite,
        vec![
            consult("adv", json!({"question": "Is a.rs the only user?"})),
            done(),
        ],
        vec![
            // First it checks, and tries to fix what it finds; then it answers.
            reply(
                vec![
                    call("r1", "read", json!({"path": "a.rs"})),
                    call("w1", "write", json!({"path": "a.rs", "content": "x"})),
                ],
                StopReason::ToolUse,
            ),
            reply(
                vec![text("Verdict: adjust. a.rs has a second user.")],
                StopReason::EndTurn,
            ),
        ],
        3,
    );

    let events = run(&mut setup);

    assert_eq!(setup.reader.calls.lock().expect("lock").len(), 1);
    assert!(
        !*setup.writer.ran.lock().expect("lock"),
        "the advisor changed something"
    );
    // Its second request carries both results: the read's contents, and the refusal.
    let asked = setup.advisor.requests();
    assert_eq!(asked.len(), 2);
    let Some(Message::User { content }) = asked[1].messages.last() else {
        panic!("not a user turn");
    };
    let answers: Vec<(&str, &str)> = content
        .iter()
        .filter_map(|block| match block {
            ContentBlock::ToolResult {
                tool_use_id,
                content,
                ..
            } => Some((tool_use_id.as_str(), content.as_str())),
            _ => None,
        })
        .collect();
    assert_eq!(answers[0], ("r1", "contents of a.rs"));
    assert!(
        answers[1].1.contains("is not available to you"),
        "{answers:?}"
    );
    // Its reads were reported under the call, as nested work.
    let nested: Vec<String> = events
        .iter()
        .filter_map(|item| match item {
            Event::Subagent { call, event } if call == "adv" => match &**event {
                Event::ToolStarted { name, .. } => Some(format!("started {name}")),
                Event::TurnEnded { model, .. } => Some(format!("turn by {model}")),
                _ => None,
            },
            _ => None,
        })
        .collect();
    assert!(nested.contains(&"started read".to_owned()), "{nested:?}");
    assert!(
        nested.contains(&"turn by scripted".to_owned())
            || nested.iter().any(|line| line.starts_with("turn by")),
        "{nested:?}"
    );
}

#[test]
fn consultations_are_limited_per_session() {
    let mut setup = setup(
        Mode::WorkspaceWrite,
        vec![
            consult("first", json!({"question": "One?"})),
            consult("second", json!({"question": "Two?"})),
            done(),
        ],
        vec![reply(vec![text("Verdict: proceed.")], StopReason::EndTurn)],
        1,
    );

    run(&mut setup);

    assert_eq!(
        setup.advisor.requests().len(),
        1,
        "the second call never reached the advisor"
    );
    let got = results(&setup);
    assert_eq!(got.len(), 1);
    assert!(got[0].2, "an error result: {got:?}");
    assert!(
        got[0].1.contains("1 times this session allows"),
        "{}",
        got[0].1
    );
}

#[test]
fn the_advisor_works_in_read_only_mode_where_nothing_may_change() {
    let mut setup = setup(
        Mode::ReadOnly,
        vec![consult("adv", json!({})), done()],
        vec![reply(vec![text("Verdict: proceed.")], StopReason::EndTurn)],
        2,
    );

    run(&mut setup);

    let got = results(&setup);
    assert!(!got[0].2, "{got:?}");
    assert!(got[0].1.contains("Verdict: proceed."));
    // No question given: it is told so, and judges where the agent stands.
    let sent = first_text(&setup.advisor.requests()[0].messages[0]);
    assert!(sent.contains("gave no question"), "{sent}");
}

#[test]
fn an_advisor_that_fails_gives_an_error_result_and_the_run_goes_on() {
    let mut setup = setup(
        Mode::WorkspaceWrite,
        vec![consult("adv", json!({"question": "Ok?"})), done()],
        // An empty script: the model has nothing to answer with.
        Vec::new(),
        2,
    );

    run(&mut setup);

    let got = results(&setup);
    assert_eq!(got.len(), 1);
    assert!(got[0].2, "{got:?}");
    assert!(got[0].1.contains("could not answer"), "{}", got[0].1);
}

#[test]
fn the_advisor_waits_for_the_reads_of_its_own_reply_before_it_starts() {
    let mut setup = setup(
        Mode::WorkspaceWrite,
        vec![
            reply(
                vec![
                    call("r", "read", json!({"path": "a.rs", "sleep_ms": 200})),
                    call("adv", "advisor", json!({"question": "Is a.rs enough?"})),
                ],
                StopReason::ToolUse,
            ),
            done(),
        ],
        vec![reply(vec![text("Verdict: proceed.")], StopReason::EndTurn)],
        2,
    );

    run(&mut setup);

    let log = setup.reader.log.lock().expect("lock").clone();
    assert_eq!(
        log,
        ["read started", "read finished", "advisor started"],
        "the advisor ran beside the read it is about"
    );
}
