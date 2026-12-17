//! Whole flows against scripted workers and a real git repository.

use std::collections::BTreeMap;
use std::path::Path;
use std::process::Command;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use futures_util::future::BoxFuture;
use prometheus_ai::{ContentBlock, StopReason};
use prometheus_policy::Lanes;

use super::testing::{FakeSpawner, Person, context, repo, say, sink, units, writes};
use super::*;
use crate::Event;

/// split → work(each) → gate → merge → verify → ship, the shape of the `port` flow.
fn port(verify: &str, extra: &str) -> Flow {
    let text = format!(
        r#"
{extra}
[nodes.split]
kind = "split"
prompt = "cut"

[nodes.work]
kind = "work"
needs = ["split"]
each = "split"
prompt = "do {{{{unit}}}}"
check = {{ command = "test -f {{{{unit}}}}.done" }}

[nodes.gate]
kind = "gate"
needs = ["work"]

[nodes.merge]
kind = "merge"
needs = ["gate"]

[nodes.verify]
kind = "code"
needs = ["merge"]
command = "{verify}"

[nodes.ship]
kind = "ship"
needs = ["verify"]
"#
    );
    toml::from_str::<Flow>(&text).expect("a flow").named("port")
}

const AB: &str = r#"[{"unit":"a","files":["a.*"]},{"unit":"b","files":["b.*"]}]"#;

fn spawner_with_two_units() -> Arc<FakeSpawner> {
    let spawner = Arc::new(FakeSpawner::new());
    spawner.script("split:split", units(AB));
    spawner.script("work:a", writes("a.done", "a\n", "done a"));
    spawner.script("work:b", writes("b.done", "b\n", "done b"));
    spawner
}

struct Lessons;

impl Learn for Lessons {
    fn derive<'a>(&'a self, _lesson: &'a Lesson) -> BoxFuture<'a, Option<String>> {
        Box::pin(async { Some("keep adapters exact".to_owned()) })
    }
}

struct Ran {
    finished: Finished,
    events: Vec<Event>,
    store: Arc<MemoryStore>,
    person: Option<Arc<Person>>,
}

/// Runs `flow` in `dir`, with the person's answers, and gathers what came of it.
#[expect(
    clippy::too_many_arguments,
    reason = "a test helper: each case sets only what it is about"
)]
async fn go(
    dir: &Path,
    flow: Flow,
    spawner: Arc<FakeSpawner>,
    answers: Option<&[&str]>,
    lanes: Lanes,
    store: Arc<MemoryStore>,
    learn: bool,
    yes: bool,
) -> Ran {
    let person = answers.map(Person::who_says);
    let (sink, events) = sink();
    let runner = Runner::new(
        flow,
        &BTreeMap::new(),
        spawner,
        context(dir, lanes, person.clone()),
        sink,
        Arc::clone(&store) as Arc<dyn FlowStore>,
        learn.then(|| Arc::new(Lessons) as Arc<dyn Learn>),
        Options {
            yes,
            trust: Trust::Yes,
        },
    )
    .expect("a runner");
    let finished = runner.run().await;
    let events = events.lock().expect("lock").clone();
    Ran {
        finished,
        events,
        store,
        person,
    }
}

fn git(dir: &Path, args: &[&str]) -> String {
    let out = Command::new("git")
        .arg("-C")
        .arg(dir)
        .args(args)
        .output()
        .expect("git");
    String::from_utf8_lossy(&out.stdout).trim().to_owned()
}

fn units_of(ran: &Ran) -> BTreeMap<String, UnitRecord> {
    ran.store
        .last_record()
        .expect("a record")
        .units
        .into_iter()
        .map(|unit| (unit.unit.clone(), unit))
        .collect()
}

fn read(dir: &Path, file: &str) -> Option<String> {
    std::fs::read_to_string(dir.join(file)).ok()
}

#[tokio::test(flavor = "multi_thread")]
async fn a_flow_runs_split_work_gate_merge_verify_and_ships_what_a_person_approves() {
    let dir = repo();
    let ran = go(
        dir.path(),
        port("test -f a.done && test -f b.done", ""),
        spawner_with_two_units(),
        Some(&["Apply"]),
        Lanes::default(),
        Arc::new(MemoryStore::default()),
        false,
        false,
    )
    .await;
    assert_eq!(
        ran.finished.status,
        RunStatus::Done,
        "{}",
        ran.finished.report
    );
    assert_eq!(read(dir.path(), "a.done").as_deref(), Some("a\n"));
    assert_eq!(read(dir.path(), "b.done").as_deref(), Some("b\n"));
    assert_eq!(
        git(dir.path(), &["diff", "--cached", "--name-only"]),
        "",
        "nothing was staged"
    );
    assert_eq!(
        git(dir.path(), &["branch", "--list", "prometheus/*"]),
        "",
        "its branches are gone"
    );
    assert_eq!(
        git(dir.path(), &["worktree", "list"]).lines().count(),
        1,
        "and its checkouts"
    );
    let units = units_of(&ran);
    assert!(
        units
            .values()
            .all(|unit| unit.state == "merged" && unit.attempts == 1),
        "{units:?}"
    );
    assert_eq!(
        ran.person
            .expect("a person")
            .asked
            .lock()
            .expect("lock")
            .len(),
        1,
        "one prompt"
    );
    assert!(
        ran.events
            .iter()
            .any(|e| matches!(e, Event::Flow(FlowEvent::Started { .. })))
    );
    assert!(ran.events.iter().any(|e| matches!(
        e,
        Event::Flow(FlowEvent::Finished {
            status: RunStatus::Done,
            ..
        })
    )));
    assert!(
        ran.store
            .file(&ran.finished.run, "integration.patch")
            .is_some()
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn a_failing_unit_goes_back_alone_and_teaches_a_constraint() {
    let dir = repo();
    let spawner = Arc::new(FakeSpawner::new());
    spawner.script("split:split", units(AB));
    spawner.script("work:a", writes("a.done", "a\n", "done a"));
    let mut b = writes("b.tmp", "x\n", "tried");
    b.extend(writes("b.done", "b\n", "fixed"));
    spawner.script("work:b", b);
    let ran = go(
        dir.path(),
        port("test -f a.done && test -f b.done", ""),
        Arc::clone(&spawner),
        Some(&["Apply"]),
        Lanes::default(),
        Arc::new(MemoryStore::default()),
        true,
        false,
    )
    .await;
    assert_eq!(
        ran.finished.status,
        RunStatus::Done,
        "{}",
        ran.finished.report
    );
    let units = units_of(&ran);
    assert_eq!((units["a"].attempts, units["b"].attempts), (1, 2));
    assert_eq!(units["b"].returns[0].source, "check");
    // Unit a was not touched again: two requests, the write and the reply.
    assert_eq!(spawner.model("work:a").expect("a").requests().len(), 2);
    // Unit b's second attempt carried the return, on the same history.
    let requests = spawner.model("work:b").expect("b").requests();
    let note = requests[2]
        .messages
        .iter()
        .find_map(|message| match message {
            prometheus_ai::Message::User { content } => {
                content.iter().find_map(|block| match block {
                    ContentBlock::Text { text } if text.starts_with("RETURNED") => {
                        Some(text.clone())
                    }
                    _ => None,
                })
            }
            prometheus_ai::Message::Assistant { .. } => None,
        });
    let note = note.expect("the return reached the worker");
    assert!(
        note.contains("unit b · attempt 2 of 3")
            && note.contains("SCOPE     fix this unit only: b.*"),
        "{note}"
    );
    assert!(
        requests[2].messages.len() > requests[0].messages.len(),
        "one history"
    );
    // It taught one constraint, proposed and not applied.
    let record = ran.store.last_record().expect("record");
    assert_eq!(record.proposals, ["keep adapters exact"]);
    assert_eq!(
        ran.store.brief("port"),
        "",
        "nothing was added without a yes"
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn a_unit_out_of_attempts_stops_the_run_and_nothing_reaches_the_workspace() {
    let dir = repo();
    let spawner = Arc::new(FakeSpawner::new());
    spawner.script("split:split", units(AB));
    spawner.script("work:a", writes("a.done", "a\n", "done a"));
    let mut b = writes("b.tmp", "1\n", "one");
    b.extend(writes("b.tmp2", "2\n", "two"));
    b.extend(writes("b.tmp3", "3\n", "three"));
    spawner.script("work:b", b);
    let ran = go(
        dir.path(),
        port("test -f a.done", ""),
        spawner,
        Some(&["Apply"]),
        Lanes::default(),
        Arc::new(MemoryStore::default()),
        false,
        false,
    )
    .await;
    assert_eq!(
        ran.finished.status,
        RunStatus::NeedsReplan,
        "{}",
        ran.finished.report
    );
    let units = units_of(&ran);
    assert_eq!(
        (units["a"].state.as_str(), units["b"].state.as_str()),
        ("merged", "failed")
    );
    assert_eq!(units["b"].attempts, 3);
    assert!(
        ran.finished.report.contains("work:b · failed · 3 attempts"),
        "{}",
        ran.finished.report
    );
    assert!(
        ran.finished.report.contains("the plan is what to change"),
        "{}",
        ran.finished.report
    );
    assert_eq!(read(dir.path(), "a.done"), None, "nothing shipped");
    assert!(
        ran.person
            .expect("person")
            .asked
            .lock()
            .expect("lock")
            .is_empty(),
        "no one was asked"
    );
    assert!(
        !git(dir.path(), &["branch", "--list", "prometheus/*"]).is_empty(),
        "the work is kept on branches"
    );
    assert!(
        ran.store
            .last_record()
            .expect("record")
            .integration_branch
            .is_some()
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn partial_ships_the_units_that_came_through_and_names_the_rest() {
    let dir = repo();
    let spawner = Arc::new(FakeSpawner::new());
    spawner.script("split:split", units(AB));
    spawner.script("work:a", writes("a.done", "a\n", "done a"));
    let mut b = writes("b.tmp", "1\n", "one");
    b.extend(writes("b.tmp2", "2\n", "two"));
    b.extend(writes("b.tmp3", "3\n", "three"));
    spawner.script("work:b", b);
    let ran = go(
        dir.path(),
        port("test -f a.done", "partial = true"),
        spawner,
        Some(&["Apply"]),
        Lanes::default(),
        Arc::new(MemoryStore::default()),
        false,
        false,
    )
    .await;
    assert_eq!(
        ran.finished.status,
        RunStatus::Done,
        "{}",
        ran.finished.report
    );
    assert_eq!(read(dir.path(), "a.done").as_deref(), Some("a\n"));
    assert_eq!(read(dir.path(), "b.done"), None);
    assert!(
        ran.finished.report.contains("work:b · failed"),
        "{}",
        ran.finished.report
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn a_file_outside_a_units_scope_sends_it_back_to_fix_it() {
    let dir = repo();
    let spawner = Arc::new(FakeSpawner::new());
    spawner.script("split:split", units(r#"[{"unit":"a","files":["a.*"]}]"#));
    let mut a = vec![prometheus_ai::scripted::reply(
        vec![
            ContentBlock::ToolUse {
                id: "w1".to_owned(),
                name: "write".to_owned(),
                input: serde_json::json!({"path": "a.done", "content": "a\n"}),
                input_error: None,
            },
            ContentBlock::ToolUse {
                id: "w2".to_owned(),
                name: "write".to_owned(),
                input: serde_json::json!({"path": "other.txt", "content": "stray\n"}),
                input_error: None,
            },
        ],
        StopReason::ToolUse,
    )];
    a.push(say("done"));
    a.push(prometheus_ai::scripted::reply(
        vec![ContentBlock::ToolUse {
            id: "r1".to_owned(),
            name: "bash".to_owned(),
            input: serde_json::json!({"command": "rm other.txt"}),
            input_error: None,
        }],
        StopReason::ToolUse,
    ));
    a.push(say("removed it"));
    spawner.script("work:a", a);
    let ran = go(
        dir.path(),
        port("test -f a.done", ""),
        spawner,
        Some(&["Apply"]),
        Lanes::default(),
        Arc::new(MemoryStore::default()),
        false,
        false,
    )
    .await;
    assert_eq!(
        ran.finished.status,
        RunStatus::Done,
        "{}",
        ran.finished.report
    );
    let unit = &units_of(&ran)["a"];
    assert_eq!(
        (unit.attempts, unit.returns[0].source.as_str()),
        (2, "scope")
    );
    assert!(
        unit.returns[0].reason.contains("outside its scope"),
        "{unit:?}"
    );
    assert_eq!(
        read(dir.path(), "other.txt"),
        None,
        "the stray file never shipped"
    );
    assert_eq!(read(dir.path(), "a.done").as_deref(), Some("a\n"));
}

#[tokio::test(flavor = "multi_thread")]
async fn a_unit_in_a_closed_lane_is_blocked_not_returned_even_when_a_tool_hid_the_write() {
    let dir = repo();
    let mut spawner = FakeSpawner::new();
    spawner.declares = false; // the write is one the tool-level rule could not see
    let spawner = Arc::new(spawner);
    spawner.script("split:split", units(AB));
    spawner.script("work:a", writes("a.done", "a\n", "done a"));
    spawner.script("work:b", writes("b.done", "b\n", "done b"));
    let ran = go(
        dir.path(),
        port("test -f b.done", "partial = true"),
        spawner,
        Some(&["Apply"]),
        Lanes::new(Vec::new(), vec!["a.*".to_owned()], Vec::new()),
        Arc::new(MemoryStore::default()),
        false,
        false,
    )
    .await;
    assert_eq!(
        ran.finished.status,
        RunStatus::Done,
        "{}",
        ran.finished.report
    );
    let units = units_of(&ran);
    assert_eq!(units["a"].state, "blocked");
    assert_eq!(units["a"].attempts, 1, "a closed lane is not retried");
    assert_eq!(units["a"].returns, []);
    assert_eq!(read(dir.path(), "a.done"), None, "it never shipped");
    assert_eq!(read(dir.path(), "b.done").as_deref(), Some("b\n"));
}

#[tokio::test(flavor = "multi_thread")]
async fn a_wide_lane_unit_with_a_bad_record_is_held_for_the_person_not_merged() {
    let dir = repo();
    let spawner = spawner_with_two_units();
    let store = Arc::new(MemoryStore::default());
    store.set_history(
        "port",
        "work",
        UnitHistory {
            units: 4,
            returned: 3,
        },
    );
    let ran = go(
        dir.path(),
        port("test -f b.done", "partial = true"),
        spawner,
        Some(&["Apply"]),
        Lanes::new(vec!["a.*".to_owned()], Vec::new(), Vec::new()),
        store,
        false,
        false,
    )
    .await;
    assert_eq!(
        ran.finished.status,
        RunStatus::Done,
        "{}",
        ran.finished.report
    );
    let units = units_of(&ran);
    assert_eq!(
        (units["a"].state.as_str(), units["b"].state.as_str()),
        ("held", "merged")
    );
    assert_eq!(units["a"].lane, "wide");
    assert_eq!(read(dir.path(), "a.done"), None, "held work is not shipped");
    assert_eq!(read(dir.path(), "b.done").as_deref(), Some("b\n"));
    assert!(
        ran.finished.report.contains("held"),
        "{}",
        ran.finished.report
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn ship_that_cannot_apply_cleanly_touches_nothing_and_keeps_the_work() {
    let dir = repo();
    // The person already has a file where unit a's work would land.
    std::fs::write(dir.path().join("a.done"), "mine\n").expect("write");
    let ran = go(
        dir.path(),
        port("test -f a.done && test -f b.done", ""),
        spawner_with_two_units(),
        Some(&["Apply"]),
        Lanes::default(),
        Arc::new(MemoryStore::default()),
        false,
        false,
    )
    .await;
    assert_eq!(
        ran.finished.status,
        RunStatus::Failed,
        "{}",
        ran.finished.report
    );
    assert_eq!(
        read(dir.path(), "a.done").as_deref(),
        Some("mine\n"),
        "their file is as it was"
    );
    assert_eq!(read(dir.path(), "b.done"), None, "and nothing else landed");
    assert_eq!(git(dir.path(), &["diff", "--cached", "--name-only"]), "");
    assert!(
        ran.finished.report.contains("nothing was changed"),
        "{}",
        ran.finished.report
    );
    assert!(
        ran.finished.report.contains("git merge prometheus/"),
        "{}",
        ran.finished.report
    );
    assert_ne!(
        git(
            dir.path(),
            &["branch", "--list", "prometheus/flow-*-integration-*"]
        ),
        ""
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn reject_and_nobody_to_ask_both_leave_the_workspace_alone_and_yes_applies() {
    for (answers, yes, want, shipped) in [
        (Some(&["Reject"][..]), false, RunStatus::Rejected, false),
        (None, false, RunStatus::Rejected, false),
        (None, true, RunStatus::Done, true),
        (
            Some(&["Apply as a branch"][..]),
            false,
            RunStatus::Done,
            false,
        ),
    ] {
        let dir = repo();
        let ran = go(
            dir.path(),
            port("test -f a.done && test -f b.done", ""),
            spawner_with_two_units(),
            answers,
            Lanes::default(),
            Arc::new(MemoryStore::default()),
            false,
            yes,
        )
        .await;
        assert_eq!(
            ran.finished.status, want,
            "{answers:?} yes={yes}: {}",
            ran.finished.report
        );
        assert_eq!(
            read(dir.path(), "a.done").is_some(),
            shipped,
            "{answers:?} yes={yes}"
        );
        if !shipped {
            assert!(
                !git(dir.path(), &["branch", "--list", "prometheus/*"]).is_empty(),
                "the merged work is kept on a branch"
            );
        }
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn no_more_units_run_at_once_than_the_flow_allows() {
    let dir = repo();
    let mut spawner = FakeSpawner::new();
    spawner.pause_ms = 150;
    let spawner = Arc::new(spawner);
    spawner.script(
        "split:split",
        units(r#"[{"unit":"a","files":["a.*"]},{"unit":"b","files":["b.*"]},{"unit":"c","files":["c.*"]},{"unit":"d","files":["d.*"]}]"#),
    );
    for unit in ["a", "b", "c", "d"] {
        spawner.script(
            &format!("work:{unit}"),
            writes(&format!("{unit}.done"), "x\n", "done"),
        );
    }
    let flow = port("true", "max_parallel = 2");
    let ran = go(
        dir.path(),
        flow,
        Arc::clone(&spawner),
        Some(&["Reject"]),
        Lanes::default(),
        Arc::new(MemoryStore::default()),
        false,
        false,
    )
    .await;
    assert_eq!(
        ran.finished.status,
        RunStatus::Rejected,
        "{}",
        ran.finished.report
    );
    assert_eq!(spawner.writes.most(), 2, "two at a time, never more");
}

#[tokio::test(flavor = "multi_thread")]
async fn the_learned_brief_is_put_in_front_of_the_split() {
    let dir = repo();
    let spawner = spawner_with_two_units();
    let store = Arc::new(MemoryStore::with_brief("port", &["keep kwargs exact"]));
    let ran = go(
        dir.path(),
        port("true", ""),
        Arc::clone(&spawner),
        Some(&["Reject"]),
        Lanes::default(),
        store,
        false,
        false,
    )
    .await;
    assert_eq!(
        ran.finished.status,
        RunStatus::Rejected,
        "{}",
        ran.finished.report
    );
    let first = &spawner.model("split:split").expect("split").requests()[0];
    let text = format!("{:?}", first.messages);
    assert!(
        text.contains("keep kwargs exact") && text.contains("cut"),
        "{text}"
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn a_writing_flow_is_refused_before_any_model_is_called_in_a_read_only_session() {
    let dir = repo();
    let policy =
        prometheus_policy::Policy::new(prometheus_policy::Mode::ReadOnly, dir.path(), true)
            .expect("policy");
    let context = crate::Context::new(policy, dir.path().join(".git/out"));
    let spawner = Arc::new(FakeSpawner::new());
    let (sink, _) = sink();
    let finished = Runner::new(
        port("true", ""),
        &BTreeMap::new(),
        Arc::clone(&spawner) as Arc<dyn crate::Spawner>,
        context,
        sink,
        Arc::new(MemoryStore::default()),
        None,
        Options {
            yes: false,
            trust: Trust::Yes,
        },
    )
    .expect("a runner")
    .run()
    .await;
    assert_eq!(finished.status, RunStatus::Failed);
    assert!(finished.report.contains("read-only"), "{}", finished.report);
    assert!(spawner.model("split:split").is_none(), "no model was built");
}

#[tokio::test(flavor = "multi_thread")]
async fn an_untrusted_flow_asks_once_and_runs_only_on_a_yes() {
    let tiny = || {
        toml::from_str::<Flow>(
            "[nodes.hello]\nkind = \"code\"\ncommand = \"true\"\ncwd = \"workspace\"\n",
        )
        .expect("flow")
        .named("tiny")
    };
    let trusted = Arc::new(AtomicBool::new(false));
    for (answers, want, remembered) in [
        (Some(&["Trust and run"][..]), RunStatus::Done, true),
        (Some(&["Cancel"][..]), RunStatus::Cancelled, false),
        (None, RunStatus::Failed, false),
    ] {
        let dir = repo();
        trusted.store(false, Ordering::SeqCst);
        let flag = Arc::clone(&trusted);
        let person = answers.map(Person::who_says);
        let spawner = Arc::new(FakeSpawner::new());
        spawner.script("code:hello", Vec::new());
        let (sink, _) = sink();
        let finished = Runner::new(
            tiny(),
            &BTreeMap::new(),
            spawner as Arc<dyn crate::Spawner>,
            context(dir.path(), Lanes::default(), person),
            sink,
            Arc::new(MemoryStore::default()),
            None,
            Options {
                yes: false,
                trust: Trust::Needed {
                    remember: Arc::new(move || flag.store(true, Ordering::SeqCst)),
                },
            },
        )
        .expect("a runner")
        .run()
        .await;
        assert_eq!(finished.status, want, "{answers:?}: {}", finished.report);
        assert_eq!(trusted.load(Ordering::SeqCst), remembered, "{answers:?}");
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn a_task_with_a_check_is_sent_back_until_the_check_passes() {
    use crate::{Subagents, TaskTool, Tool};
    let dir = repo();
    let spawner = Arc::new(FakeSpawner::new());
    let mut script = writes("x.tmp", "1\n", "tried");
    script.extend(writes("ok.done", "1\n", "fixed"));
    spawner.script("fix", script);
    let tool = TaskTool::new(
        Arc::clone(&spawner) as Arc<dyn crate::Spawner>,
        Subagents::default(),
    );
    let mut ctx = context(dir.path(), Lanes::default(), None);
    ctx.call = Some("t1".to_owned());
    let out = tool
        .run(
            serde_json::json!({"prompt": "make ok.done", "description": "fix", "check": "test -f ok.done", "background": false}),
            &ctx,
        )
        .await;
    assert!(!out.is_error, "{}", out.content);
    assert_eq!(read(dir.path(), "ok.done").as_deref(), Some("1\n"));
    let requests = spawner.model("fix").expect("model").requests();
    let text = format!("{:?}", requests.last().expect("a request").messages);
    assert!(
        text.contains("RETURNED") && text.contains("attempt 2 of 3"),
        "{text}"
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn a_task_whose_check_never_passes_says_so_instead_of_reporting_success() {
    use crate::{Subagents, TaskTool, Tool};
    let dir = repo();
    let spawner = Arc::new(FakeSpawner::new());
    let mut script = writes("a.tmp", "1\n", "one");
    script.extend(writes("b.tmp", "2\n", "two"));
    spawner.script("stuck", script);
    let tool = TaskTool::new(
        Arc::clone(&spawner) as Arc<dyn crate::Spawner>,
        Subagents::default(),
    );
    let mut ctx = context(dir.path(), Lanes::default(), None);
    ctx.call = Some("t2".to_owned());
    let out = tool
        .run(
            serde_json::json!({"prompt": "make it", "description": "stuck", "check": "test -f never.done", "max_attempts": 2, "background": false}),
            &ctx,
        )
        .await;
    assert!(out.is_error, "{}", out.content);
    assert!(
        out.content.contains("still fails after 2 attempts"),
        "{}",
        out.content
    );
    assert!(out.content.contains("not done"), "{}", out.content);
}

#[tokio::test(flavor = "multi_thread")]
async fn a_task_whose_check_cannot_run_is_not_sent_back_and_is_not_called_done() {
    use crate::{Subagents, TaskTool, Tool};
    let dir = repo();
    let spawner = Arc::new(FakeSpawner::new());
    spawner.script("unrunnable", writes("a.tmp", "1\n", "one"));
    let tool = TaskTool::new(
        Arc::clone(&spawner) as Arc<dyn crate::Spawner>,
        Subagents::default(),
    );
    // A shell that is not sandboxed needs approval for every command, and a check cannot ask.
    let policy =
        prometheus_policy::Policy::new(prometheus_policy::Mode::WorkspaceWrite, dir.path(), false)
            .expect("policy");
    let mut ctx = crate::Context::new(policy, dir.path().join(".git/prometheus-output"));
    ctx.call = Some("t3".to_owned());
    let out = tool
        .run(
            serde_json::json!({"prompt": "make it", "description": "unrunnable", "check": "test -f never.done", "max_attempts": 3, "background": false}),
            &ctx,
        )
        .await;
    assert!(out.is_error, "{}", out.content);
    assert!(
        out.content.contains("not verified") && out.content.contains("could not run"),
        "{}",
        out.content
    );
    assert!(
        !out.content.contains("still fails after"),
        "it did not fail; it never ran: {}",
        out.content
    );
    let requests = spawner.model("unrunnable").expect("model").requests();
    let text = format!("{:?}", requests.last().expect("a request").messages);
    assert!(
        !text.contains("RETURNED"),
        "the subagent was not sent back for a check it cannot fix: {text}"
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn a_foreground_subagent_whose_call_is_dropped_is_told_to_stop() {
    use crate::{Subagents, TaskTool, Tool};
    let dir = repo();
    let mut fake = FakeSpawner::new();
    // Busy inside its write for far longer than the call lives.
    fake.pause_ms = 5_000;
    let spawner = Arc::new(fake);
    spawner.script("slow", writes("slow.tmp", "1\n", "done"));
    let tool = TaskTool::new(
        Arc::clone(&spawner) as Arc<dyn crate::Spawner>,
        Subagents::default(),
    );
    let mut ctx = context(dir.path(), Lanes::default(), None);
    ctx.call = Some("t4".to_owned());
    // The turn's own cancel never fires here: the call is aborted from outside, as an agent
    // that drops its in-flight tools does, so only the call's own cleanup can stop the subagent.
    let call = tool.run(
        serde_json::json!({"prompt": "take your time", "description": "slow", "background": false}),
        &ctx,
    );
    let dropped = tokio::time::timeout(std::time::Duration::from_millis(300), call).await;
    assert!(
        dropped.is_err(),
        "the call was still running when it was dropped"
    );
    let stop = spawner.cancel_of("slow").expect("the subagent was built");
    assert!(
        stop.is_cancelled(),
        "a dropped call leaves no subagent running untracked"
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn a_foreground_subagent_that_finishes_is_not_cancelled_by_its_call_ending() {
    use crate::{Subagents, TaskTool, Tool};
    let dir = repo();
    let spawner = Arc::new(FakeSpawner::new());
    spawner.script("quick", writes("quick.tmp", "1\n", "done"));
    let tool = TaskTool::new(
        Arc::clone(&spawner) as Arc<dyn crate::Spawner>,
        Subagents::default(),
    );
    let mut ctx = context(dir.path(), Lanes::default(), None);
    ctx.call = Some("t5".to_owned());
    let out = tool
        .run(
            serde_json::json!({"prompt": "go", "description": "quick", "background": false}),
            &ctx,
        )
        .await;
    assert!(!out.is_error, "{}", out.content);
    let stop = spawner.cancel_of("quick").expect("the subagent was built");
    assert!(
        !stop.is_cancelled(),
        "a subagent that finished keeps its token, so it can be resumed"
    );
}

#[test]
fn a_background_subagent_that_can_write_is_not_scheduled_or_allowed_as_a_read() {
    use crate::{Subagents, TaskTool, Tool};
    let tool = TaskTool::new(
        Arc::new(FakeSpawner::new()) as Arc<dyn crate::Spawner>,
        Subagents::default(),
    );
    // `background` is true by default, and a subagent with no `mode` may write.
    assert!(!tool.is_read_only(&serde_json::json!({"prompt": "change things"})));
    assert!(!tool.is_read_only(
        &serde_json::json!({"prompt": "change things", "background": true, "mode": "write"})
    ));
    // One that cannot write is a read, in the background or not.
    assert!(tool.is_read_only(&serde_json::json!({"prompt": "look", "mode": "read"})));
    assert!(
        tool.is_read_only(
            &serde_json::json!({"prompt": "look", "mode": "read", "background": false})
        )
    );
}

#[test]
fn a_lane_changed_after_a_run_began_is_the_lane_its_next_unit_is_held_to() {
    let dir = repo();
    let context = context(dir.path(), Lanes::default(), None);
    let (sink, _) = sink();
    let shared = super::shared::Shared::new(
        port("true", ""),
        "r1".to_owned(),
        BTreeMap::new(),
        Arc::new(FakeSpawner::new()) as Arc<dyn crate::Spawner>,
        context.clone(),
        sink,
        Arc::new(MemoryStore::default()),
        None,
        Options {
            yes: false,
            trust: Trust::Yes,
        },
    );
    assert!(shared.lanes().is_empty());
    // The operator closes a lane while the run goes: the shared policy carries it into the run.
    context
        .policy
        .set_lanes(Lanes::new(Vec::new(), vec!["*.sql".to_owned()], Vec::new()));
    assert_eq!(shared.lanes().closed_paths(), ["*.sql"]);
    let ws = shared.workspace.clone();
    assert_eq!(
        shared.lanes().classify(std::path::Path::new("a.sql"), &ws),
        prometheus_policy::Lane::Closed
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn a_lane_closed_after_the_run_was_built_blocks_the_next_unit_checked() {
    let dir = repo();
    let ctx = context(
        dir.path(),
        Lanes::default(),
        Some(Person::who_says(&["Apply"])),
    );
    let (sink, _) = sink();
    let store = Arc::new(MemoryStore::default());
    let runner = Runner::new(
        port("test -f b.done", "partial = true"),
        &BTreeMap::new(),
        hidden_writes(),
        ctx.clone(),
        sink,
        Arc::clone(&store) as Arc<dyn FlowStore>,
        None,
        Options {
            yes: false,
            trust: Trust::Yes,
        },
    )
    .expect("a runner");
    // The operator closes `a.*` in the panel after the run exists and before its units are checked.
    ctx.policy
        .set_lanes(Lanes::new(Vec::new(), vec!["a.*".to_owned()], Vec::new()));
    let finished = runner.run().await;
    assert_eq!(finished.status, RunStatus::Done, "{}", finished.report);
    let units: BTreeMap<String, UnitRecord> = store
        .last_record()
        .expect("record")
        .units
        .into_iter()
        .map(|unit| (unit.unit.clone(), unit))
        .collect();
    assert_eq!(units["a"].state, "blocked", "{units:?}");
    assert_eq!(units["b"].state, "merged");
    assert_eq!(
        read(dir.path(), "a.done"),
        None,
        "the closed unit never shipped"
    );
}

/// Two units whose writes the tool-level rule cannot see, so only the flow's own check can stop one.
fn hidden_writes() -> Arc<FakeSpawner> {
    let mut spawner = FakeSpawner::new();
    spawner.declares = false;
    let spawner = Arc::new(spawner);
    spawner.script("split:split", units(AB));
    spawner.script("work:a", writes("a.done", "a\n", "done a"));
    spawner.script("work:b", writes("b.done", "b\n", "done b"));
    spawner
}
