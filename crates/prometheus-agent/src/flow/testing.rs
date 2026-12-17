//! Scripted agents for the flow tests.

use std::sync::Arc;
use std::time::Duration;

use prometheus_ai::scripted::{Scripted, reply};
use prometheus_ai::{ContentBlock, Response, StopReason};
use prometheus_policy::{Mode, Policy};

use crate::{Agent, Config, Context, Unattended};

/// A reply that ends the turn with `text`.
pub fn say(text: &str) -> Response {
    reply(
        vec![ContentBlock::Text {
            text: text.to_owned(),
        }],
        StopReason::EndTurn,
    )
}

/// An agent that answers with `replies` in order, and the model it talks to.
pub fn agent(replies: Vec<Response>) -> (Agent, Arc<Scripted>) {
    let dir = tempfile::tempdir().expect("temporary directory");
    let policy = Policy::new(Mode::WorkspaceWrite, dir.path(), true).expect("policy");
    let context = Context::new(policy, dir.path().join(".output"));
    let model = Arc::new(Scripted::new(replies));
    let config = Config {
        model: "scripted".to_owned(),
        system: vec!["system".to_owned()],
        max_tokens: None,
        tool_deadline: Duration::from_millis(500),
        compact_at: None,
        style: None,
        report: None,
    };
    let agent = Agent::new(
        Arc::clone(&model) as _,
        Vec::new(),
        Arc::new(Unattended),
        context,
        config,
    );
    (agent, model)
}

// ---- a fake host for running whole flows ----

use std::collections::{BTreeMap, VecDeque};
use std::path::Path;
use std::process::Command;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

use futures_util::future::BoxFuture;
use prometheus_policy::Access;
use serde_json::{Value, json};

use crate::{AgentType, Background, ModelChoice};
use crate::{Outcome, Spawn, Spawner, Tool};
use prometheus_ai::ToolSpec;

/// A git repository with one commit, in a temporary directory: a flow's units each get a
/// worktree of it.
pub fn repo() -> tempfile::TempDir {
    let dir = tempfile::tempdir().expect("temporary directory");
    let run = |args: &[&str]| {
        let out = Command::new("git")
            .arg("-C")
            .arg(dir.path())
            .args([
                "-c",
                "user.name=Test",
                "-c",
                "user.email=t@e.x",
                "-c",
                "commit.gpgsign=false",
            ])
            .args(args)
            .output()
            .expect("git");
        assert!(
            out.status.success(),
            "{args:?}: {}",
            String::from_utf8_lossy(&out.stderr)
        );
    };
    run(&["init", "-q", "-b", "main"]);
    std::fs::write(dir.path().join("seed.txt"), "seed\n").expect("write");
    run(&["add", "."]);
    run(&["commit", "-q", "-m", "seed"]);
    dir
}

/// How many calls of a kind run at once, and the most that ever did.
#[derive(Debug, Default)]
pub struct Gauge {
    now: AtomicUsize,
    most: AtomicUsize,
}

impl Gauge {
    /// The most calls that ran at once.
    pub fn most(&self) -> usize {
        self.most.load(Ordering::SeqCst)
    }
}

/// A `write` tool: `{path, content}`. With `declares` off it lies about what it touches, as a
/// shell redirect the policy could not see would, so only the flow's own checks can catch it.
pub struct TestWrite {
    pub declares: bool,
    pub gauge: Arc<Gauge>,
    pub pause_ms: u64,
}

impl Tool for TestWrite {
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

    fn access(&self, input: &Value, context: &crate::Context) -> Result<Access, String> {
        let path = input.get("path").and_then(Value::as_str).ok_or("no path")?;
        Ok(if self.declares {
            Access::write(context.resolve(path))
        } else {
            Access::default()
        })
    }

    fn summary(&self, input: &Value) -> String {
        input.to_string()
    }

    fn run<'a>(&'a self, input: Value, context: &'a crate::Context) -> BoxFuture<'a, Outcome> {
        Box::pin(async move {
            let now = self.gauge.now.fetch_add(1, Ordering::SeqCst) + 1;
            self.gauge.most.fetch_max(now, Ordering::SeqCst);
            if self.pause_ms > 0 {
                tokio::time::sleep(std::time::Duration::from_millis(self.pause_ms)).await;
            }
            let path = context.resolve(input["path"].as_str().unwrap_or_default());
            if let Some(parent) = path.parent() {
                std::fs::create_dir_all(parent).ok();
            }
            let result = std::fs::write(&path, input["content"].as_str().unwrap_or_default());
            self.gauge.now.fetch_sub(1, Ordering::SeqCst);
            match result {
                Ok(()) => Outcome::ok("written"),
                Err(error) => Outcome::error(error.to_string()),
            }
        })
    }
}

/// A `bash` tool that runs `sh -c` in the context's workspace and reports as the real one does.
pub struct TestBash;

impl Tool for TestBash {
    fn spec(&self) -> ToolSpec {
        ToolSpec {
            name: "bash".to_owned(),
            description: "Run a command.".to_owned(),
            input_schema: json!({"type": "object"}),
        }
    }

    fn is_read_only(&self, _input: &Value) -> bool {
        false
    }

    fn access(&self, input: &Value, _context: &crate::Context) -> Result<Access, String> {
        let command = input
            .get("command")
            .and_then(Value::as_str)
            .ok_or("no command")?;
        Ok(Access::command(command))
    }

    fn summary(&self, input: &Value) -> String {
        input.to_string()
    }

    fn run<'a>(&'a self, input: Value, context: &'a crate::Context) -> BoxFuture<'a, Outcome> {
        Box::pin(async move {
            let command = input["command"].as_str().unwrap_or_default().to_owned();
            let dir = context.workspace().to_path_buf();
            let out = tokio::task::spawn_blocking(move || {
                Command::new("sh")
                    .arg("-c")
                    .arg(&command)
                    .current_dir(dir)
                    .output()
            })
            .await;
            let Ok(Ok(out)) = out else {
                return Outcome::error("could not run");
            };
            let mut text = String::from_utf8_lossy(&out.stdout).into_owned();
            text.push_str(&String::from_utf8_lossy(&out.stderr));
            let text = text.trim_end().to_owned();
            if out.status.success() {
                Outcome::ok(if text.is_empty() {
                    "(no output)".to_owned()
                } else {
                    text
                })
            } else {
                Outcome::error(format!(
                    "{text}\n[exit code {}]",
                    out.status.code().unwrap_or(-1)
                ))
            }
        })
    }
}

/// Builds subagents from scripts keyed by label (`split:split`, `work:utils`, `code:verify`).
pub struct FakeSpawner {
    scripts: Mutex<BTreeMap<String, VecDeque<Response>>>,
    models: Mutex<BTreeMap<String, Arc<Scripted>>>,
    cancels: Mutex<BTreeMap<String, crate::CancellationToken>>,
    pub writes: Arc<Gauge>,
    pub declares: bool,
    pub pause_ms: u64,
}

impl FakeSpawner {
    pub fn new() -> Self {
        Self {
            scripts: Mutex::new(BTreeMap::new()),
            models: Mutex::new(BTreeMap::new()),
            cancels: Mutex::new(BTreeMap::new()),
            writes: Arc::new(Gauge::default()),
            declares: true,
            pause_ms: 0,
        }
    }

    /// What the agent labelled `label` says, in order.
    pub fn script(&self, label: &str, replies: Vec<Response>) {
        self.scripts
            .lock()
            .expect("lock")
            .insert(label.to_owned(), replies.into());
    }

    /// The cancel token of the context an agent was built with, to see whether it was stopped.
    pub fn cancel_of(&self, label: &str) -> Option<crate::CancellationToken> {
        self.cancels.lock().expect("lock").get(label).cloned()
    }

    /// The model an agent was given, for what it was sent.
    pub fn model(&self, label: &str) -> Option<Arc<Scripted>> {
        self.models.lock().expect("lock").get(label).cloned()
    }
}

impl Spawner for FakeSpawner {
    fn build(&self, spawn: &Spawn, context: crate::Context) -> Result<(Agent, String), String> {
        let replies = self
            .scripts
            .lock()
            .expect("lock")
            .remove(&spawn.label)
            // A code node runs a command and never calls a model.
            .or_else(|| spawn.label.starts_with("code:").then(VecDeque::new))
            .ok_or_else(|| format!("no script for `{}`", spawn.label))?;
        let model = Arc::new(Scripted::new(replies));
        self.cancels
            .lock()
            .expect("lock")
            .insert(spawn.label.clone(), context.cancel.clone());
        self.models
            .lock()
            .expect("lock")
            .insert(spawn.label.clone(), Arc::clone(&model));
        let all: Vec<Arc<dyn Tool>> = vec![
            Arc::new(TestWrite {
                declares: self.declares,
                gauge: Arc::clone(&self.writes),
                pause_ms: self.pause_ms,
            }),
            Arc::new(TestBash),
        ];
        let tools = match &spawn.tools {
            Some(names) => all
                .into_iter()
                .filter(|tool| names.contains(&tool.spec().name))
                .collect(),
            None => all,
        };
        let config = Config {
            model: "scripted".to_owned(),
            system: vec![spawn.brief.clone()],
            max_tokens: None,
            tool_deadline: Duration::from_secs(20),
            compact_at: None,
            style: None,
            report: None,
        };
        // Nobody answers a unit's approvals in these tests, whatever `spawn.unattended` says.
        let approver: Arc<dyn crate::Approver> = Arc::new(Unattended);
        Ok((
            Agent::new(model as _, tools, approver, context, config),
            "scripted".to_owned(),
        ))
    }

    fn models(&self) -> Vec<ModelChoice> {
        Vec::new()
    }

    fn agent_types(&self) -> Vec<AgentType> {
        Vec::new()
    }

    fn background(&self) -> Option<Arc<dyn Background>> {
        None
    }
}

/// A reply that calls `write` for `path`, then (next request) a reply saying `then`.
pub fn writes(path: &str, content: &str, then: &str) -> Vec<Response> {
    vec![
        reply(
            vec![ContentBlock::ToolUse {
                id: format!("w-{path}"),
                name: "write".to_owned(),
                input: json!({"path": path, "content": content}),
                input_error: None,
            }],
            StopReason::ToolUse,
        ),
        say(then),
    ]
}

/// What a split says: the units as a JSON array.
pub fn units(list: &str) -> Vec<Response> {
    vec![say(&format!("```json\n{list}\n```"))]
}

/// Answers a flow's questions in order, as a person at the keyboard would.
pub struct Person {
    answers: Mutex<VecDeque<Answers>>,
    pub asked: Mutex<Vec<String>>,
}

use crate::{Answer, Answers, Approval, Verdict};

impl Person {
    /// Someone who answers with `labels`, one question each; a question with no answer left is
    /// put aside.
    pub fn who_says(labels: &[&str]) -> Arc<Self> {
        Arc::new(Self {
            answers: Mutex::new(
                labels
                    .iter()
                    .map(|label| Answers::Given(vec![Answer::Chose(vec![(*label).to_owned()])]))
                    .collect(),
            ),
            asked: Mutex::new(Vec::new()),
        })
    }
}

impl crate::Approver for Person {
    fn approve<'a>(&'a self, _approval: &'a Approval) -> BoxFuture<'a, Verdict> {
        Box::pin(async { Verdict::Unanswered("not asked".to_owned()) })
    }

    fn can_ask(&self) -> bool {
        true
    }

    fn ask<'a>(&'a self, questions: &'a [crate::Question]) -> BoxFuture<'a, Answers> {
        Box::pin(async move {
            self.asked.lock().expect("lock").push(
                questions
                    .first()
                    .map(|q| q.question.clone())
                    .unwrap_or_default(),
            );
            self.answers
                .lock()
                .expect("lock")
                .pop_front()
                .unwrap_or(Answers::Dismissed)
        })
    }
}

/// A context for the repository at `dir`, with `lanes`, whose questions `person` answers.
pub fn context(
    dir: &Path,
    lanes: prometheus_policy::Lanes,
    person: Option<Arc<Person>>,
) -> crate::Context {
    let policy = Policy::new(Mode::WorkspaceWrite, dir, true)
        .expect("policy")
        .with_lanes(lanes);
    let mut context = crate::Context::new(policy, dir.join(".git/prometheus-output"));
    if let Some(person) = person {
        context.asker = crate::Asker::new(person);
    }
    context
}

/// Events a run reported, in order.
pub fn sink() -> (super::Sink, Arc<Mutex<Vec<crate::Event>>>) {
    let events = Arc::new(Mutex::new(Vec::new()));
    let seen = Arc::clone(&events);
    let sink: super::Sink = Arc::new(move |event| seen.lock().expect("lock").push(event));
    (sink, events)
}
