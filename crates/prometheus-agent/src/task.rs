//! Subagents: a sub-task in a conversation of its own, whose report comes back as the result.
//!
//! A subagent is an agent like the main one, built by the session's [`Spawner`] with the same
//! hooks: the review recorder sees its changes, the language server reports on its edits, the
//! user's hooks run for its calls. What differs is chosen per call:
//! - **mode:** `write` (the default) may change files, and runs alone; `read` changes nothing,
//!   with the workspace locked, so several run at once;
//! - **model and effort:** any model the session can reach; by default the main agent's;
//! - **agent type:** a brief, model and tool list defined in an agents directory.
//!
//! While it runs, its events reach every front end as [`Event::Subagent`], so it can be
//! followed, opened and steered like the main agent. Sent to the background, or moved there
//! with Ctrl+B, it keeps running after the call returns, and its report arrives through the
//! main agent's inbox, waking the agent if it is idle.

use std::collections::HashMap;
use std::fmt::Write as _;
use std::path::PathBuf;
use std::sync::{Arc, Mutex, PoisonError};

use futures_util::future::BoxFuture;
use prometheus_ai::{ContentBlock, Message, Model, ToolSpec};
use prometheus_policy::Access;
use serde_json::{Value, json};
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;

use crate::{
    Agent, Approval, Approver, Context, End, Event, Inbox, Late, Outcome, Report, RunOutcome, Tool,
    Verdict, worktree,
};

/// What a subagent that may change files is told, after the system prompt it shares with the
/// main agent.
pub const WRITE_BRIEF: &str = "You are a subagent: another agent gave you one task. Do it \
     completely, changing files as it needs and nothing beyond it, then finish with a report: \
     what you did and changed, with file paths and line numbers, what you checked, and what is \
     left or uncertain. The task is yours: do it yourself, you have no subagents to hand it \
     to. \"The operator\" above is the person the other agent serves, who reads only your \
     report: settle what you can, and say in the report what you could not. Keep the report \
     under 300 words unless the task needs more. The other agent sees only the report, so it \
     must stand on its own. The report is the text of your last reply: write it, do not call a \
     tool with it. A reply that carries no text, because it ends on a tool call or on a bare \
     acknowledgement, hands the other agent nothing.";

/// What a read-only subagent is told.
pub const READ_BRIEF: &str = "You are a subagent: another agent gave you one task. The session \
     is read-only for you: read, search and run commands that only look, but change nothing, \
     and write no files, not even temporary ones or in the scratch directory above. Be quick: \
     put every independent search and read in one reply, and search broadly first when you do \
     not know where something lives. If the task spans more than you can cover well, say in \
     the report what you left out. \"The operator\" above is the person the other agent \
     serves, who reads only your report. \
     Finish with a report that answers the task: what you found, with file paths and line \
     numbers, and what you could not find out. Give the answer, not the files; keep it under \
     300 words unless the task needs more. The other agent sees only the report, so it must \
     stand on its own. The report is the text of your last reply: write it, do not call a tool \
     with it, and do not end on a bare acknowledgement.";

/// How many levels of subagents there may be: one. The main agent's subagents are level one,
/// and they start no others.
///
/// The session's spawner leaves `task` out of a subagent's tools, so this is the same rule
/// held a second time, at the one place that would otherwise let a chain of subagents handing
/// their task on spend the session's money with nobody watching.
pub const MAX_DEPTH: u8 = 1;

/// The model subagents use by default, shared with whoever switches models.
pub type ModelSlot = Arc<Mutex<(Arc<dyn Model>, String)>>;

/// Whether a subagent may change files.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Mode {
    /// It may change files, and runs alone.
    Write,
    /// It changes nothing, so several run at once.
    Read,
}

impl Mode {
    /// `write` or `read`.
    #[must_use]
    pub fn parse(text: &str) -> Option<Self> {
        match text.trim().to_ascii_lowercase().as_str() {
            "write" | "edit" | "full" => Some(Self::Write),
            "read" | "read-only" | "readonly" | "research" => Some(Self::Read),
            _ => None,
        }
    }

    /// `write` or `read`.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Write => "write",
            Self::Read => "read",
        }
    }
}

/// A model the session can use, as the `models` tool and the `task` tool list it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelChoice {
    /// `provider/id`.
    pub spec: String,
    /// The context window, in tokens.
    pub window: u64,
    /// Whether the window is known rather than assumed.
    pub window_known: bool,
    /// Whether it takes images, when known.
    pub images: Option<bool>,
    /// The effort levels it takes.
    pub efforts: Vec<String>,
    /// Whether its provider's key is set.
    pub ready: bool,
    /// Whether the main agent uses it now.
    pub current: bool,
}

/// A kind of subagent defined in an agents directory: a brief, and the model, effort, mode and
/// tools it runs with.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AgentType {
    /// Its name, as `task` takes it.
    pub name: String,
    /// When to use it.
    pub description: String,
    /// Its model, as `provider/id`; `None` for the main agent's.
    pub model: Option<String>,
    /// Its effort level.
    pub effort: Option<String>,
    /// Its mode; `None` for the default.
    pub mode: Option<Mode>,
    /// The tools it may use; `None` for all of them.
    pub tools: Option<Vec<String>>,
    /// Whether it works in a git worktree of its own unless the call says nothing else is
    /// wanted: its frontmatter's `isolation: worktree`.
    pub isolated: bool,
    /// Shell commands it may not run, as `git push`: held on top of what the session forbids.
    pub deny_commands: Vec<String>,
    /// Paths it may not write, as globs: held on top of what the session forbids.
    pub deny_paths: Vec<String>,
    /// What it is told, after the system prompt.
    pub brief: String,
    /// The file it comes from.
    pub path: PathBuf,
}

/// What to build a subagent with, once the call and its agent type are combined.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Spawn {
    /// The model, as `provider/id`; `None` for the main agent's.
    pub model: Option<String>,
    /// The effort level, by name; `None` for the model's own.
    pub effort: Option<String>,
    /// Its mode.
    pub mode: Mode,
    /// The tools it may use; `None` for all of them.
    pub tools: Option<Vec<String>>,
    /// Shell commands it may not run: see [`AgentType::deny_commands`].
    pub deny_commands: Vec<String>,
    /// Paths it may not write: see [`AgentType::deny_paths`].
    pub deny_paths: Vec<String>,
    /// What it is told after the system prompt.
    pub brief: String,
    /// What the operator sees it as, such as in its approvals.
    pub label: String,
    /// Whether nobody is there to approve its calls, as in a flow: a call that needs approval
    /// is not run and the model is told so, instead of the run waiting on the operator.
    pub unattended: bool,
}

impl Spawn {
    /// `context` held to what the agent type forbids this subagent, on top of what the session
    /// does: a command or a path the type denies is denied here and nowhere else. Constraints
    /// only tighten, so a type can make its subagents stricter than the main agent, never looser.
    #[must_use]
    pub fn restrict(&self, context: Context) -> Context {
        if self.deny_commands.is_empty() && self.deny_paths.is_empty() {
            return context;
        }
        context.restricted(vec![prometheus_policy::ConstraintRule {
            id: format!("agent:{}", self.label),
            text: format!("the {} agent is not allowed to do that", self.label),
            severity: prometheus_policy::Severity::Hard,
            decision: prometheus_policy::ConstraintDecision::Deny,
            paths: self.deny_paths.clone(),
            commands: self.deny_commands.clone(),
        }])
    }
}

/// Background work the session tracks together, shell jobs and subagents alike: listed,
/// waited on and stopped the same way.
pub trait Background: Send + Sync {
    /// Tracks work called `label`, whose output and report go to `output`; cancelling `stop`
    /// ends it. `writes` says whether it may change files, so a mode that freezes the workspace
    /// knows what it must stop and what may go on. Returns its number.
    fn track(&self, label: &str, output: PathBuf, stop: CancellationToken, writes: bool) -> u32;
    /// Work `id` ended; `ok` says whether it succeeded.
    fn ended(&self, id: u32, ok: bool);
    /// The agent whose inbox is `from` has ended: what it started and left running now reports
    /// to `to`, the inbox of the agent that started it, so nothing speaks into a dead inbox.
    fn release(&self, _from: &Inbox, _to: &Inbox) {}
}

/// Builds subagents for the session, with its tools, hooks and models.
pub trait Spawner: Send + Sync {
    /// An agent for `spawn`, running in `context`, and the model it uses as `provider/id`.
    ///
    /// # Errors
    ///
    /// Says why the agent cannot be built, such as a model the session does not know, listing
    /// the choices.
    fn build(&self, spawn: &Spawn, context: Context) -> Result<(Agent, String), String>;

    /// The models the session can use.
    fn models(&self) -> Vec<ModelChoice>;

    /// The agent types defined for this workspace.
    fn agent_types(&self) -> Vec<AgentType>;

    /// Where background work is tracked, when the session tracks it.
    fn background(&self) -> Option<Arc<dyn Background>>;
}

/// Where subagents' events go once their call has returned, tagged with the call.
type Followers = Arc<Mutex<Option<mpsc::UnboundedSender<(String, Event)>>>>;

/// The subagents running now, by the call that started them, so the operator can steer and
/// stop them.
#[derive(Debug, Clone, Default)]
pub struct Subagents {
    running: Arc<Mutex<HashMap<String, Context>>>,
    /// Where a subagent's events go once its call has returned, as for one in the background.
    late: Followers,
    /// Subagents that have finished, kept so one can be resumed.
    kept: Arc<Mutex<Kept>>,
    /// What each running subagent is called, by its call, so a message can name it.
    names: Arc<Mutex<HashMap<String, Named>>>,
}

/// A running subagent as another agent can name it.
#[derive(Debug, Clone)]
struct Named {
    /// Its description.
    label: String,
    /// The job it runs as, once it is in the background.
    job: Option<u32>,
}

/// How many finished subagents are kept for resuming; the oldest go first.
const KEPT: usize = 20;

/// A finished subagent: how it was built, and what it said and did.
#[derive(Debug)]
struct Resumable {
    spawn: Spawn,
    messages: Vec<Message>,
    /// Whether it ran in a worktree of its own: resuming it in the workspace would leave every
    /// path in its history pointing somewhere else.
    isolated: bool,
}

#[derive(Debug, Default)]
struct Kept {
    /// Ids handed out so far, which only grow.
    issued: u32,
    /// The finished subagents, oldest first, by id.
    items: Vec<(String, Resumable)>,
    /// Ids being resumed right now: one subagent is not two, so a second resume of the same id
    /// is refused until the first has finished and been kept again.
    resuming: Vec<String>,
}

impl Subagents {
    /// Keeps a finished subagent, under its own id when it was resumed and a new one otherwise,
    /// and returns the id. The model passes it as `resume` to carry on with the same subagent.
    fn keep(
        &self,
        existing: Option<&str>,
        spawn: Spawn,
        messages: Vec<Message>,
        isolated: bool,
    ) -> String {
        let mut kept = self.kept.lock().unwrap_or_else(PoisonError::into_inner);
        let id = existing.map_or_else(
            || {
                kept.issued += 1;
                format!("s{}", kept.issued)
            },
            str::to_owned,
        );
        kept.resuming.retain(|running| *running != id);
        kept.items.retain(|(known, _)| *known != id);
        kept.items.push((
            id.clone(),
            Resumable {
                spawn,
                messages,
                isolated,
            },
        ));
        if kept.items.len() > KEPT {
            kept.items.remove(0);
        }
        id
    }

    /// How the finished subagent `id` was built, and its history, for resuming it.
    fn resumable(&self, id: &str) -> Option<(Spawn, Vec<Message>, bool)> {
        self.kept
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .items
            .iter()
            .find(|(known, _)| known == id)
            .map(|(_, kept)| (kept.spawn.clone(), kept.messages.clone(), kept.isolated))
    }

    /// The resume of `id` did not get as far as running.
    fn end_resume(&self, id: &str) {
        self.kept
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .resuming
            .retain(|running| running != id);
    }

    /// Marks `id` as being resumed; false when it already is.
    fn begin_resume(&self, id: &str) -> bool {
        let mut kept = self.kept.lock().unwrap_or_else(PoisonError::into_inner);
        if kept.resuming.iter().any(|running| running == id) {
            return false;
        }
        kept.resuming.push(id.to_owned());
        true
    }

    /// The ids that can be resumed, oldest first.
    fn resumable_ids(&self) -> Vec<String> {
        self.kept
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .items
            .iter()
            .map(|(id, _)| id.clone())
            .collect()
    }

    /// The events of subagents whose call has returned: a background subagent keeps going,
    /// and whoever follows the session follows it here.
    #[must_use]
    pub fn follow(&self) -> mpsc::UnboundedReceiver<(String, Event)> {
        let (sender, receiver) = mpsc::unbounded_channel();
        *self.late.lock().unwrap_or_else(PoisonError::into_inner) = Some(sender);
        receiver
    }

    /// Passes on an event of the subagent of `call` after its call returned.
    pub fn late(&self, call: &str, event: Event) {
        if let Some(sender) = &*self.late.lock().unwrap_or_else(PoisonError::into_inner) {
            sender.send((call.to_owned(), event)).ok();
        }
    }

    fn running(&self) -> std::sync::MutexGuard<'_, HashMap<String, Context>> {
        self.running.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Gives the subagent of `call` the operator's words, numbered `id`, for its next step.
    /// Returns whether it is still running.
    #[must_use]
    pub fn steer(&self, call: &str, id: u64, text: &str) -> bool {
        self.running().get(call).is_some_and(|context| {
            context.steer(
                id,
                vec![ContentBlock::Text {
                    text: text.to_owned(),
                }],
            );
            true
        })
    }

    /// Interrupts the subagent of `call`: what it runs now stops and it ends. Returns whether
    /// it was running.
    #[must_use]
    pub fn stop(&self, call: &str) -> bool {
        self.running().get(call).is_some_and(|context| {
            context.cancel.cancel();
            true
        })
    }

    fn add(&self, call: &str, context: Context) {
        self.running().insert(call.to_owned(), context);
    }

    fn remove(&self, call: &str) {
        self.running().remove(call);
        self.names
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .remove(call);
    }

    /// Records what the subagent of `call` is called.
    fn name(&self, call: &str, label: &str) {
        self.names
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .insert(
                call.to_owned(),
                Named {
                    label: label.to_owned(),
                    job: None,
                },
            );
    }

    /// Records the job the subagent of `call` runs as.
    fn set_job(&self, call: &str, job: u32) {
        if let Some(named) = self
            .names
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .get_mut(call)
        {
            named.job = Some(job);
        }
    }

    /// The call of the running subagent `to` names: its job number (`3`, `job 3`), or its
    /// description, whole or in part when only one matches.
    fn find(&self, to: &str) -> Result<String, String> {
        let owned: Vec<(String, Named)> = self
            .names
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .iter()
            .map(|(call, named)| (call.clone(), named.clone()))
            .collect();
        let wanted = to.trim().trim_start_matches('#');
        let wanted = wanted.strip_prefix("job ").unwrap_or(wanted).trim();
        let lower = wanted.to_lowercase();
        let running: Vec<(&String, &Named)> =
            owned.iter().map(|(call, named)| (call, named)).collect();
        if let Ok(job) = wanted.parse::<u32>()
            && let Some((call, _)) = running.iter().find(|(_, named)| named.job == Some(job))
        {
            return Ok((*call).clone());
        }
        let whole: Vec<_> = running
            .iter()
            .filter(|(_, named)| named.label.to_lowercase() == lower)
            .collect();
        let part: Vec<_> = running
            .iter()
            .filter(|(_, named)| !lower.is_empty() && named.label.to_lowercase().contains(&lower))
            .collect();
        let found = if whole.len() == 1 { whole } else { part };
        match found.as_slice() {
            [(call, _)] => Ok((*call).clone()),
            [] if running.is_empty() => Err(
                "No subagent is running. A finished one cannot be written to: `task` with its \
                 `resume` id carries on with it."
                    .to_owned(),
            ),
            [] => Err(format!(
                "No running subagent is called `{to}`. Running: {}.",
                Self::listed(&running)
            )),
            _ => Err(format!(
                "`{to}` names more than one subagent; say which: {}.",
                Self::listed(&running)
            )),
        }
    }

    fn listed(running: &[(&String, &Named)]) -> String {
        let mut labels: Vec<String> = running
            .iter()
            .map(|(_, named)| {
                named.job.map_or_else(
                    || format!("`{}`", named.label),
                    |job| format!("`{}` (job {job})", named.label),
                )
            })
            .collect();
        labels.sort();
        labels.join(", ")
    }

    /// Hands `text` to the running subagent of `call` as news from another agent: it reads it at
    /// its next step, as a note, never as something the operator said. Returns whether it is
    /// still running.
    fn tell(&self, call: &str, text: &str, from: &str) -> bool {
        self.running().get(call).is_some_and(|context| {
            context.inbox.post(crate::Late {
                source: "agent message".to_owned(),
                call: None,
                report: crate::Report::urgent(format!(
                    "A message from {from}, another agent in this session (not the operator): {text}"
                )),
            });
            true
        })
    }
}

/// An approver that says which subagent asks.
struct Asking {
    inner: Arc<dyn Approver>,
    label: String,
}

impl Approver for Asking {
    fn approve<'a>(&'a self, approval: &'a Approval) -> BoxFuture<'a, Verdict> {
        Box::pin(async move {
            let asked = Approval {
                reason: format!("subagent “{}”: {}", self.label, approval.reason),
                ..approval.clone()
            };
            self.inner.approve(&asked).await
        })
    }
}

/// An approver for work that runs with nobody watching, such as a flow's units: it never asks.
///
/// A call that needs approval comes back to the model as not run, with the reason, and the unit's
/// evidence says so; the run never waits on a person in the middle.
#[derive(Debug, Clone, Copy, Default)]
pub struct Unattended;

impl Approver for Unattended {
    fn approve<'a>(&'a self, approval: &'a Approval) -> BoxFuture<'a, Verdict> {
        Box::pin(async move {
            Verdict::Unanswered(format!(
                "this ran unattended, so {} was not approved; a person decides that, not a unit",
                approval.summary
            ))
        })
    }
}

/// `approver`, saying for each approval that the subagent called `label` asks.
#[must_use]
pub fn asking(approver: Arc<dyn Approver>, label: &str) -> Arc<dyn Approver> {
    Arc::new(Asking {
        inner: approver,
        label: label.to_owned(),
    })
}

/// The task's arguments.
struct Request {
    prompt: String,
    description: String,
    model: Option<String>,
    effort: Option<String>,
    agent: Option<String>,
    mode: Option<Mode>,
    background: bool,
    /// The id of a finished subagent to carry on with, instead of starting a new one.
    resume: Option<String>,
    /// Whether it works in a git worktree of its own.
    isolated: bool,
    /// A command that must show its result after the subagent says it is done: it is run by the
    /// harness, and a failure sends the subagent back with the evidence.
    check: Option<crate::goal::Check>,
    /// How many times the subagent may be run for its check to pass, the first included.
    max_attempts: u8,
    /// What a returned subagent may touch while it corrects.
    scope: Option<String>,
}

impl Request {
    fn parse(input: &Value) -> Result<Self, String> {
        let text = |key: &str| {
            input
                .get(key)
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|text| !text.is_empty())
                .map(str::to_owned)
        };
        let prompt = text("prompt").ok_or("Give the subagent its task as `prompt`.")?;
        let isolated = match text("isolation").as_deref() {
            None => false,
            Some("worktree") => true,
            Some(other) => {
                return Err(format!("`isolation` is `worktree`, not `{other}`."));
            }
        };
        let mode = match text("mode") {
            Some(mode) => Some(
                Mode::parse(&mode)
                    .ok_or_else(|| format!("`mode` is `write` or `read`, not `{mode}`."))?,
            ),
            None => None,
        };
        let check = match text("check") {
            Some(command) => Some(crate::goal::Check {
                command,
                expect: match text("expect") {
                    Some(expect) => crate::flow::model::parse_expect(&expect)?,
                    None => crate::goal::Expect::ExitZero,
                },
                timeout: 600,
            }),
            None => None,
        };
        let max_attempts = input
            .get("max_attempts")
            .and_then(Value::as_u64)
            .and_then(|attempts| u8::try_from(attempts.clamp(1, 5)).ok())
            .unwrap_or(crate::flow::DEFAULT_MAX_ATTEMPTS);
        Ok(Self {
            check,
            max_attempts,
            scope: text("scope"),
            description: text("description").unwrap_or_else(|| {
                prompt
                    .lines()
                    .next()
                    .unwrap_or("")
                    .chars()
                    .take(60)
                    .collect()
            }),
            prompt,
            model: text("model"),
            effort: text("effort"),
            agent: text("agent"),
            mode,
            background: input
                .get("background")
                .and_then(Value::as_bool)
                .unwrap_or(true),
            resume: text("resume"),
            isolated,
        })
    }
}

/// `task`: hand a sub-task to a subagent.
pub struct TaskTool {
    spawner: Arc<dyn Spawner>,
    subagents: Subagents,
}

impl TaskTool {
    /// Subagents built by `spawner`, listed in `subagents` while they run.
    #[must_use]
    pub fn new(spawner: Arc<dyn Spawner>, subagents: Subagents) -> Self {
        Self { spawner, subagents }
    }

    /// Whether the agent type the request names works in a worktree of its own.
    fn type_isolates(&self, request: &Request) -> bool {
        request.agent.as_ref().is_some_and(|name| {
            self.spawner
                .agent_types()
                .iter()
                .any(|kind| kind.name == *name && kind.isolated)
        })
    }

    /// The call's request combined with its agent type.
    fn spawn(&self, request: &Request) -> Result<Spawn, String> {
        let kind = match &request.agent {
            Some(name) => {
                let types = self.spawner.agent_types();
                let names: Vec<String> = types.iter().map(|kind| kind.name.clone()).collect();
                Some(
                    types
                        .into_iter()
                        .find(|kind| kind.name == *name)
                        .ok_or_else(|| {
                            format!(
                                "There is no agent type `{name}`. Defined: {}.",
                                if names.is_empty() {
                                    "none".to_owned()
                                } else {
                                    names.join(", ")
                                }
                            )
                        })?,
                )
            }
            None => None,
        };
        let mode = request
            .mode
            .or_else(|| kind.as_ref().and_then(|kind| kind.mode))
            .unwrap_or(Mode::Write);
        let standard = match mode {
            Mode::Write => WRITE_BRIEF,
            Mode::Read => READ_BRIEF,
        };
        let brief = kind.as_ref().map_or_else(
            || standard.to_owned(),
            |kind| format!("{standard}\n\n{}", kind.brief.trim()),
        );
        // Its own name, as the other agent gave it: the only thing a subagent is not told is what
        // it was called.
        let brief = format!(
            "{brief}\n\nYour task is called \"{}\".",
            request.description
        );
        Ok(Spawn {
            model: request
                .model
                .clone()
                .or_else(|| kind.as_ref().and_then(|kind| kind.model.clone())),
            effort: request
                .effort
                .clone()
                .or_else(|| kind.as_ref().and_then(|kind| kind.effort.clone())),
            mode,
            deny_commands: kind
                .as_ref()
                .map_or_else(Vec::new, |kind| kind.deny_commands.clone()),
            deny_paths: kind
                .as_ref()
                .map_or_else(Vec::new, |kind| kind.deny_paths.clone()),
            tools: kind.and_then(|kind| kind.tools),
            brief,
            label: request.description.clone(),
            unattended: false,
        })
    }

    /// How the subagent for `request` is built, and the history it starts with. A resumed
    /// subagent is built as it was, with what it said and did, and gets the new prompt as the
    /// next thing it is asked.
    fn resolve(&self, request: &Request) -> Result<(Spawn, Option<Vec<Message>>), Outcome> {
        let Some(id) = &request.resume else {
            return self
                .spawn(request)
                .map(|spawn| (spawn, None))
                .map_err(Outcome::error);
        };
        if request.isolated {
            // Its history names the paths of the checkout it had, or of the workspace; a new
            // worktree would be somewhere else and every path in it wrong.
            return Err(Outcome::error(
                "A resumed subagent continues where it was and cannot start in a new worktree: \
                 leave `isolation` out, or start a new subagent.",
            ));
        }
        if let Some((spawn, messages, isolated)) = self.subagents.resumable(id) {
            if isolated {
                return Err(Outcome::error(format!(
                    "Subagent `{id}` ran in a worktree of its own, which is gone; resuming it in \
                     the workspace would leave its paths pointing at the wrong files. Start a new \
                     subagent, with `isolation` if it needs one."
                )));
            }
            if !self.subagents.begin_resume(id) {
                return Err(Outcome::error(format!(
                    "Subagent `{id}` is already being resumed; wait for it to finish."
                )));
            }
            let spawn = Spawn {
                label: request.description.clone(),
                ..spawn
            };
            return Ok((spawn, Some(messages)));
        }
        let known = self.subagents.resumable_ids();
        Err(Outcome::error(format!(
            "There is no finished subagent `{id}` to resume. {}",
            if known.is_empty() {
                "None has finished yet.".to_owned()
            } else {
                format!("Resumable: {}.", known.join(", "))
            }
        )))
    }

    /// A checkout of its own for the subagent of `call`, when `request` asks for one: the context
    /// `own` rooted there, so its paths, shell and file tools work in the checkout. Without the
    /// request, `own` as it is.
    async fn isolate(
        request: &Request,
        call: &str,
        own: Context,
        context: &Context,
    ) -> Result<(Option<worktree::Worktree>, Context), Outcome> {
        if !request.isolated {
            return Ok((None, own));
        }
        let tree = worktree::create(context.workspace(), &crate::file_safe(call))
            .await
            .map_err(|message| Outcome::error(format!("Not run: {message}")))?;
        match own.rooted_at(&tree.path) {
            Ok(rooted) => Ok((Some(tree), rooted)),
            Err(error) => {
                worktree::discard(tree).await;
                Err(Outcome::error(format!(
                    "Not run: cannot work in the worktree: {error}"
                )))
            }
        }
    }

    #[expect(
        clippy::too_many_lines,
        reason = "one start-up sequence whose steps share a dozen locals; split, they would be passed back and forth"
    )]
    async fn delegate(&self, request: Request, context: &Context) -> Outcome {
        let (spawn, prior) = match self.resolve(&request) {
            Ok(resolved) => resolved,
            Err(refused) => return refused,
        };
        let call = context.call.clone().unwrap_or_default();
        // Its own token: a subagent moved to the background outlives the turn.
        let stop = CancellationToken::new();
        // If this call is dropped (the turn was aborted before its own cancel branch ran), the
        // spawned subagent must not run on with nobody tracking it. Defused where it is meant to
        // outlive the call: when it has finished, and when it goes on in the background.
        let mut abandoned = Some(stop.clone().drop_guard());
        let own = context.for_subagent(stop.clone(), spawn.mode == Mode::Read);
        let own = spawn.restrict(own);
        let (tree, own) = match Self::isolate(&request, &call, own, context).await {
            Ok(isolated) => isolated,
            Err(refused) => {
                if let Some(id) = &request.resume {
                    self.subagents.end_resume(id);
                }
                return refused;
            }
        };
        let (mut agent, model) = match self.spawner.build(&spawn, own.clone()) {
            Ok(built) => built,
            Err(message) => {
                if let Some(tree) = tree {
                    worktree::discard(tree).await;
                }
                if let Some(id) = &request.resume {
                    self.subagents.end_resume(id);
                }
                return Outcome::error(message);
            }
        };
        if let Some(messages) = prior {
            agent = agent.with_history(messages);
        }
        // What it leaves running when it ends reports to whoever started it.
        let handoff = self
            .spawner
            .background()
            .map(|background| (background, own.inbox.clone(), context.inbox.clone()));
        self.subagents.add(&call, own);
        self.subagents.name(&call, &request.description);
        let nested = context.nested.clone();
        if let Some(nested) = &nested {
            // The receiver wraps an event with its call itself, as it does for every other.
            let started = Event::SubagentStarted {
                model: model.clone(),
            };
            nested.send((call.clone(), started)).ok();
        }
        let tag = call.clone();
        let prompt = request.prompt.clone();
        let followers = self.subagents.clone();
        let resumed = request.resume.clone();
        let kept_spawn = spawn.clone();
        let (check, max_attempts, scope) = (
            request.check.clone(),
            request.max_attempts,
            request.scope.clone(),
        );
        let named = request.description.clone();
        let mut running = tokio::spawn(async move {
            let mut calls = 0_usize;
            // While the call runs its events go with the main agent's; once it has returned,
            // as in the background, to whoever follows the session.
            let mut forward = |event: Event| {
                if matches!(event, Event::ToolFinished { .. }) {
                    calls += 1;
                }
                let undelivered = match &nested {
                    Some(nested) => nested
                        .send((tag.clone(), event))
                        .err()
                        .map(|error| error.0.1),
                    None => Some(event),
                };
                if let Some(event) = undelivered {
                    followers.late(&tag, event);
                }
            };
            let mut result = agent.run(&prompt, &mut forward).await;
            // The loop inside a unit: the harness runs the check, and a failure sends the
            // subagent back with the evidence, until it is green or out of attempts.
            let mut unmet = None;
            // Set instead of `unmet` when the check never ran: there is no failure to report.
            let mut unverified = None;
            if let Some(check) = &check {
                let mut unit = crate::flow::Unit::single(&named);
                unit.scope = scope.unwrap_or_default();
                let mut attempt = 1_u8;
                while matches!(&result, Ok(outcome) if matches!(outcome.end, End::Done { .. })) {
                    use crate::flow::verify::Verdict;
                    let evidence = agent.check_command(check).await;
                    let (reason, evidence) =
                        match crate::flow::verify::check_verdict(check, &evidence) {
                            Verdict::Green => {
                                unmet = None;
                                break;
                            }
                            Verdict::Red { reason, evidence } => (reason, evidence),
                            // A check that never ran says nothing about the work, and the subagent
                            // cannot make it run (it needs an approval nobody is there to give), so
                            // going back to it would only spend its attempts.
                            Verdict::Inconclusive { reason } | Verdict::Blocked { reason } => {
                                unmet = None;
                                unverified = Some(reason);
                                break;
                            }
                        };
                    unmet = Some(format!("{reason}\n{evidence}"));
                    if attempt >= max_attempts {
                        break;
                    }
                    attempt += 1;
                    let note = crate::flow::verify::Return {
                        unit: &unit,
                        attempt,
                        max: max_attempts,
                        reason: &reason,
                        evidence: &evidence,
                    }
                    .note();
                    result = agent.run(&note, &mut forward).await;
                }
            }
            if let Some((background, from, to)) = &handoff {
                background.release(from, to);
            }
            // Kept even when it did not finish: what it got done can be picked up again.
            let id = followers.keep(
                resumed.as_deref(),
                kept_spawn,
                agent.messages().to_vec(),
                tree.is_some(),
            );
            let mut outcome = report(&agent, result, calls);
            if let Some(unmet) = unmet {
                outcome.is_error = true;
                let _ = write!(
                    outcome.content,
                    "\n[its check still fails after {max_attempts} attempts, so this is not done: {unmet}]"
                );
            }
            if let Some(why) = unverified {
                outcome.is_error = true;
                let _ = write!(
                    outcome.content,
                    "\n[its work is not verified, and it was not sent back: {why}]"
                );
            }
            let _ = write!(
                outcome.content,
                "\n[subagent id {id}: pass it as `resume`, with a new `prompt`, to carry on with \
                 this subagent as it is]"
            );
            if let Some(tree) = tree {
                let note = worktree::finish(tree).await;
                outcome.content.push('\n');
                outcome.content.push_str(&note);
            }
            outcome
        });
        let background = self.spawner.background();
        if !request.background {
            // Only a call that could go on in the background is offered to Ctrl+B: one that
            // cannot would be picked as the oldest and take the request for the others.
            let watch = background.as_ref().map(|_| context.detach.watch(&call));
            tokio::select! {
                finished = &mut running => {
                    if let Some(guard) = abandoned.take() {
                        guard.disarm();
                    }
                    self.subagents.remove(&call);
                    return finished.unwrap_or_else(|error| {
                        Outcome::error(format!("The subagent failed: {error}"))
                    });
                }
                // Ctrl+B: it goes on in the background, as if asked to from the start.
                () = async {
                    match &watch {
                        Some(watch) => watch.requested().await,
                        None => std::future::pending().await,
                    }
                } => {}
                () = context.cancel.cancelled() => {
                    stop.cancel();
                    self.subagents.remove(&call);
                    return Outcome::error("The subagent was cancelled with the turn.");
                }
            }
        }
        let Some(background) = background else {
            stop.cancel();
            self.subagents.remove(&call);
            return Outcome::error("Subagents cannot run in the background in this mode.");
        };
        if let Some(guard) = abandoned.take() {
            guard.disarm();
        }
        self.go_on(
            Ongoing {
                call,
                label: request.description,
                model,
                running,
                stop,
                writes: spawn.mode == Mode::Write,
            },
            &background,
            context,
        )
    }

    /// Lets a subagent run on as a background job: its report goes to the job's file and to
    /// the main agent's inbox when it ends.
    fn go_on(
        &self,
        Ongoing {
            call,
            label,
            model,
            running,
            stop,
            writes,
        }: Ongoing,
        background: &Arc<dyn Background>,
        context: &Context,
    ) -> Outcome {
        let output = context
            .output_dir
            .join(format!("subagent-{}.md", crate::file_stem(&call)));
        let id = background.track(&format!("subagent: {label}"), output.clone(), stop, writes);
        self.subagents.set_job(&call, id);
        let inbox = context.inbox.clone();
        let epoch = inbox.epoch();
        let subagents = self.subagents.clone();
        let background = Arc::clone(background);
        let started = std::time::Instant::now();
        let shown = label.clone();
        tokio::spawn(async move {
            let outcome = running
                .await
                .unwrap_or_else(|error| Outcome::error(format!("The subagent failed: {error}")));
            subagents.remove(&call);
            // Its own end, under its call: followers mark it done.
            subagents.late(
                &call,
                Event::ToolFinished {
                    id: call.clone(),
                    name: "task".to_owned(),
                    outcome: outcome.clone(),
                    elapsed: started.elapsed(),
                    saved: None,
                },
            );
            if let Some(parent) = output.parent() {
                tokio::fs::create_dir_all(parent).await.ok();
            }
            tokio::fs::write(&output, &outcome.content).await.ok();
            background.ended(id, !outcome.is_error);
            let verdict = if outcome.is_error {
                "did not finish"
            } else {
                "finished"
            };
            // The same size handling as a foreground result: the whole report is in the file,
            // so an oversized one is cut here with a pointer to it rather than filling the
            // parent's context.
            let text = if outcome.content.len() > crate::MAX_RESULT_BYTES {
                let head = crate::floor_char_boundary(&outcome.content, crate::MAX_RESULT_BYTES);
                format!(
                    "{}\n… [the report is {} bytes; it is all in {} — read or grep it there]",
                    &outcome.content[..head],
                    outcome.content.len(),
                    output.display()
                )
            } else {
                outcome.content.clone()
            };
            inbox.post_in(
                epoch,
                Late {
                    source: "subagent".to_owned(),
                    call: Some(call),
                    report: Report::urgent(format!(
                        "The background subagent “{label}” (job {id}) {verdict}:\n{text}"
                    )),
                },
            );
        });
        Outcome::ok(format!(
            "The subagent “{shown}” runs in the background as job {id}, on {model}. You will be \
             told when it finishes; carry on meanwhile. `job` with `output`, `wait` or `stop` and \
             id {id} checks on it."
        ))
    }
}

/// A subagent at work, about to go on in the background.
struct Ongoing {
    call: String,
    label: String,
    model: String,
    running: tokio::task::JoinHandle<Outcome>,
    stop: CancellationToken,
    /// Whether it may change files, so plan mode knows whether it has to stop.
    writes: bool,
}

/// The subagent's report: its last reply's text, with what it took.
fn report(
    agent: &Agent,
    result: Result<RunOutcome, prometheus_ai::Error>,
    calls: usize,
) -> Outcome {
    let outcome = match result {
        Ok(outcome) => outcome,
        Err(error) => return Outcome::error(format!("The subagent failed: {error}")),
    };
    let report = agent
        .messages()
        .iter()
        .rev()
        .find_map(|message| match message {
            Message::Assistant { content } => {
                let text: String = content
                    .iter()
                    .filter_map(|block| match block {
                        ContentBlock::Text { text } => Some(text.as_str()),
                        _ => None,
                    })
                    .collect();
                (!text.trim().is_empty()).then_some(text)
            }
            Message::User { .. } => None,
        })
        .unwrap_or_default();
    let mut text = report.trim().to_owned();
    let usage = outcome.usage;
    let _ = write!(
        text,
        "\n\n[subagent: {} {}, {calls} tool {}, {} input and {} output tokens]",
        outcome.turns,
        if outcome.turns == 1 {
            "reply"
        } else {
            "replies"
        },
        if calls == 1 { "call" } else { "calls" },
        crate::prompt_size(usage),
        usage.output
    );
    match outcome.end {
        End::Done { .. } if !report.trim().is_empty() => Outcome::ok(text),
        End::Done { .. } => Outcome::error(format!("The subagent ended without a report.{text}")),
        End::Cancelled => Outcome::error(format!("The subagent was stopped.{text}")),
        End::Refused => Outcome::error(format!(
            "The subagent stopped against the operator's check.{text}"
        )),
        End::Budget => Outcome::error(format!(
            "The subagent was stopped at its spending limit before it finished.{text}"
        )),
        End::Turns => Outcome::error(format!(
            "The subagent was stopped at its limit of model replies before it finished; its last \
             reply says where it stands.{text}"
        )),
    }
}

/// A subagent's settings from the main agent's: its brief after the system prompt.
#[must_use]
pub fn subagent_config(main: &crate::Config, brief: &str, model: String) -> crate::Config {
    let mut config = main.clone();
    // The environment section it shares names the main agent's model; its own is this one.
    config.system.push(format!(
        "{brief}\n\nYour own model is {model}: the Model line in the environment above is the \
         main agent's."
    ));
    config.model = model;
    // Its last reply is the report the main agent reads, so it may not end without one.
    config.report = Some(crate::REPORT_NOTE.to_owned());
    config
}

impl Tool for TaskTool {
    fn spec(&self) -> ToolSpec {
        let mut description = "Hand a self-contained task to a subagent: an agent of its own \
             with your tools, in a fresh conversation, that returns a report. Use it to keep \
             your context small: research that reads many files, or a separate piece of work. \
             By default it may change files (`mode: write`) and runs alone; with `mode: read` \
             it changes nothing, and several read subagents in one reply run in parallel. \
             `model` picks another model (the `models` tool lists them; default: yours), \
             `effort` how hard it thinks. `background: true` returns at once and tells you \
             when it finishes. Say exactly what to do and what the report should contain; the \
             report is the subagent's last reply, and one that ends without text is asked once \
             to write it."
            .to_owned();
        let types = self.spawner.agent_types();
        if !types.is_empty() {
            description.push_str("\n\nAgent types (`agent`):");
            for kind in &types {
                let _ = write!(description, "\n- {}: {}", kind.name, kind.description);
            }
        }
        let names: Vec<String> = types.into_iter().map(|kind| kind.name).collect();
        let mut agent =
            json!({"type": "string", "description": "An agent type defined for this workspace."});
        if !names.is_empty() {
            agent["enum"] = json!(names);
        }
        ToolSpec {
            name: "task".to_owned(),
            description,
            input_schema: json!({
                "type": "object",
                "properties": {
                    "description": {"type": "string", "description": "A few words, for the user."},
                    "prompt": {"type": "string"},
                    "mode": {"type": "string", "enum": ["write", "read"], "description": "write (default) may change files; read changes nothing and runs in parallel."},
                    "model": {"type": "string", "description": "provider/model; default: yours."},
                    "effort": {"type": "string", "description": "How hard it thinks, such as low or high."},
                    "agent": agent,
                    "background": {"type": "boolean", "description": "Default true: the call returns at once and you are told when it finishes, so you can start another meanwhile. False waits for its report."},
                    "resume": {"type": "string", "description": "The id a finished subagent's report ended with (such as s1): carries on with that subagent, which remembers what it did, and `prompt` is its next task. Its model, tools and mode stay as they were."},
                    "check": {"type": "string", "description": "A command the harness runs when the subagent says it is done, such as `just test`. If it fails the subagent is sent back with the evidence, up to `max_attempts` times; a report that still fails says so. Use it for work with a deterministic pass or fail."},
                    "expect": {"type": "string", "description": "What the check must show: exit:0 (default), exit:N, contains:TEXT or not-contains:TEXT."},
                    "max_attempts": {"type": "integer", "description": "With `check`: how many times the subagent may be run in all, 1 to 5 (default 3)."},
                    "scope": {"type": "string", "description": "With `check`: what a subagent that is sent back may touch, in words, so a correction stays the size of the failure."},
                    "isolation": {"type": "string", "enum": ["worktree"], "description": "`worktree`: it works in a git worktree of its own, on its own branch, so it cannot collide with you or another subagent in the same files. Its changes are not in your workspace; its report says where they are and how to take them. For tasks that write, when several run at once."}
                },
                "required": ["prompt"],
                "additionalProperties": false
            }),
        }
    }

    /// A read subagent changes nothing, so several run at once; a writer runs alone.
    fn is_read_only(&self, input: &Value) -> bool {
        let Ok(request) = Request::parse(input) else {
            return true;
        };
        let mode = request.mode.or_else(|| {
            request.agent.as_ref().and_then(|name| {
                self.spawner
                    .agent_types()
                    .into_iter()
                    .find(|kind| kind.name == *name)
                    .and_then(|kind| kind.mode)
            })
        });
        // Only a subagent that cannot write is read-only. A background one that can is not: it
        // returns at once, so running it alone costs nothing, and calling it read-only would let
        // it past plan mode, which refuses what changes files and does not reach into subagents.
        mode == Some(Mode::Read)
    }

    fn access(&self, input: &Value, _context: &Context) -> Result<Access, String> {
        Request::parse(input)?;
        Ok(Access::default())
    }

    fn summary(&self, input: &Value) -> String {
        input
            .get("description")
            .or_else(|| input.get("prompt"))
            .and_then(Value::as_str)
            .map(|text| {
                text.lines()
                    .next()
                    .unwrap_or("")
                    .chars()
                    .take(100)
                    .collect()
            })
            .unwrap_or_default()
    }

    fn saves_large_output(&self) -> bool {
        true
    }

    // A subagent's report is prose.
    fn tidy(&self, _input: &Value) -> crate::tidy::Tidy {
        crate::tidy::Tidy::Prose
    }

    fn run<'a>(&'a self, input: Value, context: &'a Context) -> BoxFuture<'a, Outcome> {
        Box::pin(async move {
            if context.depth >= MAX_DEPTH {
                return Outcome::error(
                    "Not run: a subagent cannot start others. Do the work yourself.".to_owned(),
                );
            }
            match Request::parse(&input) {
                Ok(mut request) => {
                    // An agent type that asks for a worktree gets one on a new subagent; a
                    // resumed one continues where it was, and is told so if it asks for one.
                    if !request.isolated && request.resume.is_none() && self.type_isolates(&request)
                    {
                        request.isolated = true;
                    }
                    self.delegate(request, context).await
                }
                Err(message) => Outcome::error(message),
            }
        })
    }
}

/// `send_message`: one agent writes to another in the same session.
pub struct SendMessageTool {
    subagents: Subagents,
}

impl SendMessageTool {
    /// A tool that reaches the subagents `subagents` tracks.
    #[must_use]
    pub const fn new(subagents: Subagents) -> Self {
        Self { subagents }
    }
}

impl Tool for SendMessageTool {
    fn spec(&self) -> ToolSpec {
        ToolSpec {
            name: "send_message".to_owned(),
            description: "Write to another agent in this session. From the main agent: `to` is a \
                          subagent that is running now, by its job number (`3`) or its \
                          description; it reads the message at its next step and carries on with \
                          it, to redirect it or hand it what it needs. From a subagent: `to` is \
                          `main`, the agent that started it. The message reaches the other agent \
                          as news from you, not as the operator's words. A finished subagent \
                          cannot be written to: `task` with its `resume` id carries on with it."
                .to_owned(),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "to": {"type": "string", "description": "A running subagent's job number or description; `main` from a subagent."},
                    "message": {"type": "string", "description": "What to tell it, on its own: it has not seen this conversation."}
                },
                "required": ["to", "message"],
                "additionalProperties": false
            }),
        }
    }

    fn is_read_only(&self, _input: &Value) -> bool {
        true
    }

    fn access(&self, _input: &Value, _context: &Context) -> Result<Access, String> {
        Ok(Access::default())
    }

    fn summary(&self, input: &Value) -> String {
        input
            .get("to")
            .and_then(Value::as_str)
            .unwrap_or("?")
            .to_owned()
    }

    fn run<'a>(&'a self, input: Value, context: &'a Context) -> BoxFuture<'a, Outcome> {
        Box::pin(async move {
            let text = |key: &str| {
                input
                    .get(key)
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .filter(|value| !value.is_empty())
            };
            let (Some(to), Some(message)) = (text("to"), text("message")) else {
                return Outcome::error("Give `to` and `message`.");
            };
            if to.eq_ignore_ascii_case("main") || to.eq_ignore_ascii_case("parent") {
                let Some(parent) = &context.parent else {
                    return Outcome::error(
                        "You are the main agent: there is no one above you. The operator reads \
                         your replies.",
                    );
                };
                parent.post(crate::Late {
                    source: "agent message".to_owned(),
                    call: context.call.clone(),
                    report: crate::Report::urgent(format!(
                        "A message from a subagent of yours, which is another agent (not the \
                         operator): {message}"
                    )),
                });
                return Outcome::ok(
                    "Sent to the agent that started you; it reads it at its next step.",
                );
            }
            let call = match self.subagents.find(to) {
                Ok(call) => call,
                Err(why) => return Outcome::error(why),
            };
            let from = if context.depth == 0 {
                "the main agent"
            } else {
                "a subagent"
            };
            if self.subagents.tell(&call, message, from) {
                Outcome::ok(format!("Sent to `{to}`; it reads it at its next step."))
            } else {
                Outcome::error(format!(
                    "`{to}` finished before the message could be delivered."
                ))
            }
        })
    }
}

/// `models`: what models the session can use, for choosing a subagent's.
pub struct ModelsTool {
    spawner: Arc<dyn Spawner>,
}

impl ModelsTool {
    /// The models `spawner` knows.
    #[must_use]
    pub fn new(spawner: Arc<dyn Spawner>) -> Self {
        Self { spawner }
    }
}

/// A context window as the `models` tool says it: `200K`, `1M`, `1.5M`.
fn window_text(window: u64) -> String {
    if window < 1_000_000 {
        return format!("{}K", window / 1024);
    }
    // One decimal of millions, as `12.5` for 12.5M, and a whole number of millions unadorned.
    let tenths = (window + 50_000) / 100_000;
    if tenths.is_multiple_of(10) {
        format!("{}M", tenths / 10)
    } else {
        format!("{}.{}M", tenths / 10, tenths % 10)
    }
}

/// The models as the `models` tool lists them, one per line.
#[must_use]
pub fn models_text(models: &[ModelChoice]) -> String {
    if models.is_empty() {
        return "No models are configured.".to_owned();
    }
    models
        .iter()
        .map(|model| {
            let mut line = model.spec.clone();
            if model.current {
                line.push_str(" (yours)");
            }
            let _ = write!(
                line,
                " · {} context{}",
                window_text(model.window),
                if model.window_known { "" } else { " (assumed)" }
            );
            match model.images {
                Some(true) => line.push_str(" · images"),
                Some(false) => line.push_str(" · text only"),
                None => {}
            }
            if !model.efforts.is_empty() {
                let _ = write!(line, " · effort {}", model.efforts.join("/"));
            }
            if !model.ready {
                line.push_str(" · no key set");
            }
            line
        })
        .collect::<Vec<_>>()
        .join("\n")
}

impl Tool for ModelsTool {
    fn spec(&self) -> ToolSpec {
        ToolSpec {
            name: "models".to_owned(),
            description: "List the models this session can use, for a subagent's `model`: \
                          each one's context window, whether it takes images, its effort \
                          levels, and which one is yours. A cheaper, faster model suits search \
                          and reading; a stronger one suits review and hard changes."
                .to_owned(),
            input_schema: json!({"type": "object", "properties": {}, "additionalProperties": false}),
        }
    }

    fn is_read_only(&self, _input: &Value) -> bool {
        true
    }

    fn access(&self, _input: &Value, _context: &Context) -> Result<Access, String> {
        Ok(Access::default())
    }

    fn summary(&self, _input: &Value) -> String {
        String::new()
    }

    fn run<'a>(&'a self, _input: Value, _context: &'a Context) -> BoxFuture<'a, Outcome> {
        Box::pin(async move { Outcome::ok(models_text(&self.spawner.models())) })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn context() -> Context {
        let dir = std::env::temp_dir();
        let policy =
            prometheus_policy::Policy::new(prometheus_policy::Mode::WorkspaceWrite, &dir, true)
                .expect("policy");
        Context::new(policy, dir.join("send-message-test"))
    }

    /// A subagent is not told it may start subagents, which the spawner never lets it do, and it
    /// is told its own model, since the environment section it shares names the main agent's.
    #[test]
    fn a_subagent_is_told_what_is_true_of_it_and_not_what_is_the_main_agents() {
        for brief in [WRITE_BRIEF, READ_BRIEF] {
            assert!(!brief.contains("subagents of your own"), "{brief}");
            assert!(brief.contains("\"The operator\" above"), "{brief}");
        }
        assert!(READ_BRIEF.contains("scratch directory"));
        let main = crate::Config {
            model: "parent/opus".to_owned(),
            system: vec!["core".to_owned(), "- Model: parent/opus".to_owned()],
            max_tokens: None,
            tool_deadline: std::time::Duration::from_secs(1),
            compact_at: None,
            report: None,
            style: None,
        };
        let config = subagent_config(&main, READ_BRIEF, "haiku".to_owned());
        assert_eq!(config.system[..2], main.system[..]);
        let brief = config.system.last().expect("the brief");
        assert!(brief.starts_with(READ_BRIEF));
        assert!(brief.contains("Your own model is haiku"), "{brief}");
        assert_eq!(config.model, "haiku");
    }

    /// A subagent of a type that forbids `git push` is denied it, and the main agent, whose
    /// context the subagent's was made from, is not.
    #[test]
    fn an_agent_types_denials_bind_its_subagents_and_nobody_else() {
        let spawn = |deny: &[&str]| Spawn {
            model: None,
            effort: None,
            mode: Mode::Write,
            deny_commands: deny.iter().map(|command| (*command).to_owned()).collect(),
            deny_paths: Vec::new(),
            tools: None,
            brief: String::new(),
            label: "careful".to_owned(),
            unattended: false,
        };
        let main = context();
        let push = prometheus_policy::Access::command("git push origin main");
        let own = spawn(&["git push"]).restrict(main.for_subagent(CancellationToken::new(), false));
        assert!(
            matches!(
                own.policy.decide(&push),
                prometheus_policy::Decision::Deny(reason) if reason.contains("agent:careful")
            ),
            "the subagent is denied"
        );
        assert!(
            !matches!(
                main.policy.decide(&push),
                prometheus_policy::Decision::Deny(_)
            ),
            "the main agent is not held to it"
        );
        let free = spawn(&[]).restrict(main.for_subagent(CancellationToken::new(), false));
        assert!(!matches!(
            free.policy.decide(&push),
            prometheus_policy::Decision::Deny(_)
        ));
    }

    fn running(subagents: &Subagents, call: &str, label: &str, job: Option<u32>) -> Context {
        let own = context();
        subagents.add(call, own.clone());
        subagents.name(call, label);
        if let Some(job) = job {
            subagents.set_job(call, job);
        }
        own
    }

    #[test]
    fn a_running_subagent_is_found_by_job_number_or_by_its_description() {
        let subagents = Subagents::default();
        running(&subagents, "c1", "Survey the TUI crate", Some(3));
        running(&subagents, "c2", "Survey the tools crate", Some(4));
        assert_eq!(subagents.find("3"), Ok("c1".to_owned()));
        assert_eq!(subagents.find("job 4"), Ok("c2".to_owned()));
        assert_eq!(subagents.find("#4"), Ok("c2".to_owned()));
        assert_eq!(subagents.find("survey the tui crate"), Ok("c1".to_owned()));
        assert_eq!(
            subagents.find("tools"),
            Ok("c2".to_owned()),
            "a part that only one has"
        );
        let both = subagents.find("survey").expect_err("two match");
        assert!(
            both.contains("more than one") && both.contains("job 3"),
            "{both}"
        );
        let none = subagents.find("deploy").expect_err("no such");
        assert!(none.contains("Running:"), "{none}");
        subagents.remove("c1");
        subagents.remove("c2");
        assert!(
            subagents
                .find("3")
                .expect_err("none running")
                .contains("resume")
        );
    }

    #[test]
    fn a_message_reaches_the_subagent_as_news_and_not_as_the_operators_words() {
        let subagents = Subagents::default();
        let target = running(&subagents, "c1", "Survey the TUI crate", None);
        assert!(subagents.tell("c1", "also check the footer", "the main agent"));
        let news = target.inbox.collect();
        assert_eq!(news.len(), 1);
        assert_eq!(news[0].source, "agent message");
        let text = &news[0].report.text;
        assert!(
            text.contains("not the operator") && text.contains("also check the footer"),
            "{text}"
        );
        assert!(
            !target.has_steers(),
            "it is no steer, which would read as the operator"
        );
        assert!(!subagents.tell("gone", "x", "the main agent"));
    }

    #[tokio::test]
    async fn a_subagent_writes_up_to_main_and_the_main_agent_cannot_write_up() {
        let tool = SendMessageTool::new(Subagents::default());
        let main = context();
        let child = main.for_subagent(CancellationToken::new(), false);
        let sent = tool
            .run(
                json!({"to": "main", "message": "found it in src/lib.rs"}),
                &child,
            )
            .await;
        assert!(!sent.is_error, "{}", sent.content);
        let news = main.inbox.collect();
        assert!(news[0].report.text.contains("found it in src/lib.rs"));
        let up = tool
            .run(json!({"to": "main", "message": "hello"}), &main)
            .await;
        assert!(
            up.is_error && up.content.contains("no one above you"),
            "{}",
            up.content
        );
        let nobody = tool
            .run(json!({"to": "ghost", "message": "hello"}), &main)
            .await;
        assert!(nobody.is_error && nobody.content.contains("No subagent is running"));
    }

    #[test]
    #[expect(
        clippy::decimal_literal_representation,
        reason = "the literals read as the token counts they are"
    )]
    fn a_window_is_read_in_k_or_m() {
        assert_eq!(window_text(128_000), "125K");
        assert_eq!(window_text(200_000), "195K");
        assert_eq!(window_text(262_144), "256K");
        assert_eq!(window_text(1_048_576), "1M");
        assert_eq!(window_text(1_500_000), "1.5M");
        assert_eq!(window_text(1_048_000), "1M");
        assert_eq!(window_text(2_000_000), "2M");
        assert_eq!(window_text(1_250_000), "1.3M", "rounded to a tenth");
    }

    #[test]
    #[expect(
        clippy::decimal_literal_representation,
        reason = "the literal reads as the token count it is"
    )]
    fn a_window_the_server_gave_is_not_called_an_assumption() {
        let model = |window, window_known| ModelChoice {
            spec: "cheapinf/deepseek-v4.1-flash-1214".to_owned(),
            current: false,
            window,
            window_known,
            images: None,
            efforts: Vec::new(),
            ready: true,
        };
        assert_eq!(
            models_text(&[model(1_048_576, true)]),
            "cheapinf/deepseek-v4.1-flash-1214 · 1M context"
        );
        assert_eq!(
            models_text(&[model(128_000, false)]),
            "cheapinf/deepseek-v4.1-flash-1214 · 125K context (assumed)"
        );
    }
}
