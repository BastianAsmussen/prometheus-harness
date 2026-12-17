//! Dev steering: a harness developer's hand on a live session.
//!
//! Not the operator's steering (words queued for the next round, see `Context::steer`): this
//! layer changes what the model is shown. It can edit the history, fake a tool's result, stop the
//! run at chosen points, and show the request the provider will get. Every front end speaks the
//! same [`DevCmd`] and reads the same [`View`], so the control channel, the `prometheus dev`
//! command and the TUI overlay are clients of one thing.
//!
//! The pieces:
//!
//! - [`Dev`] is the shared handle, carried on the tool `Context`. It is off until a front end
//!   calls [`Dev::enable`], and a disabled handle costs one atomic load at each hook.
//! - Edits address messages by index and carry the history revision they were made against
//!   ([`Dev::rev`]). The revision moves when history is rewritten (an edit, a compaction, a
//!   replaced history), not when the run appends, so an edit queued during a run still lands. A
//!   stale revision is refused with the current one, never applied blindly.
//! - The agent applies edits only where it owns its history: at the boundary before a request, in a
//!   pause, or when idle through `Agent::dev_edit`. Nothing changes during a stream.
//! - A pause is a [`PausePoint`] the run waits at until [`Dev::resume`]. While a run waits before a
//!   request, queued edits apply at once and the [`View`] is republished.
//!
//! The model cannot reach any of this: it is not a tool, hooks cannot call it, and front ends only
//! expose it when started with `--dev`.

use std::collections::VecDeque;
use std::fmt::Write as _;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, PoisonError};

use prometheus_ai::{ContentBlock, Message};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use tokio::sync::{Notify, broadcast};

/// How many applied batches `Edit::Undo` can step back through.
const UNDO_DEPTH: usize = 32;

/// One change to the history.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum Edit {
    /// Removes the message at `at`.
    Delete {
        /// Its index.
        at: usize,
    },
    /// Replaces the message at `at`.
    Replace {
        /// Its index.
        at: usize,
        /// The new message.
        message: Message,
    },
    /// Replaces one block of the message at `at`.
    ReplaceBlock {
        /// The message index.
        at: usize,
        /// The block index within it.
        block: usize,
        /// The new block.
        content: ContentBlock,
    },
    /// Inserts a message so it ends up at `at`; `at` equal to the length appends.
    Insert {
        /// Where it goes.
        at: usize,
        /// The message.
        message: Message,
    },
    /// Inserts a tool call the model never made, and its result, as two messages from `at`.
    Inject {
        /// Where the call goes; its result follows.
        at: usize,
        /// The tool name.
        tool: String,
        /// The call's arguments.
        input: Value,
        /// The result text.
        result: String,
        /// Whether the call failed.
        #[serde(default)]
        is_error: bool,
    },
    /// Keeps only the first `at` messages.
    Truncate {
        /// How many to keep.
        at: usize,
    },
    /// Puts back the history from before the last applied batch. Valid on its own only.
    Undo,
}

/// Where a run can be stopped.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "at", rename_all = "snake_case")]
pub enum Breakpoint {
    /// Before every request.
    BeforeRequest,
    /// Before the request number `n` of a run, counting from 1.
    Round {
        /// The request.
        n: u32,
    },
    /// Before a tool whose name matches `glob` (`*` matches any run of characters) runs.
    BeforeTool {
        /// The pattern.
        glob: String,
    },
    /// After a tool whose name matches `glob` ran, before the model sees its result.
    AfterTool {
        /// The pattern.
        glob: String,
    },
}

/// A tool call answered with a made-up result, so the model's reaction to it can be studied.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Override {
    /// The tool name pattern (`*` matches any run of characters).
    pub tool: String,
    /// When set, only calls whose arguments contain this text.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub input_contains: Option<String>,
    /// The result the model gets.
    pub result: String,
    /// Whether the result reports a failure.
    #[serde(default)]
    pub is_error: bool,
    /// Whether it applies to one call and is then removed.
    #[serde(default)]
    pub once: bool,
}

/// Where a run is stopped.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "at", rename_all = "snake_case")]
pub enum PausePoint {
    /// Before request `round` of the run.
    Request {
        /// Its number, from 1.
        round: u32,
    },
    /// Before the tool call `call` runs; resuming can answer it instead.
    BeforeTool {
        /// The call id.
        call: String,
        /// The tool name.
        tool: String,
        /// Its arguments.
        input: Value,
    },
    /// After the tool call `call` ran; resuming can replace its result.
    AfterTool {
        /// The call id.
        call: String,
        /// The tool name.
        tool: String,
        /// The result so far.
        result: String,
    },
}

/// What to do when resuming from a pause.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Resume {
    /// Stop again at the next place a run can be stopped, whatever the breakpoints say.
    #[serde(default)]
    pub step: bool,
    /// At a tool pause: the result the model gets in place of the call's (before the call runs,
    /// the call is skipped).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub result: Option<String>,
    /// Whether that result reports a failure.
    #[serde(default)]
    pub is_error: bool,
}

/// One message of the history as a front end lists it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Entry {
    /// Its index.
    pub index: usize,
    /// `user` or `assistant`.
    pub role: String,
    /// A rough size in bytes of its text.
    pub bytes: usize,
    /// The message.
    pub message: Message,
}

/// The state of a session as a developer sees it, republished at each pause and on demand.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct View {
    /// The history revision.
    pub rev: u64,
    /// The model id.
    pub model: String,
    /// The system prompt sections.
    pub system: Vec<String>,
    /// The tools the next request offers, by name.
    pub tools: Vec<String>,
    /// The history.
    pub history: Vec<Entry>,
    /// The messages of the next request, after trimming, role merging and image swapping.
    pub request: Vec<Message>,
    /// The messages of the request before it, for [`View::diff`].
    pub previous: Option<Vec<Message>>,
    /// Where the run is stopped, if it is.
    pub paused: Option<PausePoint>,
    /// The prompt size of the last request, in tokens.
    pub prompt_tokens: u64,
    /// The breakpoints set.
    pub breakpoints: Vec<Breakpoint>,
    /// The made-up tool results set.
    pub overrides: Vec<Override>,
    /// Why the permission rules answered the latest calls as they did, oldest first, one line
    /// each: `call: answer via how (detail)`.
    #[serde(default)]
    pub decisions: Vec<String>,
}

/// How many [`View::decisions`] are kept.
const DECISIONS_KEPT: usize = 200;

/// How the request changed from the one before.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Diff {
    /// How many leading messages are identical.
    pub common: usize,
    /// The previous request's messages after them.
    pub removed: Vec<Message>,
    /// This request's messages after them.
    pub added: Vec<Message>,
}

impl View {
    /// What differs between the request before and this one, `None` before a second request.
    #[must_use]
    pub fn diff(&self) -> Option<Diff> {
        let previous = self.previous.as_ref()?;
        let common = previous
            .iter()
            .zip(&self.request)
            .take_while(|(a, b)| a == b)
            .count();
        Some(Diff {
            common,
            removed: previous[common..].to_vec(),
            added: self.request[common..].to_vec(),
        })
    }
}

/// A command from a front end.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "cmd", rename_all = "snake_case")]
pub enum DevCmd {
    /// Reads the [`View`].
    Snapshot,
    /// Changes the history. Applied at once when the agent is idle or waiting in a pause, else at
    /// the next boundary before a request.
    Edit {
        /// The revision the edits were made against; `None` skips the check.
        #[serde(default)]
        rev: Option<u64>,
        /// The edits, applied together or not at all.
        edits: Vec<Edit>,
    },
    /// Adds a breakpoint.
    Break(Breakpoint),
    /// Removes every breakpoint.
    ClearBreaks,
    /// Adds a tool result override.
    Override(Override),
    /// Removes every override.
    ClearOverrides,
    /// Lets a paused run go on.
    Resume(Resume),
    /// Drops the last reply and asks again with the current state.
    Replay,
}

/// What a command answers.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "reply", rename_all = "snake_case")]
pub enum DevReply {
    /// The state of the session.
    View(Box<View>),
    /// The edits were applied: the new revision, and anything odd about the result.
    Applied {
        /// The revision now.
        rev: u64,
        /// Problems the edits left, such as a tool result whose call was deleted.
        warnings: Vec<String>,
    },
    /// The agent is running; the edits wait for the next boundary and are reported as
    /// [`DevEvent::Rewritten`] or [`DevEvent::Refused`] when they are applied.
    Queued,
    /// Done, with nothing to report.
    Done,
    /// Refused, with why.
    Error {
        /// Why.
        message: String,
    },
}

/// What happens to a session that a client following it should hear about.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "event", rename_all = "snake_case")]
pub enum DevEvent {
    /// A run stopped.
    Paused(PausePoint),
    /// A paused run went on.
    Resumed,
    /// Queued edits were applied.
    Rewritten {
        /// The revision now.
        rev: u64,
        /// Problems the edits left.
        warnings: Vec<String>,
    },
    /// Queued edits were refused.
    Refused {
        /// Why.
        why: String,
    },
}

/// A batch waiting for the agent to apply it.
#[derive(Debug, Clone)]
struct Queued {
    rev: Option<u64>,
    edits: Vec<Edit>,
}

#[derive(Debug, Default)]
struct State {
    /// The next run starts from the history as it is, with no new prompt.
    replay: bool,
    rev: u64,
    breakpoints: Vec<Breakpoint>,
    overrides: Vec<Override>,
    queue: VecDeque<Queued>,
    undo: VecDeque<Vec<Message>>,
    paused: Option<PausePoint>,
    resume: Option<Resume>,
    /// Stop at the next place a run can be stopped.
    step: bool,
    view: View,
    request: Option<Vec<Message>>,
    previous: Option<Vec<Message>>,
    decisions: VecDeque<String>,
}

#[derive(Debug)]
struct Inner {
    on: AtomicBool,
    state: Mutex<State>,
    wake: Notify,
    events: broadcast::Sender<DevEvent>,
    /// One pause at a time: tools run side by side, and two stopped at once would take each
    /// other's resume.
    gate: tokio::sync::Mutex<()>,
}

/// The shared handle to dev steering. Cloning shares it; the default is disabled.
#[derive(Debug, Clone)]
pub struct Dev(Arc<Inner>);

impl Default for Dev {
    fn default() -> Self {
        Self(Arc::new(Inner {
            on: AtomicBool::new(false),
            state: Mutex::new(State::default()),
            wake: Notify::new(),
            events: broadcast::channel(64).0,
            gate: tokio::sync::Mutex::new(()),
        }))
    }
}

impl Dev {
    fn state(&self) -> std::sync::MutexGuard<'_, State> {
        self.0.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Turns dev steering on. Hooks do nothing before this.
    pub fn enable(&self) {
        self.0.on.store(true, Ordering::Relaxed);
    }

    /// Whether it is on.
    #[must_use]
    pub fn is_on(&self) -> bool {
        self.0.on.load(Ordering::Relaxed)
    }

    /// The history revision.
    #[must_use]
    pub fn rev(&self) -> u64 {
        self.state().rev
    }

    /// Follows what happens to the session.
    #[must_use]
    pub fn subscribe(&self) -> broadcast::Receiver<DevEvent> {
        self.0.events.subscribe()
    }

    pub(crate) fn send(&self, event: DevEvent) {
        // No listener is fine: nobody is attached.
        self.0.events.send(event).ok();
    }

    /// The last published [`View`], with where the run is stopped.
    #[must_use]
    pub fn view(&self) -> View {
        let state = self.state();
        let mut view = state.view.clone();
        view.rev = state.rev;
        view.paused.clone_from(&state.paused);
        view.breakpoints.clone_from(&state.breakpoints);
        view.overrides.clone_from(&state.overrides);
        view.decisions = state.decisions.iter().cloned().collect();
        view
    }

    /// Keeps why a call was answered as it was, for the view. Only while steering is on.
    pub(crate) fn note_decision(&self, event: &crate::DecisionEvent) {
        if !self.is_on() {
            return;
        }
        let mut line = format!("{}: {} via {}", event.call, event.answer, event.via);
        if !event.detail.is_empty() {
            line.push_str(" (");
            line.push_str(&event.detail);
            line.push(')');
        }
        let mut state = self.state();
        state.decisions.push_back(line);
        while state.decisions.len() > DECISIONS_KEPT {
            state.decisions.pop_front();
        }
        drop(state);
    }

    pub(crate) fn publish(&self, mut view: View) {
        let mut state = self.state();
        view.rev = state.rev;
        view.paused.clone_from(&state.paused);
        view.previous.clone_from(&state.previous);
        state.view = view;
    }

    /// Records the request about to be sent, keeping the one before it for [`View::diff`].
    pub(crate) fn capture(&self, request: Vec<Message>) {
        let mut state = self.state();
        if state.request.as_ref() != Some(&request) {
            state.previous = state.request.take();
            state.request = Some(request);
        }
    }

    /// Adds a breakpoint.
    pub fn add_break(&self, breakpoint: Breakpoint) {
        let mut state = self.state();
        if !state.breakpoints.contains(&breakpoint) {
            state.breakpoints.push(breakpoint);
        }
    }

    /// Removes every breakpoint.
    pub fn clear_breaks(&self) {
        self.state().breakpoints.clear();
    }

    /// The breakpoints set.
    #[must_use]
    pub fn breaks(&self) -> Vec<Breakpoint> {
        self.state().breakpoints.clone()
    }

    /// Adds an override.
    pub fn add_override(&self, entry: Override) {
        self.state().overrides.push(entry);
    }

    /// Removes every override.
    pub fn clear_overrides(&self) {
        self.state().overrides.clear();
    }

    /// The overrides set.
    #[must_use]
    pub fn overrides(&self) -> Vec<Override> {
        self.state().overrides.clone()
    }

    /// The made-up result for a call of `tool` with `input`, taking a `once` override away.
    pub(crate) fn fake(&self, tool: &str, input: &Value) -> Option<(String, bool)> {
        if !self.is_on() {
            return None;
        }
        let mut state = self.state();
        let text = input.to_string();
        let at = state.overrides.iter().position(|entry| {
            glob(&entry.tool, tool)
                && entry
                    .input_contains
                    .as_deref()
                    .is_none_or(|needle| text.contains(needle))
        })?;
        let entry = if state.overrides[at].once {
            state.overrides.remove(at)
        } else {
            state.overrides[at].clone()
        };
        Some((entry.result, entry.is_error))
    }

    /// Queues edits for the agent to apply at its next boundary.
    pub fn queue_edit(&self, rev: Option<u64>, edits: Vec<Edit>) {
        self.state().queue.push_back(Queued { rev, edits });
        self.0.wake.notify_one();
    }

    pub(crate) fn take_queue(&self) -> Vec<(Option<u64>, Vec<Edit>)> {
        self.state()
            .queue
            .drain(..)
            .map(|queued| (queued.rev, queued.edits))
            .collect()
    }

    /// Lets a paused run go on. `false` when nothing is paused.
    #[must_use]
    pub fn resume(&self, resume: Resume) -> bool {
        let mut state = self.state();
        if state.paused.is_none() {
            return false;
        }
        state.resume = Some(resume);
        drop(state);
        self.0.wake.notify_one();
        true
    }

    /// Whether a run is stopped.
    #[must_use]
    pub fn is_paused(&self) -> bool {
        self.state().paused.is_some()
    }

    /// Whether to stop before request number `round` of the run.
    pub(crate) fn stops_at_request(&self, round: u32) -> bool {
        let state = self.state();
        state.step
            || state.breakpoints.iter().any(|breakpoint| {
                matches!(breakpoint, Breakpoint::BeforeRequest)
                    || matches!(breakpoint, Breakpoint::Round { n } if *n == round)
            })
    }

    fn stops_at_tool(&self, tool: &str, after: bool) -> bool {
        let state = self.state();
        state.step
            || state.breakpoints.iter().any(|breakpoint| match breakpoint {
                Breakpoint::BeforeTool { glob: pattern } if !after => glob(pattern, tool),
                Breakpoint::AfterTool { glob: pattern } if after => glob(pattern, tool),
                _ => false,
            })
    }

    /// Marks the run as stopped at `point`. Followers hear of it at [`Dev::announce`], once the
    /// view they will read is published.
    pub(crate) fn stop(&self, point: PausePoint) {
        let mut state = self.state();
        state.paused = Some(point.clone());
        state.resume = None;
        state.step = false;
        state.view.paused = Some(point);
    }

    /// Tells followers where the run is stopped.
    pub(crate) fn announce(&self) {
        let point = self.state().paused.clone();
        if let Some(point) = point {
            self.send(DevEvent::Paused(point));
        }
    }

    /// Waits at a stopped run until [`Dev::resume`] or `cancel`; `wake` runs on each wake-up
    /// first, so the agent can apply edits queued during the pause.
    pub(crate) async fn hold(
        &self,
        cancel: &tokio_util::sync::CancellationToken,
        mut wake: impl FnMut(),
    ) -> Resume {
        let resume = loop {
            wake();
            let taken = self.state().resume.take();
            if let Some(resume) = taken {
                break resume;
            }
            tokio::select! {
                () = self.0.wake.notified() => {}
                () = cancel.cancelled() => break Resume::default(),
            }
        };
        let mut state = self.state();
        state.paused = None;
        state.step = resume.step;
        state.view.paused = None;
        drop(state);
        self.send(DevEvent::Resumed);
        resume
    }

    /// Stops a tool call at a breakpoint, if one matches, and returns what resuming asked for.
    pub(crate) async fn pause_tool(
        &self,
        point: PausePoint,
        cancel: &tokio_util::sync::CancellationToken,
    ) -> Option<Resume> {
        if !self.is_on() {
            return None;
        }
        let (tool, after) = match &point {
            PausePoint::BeforeTool { tool, .. } => (tool.clone(), false),
            PausePoint::AfterTool { tool, .. } => (tool.clone(), true),
            PausePoint::Request { .. } => return None,
        };
        if !self.stops_at_tool(&tool, after) {
            return None;
        }
        let _one_at_a_time = self.0.gate.lock().await;
        self.stop(point);
        self.announce();
        Some(self.hold(cancel, || {}).await)
    }

    /// Takes the batch `undo` stack's top, if any.
    pub(crate) fn pop_undo(&self) -> Option<Vec<Message>> {
        self.state().undo.pop_back()
    }

    pub(crate) fn push_undo(&self, messages: Vec<Message>) {
        let mut state = self.state();
        state.undo.push_back(messages);
        while state.undo.len() > UNDO_DEPTH {
            state.undo.pop_front();
        }
        drop(state);
    }

    /// Makes the next run start from the history as it is.
    pub(crate) fn set_replay(&self) {
        self.state().replay = true;
    }

    /// Whether a replay was asked for; asking is spent.
    pub(crate) fn take_replay(&self) -> bool {
        std::mem::take(&mut self.state().replay)
    }

    /// Records that history was rewritten, and returns the new revision.
    pub(crate) fn bump(&self) -> u64 {
        let mut state = self.state();
        state.rev += 1;
        state.rev
    }

    /// Fails when `rev` is given and is not the current revision.
    pub(crate) fn check_rev(&self, rev: Option<u64>) -> Result<(), String> {
        let now = self.rev();
        match rev {
            Some(rev) if rev != now => Err(format!(
                "history moved: you edited revision {rev}, it is at {now}; read it again"
            )),
            _ => Ok(()),
        }
    }
}

/// Whether `name` matches `pattern`, where `*` matches any run of characters.
#[must_use]
pub fn glob(pattern: &str, name: &str) -> bool {
    let mut parts = pattern.split('*');
    let first = parts.next().unwrap_or_default();
    let Some(mut rest) = name.strip_prefix(first) else {
        return false;
    };
    let tail: Vec<&str> = parts.collect();
    let Some((last, middle)) = tail.split_last() else {
        return rest.is_empty();
    };
    for part in middle {
        match rest.find(part) {
            Some(at) => rest = &rest[at + part.len()..],
            None => return false,
        }
    }
    rest.ends_with(last)
}

/// Applies `edits` to `messages` in order. Nothing changes when one fails.
///
/// # Errors
///
/// Returns why an edit cannot apply: an index out of range, or an undo mixed with other edits.
pub fn apply(messages: &mut Vec<Message>, edits: &[Edit]) -> Result<(), String> {
    let mut work = messages.clone();
    for (n, edit) in edits.iter().enumerate() {
        apply_one(&mut work, edit).map_err(|why| format!("edit {}: {why}", n + 1))?;
    }
    *messages = work;
    Ok(())
}

fn apply_one(messages: &mut Vec<Message>, edit: &Edit) -> Result<(), String> {
    let len = messages.len();
    let in_range = |at: usize| {
        if at < len {
            Ok(())
        } else {
            Err(format!("no message {at}: the history has {len}"))
        }
    };
    match edit {
        Edit::Delete { at } => {
            in_range(*at)?;
            messages.remove(*at);
        }
        Edit::Replace { at, message } => {
            in_range(*at)?;
            messages[*at] = message.clone();
        }
        Edit::ReplaceBlock { at, block, content } => {
            in_range(*at)?;
            let (Message::User { content: blocks } | Message::Assistant { content: blocks }) =
                &mut messages[*at];
            let count = blocks.len();
            let slot = blocks
                .get_mut(*block)
                .ok_or_else(|| format!("no block {block}: message {at} has {count}"))?;
            *slot = content.clone();
        }
        Edit::Insert { at, message } => {
            if *at > len {
                return Err(format!("cannot insert at {at}: the history has {len}"));
            }
            messages.insert(*at, message.clone());
        }
        Edit::Inject {
            at,
            tool,
            input,
            result,
            is_error,
        } => {
            if *at > len {
                return Err(format!("cannot inject at {at}: the history has {len}"));
            }
            let id = format!("dev-{}", injected(messages) + 1);
            let call = Message::Assistant {
                content: vec![ContentBlock::ToolUse {
                    id: id.clone(),
                    name: tool.clone(),
                    input: input.clone(),
                    input_error: None,
                }],
            };
            let answer = Message::User {
                content: vec![ContentBlock::ToolResult {
                    tool_use_id: id,
                    content: result.clone(),
                    is_error: *is_error,
                }],
            };
            messages.splice(*at..*at, [call, answer]);
        }
        Edit::Truncate { at } => {
            if *at > len {
                return Err(format!("cannot keep {at}: the history has {len}"));
            }
            messages.truncate(*at);
        }
        Edit::Undo => return Err("undo must be the only edit in its batch".to_owned()),
    }
    Ok(())
}

/// The edits that turn `old` into `new`: what a developer changed in an editor, as the minimal run
/// of replacements, deletions and insertions between the messages both end with and begin with.
#[must_use]
pub fn diff_edits(old: &[Message], new: &[Message]) -> Vec<Edit> {
    let head = old.iter().zip(new).take_while(|(a, b)| a == b).count();
    let tail = old[head..]
        .iter()
        .rev()
        .zip(new[head..].iter().rev())
        .take_while(|(a, b)| a == b)
        .count();
    let old_mid = &old[head..old.len() - tail];
    let new_mid = &new[head..new.len() - tail];
    let shared = old_mid.len().min(new_mid.len());
    let mut edits = Vec::new();
    for k in 0..shared {
        if old_mid[k] != new_mid[k] {
            edits.push(Edit::Replace {
                at: head + k,
                message: new_mid[k].clone(),
            });
        }
    }
    for _ in shared..old_mid.len() {
        edits.push(Edit::Delete { at: head + shared });
    }
    for (j, message) in new_mid[shared..].iter().enumerate() {
        edits.push(Edit::Insert {
            at: head + shared + j,
            message: message.clone(),
        });
    }
    edits
}

/// How many calls with ids from [`Edit::Inject`] the history holds, so a new one gets a fresh id.
fn injected(messages: &[Message]) -> usize {
    messages
        .iter()
        .filter(|message| {
            matches!(message, Message::Assistant { content }
                if content.iter().any(|block| matches!(block,
                    ContentBlock::ToolUse { id, .. } if id.starts_with("dev-"))))
        })
        .count()
}

/// What is wrong with `messages` as a conversation a provider accepts: a tool result with no
/// call before it, or a call whose result comes before it.
#[must_use]
pub fn warnings(messages: &[Message]) -> Vec<String> {
    let mut called: Vec<&str> = Vec::new();
    let mut answered: Vec<&str> = Vec::new();
    let mut out = Vec::new();
    for (at, message) in messages.iter().enumerate() {
        let (Message::User { content } | Message::Assistant { content }) = message;
        for block in content {
            match block {
                ContentBlock::ToolUse { id, .. } => called.push(id),
                ContentBlock::ToolResult { tool_use_id, .. } => {
                    answered.push(tool_use_id);
                    if !called.contains(&tool_use_id.as_str()) {
                        out.push(format!(
                            "message {at} answers call {tool_use_id}, which nothing before it made"
                        ));
                    }
                }
                _ => {}
            }
        }
    }
    // The last message's calls are answered by the run that starts next.
    let last_calls = match messages.last() {
        Some(Message::Assistant { content }) => content
            .iter()
            .filter_map(|block| match block {
                ContentBlock::ToolUse { id, .. } => Some(id.as_str()),
                _ => None,
            })
            .collect(),
        _ => Vec::new(),
    };
    for id in called {
        if !answered.contains(&id) && !last_calls.contains(&id) {
            out.push(format!("call {id} has no result"));
        }
    }
    out
}

/// The entries of `messages`, as [`View::history`] lists them.
#[must_use]
pub fn entries(messages: &[Message]) -> Vec<Entry> {
    messages
        .iter()
        .enumerate()
        .map(|(index, message)| Entry {
            index,
            role: match message {
                Message::User { .. } => "user",
                Message::Assistant { .. } => "assistant",
            }
            .to_owned(),
            bytes: crate::compact::weight(std::slice::from_ref(message)),
            message: message.clone(),
        })
        .collect()
}

/// The text of `message` when it is one block of text or one tool result: what an editor can
/// change without losing structure.
#[must_use]
pub fn text_block(message: &Message) -> Option<&str> {
    let (Message::User { content } | Message::Assistant { content }) = message;
    match content.as_slice() {
        [ContentBlock::Text { text } | ContentBlock::ToolResult { content: text, .. }] => {
            Some(text)
        }
        _ => None,
    }
}

/// `message` with the text of its one text block or tool result replaced (see [`text_block`]);
/// roles, call ids and error flags stay.
#[must_use]
pub fn with_text(message: &Message, new: &str) -> Option<Message> {
    text_block(message)?;
    let mut message = message.clone();
    let (Message::User { content } | Message::Assistant { content }) = &mut message;
    if let [ContentBlock::Text { text } | ContentBlock::ToolResult { content: text, .. }] =
        content.as_mut_slice()
    {
        new.clone_into(text);
    }
    Some(message)
}

/// One line about a message: its first block, cut to `max` characters.
#[must_use]
pub fn one_line(message: &Message, max: usize) -> String {
    let (Message::User { content } | Message::Assistant { content }) = message;
    let first = content
        .first()
        .map_or_else(String::new, |block| match block {
            ContentBlock::Text { text } => text.clone(),
            ContentBlock::Thinking { thinking, .. } => format!("(thinking) {thinking}"),
            ContentBlock::ToolUse { name, input, .. } => format!("→ {name} {input}"),
            ContentBlock::ToolResult {
                content, is_error, ..
            } => format!("{} {content}", if *is_error { "✗" } else { "←" }),
            ContentBlock::Note { source, text, .. } => format!("[{source}] {text}"),
            ContentBlock::Image { media_type, .. } => format!("(image {media_type})"),
            ContentBlock::RedactedThinking { .. } | ContentBlock::Opaque { .. } => {
                "(opaque)".to_owned()
            }
        });
    let flat: String = first.split_whitespace().collect::<Vec<_>>().join(" ");
    let mut shown: String = flat.chars().take(max).collect();
    if flat.chars().count() > max {
        shown.push('…');
    }
    let more = content.len().saturating_sub(1);
    if more > 0 {
        let _ = write!(shown, " (+{more} blocks)");
    }
    shown
}

/// All of `message` as text, a block per paragraph: what a pane shows for a marked message.
#[must_use]
pub fn full_text(message: &Message) -> String {
    let (Message::User { content } | Message::Assistant { content }) = message;
    content
        .iter()
        .map(|block| match block {
            ContentBlock::Text { text } => text.clone(),
            ContentBlock::Thinking { thinking, .. } => format!("(thinking) {thinking}"),
            ContentBlock::ToolUse { name, input, .. } => format!("→ {name} {input}"),
            ContentBlock::ToolResult {
                content, is_error, ..
            } => format!("{} {content}", if *is_error { "✗" } else { "←" }),
            ContentBlock::Note { source, text, .. } => format!("[{source}] {text}"),
            ContentBlock::Image { media_type, .. } => format!("(image {media_type})"),
            ContentBlock::RedactedThinking { .. } | ContentBlock::Opaque { .. } => {
                "(opaque)".to_owned()
            }
        })
        .collect::<Vec<_>>()
        .join("\n\n")
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    fn history() -> Vec<Message> {
        vec![
            Message::user_text("one"),
            Message::Assistant {
                content: vec![ContentBlock::Text { text: "two".into() }],
            },
            Message::user_text("three"),
        ]
    }

    #[test]
    fn globs_match_stars() {
        assert!(glob("bash", "bash"));
        assert!(glob("*", "anything"));
        assert!(glob("mcp_*", "mcp_github_issue"));
        assert!(glob("*_issue", "mcp_github_issue"));
        assert!(glob("mcp_*_issue", "mcp_github_issue"));
        assert!(!glob("bash", "bash2"));
        assert!(!glob("mcp_*", "bash"));
        assert!(!glob("a*b*c", "acb"));
    }

    #[test]
    fn edits_apply_in_order_and_atomically() {
        let mut messages = history();
        apply(
            &mut messages,
            &[
                Edit::Delete { at: 0 },
                Edit::Replace {
                    at: 0,
                    message: Message::user_text("changed"),
                },
            ],
        )
        .unwrap();
        assert_eq!(messages.len(), 2);
        assert_eq!(messages[0], Message::user_text("changed"));

        let before = messages.clone();
        let refused = apply(
            &mut messages,
            &[Edit::Delete { at: 0 }, Edit::Delete { at: 9 }],
        );
        assert!(refused.unwrap_err().starts_with("edit 2: no message 9"));
        assert_eq!(messages, before, "a failed batch changes nothing");
    }

    #[test]
    fn injecting_a_call_adds_a_matched_pair_with_fresh_ids() {
        let mut messages = history();
        for _ in 0..2 {
            apply(
                &mut messages,
                &[Edit::Inject {
                    at: 1,
                    tool: "bash".into(),
                    input: json!({"command": "false"}),
                    result: "exit 1".into(),
                    is_error: true,
                }],
            )
            .unwrap();
        }
        assert_eq!(messages.len(), 7);
        assert_eq!(warnings(&messages), Vec::<String>::new());
        let ids: Vec<_> = messages
            .iter()
            .flat_map(|message| {
                let (Message::User { content } | Message::Assistant { content }) = message;
                content.iter().filter_map(|block| match block {
                    ContentBlock::ToolUse { id, .. } => Some(id.clone()),
                    _ => None,
                })
            })
            .collect();
        assert_eq!(ids, ["dev-2", "dev-1"]);
    }

    #[test]
    fn a_result_without_its_call_is_a_warning() {
        let mut messages = vec![
            Message::user_text("go"),
            Message::Assistant {
                content: vec![ContentBlock::ToolUse {
                    id: "t1".into(),
                    name: "look".into(),
                    input: json!({}),
                    input_error: None,
                }],
            },
            Message::User {
                content: vec![ContentBlock::ToolResult {
                    tool_use_id: "t1".into(),
                    content: "ok".into(),
                    is_error: false,
                }],
            },
        ];
        assert_eq!(warnings(&messages), Vec::<String>::new());
        apply(&mut messages, &[Edit::Delete { at: 1 }]).unwrap();
        assert_eq!(warnings(&messages).len(), 1);
    }

    #[test]
    fn replace_block_and_truncate_check_their_bounds() {
        let mut messages = history();
        apply(
            &mut messages,
            &[Edit::ReplaceBlock {
                at: 2,
                block: 0,
                content: ContentBlock::Text { text: "x".into() },
            }],
        )
        .unwrap();
        assert!(
            apply(
                &mut messages,
                &[Edit::ReplaceBlock {
                    at: 2,
                    block: 3,
                    content: ContentBlock::Text { text: "y".into() },
                }],
            )
            .is_err()
        );
        assert!(apply(&mut messages, &[Edit::Truncate { at: 4 }]).is_err());
        apply(&mut messages, &[Edit::Truncate { at: 1 }]).unwrap();
        assert_eq!(messages.len(), 1);
    }

    #[test]
    fn overrides_match_by_name_and_input_and_once_is_used_up() {
        let dev = Dev::default();
        dev.enable();
        dev.add_override(Override {
            tool: "bash".into(),
            input_contains: Some("cargo".into()),
            result: "error[E0432]".into(),
            is_error: true,
            once: true,
        });
        assert_eq!(dev.fake("bash", &json!({"command": "ls"})), None);
        assert_eq!(dev.fake("read", &json!({"command": "cargo"})), None);
        assert_eq!(
            dev.fake("bash", &json!({"command": "cargo test"})),
            Some(("error[E0432]".to_owned(), true))
        );
        assert_eq!(dev.fake("bash", &json!({"command": "cargo test"})), None);
    }

    #[test]
    fn a_disabled_handle_fakes_nothing() {
        let dev = Dev::default();
        dev.add_override(Override {
            tool: "*".into(),
            input_contains: None,
            result: "x".into(),
            is_error: false,
            once: false,
        });
        assert_eq!(dev.fake("bash", &json!({})), None);
    }

    #[test]
    fn a_stale_revision_is_refused() {
        let dev = Dev::default();
        dev.check_rev(Some(0)).unwrap();
        dev.check_rev(None).unwrap();
        dev.bump();
        assert!(dev.check_rev(Some(0)).unwrap_err().contains("moved"));
    }

    #[test]
    fn diffing_two_histories_gives_edits_that_turn_one_into_the_other() {
        let m = Message::user_text;
        let cases: Vec<(Vec<Message>, Vec<Message>)> = vec![
            (vec![m("a"), m("b"), m("c")], vec![m("a"), m("b"), m("c")]),
            (vec![m("a"), m("b"), m("c")], vec![m("a"), m("B"), m("c")]),
            (vec![m("a"), m("b"), m("c")], vec![m("a"), m("c")]),
            (vec![m("a"), m("b"), m("c")], vec![m("a")]),
            (vec![m("a")], vec![m("a"), m("b"), m("c")]),
            (vec![m("a"), m("b"), m("c")], vec![m("x"), m("y")]),
            (vec![m("a"), m("b")], vec![m("x"), m("a"), m("b"), m("z")]),
            (vec![], vec![m("a")]),
            (vec![m("a")], vec![]),
        ];
        for (old, new) in cases {
            let edits = diff_edits(&old, &new);
            let mut got = old.clone();
            apply(&mut got, &edits).unwrap();
            assert_eq!(got, new, "from {old:?} by {edits:?}");
        }
        assert_eq!(diff_edits(&[m("a")], &[m("a")]), Vec::<Edit>::new());
    }

    #[test]
    fn one_text_block_can_be_edited_and_other_messages_cannot() {
        let result = Message::User {
            content: vec![ContentBlock::ToolResult {
                tool_use_id: "t1".into(),
                content: "ok".into(),
                is_error: true,
            }],
        };
        assert_eq!(text_block(&result), Some("ok"));
        let changed = with_text(&result, "broken").unwrap();
        assert_eq!(text_block(&changed), Some("broken"));
        assert!(matches!(
            changed,
            Message::User { ref content } if matches!(content.as_slice(),
                [ContentBlock::ToolResult { tool_use_id, is_error: true, .. }] if tool_use_id == "t1")
        ));
        let two = Message::Assistant {
            content: vec![
                ContentBlock::Text { text: "a".into() },
                ContentBlock::Text { text: "b".into() },
            ],
        };
        assert_eq!(text_block(&two), None);
        assert_eq!(with_text(&two, "x"), None);
    }

    #[test]
    fn a_message_is_one_short_line() {
        let long = Message::user_text("a  b\nc ".repeat(60));
        let shown = one_line(&long, 100);
        assert!(!shown.contains('\n'));
        assert!(shown.chars().count() <= 101, "{shown}");
        assert!(shown.ends_with('…'));
    }

    #[test]
    fn every_command_reply_and_event_survives_json() {
        let cmds = vec![
            DevCmd::Snapshot,
            DevCmd::Edit {
                rev: Some(2),
                edits: vec![Edit::Delete { at: 1 }, Edit::Undo],
            },
            DevCmd::Break(Breakpoint::BeforeTool { glob: "b*".into() }),
            DevCmd::ClearBreaks,
            DevCmd::Override(Override {
                tool: "bash".into(),
                input_contains: None,
                result: "x".into(),
                is_error: true,
                once: false,
            }),
            DevCmd::ClearOverrides,
            DevCmd::Resume(Resume {
                step: true,
                result: Some("r".into()),
                is_error: false,
            }),
            DevCmd::Replay,
        ];
        for cmd in cmds {
            let text = serde_json::to_string(&cmd).unwrap();
            assert_eq!(
                serde_json::from_str::<DevCmd>(&text).unwrap(),
                cmd,
                "{text}"
            );
        }
        let replies = vec![
            DevReply::View(Box::default()),
            DevReply::Applied {
                rev: 3,
                warnings: vec!["w".into()],
            },
            DevReply::Queued,
            DevReply::Done,
            DevReply::Error {
                message: "no".into(),
            },
        ];
        for reply in replies {
            let text = serde_json::to_string(&reply).unwrap();
            assert_eq!(
                serde_json::from_str::<DevReply>(&text).unwrap(),
                reply,
                "{text}"
            );
        }
        let events = vec![
            DevEvent::Paused(PausePoint::Request { round: 1 }),
            DevEvent::Paused(PausePoint::BeforeTool {
                call: "c".into(),
                tool: "t".into(),
                input: json!({}),
            }),
            DevEvent::Resumed,
            DevEvent::Rewritten {
                rev: 1,
                warnings: vec![],
            },
            DevEvent::Refused {
                why: "stale".into(),
            },
        ];
        for event in events {
            let text = serde_json::to_string(&event).unwrap();
            assert_eq!(
                serde_json::from_str::<DevEvent>(&text).unwrap(),
                event,
                "{text}"
            );
        }
    }

    #[test]
    fn decisions_are_kept_for_the_view_only_while_steering_is_on() {
        let dev = Dev::default();
        let event = crate::DecisionEvent {
            call: "c".to_owned(),
            answer: "deny",
            via: "mode",
            detail: "read-only".to_owned(),
            reason: "this session is read-only".to_owned(),
        };
        dev.note_decision(&event);
        assert_eq!(dev.view().decisions.len(), 0);
        dev.enable();
        dev.note_decision(&event);
        assert_eq!(dev.view().decisions, ["c: deny via mode (read-only)"]);
    }

    #[test]
    fn the_diff_shows_only_the_tail_that_changed() {
        let view = View {
            request: vec![
                Message::user_text("a"),
                Message::user_text("b2"),
                Message::user_text("c"),
            ],
            previous: Some(vec![Message::user_text("a"), Message::user_text("b")]),
            ..View::default()
        };
        let diff = view.diff().unwrap();
        assert_eq!(diff.common, 1);
        assert_eq!(diff.removed, [Message::user_text("b")]);
        assert_eq!(diff.added.len(), 2);
    }
}
