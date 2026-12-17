//! The tool contract and the shared state tools run with.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::SystemTime;

use futures_util::future::BoxFuture;
use prometheus_ai::{ContentBlock, ToolSpec};
use prometheus_policy::{Access, Policy};
use serde_json::Value;
use tokio::sync::{Notify, mpsc, watch};
use tokio_util::sync::CancellationToken;

use crate::Event;
use crate::inbox::Inbox;

/// What a session can be told while a turn runs, and that turn reads where it uses it.
///
/// Every field here is read at a boundary rather than held: the style when a request is built,
/// the compaction limit when a reply ends, the shell-edit rule when a call is checked, and the
/// skills when the `skill` tool is asked or its description built. So the operator's change lands
/// on the next request or call, in the run in progress and in every subagent, without a rebuild.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Live {
    /// The response style's text, appended after the system prompt's sections; `None` for none.
    pub style: Option<String>,
    /// The style's reminder, as the note that keeps it present reads; `None` for none. Written
    /// with `style`, so the two always describe the same choice.
    pub style_reminder: Option<String>,
    /// The prompt size at which the conversation is compacted; `None` never compacts.
    pub compact_at: Option<u64>,
    /// Whether in-place edits through the shell (`sed -i`) are allowed.
    pub shell_edits: bool,
    /// The share of `compact_at`, in percent, at which old tool results are cleared before the
    /// whole conversation is summarized; 0 never clears them.
    pub micro_percent: u8,
    /// How many of the latest replies keep their tool results when old ones are cleared.
    pub micro_keep: usize,
    /// Which tool-output tidying is on (JSON minification, whitespace normalisation).
    pub tidy: crate::tidy::Settings,
    /// The output limit sent for a request that would otherwise carry none; `None` sends none.
    pub output_budget: Option<u32>,
    /// The model's context window in tokens, which the output budget is kept within; `None` when
    /// it is not known.
    pub context_window: Option<u64>,
}

/// The live settings of a session, shared by its context, its agents and their tools.
pub type LiveSettings = Arc<Mutex<Live>>;

/// A tool the model can call.
pub trait Tool: Send + Sync {
    /// The name, description and argument schema shown to the model.
    fn spec(&self) -> ToolSpec;

    /// Whether this call only reads. Consecutive read-only calls run in parallel; any other call
    /// runs alone, in order.
    fn is_read_only(&self, input: &Value) -> bool;

    /// Whether this call should run alone, after the calls before it in the same reply have
    /// finished, though it only reads. For a call that is about what those calls found, such as a
    /// second opinion on the work so far: run beside them it would not see their results. It
    /// stays read-only for everything else (plan mode, the loop guard). Default: `false`.
    fn waits_for_siblings(&self, _input: &Value) -> bool {
        false
    }

    /// Whether this call reads every file beneath the paths it names: `grep` of a tree,
    /// `repo_map` of one. Such a call is the one the guard stops when the tree holds a
    /// credential, since it would read it without naming it. Default: `false`, because a call
    /// that names a file or lists a directory reads no content it did not ask for.
    fn sweeps(&self, _input: &Value) -> bool {
        false
    }

    /// What this call would touch, for the permission check. An error is returned to the model
    /// as the call's result, without running it.
    ///
    /// # Errors
    ///
    /// Returns a message the model can act on when the arguments are unusable.
    fn access(&self, input: &Value, context: &Context) -> Result<Access, String>;

    /// A one-line description of the call for activity displays, such as the path or command.
    fn summary(&self, input: &Value) -> String;

    /// Whether output over the size limit is saved to a file, with a preview returned. Tools that
    /// bound their own output, such as `read`, return `false`.
    fn saves_large_output(&self) -> bool {
        true
    }

    /// How far this tool's output may be tidied before the model reads it. Default: not at all,
    /// since most output is text the model copies from and must stay byte-exact. `input` is the
    /// call's arguments, for a tool whose modes differ. See
    /// [`crate::tidy`].
    fn tidy(&self, _input: &Value) -> crate::tidy::Tidy {
        crate::tidy::Tidy::None
    }

    /// Runs the call. Only called after [`Tool::access`] and the permission check succeeded.
    fn run<'a>(&'a self, input: Value, context: &'a Context) -> BoxFuture<'a, Outcome>;
}

/// A call that needs the user's approval.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Approval {
    /// The tool name.
    pub tool: String,
    /// What the call does, from [`Tool::summary`].
    pub summary: String,
    /// Why approval is needed.
    pub reason: String,
    /// The rule that would allow calls like this one for the rest of the session, when there
    /// is a clear one.
    pub rule: Option<prometheus_policy::Rule>,
    /// The call's arguments, so the one asked can see exactly what would run: the whole
    /// command, the lines an edit changes.
    pub input: Value,
}

/// The tool name of a request the harness makes of the operator itself.
///
/// Such as to let the sandboxed shell connect to a Unix socket: it widens what the sandbox
/// allows, so a person answers it, whatever the permission mode and whatever rules were saved.
pub const SANDBOX_REQUEST: &str = "sandbox";

/// The tool name of a call that runs as root with the operator's password.
///
/// A person answers it every time, whatever the permission mode and whatever rules were saved.
pub const SUDO_REQUEST: &str = "sudo";

impl Approval {
    /// Whether only a person may answer: no mode, such as bypass, and no saved rule answers it.
    #[must_use]
    pub fn needs_a_person(&self) -> bool {
        self.tool == SANDBOX_REQUEST || self.tool == SUDO_REQUEST
    }

    /// Whether the command allowlist made this ask: the command is not on the operator's list.
    /// Bypass does not answer such an ask by itself; something has to judge the command first.
    #[must_use]
    pub fn off_the_allowlist(&self) -> bool {
        self.reason.starts_with(prometheus_policy::ALLOWLIST_REASON)
    }
}

/// A message the operator sent while the agent worked, by the number the front end gave it.
pub type Steer = (u64, Vec<ContentBlock>);

/// The user's answer to an [`Approval`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Verdict {
    /// Run the call.
    Allow,
    /// Do not run it. The reason, when the user gave one, is passed to the model.
    Deny(Option<String>),
    /// Nobody could be asked, for example in print mode without a terminal; the text says why.
    Unanswered(String),
}

/// One question the agent asks the user, with the answers it offers. The user may also answer
/// in their own words.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Question {
    /// The question, whole.
    pub question: String,
    /// A few words naming it, for a title; empty when the agent gave none.
    pub header: String,
    /// The answers offered.
    pub options: Vec<Choice>,
    /// Whether several may be chosen.
    pub multi_select: bool,
}

/// One answer a [`Question`] offers.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Choice {
    /// The answer, in a few words.
    pub label: String,
    /// What choosing it means; empty when there is nothing to add.
    pub description: String,
}

/// The user's answer to one [`Question`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Answer {
    /// The labels of the answers chosen.
    Chose(Vec<String>),
    /// An answer in the user's own words.
    Wrote(String),
}

/// The user's answers to some [`Question`]s, in their order, or why there are none.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Answers {
    /// One answer per question.
    Given(Vec<Answer>),
    /// The user put the questions aside.
    Dismissed,
    /// Nobody could be asked; the text says why.
    Unanswered(String),
}

/// Asks the user to approve calls the permission rules flag, and the agent's questions.
pub trait Approver: Send + Sync {
    /// Asks about one call.
    fn approve<'a>(&'a self, approval: &'a Approval) -> BoxFuture<'a, Verdict>;

    /// Whether [`ask`](Self::ask) reaches someone, so the agent is offered questions at all.
    fn can_ask(&self) -> bool {
        false
    }

    /// Asks the operator for a secret, such as a password: typed hidden, never shown again, and
    /// never part of the conversation. `None` when nobody can be asked or the operator declined.
    /// By default nobody can be asked.
    fn secret<'a>(&'a self, prompt: &'a str) -> BoxFuture<'a, Option<String>> {
        let _ = prompt;
        Box::pin(async { None })
    }

    /// Asks the user `questions`. Only an interactive front end can: by default nobody can be
    /// asked, which the agent hears and goes on from.
    fn ask<'a>(&'a self, questions: &'a [Question]) -> BoxFuture<'a, Answers> {
        let _ = questions;
        Box::pin(async { Answers::Unanswered("nobody can be asked here".to_owned()) })
    }
}

/// The result of one tool call, as the model sees it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Outcome {
    /// The text returned to the model.
    pub content: String,
    /// Whether the call failed.
    pub is_error: bool,
    /// Images the call returns, such as a screenshot `read` opened: they go to the model after
    /// the results of its reply's calls, as image blocks.
    pub images: Vec<ContentBlock>,
    /// The exit code of a command that ran to one. Apart from `is_error`, which says whether the
    /// model should treat the call as having failed: a `grep` that found nothing exits 1 and is
    /// no failure, yet a goal's check on that exit code must still see the 1.
    pub exit: Option<i32>,
}

impl Outcome {
    /// A successful result.
    #[must_use]
    pub fn ok(content: impl Into<String>) -> Self {
        Self {
            content: content.into(),
            is_error: false,
            images: Vec::new(),
            exit: None,
        }
    }

    /// A failed result. Say what went wrong and how to fix it.
    #[must_use]
    pub fn error(content: impl Into<String>) -> Self {
        Self {
            content: content.into(),
            is_error: true,
            images: Vec::new(),
            exit: None,
        }
    }

    /// The result with the exit code of the command it reports.
    #[must_use]
    pub const fn with_exit(mut self, code: i32) -> Self {
        self.exit = Some(code);
        self
    }

    /// The result with `image` returned as well.
    #[must_use]
    pub fn with_image(mut self, image: ContentBlock) -> Self {
        self.images.push(image);
        self
    }
}

/// What the harness knows about a file the model has read.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FileStamp {
    /// Modification time when it was read.
    pub modified: Option<SystemTime>,
    /// Content hash when it was read.
    pub hash: [u8; 32],
    /// Its text when it was read, kept only while it is small enough to compare against (see
    /// [`READ_TEXT_KEPT`]); `None` for a binary file or one too large.
    pub text: Option<String>,
}

/// The most bytes of a file whose text is kept after it was read.
///
/// An edit to a file that changed elsewhere compares the part it changes with what was read, and
/// past this only the hash is kept, so any change to the file means reading it again. A source
/// file is far under it.
pub const READ_TEXT_KEPT: usize = 1024 * 1024;

/// Whether `bytes` are worth keeping as text for a later comparison: text at all, and no larger
/// than [`READ_TEXT_KEPT`].
///
/// Pass the bytes owned (`Cow::Owned`, or a `String`'s `into_bytes`) when the caller is done with
/// them: they become the text without a copy. Borrowed bytes are copied once, and only when they
/// are valid text worth keeping.
#[must_use]
pub fn keep_text(bytes: std::borrow::Cow<'_, [u8]>) -> Option<String> {
    if bytes.len() > READ_TEXT_KEPT || bytes.iter().take(8192).any(|&byte| byte == 0) {
        return None;
    }
    match bytes {
        std::borrow::Cow::Borrowed(bytes) => std::str::from_utf8(bytes).ok().map(str::to_owned),
        std::borrow::Cow::Owned(bytes) => String::from_utf8(bytes).ok(),
    }
}

/// Who a tool may ask in the middle of a call: the same approver the agent asks, for the one tool
/// that has to (`bash`, when the sandbox refuses a socket). Other tools have nothing to ask for.
#[derive(Clone, Default)]
pub struct Asker(Option<Arc<dyn Approver>>);

impl std::fmt::Debug for Asker {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(if self.0.is_some() {
            "Asker(…)"
        } else {
            "Asker(nobody)"
        })
    }
}

impl Asker {
    /// An asker that reaches `approver`.
    #[must_use]
    pub fn new(approver: Arc<dyn Approver>) -> Self {
        Self(Some(approver))
    }

    /// Asks `approval` of whoever the agent asks; with nobody to ask, the answer is that nobody
    /// could be asked.
    pub async fn ask(&self, approval: &Approval) -> Verdict {
        match &self.0 {
            Some(approver) => approver.approve(approval).await,
            None => Verdict::Unanswered("nobody can be asked here".to_owned()),
        }
    }

    /// Whether [`questions`](Self::questions) reaches someone: only the interactive front end can
    /// be asked, so a tool that would otherwise wait on an answer decides without one.
    #[must_use]
    pub fn can_ask(&self) -> bool {
        self.0.as_ref().is_some_and(|approver| approver.can_ask())
    }

    /// Asks whoever the agent asks for a secret, such as a password. The answer is for the tool
    /// alone: it is not put in the conversation, the session or any log. `None` when nobody
    /// could be asked or they declined.
    pub async fn secret(&self, prompt: &str) -> Option<String> {
        match &self.0 {
            Some(approver) if approver.can_ask() => approver.secret(prompt).await,
            _ => None,
        }
    }

    /// Puts `questions` to whoever the agent asks; with nobody to ask, the answer says so.
    pub async fn questions(&self, questions: &[Question]) -> Answers {
        match &self.0 {
            Some(approver) if approver.can_ask() => approver.ask(questions).await,
            _ => Answers::Unanswered("nobody can be asked here".to_owned()),
        }
    }
}

/// The calls running now that the operator can move to the background, oldest first.
///
/// One `Notify` for all of them would move every call at once, so each call that can be moved
/// registers a [`DetachWatch`] of its own, under its call.
#[derive(Debug, Default)]
pub struct Detaches {
    waiting: Mutex<Vec<Waiting>>,
    next: std::sync::atomic::AtomicU64,
}

#[derive(Debug)]
struct Waiting {
    id: u64,
    call: String,
    asked: Arc<Notify>,
}

impl Detaches {
    /// A call that can be moved to the background says so by holding this while it runs; it
    /// leaves the list when dropped.
    #[must_use]
    pub fn watch(self: &Arc<Self>, call: &str) -> DetachWatch {
        let id = self.next.fetch_add(1, Ordering::Relaxed);
        let asked = Arc::new(Notify::new());
        self.waiting
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .push(Waiting {
                id,
                call: call.to_owned(),
                asked: Arc::clone(&asked),
            });
        DetachWatch {
            owner: Arc::clone(self),
            id,
            asked,
        }
    }

    /// Asks the call that has been watching longest to move, and says which it was.
    pub fn detach_oldest(&self) -> Option<String> {
        let oldest = self
            .waiting
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .first()
            .map(|entry| (Arc::clone(&entry.asked), entry.call.clone()));
        let (asked, call) = oldest?;
        asked.notify_one();
        Some(call)
    }

    /// Asks `call` to move, when it is watching.
    pub fn detach_call(&self, call: &str) -> bool {
        let waiting = self.waiting.lock().unwrap_or_else(PoisonError::into_inner);
        waiting
            .iter()
            .find(|entry| entry.call == call)
            .map(|entry| entry.asked.notify_one())
            .is_some()
    }

    /// How many calls could be moved now.
    #[must_use]
    pub fn len(&self) -> usize {
        self.waiting
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .len()
    }

    /// Whether no call could be moved now.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// One call's place in [`Detaches`]: it resolves when the operator asks this call to move.
#[derive(Debug)]
pub struct DetachWatch {
    owner: Arc<Detaches>,
    id: u64,
    asked: Arc<Notify>,
}

impl DetachWatch {
    /// Resolves when this call, and no other, is asked to move to the background. A request made
    /// just before the wait began is kept, so it is not lost to the race.
    pub async fn requested(&self) {
        self.asked.notified().await;
    }
}

impl Drop for DetachWatch {
    fn drop(&mut self) {
        self.owner
            .waiting
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .retain(|entry| entry.id != self.id);
    }
}

/// The session state every tool call can use.
#[derive(Debug, Clone)]
pub struct Context {
    /// Permission rules; also holds the resolved workspace root.
    pub policy: Arc<Policy>,
    /// Where tools save output too large to return, readable by the `read` tool.
    pub output_dir: PathBuf,
    /// Files read in this session, by resolved path, so edits can check for staleness.
    pub reads: Arc<Mutex<HashMap<PathBuf, FileStamp>>>,
    /// Cancelled when the user aborts the turn; long-running tools should stop.
    pub cancel: CancellationToken,
    /// Whether a reply that loops on the same words is cut off; a subagent has its parent's.
    pub repetition_guard: bool,
    /// Set while the workspace must stay unchanged, as in plan mode: the sandboxed shell cannot
    /// write it, and an unsandboxed shell does not run.
    pub locked: Arc<AtomicBool>,
    /// What the operator typed while the agent was working, to be read at the next boundary
    /// between tool rounds.
    pub steers: Arc<Mutex<Vec<Steer>>>,
    /// Bumped by every steer, so a long tool wait can end and let the agent reach the boundary.
    /// The retained version means a steer between subscribing and waiting cannot be missed.
    pub steered: Arc<watch::Sender<u64>>,
    /// Late news for this agent: reports hooks promised, and what background work posts when
    /// it finishes. Read at every boundary between rounds.
    pub inbox: Inbox,
    /// The inbox of the agent that started this one, `None` for the main agent: where a subagent
    /// writes to it.
    pub parent: Option<Inbox>,
    /// A compaction the operator asked for while the agent worked, with what the summary should
    /// keep: it happens at the next boundary between rounds, or before the next prompt.
    pub compaction: Arc<Mutex<Option<String>>>,
    /// The call being run, in the context a tool gets: a subagent tags its events with it.
    pub call: Option<String>,
    /// Where a tool that runs an agent of its own sends that agent's events, tagged with
    /// [`Context::call`]; the caller reports them as [`crate::Event::Subagent`].
    pub nested: Option<mpsc::UnboundedSender<(String, Event)>>,
    /// The calls that can be moved to the background (Ctrl+B): a long command or a subagent
    /// stops holding the turn and keeps going as a job. Each registers under its call.
    pub detach: Arc<Detaches>,
    /// How many agents are above this one: `0` for the main agent, `1` for its subagents.
    pub depth: u8,
    /// Who `bash` may ask when the sandbox refuses a socket; set by the agent that owns this
    /// context.
    pub asker: Asker,
    /// What the operator can change while a turn runs, read where it is used: the style, the
    /// compaction limit, and whether the shell may edit files in place.
    pub live: LiveSettings,
    /// A developer's hand on the session: edits, breakpoints, made-up results. Off until a front
    /// end enables it; a subagent has its own, off.
    pub dev: crate::dev::Dev,
    /// The session's guard against credentials reaching the model: the door a call that would
    /// reach one is stopped at, and the mask on what a result carries. Shared with every
    /// subagent, so the session has one answer. A context made by hand starts unlocked: no call
    /// stopped, every result still masked.
    pub guard: crate::secrets::Guard,
}

impl Context {
    /// A context for `policy`, saving large output under `output_dir`.
    #[must_use]
    pub fn new(policy: Policy, output_dir: PathBuf) -> Self {
        Self {
            policy: Arc::new(policy),
            output_dir,
            repetition_guard: false,
            reads: Arc::new(Mutex::new(HashMap::new())),
            cancel: CancellationToken::new(),
            locked: Arc::new(AtomicBool::new(false)),
            steers: Arc::new(Mutex::new(Vec::new())),
            steered: Arc::new(watch::channel(0).0),
            inbox: Inbox::default(),
            parent: None,
            compaction: Arc::default(),
            call: None,
            nested: None,
            detach: Arc::default(),
            depth: 0,
            asker: Asker::default(),
            live: LiveSettings::default(),
            dev: crate::dev::Dev::default(),
            guard: crate::secrets::Guard::unlocked(),
        }
    }

    /// A context of its own for a subagent: the same permissions and output directory, with its
    /// own reads, steers, inbox and compaction, its cancel token under `cancel`. `read_only`
    /// limits it to reading, with the workspace locked.
    /// This context with `rules` held on top of the session's constraints, for it alone: what a
    /// subagent's agent type forbids it. Constraints only tighten.
    #[must_use]
    pub fn restricted(mut self, rules: Vec<prometheus_policy::ConstraintRule>) -> Self {
        self.policy = Arc::new(self.policy.restricted(rules));
        self
    }

    #[must_use]
    pub fn for_subagent(&self, cancel: CancellationToken, read_only: bool) -> Self {
        Self {
            policy: if read_only {
                Arc::new(self.policy.read_only())
            } else {
                Arc::clone(&self.policy)
            },
            output_dir: self.output_dir.clone(),
            repetition_guard: self.repetition_guard,
            reads: Arc::default(),
            cancel,
            locked: if read_only {
                Arc::new(AtomicBool::new(true))
            } else {
                Arc::clone(&self.locked)
            },
            steers: Arc::default(),
            steered: Arc::new(watch::channel(0).0),
            inbox: Inbox::default(),
            parent: Some(self.inbox.clone()),
            compaction: Arc::default(),
            call: None,
            nested: None,
            detach: Arc::default(),
            depth: self.depth.saturating_add(1),
            // Its own agent sets it, with the approver that says which subagent is asking.
            asker: Asker::default(),
            // The operator's changes reach subagents too: they run in the same session.
            live: Arc::clone(&self.live),
            dev: crate::dev::Dev::default(),
            // So does the guard: a subagent reads and is masked exactly as its parent is.
            guard: self.guard.clone(),
        }
    }

    /// This context for work in `workspace` instead: the same permissions and everything else, with
    /// paths, the shell and the file tools rooted there. For a subagent in a checkout of its own.
    ///
    /// # Errors
    ///
    /// Returns an error when `workspace` cannot be resolved.
    pub fn rooted_at(&self, workspace: &Path) -> std::io::Result<Self> {
        Ok(Self {
            policy: Arc::new(self.policy.rooted_at(workspace)?),
            ..self.clone()
        })
    }

    /// Moves one running call to the background, as the operator asked: the one that has been
    /// running longest, since that is the one a person is waiting on while the others come and
    /// go. Returns its call, or `None` when nothing running can be moved.
    #[must_use]
    pub fn detach_running(&self) -> Option<String> {
        self.detach.detach_oldest()
    }

    /// A message the operator sent while the agent works, numbered `id` by the front end, to
    /// reach it at the next boundary: never in the middle of a reply, which cannot be amended.
    /// Long waits listen for the bump so they can return and let the turn reach that boundary.
    pub fn steer(&self, id: u64, content: Vec<ContentBlock>) {
        self.steers
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .push((id, content));
        self.steered.send_modify(|version| *version += 1);
    }

    /// Takes whatever was steered since the last look.
    pub fn take_steers(&self) -> Vec<Steer> {
        std::mem::take(&mut *self.steers.lock().unwrap_or_else(PoisonError::into_inner))
    }

    /// Whether anything steered is still waiting for a boundary.
    pub fn has_steers(&self) -> bool {
        !self
            .steers
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .is_empty()
    }

    /// Takes back the steers numbered `ids` that have not reached the model yet; returns each
    /// number with the words it carried, so the prompt can hold them again. One already
    /// delivered stays delivered.
    pub fn unsteer(&self, ids: &[u64]) -> Vec<(u64, String)> {
        let mut steers = self.steers.lock().unwrap_or_else(PoisonError::into_inner);
        // What was steered, by number, as text: the operator's own words go back with it.
        let taken: Vec<(u64, String)> = steers
            .iter()
            .filter(|(id, _)| ids.contains(id))
            .map(|(id, content)| (*id, crate::steered_text(content)))
            .collect();
        steers.retain(|(id, _)| !ids.contains(id));
        taken
    }

    /// Asks for a compaction at the next boundary, keeping `focus` in the summary. Asking again
    /// before it happens replaces the focus.
    pub fn request_compaction(&self, focus: &str) {
        *self
            .compaction
            .lock()
            .unwrap_or_else(PoisonError::into_inner) = Some(focus.to_owned());
    }

    /// Takes a compaction asked for since the last look, with its focus (empty for none).
    pub fn take_compaction(&self) -> Option<String> {
        self.compaction
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .take()
    }

    /// Whether the workspace must stay unchanged right now.
    #[must_use]
    pub fn is_locked(&self) -> bool {
        self.locked.load(Ordering::SeqCst)
    }

    /// The workspace root.
    #[must_use]
    pub fn workspace(&self) -> &Path {
        self.policy.workspace()
    }

    /// Resolves a path argument against the workspace.
    #[must_use]
    pub fn resolve(&self, path: &str) -> PathBuf {
        prometheus_policy::resolve(self.workspace(), Path::new(path))
    }

    /// Records that `path` was read with this stamp.
    pub fn record_read(&self, path: PathBuf, stamp: FileStamp) {
        self.reads
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .insert(path, stamp);
    }

    /// The stamp recorded when `path` was last read, if it was.
    #[must_use]
    pub fn read_stamp(&self, path: &Path) -> Option<FileStamp> {
        self.reads
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .get(path)
            .cloned()
    }

    /// The content hash recorded when `path` was last read, if it was: what a freshness check
    /// compares first, without copying the text a stamp may carry (up to [`READ_TEXT_KEPT`]).
    #[must_use]
    pub fn read_hash(&self, path: &Path) -> Option<[u8; 32]> {
        self.reads
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .get(path)
            .map(|stamp| stamp.hash)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Answering(bool);

    impl Approver for Answering {
        fn approve<'a>(&'a self, _approval: &'a Approval) -> BoxFuture<'a, Verdict> {
            Box::pin(async { Verdict::Allow })
        }

        fn can_ask(&self) -> bool {
            self.0
        }

        fn ask<'a>(&'a self, questions: &'a [Question]) -> BoxFuture<'a, Answers> {
            let count = questions.len();
            Box::pin(async move { Answers::Given(vec![Answer::Wrote("yes".to_owned()); count]) })
        }
    }

    fn question() -> Question {
        Question {
            question: "Go on?".to_owned(),
            header: String::new(),
            options: Vec::new(),
            multi_select: false,
        }
    }

    #[tokio::test]
    async fn nobody_to_ask_is_an_answer_that_says_so() {
        for asker in [Asker::default(), Asker::new(Arc::new(Answering(false)))] {
            assert!(!asker.can_ask());
            assert!(matches!(
                asker.questions(&[question()]).await,
                Answers::Unanswered(_)
            ));
        }
    }

    #[tokio::test]
    async fn an_approver_that_can_ask_is_asked() {
        let asker = Asker::new(Arc::new(Answering(true)));
        assert!(asker.can_ask());
        assert_eq!(
            asker.questions(&[question(), question()]).await,
            Answers::Given(vec![Answer::Wrote("yes".to_owned()); 2])
        );
    }

    #[tokio::test]
    async fn steering_through_a_context_clone_wakes_the_originals_subscribers() {
        let dir = tempfile::tempdir().expect("directory");
        let policy =
            Policy::new(prometheus_policy::Mode::WorkspaceWrite, dir.path(), true).expect("policy");
        let context = Context::new(policy, dir.path().to_owned());
        let during = context.clone();
        let mut steered = context.steered.subscribe();

        during.steer(7, Vec::new());

        tokio::time::timeout(std::time::Duration::from_secs(1), steered.changed())
            .await
            .expect("the steer wakes a long wait")
            .expect("the context keeps the signal open");
        assert!(context.has_steers());
        assert_eq!(context.take_steers()[0].0, 7);
    }

    #[tokio::test]
    async fn one_request_moves_the_oldest_call_and_no_other() {
        let detaches = Arc::new(Detaches::default());
        let first = detaches.watch("a");
        let second = detaches.watch("b");
        assert_eq!(detaches.len(), 2);

        assert_eq!(detaches.detach_oldest().as_deref(), Some("a"));
        tokio::time::timeout(std::time::Duration::from_secs(1), first.requested())
            .await
            .expect("the oldest call is asked to move");
        assert!(
            tokio::time::timeout(std::time::Duration::from_millis(50), second.requested())
                .await
                .is_err(),
            "the other call is left where it is"
        );
    }

    #[tokio::test]
    async fn a_call_that_ends_leaves_the_list_and_the_next_is_the_oldest() {
        let detaches = Arc::new(Detaches::default());
        let first = detaches.watch("a");
        let _second = detaches.watch("b");
        drop(first);
        assert_eq!(detaches.len(), 1);
        assert_eq!(detaches.detach_oldest().as_deref(), Some("b"));
    }

    #[tokio::test]
    async fn a_request_made_just_before_the_wait_is_not_lost() {
        let detaches = Arc::new(Detaches::default());
        let watch = detaches.watch("a");
        assert!(detaches.detach_call("a"));
        tokio::time::timeout(std::time::Duration::from_secs(1), watch.requested())
            .await
            .expect("the request was kept");
        assert!(!detaches.detach_call("nobody"), "an unknown call is no one");
    }

    #[test]
    fn with_nothing_to_move_there_is_nothing_to_say() {
        let detaches = Detaches::default();
        assert!(detaches.is_empty());
        assert_eq!(detaches.detach_oldest(), None);
    }
}
