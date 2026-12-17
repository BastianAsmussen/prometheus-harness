//! The Prometheus agent loop.
//!
//! [`Agent::run`] sends the conversation to the model, runs the tools it calls, and repeats until
//! the model answers without calling tools. Along the way it reports [`Event`]s, which every front
//! end (print mode, the TUI, JSON output) and every observer consumes.
//!
//! - **Scheduling.** Consecutive read-only calls run in parallel; any other call runs alone, in
//!   order. Results always return in the order the model made the calls.
//! - **Failures are results.** An unknown tool, unusable arguments, a permission denial, the
//!   user's refusal, a timeout and a cancellation each come back to the model as a distinct error
//!   result that says what happened and what to do instead.
//! - **Large output** is saved to a file; the model gets a preview, the size, and the path.
//! - **Unfinished replies.** When a reply is cut short (output limit, refusal, content filter),
//!   its tool calls are not run: their arguments may be incomplete.

mod advisor;
mod cachewatch;
mod claims;
mod code;
mod compact;
pub mod danger;
pub mod deliberation;
pub mod dev;
pub mod evidence;
pub mod flow;
/// The types of a goal that loops until its check proves it.
pub mod goal;
mod inbox;
mod mind;
mod nearest;
mod pathnotes;
mod prompt;
mod reminder;
mod repetition;
/// What keeps credentials away from the model: the places they live, and their shapes.
pub mod secrets;
mod stale;
mod stream;
use prometheus_ai::now_ms;
use stream::Done;
mod task;
mod tidy;
mod time;
pub mod tips;
mod tool;
pub mod untrusted;
pub mod watch;
pub mod worktree;

use std::collections::HashMap;
use std::fmt::Write as _;
use std::path::PathBuf;
use std::sync::{Arc, PoisonError};
use std::time::{Duration, Instant};

use futures_util::future::BoxFuture;
use prometheus_ai::{
    ContentBlock, Error, Message, Model, Request, StopReason, StreamEvent, ToolCall, ToolSpec,
    Usage,
};
use prometheus_policy::{Access, Decision, Via};
use serde_json::Value;

use reminder::Shown;

pub use advisor::{Advisor, DEFAULT_CALLS as ADVISOR_CALLS};
pub use code::{CodeTool, ScriptRequest, ScriptResult, Scripts};
pub use compact::{is_summary, summary_message};
pub use dev::{Dev, DevCmd, DevEvent, DevReply};
pub use flow::{FlowEvent, NodeState, RunStatus};
pub use inbox::{Inbox, Late, Promise, Report, Wait};
/// What cancels a run and what it started; re-exported so front ends need no crate of their own.
pub use tokio_util::sync::CancellationToken;

/// The longest the end of a run waits for promised reports, such as a language server's verdict
/// on the last edit: about what a cold server takes to answer.
pub const LATE_WAIT: Duration = Duration::from_secs(10);

/// The header of a file the operator attached to a prompt, in the block the model gets.
pub const ATTACHED: &str = "[attached by the operator: ";
/// The header of a command's output the operator sent with a prompt.
pub const RAN: &str = "[the operator ran: ";
/// How an attached image's label starts, after [`ATTACHED`]: `image shot.png · 1280×720 ·
/// 245 KB`. The image block follows the header.
pub const IMAGE: &str = "image ";

/// Whether a user text block is something the operator attached, rather than what they typed.
#[must_use]
pub fn is_attachment(text: &str) -> bool {
    text.starts_with(ATTACHED) || text.starts_with(RAN)
}
pub use mind::{GoalEnd, LoopOutcome, Mind, Note, ToolSource};
pub use nearest::nearest;
pub use pathnotes::PathNotes;
pub use prometheus_policy::Rule;
pub use prompt::{Environment, InstructionsFile, family_note, system_prompt};
pub use task::{
    AgentType, Background, MAX_DEPTH, Mode, ModelChoice, ModelSlot, ModelsTool, SendMessageTool,
    Spawn, Spawner, Subagents, TaskTool, Unattended, asking, models_text, subagent_config,
};
pub use tidy::{Settings as TidySettings, Tidy, tidy};
pub use time::{span, until};
pub use tool::{
    Answer, Answers, Approval, Approver, Asker, Choice, Context, DetachWatch, Detaches, FileStamp,
    Live, LiveSettings, Outcome, Question, READ_TEXT_KEPT, SANDBOX_REQUEST, SUDO_REQUEST, Steer,
    Tool, Verdict, keep_text,
};

/// The least an output budget is clamped down to: a reply shorter than this cannot finish a
/// tool call, so a window with less left asks for this and lets the server refuse it.
const MIN_OUTPUT_BUDGET: u32 = 4_096;

/// Output longer than this many bytes is saved to a file and replaced by a preview.
pub const MAX_RESULT_BYTES: usize = 30_000;
const PREVIEW_HEAD: usize = 4_000;
const PREVIEW_TAIL: usize = 2_000;

/// What one run may spend: dollars (when the model's price is known), tokens, or both. A run
/// that has spent it stops after the reply that did, with [`End::Budget`].
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Budget {
    /// The most the run may cost, in US dollars.
    pub usd: Option<f64>,
    /// The most input plus output tokens it may use; cache reads and writes are not counted.
    pub tokens: Option<u64>,
    /// The most model replies the run may make. At the limit the model is asked once more, with
    /// a note saying so, where the work stands, and the run ends with [`End::Turns`]. The tools
    /// stay in that request (a provider refuses a history with calls and no tools, and taking
    /// them out would break the cache), so the note, not the request, asks for no call: one made
    /// anyway is refused if it has not started, and its result recorded if it has.
    pub turns: Option<u32>,
    /// A cost, in US dollars, at which a run asks the operator whether to go on, and again at each
    /// further multiple of it: a prompt, not a cap. Where nobody can be asked, nothing happens.
    pub soft_usd: Option<f64>,
    /// What the model's tokens cost, for `usd`.
    pub price: Option<prometheus_ai::price::Price>,
}

impl Budget {
    /// Whether nothing is capped.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.usd.is_none() && self.tokens.is_none() && self.turns.is_none()
    }

    /// What spending `usage` has reached or passed, if anything. Equality stops too, so a run
    /// never makes another request after landing exactly on its cap.
    #[must_use]
    pub fn exceeded(&self, usage: Usage) -> Option<String> {
        if let (Some(cap), Some(price)) = (self.usd, self.price) {
            let spent = price.cost(usage);
            if spent >= cap {
                return Some(format!("${spent:.4} spent of ${cap:.4}"));
            }
        }
        if let Some(cap) = self.tokens {
            let used = usage.input + usage.output;
            if used >= cap {
                return Some(format!("{used} tokens used of {cap}"));
            }
        }
        None
    }
}

/// Which tools the model is offered, by name: `--allowed-tools` keeps only those listed,
/// `--disallowed-tools` removes those listed (and wins over the first).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ToolFilter {
    /// When not empty, only these tools are offered.
    pub allow: Vec<String>,
    /// These tools are never offered.
    pub deny: Vec<String>,
}

impl ToolFilter {
    /// Whether the tool called `name` may be offered.
    #[must_use]
    pub fn permits(&self, name: &str) -> bool {
        (self.allow.is_empty() || self.allow.iter().any(|allowed| allowed == name))
            && !self.deny.iter().any(|denied| denied == name)
    }

    /// Whether nothing is filtered.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.allow.is_empty() && self.deny.is_empty()
    }
}

/// Settings for one agent.
#[derive(Debug, Clone)]
pub struct Config {
    /// The model id sent with each request.
    pub model: String,
    /// System prompt sections, stable for the session.
    pub system: Vec<String>,
    /// Output token limit per reply; `None` uses the provider default.
    pub max_tokens: Option<u32>,
    /// The longest any single tool call may run.
    pub tool_deadline: Duration,
    /// Compact the conversation once a request's prompt reaches this many tokens; `None` never
    /// compacts.
    pub compact_at: Option<u64>,
    /// The message the agent may not end on, if it is a subagent whose report is read by
    /// another agent: `None` for a main agent, whose last reply the operator reads whatever it
    /// says.
    pub report: Option<String>,
    /// The response style: text appended after `system` in every request, which decides the
    /// register of the reply without touching the core rules. `None` is no style. It is kept
    /// apart from `system` so that changing it cannot duplicate a section or leave a stale one
    /// in a resumed session.
    pub style: Option<String>,
}

impl Config {
    /// The system prompt as a request carries it: the session's sections, then `style` when one
    /// is in effect.
    #[must_use]
    pub fn request_system(&self, style: Option<&str>) -> Vec<String> {
        let mut sections = self.system.clone();
        if let Some(style) = style {
            sections.push(style.to_owned());
        }
        sections
    }
}

/// Progress of a run.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Event {
    /// Streaming progress of a model reply.
    Model(StreamEvent),
    /// A model request is about to leave. It comes before the reply's first [`StreamEvent`], so
    /// a frontend can time the whole reply, including the wait for the first token that a
    /// reasoning model spends thinking where nothing streams.
    Requested,
    /// A tool call is about to be checked and run.
    ToolStarted {
        /// The call id.
        id: String,
        /// The tool name.
        name: String,
        /// What the call does.
        summary: String,
    },
    /// The arguments of the call `id`, sent just before its [`Event::ToolStarted`] when the call was
    /// not one the model made in a reply (the calls a `code` script makes), so a view can draw what
    /// it changes, such as an edit's diff. A call from a reply has its arguments in the reply.
    ToolInput {
        /// The call id.
        id: String,
        /// Its arguments.
        input: serde_json::Value,
    },
    /// A tool call finished.
    ToolFinished {
        /// The call id.
        id: String,
        /// The tool name.
        name: String,
        /// The result the model receives.
        outcome: Outcome,
        /// How long it took.
        elapsed: Duration,
        /// Where the full output was saved, when it was too large to return.
        saved: Option<PathBuf>,
    },
    /// A model reply completed. The reply itself follows as [`Event::Appended`].
    TurnEnded {
        /// The model that served it.
        model: String,
        /// The configured provider that served it, when known.
        provider: Option<String>,
        /// Why it ended.
        stop_reason: StopReason,
        /// Its token counts.
        usage: Usage,
    },
    /// A message was added to the conversation. Messages are final when added and never
    /// change afterwards, so persisting them in this order reproduces the conversation.
    Appended(Message),
    /// The operator steered the run while it was working: their words went in before the next
    /// request.
    Steered {
        /// The number the front end gave the message.
        id: u64,
        /// What they said.
        text: String,
    },
    /// The conversation was replaced by a summary; `message` is now its only message.
    Compacted {
        /// The summary message.
        message: Message,
        /// Messages it replaced.
        replaced: usize,
        /// The prompt size, in tokens, that triggered it.
        prompt_tokens: u64,
        /// What the summary request used.
        usage: Usage,
    },
    /// Old tool results were cleared from what is sent to the model, so a long run goes on
    /// without a summary; the conversation itself keeps them in full.
    Trimmed {
        /// How many results were cleared.
        cleared: usize,
        /// The bytes they held.
        bytes: usize,
        /// The ids of the calls whose results were cleared.
        ids: Vec<String>,
    },
    /// A developer rewrote the history (see [`dev`]): `messages` is the whole conversation now.
    /// The one case where messages already appended change; a recorder branches at the first
    /// message that differs and keeps the old tail.
    Rewritten {
        /// The history revision after the rewrite.
        rev: u64,
        /// The conversation as it is now.
        messages: Vec<Message>,
    },
    /// A style watcher rejected the visible draft and asked for its corrected follow-up.
    VoiceRepair,
    /// Something the user should know that is not part of the conversation.
    Notice(String),
    /// An automatic System 2 decision, with no prompt or reviewer prose attached.
    Deliberation(deliberation::DeliberationEvent),
    /// The run has finished its work and waits a moment for reports promised about it, such
    /// as a language server's verdict on the last edit.
    Awaiting {
        /// Who it waits for, such as `lsp`.
        sources: Vec<String>,
    },
    /// A subagent started, and the model it was given, as `provider/id`: the first thing the
    /// front end hears about it, so its row can name the model from the start rather than from
    /// its first reply. Sent inside [`Event::Subagent`].
    SubagentStarted {
        /// The model the subagent runs, as `provider/id`.
        model: String,
    },
    /// Something a subagent did: its own events, as they come, tagged with the call that
    /// started it. Every front end can follow a subagent as it follows the main agent.
    Subagent {
        /// The `task` call that runs it.
        call: String,
        /// What it did.
        event: Box<Self>,
    },
    /// A goal's check ran, or the goal changed: its proof, as the operator sees it.
    Goal(GoalEvent),
    /// Why the permission rules answered a call as they did; sent just before the call's
    /// [`Event::ToolFinished`]. Read only: it changes nothing about what the model sees.
    Decision(DecisionEvent),
    /// A flow's run moved: a node or unit changed state, a unit was sent back, the run waits for
    /// the person at ship, or it ended.
    Flow(flow::FlowEvent),
    /// The provider refused a request as too long or too large, and what the harness did about
    /// it. Numbers and words only, never the provider's message: a debug log and telemetry may
    /// read it.
    Refused(RefusedEvent),
    /// A compaction did not go through, and why, in numbers and words.
    CompactionFailed(CompactionFailedEvent),
}

/// What the harness did about a refused request.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Recovery {
    /// Old images or tool results were left out and the request asked again.
    Shed,
    /// The conversation is being summarized.
    Compact,
    /// Nothing more could be done and the run ends with the refusal.
    GaveUp,
}

impl Recovery {
    /// The word for it in logs and reports.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Shed => "shed",
            Self::Compact => "compact",
            Self::GaveUp => "gave_up",
        }
    }
}

/// How big a request was, as it would have been sent.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct RequestSize {
    /// Bytes of text in the conversation.
    pub text_bytes: usize,
    /// Images in it.
    pub images: usize,
    /// Bytes of base64 those images held.
    pub image_bytes: usize,
}

/// A request the provider refused as too long or too large: see [`Event::Refused`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RefusedEvent {
    /// The HTTP status, when there was one.
    pub status: Option<u16>,
    /// The provider's error type, such as `invalid_request_error` or `FUNCTION_PAYLOAD_TOO_LARGE`.
    pub kind: String,
    /// Whether it was the bytes of the request that were refused, not its tokens.
    pub payload_too_large: bool,
    /// What the request weighed.
    pub size: RequestSize,
    /// The prompt's size in tokens at the last reply.
    pub prompt_tokens: u64,
    /// What was done about it.
    pub recovery: Recovery,
}

/// How a compaction ended when it did not go through.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CompactionFailure {
    /// The summary request failed.
    Failed,
    /// The summary ended without usable text.
    NoSummary,
    /// The summary was not much smaller than the conversation.
    NotReduced,
}

impl CompactionFailure {
    /// The word for it in logs and reports.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Failed => "failed",
            Self::NoSummary => "no_summary",
            Self::NotReduced => "not_reduced",
        }
    }
}

/// A compaction that did not go through: see [`Event::CompactionFailed`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CompactionFailedEvent {
    /// How it ended.
    pub outcome: CompactionFailure,
    /// The HTTP status of the summary request, when it was refused.
    pub status: Option<u16>,
    /// The provider's error type.
    pub kind: String,
    /// What the conversation weighed.
    pub size: RequestSize,
}

/// The operator's notice that a credential was masked on its way to the model.
fn secrets_notice(kind: &'static str) -> String {
    secrets::notice(kind)
}

/// What the permission rules answered for one call, and what settled it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DecisionEvent {
    /// The call id.
    pub call: String,
    /// The answer: `allow`, `ask` or `deny`. After an ask, `approved` or `declined` says how the
    /// user answered.
    pub answer: &'static str,
    /// What settled it: `open`, `mode`, `rule`, `constraint` or `user`.
    pub via: &'static str,
    /// The mode name, the allowed rule in words, the constraint id, or the user's answer.
    pub detail: String,
    /// The reason the model and operator were shown, when there is one: the permission rule, the
    /// approval reason, or the sandbox classification. Recorded so evaluation can separate a
    /// blocked attempt from an executed action.
    pub reason: String,
}

/// A goal's state after the harness checked it, or changed it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GoalEvent {
    /// The goal.
    pub text: String,
    /// The round the check ran in, from 1; the last round when the goal ended without one.
    pub round: u32,
    /// The most rounds the goal may run.
    pub max_rounds: u32,
    /// How the goal stands now.
    pub status: goal::Status,
    /// The check it runs, when one is armed.
    pub check: Option<goal::Check>,
    /// What the check last showed.
    pub evidence: Option<goal::Evidence>,
    /// Why it is paused, when it is.
    pub reason: Option<String>,
}

impl GoalEvent {
    /// The line the operator sees: `⠋ goal round 4/50 · not met · exit 1`, or
    /// `✓ goal met · cargo test exited 0`.
    #[must_use]
    pub fn line(&self) -> String {
        let command = self
            .check
            .as_ref()
            .map_or("the check", |check| check.command.as_str());
        let progress = match self.status {
            goal::Status::Met => format!("✓ goal met · {command} exited 0"),
            goal::Status::Exhausted => format!("! goal exhausted · {} round(s)", self.round),
            goal::Status::Paused => format!("◎ goal paused · {}", self.round),
            goal::Status::Cleared => "◎ goal cleared".to_owned(),
            goal::Status::Active => {
                let exit = self.evidence.as_ref().map_or_else(
                    || "not run".to_owned(),
                    |evidence| {
                        evidence.exit.map_or_else(
                            || "no exit code".to_owned(),
                            |code| format!("exit {code}"),
                        )
                    },
                );
                let verdict = if self.evidence.as_ref().is_some_and(|evidence| evidence.ok) {
                    "met"
                } else {
                    "not met"
                };
                format!(
                    "⠋ goal round {}/{} · {verdict} · {exit}",
                    self.round.max(1),
                    self.max_rounds
                )
            }
        };
        match &self.reason {
            Some(reason) if self.status != goal::Status::Active => {
                format!("{progress} · {reason}")
            }
            _ => progress,
        }
    }
}

/// Context supplied to lifecycle hooks that run before a prompt is opened.
enum HookContext {
    /// The main agent's first run.
    SessionStart(String),
    /// A subagent's run, with the model it runs on and how deep it sits.
    SubagentStart(String, usize),
    /// The operator's next prompt.
    PromptSubmit(String),
}

/// How a run ended.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum End {
    /// The model answered; `stop_reason` says how the last reply ended.
    Done {
        /// The model that served the last reply.
        model: String,
        /// Why the last reply ended.
        stop_reason: StopReason,
    },
    /// The user cancelled.
    Cancelled,
    /// A `before_stop` hook of the operator's refused to let the run end, and the model stopped
    /// anyway: it answered a refusal with no tool call and no new claim. The run is not a clean
    /// finish, and is shown as one that ended against the operator's check.
    Refused,
    /// The run made the replies its [`Budget::turns`] allows and was asked, once more, to say
    /// where the work stands: that last reply is the run's account of what is done and left.
    Turns,
    /// The run spent what its [`Budget`] allows.
    Budget,
}

/// The result of a run.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RunOutcome {
    /// How it ended.
    pub end: End,
    /// Model replies in this run.
    pub turns: u32,
    /// Token counts summed over the run.
    pub usage: Usage,
}

/// A conversation with a model and its tools.
pub struct Agent {
    model: Arc<dyn Model>,
    tools: Vec<Arc<dyn Tool>>,
    approver: Arc<dyn Approver>,
    hooks: Vec<Arc<dyn Hooks>>,
    mind: Option<Arc<dyn Mind>>,
    watch: Option<Arc<std::sync::Mutex<Box<dyn watch::Watch>>>>,
    sources: Vec<Arc<dyn ToolSource>>,
    filter: ToolFilter,
    budget: Budget,
    /// What has a note for a place a call touched, such as a subdirectory's own instructions.
    path_notes: Option<Arc<dyn PathNotes>>,
    /// What runs the scripts of the `code` tool, when the agent has that tool.
    scripts: Option<Arc<dyn Scripts>>,
    /// The model the `advisor` tool consults, when the agent has that tool.
    advisor: Option<Arc<Advisor>>,
    context: Context,
    config: Config,
    messages: Vec<Message>,
    /// Prompt tokens of the last request: how full the context is.
    prompt_tokens: u64,
    /// Whether the model takes images; when it does not, each image in a request is replaced
    /// by a line saying it was left out.
    takes_images: bool,
    /// Replies in a row that each made a single read-only call: reading one file at a time
    /// costs a round trip each.
    lone_reads: u32,
    /// Shell commands this run started, which is what a claim of verification can stand on.
    commands: u32,
    /// Whether this main agent has already fired its `session_start` hooks.
    started: bool,
    /// What the model was last told about each file that changed under it (see [`stale`]), so
    /// the same news is not sent with every prompt.
    told_changed: HashMap<std::path::PathBuf, stale::State>,
    /// Whether a `before_stop` hook refused the end of this run: a model that answers that
    /// refusal by restating itself does not get to end the run as a clean finish.
    hook_refused: bool,
    /// Why calls were allowed, asked or refused, by call id, until the call's [`Event::Decision`]
    /// goes out just before its [`Event::ToolFinished`].
    decisions: Arc<std::sync::Mutex<Vec<(String, DecisionEvent)>>>,
    /// The tool results cleared from what is sent, and how far: see [`compact::Micro`].
    micro: compact::Micro,
    /// The model whose server refused the output budget this session added, which is not sent
    /// to it again: see [`Agent::output_budget`].
    budget_refused: Option<String>,
    /// Replies in a row that stalled before showing anything and were asked for again: see
    /// [`Agent::ask`].
    stall_retries: u32,
    /// Replies in a row that looped and were asked for again: see [`repetition`].
    loop_retries: u32,
    /// The style as the last boundary saw it, to tell when the operator has switched it; `None`
    /// before the first boundary.
    style_seen: Option<String>,
    /// Where the style was last put in front of the model: the next reminder is due a stride
    /// later. Counted from the messages themselves, never from a provider's usage, which shrinks
    /// with every cut and can come back empty.
    style_shown: Shown,
    /// Operator runs since the style was last put in front of the model.
    style_runs: u32,
    /// How far the conversation grows before the style is put in front of the model again.
    style_every_bytes: usize,
    /// How many operator runs bring the style back however little the prompt has grown.
    style_every_runs: u32,
    /// The tips the model's benchmark grade earns, shown as a note; `None` when it needs none.
    tips: Option<String>,
    /// Where the tips were last put in front of the model; `None` until the conversation has been
    /// looked at for them, as after it or the tips changed.
    tips_shown: Option<Shown>,
    /// Operator runs since the tips were last put in front of the model.
    tips_runs: u32,
    /// Watches for a long conversation that is not being read from the provider's cache.
    cache_watch: cachewatch::CacheWatch,
    /// Whether a habit's word (a reply that stopped on the step it announced) asks the model for
    /// a new reply at once. Off, it waits in the conversation to be read with the next message.
    nudge: Nudge,
    /// How many times a summary has replaced the conversation.
    compactions: u32,
    /// Bounded automatic acceptance and recovery for this run.
    deliberation: deliberation::Deliberation,
    /// The change revision at which the current operator run began.
    run_start_revision: u64,
}

/// How a habit's word about a reply that stopped on its announced step reaches the model.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Nudge {
    /// It joins the conversation and is read with the next message.
    Note,
    /// It also asks for a new reply at once.
    Reply,
}

/// One-call replies in a row after which the agent is reminded to batch its calls.
const LONE_READS: u32 = 3;

/// The default growth, in bytes of conversation text, that brings the style back.
///
/// The style sits in the system prompt, and what pulls a reply away from it is how much text now
/// lies between the two, so the stride is absolute: a large window needs more reminders, not
/// fewer. Each reminder costs tokens, so the stride is long.
pub const STYLE_REMINDER_BYTES: usize = 240_000;

/// The default operator runs after which the style comes back, however little the prompt grew.
///
/// A chat of short messages drifts without ever reaching the stride.
pub const STYLE_REMINDER_RUNS: u32 = 40;

/// The source of the note that carries the benchmark tips.
const TIPS_SOURCE: &str = "tips";

/// The replies an image stays in the conversation for: it is looked at in the reply after the
/// one it came in, and then replaced by a note saying what it was.
const IMAGE_KEEP_REPLIES: usize = 2;
const MAX_IMAGES_PER_REPLY: usize = 5;

/// The HTTP status and error type an error carries, when it has them.
fn error_status_kind(error: &Error) -> (Option<u16>, String) {
    match error {
        Error::Api(api) => (Some(api.status), api.kind.clone().unwrap_or_default()),
        Error::Stream { kind, .. } => (None, kind.clone()),
        _ => (None, String::new()),
    }
}

/// The reminder.
const BATCH_NOTE: &str = "Your last replies each made one read-only call. Put the calls you \
                          already know you need in one reply: they run in parallel, and each \
                          reply costs a round trip.";

/// How many times a run that would stop with todo items still open is sent back to them: the
/// model may have a reason (a question for the operator, work that is blocked), so it is asked
/// to finish or to say so, and then let go.
const OPEN_TODO_NUDGES: u32 = 2;

/// How many times a reply that ends by announcing a next step, with no call made, is sent back
/// to take it: weaker models say "now I will run the tests" and stop.
const UNFINISHED_STEP_NUDGES: u32 = 3;

/// How many times a `before_stop` hook may refuse to let a run end, so a hook that always
/// refuses cannot hold it for good.
const STOP_REFUSALS: u32 = 2;

/// How many times a main agent's reply with no text and no call is asked for again: a provider
/// that returns nothing is a transient failure, not an answer, but one that keeps doing it ends
/// the run as it always did.
const EMPTY_REPLY_RETRIES: u32 = 3;

/// What a reply that carried nothing is told: the same context alone would only draw the same
/// nothing again from a weak model.
const EMPTY_NOTE: &str = "Your last reply was empty: no text and no tool call. Continue the \
                          task with a tool call, or, if the work is finished, say so plainly.";

/// What the model is told at the turn limit: this reply is the last, and says where things stand.
const TURN_LIMIT_NOTE: &str = "This run has used the model replies it was given, so this is your \
                               last reply. Do not call any tool. Say, in plain text, what is \
                               done, what is not done, and what the next step would be, so the \
                               work can be picked up from your account.";

/// What a reply that stopped at the step it announced is told.
const STEP_NOTE: &str = "Your last reply ended on what you were about to do, without doing it. \
                         Do it now with a tool call, or, if the work is finished, say so \
                         plainly.";

/// What a subagent whose last reply carries no text is told, once: the agent that gave it the
/// task reads that text and nothing else.
const REPORT_NOTE: &str = "Your last reply carried no text, and the report is the text of your \
                           last reply: the agent that gave you this task reads nothing else. \
                           Write the report now, as the last thing you send: what you did and \
                           found, the file paths and line numbers that matter, what you checked, \
                           and what is left or uncertain.";

/// What goes with words the operator sent while the agent worked, as Claude Code frames them.
const STEER_NOTE: &str = "The operator sent this while you were working. Finish the step in \
                          hand, then address it before you complete the task; it may change \
                          what you should do next. Take it as steering the task under way, \
                          not as a new task that replaces it, unless the operator says to \
                          stop or asks for something that cannot go with it.";

/// The words of a steered message, as the operator wrote them.
#[must_use]
pub fn steered_text(content: &[ContentBlock]) -> String {
    content
        .iter()
        .filter_map(|block| match block {
            ContentBlock::Text { text } => Some(text.as_str()),
            _ => None,
        })
        .collect::<Vec<_>>()
        .join("\n")
}

/// A finished tool call, as [`Hooks::finished`] sees it.
#[derive(Debug, Clone, Copy)]
pub struct Finished<'a> {
    /// The call.
    pub call: &'a ToolCall,
    /// What the call does, from [`Tool::summary`]; empty for an unknown tool.
    pub summary: &'a str,
    /// Whether the tool ran. `false` when the call was refused before running.
    pub ran: bool,
    /// Whether the tool ran and is not read-only, so it may have changed files.
    pub changes_files: bool,
    /// The result the model receives.
    pub outcome: &'a Outcome,
}

/// Why a compaction runs, as [`Hooks::before_compact`] sees it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CompactReason {
    /// The prompt reached `compact_at`.
    Full,
    /// The operator asked for it at a boundary.
    Asked,
    /// The operator asked for it immediately.
    Manual,
    /// The provider refused a request as too big for the window.
    Overflow,
}

impl CompactReason {
    /// The name a hook reads on its stdin.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Full => "full",
            Self::Asked => "asked",
            Self::Manual => "manual",
            Self::Overflow => "overflow",
        }
    }
}

/// What a compaction is about to do, as [`Hooks::before_compact`] sees it.
#[derive(Debug, Clone, Copy)]
pub struct CompactInfo {
    /// Why it runs.
    pub reason: CompactReason,
    /// The prompt size, in tokens, of the conversation's last request.
    pub tokens: u64,
    /// The `compact_at` threshold it passed, when one is set.
    pub limit: Option<u64>,
    /// How many messages the conversation holds.
    pub messages: usize,
}

/// A compaction that happened, as [`Hooks::after_compact`] sees it.
#[derive(Debug, Clone, Copy)]
pub struct CompactedInfo {
    /// Why it ran.
    pub reason: CompactReason,
    /// How many messages the summary replaced.
    pub replaced: usize,
    /// The summary's size, in bytes.
    pub summary_bytes: usize,
}

/// A subagent's run, as [`Hooks::subagent_start`] and [`Hooks::subagent_stop`] see it.
#[derive(Debug, Clone)]
pub struct SubagentInfo {
    /// The model it runs on.
    pub model: String,
    /// How many agents sit above it: 1 for a subagent of the main agent.
    pub depth: usize,
}

/// Why a hook is told something is waiting on the operator.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Waiting {
    /// A call needs the operator's approval.
    Approval,
}

impl Waiting {
    /// The name a hook reads on its stdin.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Approval => "approval",
        }
    }
}

/// Where the context goes, as the next request would carry it, in bytes: the prompt's parts, and
/// the conversation's by kind. Sizes are what is sent (a cleared tool result counts as its stub).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ContextUse {
    /// The system prompt, instruction files and style.
    pub system: usize,
    /// The tool list.
    pub tools: usize,
    /// What the operator and the harness said, as text and notes.
    pub said: usize,
    /// What the model wrote as replies, reasoning excluded.
    pub replies: usize,
    /// What tool calls returned.
    pub results: usize,
    /// The model's reasoning.
    pub thinking: usize,
    /// How many tool results are cleared from what is sent.
    pub cleared: usize,
    /// How many images are sent whole, and the bytes of base64 they hold: no tokens to speak of,
    /// but most of a request's size.
    pub images: usize,
    /// The bytes of base64 in the images sent.
    pub image_bytes: usize,
    /// How many old images are left out of what is sent, each replaced by a note.
    pub images_cut: usize,
}

impl ContextUse {
    /// The total, in bytes.
    #[must_use]
    pub const fn total(&self) -> usize {
        self.system + self.tools + self.said + self.replies + self.results + self.thinking
    }
}

/// One tool result in what the next request would carry: which tool it came from, a short
/// account of the call, and its size in bytes (a cleared result counts as its stub).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResultSize {
    /// The tool's name.
    pub tool: String,
    /// What the call was, from the tool's own summary: the command, the path.
    pub summary: String,
    /// The result's bytes.
    pub bytes: usize,
}

/// Observes tool calls as they run, for recording what each one did, and may stop or comment
/// on them, as the user's hook commands do.
///
/// Calls that may change files run one at a time, so their `before_run` and `finished` pairs
/// never interleave. Read-only calls can finish concurrently and get no `before_run`.
pub trait Hooks: Send + Sync {
    /// Before a call is checked against the permission rules.
    fn check<'a>(&'a self, _call: &'a ToolCall) -> BoxFuture<'a, Check> {
        Box::pin(async { Check::Pass })
    }

    /// Right before an approved call that may change files runs.
    fn before_run<'a>(&'a self, _call: &'a ToolCall) -> BoxFuture<'a, ()> {
        Box::pin(async {})
    }

    /// Before summarizing: `Say` adds to what the summary must keep, but does not stop compaction.
    fn before_compact(&self, _info: CompactInfo) -> BoxFuture<'_, Check> {
        Box::pin(async { Check::Pass })
    }

    /// The main agent's first run: `Say` adds context before the first operator prompt.
    fn session_start(&self, _workspace: PathBuf, _model: String) -> BoxFuture<'_, Check> {
        Box::pin(async { Check::Pass })
    }

    /// An operator prompt: `Say` adds context after it and cannot rewrite it.
    fn prompt_submit(&self, _workspace: PathBuf, _prompt: String) -> BoxFuture<'_, Check> {
        Box::pin(async { Check::Pass })
    }

    /// After every call, whether it ran or was refused.
    fn finished<'a>(&'a self, _finished: Finished<'a>) -> BoxFuture<'a, ()> {
        Box::pin(async {})
    }

    /// Evidence about the agent-attributed changes and what checked their final revision.
    /// Implementations that scan the workspace return exact evidence; the default has none.
    fn change_evidence(&self) -> BoxFuture<'_, Option<evidence::ChangeEvidence>> {
        Box::pin(async { None })
    }

    /// Evidence limited to actions after `since`, used to keep one operator run's paths separate
    /// from earlier work in the same session.
    fn change_evidence_since(
        &self,
        _since: u64,
    ) -> BoxFuture<'_, Option<evidence::ChangeEvidence>> {
        self.change_evidence()
    }

    /// After a call that ran: text for the model, added to the call's result.
    fn feedback<'a>(&'a self, _finished: Finished<'a>) -> BoxFuture<'a, Check> {
        Box::pin(async { Check::Pass })
    }

    /// When the model would end the run: [`Check::Say`] refuses, and its text goes to the model
    /// as the reason, so the run goes on, a bounded number of times.
    fn before_stop(&self) -> BoxFuture<'_, Check> {
        Box::pin(async { Check::Pass })
    }

    /// A subagent's run begins: `Say` adds context before its first prompt.
    fn subagent_start(&self, _info: SubagentInfo) -> BoxFuture<'_, Check> {
        Box::pin(async { Check::Pass })
    }

    /// A subagent's run ended, with the report it will hand back. What a hook says is not used;
    /// a failure is shown to the operator.
    fn subagent_stop(&self, _info: SubagentInfo, _report: String) -> BoxFuture<'_, Check> {
        Box::pin(async { Check::Pass })
    }

    /// After a conversation was replaced by its summary. What a hook says is not used; a failure
    /// is shown to the operator.
    fn after_compact(&self, _info: CompactedInfo) -> BoxFuture<'_, Check> {
        Box::pin(async { Check::Pass })
    }

    /// Something waits on the operator, such as an approval. Not waited for: the operator's
    /// prompt does not hold for a hook, which is there to tell them.
    fn notification(&self, _waiting: Waiting, _text: String) -> BoxFuture<'_, ()> {
        Box::pin(async {})
    }
}

/// What a [`Hooks::check`] or [`Hooks::feedback`] decided.
#[derive(Debug)]
pub enum Check {
    /// Nothing to add.
    Pass,
    /// Stop the call, or add to its result: the text goes to the model.
    Say(String),
    /// The hook itself failed; the text goes to the user, and the call goes on.
    Failed(String),
    /// The answer is not known yet: the call's result goes out as it is, and the report follows
    /// through the agent's [`Inbox`], as a note before a later request. A language server takes
    /// a second or two to think, and an edit should not wait for it. The end of a run waits a
    /// bounded time for it, so the run's last edit is reported too.
    Later(Promise),
}

impl PartialEq for Check {
    /// Two promises are never equal, and neither is a promise and a decision: what the promise
    /// will say is not known yet.
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Pass, Self::Pass) => true,
            (Self::Say(one), Self::Say(other)) | (Self::Failed(one), Self::Failed(other)) => {
                one == other
            }
            _ => false,
        }
    }
}

impl Eq for Check {}

impl Agent {
    /// An agent with an empty conversation.
    #[must_use]
    pub fn new(
        model: Arc<dyn Model>,
        tools: Vec<Arc<dyn Tool>>,
        approver: Arc<dyn Approver>,
        mut context: Context,
        config: Config,
    ) -> Self {
        context.asker = Asker::new(Arc::clone(&approver));
        // The live record starts as the configuration says, so an agent built with a style or a
        // compaction limit already has them where a later change writes them too. A subagent
        // shares its parent's record, and its configuration is the one the session started with:
        // seeding from it would undo what the operator changed since, for the parent as well.
        if context.depth == 0 {
            let mut live = context.live.lock().unwrap_or_else(PoisonError::into_inner);
            live.style.clone_from(&config.style);
            live.compact_at = config.compact_at;
        }
        Self {
            model,
            tools,
            approver,
            hooks: Vec::new(),
            mind: None,
            watch: None,
            sources: Vec::new(),
            filter: ToolFilter::default(),
            budget: Budget::default(),
            scripts: None,
            path_notes: None,
            advisor: None,
            context,
            config,
            messages: Vec::new(),
            prompt_tokens: 0,
            takes_images: true,
            lone_reads: 0,
            commands: 0,
            started: false,
            told_changed: HashMap::new(),
            hook_refused: false,
            decisions: Arc::default(),
            micro: compact::Micro::default(),
            budget_refused: None,
            stall_retries: 0,
            loop_retries: 0,
            style_seen: None,
            style_shown: Shown::At(0),
            style_runs: 0,
            style_every_bytes: STYLE_REMINDER_BYTES,
            style_every_runs: STYLE_REMINDER_RUNS,
            tips: None,
            tips_shown: None,
            tips_runs: 0,
            cache_watch: cachewatch::CacheWatch::default(),
            nudge: Nudge::Note,
            compactions: 0,
            deliberation: deliberation::Deliberation::default(),
            run_start_revision: 0,
        }
    }

    /// Gives the agent the `code` tool, with `scripts` to run what the model writes. A subagent
    /// built without this has no `code` tool.
    #[must_use]
    pub fn with_scripts(mut self, scripts: Arc<dyn Scripts>) -> Self {
        self.scripts = Some(scripts);
        self.tools.push(Arc::new(CodeTool));
        self
    }

    /// Has `notes` asked about the places each batch of calls touches: what it answers goes to
    /// the model as a note after the results.
    #[must_use]
    pub fn with_path_notes(mut self, notes: Arc<dyn PathNotes>) -> Self {
        self.path_notes = Some(notes);
        self
    }

    /// Gives the agent the `advisor` tool: a second opinion from another model, which reads the
    /// conversation and may read files to check it. A subagent built without this has no
    /// `advisor` tool.
    #[must_use]
    pub fn with_advisor(mut self, advisor: Advisor) -> Self {
        self.set_advisor(Some(advisor));
        self
    }

    /// Sets the model the `advisor` tool consults, or takes the tool away with `None`. The tool
    /// list changes with it, so the next request is the one that carries the difference.
    pub fn set_advisor(&mut self, advisor: Option<Advisor>) {
        self.set_shared_advisor(advisor.map(Arc::new));
    }

    /// Like [`Agent::set_advisor`], with an advisor other agents use too: a subagent is given the
    /// main agent's, so one budget bounds the session's consultations.
    pub fn set_shared_advisor(&mut self, advisor: Option<Arc<Advisor>>) {
        self.tools.retain(|tool| tool.spec().name != advisor::TOOL);
        if let Some(advisor) = &advisor {
            self.tools
                .push(Arc::new(advisor::AdvisorTool::new(advisor.max_calls())));
        }
        self.advisor = advisor;
    }

    /// The advisor the `advisor` tool consults, to hand to a subagent.
    #[must_use]
    pub fn shared_advisor(&self) -> Option<Arc<Advisor>> {
        self.advisor.clone()
    }

    /// The id of the model the `advisor` tool consults, when the agent has one.
    #[must_use]
    pub fn advisor_model(&self) -> Option<&str> {
        self.advisor.as_deref().map(Advisor::id)
    }

    /// Reports tool calls to `hooks`, after any added before.
    #[must_use]
    pub fn with_hooks(mut self, hooks: Arc<dyn Hooks>) -> Self {
        self.hooks.push(hooks);
        self
    }

    /// Adds `hooks` on top of those already given, for one the operator trusts while the session
    /// runs.
    pub fn add_hooks(&mut self, hooks: Arc<dyn Hooks>) {
        self.hooks.push(hooks);
    }

    /// Offers the tools of `source` as well, as they are at each request.
    #[must_use]
    pub fn with_tool_source(mut self, source: Arc<dyn ToolSource>) -> Self {
        self.add_tool_source(source);
        self
    }

    /// Offers the tools of `source` from now on, in place of the source offered before under
    /// the same names: what `/jev` turns on and off walks through here.
    pub fn set_tool_source(&mut self, source: Arc<dyn ToolSource>) {
        let offered = source
            .tools()
            .iter()
            .map(|tool| tool.spec().name)
            .collect::<Vec<_>>();
        self.sources.retain(|existing| {
            !existing
                .tools()
                .iter()
                .any(|tool| offered.contains(&tool.spec().name))
        });
        self.sources.push(source);
    }

    /// Like [`Agent::with_tool_source`], for an agent already built.
    pub fn add_tool_source(&mut self, source: Arc<dyn ToolSource>) {
        self.sources.push(source);
    }

    /// Caps what each run may spend. Subagents are bound by what the main run spends only
    /// through its own usage, so the cap applies to the agent it is set on.
    pub const fn set_budget(&mut self, budget: Budget) {
        self.budget = budget;
    }

    /// Offers the model only the tools `filter` permits. Subagents are given the same filter.
    pub fn set_tool_filter(&mut self, filter: ToolFilter) {
        self.filter = filter;
    }

    /// The filter on the tools offered.
    #[must_use]
    pub const fn tool_filter(&self) -> &ToolFilter {
        &self.filter
    }

    /// Lets `mind` watch runs, guard tool calls, add notes and offer tools.
    #[must_use]
    pub fn with_mind(mut self, mind: Arc<dyn Mind>) -> Self {
        self.mind = Some(mind);
        self
    }

    /// How often the style is put in front of the model again: after the conversation has grown
    /// `bytes` of text, or after `runs` operator runs, whichever comes first. Both are at least
    /// one.
    pub fn set_style_cadence(&mut self, bytes: usize, runs: u32) {
        self.style_every_bytes = bytes.max(1);
        self.style_every_runs = runs.max(1);
    }

    /// Whether a reply that stops on the step it announced is sent back for a new reply at once
    /// (`true`), or the word about it only joins the conversation, to be read with the next
    /// message (`false`, the default).
    pub const fn set_nudge_replies(&mut self, on: bool) {
        self.nudge = if on { Nudge::Reply } else { Nudge::Note };
    }

    /// Attaches the style watcher for a main agent. A subagent is never watched.
    pub fn set_watch(&mut self, watch: Option<Box<dyn watch::Watch>>) {
        self.watch = if self.context.depth == 0 {
            watch.map(|watch| Arc::new(std::sync::Mutex::new(watch)))
        } else {
            None
        };
    }

    /// The tips the model's benchmark grade earns, or `None`. A main agent shows them ahead of
    /// its next request, again after a compaction and every [`STYLE_REMINDER_BYTES`] of growth or
    /// [`STYLE_REMINDER_RUNS`] operator runs. Tips already in the conversation, as in a resumed
    /// session, are not repeated.
    pub fn set_tips(&mut self, tips: Option<String>) {
        if self.tips != tips {
            self.tips = tips;
            self.tips_shown = None;
            self.tips_runs = 0;
        }
    }

    /// Cuts off a reply that loops on the same words, throws it away and asks once more; calls
    /// that had already started keep their results. Off unless asked for.
    pub const fn set_repetition_guard(&mut self, on: bool) {
        self.context.repetition_guard = on;
    }

    /// Continues an earlier conversation, such as a resumed session.
    #[must_use]
    pub fn with_history(mut self, messages: Vec<Message>) -> Self {
        // The same repair `set_history` does: a session resumed here went through the same file
        // that a cancelled turn leaves a call without a result in, and providers refuse it.
        self.messages = answer_orphaned_calls(messages);
        self
    }

    /// The prompt size, in tokens, of the conversation's last request, so a resumed session
    /// can be compacted before it grows further.
    #[must_use]
    pub const fn with_prompt_tokens(mut self, tokens: u64) -> Self {
        self.prompt_tokens = tokens;
        self
    }

    /// The conversation so far, as appended: consecutive user messages stay separate.
    #[must_use]
    pub fn messages(&self) -> &[Message] {
        &self.messages
    }

    /// The agent's settings.
    #[must_use]
    pub const fn config(&self) -> &Config {
        &self.config
    }

    /// The prompt size, in tokens, of the last request: how full the context is.
    #[must_use]
    pub const fn prompt_tokens(&self) -> u64 {
        self.prompt_tokens
    }

    /// Replaces the conversation, such as when switching sessions. `prompt_tokens` is the
    /// prompt size of its last request, as for [`Agent::with_prompt_tokens`].
    pub fn set_history(&mut self, messages: Vec<Message>, prompt_tokens: u64) {
        self.messages = answer_orphaned_calls(messages);
        self.prompt_tokens = prompt_tokens;
        // What was cut and when the style was shown counted the conversation being left.
        self.micro = compact::Micro::default();
        self.style_shown = Shown::At(0);
        self.style_runs = 0;
        self.tips_shown = None;
        self.tips_runs = 0;
        self.cache_watch.forget();
        self.context.dev.bump();
        // What was on its way concerns the conversation being left.
        self.context.inbox.clear();
    }

    /// The dev steering handle of this session; see [`dev`].
    #[must_use]
    pub const fn dev(&self) -> &dev::Dev {
        &self.context.dev
    }

    /// The session as a developer sees it: history, system prompt, tools, and the request the next
    /// round would send. Also published for readers that cannot reach the agent during a run.
    #[must_use]
    pub fn dev_view(&self) -> dev::View {
        self.context.dev.publish(self.dev_build());
        self.context.dev.view()
    }

    fn dev_build(&self) -> dev::View {
        dev::View {
            model: self.config.model.clone(),
            system: self.config.request_system(self.config.style.as_deref()),
            tools: self.specs().into_iter().map(|spec| spec.name).collect(),
            history: dev::entries(&self.messages),
            request: self.sendable(),
            prompt_tokens: self.prompt_tokens,
            ..dev::View::default()
        }
    }

    /// Applies `edits` to the history, all or none, when `rev` is the current revision (or
    /// `None`). Returns the new revision and what the result got wrong, such as a tool result
    /// whose call was deleted. Reports [`Event::Rewritten`].
    ///
    /// # Errors
    ///
    /// Returns why the edits were refused; the history is unchanged.
    pub fn dev_edit(
        &mut self,
        rev: Option<u64>,
        edits: &[dev::Edit],
        on_event: &mut (dyn FnMut(Event) + Send),
    ) -> Result<(u64, Vec<String>), String> {
        let dev = self.context.dev.clone();
        dev.check_rev(rev)?;
        if matches!(edits, [dev::Edit::Undo]) {
            self.messages = dev.pop_undo().ok_or("nothing to undo")?;
        } else {
            let mut next = self.messages.clone();
            dev::apply(&mut next, edits)?;
            dev.push_undo(std::mem::replace(&mut self.messages, next));
        }
        // The cut it made counted messages as they were: it no longer fits.
        self.micro = compact::Micro::default();
        let rev = dev.bump();
        let warnings = dev::warnings(&self.messages);
        self.emit(
            Event::Rewritten {
                rev,
                messages: self.messages.clone(),
            },
            on_event,
        );
        Ok((rev, warnings))
    }

    /// Applies the edits queued while a run was going, and tells whoever follows the session.
    pub fn dev_drain(&mut self, on_event: &mut (dyn FnMut(Event) + Send)) {
        let dev = self.context.dev.clone();
        for (rev, edits) in dev.take_queue() {
            match self.dev_edit(rev, &edits, on_event) {
                Ok((rev, warnings)) => dev.send(dev::DevEvent::Rewritten { rev, warnings }),
                Err(why) => dev.send(dev::DevEvent::Refused { why }),
            }
        }
    }

    /// Before a request: applies queued edits, records the request for the inspector, and stops
    /// there when a breakpoint says so, until a developer resumes the run. Edits made during the
    /// stop apply at once.
    async fn dev_before_request(&mut self, round: u32, on_event: &mut (dyn FnMut(Event) + Send)) {
        let dev = self.context.dev.clone();
        if !dev.is_on() {
            return;
        }
        self.dev_drain(on_event);
        dev.capture(self.sendable());
        // What a client reads while the run goes on: the state this request is made from.
        dev.publish(self.dev_build());
        if !dev.stops_at_request(round) {
            return;
        }
        dev.stop(dev::PausePoint::Request { round });
        dev.publish(self.dev_build());
        dev.announce();
        let cancel = self.context.cancel.clone();
        dev.hold(&cancel, || {
            self.dev_drain(on_event);
            dev.capture(self.sendable());
            dev.publish(self.dev_build());
        })
        .await;
        dev.capture(self.sendable());
    }

    /// Drops the last reply (and what came after it) and asks again from the history as it is,
    /// for trying the same request after an edit.
    ///
    /// # Errors
    ///
    /// Returns the model error that ended the run.
    pub async fn run_replay(
        &mut self,
        on_event: &mut (dyn FnMut(Event) + Send),
    ) -> Result<RunOutcome, Error> {
        if let Some(at) = self
            .messages
            .iter()
            .rposition(|message| matches!(message, Message::Assistant { .. }))
            && let Err(why) = self.dev_edit(None, &[dev::Edit::Truncate { at }], on_event)
        {
            self.emit(Event::Notice(why), on_event);
        }
        if !matches!(self.messages.last(), Some(Message::User { .. })) {
            self.emit(
                Event::Notice(
                    "nothing to replay: the history does not end with a user turn".into(),
                ),
                on_event,
            );
            return Ok(RunOutcome {
                end: End::Done {
                    model: self.config.model.clone(),
                    stop_reason: StopReason::EndTurn,
                },
                turns: 0,
                usage: Usage::default(),
            });
        }
        self.context.dev.set_replay();
        self.start(None, on_event).await
    }

    /// Compacts once a prompt reaches `tokens`; `None` never compacts. Written where every run
    /// of the session reads it, so a change lands at the next reply's end, in this run and in the
    /// subagents beside it.
    pub fn set_compact_at(&mut self, tokens: Option<u64>) {
        self.config.compact_at = tokens;
        self.live_mut().compact_at = tokens;
    }

    /// Sets the context window the output budget is kept within; `None` when it is not known.
    pub fn set_context_window(&mut self, tokens: Option<u64>) {
        self.live_mut().context_window = tokens;
    }

    /// The output limit for the next request when the operator set none: the budget, kept within
    /// what the window has left, with a tenth of the window held back for what the last prompt
    /// does not count (the results since). `None` when there is no budget, or when this model's
    /// server has refused one.
    fn output_budget(&self) -> Option<u32> {
        let live = self.live();
        let budget = live.output_budget?;
        if self.budget_refused.as_deref() == Some(self.config.model.as_str()) {
            return None;
        }
        let Some(window) = live.context_window else {
            return Some(budget);
        };
        let left = window
            .saturating_sub(self.prompt_tokens)
            .saturating_sub(window / 10);
        let left = u32::try_from(left).unwrap_or(u32::MAX);
        Some(budget.min(left.max(MIN_OUTPUT_BUDGET)))
    }

    /// Sets when old tool results are cleared, ahead of a full compaction: `percent` of the
    /// `compact_at` size (0 for never), keeping the results of the latest `keep` replies.
    pub fn set_micro_compact(&mut self, percent: u8, keep: usize) {
        let mut live = self.live_mut();
        live.micro_percent = percent;
        live.micro_keep = keep;
    }

    /// Sets the response style: text appended after the system prompt's own sections in each
    /// request, or `None` for no style, with the `reminder` that keeps it present (see
    /// [`Live::style_reminder`]). Safe mid-session, since it is not one of the sections the
    /// prompt records, and written live so the next request of this run carries both. When the
    /// style differs from the last one the model was shown, it is told so in the conversation.
    pub fn set_style(&mut self, style: Option<String>, reminder: Option<String>) {
        self.config.style.clone_from(&style);
        let mut live = self.live_mut();
        live.style = style;
        live.style_reminder = reminder;
    }

    /// Where the context goes, for `/context`: the parts of the next request, in bytes.
    #[must_use]
    pub fn context_use(&self) -> ContextUse {
        self.context_use_of(&self.sendable())
    }

    /// Where the context goes and what each tool result weighs, for `/context`, from one copy of
    /// the conversation: the two views of it that were each made from a copy of their own, which
    /// for a long conversation with pictures is most of what the command costs.
    #[must_use]
    pub fn context_report(&self) -> (ContextUse, Vec<ResultSize>) {
        let sent = self.sendable();
        (self.context_use_of(&sent), self.tool_result_sizes_of(&sent))
    }

    fn context_use_of(&self, sent: &[Message]) -> ContextUse {
        let mut used = ContextUse {
            system: self.config.system.iter().map(String::len).sum::<usize>()
                + self.live().style.map_or(0, |style| style.len()),
            tools: self
                .specs()
                .iter()
                .map(|spec| serde_json::to_string(spec).map_or(0, |text| text.len()))
                .sum(),
            ..ContextUse::default()
        };
        for message in sent {
            let assistant = matches!(message, Message::Assistant { .. });
            let (Message::User { content } | Message::Assistant { content }) = message;
            for block in content {
                match block {
                    ContentBlock::Text { text } if text.starts_with("[image viewed earlier") => {
                        used.images_cut += 1;
                    }
                    ContentBlock::Text { text } if assistant => used.replies += text.len(),
                    ContentBlock::Text { text } | ContentBlock::Note { text, .. } => {
                        used.said += text.len();
                    }
                    ContentBlock::ToolResult { content, .. } => {
                        used.results += content.len();
                        if content.starts_with("[result cleared") {
                            used.cleared += 1;
                        }
                    }
                    ContentBlock::ToolUse { input, .. } => used.replies += input.to_string().len(),
                    ContentBlock::Thinking { thinking, .. } => used.thinking += thinking.len(),
                    ContentBlock::RedactedThinking { data } => used.thinking += data.len(),
                    ContentBlock::Image { data, .. } => {
                        used.images += 1;
                        used.image_bytes += data.len();
                    }
                    ContentBlock::Opaque { .. } => {}
                }
            }
        }
        used
    }

    /// Every tool result the next request would carry, in order, each with the tool and call it
    /// answers: what `/context` breaks the results down by.
    #[must_use]
    pub fn tool_result_sizes(&self) -> Vec<ResultSize> {
        self.tool_result_sizes_of(&self.sendable())
    }

    fn tool_result_sizes_of(&self, sent: &[Message]) -> Vec<ResultSize> {
        // A tool's name is asked for once, not once for each call that used it.
        let tools: std::collections::HashMap<String, Arc<dyn Tool>> = self
            .all_tools()
            .into_iter()
            .map(|tool| (tool.spec().name, tool))
            .collect();
        let mut calls: std::collections::HashMap<&str, (&str, String)> =
            std::collections::HashMap::new();
        for message in sent {
            let (Message::User { content } | Message::Assistant { content }) = message;
            for block in content {
                if let ContentBlock::ToolUse {
                    id, name, input, ..
                } = block
                {
                    let summary = tools
                        .get(name.as_str())
                        .map(|tool| tool.summary(input))
                        .unwrap_or_default();
                    calls.insert(id.as_str(), (name.as_str(), summary));
                }
            }
        }
        let mut sizes = Vec::new();
        for message in sent {
            let (Message::User { content } | Message::Assistant { content }) = message;
            for block in content {
                if let ContentBlock::ToolResult {
                    tool_use_id,
                    content,
                    ..
                } = block
                {
                    let (tool, summary) = calls
                        .get(tool_use_id.as_str())
                        .map_or(("?", String::new()), |(name, summary)| {
                            (*name, summary.clone())
                        });
                    sizes.push(ResultSize {
                        tool: tool.to_owned(),
                        summary,
                        bytes: content.len(),
                    });
                }
            }
        }
        sizes
    }

    /// The model id its requests carry.
    #[must_use]
    pub fn model_id(&self) -> &str {
        &self.config.model
    }

    /// The session's live settings, as a run of this agent reads them.
    fn live(&self) -> Live {
        self.context
            .live
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }

    /// The system prompt as the next request carries it: the session's sections, then the style
    /// in effect now, which the operator may have changed while this run works.
    fn request_system(&self) -> Vec<String> {
        let style = self.live().style;
        self.config
            .request_system(style.as_deref())
            .into_iter()
            // An instruction file is text like any other, and a workspace can carry a key in
            // it. The mask is deterministic, so the cached prefix still holds.
            .map(|section| self.context.guard.mask(&section).0)
            .collect()
    }

    /// The live settings, to be changed.
    fn live_mut(&self) -> std::sync::MutexGuard<'_, Live> {
        self.context
            .live
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
    }

    /// Adds a section to the end of the system prompt, for a later request. Meant for before the
    /// first one: the prompt stays the same once the session is under way, so the cache holds.
    pub fn add_system(&mut self, section: String) {
        self.config.system.push(section);
    }

    /// Replaces the whole system prompt for later requests. Costs the provider's prompt cache
    /// once, so it is for what the operator asked for, such as `/reload`, not for a turn's work.
    pub fn set_system(&mut self, system: Vec<String>) {
        self.config.system = system;
    }

    /// Sends later requests to `model` as `id`, compacting at `compact_at`. The conversation
    /// is kept.
    pub fn set_model(&mut self, model: Arc<dyn Model>, id: String, compact_at: Option<u64>) {
        if id != self.config.model {
            self.cache_watch.forget();
        }
        self.model = model;
        self.config.model = id;
        self.set_compact_at(compact_at);
    }

    /// Whether the model takes images. When it does not, requests carry a line in place of each
    /// image, including those already in the conversation, as after switching models.
    pub const fn set_takes_images(&mut self, takes: bool) {
        self.takes_images = takes;
    }

    /// The conversation as the next request carries it: roles merged, images left out for a
    /// model that takes none, and every credential masked.
    ///
    /// The mask is the last checkpoint rather than the only one: prompts, results and steers are
    /// masked as they are added too, so the conversation the session file keeps says what the
    /// model was sent. This one covers what came in some other way: a resumed session written
    /// before the guard, a developer's edit, and a summary the model wrote of masked text. The
    /// mask is the same on the same text every time, so the cached prefix survives it.
    fn sendable(&self) -> Vec<Message> {
        let mut messages = if self.micro.is_empty() {
            merge_roles(&self.messages)
        } else {
            // Cut before the roles are merged: the cut counts messages as they were appended.
            let mut cut = self.messages.clone();
            compact::apply_micro(&mut cut, &self.micro);
            merge_roles(&cut)
        };
        for message in &mut messages {
            secrets::mask_message(message);
        }
        if !self.takes_images {
            let instead = prometheus_ai::image::not_sent(&self.config.model);
            for message in &mut messages {
                let (Message::User { content } | Message::Assistant { content }) = message;
                for block in content {
                    if matches!(block, ContentBlock::Image { .. }) {
                        *block = ContentBlock::Text {
                            text: instead.clone(),
                        };
                    }
                }
            }
        }
        messages
    }

    /// The shared tool context; cancel its token to abort a run.
    #[must_use]
    pub const fn context(&self) -> &Context {
        &self.context
    }

    /// The token that cancels the next run. A token stays cancelled, so after a cancelled run a
    /// fresh one is made by the run that starts next, not here: a reader that only wants to stop
    /// the run must not need the agent to itself.
    #[must_use]
    pub fn cancel_token(&self) -> tokio_util::sync::CancellationToken {
        self.context.cancel.clone()
    }

    /// Adds `prompt` as the user's next message and runs until the model is done.
    ///
    /// # Errors
    ///
    /// Returns the model error that ended the run. The conversation keeps every completed turn.
    pub async fn run(
        &mut self,
        prompt: &str,
        on_event: &mut (dyn FnMut(Event) + Send),
    ) -> Result<RunOutcome, Error> {
        self.run_with(prompt, Vec::new(), on_event).await
    }

    /// [`Agent::run`], with `attachments` (such as files the operator named) in the same message,
    /// before the prompt.
    ///
    /// # Errors
    ///
    /// Returns the model error that ended the run. The conversation keeps every completed turn.
    pub async fn run_with(
        &mut self,
        prompt: &str,
        attachments: Vec<ContentBlock>,
        on_event: &mut (dyn FnMut(Event) + Send),
    ) -> Result<RunOutcome, Error> {
        let mut content = attachments;
        content.push(ContentBlock::Text {
            text: prompt.to_owned(),
        });
        self.start(Some(content), on_event).await
    }

    /// Takes a turn for what arrived while nothing ran, such as a background subagent's report:
    /// the news goes in as notes, and the model carries on from them. Without news it does
    /// nothing, and reports no replies.
    ///
    /// # Errors
    ///
    /// Returns the model error that ended the run. The conversation keeps every completed turn.
    pub async fn run_news(
        &mut self,
        on_event: &mut (dyn FnMut(Event) + Send),
    ) -> Result<RunOutcome, Error> {
        self.start(None, on_event).await
    }

    /// One run: [`drive`](Self::drive), with a subagent's hooks told when it begins and ends.
    async fn start(
        &mut self,
        opening: Option<Vec<ContentBlock>>,
        on_event: &mut (dyn FnMut(Event) + Send),
    ) -> Result<RunOutcome, Error> {
        let result = self.drive(opening, on_event).await;
        if self.context.depth > 0 {
            let info = SubagentInfo {
                model: self.config.model.clone(),
                depth: self.context.depth.into(),
            };
            let report = self.last_reply_text();
            for hooks in &self.hooks {
                if let Check::Failed(why) = hooks.subagent_stop(info.clone(), report.clone()).await
                {
                    self.emit(
                        Event::Notice(format!("a subagent_stop hook failed: {why}")),
                        on_event,
                    );
                }
            }
        }
        result
    }

    /// Runs from `opening`, the user's message, or, without one, from the news in the inbox.
    #[expect(
        clippy::too_many_lines,
        reason = "one loop takes a run from its first request to its end, in the order each step needs"
    )]
    async fn drive(
        &mut self,
        mut opening: Option<Vec<ContentBlock>>,
        on_event: &mut (dyn FnMut(Event) + Send),
    ) -> Result<RunOutcome, Error> {
        // The token a run started with ends with it: a stop that arrived after the last run
        // finished must not cancel this one, so a fresh token is issued here.
        if self.context.cancel.is_cancelled() {
            self.context.cancel = tokio_util::sync::CancellationToken::new();
        }
        if let Some(results) = unanswered_calls(&self.messages) {
            self.append(Message::User { content: results }, on_event);
        }
        let mut session_notes = Vec::new();
        if !self.started {
            self.started = true;
            if self.config.report.is_none() {
                let model = self.config.model.clone();
                session_notes = self
                    .hook_notes_for("session_start", HookContext::SessionStart(model), on_event)
                    .await;
            }
        }
        if self.context.depth > 0 {
            // Each run of a subagent, a resumed one too, begins with what its hooks have to say.
            let context =
                HookContext::SubagentStart(self.config.model.clone(), self.context.depth.into());
            session_notes = self
                .hook_notes_for("subagent_start", context, on_event)
                .await;
        }
        if let Some(content) = opening.as_mut() {
            put_before_prompt(content, session_notes);
        } else if !session_notes.is_empty() {
            self.append(
                Message::User {
                    content: session_notes,
                },
                on_event,
            );
        }
        let mut outcome = RunOutcome {
            end: End::Cancelled,
            turns: 0,
            usage: Usage::default(),
        };
        self.loop_retries = 0;
        self.compact_before_prompt(&mut outcome, on_event).await;
        if self.context.depth == 0
            && let Some(content) = opening.as_mut()
        {
            let news = self.files_changed_under_the_model().await;
            put_before_prompt(content, news);
        }
        if !self.open(opening, on_event).await {
            outcome.end = End::Done {
                model: self.config.model.clone(),
                stop_reason: StopReason::EndTurn,
            };
            return Ok(outcome);
        }
        if self.context.depth == 0 {
            self.style_runs = self.style_runs.saturating_add(1);
            self.tips_runs = self.tips_runs.saturating_add(1);
        }
        let started = Instant::now();
        let (automatic, review) = if self.context.depth == 0 {
            self.mind.as_ref().map_or((false, false), |mind| {
                (mind.automatic_deliberation(), mind.automatic_review())
            })
        } else {
            (false, false)
        };
        self.deliberation.new_run(automatic, review);
        self.run_start_revision = 0;
        let start_revision = self
            .current_change_evidence()
            .await
            .map_or(0, |evidence| evidence.revision);
        self.run_start_revision = start_revision;
        self.deliberation.start_at(start_revision);
        // What the goal has already been charged of this run: its usage is a running total, and
        // each stop of the model would otherwise add it all again.
        let mut goal_seen = 0_u64;
        let mut todo_nudges = 0_u32;
        let mut stop_refusals = 0_u32;
        // What each refused stop was answered with, so the model repeating itself is seen.
        let mut refusals: Vec<String> = Vec::new();
        let mut step_nudges = 0_u32;
        let mut report_nudges = 0_u32;
        // Whether the turn limit has been reached and the model asked where the work stands.
        let mut wrapping = false;
        let mut empty_retries = 0_u32;
        // Whether the last request was refused as too big and the conversation compacted for it.
        let mut reacted = false;
        // The next cost at which the operator is asked whether to go on.
        let mut next_ask = self.budget.soft_usd;
        loop {
            // The mind can enable tools during a run, so the list is taken per request.
            let specs = self.specs();
            // Between tool rounds only: the history ends with the results of the last round. The
            // operator's own request comes first; what they steer after it stays verbatim.
            if outcome.turns > 0 {
                self.micro_compact(false, on_event);
                let asked = self.context.take_compaction();
                if (asked.is_some() && self.can_compact()) || self.should_compact() {
                    let reason = if asked.is_some() {
                        CompactReason::Asked
                    } else {
                        CompactReason::Full
                    };
                    let usage = self
                        .compact(&specs, true, reason, asked.as_deref(), on_event)
                        .await;
                    add_usage(&mut outcome.usage, usage);
                }
            }
            if self.context.cancel.is_cancelled() {
                outcome.end = End::Cancelled;
                return Ok(outcome);
            }
            self.between_rounds(on_event);
            // The turns this run was given are used: one more request, asking where the work
            // stands. The history ends with the last round's results, so it is consistent.
            if !wrapping && self.budget.turns.is_some_and(|cap| outcome.turns >= cap) {
                wrapping = true;
                self.append(
                    Message::User {
                        content: vec![ContentBlock::Note {
                            source: "limit".to_owned(),
                            text: TURN_LIMIT_NOTE.to_owned(),
                            turn: true,
                        }],
                    },
                    on_event,
                );
            }
            self.dev_before_request(outcome.turns + 1, on_event).await;
            // The reply streams, and its calls start as their blocks complete.
            let asked = self
                .ask(specs, &mut reacted, &mut outcome.usage, on_event)
                .await?;
            let (response, mut ran) = match asked {
                stream::Asked::Reply { response, ran } => (*response, ran),
                stream::Asked::Cancelled => {
                    outcome.end = End::Cancelled;
                    return Ok(outcome);
                }
                stream::Asked::Again => continue,
            };
            outcome.turns += 1;
            add_usage(&mut outcome.usage, response.usage);
            // A reply that reports no usage says nothing about the prompt: keep the last size
            // rather than read an empty context, which would skew every threshold.
            if prompt_size(response.usage) > 0 {
                self.prompt_tokens = prompt_size(response.usage);
            }
            self.watch_cache(response.usage, outcome.turns > 1, on_event);
            let calls = response.tool_calls();
            let (model, stop_reason) = (response.model.clone(), response.stop_reason.clone());
            // Its end and the message were reported when the stream ended.
            self.messages.push(response.into_message());
            let watch_repair = self.watch_reply(
                calls.len(),
                calls.is_empty() && unfinished(&stop_reason).is_none() && !wrapping,
                on_event,
            );
            if self.budget.exceeded(outcome.usage).is_some() {
                outcome.end = End::Budget;
                return Ok(outcome);
            }
            // That was the answer asked for at the limit: the run ends here, whatever it holds.
            if wrapping {
                self.refuse_calls(&calls, &mut ran, "the turn limit was reached", on_event);
                outcome.end = End::Turns;
                return Ok(outcome);
            }
            // Only while the run is going on: there is nothing to decide when it is about to end.
            if let (Some(at), Some(step), Some(price)) =
                (next_ask, self.budget.soft_usd, self.budget.price)
                && !calls.is_empty()
                && price.cost(outcome.usage) >= at
                && self.context.asker.can_ask()
            {
                if self.operator_stops_at(price.cost(outcome.usage)).await {
                    outcome.end = End::Budget;
                    return Ok(outcome);
                }
                next_ask = Some(at + step);
            }

            if let Some(why) = unfinished(&stop_reason) {
                self.refuse_calls(&calls, &mut ran, why, on_event);
                // A reply cut off by the output limit can go on; one that was refused or
                // overflowed the context would only end the same way again.
                let may_continue = stop_reason == StopReason::MaxTokens;
                if self.wrap_up(may_continue, on_event).await {
                    continue;
                }
                self.note_unverified_claim(&self.last_reply_text(), on_event);
                outcome.end = End::Done { model, stop_reason };
                return Ok(outcome);
            }
            if calls.is_empty() {
                if stop_reason == StopReason::PauseTurn {
                    continue;
                }
                if self.wrap_up(true, on_event).await {
                    continue;
                }
                // A list with items still open is not an answer: the model is sent back to them,
                // or to say what blocks them, a bounded number of times.
                if todo_nudges < OPEN_TODO_NUDGES
                    && !self.context.cancel.is_cancelled()
                    && self.nudge_open_todos(on_event)
                {
                    todo_nudges += 1;
                    continue;
                }
                // A main agent's reply with nothing in it, whether or not it has worked, is a
                // transient failure, not an answer to end on: `-p` would print nothing and a
                // person would read nothing. A subagent has its own report nudge below, and a
                // a quiet background wake (a subagent too) takes an empty reply as its quiet answer.
                if empty_retries < EMPTY_REPLY_RETRIES
                    && !self.context.cancel.is_cancelled()
                    && self.config.report.is_none()
                    && self.last_reply_text().trim().is_empty()
                {
                    empty_retries += 1;
                    tracing::warn!(
                        kind = "empty_retry",
                        attempt = empty_retries,
                        of = EMPTY_REPLY_RETRIES,
                        model = %model,
                    );
                    on_event(Event::Notice(format!(
                        "the reply was empty; asking again ({empty_retries}/{EMPTY_REPLY_RETRIES})"
                    )));
                    self.append(
                        Message::User {
                            content: vec![ContentBlock::Note {
                                source: "habits".to_owned(),
                                text: EMPTY_NOTE.to_owned(),
                                turn: true,
                            }],
                        },
                        on_event,
                    );
                    continue;
                }
                // A reply that ends on the step it is about to take, with no call made, is sent
                // back to take it. A question for the operator, or "let me know", is not that.
                if step_nudges < UNFINISHED_STEP_NUDGES
                    && !self.context.cancel.is_cancelled()
                    && announces_next_step(&self.last_reply_text())
                {
                    step_nudges += 1;
                    self.append(
                        Message::User {
                            content: vec![ContentBlock::Note {
                                source: "habits".to_owned(),
                                text: STEP_NOTE.to_owned(),
                                turn: true,
                            }],
                        },
                        on_event,
                    );
                    // Asked for a reply at once only when the operator wants that; otherwise the
                    // word waits in the conversation and the run ends here.
                    if self.nudge == Nudge::Reply {
                        continue;
                    }
                }
                // The operator's own check of whether the work is done: `before_stop` hooks. A
                // refused hook is asked again only while the model is still doing something
                // about it: a reply with a tool call, or one that says something it has not
                // said before. A model that restates itself to get past the check ends the run
                // as refused, not as a finish the hook allowed.
                if stop_refusals < STOP_REFUSALS
                    && !self.context.cancel.is_cancelled()
                    && if self.hook_refused {
                        self.answers_the_refusal(&calls, &refusals)
                    } else {
                        self.refuse_stop(watch_repair, on_event).await
                    }
                {
                    stop_refusals += 1;
                    if self.hook_refused {
                        refusals.push(reply_words(&self.last_reply_text()));
                    }
                    continue;
                }
                // A hook refused and the model answered by restating itself: the run ends against
                // the operator's check, not as a finish that check allowed.
                if self.hook_refused && stop_refusals > 0 && calls.is_empty() {
                    outcome.end = End::Refused;
                    return Ok(outcome);
                }
                // The model would stop here; a goal with a check goes on until the check proves
                // it, while the operator has not cancelled.
                let this_round = round_usage(outcome.usage, &mut goal_seen);
                match self
                    .advance_goal(this_round, started.elapsed(), on_event)
                    .await
                {
                    GoalStep::Go => continue,
                    GoalStep::Cancelled => {
                        outcome.end = End::Cancelled;
                        return Ok(outcome);
                    }
                    GoalStep::End => {}
                }
                // A subagent's report is the text of this reply, and the agent that sent it
                // reads nothing else: one that ends without text is asked for it, once.
                if report_nudges == 0
                    && !self.context.cancel.is_cancelled()
                    && let Some(note) = self.nudge_missing_report()
                {
                    report_nudges += 1;
                    self.append(
                        Message::User {
                            content: vec![ContentBlock::Note {
                                source: "report".to_owned(),
                                text: note,
                                turn: true,
                            }],
                        },
                        on_event,
                    );
                    continue;
                }
                match self
                    .deliberate_acceptance(&mut outcome.usage, on_event)
                    .await
                {
                    DeliberationStep::Go => continue,
                    DeliberationStep::Cancelled => {
                        outcome.end = End::Cancelled;
                        return Ok(outcome);
                    }
                    DeliberationStep::Refused => {
                        outcome.end = End::Refused;
                        return Ok(outcome);
                    }
                    DeliberationStep::End => {}
                }
                self.note_unverified_claim(&self.last_reply_text(), on_event);
                outcome.end = End::Done { model, stop_reason };
                return Ok(outcome);
            }
            self.append(
                Message::User {
                    content: results_message(&calls, &mut ran),
                },
                on_event,
            );
            self.deliver_path_notes(&calls, on_event);
            self.count_lone_reads(&calls);
            if self.context.cancel.is_cancelled() {
                outcome.end = End::Cancelled;
                return Ok(outcome);
            }
            // A guard stops one call; a model that makes the next the same is not stopped by
            // that, so the guardrails can end the run once it has kept at it.
            if let Some(why) = self.mind.as_ref().and_then(|mind| mind.halt()) {
                self.emit(Event::Notice(why), on_event);
                outcome.end = End::Done { model, stop_reason };
                return Ok(outcome);
            }
        }
    }

    /// The files the model read that are different on disk now, as one note for the operator's
    /// next prompt, or nothing: see [`stale`]. A change is told once; the stamp the edit tools
    /// check is left as it was, so an edit to a file that changed is still held to the read.
    async fn files_changed_under_the_model(&mut self) -> Vec<ContentBlock> {
        let seen = stale::snapshot(
            &self
                .context
                .reads
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner),
        );
        if seen.is_empty() {
            return Vec::new();
        }
        let mut told = std::mem::take(&mut self.told_changed);
        let Ok((found, told)) = tokio::task::spawn_blocking(move || {
            let found = stale::changes(&seen, &mut told);
            (found, told)
        })
        .await
        else {
            return Vec::new();
        };
        self.told_changed = told;
        stale::note(&found, self.context.workspace())
            .map(|text| ContentBlock::Note {
                source: "files".to_owned(),
                text,
                turn: true,
            })
            .into_iter()
            .collect()
    }

    /// After a batch of calls, the notes the harness has for the places they read or wrote, as one
    /// message of notes: a subdirectory's own instructions, for one. The system prompt is not
    /// touched, so its cache holds.
    fn deliver_path_notes(&mut self, calls: &[ToolCall], on_event: &mut (dyn FnMut(Event) + Send)) {
        let Some(source) = self.path_notes.clone() else {
            return;
        };
        let tools = self.all_tools();
        let touched: Vec<std::path::PathBuf> = calls
            .iter()
            .filter_map(|call| {
                let tool = tools.iter().find(|tool| tool.spec().name == call.name)?;
                tool.access(&call.input, &self.context).ok()
            })
            .flat_map(|access| access.reads.into_iter().chain(access.writes))
            .collect();
        if touched.is_empty() {
            return;
        }
        let content: Vec<ContentBlock> = source
            .notes_for(&touched)
            .into_iter()
            .map(|text| ContentBlock::Note {
                source: "instructions".to_owned(),
                text,
                turn: false,
            })
            .collect();
        if !content.is_empty() {
            self.append(Message::User { content }, on_event);
        }
    }

    /// Counts replies in a row that made a single read-only call.
    fn count_lone_reads(&mut self, calls: &[ToolCall]) {
        let tools = self.all_tools();
        let lone_read = matches!(calls, [call]
            if find(&tools, &call.name).is_some_and(|tool| tool.is_read_only(&call.input)));
        self.lone_reads = if lone_read { self.lone_reads + 1 } else { 0 };
        // A command is what a claim about running something can stand on.
        if calls.iter().any(|call| call.name == "bash") {
            self.commands = self.commands.saturating_add(1);
        }
    }

    /// When the reply claims a result and nothing in this run could have produced it, says so
    /// as a notice. The work is not undone and the run is not held: the operator is told that
    /// the claim has nothing behind it in the transcript.
    fn note_unverified_claim(&self, reply: &str, on_event: &mut (dyn FnMut(Event) + Send)) {
        if let Some(note) =
            claims::unverified_claim(reply, usize::try_from(self.commands).unwrap_or(usize::MAX))
        {
            on_event(Event::Notice(note));
        }
    }

    /// Adds what a run starts from: the user's message, or, without one, the news in the inbox.
    /// Returns whether there was anything to start from.
    async fn open(
        &mut self,
        opening: Option<Vec<ContentBlock>>,
        on_event: &mut (dyn FnMut(Event) + Send),
    ) -> bool {
        if let Some(mut content) = opening {
            let prompt = content
                .iter()
                .filter_map(|block| match block {
                    ContentBlock::Text { text } => Some(text.as_str()),
                    _ => None,
                })
                .collect::<Vec<_>>()
                .join("\n");
            if let Some(watch) = &self.watch {
                let mut watch = watch.lock().unwrap_or_else(PoisonError::into_inner);
                watch.user_turn(&prompt);
                if let Some(text) = watch.due(watch::Boundary::Prompt) {
                    content.push(ContentBlock::Note {
                        source: "voice".to_owned(),
                        text,
                        turn: true,
                    });
                }
            }
            let notes = self
                .hook_notes_for("prompt_submit", HookContext::PromptSubmit(prompt), on_event)
                .await;
            content.extend(notes);
            // What the operator typed is masked before it is the model's: a key pasted into a
            // prompt is exactly the accident the guard is for.
            let (mut masked, found, kinds) = secrets::mask_blocks(content);
            if !found.is_empty() {
                masked.push(ContentBlock::Note {
                    source: "secrets".to_owned(),
                    text: format!(
                        "A credential in the operator's message was taken out before you read \
                         it ({}). The session's copy of the message says the same. The guard \
                         against credentials reaching a model is why; if the task needs its value, \
                         ask the operator for it, and do not guess at it.",
                        kinds.join(", ")
                    ),
                    turn: true,
                });
                if self.context.guard.tell(&found).is_some() {
                    on_event(Event::Notice(format!(
                        "a credential was taken out of the prompt before the model read it: {}",
                        kinds.join(", ")
                    )));
                }
            }
            self.append(Message::User { content: masked }, on_event);
            return true;
        }
        let news = self.context.inbox.collect();
        let any = !news.is_empty();
        self.append_late(news, on_event);
        // A replay starts from the history as a developer left it.
        self.context.dev.take_replay() || any
    }

    /// Answers the calls of a reply that ended early without running them: `why` it ended
    /// means their arguments may be incomplete.
    /// Calls whose blocks were complete may have run as the reply streamed: they keep their
    /// results, found in `ran`.
    fn refuse_calls(
        &mut self,
        calls: &[ToolCall],
        ran: &mut HashMap<String, Done>,
        why: &str,
        on_event: &mut (dyn FnMut(Event) + Send),
    ) {
        if calls.is_empty() {
            return;
        }
        let results = calls
            .iter()
            .map(|call| {
                let outcome = ran.remove(&call.id).map_or_else(
                    || {
                        Outcome::error(format!(
                            "Not run: {why}, so the arguments may be incomplete."
                        ))
                    },
                    |done| done.outcome,
                );
                result_block(&call.id, outcome)
            })
            .collect();
        self.append(Message::User { content: results }, on_event);
    }

    /// What happens at every boundary between rounds, in order: the operator's steers, the late
    /// news in the inbox (language-server reports, finished background work), then the mind's
    /// note. Each lands as a message before the next request; none interrupts a reply.
    fn between_rounds(&mut self, on_event: &mut (dyn FnMut(Event) + Send)) {
        self.stub_old_images(false);
        self.take_steers(on_event);
        let late = self.context.inbox.collect();
        self.append_late(late, on_event);
        if self.lone_reads >= LONE_READS {
            self.lone_reads = 0;
            self.append(
                Message::User {
                    content: vec![ContentBlock::Note {
                        source: "habits".to_owned(),
                        text: BATCH_NOTE.to_owned(),
                        turn: true,
                    }],
                },
                on_event,
            );
        }
        self.add_tips_note(on_event);
        self.add_style_note(on_event);
        self.add_watch_note(on_event);
        self.add_note(on_event);
    }

    /// Adds a style reminder due between replies, after the style reminder.
    fn add_watch_note(&mut self, on_event: &mut (dyn FnMut(Event) + Send)) {
        if self.context.depth > 0
            || !matches!(self.messages.last(), Some(Message::User { .. }))
            || self.watch_note_pending()
        {
            return;
        }
        let note = self.watch.as_ref().and_then(|watch| {
            watch
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .due(watch::Boundary::Round)
        });
        if let Some(text) = note {
            self.append_watch_note(text, on_event);
        }
    }

    /// Whether a style note already stands after the model's last reply.
    fn watch_note_pending(&self) -> bool {
        self.messages
            .iter()
            .rev()
            .take_while(|message| matches!(message, Message::User { .. }))
            .any(|message| {
                matches!(message, Message::User { content }
                    if content.iter().any(|block| matches!(block,
                        ContentBlock::Note { source, .. } if source == "voice")))
            })
    }

    /// Puts a slip's correction at the end of the reply's own reasoning. Providers that replay
    /// reasoning will send it back as the model's last thought; providers that need signed
    /// thinking drop it and keep the note fallback.
    fn append_watch_thinking(&mut self, text: &str) {
        let Some(Message::Assistant { content }) = self.messages.last_mut() else {
            return;
        };
        if let Some(index) = content
            .iter()
            .rposition(|block| matches!(block, ContentBlock::Thinking { .. }))
        {
            if let ContentBlock::Thinking { thinking, .. } = &mut content[index] {
                thinking.push_str("\n\n");
                thinking.push_str(text);
            }
        } else {
            content.push(ContentBlock::Thinking {
                thinking: text.to_owned(),
                signature: None,
            });
        }
    }

    /// Appends a harness-owned style reminder.
    fn append_watch_note(&mut self, text: String, on_event: &mut (dyn FnMut(Event) + Send)) {
        self.append(
            Message::User {
                content: vec![ContentBlock::Note {
                    source: "voice".to_owned(),
                    text,
                    turn: true,
                }],
            },
            on_event,
        );
    }

    /// Closes a reply with the watcher and returns a repair to offer the stop path.
    fn watch_reply(
        &mut self,
        tool_calls: usize,
        is_final: bool,
        on_event: &mut (dyn FnMut(Event) + Send),
    ) -> Option<String> {
        let verdict = self.watch.as_ref().map(|watch| {
            watch
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .reply_end(watch::ReplyEnd {
                    tool_calls,
                    is_final,
                })
        });
        match verdict {
            Some(watch::WatchVerdict::Repair(text)) if is_final => Some(text),
            Some(watch::WatchVerdict::Note(text) | watch::WatchVerdict::Repair(text)) => {
                self.append_watch_thinking(&text);
                self.append_watch_note(text, on_event);
                None
            }
            Some(watch::WatchVerdict::Pass) | None => None,
        }
    }

    /// Tells the operator, once, that a long conversation is being processed again on each
    /// request (see [`cachewatch`]). Only the main agent's is watched, and the model is not told.
    fn watch_cache(
        &mut self,
        usage: Usage,
        in_run: bool,
        on_event: &mut (dyn FnMut(Event) + Send),
    ) {
        if self.context.depth > 0 {
            return;
        }
        if let Some(low) = self.cache_watch.reply(usage, in_run) {
            let notice = format!(
                "prompt caching is poor on {}: the recent replies read {}% of a {}k-token prompt \
                 from the cache, so the rest is processed, and billed, again each time. If it goes \
                 on, record the requests with PROMETHEUS_TRACE=<dir> (docs/debugging.md).",
                self.config.model,
                low.percent,
                low.prompt / 1000
            );
            self.emit(Event::Notice(notice), on_event);
        }
    }

    /// Puts the tips in front of the model when they are due: at the first boundary, after a
    /// compaction and on the stride of [`reminder::due`]. The note outlasts the operator's next
    /// message, unlike a turn's notes. A subagent is not given them.
    fn add_tips_note(&mut self, on_event: &mut (dyn FnMut(Event) + Send)) {
        if self.context.depth > 0 || !matches!(self.messages.last(), Some(Message::User { .. })) {
            return;
        }
        let Some(tips) = self.tips.as_deref() else {
            return;
        };
        let weight = compact::weight(&self.messages);
        // The latest tips note says what the model was last told, another model's tips included.
        let shown = self.tips_shown.unwrap_or_else(|| {
            let last = self.messages.iter().rev().find_map(|message| {
                let (Message::User { content } | Message::Assistant { content }) = message;
                content.iter().rev().find_map(|block| match block {
                    ContentBlock::Note { source, text, .. } if source == TIPS_SOURCE => Some(text),
                    _ => None,
                })
            });
            if last.is_some_and(|last| last == tips) {
                Shown::At(weight)
            } else {
                Shown::Lost
            }
        });
        self.tips_shown = Some(shown);
        if !reminder::due(
            shown,
            weight,
            STYLE_REMINDER_BYTES,
            self.tips_runs,
            STYLE_REMINDER_RUNS,
        ) {
            return;
        }
        let note = ContentBlock::Note {
            source: TIPS_SOURCE.to_owned(),
            text: tips.to_owned(),
            turn: false,
        };
        self.tips_shown = Some(Shown::At(weight));
        self.tips_runs = 0;
        self.append(
            Message::User {
                content: vec![note],
            },
            on_event,
        );
    }

    /// Puts the style in front of the model when it is due, as a note after the user's turn so
    /// the cached prefix is untouched: right after the operator switched it (the replies so far
    /// were written in the old one and must not be copied), when the prompt has grown a stride
    /// or the operator has sent several requests since it was last shown, and after a compaction,
    /// whose summary keeps no register. A subagent is not reminded: its report is read by an
    /// agent.
    fn add_style_note(&mut self, on_event: &mut (dyn FnMut(Event) + Send)) {
        if self.context.depth > 0 || !matches!(self.messages.last(), Some(Message::User { .. })) {
            return;
        }
        let live = self.live();
        let current = live.style.clone().unwrap_or_default();
        let seen = self.style_seen.replace(current.clone());
        let Some(reminder) = live.style_reminder.as_deref() else {
            return;
        };
        // `seen` is `None` at the first boundary: the system prompt carries the style then, and
        // a long resumed conversation is due a reminder by the stride.
        let switched = seen.is_some_and(|seen| seen != current);
        // A cut (micro-compaction) keeps the register, so only growth, runs, a compaction or a
        // switch bring the style back.
        let due = reminder::due(
            self.style_shown,
            compact::weight(&self.messages),
            self.style_every_bytes,
            self.style_runs,
            self.style_every_runs,
        );
        // The model has not replied since the last note (a refused request, a retry): a second
        // one would only pile up in the conversation.
        if !switched && self.style_note_pending() {
            return;
        }
        let text = if switched {
            format!(
                "The operator changed the response style. Your earlier replies in this \
                 conversation were written in the previous style; do not copy them. From this \
                 reply on: {reminder}"
            )
        } else if due {
            format!("Style reminder: {reminder}")
        } else {
            return;
        };
        self.send_style_note(text, on_event);
    }

    /// Whether a style note already stands after the last reply of the model.
    fn style_note_pending(&self) -> bool {
        self.messages
            .iter()
            .rev()
            .take_while(|message| matches!(message, Message::User { .. }))
            .any(|message| {
                matches!(message, Message::User { content }
                    if content.iter().any(|block| matches!(block,
                        ContentBlock::Note { source, .. } if source == "style")))
            })
    }

    /// Appends the style note and notes when the style was last shown.
    fn send_style_note(&mut self, text: String, on_event: &mut (dyn FnMut(Event) + Send)) {
        self.style_shown = Shown::At(compact::weight(&self.messages));
        self.style_runs = 0;
        self.append(
            Message::User {
                content: vec![ContentBlock::Note {
                    source: "style".to_owned(),
                    text,
                    turn: true,
                }],
            },
            on_event,
        );
    }

    /// The model has answered. Before the run ends, waits a bounded time for the reports
    /// promised about it, such as the language server's verdict on the last edit. When one is
    /// urgent and the run `may_continue`, the reports go in as notes and the run goes on, so the
    /// model hears about errors it just made: returns `true`. Otherwise what came is shown to
    /// the operator only.
    async fn wrap_up(
        &mut self,
        may_continue: bool,
        on_event: &mut (dyn FnMut(Event) + Send),
    ) -> bool {
        let awaited = self.context.inbox.awaited();
        if !awaited.is_empty() {
            self.emit(Event::Awaiting { sources: awaited }, on_event);
            let cancel = self.context.cancel.clone();
            self.context.inbox.settle(LATE_WAIT, &cancel).await;
        }
        let late = self.context.inbox.collect();
        let going_on = may_continue && !self.context.cancel.is_cancelled();
        // Words the operator sent while the last reply streamed: the run goes on so the model
        // answers them now, rather than leaving them for the next prompt to come after.
        let steered = going_on && self.context.has_steers();
        if late.is_empty() {
            return steered;
        }
        let urgent = late.iter().any(|late| late.report.urgent);
        if going_on && (urgent || steered) {
            self.append_late(late, on_event);
            return true;
        }
        for late in late {
            self.emit(
                Event::Notice(format!("{}: {}", late.source, late.report.text)),
                on_event,
            );
        }
        false
    }

    /// Before the prompt, so the new request stays verbatim rather than summarized: a compaction
    /// asked for while the last run was ending, or a full context.
    async fn compact_before_prompt(
        &mut self,
        outcome: &mut RunOutcome,
        on_event: &mut (dyn FnMut(Event) + Send),
    ) {
        self.micro_compact(false, on_event);
        let asked = self.context.take_compaction();
        if (asked.is_some() && self.can_compact()) || self.should_compact() {
            let reason = if asked.is_some() {
                CompactReason::Asked
            } else {
                CompactReason::Full
            };
            let usage = self
                .compact(&self.specs(), false, reason, asked.as_deref(), on_event)
                .await;
            add_usage(&mut outcome.usage, usage);
        }
    }

    /// The text of the last reply, as the model wrote it.
    fn last_reply_text(&self) -> String {
        self.messages
            .iter()
            .rev()
            .find_map(|message| match message {
                Message::Assistant { content } => Some(
                    content
                        .iter()
                        .filter_map(|block| match block {
                            ContentBlock::Text { text } => Some(text.as_str()),
                            _ => None,
                        })
                        .collect::<Vec<_>>()
                        .join(""),
                ),
                Message::User { .. } => None,
            })
            .unwrap_or_default()
    }

    /// When this agent's last reply is the report another agent reads, and it carries no text,
    /// says so and returns the note to send back. A main agent, or a reply with text, returns
    /// `None`.
    fn nudge_missing_report(&self) -> Option<String> {
        self.config.report.as_ref()?;
        let text = self.last_reply_text();
        if !text.trim().is_empty() {
            return None;
        }
        Some(REPORT_NOTE.to_owned())
    }

    /// When the todo list the model keeps still has items that are not done, says so to it as a
    /// note listing them, and returns `true`: the run goes on. A list that is finished, or none,
    /// leaves the run to end.
    fn nudge_open_todos(&mut self, on_event: &mut (dyn FnMut(Event) + Send)) -> bool {
        let Some(mind) = self.mind.as_ref().map(Arc::clone) else {
            return false;
        };
        let open: Vec<String> = mind
            .open_todos()
            .into_iter()
            .map(|text| format!("- {text}"))
            .collect();
        if open.is_empty() {
            return false;
        }
        let text = format!(
            "Your todo list still has {} item{} not done:\n{}\nFinish them, or update the list \
             (`todo`) to mark what is done and say in your reply what blocks the rest or needs \
             the operator.",
            open.len(),
            if open.len() == 1 { "" } else { "s" },
            open.join("\n")
        );
        self.append(
            Message::User {
                content: vec![ContentBlock::Note {
                    source: "todos".to_owned(),
                    text,
                    turn: true,
                }],
            },
            on_event,
        );
        true
    }

    /// Whether the model has done something about a refused stop: made a tool call, or said
    /// something it has not said before. Restating the same position with no call is how a model
    /// outlasts a check it does not agree with, and it is what ends the run as refused.
    fn answers_the_refusal(&self, calls: &[ToolCall], refusals: &[String]) -> bool {
        if !calls.is_empty() {
            return true;
        }
        let now = reply_words(&self.last_reply_text());
        !now.is_empty() && !refusals.contains(&now)
    }

    /// Asks the watcher and `before_stop` hooks whether the run may end. A repair goes to the
    /// model as a voice note, and a hook refusal as the operator's own note; both return `true`.
    async fn refuse_stop(
        &mut self,
        watch_repair: Option<String>,
        on_event: &mut (dyn FnMut(Event) + Send),
    ) -> bool {
        if let Some(text) = watch_repair {
            self.emit(Event::VoiceRepair, on_event);
            self.append_watch_thinking(&text);
            self.append_watch_note(text, on_event);
            return true;
        }
        let hooks = self.hooks.clone();
        let mut said = Vec::new();
        for hook in &hooks {
            match hook.before_stop().await {
                Check::Say(text) => said.push(text),
                Check::Failed(why) => self.emit(Event::Notice(format!("hook: {why}")), on_event),
                Check::Pass | Check::Later(_) => {}
            }
        }
        if said.is_empty() {
            return false;
        }
        self.hook_refused = true;
        self.append(
            Message::User {
                content: vec![ContentBlock::Note {
                    source: "hook".to_owned(),
                    text: format!(
                        "A hook of the user's will not let the run end yet: {}",
                        said.join("\n\n")
                    ),
                    turn: true,
                }],
            },
            on_event,
        );
        true
    }

    /// Exact recorder evidence when available, otherwise the mind's heuristic fallback.
    async fn current_change_evidence(&self) -> Option<evidence::ChangeEvidence> {
        for hook in &self.hooks {
            if let Some(evidence) = hook.change_evidence_since(self.run_start_revision).await {
                return Some(evidence);
            }
        }
        self.mind
            .as_ref()
            .and_then(|mind| mind.change_evidence_since(self.run_start_revision))
    }

    /// Runs the bounded evidence and independent-review acceptance policy. Existing hooks and
    /// armed goals have already had their say; this stage never overrides their red verdict.
    #[expect(
        clippy::too_many_lines,
        reason = "one acceptance decision flows through evidence, review and bounded correction in order"
    )]
    async fn deliberate_acceptance(
        &mut self,
        usage: &mut Usage,
        on_event: &mut (dyn FnMut(Event) + Send),
    ) -> DeliberationStep {
        if self.context.cancel.is_cancelled() {
            return DeliberationStep::Cancelled;
        }
        let evidence = self.current_change_evidence().await;
        match self.deliberation.before_accept(evidence.as_ref()) {
            deliberation::Acceptance::Pass => DeliberationStep::End,
            deliberation::Acceptance::Correct(text) => {
                if let Some(mind) = &self.mind {
                    mind.reopen_goal();
                }
                self.emit(
                    Event::Deliberation(deliberation::DeliberationEvent {
                        trigger: "acceptance".to_owned(),
                        action: "correct".to_owned(),
                        revision: evidence.as_ref().map_or(0, |evidence| evidence.revision),
                        model: None,
                    }),
                    on_event,
                );
                self.append(
                    Message::User {
                        content: vec![ContentBlock::Note {
                            source: "deliberation".to_owned(),
                            text,
                            turn: true,
                        }],
                    },
                    on_event,
                );
                DeliberationStep::Go
            }
            deliberation::Acceptance::Refuse(reason) => {
                self.emit(
                    Event::Deliberation(deliberation::DeliberationEvent {
                        trigger: "acceptance".to_owned(),
                        action: "refuse".to_owned(),
                        revision: evidence.as_ref().map_or(0, |evidence| evidence.revision),
                        model: None,
                    }),
                    on_event,
                );
                on_event(Event::Notice(reason));
                DeliberationStep::Refused
            }
            deliberation::Acceptance::Review { revision } => {
                let Some(evidence) = evidence else {
                    return DeliberationStep::End;
                };
                let model = self.advisor.as_ref().map_or_else(
                    || self.config.model.clone(),
                    |advisor| advisor.id().to_owned(),
                );
                self.emit(
                    Event::Deliberation(deliberation::DeliberationEvent {
                        trigger: "acceptance".to_owned(),
                        action: "review".to_owned(),
                        revision,
                        model: Some(model),
                    }),
                    on_event,
                );
                let (verdict, review_usage) = self
                    .run_automatic_review(revision, &evidence, on_event)
                    .await;
                add_usage(usage, review_usage);
                if self.context.cancel.is_cancelled() {
                    return DeliberationStep::Cancelled;
                }
                match verdict {
                    deliberation::ReviewVerdict::Accept { notes } => {
                        self.emit(
                            Event::Deliberation(deliberation::DeliberationEvent {
                                trigger: "acceptance".to_owned(),
                                action: "accept".to_owned(),
                                revision,
                                model: None,
                            }),
                            on_event,
                        );
                        if !notes.is_empty() {
                            on_event(Event::Notice(format!(
                                "independent review observations:\n{}",
                                deliberation::review_notes(&notes)
                            )));
                        }
                        DeliberationStep::End
                    }
                    deliberation::ReviewVerdict::Inconclusive(reason) => {
                        self.emit(
                            Event::Deliberation(deliberation::DeliberationEvent {
                                trigger: "acceptance".to_owned(),
                                action: "inconclusive".to_owned(),
                                revision,
                                model: None,
                            }),
                            on_event,
                        );
                        on_event(Event::Notice(format!(
                            "independent review was inconclusive: {reason}"
                        )));
                        DeliberationStep::End
                    }
                    deliberation::ReviewVerdict::Revise(findings) => {
                        self.emit(
                            Event::Deliberation(deliberation::DeliberationEvent {
                                trigger: "acceptance".to_owned(),
                                action: "revise".to_owned(),
                                revision,
                                model: None,
                            }),
                            on_event,
                        );
                        if !self.deliberation.take_review_correction() {
                            on_event(Event::Notice(
                                "independent review found blockers after the correction budget was \
                                 exhausted"
                                    .to_owned(),
                            ));
                            return DeliberationStep::Refused;
                        }
                        if let Some(mind) = &self.mind {
                            mind.reopen_goal();
                        }
                        self.append(
                            Message::User {
                                content: vec![ContentBlock::Note {
                                    source: "deliberation".to_owned(),
                                    text: deliberation::review_correction(&findings),
                                    turn: true,
                                }],
                            },
                            on_event,
                        );
                        DeliberationStep::Go
                    }
                }
            }
        }
    }

    /// A goal's check runs at the point the model would stop, while the operator has not
    /// cancelled the run.
    async fn advance_goal(
        &mut self,
        usage: Usage,
        elapsed: Duration,
        on_event: &mut (dyn FnMut(Event) + Send),
    ) -> GoalStep {
        self.continue_goal(usage, elapsed, on_event).await
    }

    /// The model would stop: a goal with a check that is due is run here, through the shell
    /// `bash` uses, and its proof decides what happens. A met goal ends the run; one that is not
    /// met, with bounds left, goes on from the evidence; one at its bound ends with a notice.
    /// The goal becomes active before its check runs, so a run that is later cancelled around it
    /// keeps it, for `/goal resume`.
    async fn continue_goal(
        &mut self,
        usage: Usage,
        elapsed: Duration,
        on_event: &mut (dyn FnMut(Event) + Send),
    ) -> GoalStep {
        let Some(mind) = self.mind.as_ref().map(Arc::clone) else {
            return GoalStep::End;
        };
        match mind.goal_loop(elapsed, usage.input + usage.output) {
            goal::Loop::Idle => GoalStep::End,
            goal::Loop::Stop { notice } => {
                if let Some(goal) = mind.goal_event() {
                    self.emit(Event::Goal(goal), on_event);
                }
                if let Some(notice) = notice {
                    self.emit(Event::Notice(notice), on_event);
                }
                GoalStep::End
            }
            goal::Loop::Check {
                command,
                expect,
                timeout,
                round,
            } => {
                let check = goal::Check {
                    command,
                    expect: expect.clone(),
                    timeout,
                };
                let evidence = self.run_check(&check, round, on_event).await;
                // A cancel is the operator's, not the goal's: it stays active for `/goal resume`,
                // so the check's inconclusive result is not applied.
                if self.context.cancel.is_cancelled() {
                    return GoalStep::Cancelled;
                }
                // The check's passing is the proof; the mind adds its own gate, that nothing the
                // run changed is left unverified.
                match mind.checked(evidence) {
                    LoopOutcome::Stop(end) => {
                        // The mind has applied the evidence: its goal is as it now stands.
                        if let Some(goal) = end.goal.or_else(|| mind.goal_event()) {
                            self.emit(Event::Goal(goal), on_event);
                        }
                        if let Some(notice) = end.notice {
                            self.emit(Event::Notice(notice), on_event);
                        }
                        GoalStep::End
                    }
                    LoopOutcome::Next(note) => {
                        if let Some(goal) = mind.goal_event() {
                            self.emit(Event::Goal(goal), on_event);
                        }
                        if self.context.cancel.is_cancelled() {
                            return GoalStep::Cancelled;
                        }
                        self.append(
                            Message::User {
                                content: vec![ContentBlock::Note {
                                    source: note.source,
                                    text: note.text,
                                    turn: note.turn,
                                }],
                            },
                            on_event,
                        );
                        GoalStep::Go
                    }
                }
            }
        }
    }

    /// Runs `check` through the same tool `bash` is, in this agent's sandbox and under its
    /// policy, and says what it showed. A check that cannot run, needs approval or times out is
    /// no pass: its evidence says so. For a caller that checks a unit of work, such as a flow.
    pub async fn check_command(&self, check: &goal::Check) -> goal::Evidence {
        self.run_check(check, 0, &mut |_| {}).await
    }

    /// Runs a goal's check through the same tool `bash` is, in the same sandbox, so it sees the
    /// workspace as the agent does. A check that cannot run, or times out, is no pass: its
    /// evidence says so and it keeps no exit code.
    async fn run_check(
        &self,
        check: &goal::Check,
        round: u32,
        on_event: &mut (dyn FnMut(Event) + Send),
    ) -> goal::Evidence {
        let at = now_ms();
        let tools = self.all_tools();
        let Some(shell) = tools.into_iter().find(|tool| tool.spec().name == "bash") else {
            return inconclusive(
                at,
                round,
                "the session has no `bash` tool to run the check with",
            );
        };
        let name = shell.spec().name;
        let input = serde_json::json!({
            "command": check.command,
            "timeout": check.timeout,
            "description": "the goal's check",
        });
        let Ok(access) = shell.access(&input, &self.context) else {
            return inconclusive(
                at,
                round,
                "the goal's check has arguments the shell cannot take",
            );
        };
        if !matches!(self.context.policy.decide(&access), Decision::Allow) {
            return inconclusive(
                at,
                round,
                &format!(
                    "`{}` needs approval, which a check cannot ask for; allow it first",
                    check.command
                ),
            );
        }
        let call = ToolCall {
            id: format!("goal-{round}"),
            name,
            input,
            input_error: None,
        };
        let summary = format!("check · {}", check.command);
        for hooks in &self.hooks {
            hooks.before_run(&call).await;
        }
        self.emit(
            Event::ToolStarted {
                id: call.id.clone(),
                name: call.name.clone(),
                summary: summary.clone(),
            },
            on_event,
        );
        let started = Instant::now();
        let timeout = Duration::from_secs(check.timeout);
        // The check keeps the session's cancel token, so Ctrl+C stops it as it stops any tool.
        let outcome = tokio::select! {
            result = tokio::time::timeout(timeout, shell.run(call.input.clone(), &self.context)) => {
                result.unwrap_or_else(|_| {
                    Outcome::error(format!(
                        "Timed out after {} s; the goal's check and its processes were stopped.",
                        timeout.as_secs()
                    ))
                })
            }
            () = self.context.cancel.cancelled() => {
                Outcome::error("Cancelled by the user while running.")
            }
        };
        self.emit(
            Event::ToolFinished {
                id: call.id.clone(),
                name: call.name.clone(),
                outcome: outcome.clone(),
                elapsed: started.elapsed(),
                saved: None,
            },
            on_event,
        );
        let finished = Finished {
            call: &call,
            summary: &summary,
            ran: true,
            changes_files: true,
            outcome: &outcome,
        };
        for hooks in &self.hooks {
            hooks.finished(finished).await;
        }
        evidence(check, at, round, &outcome)
    }

    /// Adds what arrived late as one message of notes, each named by its source.
    fn append_late(&mut self, late: Vec<Late>, on_event: &mut (dyn FnMut(Event) + Send)) {
        if late.is_empty() {
            return;
        }
        let content = late
            .into_iter()
            .map(|late| ContentBlock::Note {
                source: late.source,
                text: late.report.text,
                // Part of the conversation, like the result it follows up on.
                turn: false,
            })
            .collect();
        self.append(Message::User { content }, on_event);
    }

    /// Whether the context is over the limit and the conversation can be compacted: it has
    /// grown since the last compaction, and no tool call is waiting for its result.
    /// Replaces the conversation with a summary now, as when it grows too long, and returns the
    /// summarizing request's usage. Does nothing, returning `None`, when there is too little to
    /// summarize or a call still waits for its result.
    /// `focus` says what the summary should keep, in the operator's words.
    pub async fn compact_now(
        &mut self,
        focus: Option<&str>,
        on_event: &mut (dyn FnMut(Event) + Send),
    ) -> Option<Usage> {
        if !self.can_compact() {
            return None;
        }
        let specs = self.specs();
        Some(
            self.compact(&specs, false, CompactReason::Manual, focus, on_event)
                .await,
        )
    }

    /// A request failed with `error`. When the provider refused it as too big for the window,
    /// which the estimate behind `compact_at` missed, compacts and returns the summary request's
    /// usage, so the caller can ask again. Otherwise returns the error.
    ///
    /// It compacts once per refused request: `reacted` is set when it does, and a second refusal
    /// after a summary means the summary itself does not fit, which asking again would repeat.
    async fn recover_from_refusal(
        &mut self,
        error: Error,
        reacted: &mut bool,
        on_event: &mut (dyn FnMut(Event) + Send),
    ) -> Result<Usage, Error> {
        if !error.is_context_overflow() || *reacted || !self.can_compact() {
            return Err(error);
        }
        // What was refused is measured before anything is cut from it.
        let refused = self.refused(&error, Recovery::Shed);
        // Old images first, then old tool results: cheaper than a summary, and the conversation
        // stays as it was. A second refusal finds nothing more to clear and goes on to the
        // summary.
        let cut_images = self.stub_old_images(true);
        let cut_results = self.micro_compact(true, on_event);
        if cut_images || cut_results {
            self.emit(Event::Refused(refused), on_event);
            let notice = if cut_results {
                "the provider says the conversation is too long; cleared old tool results"
            } else {
                "the provider says the conversation is too long; left out old images"
            };
            self.emit(Event::Notice(notice.to_owned()), on_event);
            return Ok(Usage::default());
        }
        *reacted = true;
        self.emit(
            Event::Refused(RefusedEvent {
                recovery: Recovery::Compact,
                ..refused.clone()
            }),
            on_event,
        );
        let notice = "the provider says the conversation is too long; compacting it";
        self.emit(Event::Notice(notice.to_owned()), on_event);
        let specs = self.specs();
        let before = self.compactions;
        let usage = self
            .compact(&specs, true, CompactReason::Overflow, None, on_event)
            .await;
        // A request refused for its bytes and a summary that could not shrink them: asking
        // again would send the same body.
        if self.compactions == before
            && error.is_payload_too_large()
            && !self.context.cancel.is_cancelled()
        {
            self.emit(
                Event::Refused(RefusedEvent {
                    recovery: Recovery::GaveUp,
                    ..refused
                }),
                on_event,
            );
            return Err(self.too_big(error));
        }
        Ok(usage)
    }

    /// What `messages` weigh, as a request.
    fn size_of(messages: &[Message]) -> RequestSize {
        let (images, image_bytes) = compact::image_bytes(messages);
        RequestSize {
            text_bytes: compact::weight(messages),
            images,
            image_bytes,
        }
    }

    /// The refusal `error` was, and what `recovery` the harness chose, for [`Event::Refused`].
    fn refused(&self, error: &Error, recovery: Recovery) -> RefusedEvent {
        let (status, kind) = error_status_kind(error);
        RefusedEvent {
            status,
            kind,
            payload_too_large: error.is_payload_too_large(),
            size: Self::size_of(&self.sendable()),
            prompt_tokens: self.prompt_tokens,
            recovery,
        }
    }

    /// `error`, a refusal for the request's size, with what the request weighed said in it.
    fn too_big(&self, error: Error) -> Error {
        let RequestSize {
            text_bytes: text,
            images,
            image_bytes,
        } = Self::size_of(&self.sendable());
        match error {
            Error::Api(mut api) => {
                api.message = format!(
                    "{} (the request held about {text} bytes of text and {images} image{} of \
                     {image_bytes} bytes, and could not be made smaller; start a new session or \
                     drop the images)",
                    api.message,
                    if images == 1 { "" } else { "s" }
                );
                Error::Api(api)
            }
            other => other,
        }
    }

    /// Asks the operator, because the run has cost `spent` dollars, whether to go on. Only a
    /// yes keeps it going: a question put aside is not a reason to spend more.
    async fn operator_stops_at(&self, spent: f64) -> bool {
        let question = Question {
            question: format!("This run has cost ${spent:.2} so far. Go on?"),
            header: "Cost".to_owned(),
            options: vec![
                Choice {
                    label: "Go on".to_owned(),
                    description: "carry on; asked again at the next step".to_owned(),
                },
                Choice {
                    label: "Stop".to_owned(),
                    description: "end the run here".to_owned(),
                },
            ],
            multi_select: false,
        };
        match self.context.asker.questions(&[question]).await {
            Answers::Given(answers) => !matches!(
                answers.first(),
                Some(Answer::Chose(chosen)) if chosen.first().is_some_and(|label| label == "Go on")
            ),
            Answers::Dismissed | Answers::Unanswered(_) => true,
        }
    }

    /// Replaces the images of replies older than [`IMAGE_KEEP_REPLIES`] with a note each (all but
    /// the newest turn's, with `urgent`). Returns whether any was replaced. Silent: `/context`
    /// says how many are left out, and a refused request's notice says it did.
    ///
    /// Pictures weigh little in tokens and most in bytes, so this is not held to the token
    /// threshold of [`Agent::micro_compact`], nor switched off with it: a request can be
    /// refused for its size at a fraction of the window, and a model has no use for a picture
    /// it answered about two replies ago.
    fn stub_old_images(&mut self, urgent: bool) -> bool {
        // A model that takes no images is sent none: there is nothing to shed.
        if !self.takes_images {
            return false;
        }
        let keep = if urgent { 1 } else { IMAGE_KEEP_REPLIES };
        let Some(trim) = compact::plan_images(&self.messages, &self.micro, keep) else {
            return false;
        };
        self.micro.images_through = trim.through;
        // The replies before this point were written to a conversation that has changed.
        self.micro.through = self.messages.len();
        true
    }

    /// Clears old tool results when the prompt has grown to `micro_percent` of `compact_at` (or at
    /// once, with `urgent`, keeping fewer rounds), so a long run goes on without a summary. Returns
    /// whether anything was cleared.
    fn micro_compact(&mut self, urgent: bool, on_event: &mut (dyn FnMut(Event) + Send)) -> bool {
        let live = self.live();
        if live.micro_percent == 0 {
            return false;
        }
        if !urgent {
            let Some(limit) = self.compact_limit(&live) else {
                return false;
            };
            if self.prompt_tokens < limit / 100 * u64::from(live.micro_percent) {
                return false;
            }
        }
        let keep = if urgent {
            (live.micro_keep / 2).max(2)
        } else {
            live.micro_keep
        };
        let Some(trim) = compact::plan_micro(
            &self.messages,
            &self.micro,
            keep,
            compact::MICRO_FLOOR_BYTES,
        ) else {
            return false;
        };
        self.micro.ids.extend(trim.ids.iter().cloned());
        self.micro.through = trim.through;
        // About four bytes to a token: the next reply reports the real size.
        let freed = u64::try_from(trim.bytes / 4).unwrap_or(u64::MAX);
        self.prompt_tokens = self.prompt_tokens.saturating_sub(freed);
        self.emit(
            Event::Trimmed {
                cleared: trim.ids.len(),
                ids: trim.ids,
                bytes: trim.bytes,
            },
            on_event,
        );
        true
    }

    fn should_compact(&self) -> bool {
        self.compact_limit(&self.live())
            .is_some_and(|limit| self.prompt_tokens >= limit)
            && self.can_compact()
    }

    /// Where this agent compacts: the operator's live setting for the main agent, and for a
    /// subagent the limit of its own model, which its spawner resolved. A subagent shares the
    /// live record with its parent, so reading it there would give it the parent's window.
    const fn compact_limit(&self, live: &Live) -> Option<u64> {
        if self.context.depth == 0 {
            live.compact_at
        } else {
            self.config.compact_at
        }
    }

    /// Whether there is a conversation to summarize, with no call waiting for its result.
    fn can_compact(&self) -> bool {
        self.messages.len() >= 2 && unanswered_calls(&self.messages).is_none()
    }

    /// Collects `before_compact` outputs; hook failures are notices and never stop compaction.
    async fn keep_for_compact(
        &self,
        reason: CompactReason,
        on_event: &mut (dyn FnMut(Event) + Send),
    ) -> Vec<String> {
        let info = CompactInfo {
            reason,
            tokens: self.prompt_tokens,
            limit: self.compact_limit(&self.live()),
            messages: self.messages.len(),
        };
        let mut keep = Vec::new();
        for hook in &self.hooks {
            match hook.before_compact(info).await {
                Check::Say(text) => keep.push(text),
                Check::Failed(why) => self.emit(
                    Event::Notice(format!("a before_compact hook failed: {why}")),
                    on_event,
                ),
                Check::Pass | Check::Later(_) => {}
            }
        }
        keep
    }

    async fn hook_notes_for(
        &self,
        source: &str,
        event: HookContext,
        on_event: &mut (dyn FnMut(Event) + Send),
    ) -> Vec<ContentBlock> {
        let workspace = self.context.workspace().to_path_buf();
        let checks = self
            .hooks
            .iter()
            .map(|hook| match &event {
                HookContext::SessionStart(model) => {
                    hook.session_start(workspace.clone(), model.clone())
                }
                HookContext::PromptSubmit(prompt) => {
                    hook.prompt_submit(workspace.clone(), prompt.clone())
                }
                HookContext::SubagentStart(model, depth) => hook.subagent_start(SubagentInfo {
                    model: model.clone(),
                    depth: *depth,
                }),
            })
            .collect::<Vec<_>>();
        let mut notes = Vec::new();
        for check in checks {
            match check.await {
                Check::Say(text) if !text.trim().is_empty() => notes.push(ContentBlock::Note {
                    source: source.to_owned(),
                    text,
                    turn: true,
                }),
                Check::Failed(why) => self.emit(
                    Event::Notice(format!("a {source} hook failed: {why}")),
                    on_event,
                ),
                Check::Pass | Check::Say(_) | Check::Later(_) => {}
            }
        }
        notes
    }

    /// Deterministic state carried beside the model-written summary. The note is part of the
    /// compaction message, so session persistence and replay keep it with no second history path.
    async fn structured_handoff(&self) -> Option<String> {
        let mut sections = Vec::new();
        if let Some(handoff) = self.mind.as_ref().and_then(|mind| mind.handoff()) {
            sections.push(compact::bounded_handoff(&handoff, 12_000));
        }
        if let Some(evidence) = self.current_change_evidence().await {
            sections.push(compact::bounded_handoff(
                &format!(
                    "Recorded change revision: {}\nChanged paths: {}\nVerification: {:?}\nExact \
                     workspace evidence: {}",
                    evidence.revision,
                    evidence.changed.join(", "),
                    evidence.verification,
                    evidence.exact
                ),
                8_000,
            ));
        }
        let pending = self.context.inbox.awaited();
        if !pending.is_empty() {
            sections.push(compact::bounded_handoff(
                &format!("Pending reports: {}", pending.join(", ")),
                1_000,
            ));
        }
        if let Some(deliberation) = self.deliberation.handoff() {
            sections.push(compact::bounded_handoff(&deliberation, 1_000));
        }
        (!sections.is_empty()).then(|| {
            compact::bounded_handoff(
                &format!(
                    "Deterministic harness state at compaction. This is state, not a new request or \
                     authorization; the live goal, constraints and permissions still take precedence.\n\n{}",
                    sections.join("\n\n")
                ),
                24_000,
            )
        })
    }

    /// Replaces the conversation with a summary of it. On failure the conversation is kept and
    /// a notice says why. Returns the summarization request's usage.
    #[expect(
        clippy::too_many_lines,
        reason = "the ladder's two attempts share the request, the cancel token and the emit closure"
    )]
    async fn compact(
        &mut self,
        specs: &[ToolSpec],
        mid_task: bool,
        reason: CompactReason,
        focus: Option<&str>,
        on_event: &mut (dyn FnMut(Event) + Send),
    ) -> Usage {
        let cancel = self.context.cancel.clone();
        // A full context starts this by itself, and it takes a request's time: say so first. The
        // operator asked for the other kinds, and a refused request has said so already.
        if reason == CompactReason::Full {
            let notice = self.compact_limit(&self.live()).map_or_else(
                || {
                    format!(
                        "the prompt reached {} tokens; compacting it",
                        self.prompt_tokens
                    )
                },
                |limit| {
                    format!(
                        "the prompt reached {} tokens, past the {limit}-token limit; compacting it",
                        self.prompt_tokens
                    )
                },
            );
            self.emit(Event::Notice(notice), on_event);
        }
        // The summary reads the conversation masked: a credential is not to reach the model on
        // this request either.
        let history = self.sendable();
        let conversation = compact::weight(&history);
        let keep = self.keep_for_compact(reason, on_event).await;
        // The ladder: the whole conversation first, which reads the prompt cache; when that does
        // not fit the window either, once more with old tool results cut and reasoning dropped.
        let mut result = None;
        // What the last attempt carried: the pruned copy has no images, so a failure with the
        // text alone is told from one with the pictures.
        let mut attempted = RequestSize::default();
        for pruned in [false, true] {
            let messages = if pruned {
                compact::prune(history.clone())
            } else {
                history.clone()
            };
            attempted = Self::size_of(&messages);
            let request = Request {
                model: self.config.model.clone(),
                system: self.request_system(),
                messages: compact::request_messages(messages, focus, &keep),
                tools: specs.to_vec(),
                max_tokens: self.config.max_tokens,
                default_max_tokens: None,
            };
            // The summary is not shown, but what the headers say about limits still counts.
            let mut limits = |event: StreamEvent| {
                if matches!(event, StreamEvent::Quota(_)) {
                    on_event(Event::Model(event));
                }
            };
            let attempt = tokio::select! {
                attempt = self.model.stream(&request, &mut limits) => attempt,
                () = cancel.cancelled() => return Usage::default(),
            };
            let overflowed = attempt
                .as_ref()
                .err()
                .is_some_and(prometheus_ai::Error::is_context_overflow);
            result = Some(attempt);
            if !overflowed {
                break;
            }
            if !pruned {
                self.emit(
                    Event::Notice(
                        "the summary request did not fit the context window either; trying again \
                         with old tool results cut"
                            .to_owned(),
                    ),
                    on_event,
                );
            }
        }
        let result = result.expect("the ladder makes at least one attempt");
        let response = match result {
            Ok(response) => response,
            Err(error) => {
                let (status, kind) = error_status_kind(&error);
                self.emit(
                    Event::CompactionFailed(CompactionFailedEvent {
                        outcome: CompactionFailure::Failed,
                        status,
                        kind,
                        size: attempted,
                    }),
                    on_event,
                );
                self.emit(
                    Event::Notice(format!(
                        "compaction failed ({error}); continuing with the full conversation"
                    )),
                    on_event,
                );
                return Usage::default();
            }
        };
        let summary = match (&response.stop_reason, compact::extract(&response.text())) {
            (
                StopReason::EndTurn | StopReason::StopSequence | StopReason::ToolUse,
                Some(summary),
            ) => summary,
            (reason, _) => {
                self.emit(
                    Event::CompactionFailed(CompactionFailedEvent {
                        outcome: CompactionFailure::NoSummary,
                        status: None,
                        kind: String::new(),
                        size: attempted,
                    }),
                    on_event,
                );
                self.emit(
                    Event::Notice(format!(
                        "compaction produced no usable summary (it ended with `{reason}`); \
                         continuing with the full conversation"
                    )),
                    on_event,
                );
                return response.usage;
            }
        };
        if !compact::reduces(summary.len(), conversation) {
            self.emit(
                Event::CompactionFailed(CompactionFailedEvent {
                    outcome: CompactionFailure::NotReduced,
                    status: None,
                    kind: String::new(),
                    size: attempted,
                }),
                on_event,
            );
            self.emit(
                Event::Notice(format!(
                    "the summary ({} bytes) is not much smaller than the conversation ({conversation} \
                     bytes); continuing with the full conversation",
                    summary.len()
                )),
                on_event,
            );
            return response.usage;
        }
        let handoff = self.structured_handoff().await;
        let mut message = compact::summary_message(&summary, mid_task);
        if let (Some(handoff), Message::User { content }) = (handoff, &mut message) {
            content.push(ContentBlock::Note {
                source: "handoff".to_owned(),
                text: handoff,
                turn: false,
            });
        }
        let info = CompactedInfo {
            reason,
            replaced: self.messages.len(),
            summary_bytes: summary.len(),
        };
        self.emit(
            Event::Compacted {
                message: message.clone(),
                replaced: self.messages.len(),
                prompt_tokens: self.prompt_tokens,
                usage: response.usage,
            },
            on_event,
        );
        self.messages = vec![message];
        self.compactions = self.compactions.saturating_add(1);
        self.prompt_tokens = 0;
        // What the notes said went with the messages: they are given again when touched again.
        if let Some(notes) = &self.path_notes {
            notes.reset();
        }
        // The summary keeps no register: style is due at the next boundary.
        self.style_shown = Shown::Lost;
        self.tips_shown = None;
        if let Some(watch) = &self.watch {
            watch
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .compacted();
        }
        self.micro = compact::Micro::default();
        self.context.dev.bump();
        for hooks in &self.hooks {
            if let Check::Failed(why) = hooks.after_compact(info).await {
                self.emit(
                    Event::Notice(format!("an after_compact hook failed: {why}")),
                    on_event,
                );
            }
        }
        response.usage
    }

    /// Adds a final message to the conversation and reports it.
    fn append(&mut self, message: Message, on_event: &mut (dyn FnMut(Event) + Send)) {
        self.emit(Event::Appended(message.clone()), on_event);
        self.messages.push(message);
    }

    /// Reports `event` to the mind, then to the caller.
    fn emit(&self, event: Event, on_event: &mut (dyn FnMut(Event) + Send)) {
        if let Some(mind) = &self.mind {
            mind.observe(&event);
        }
        on_event(event);
    }

    /// Appends what the operator steered while the agent worked, before the next request. A
    /// steer never interrupts a reply, which cannot be amended; it lands at the boundary
    /// between rounds, and is announced so a conversation that never pauses is still visible.
    ///
    /// Several steers that arrive in one boundary are one message, in the order they were sent,
    /// each still announced by its own id: the operator wrote them as a stream, and the model
    /// answers once, not once for each.
    fn take_steers(&mut self, on_event: &mut (dyn FnMut(Event) + Send)) {
        let mut content: Vec<ContentBlock> = Vec::new();
        for (id, blocks) in self.context.take_steers() {
            let text = steered_text(&blocks);
            // A secret the operator pasted is taken out before the model reads it, so what the
            // operator's own screen shows is the masked text as well.
            let (text, found) = secrets::text(&text);
            let mut blocks: Vec<ContentBlock> = if found.is_empty() {
                blocks
            } else {
                // Keep what the operator attached; the text becomes the masked words, once.
                let mut kept = Vec::with_capacity(blocks.len());
                let mut put = false;
                for block in blocks {
                    if matches!(block, ContentBlock::Text { .. }) {
                        if !put {
                            kept.push(ContentBlock::Text { text: text.clone() });
                            put = true;
                        }
                    } else {
                        kept.push(block);
                    }
                }
                kept
            };
            on_event(Event::Steered { id, text });
            // A later steer starts a new paragraph, so its words do not run into the last one's.
            if !content.is_empty()
                && let Some(ContentBlock::Text { text }) = blocks.first_mut()
            {
                text.insert_str(0, "\n\n");
            }
            // The operator is told only when this is the first of the kind, as any mask is.
            if let Some(kind) = self.context.guard.tell(&found) {
                on_event(Event::Notice(secrets_notice(kind)));
            }
            content.extend(blocks);
        }
        if content.is_empty() {
            return;
        }
        // The words stay the operator's own; the note says when they came, so the model
        // finishes the step in hand rather than dropping it, then answers them.
        content.push(ContentBlock::Note {
            source: "operator".to_owned(),
            text: STEER_NOTE.to_owned(),
            turn: true,
        });
        self.append(Message::User { content }, on_event);
    }

    /// Appends the mind's note, if one is due, as its own message after the user's turn. A note
    /// never follows a reply directly: it must not look like the start of a user turn.
    fn add_note(&mut self, on_event: &mut (dyn FnMut(Event) + Send)) {
        if !matches!(self.messages.last(), Some(Message::User { .. })) {
            return;
        }
        let Some(note) = self.mind.as_ref().and_then(|mind| mind.note()) else {
            return;
        };
        let block = ContentBlock::Note {
            source: note.source,
            text: note.text,
            turn: note.turn,
        };
        self.append(
            Message::User {
                content: vec![block],
            },
            on_event,
        );
    }

    /// The tools available now: the agent's own, then the mind's, then those of the sources.
    fn all_tools(&self) -> Vec<Arc<dyn Tool>> {
        let mut tools = self.tools.clone();
        if let Some(mind) = &self.mind {
            tools.extend(mind.tools());
        }
        for source in &self.sources {
            tools.extend(source.tools());
        }
        if !self.filter.is_empty() {
            tools.retain(|tool| self.filter.permits(&tool.spec().name));
        }
        tools
    }

    fn specs(&self) -> Vec<ToolSpec> {
        self.all_tools().iter().map(|tool| tool.spec()).collect()
    }

    #[expect(
        clippy::too_many_lines,
        reason = "one call runs the developer hook, dispatch, masking, tidying and size handling in order"
    )]
    async fn run_call(
        &self,
        tools: &[Arc<dyn Tool>],
        call: &ToolCall,
        nested: tokio::sync::mpsc::UnboundedSender<(String, Event)>,
    ) -> Done {
        let started = Instant::now();
        // A developer may stop the call, or answer it with a made-up result: it never runs.
        let dev = &self.context.dev;
        let mut faked = None;
        if dev.is_on() {
            let point = dev::PausePoint::BeforeTool {
                call: call.id.clone(),
                tool: call.name.clone(),
                input: call.input.clone(),
            };
            if let Some(resume) = dev.pause_tool(point, &self.context.cancel).await {
                faked = resume.result.map(|text| (text, resume.is_error));
            }
            faked = faked.or_else(|| dev.fake(&call.name, &call.input));
        }
        let (mut outcome, mut notices) = if let Some((content, is_error)) = faked {
            let outcome = Outcome {
                content,
                is_error,
                images: Vec::new(),
                exit: None,
            };
            (outcome, vec!["a developer answered this call".to_owned()])
        } else if call.name == code::TOOL && self.scripts.is_some() {
            self.run_code(tools, call, &nested).await
        } else if call.name == advisor::TOOL && self.advisor.is_some() {
            self.run_advised(tools, call, &nested, false).await
        } else {
            self.run_checked(tools, call, &nested).await
        };
        if dev.is_on() {
            let point = dev::PausePoint::AfterTool {
                call: call.id.clone(),
                tool: call.name.clone(),
                result: outcome.content.clone(),
            };
            if let Some(resume) = dev.pause_tool(point, &self.context.cancel).await
                && let Some(text) = resume.result
            {
                outcome.content = text;
                outcome.is_error = resume.is_error;
            }
        }
        // Nothing a tool wrote goes to the model as it is: a credential in it is masked here,
        // before the size limit saves a copy and before anything is tidied around it, so what is
        // saved, shown and sent all say the same. A secret a tool put in an image is out of any
        // masker's reach.
        let (masked, found) = self.context.guard.mask(&outcome.content);
        if !found.is_empty() {
            outcome.content = masked;
            outcome
                .content
                .push_str(&secrets::taken(found.len(), &found));
        }
        if let Some(kind) = self.context.guard.tell(&found) {
            notices.push(secrets_notice(kind));
        }
        // A shell command that failed under the sandbox: the sandbox reports nothing of its own,
        // so say what it was confined to, and let a reader weigh that against the error.
        if outcome.is_error
            && self.ran(&call.id)
            && let Some(confinement) = self.context.policy.confinement()
            && find(tools, &call.name)
                .and_then(|tool| tool.access(&call.input, &self.context).ok())
                .is_some_and(|access| access.command.is_some())
        {
            self.decided(
                call,
                "failed",
                "sandbox",
                confinement,
                "the sandboxed command failed".to_owned(),
            );
        }
        let (outcome, sent, saved) = match find(tools, &call.name) {
            Some(tool) => {
                // What the model reads is tidied where the tool allows it; the size limit is
                // held to that text, and so is the file an oversized one is saved to.
                let tidied = if outcome.is_error {
                    None
                } else {
                    let settings = self.live_mut().tidy;
                    match tidy::tidy(&outcome.content, tool.tidy(&call.input), settings) {
                        std::borrow::Cow::Owned(text) => Some(text),
                        std::borrow::Cow::Borrowed(_) => None,
                    }
                };
                let length = tidied.as_ref().map_or(outcome.content.len(), String::len);
                if tool.saves_large_output() && length > MAX_RESULT_BYTES {
                    let outcome = match tidied {
                        Some(content) => Outcome { content, ..outcome },
                        None => outcome,
                    };
                    let (outcome, saved) = self.save_large(&call.id, outcome).await;
                    (outcome, None, saved)
                } else {
                    (outcome, tidied, None)
                }
            }
            None => (outcome, None, None),
        };
        Done {
            outcome,
            elapsed: started.elapsed(),
            saved,
            sent,
            notices,
            decisions: self.take_decisions(&call.id),
        }
    }

    /// A call checked, run and reported to the hooks and the mind, with the notices the hooks
    /// raised. Oversized output is not saved here: a script's calls get their results whole, and
    /// only what the script prints is held to the limit.
    async fn run_checked(
        &self,
        tools: &[Arc<dyn Tool>],
        call: &ToolCall,
        nested: &tokio::sync::mpsc::UnboundedSender<(String, Event)>,
    ) -> (Outcome, Vec<String>) {
        let mut notices = Vec::new();
        let (mut outcome, ran) = match self.check(tools, call, &mut notices).await {
            Ok(tool) => (self.execute(tool, call, nested.clone()).await, Some(tool)),
            Err(refused) => (refused, None),
        };
        if !self.hooks.is_empty() || self.mind.is_some() {
            let summary =
                find(tools, &call.name).map_or_else(String::new, |tool| tool.summary(&call.input));
            let mut feedback = Vec::new();
            {
                let finished = Finished {
                    call,
                    summary: &summary,
                    ran: ran.is_some(),
                    changes_files: ran.is_some_and(|tool| !tool.is_read_only(&call.input)),
                    outcome: &outcome,
                };
                if let Some(mind) = &self.mind {
                    mind.finished(&finished);
                    // State about the work, added after the result so a weak model reads it
                    // even if it skimmed the body.
                    if ran.is_some()
                        && let Some(footer) = mind.footer(&finished)
                    {
                        feedback.push(footer);
                    }
                }
                for hooks in &self.hooks {
                    hooks.finished(finished).await;
                    if ran.is_some() {
                        match hooks.feedback(finished).await {
                            Check::Pass => {}
                            Check::Say(text) => feedback.push(text),
                            Check::Failed(why) => notices.push(why),
                            // Each promise is kept on its own: two hooks that both have
                            // something to say are both heard.
                            Check::Later(promise) => {
                                self.context
                                    .inbox
                                    .promise(Some(&call.id), promise, Wait::AtEnd);
                            }
                        }
                    }
                }
            }
            if !feedback.is_empty() {
                outcome.content.push_str("\n\n");
                outcome.content.push_str(&feedback.join("\n\n"));
            }
        }
        (outcome, notices)
    }

    /// Runs a `code` call's script. Each call the script makes runs as a call of its own, id
    /// `{call}.{n}`, through [`Self::run_checked`]: the guard, hooks, permission rules and
    /// approval apply to it exactly as to a call the model made, so a script can do nothing its
    /// calls could not. One call runs at a time, in the order the script made them, so writes
    /// keep their order. What the script prints is the result.
    async fn run_code(
        &self,
        tools: &[Arc<dyn Tool>],
        call: &ToolCall,
        nested: &tokio::sync::mpsc::UnboundedSender<(String, Event)>,
    ) -> (Outcome, Vec<String>) {
        let mut notices = Vec::new();
        // The script's own call is checked like any other: hooks and the mind may refuse it.
        if let Err(refused) = self.check(tools, call, &mut notices).await {
            return (refused, notices);
        }
        let Some(source) = call.input.get("source").and_then(serde_json::Value::as_str) else {
            return (
                Outcome::error("Not run: `source`, the script, is missing."),
                notices,
            );
        };
        let Some(scripts) = &self.scripts else {
            return (Outcome::error("Not run: no script engine."), notices);
        };
        let (requests, mut incoming) = tokio::sync::mpsc::unbounded_channel::<ScriptRequest>();
        let script = scripts.run(source.to_owned(), requests);
        tokio::pin!(script);
        let wall = tokio::time::sleep(code::WALL);
        tokio::pin!(wall);
        let mut made = 0_usize;
        let result = loop {
            tokio::select! {
                result = &mut script => break result,
                Some(request) = incoming.recv() => {
                    made += 1;
                    let reply = if request.name == code::TOOL {
                        Err(format!("`{}` cannot call itself.", code::TOOL))
                    } else if made > code::MAX_CALLS {
                        Err(format!(
                            "The script has made its {} calls; no more are allowed.",
                            code::MAX_CALLS
                        ))
                    } else {
                        let step = ToolCall {
                            id: format!("{}.{made}", call.id),
                            name: request.name,
                            input: request.input,
                            input_error: None,
                        };
                        announce_step(tools, &call.id, &step, nested);
                        let started = Instant::now();
                        let (outcome, more) = self.run_checked(tools, &step, nested).await;
                        notices.extend(more);
                        nested
                            .send((
                                call.id.clone(),
                                Event::ToolFinished {
                                    id: step.id,
                                    name: step.name,
                                    outcome: outcome.clone(),
                                    elapsed: started.elapsed(),
                                    saved: None,
                                },
                            ))
                            .ok();
                        if outcome.is_error {
                            Err(outcome.content)
                        } else {
                            Ok(outcome.content)
                        }
                    };
                    request.reply.send(reply).ok();
                }
                () = self.context.cancel.cancelled() => {
                    return (Outcome::error("Cancelled by the user while running."), notices);
                }
                () = &mut wall => {
                    return (
                        Outcome::error(format!(
                            "Timed out: the script ran longer than {} s and was stopped.",
                            code::WALL.as_secs()
                        )),
                        notices,
                    );
                }
            }
        };
        // A script that printed what a masked result held must not print past the guard either.
        let (mut text, found) = self.context.guard.mask(&result.output);
        if let Some(kind) = self.context.guard.tell(&found) {
            notices.push(secrets_notice(kind));
        }
        if let Some(error) = result.error {
            if !text.is_empty() && !text.ends_with('\n') {
                text.push('\n');
            }
            let _ = write!(text, "[script error: {error}]");
            return (Outcome::error(text), notices);
        }
        if text.is_empty() {
            text.push_str("(the script printed nothing)");
        } else if !found.is_empty() {
            text.push_str(&secrets::taken(found.len(), &found));
        }
        (Outcome::ok(text), notices)
    }

    /// The guard's answer to `call`, when it reaches a credential: the error result that replaces
    /// running it, with the decision recorded.
    ///
    /// A credential is not the model's to read, and no mode or rule was ever meant to hand it one:
    /// the guard answers before the permission rules, so a saved allow or bypass does not reach
    /// past it. The answer says "blocked", not "refused": the way past it is the operator's.
    fn blocked_by_secrets(
        &self,
        call: &ToolCall,
        tool: &dyn Tool,
        access: &Access,
    ) -> Option<Outcome> {
        let reached = self.context.guard.door(
            &access.reads,
            &access.writes,
            access.command.as_deref(),
            self.context.workspace(),
            tool.sweeps(&call.input),
        )?;
        self.decided(
            call,
            "deny",
            "secrets",
            reached.path.clone(),
            format!("a credential path was reached: {}", reached.path),
        );
        Some(Outcome::error(secrets::blocked(&reached)))
    }

    /// Looks up the tool and checks the arguments, the mind's guard, the hooks, the permission
    /// rules and, when needed, the user. Returns the tool to run, or the error result that
    /// replaces running it. Hooks that fail add to `notices`.
    #[expect(
        clippy::too_many_lines,
        reason = "one call checked in the order that decides it: cancel, names, hooks, credentials, rules, user"
    )]
    async fn check<'t>(
        &self,
        tools: &'t [Arc<dyn Tool>],
        call: &ToolCall,
        notices: &mut Vec<String>,
    ) -> Result<&'t Arc<dyn Tool>, Outcome> {
        if self.context.cancel.is_cancelled() {
            return Err(Outcome::error("Not run: the user cancelled the turn."));
        }
        let Some(tool) = find(tools, &call.name) else {
            let names: Vec<String> = tools.iter().map(|tool| tool.spec().name).collect();
            return Err(Outcome::error(format!(
                "No tool is named `{}`. Available tools: {}.",
                call.name,
                names.join(", ")
            )));
        };
        if let Some(reason) = &call.input_error {
            return Err(Outcome::error(format!(
                "Not run: {reason}. Call the tool again with a valid JSON object. The input was: {}",
                call.input
            )));
        }
        if let Some(reason) = self
            .mind
            .as_ref()
            .and_then(|mind| mind.guard(call, tool.is_read_only(&call.input)))
        {
            return Err(Outcome::error(reason));
        }
        for hooks in &self.hooks {
            match hooks.check(call).await {
                Check::Pass => {}
                Check::Say(reason) => return Err(Outcome::error(reason)),
                Check::Failed(why) => notices.push(why),
                // A check has to decide before the call runs; a later word would be useless.
                Check::Later(_) => {
                    notices.push(format!("{}: a check cannot answer later", call.name));
                }
            }
        }
        let access = tool.access(&call.input, &self.context).map_err(|reason| {
            let schema = tool.spec().input_schema;
            Outcome::error(misspelt(&schema, &call.input, &reason))
        })?;
        if let Some(refused) = self.blocked_by_secrets(call, tool.as_ref(), &access) {
            return Err(refused);
        }
        match self.judge(call, &access).decision {
            Decision::Allow => Ok(tool),
            // A deny is a named boundary, not a refusal of the work: say which rule stopped it
            // and what would be permitted, so the model adjusts rather than retries or gives up.
            Decision::Deny(reason) => Err(Outcome::error(format!(
                "Blocked by the permission rules, not refused: {reason}. This is a boundary the \
                 operator set, so the same call will keep failing. Take a permitted route \
                 instead, or tell the operator which rule stopped you and what would unblock it."
            ))),
            Decision::Ask(reason) => {
                let reason = danger::annotate(reason, access.command.as_deref());
                let approval = Approval {
                    tool: call.name.clone(),
                    summary: tool.summary(&call.input),
                    reason,
                    rule: self.context.policy.rule(&access),
                    input: call.input.clone(),
                };
                // Hooks tell the operator something waits, without holding the question for them.
                if !self.hooks.is_empty() {
                    let hooks = self.hooks.clone();
                    let text = format!("{}: {}", approval.tool, approval.summary);
                    tokio::spawn(async move {
                        for hook in hooks {
                            hook.notification(Waiting::Approval, text.clone()).await;
                        }
                    });
                }
                // A cancel while the user is being asked ends the wait: otherwise the turn would
                // sit on a question nobody is going to answer, and never end.
                let verdict = tokio::select! {
                    verdict = self.approver.approve(&approval) => verdict,
                    () = self.context.cancel.cancelled() => {
                        return Err(Outcome::error("Not run: the user cancelled the turn."));
                    }
                };
                self.decided(
                    call,
                    match &verdict {
                        Verdict::Allow => "approved",
                        Verdict::Deny(_) => "declined",
                        Verdict::Unanswered(_) => "unanswered",
                    },
                    "user",
                    String::new(),
                    approval.reason.clone(),
                );
                match verdict {
                    Verdict::Allow => Ok(tool),
                    Verdict::Deny(Some(reason)) => Err(Outcome::error(format!(
                        "The user declined this call: {reason}. Adjust your approach; do not \
                         retry the same call."
                    ))),
                    Verdict::Deny(None) => Err(Outcome::error(format!(
                        "The user declined this call ({}). Do not retry the same call; find \
                         another way or ask the user.",
                        approval.reason
                    ))),
                    Verdict::Unanswered(why) => Err(Outcome::error(format!(
                        "Not run: it needs the user's approval ({}), and {why}. Continue \
                         without it, or tell the user what you need.",
                        approval.reason
                    ))),
                }
            }
        }
    }

    /// Records why `call` was answered as it was, to go out with its result.
    fn decided(
        &self,
        call: &ToolCall,
        answer: &'static str,
        via: &'static str,
        detail: String,
        reason: String,
    ) {
        let event = DecisionEvent {
            call: call.id.clone(),
            answer,
            via,
            detail,
            reason,
        };
        self.context.dev.note_decision(&event);
        self.decisions
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .push((call.id.clone(), event));
    }

    /// Whether the rules and the user let `call` run: its last recorded answer is an allow.
    fn ran(&self, call: &str) -> bool {
        self.decisions
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .iter()
            .rfind(|(id, _)| id == call)
            .is_some_and(|(_, event)| matches!(event.answer, "allow" | "approved"))
    }

    /// What was decided for `call`, and for the calls a `code` script made for it (`{call}.{n}`).
    fn take_decisions(&self, call: &str) -> Vec<DecisionEvent> {
        let prefix = format!("{call}.");
        let mut all = self
            .decisions
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        let (mine, rest): (Vec<_>, Vec<_>) = std::mem::take(&mut *all)
            .into_iter()
            .partition(|(id, _)| id == call || id.starts_with(&prefix));
        *all = rest;
        drop(all);
        mine.into_iter().map(|(_, event)| event).collect()
    }

    /// What the permission rules answer for `call`, recording the answer and what settled it.
    fn judge(
        &self,
        call: &ToolCall,
        access: &prometheus_policy::Access,
    ) -> prometheus_policy::Verdict {
        let verdict = self.context.policy.explain(access);
        let (via, detail) = match &verdict.via {
            Via::Open => ("open", String::new()),
            Via::Bounds(mode) => ("mode", mode.name().to_owned()),
            Via::Allowed { rule, saved } => (
                "rule",
                format!("{rule} ({})", if *saved { "saved" } else { "session" }),
            ),
            Via::Constraint { id } => ("constraint", id.clone()),
            Via::Allowlist => ("allowlist", String::new()),
        };
        let (answer, reason) = match &verdict.decision {
            Decision::Allow => ("allow", String::new()),
            Decision::Ask(reason) => ("ask", reason.clone()),
            Decision::Deny(reason) => ("deny", reason.clone()),
        };
        self.decided(call, answer, via, detail, reason);
        verdict
    }

    /// Runs an approved call within the deadline, stopping it if the user cancels. The tool gets
    /// the shared context, naming this call, with `nested` for the events of a subagent it runs.
    async fn execute(
        &self,
        tool: &Arc<dyn Tool>,
        call: &ToolCall,
        nested: tokio::sync::mpsc::UnboundedSender<(String, Event)>,
    ) -> Outcome {
        if !tool.is_read_only(&call.input) {
            for hooks in &self.hooks {
                hooks.before_run(call).await;
            }
        }
        let context = Context {
            call: Some(call.id.clone()),
            nested: Some(nested),
            ..self.context.clone()
        };
        let deadline = self.config.tool_deadline;
        let run = tokio::time::timeout(deadline, tool.run(call.input.clone(), &context));
        tokio::pin!(run);
        tokio::select! {
            result = &mut run => {
                result.unwrap_or_else(|_| Outcome::error(format!(
                    "Timed out: the call ran longer than the {} s limit and was stopped.",
                    deadline.as_secs()
                )))
            }
            () = self.context.cancel.cancelled() => {
                // Give a tool that watches the token a moment to stop its own processes and
                // tasks. Dropping the future here would skip that cleanup and leave the work
                // detached; a tool that ignores the token is killed when this wait ends.
                match tokio::time::timeout(Duration::from_millis(300), &mut run).await {
                    Ok(Ok(outcome)) => outcome,
                    _ => Outcome::error("Cancelled by the user while running."),
                }
            }
        }
    }

    /// Saves oversized output and returns a preview that says how to get the rest.
    async fn save_large(&self, id: &str, outcome: Outcome) -> (Outcome, Option<PathBuf>) {
        let path = self
            .context
            .output_dir
            .join(format!("{}.txt", file_stem(id)));
        let total = outcome.content.len();
        let head = floor_char_boundary(&outcome.content, PREVIEW_HEAD);
        let tail = ceil_char_boundary(&outcome.content, total - PREVIEW_TAIL);
        let saved = match tokio::fs::create_dir_all(&self.context.output_dir).await {
            Ok(()) => tokio::fs::write(&path, &outcome.content).await,
            Err(error) => Err(error),
        };
        let location = match &saved {
            Ok(()) => format!(
                "The full output is saved at {}; read it with `read` (offset and limit) or search \
                 it with `grep`.",
                path.display()
            ),
            Err(error) => format!("The full output could not be saved: {error}."),
        };
        let content = format!(
            "[Output is {total} bytes, over the {MAX_RESULT_BYTES}-byte limit. It was cut for \
             size, which says nothing about whether the call worked. Showing the first {head} \
             and last {} bytes. {location} Do not repeat the call for the same output: read or \
             search the saved file, or ask for less (a narrower filter or range).]\n\
             {}\n… [{} bytes omitted] …\n{}",
            total - tail,
            &outcome.content[..head],
            tail - head,
            &outcome.content[tail..],
        );
        let content = Outcome {
            content,
            is_error: outcome.is_error,
            images: outcome.images,
            exit: outcome.exit,
        };
        (content, saved.ok().map(|()| path))
    }
}

/// What follows automatic deliberation at the point the model would stop.
enum DeliberationStep {
    /// The model has a correction and the run continues.
    Go,
    /// The operator cancelled during evidence collection or review.
    Cancelled,
    /// The correction budget is exhausted; the run is not a clean finish.
    Refused,
    /// Acceptance may finish.
    End,
}

/// What follows a goal's check at the point the model would stop.
enum GoalStep {
    /// The same run goes on: the model has the proof and the instruction.
    Go,
    /// The operator cancelled while the check ran: the run ends as any cancelled run does.
    Cancelled,
    /// The run ends.
    End,
}

/// Lines of a check's output kept as evidence.
const EVIDENCE_LINES: usize = 30;
/// Bytes of a check's output kept as evidence.
const EVIDENCE_BYTES: usize = 4_096;

/// A check that could not run: not a pass, and no exit code to match an expectation against.
fn inconclusive(at: u64, round: u32, why: &str) -> goal::Evidence {
    goal::Evidence {
        at,
        round,
        ok: false,
        exit: None,
        tail: format!("{}{why}]", goal::COULD_NOT_RUN),
    }
}

/// What a check's result proves, as the operator sees it: its exit code, and the end of what it
/// wrote, bounded.
fn evidence(check: &goal::Check, at: u64, round: u32, outcome: &Outcome) -> goal::Evidence {
    let text = outcome.content.trim_end();
    // `bash` says the code it saw: a `grep` that found nothing is not an error for the model, but
    // a check on that command must still read its 1. Without one, a result that is not an error
    // exited 0, and a failure ends its output with the exit code, the signal or the timeout. A
    // timeout has no exit code, so it is no pass.
    let exit = outcome.exit.or_else(|| {
        if outcome.is_error {
            exit_code(text)
        } else {
            Some(0)
        }
    });
    goal::Evidence {
        at,
        round,
        ok: check.expect.met(exit, text),
        exit,
        tail: tail(text),
    }
}

/// The exit code the `bash` tool writes at the end of a failed command's output, if it did.
fn exit_code(text: &str) -> Option<i32> {
    text.lines()
        .rev()
        .find_map(|line| find_int(line.trim(), "[exit code ", ']'))
}

/// `line` is `[label` `digits` `end]`.
fn find_int(line: &str, label: &str, end: char) -> Option<i32> {
    let rest = line.strip_prefix(label)?;
    let cut = rest.find(end)?;
    let (digits, after) = (&rest[..cut], &rest[cut..]);
    after
        .starts_with(end)
        .then(|| digits.parse().ok())
        .flatten()
}

/// The last lines of `text`, bounded by count and bytes, for the evidence.
fn tail(text: &str) -> String {
    let lines: Vec<&str> = text.lines().collect();
    let start = lines.len().saturating_sub(EVIDENCE_LINES);
    let mut kept = lines[start..].join("\n");
    if kept.len() > EVIDENCE_BYTES {
        let cut = floor_char_boundary(&kept, kept.len() - EVIDENCE_BYTES);
        kept = format!("…{}", &kept[cut..]);
    }
    kept
}

/// The words of `reply` a repeat is judged by: lower case, one space between words, punctuation
/// dropped. Two replies that differ only in emphasis or punctuation are the same position.
fn reply_words(reply: &str) -> String {
    reply
        .to_lowercase()
        .split_whitespace()
        .map(|word| word.trim_matches(|c: char| !c.is_alphanumeric()).to_owned())
        .filter(|word| !word.is_empty())
        .collect::<Vec<_>>()
        .join(" ")
}

/// Whether `reply` ends on the step it is about to take (`Now I'll run the tests.`) rather than
/// on an answer: its last sentence opens by saying what the writer will do next. A question, a
/// negation (`I will not write there`), an invitation to say more and a sentence that says
/// something else first (`Understood, I will keep that in mind`) are answers.
fn announces_next_step(reply: &str) -> bool {
    let reply = reply.trim();
    if reply.is_empty() || reply.ends_with('?') {
        return false;
    }
    let last_line = reply
        .lines()
        .rev()
        .find(|line| !line.trim().is_empty())
        .unwrap_or("");
    let sentence = last_line
        .trim_end_matches(['.', '!', ':', '…'])
        .rsplit(['.', '!'])
        .next()
        .unwrap_or("")
        .to_lowercase();
    // Only a lead-in word before the announcement, never other words.
    let mut rest = sentence.trim();
    for filler in [
        "now,", "now", "next,", "next", "so,", "so", "okay,", "ok,", "alright,", "then,", "then",
    ] {
        if let Some(after) = rest.strip_prefix(filler)
            && after.starts_with(' ')
        {
            rest = after.trim_start();
            break;
        }
    }
    let negated = [" not ", "n't ", " never ", "n't", " no longer "]
        .iter()
        .any(|word| rest.contains(word));
    let invites = rest.contains("let me know") || rest.contains("i'll let you");
    let opens = [
        "let me ",
        "i'll ",
        "i will ",
        "i'm going to ",
        "i am going to ",
        "i need to ",
        "i should ",
    ]
    .iter()
    .any(|start| rest.starts_with(start));
    opens && !negated && !invites
}

/// Why a reply's tool calls must not run, or `None` when they may.
const fn unfinished(stop_reason: &StopReason) -> Option<&'static str> {
    match stop_reason {
        StopReason::MaxTokens => Some("the reply hit the output token limit"),
        StopReason::Refusal(_) => Some("the reply ended in a refusal"),
        StopReason::ContentFilter => Some("a content filter stopped the reply"),
        StopReason::ContextWindowExceeded => Some("the conversation exceeded the context window"),
        StopReason::EndTurn
        | StopReason::ToolUse
        | StopReason::StopSequence
        | StopReason::PauseTurn
        | StopReason::Other(_) => None,
    }
}

/// The conversation as a request carries it: consecutive messages of one role joined into one,
/// since providers expect user and assistant turns to alternate. The joined form is the same on
/// every request, so the prompt cache still holds.
fn merge_roles(messages: &[Message]) -> Vec<Message> {
    let mut merged: Vec<Message> = Vec::with_capacity(messages.len());
    for message in messages {
        match (merged.last_mut(), message) {
            (Some(Message::User { content }), Message::User { content: more })
            | (Some(Message::Assistant { content }), Message::Assistant { content: more }) => {
                content.extend(more.iter().cloned());
            }
            _ => merged.push(message.clone()),
        }
    }
    merged
}

/// Tells whoever follows `script` that its step `step` begins: the arguments first, since no reply
/// carries them, then the start. A view can then draw what the step changes, such as an edit's diff.
fn announce_step(
    tools: &[Arc<dyn Tool>],
    script: &str,
    step: &ToolCall,
    nested: &tokio::sync::mpsc::UnboundedSender<(String, Event)>,
) {
    nested
        .send((
            script.to_owned(),
            Event::ToolInput {
                id: step.id.clone(),
                input: step.input.clone(),
            },
        ))
        .ok();
    nested
        .send((
            script.to_owned(),
            Event::ToolStarted {
                id: step.id.clone(),
                name: step.name.clone(),
                summary: find(tools, &step.name)
                    .map_or_else(String::new, |tool| tool.summary(&step.input)),
            },
        ))
        .ok();
}

/// Puts `notes` in front of the text of `content`, the operator's message, or after everything
/// when it has none, so the news is read before the request it may bear on.
fn put_before_prompt(content: &mut Vec<ContentBlock>, notes: Vec<ContentBlock>) {
    if notes.is_empty() {
        return;
    }
    let position = content
        .iter()
        .position(|block| matches!(block, ContentBlock::Text { .. }));
    if let Some(position) = position {
        content.splice(position..position, notes);
    } else {
        content.extend(notes);
    }
}

/// Error results for tool calls in the last reply that never got results, as when a session
/// ended during a call. Without them, providers reject the conversation.
fn unanswered_calls(messages: &[Message]) -> Option<Vec<ContentBlock>> {
    let Some(Message::Assistant { content }) = messages.last() else {
        return None;
    };
    let results: Vec<ContentBlock> = content[prometheus_ai::fallback_boundary(content)..]
        .iter()
        .filter_map(|block| match block {
            ContentBlock::ToolUse { id, .. } => Some(result_block(
                id,
                Outcome::error("Not run: the session ended before this call finished."),
            )),
            _ => None,
        })
        .collect();
    (!results.is_empty()).then_some(results)
}

/// The conversation with a result for every tool call in it. A turn cancelled, or a run that died,
/// after the model's reply was saved leaves a call with no result in the middle of a session
/// file, and the next prompt follows it: providers refuse such a conversation. Each call without
/// a result gets an error one, in the message that follows the reply (results first, as
/// providers want them) or in a new one when none does.
fn answer_orphaned_calls(messages: Vec<Message>) -> Vec<Message> {
    let mut out: Vec<Message> = Vec::with_capacity(messages.len());
    let mut iter = messages.into_iter().peekable();
    while let Some(message) = iter.next() {
        let calls: Vec<String> = match &message {
            Message::Assistant { content } => content[prometheus_ai::fallback_boundary(content)..]
                .iter()
                .filter_map(|block| match block {
                    ContentBlock::ToolUse { id, .. } => Some(id.clone()),
                    _ => None,
                })
                .collect(),
            Message::User { .. } => Vec::new(),
        };
        out.push(message);
        if calls.is_empty() {
            continue;
        }
        // The results already in the message answer the reply before this one only while they
        // are still its leading run; once text or a call has begun, the message belongs to this
        // reply, and a result after that point is not an answer to it.
        let answered = |content: &[ContentBlock]| -> Vec<String> {
            content[..answers_end(content)]
                .iter()
                .filter_map(|block| match block {
                    ContentBlock::ToolResult { tool_use_id, .. } => Some(tool_use_id.clone()),
                    _ => None,
                })
                .collect()
        };
        let missing_in = |have: &[String]| -> Vec<ContentBlock> {
            calls
                .iter()
                .filter(|id| !have.contains(id))
                .map(|id| {
                    result_block(
                        id,
                        Outcome::error("Not run: the turn ended before this call finished."),
                    )
                })
                .collect()
        };
        match iter.peek_mut() {
            Some(Message::User { content }) => {
                let missing = missing_in(&answered(content));
                if !missing.is_empty() {
                    content.splice(0..0, missing);
                }
            }
            // The last reply is for `unanswered_calls` to deal with when the run starts.
            None => {}
            Some(Message::Assistant { .. }) => {
                let missing = missing_in(&[]);
                out.push(Message::User { content: missing });
            }
        }
    }
    out
}

/// Where the run of results that opens a message ends: the first block after it that is not a
/// `tool_result`. Providers want a reply's results first, so that run is what answers the reply
/// before the message; an empty message has none.
fn answers_end(content: &[ContentBlock]) -> usize {
    content
        .iter()
        .position(|block| !matches!(block, ContentBlock::ToolResult { .. }))
        .unwrap_or(content.len())
}

fn find<'t>(tools: &'t [Arc<dyn Tool>], name: &str) -> Option<&'t Arc<dyn Tool>> {
    tools.iter().find(|tool| tool.spec().name == name)
}

/// `tool`'s message that its arguments will not do, with the name a misspelt one probably meant.
///
/// Every tool that reads its arguments through a typed struct answers an unknown or wrong field
/// with the error alone, and a name one word or a letter off sends the model guessing. The names
/// come from the tool's own declared input, which every tool carries for the model; when that is
/// bare, from the names its error puts in backticks and the keys the call used. The matching is
/// the authority's: `endpoint` reaches `path` the way `hospital` reaches `medical`.
fn misspelt(schema: &Value, input: &Value, reason: &str) -> String {
    // Only an argument error is corrected: a policy or path error is about the call's meaning,
    // not its spelling, and a guess added to it would mislead.
    let about_fields = reason.contains("Invalid arguments") || reason.contains("unknown field");
    let mut declared: Vec<&str> = schema
        .get("properties")
        .or_else(|| {
            schema
                .get("input_schema")
                .and_then(|inner| inner.get("properties"))
        })
        .and_then(Value::as_object)
        .filter(|_| about_fields)
        .map(|properties| properties.keys().map(String::as_str).collect())
        .unwrap_or_default();
    declared.extend(quoted(reason).into_iter().filter(|_| about_fields));
    let asked: Vec<&str> = input
        .as_object()
        .map(|object| object.keys().map(String::as_str).collect())
        .unwrap_or_default();
    // Only the declared names and the ones the error names are candidates: a key the call used
    // is the mistake itself and is never offered back to it.
    let mut meant: Vec<&str> = Vec::new();
    for name in &asked {
        let other = declared.iter().copied();
        meant.extend(nearest::nearest(name, other));
    }
    meant.retain(|name| !asked.contains(name));
    meant.dedup();
    if meant.is_empty() {
        return reason.to_owned();
    }
    format!(
        "{reason}. Perhaps {} is meant: {}.",
        if meant.len() == 1 {
            "this name"
        } else {
            "these names"
        },
        meant.join(", ")
    )
}

/// The names an error puts between backticks, in the order it says them.
fn quoted(text: &str) -> Vec<&str> {
    text.split('`')
        .skip(1)
        .step_by(2)
        .map(str::trim)
        .filter(|word| !word.is_empty() && !word.contains(char::is_whitespace))
        .collect()
}

fn result_block(id: &str, outcome: Outcome) -> ContentBlock {
    ContentBlock::ToolResult {
        tool_use_id: id.to_owned(),
        content: outcome.content,
        is_error: outcome.is_error,
    }
}

/// Every call's result in call order, then up to [`MAX_IMAGES_PER_REPLY`] images: providers want
/// the results first, and a large image batch makes an oversized request.
fn results_message(
    calls: &[ToolCall],
    ran: &mut std::collections::HashMap<String, stream::Done>,
) -> Vec<ContentBlock> {
    let mut images = Vec::new();
    let mut results: Vec<ContentBlock> = calls
        .iter()
        .map(|call| {
            let mut outcome = ran.remove(&call.id).map_or_else(
                || Outcome::error("Not run: the reply ended before this call could start."),
                |done| {
                    let mut outcome = done.outcome;
                    if let Some(sent) = done.sent {
                        outcome.content = sent;
                    }
                    outcome
                },
            );
            let available = MAX_IMAGES_PER_REPLY.saturating_sub(images.len());
            let returned_images = std::mem::take(&mut outcome.images);
            let omitted = returned_images.len().saturating_sub(available);
            images.extend(returned_images.into_iter().take(available));
            if omitted > 0 {
                let noun = if omitted == 1 { "image" } else { "images" };
                write!(
                    outcome.content,
                    "\n[{omitted} {noun} not attached: this reply is limited to \
                     {MAX_IMAGES_PER_REPLY} images. Read the remaining images in batches of \
                     {MAX_IMAGES_PER_REPLY}.]"
                )
                .ok();
            }
            result_block(&call.id, outcome)
        })
        .collect();
    results.extend(images);
    results
}

/// How many tokens a request's prompt held, cached or not.
#[must_use]
pub const fn prompt_size(usage: Usage) -> u64 {
    usage.input + usage.cache_read + usage.cache_write
}

/// What the run used since `seen`, which is moved up to its total so far.
const fn round_usage(total: Usage, seen: &mut u64) -> Usage {
    let all = total.input.saturating_add(total.output);
    let round = Usage {
        input: all.saturating_sub(*seen),
        output: 0,
        cache_read: 0,
        cache_write: 0,
    };
    *seen = all;
    round
}

const fn add_usage(total: &mut Usage, usage: Usage) {
    total.input += usage.input;
    total.output += usage.output;
    total.cache_read += usage.cache_read;
    total.cache_write += usage.cache_write;
}

/// A file name for `id`: its safe form, and a short hash of the id itself. `a.b` and `a_b` have
/// one safe form, so one name by that alone, and the second call's saved output would replace the
/// first's while its notice still pointed there.
pub(crate) fn file_stem(id: &str) -> String {
    // FNV-1a: stable across runs, which a std hasher is not promised to be.
    let hash = id.bytes().fold(0x811c_9dc5_u32, |hash, byte| {
        (hash ^ u32::from(byte)).wrapping_mul(0x0100_0193)
    });
    format!("{}-{hash:08x}", file_safe(id))
}

pub(crate) fn file_safe(id: &str) -> String {
    id.chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                c
            } else {
                '_'
            }
        })
        .collect()
}

fn floor_char_boundary(text: &str, index: usize) -> usize {
    (0..=index.min(text.len()))
        .rev()
        .find(|&i| text.is_char_boundary(i))
        .unwrap_or(0)
}

fn ceil_char_boundary(text: &str, index: usize) -> usize {
    (index..=text.len())
        .find(|&i| text.is_char_boundary(i))
        .unwrap_or(text.len())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A restatement is the same position: case, punctuation and spacing do not make it another.
    #[test]
    fn a_reply_is_compared_by_its_words_not_by_its_emphasis() {
        let said = reply_words("No. The record covers MY work here, not somebody else's trunk");
        assert_eq!(
            said,
            reply_words("no the record covers my work here, not somebody else's trunk")
        );
        assert_ne!(said, reply_words("Yes, I will write the dialer now."));
        assert_eq!(reply_words("   "), "");
    }

    fn config(system: Vec<&str>, style: Option<&str>) -> Config {
        Config {
            model: "p/m".to_owned(),
            system: system.into_iter().map(str::to_owned).collect(),
            max_tokens: None,
            tool_deadline: Duration::from_secs(1),
            compact_at: None,
            report: None,
            style: style.map(str::to_owned),
        }
    }

    /// The style is not one of the recorded sections: it is added after them at request time,
    /// so setting it twice cannot duplicate it and setting it back to nothing removes it.
    #[test]
    fn the_style_is_appended_after_the_sections_and_kept_apart_from_them() {
        let settings = config(
            vec!["core", "environment"],
            Some("# Response style: concise"),
        );
        let style = settings.style.clone();
        assert_eq!(
            settings.request_system(style.as_deref()),
            ["core", "environment", "# Response style: concise"]
        );
        assert_eq!(
            settings.system,
            ["core", "environment"],
            "the recorded sections do not grow"
        );
        assert_eq!(
            settings.request_system(style.as_deref()).len(),
            3,
            "setting it again does not duplicate it"
        );
        assert_eq!(settings.request_system(None), ["core", "environment"]);
    }

    #[test]
    fn a_tool_reply_attaches_at_most_five_images_and_says_to_read_the_rest_in_batches() {
        let calls: Vec<ToolCall> = (0..6)
            .map(|index| ToolCall {
                id: format!("call-{index}"),
                name: "read".to_owned(),
                input: serde_json::json!({"path": format!("image-{index}.png")}),
                input_error: None,
            })
            .collect();
        let mut ran = HashMap::new();
        for (index, call) in calls.iter().enumerate() {
            ran.insert(
                call.id.clone(),
                Done {
                    outcome: Outcome::ok(format!("image-{index}")).with_image(
                        ContentBlock::Image {
                            media_type: "image/png".to_owned(),
                            data: index.to_string(),
                        },
                    ),
                    elapsed: Duration::ZERO,
                    saved: None,
                    sent: None,
                    notices: Vec::new(),
                    decisions: Vec::new(),
                },
            );
        }

        let message = results_message(&calls, &mut ran);

        let images: Vec<&str> = message
            .iter()
            .filter_map(|block| match block {
                ContentBlock::Image { data, .. } => Some(data.as_str()),
                _ => None,
            })
            .collect();
        assert_eq!(images, ["0", "1", "2", "3", "4"]);
        let ContentBlock::ToolResult { content, .. } = &message[5] else {
            panic!("the sixth block should be the sixth tool result");
        };
        assert!(
            content.contains("not attached") && content.contains("batches of 5"),
            "{content}"
        );
    }

    #[test]
    fn a_call_left_without_a_result_in_a_saved_session_gets_one() {
        let call = |id: &str| ContentBlock::ToolUse {
            id: id.to_owned(),
            name: "bash".to_owned(),
            input: serde_json::json!({}),
            input_error: None,
        };
        let result_ids = |message: &Message| -> Vec<String> {
            let (Message::User { content } | Message::Assistant { content }) = message;
            content
                .iter()
                .filter_map(|block| match block {
                    ContentBlock::ToolResult { tool_use_id, .. } => Some(tool_use_id.clone()),
                    _ => None,
                })
                .collect()
        };
        // The turn was cancelled after the reply was saved; the next prompt follows it. A second
        // reply's calls were answered and stay as they are.
        let history = vec![
            Message::user_text("first"),
            Message::Assistant {
                content: vec![call("a"), call("b")],
            },
            Message::User {
                content: vec![
                    result_block("b", Outcome::ok("done")),
                    ContentBlock::Text {
                        text: "next prompt".to_owned(),
                    },
                ],
            },
            Message::Assistant {
                content: vec![call("c")],
            },
            Message::User {
                content: vec![result_block("c", Outcome::ok("fine"))],
            },
        ];

        let fixed = answer_orphaned_calls(history);

        assert_eq!(fixed.len(), 5, "no message was added or lost");
        assert_eq!(
            result_ids(&fixed[2]),
            ["a", "b"],
            "the missing result comes first"
        );
        assert_eq!(result_ids(&fixed[4]), ["c"]);
        // A result that comes after text in the message is not an answer to the reply before it:
        // the leading run of results answers that reply, and a call of an earlier reply that the
        // text has already ended must still get an error result of its own, since the provider
        // refuses a conversation where it has none.
        let answered_only_at_the_start = answer_orphaned_calls(vec![
            Message::user_text("first"),
            Message::Assistant {
                content: vec![call("p"), call("q")],
            },
            Message::User {
                content: vec![
                    result_block("p", Outcome::ok("done")),
                    ContentBlock::Text {
                        text: "next prompt".to_owned(),
                    },
                    result_block("q", Outcome::ok("late")),
                ],
            },
        ]);
        assert_eq!(
            result_ids(&answered_only_at_the_start[2]),
            ["q", "p", "q"],
            "the orphan gets a result even though a stray one follows the text"
        );
        // The last reply is left for the next run to answer.
        let tail = answer_orphaned_calls(vec![
            Message::user_text("go"),
            Message::Assistant {
                content: vec![call("z")],
            },
        ]);
        assert_eq!(tail.len(), 2);
    }

    /// A resumed session reaches the agent through `with_history` in print mode and through
    /// `set_history` in the interface. Both must repair, or a call that a cancelled turn left
    /// unanswered is sent to the provider as it lies and every request is refused for it.
    #[test]
    fn a_resumed_conversation_is_repaired_before_it_is_sent() {
        let call = ContentBlock::ToolUse {
            id: "toolu_orphan".to_owned(),
            name: "bash".to_owned(),
            input: serde_json::json!({}),
            input_error: None,
        };
        // The shape a session file holds after the operator typed while a call was pending: the
        // reply, then that prompt, and no result for the call in between.
        let history = vec![
            Message::user_text("run it"),
            Message::Assistant {
                content: vec![call],
            },
            Message::user_text("Digga the game is closed"),
        ];

        let fixed = answer_orphaned_calls(history);
        assert_eq!(fixed.len(), 3, "no message was added or lost");
        // The result goes into the message that followed the reply, ahead of the operator's own
        // words, since a provider reads a reply's results first.
        let (results, text): (Vec<String>, String) = match &fixed[2] {
            Message::User { content } => (
                content
                    .iter()
                    .filter_map(|block| match block {
                        ContentBlock::ToolResult { tool_use_id, .. } => Some(tool_use_id.clone()),
                        _ => None,
                    })
                    .collect(),
                content
                    .iter()
                    .filter_map(|block| match block {
                        ContentBlock::Text { text } => Some(text.clone()),
                        _ => None,
                    })
                    .collect::<Vec<_>>()
                    .join(" "),
            ),
            Message::Assistant { .. } => (Vec::new(), String::new()),
        };
        assert_eq!(results, ["toolu_orphan"], "the call gets a result");
        assert_eq!(
            text, "Digga the game is closed",
            "the operator's own words are kept"
        );
    }

    fn evidence_of(text: &str, is_error: bool) -> goal::Evidence {
        let check = goal::Check {
            command: "check".to_owned(),
            expect: goal::Expect::ExitZero,
            timeout: 1,
        };
        evidence(
            &check,
            0,
            0,
            &Outcome {
                content: text.to_owned(),
                is_error,
                images: Vec::new(),
                exit: None,
            },
        )
    }

    #[test]
    fn a_check_reads_the_exit_code_of_a_command_that_was_no_error_for_the_model() {
        // `grep -q needle file` exits 1 when it finds nothing. The model is not told it failed,
        // but a goal's check on that command must still see the 1, not a pass.
        let check = goal::Check {
            command: "grep -q needle file".to_owned(),
            expect: goal::Expect::ExitZero,
            timeout: 1,
        };
        let missed = Outcome::ok("(no output; exit 1, no matches)").with_exit(1);
        assert!(!missed.is_error);
        let found = evidence(&check, 0, 0, &missed);
        assert_eq!(found.exit, Some(1));
        assert!(!found.ok, "a miss is no pass for a check that wants 0");
        // And a clean exit still passes.
        let clean = evidence(&check, 0, 0, &Outcome::ok("fine").with_exit(0));
        assert_eq!((clean.exit, clean.ok), (Some(0), true));
    }

    #[test]
    fn a_bash_result_reads_as_an_exit_code() {
        // A result that is not an error exited 0.
        let ok = evidence_of("all good", false);
        assert_eq!(ok.exit, Some(0));
        assert!(ok.ok);
        // A failure ends with the code `bash` wrote.
        let failed = evidence_of("nope\n[exit code 3]", true);
        assert_eq!(failed.exit, Some(3));
        assert!(!failed.ok);
        // A timeout is no pass, and no exit code.
        let timed_out = evidence_of("[Timed out after 1 s; stopped.]", true);
        assert_eq!(timed_out.exit, None);
        assert!(!timed_out.ok);
        // A command that could not start is inconclusive too.
        assert_eq!(
            evidence_of("Cannot start the shell: missing.", true).exit,
            None
        );
    }

    #[test]
    fn the_evidence_tail_is_bounded() {
        let many: Vec<String> = (0..100).map(|line| format!("line {line}")).collect();
        let kept = tail(&many.join("\n"));
        assert_eq!(kept.lines().count(), EVIDENCE_LINES);
        assert!(kept.starts_with("line 70"));

        let long = "x".repeat(EVIDENCE_BYTES * 2);
        let kept = tail(&long);
        assert!(kept.len() <= EVIDENCE_BYTES + '…'.len_utf8());
    }

    #[test]
    fn a_goal_event_reads_as_a_line() {
        let event = GoalEvent {
            text: "make tests pass".to_owned(),
            round: 4,
            max_rounds: 50,
            status: goal::Status::Active,
            check: Some(goal::Check {
                command: "cargo test".to_owned(),
                expect: goal::Expect::ExitZero,
                timeout: 60,
            }),
            evidence: Some(goal::Evidence {
                at: 1,
                round: 3,
                ok: false,
                exit: Some(1),
                tail: "failed".to_owned(),
            }),
            reason: None,
        };
        assert_eq!(event.line(), "⠋ goal round 4/50 · not met · exit 1");
        let met = GoalEvent {
            status: goal::Status::Met,
            ..event
        };
        assert_eq!(met.line(), "✓ goal met · cargo test exited 0");
    }
}
