//! The Prometheus intelligence layer.
//!
//! A [`Mind`] watches the agent's runs and helps them along. Each part is a layer that can be
//! switched off ([`Layers`]):
//!
//! - **goals:** the first request is a provisional goal; `set_goal` states it, and marks it done
//!   only after the last change was checked.
//! - **todos:** a `todo` list the user sees, which survives compaction.
//! - **plan:** plan mode keeps the workspace unchanged until the user accepts a `plan`.
//! - **guardrails:** stop identical repeats, call cycles and failure streaks, with a result that
//!   names the loop.
//! - **intuition:** short tips from what the run did (edits without a check, scope growth, context
//!   pressure, a request that needs a list, an unclear one).
//! - **sensors:** watch the processes the agent runs and alert the user, not the model.
//! - **memory:** facts the agent was asked to remember, recalled when a request matches them.
//! - **packs:** optional tools the model enables when it needs them (`capabilities`).
//!
//! **How it behaves.** The agent calls the mind inline, so everything here is bookkeeping that
//! returns at once; only the sensors run as a task of their own. Whatever must reach the model is
//! one labeled note per request, under a budget per note and per session, or the error result of
//! a call a guardrail stopped. What is meant for the user goes out as a [`Report`] instead.

mod ask;
mod constraints;
mod goals;
mod guard;
mod intuition;
mod memory;
mod outbox;
mod packs;
mod plan;
mod sensors;
mod spark;
mod strictness;
mod todos;
mod work;

use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use prometheus_agent::goal::Evidence;
use prometheus_agent::{
    Approver, Event, Finished, GoalEvent, LoopOutcome, Note, Tool, is_attachment,
};
use prometheus_ai::{ContentBlock, Message, ToolCall};
use tokio::sync::mpsc;

pub use constraints::Constraint;
pub use goals::Work as GoalWork;
pub use goals::{Goal, GoalSpec, GoalState, parse_goal_args};
pub use memory::{Fact, Scope};
pub use packs::{Loader, Pack, PackStatus, PackTools};
/// The types of a goal's check, bounds, progress, evidence and status.
pub use prometheus_agent::goal;
pub use sensors::{Process, descendants};
pub use strictness::Strictness;
pub use todos::{Status, Todo};

use crate::outbox::{Outbox, Pending};

/// Which layers are on.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[expect(
    clippy::struct_excessive_bools,
    reason = "one switch per layer, named as the user names them"
)]
pub struct Layers {
    /// Goals and `set_goal`.
    pub goals: bool,
    /// The `todo` list.
    pub todos: bool,
    /// Plan mode and the `plan` tool.
    pub plan: bool,
    /// Loop detection.
    pub guardrails: bool,
    /// Tips from what the run did.
    pub intuition: bool,
    /// Process watching.
    pub sensors: bool,
    /// Remembered facts and their recall.
    pub memory: bool,
    /// Optional tool packs.
    pub packs: bool,
    /// The `task` tool: read-only subagents for research.
    pub subagents: bool,
    /// Other approaches, from a background model call, when a run is stuck.
    pub spark: bool,
    /// Harness-triggered evidence gates and one independent final review.
    pub deliberation: bool,
    /// One fresh-context independent review of verified code-shaped changes.
    pub review: bool,
    /// `restart_harness`: rebuild Prometheus from its own source and restart into it.
    pub selfmod: bool,
}

impl Default for Layers {
    /// Every layer except intuition, spark, deliberation and review, which stay off until evals
    /// show they help, and selfmod, which rebuilds the harness itself.
    fn default() -> Self {
        Self {
            intuition: false,
            spark: false,
            deliberation: false,
            review: false,
            selfmod: false,
            ..Self::all()
        }
    }
}

impl Layers {
    /// The layer names, as `--layer` takes them.
    pub const NAMES: &[&str] = &[
        "goals",
        "todos",
        "plan",
        "guardrails",
        "intuition",
        "sensors",
        "memory",
        "packs",
        "subagents",
        "spark",
        "deliberation",
        "review",
        "selfmod",
    ];

    /// Every layer on.
    #[must_use]
    pub const fn all() -> Self {
        Self {
            goals: true,
            todos: true,
            plan: true,
            guardrails: true,
            intuition: true,
            sensors: true,
            memory: true,
            packs: true,
            subagents: true,
            spark: true,
            deliberation: true,
            review: true,
            selfmod: true,
        }
    }

    /// Every layer off.
    #[must_use]
    pub const fn none() -> Self {
        Self {
            goals: false,
            todos: false,
            plan: false,
            guardrails: false,
            intuition: false,
            sensors: false,
            memory: false,
            packs: false,
            subagents: false,
            spark: false,
            deliberation: false,
            review: false,
            selfmod: false,
        }
    }

    /// Turns the layer called `name` on or off.
    ///
    /// # Errors
    ///
    /// Returns a message naming the known layers when `name` is not one.
    pub fn set(&mut self, name: &str, on: bool) -> Result<(), String> {
        let layer = match name {
            "goals" => &mut self.goals,
            "todos" => &mut self.todos,
            "plan" => &mut self.plan,
            "guardrails" => &mut self.guardrails,
            "intuition" => &mut self.intuition,
            "sensors" => &mut self.sensors,
            "memory" => &mut self.memory,
            "packs" => &mut self.packs,
            "subagents" => &mut self.subagents,
            "spark" => &mut self.spark,
            "deliberation" => &mut self.deliberation,
            "review" => &mut self.review,
            "selfmod" => &mut self.selfmod,
            other => {
                return Err(format!(
                    "no layer is named `{other}`; the layers are {}",
                    Self::NAMES.join(", ")
                ));
            }
        };
        *layer = on;
        Ok(())
    }

    /// Applies a `name=on|off` setting, as `--layer` takes it.
    ///
    /// # Errors
    ///
    /// Returns a message when the setting is malformed or names no layer.
    pub fn apply(&mut self, setting: &str) -> Result<(), String> {
        let (name, value) = setting
            .split_once('=')
            .ok_or_else(|| format!("`{setting}` is not `layer=on` or `layer=off`"))?;
        let on = match value {
            "on" | "true" | "1" => true,
            "off" | "false" | "0" => false,
            other => return Err(format!("`{other}` is not `on` or `off`")),
        };
        self.set(name.trim(), on)
    }

    /// Reads `--layer` settings, in order, over the defaults.
    ///
    /// # Errors
    ///
    /// Returns the first setting that is malformed or names no layer.
    pub fn from_settings(settings: &[String]) -> Result<Self, String> {
        let mut layers = Self::default();
        for setting in settings {
            layers.apply(setting)?;
        }
        Ok(layers)
    }
}

/// Where remembered facts are kept.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MemoryFiles {
    /// Facts about the user, for every project.
    pub user: PathBuf,
    /// Facts about this project.
    pub project: PathBuf,
}

/// What a mind needs from the harness.
pub struct Settings {
    /// The layers that are on.
    pub layers: Layers,
    /// Asks the user to accept a plan.
    pub approver: Arc<dyn Approver>,
    /// The workspace lock shared with the tools ([`prometheus_agent::Context::locked`]).
    pub locked: Arc<AtomicBool>,
    /// Whether the shell runs in the sandbox, so it can stay read-only in plan mode.
    pub shell_sandboxed: bool,
    /// The prompt size at which the agent compacts, for context-pressure tips.
    pub compact_at: Option<u64>,
    /// Where facts are remembered; `None` keeps them for the session only.
    pub memory: Option<MemoryFiles>,
    /// Packs the harness offers besides the mind's own, such as MCP servers.
    pub packs: Vec<Pack>,
    /// The model sparks ask, shared with model switches; `None` leaves spark off.
    pub spark: Option<prometheus_agent::ModelSlot>,
    /// The model the system prompt names, as `provider/model`: what the model holds about
    /// itself until a note says the operator switched it.
    pub model: Option<String>,
    /// The workspace the system prompt names: where the model holds it is, until a note says
    /// the operator moved the conversation.
    pub workspace: Option<String>,
    /// The operator's standing constraints, told to the model and, where checkable, enforced.
    pub constraints: Vec<constraints::Constraint>,
}

/// Something the user should see, outside the conversation.
#[derive(Debug, Clone, PartialEq, Eq)]
#[expect(
    clippy::large_enum_variant,
    reason = "a report moves once per change and is never kept, so the larger Goal variant \
              costs nothing worth boxing"
)]
pub enum Report {
    /// The goal changed.
    Goal(Option<Goal>),
    /// The todo list changed.
    Todos(Vec<Todo>),
    /// Plan mode was switched on or off.
    PlanMode(bool),
    /// A guardrail stopped a call.
    Stopped {
        /// The tool.
        tool: String,
        /// Why, as the model was told.
        reason: String,
    },
    /// A sensor noticed something, such as a command using a lot of memory.
    Alert(String),
    /// A fact was remembered or forgotten.
    Memory(String),
    /// A tool pack was enabled.
    Pack(String),
}

/// The intelligence layer for one session.
pub struct Mind {
    shared: Arc<Shared>,
    base: Vec<Arc<dyn Tool>>,
    packs: Vec<packs::Pack>,
    /// The model for sparks, when the layer is on.
    spark_model: Option<prometheus_agent::ModelSlot>,
}

/// State shared by the mind and its tools.
struct Shared {
    state: Mutex<State>,
    /// Packs the operator has on from the start of every conversation (`config.toml`'s
    /// `memory_enabled`), put back whenever a conversation is loaded.
    default_packs: Mutex<Vec<String>>,
    layers: Layers,
    approver: Arc<dyn Approver>,
    locked: Arc<AtomicBool>,
    /// Whether the shell is sandboxed, as the operator last said with `/permissions`.
    shell_sandboxed: AtomicBool,
    /// Calls a guardrail has stopped, in this session.
    stops: AtomicU32,
    /// The model the system prompt names.
    known_model: Option<String>,
    /// The workspace the system prompt names.
    workspace: Option<String>,
    /// The operator's standing constraints.
    constraints: Vec<constraints::Constraint>,
    reports: mpsc::UnboundedSender<Report>,
}

/// The source of model-switch notes, and the fact the outbox keeps for the model in use.
const MODEL: &str = "model";
/// How a model-switch note begins; the spec and a full stop follow.
const MODEL_SWITCHED: &str = "The operator switched the model to ";
/// The source of the note that a conversation moved, and the fact kept for the workspace.
const WORKSPACE: &str = "workspace";
/// How that note begins; the new workspace and `; ` follow.
const MOVED: &str = "The operator moved this conversation to ";

#[derive(Default)]
struct State {
    goal: Option<Goal>,
    /// Why the goal is paused or exhausted, when it is.
    goal_reason: Option<String>,
    /// Tokens the goal's rounds used, as its bounds count them.
    goal_tokens: u64,
    /// The work generation the goal's last round saw, so a round that changed files is not a
    /// stall even when its check says the same.
    goal_generation: u64,
    todos: Vec<Todo>,
    plan_mode: bool,
    /// The model in use, as `provider/model`, when it is known.
    model: Option<String>,
    /// Where a resumed conversation began, when the operator took it to another workspace.
    came_from: Option<String>,
    outbox: Outbox,
    work: work::Work,
    guard: guard::Guardrails,
    intuition: intuition::Intuition,
    memory: memory::Memory,
    /// Enabled packs, in the order they were enabled.
    enabled: Vec<String>,
    /// The tools of packs loaded on demand, by pack.
    loaded: std::collections::HashMap<String, Vec<Arc<dyn Tool>>>,
    /// Why a pack could not be loaded, the last time it was tried.
    pack_errors: std::collections::HashMap<String, String>,
    spark: spark::Spark,
    /// Requests made in this session; notes expire by it.
    requests: u64,
    prompt_tokens: u64,
    compact_at: Option<u64>,
    /// Whether the session has had a request before this run's.
    seen_prompt: bool,
    /// The latest operator prompt, preserved exactly for a deterministic compaction handoff.
    latest_prompt: Option<String>,
}

impl Shared {
    fn state(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn report(&self, report: Report) {
        // Nobody listening is fine: print mode without -v, for one.
        self.reports.send(report).ok();
    }
}

impl Mind {
    /// A mind for one session, and the receiver of its reports.
    #[must_use]
    pub fn new(settings: Settings) -> (Self, mpsc::UnboundedReceiver<Report>) {
        let (reports, receiver) = mpsc::unbounded_channel();
        let memory = settings
            .memory
            .filter(|_| settings.layers.memory)
            .map_or_else(memory::Memory::default, memory::Memory::open);
        let state = State {
            compact_at: settings.compact_at,
            memory,
            model: settings.model.clone(),
            ..State::default()
        };
        let shared = Arc::new(Shared {
            state: Mutex::new(state),
            default_packs: Mutex::new(Vec::new()),
            layers: settings.layers,
            approver: settings.approver,
            locked: settings.locked,
            shell_sandboxed: AtomicBool::new(settings.shell_sandboxed),
            stops: AtomicU32::new(0),
            known_model: settings.model,
            workspace: settings.workspace,
            constraints: settings.constraints,
            reports,
        });
        let layers = settings.layers;
        let mut base: Vec<Arc<dyn Tool>> = Vec::new();
        if layers.goals {
            base.push(Arc::new(goals::SetGoal::new(Arc::clone(&shared))));
        }
        if layers.todos {
            base.push(Arc::new(todos::TodoTool::new(Arc::clone(&shared))));
        }
        if layers.plan {
            base.push(Arc::new(plan::PlanTool::new(Arc::clone(&shared))));
            base.push(Arc::new(plan::PlanModeTool::new(Arc::clone(&shared))));
        }
        // Questions only where someone can answer them.
        if shared.approver.can_ask() {
            base.push(Arc::new(ask::AskTool::new(Arc::clone(&shared))));
        }
        let mut packs = Vec::new();
        if layers.memory {
            packs.push(memory::pack(&shared));
        }
        if layers.packs {
            packs.extend(settings.packs);
        }
        if layers.packs && !packs.is_empty() {
            base.push(Arc::new(packs::Capabilities::new(
                Arc::clone(&shared),
                &packs,
            )));
        } else {
            // Without the packs layer, the mind's own packs are simply always there.
            for pack in std::mem::take(&mut packs) {
                if let PackTools::Ready(tools) = pack.tools {
                    base.extend(tools);
                }
            }
        }
        let spark_model = settings.spark.filter(|_| layers.spark);
        (
            Self {
                shared,
                base,
                packs,
                spark_model,
            },
            receiver,
        )
    }

    /// Starts the sensors, when they are on. Call it inside the Tokio runtime.
    pub fn start(&self) {
        if self.shared.layers.sensors {
            sensors::spawn(Arc::downgrade(&self.shared));
        }
    }

    /// Picks up an earlier conversation, as when a session is resumed or switched: the goal,
    /// the todo list and the enabled packs are rebuilt from the calls that set them. Plan mode
    /// and the model in use are the user's, not the session's, and stay as they are; what the
    /// conversation told the model of them is read back, so it is told only where it differs.
    pub fn load(&self, history: &[Message]) {
        let mut state = self.shared.state();
        let memory = std::mem::take(&mut state.memory);
        let model = state.model.take();
        let came_from = state.came_from.take();
        let (compact_at, plan_mode) = (state.compact_at, state.plan_mode);
        // How strict the harness decided to be is the session's, not the conversation's: loading
        // a saved one must not put the default back.
        let strictness = state.guard.limits();
        *state = State {
            plan_mode,
            model,
            memory,
            compact_at,
            ..State::default()
        };
        state.guard.set_limits(strictness);
        state.intuition.set_limits(strictness);
        // A conversation taken from another workspace holds that one, until it reads otherwise.
        if let Some(old) = &came_from {
            state.outbox.learned(WORKSPACE, old);
        }
        state.came_from = came_from;
        for message in history {
            match message {
                Message::User { content } => {
                    if prompt_text(content).is_some() {
                        state.seen_prompt = true;
                    }
                    if state.goal.is_none()
                        && let Some(prompt) = prompt_text(content)
                    {
                        state.goal = goals::provisional(&prompt);
                    }
                    recall_facts(&mut state, content);
                }
                Message::Assistant { content } => {
                    for block in content {
                        if let ContentBlock::ToolUse { name, input, .. } = block {
                            replay(&mut state, &self.packs, name, input);
                        }
                    }
                }
            }
        }
        self.apply_default_packs(&mut state);
        let (goal, todos) = (state.goal.clone(), state.todos.clone());
        drop(state);
        if self.shared.layers.goals {
            self.shared.report(Report::Goal(goal));
        }
        if self.shared.layers.todos {
            self.shared.report(Report::Todos(todos));
        }
    }

    /// Has the pack `name` on from the start of every conversation, the one now and each one
    /// [`load`](Self::load)ed later, so the model has its tools without a `capabilities` call.
    /// Only a pack whose tools are known up front (the memory pack) can be: one that loads on
    /// demand, such as an MCP server, still waits to be enabled. Returns whether it was set,
    /// which it is not when the pack does not exist, as when its layer is off.
    pub fn enable_by_default(&self, name: &str) -> bool {
        let known = self
            .packs
            .iter()
            .any(|pack| pack.name == name && matches!(pack.tools, PackTools::Ready(_)));
        if !known {
            return false;
        }
        let mut defaults = self
            .shared
            .default_packs
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        if !defaults.iter().any(|known| known == name) {
            defaults.push(name.to_owned());
        }
        drop(defaults);
        let mut state = self.shared.state();
        let was_on = state.enabled.iter().any(|enabled| enabled == name);
        self.apply_default_packs(&mut state);
        drop(state);
        if !was_on {
            self.shared.report(Report::Pack(name.to_owned()));
        }
        true
    }

    /// Turns on the packs that are on by default, where a conversation has not already.
    fn apply_default_packs(&self, state: &mut State) {
        let defaults = self
            .shared
            .default_packs
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        for name in defaults.iter() {
            if !state.enabled.iter().any(|enabled| enabled == name) {
                state.enabled.push(name.clone());
            }
        }
    }

    /// The compaction point changed, as after a model switch.
    pub fn set_compact_at(&self, tokens: Option<u64>) {
        self.shared.state().compact_at = tokens;
    }

    /// Sets how early the guardrails and the intuition tips step in, from now on: for the start
    /// of a session, or to raise it when the model has shown it needs it. The default changes
    /// nothing.
    pub fn set_strictness(&self, strictness: Strictness) {
        let mut state = self.shared.state();
        state.guard.set_limits(strictness);
        state.intuition.set_limits(strictness);
    }

    /// Calls a guardrail has stopped in this session: what the harness had to step in for. Plan
    /// mode's refusals are not counted: they are the operator's rule, not a model in a loop.
    #[must_use]
    pub fn stops(&self) -> u32 {
        self.shared.stops.load(Ordering::SeqCst)
    }

    /// Files changed since the last check that passed: what a finish should not leave behind.
    #[must_use]
    pub fn unverified_files(&self) -> usize {
        self.shared.state().work.unverified.len()
    }

    /// Switches plan mode on or off at the user's request. While it is on, files stay unchanged
    /// until the user accepts a plan.
    pub fn set_plan_mode(&self, on: bool) {
        if !self.shared.layers.plan {
            return;
        }
        plan::switch(&self.shared, on, false);
    }

    /// The operator turned the shell's sandbox off or on. Plan mode's note to the model says
    /// whether a command can still run while it is on, so the next request brings it up to date.
    pub fn set_shell_sandboxed(&self, sandboxed: bool) {
        self.shared
            .shell_sandboxed
            .store(sandboxed, Ordering::SeqCst);
    }

    /// Where the conversation about to be loaded began, when the operator took it here from
    /// another workspace, as `/cd` does; `None` for one that began here. A moved conversation
    /// is told once, on the next request, so it reads paths from before as the old
    /// workspace's. Call it before [`load`](Self::load), which keeps it.
    pub fn came_from(&self, workspace: Option<&str>) {
        let mut state = self.shared.state();
        if let Some(workspace) = workspace {
            state.outbox.learned(WORKSPACE, workspace);
        }
        state.came_from = workspace.map(str::to_owned);
    }

    /// The operator switched the model to `spec`. The system prompt still names the model the
    /// session started with, so the next request tells the model, unless it is back on the one
    /// it already knows.
    pub fn model_switched(&self, spec: &str) {
        self.shared.state().model = Some(spec.to_owned());
    }

    /// How each pack stands: whether the agent enabled it, its tools when known, and why it
    /// last failed to load.
    #[must_use]
    pub fn packs(&self) -> Vec<PackStatus> {
        let state = self.shared.state();
        self.packs
            .iter()
            .map(|pack| PackStatus {
                name: pack.name.clone(),
                enabled: state.enabled.contains(&pack.name),
                tools: state
                    .loaded
                    .get(&pack.name)
                    .map(|tools| tools.iter().map(|tool| tool.spec().name).collect())
                    .or_else(|| pack.names()),
                error: state.pack_errors.get(&pack.name).cloned(),
            })
            .collect()
    }

    /// Enables the pack `name` for the operator, loading its tools if need be: the same as the
    /// model's `capabilities` call, so the interface hears about it either way.
    ///
    /// # Errors
    ///
    /// Says when no pack has that name, or its tools could not be loaded.
    pub async fn enable_pack(&self, name: &str) -> Result<Vec<String>, String> {
        packs::enable(&self.shared, &self.packs, name).await
    }

    /// Takes the pack `name` off the model's list, leaving its tools loaded so enabling it again
    /// costs nothing. A server's process is not stopped.
    ///
    /// # Errors
    ///
    /// Says when no pack has that name.
    pub fn disable_pack(&self, name: &str) -> Result<(), String> {
        if !self.packs.iter().any(|pack| pack.name == name) {
            let names: Vec<&str> = self.packs.iter().map(|pack| pack.name.as_str()).collect();
            return Err(format!(
                "No pack is named `{name}`. The packs are: {}.",
                names.join(", ")
            ));
        }
        self.shared
            .state()
            .enabled
            .retain(|enabled| enabled != name);
        self.shared.report(Report::Pack(name.to_owned()));
        Ok(())
    }

    /// Drops a pack's loaded tools and its last failure, and enables it again.
    ///
    /// # Errors
    ///
    /// Says when no pack has that name, or its tools could not be loaded.
    pub async fn retry_pack(&self, name: &str) -> Result<Vec<String>, String> {
        {
            let mut state = self.shared.state();
            state.loaded.remove(name);
            state.pack_errors.remove(name);
        }
        self.enable_pack(name).await
    }

    /// Whether plan mode is on.
    #[must_use]
    pub fn plan_mode(&self) -> bool {
        self.shared.state().plan_mode
    }

    /// The current goal.
    #[must_use]
    pub fn goal(&self) -> Option<Goal> {
        self.shared.state().goal.clone()
    }

    /// The goal's check, bounds, progress and status, for the session to keep. Write it whenever
    /// the goal changes, and when it is met or exhausted.
    #[must_use]
    pub fn goal_state(&self) -> GoalState {
        goals::state_of(&self.shared.state())
    }

    /// Rebuilds the goal's check and evidence from a session's `goal-state` entry, after
    /// [`Mind::load`]: what the model's own calls say stays as they left it. A goal that was
    /// active when the session stopped comes back paused, so `/goal resume` picks it up.
    pub fn load_goal_state(&self, entry: &GoalState) {
        let mut state = self.shared.state();
        goals::restore(&mut state, entry);
        let goal = state.goal.clone();
        drop(state);
        if self.shared.layers.goals {
            self.shared.report(Report::Goal(goal));
        }
    }

    /// `/goal`: arms a goal from the operator's words and its flags, or states the goal alone
    /// when there is none.
    ///
    /// # Errors
    ///
    /// Returns the message of [`parse_goal_args`] when the flags cannot be read.
    pub fn arm_goal(&self, args: &str) -> Result<GoalSpec, String> {
        let spec = goals::parse_goal_args(args)?;
        let mut state = self.shared.state();
        goals::arm(&mut state, &spec);
        let goal = state.goal.clone();
        drop(state);
        self.shared.report(Report::Goal(goal));
        Ok(spec)
    }

    /// `/goal pause`: stops the loop, keeping its rounds. Returns whether it was looping.
    #[must_use]
    pub fn pause_goal(&self) -> bool {
        self.goal_changed(|state| goals::pause(state, "paused by the operator"))
    }

    /// `/goal resume`: goes on from the remaining rounds. Returns whether it was paused.
    #[must_use]
    pub fn resume_goal(&self) -> bool {
        self.goal_changed(goals::resume)
    }

    /// `/goal clear`: drops the goal and stops the loop. Returns whether there was one.
    #[must_use]
    pub fn clear_goal(&self) -> bool {
        self.goal_changed(goals::clear)
    }

    /// Puts `text`, a model's wording of the first request, on the goal while it is still the
    /// provisional one taken from that request; the agent's or the operator's goal stays.
    /// Returns whether the goal changed.
    #[must_use]
    pub fn reword_goal(&self, text: &str) -> bool {
        let mut state = self.shared.state();
        let changed = goals::reword(&mut state, text);
        let goal = state.goal.clone();
        drop(state);
        if changed {
            self.shared.report(Report::Goal(goal));
        }
        changed
    }

    fn goal_changed(&self, change: fn(&mut State) -> bool) -> bool {
        let mut state = self.shared.state();
        let changed = change(&mut state);
        let goal = state.goal.clone();
        drop(state);
        if changed {
            self.shared.report(Report::Goal(goal));
        }
        changed
    }

    /// The current todo list.
    #[must_use]
    pub fn todos(&self) -> Vec<Todo> {
        self.shared.state().todos.clone()
    }

    /// Remembered facts, for display.
    #[must_use]
    pub fn facts(&self) -> Vec<Fact> {
        self.shared.state().memory.facts()
    }

    /// Keeps `text` in `scope`, as the `remember` tool does: for the harness itself to write a
    /// fact it learned, such as the ones read from a finished run.
    ///
    /// # Errors
    ///
    /// Says why when the memory layer is off, or the fact is empty or too long.
    pub fn remember(&self, text: &str, scope: Scope) -> Result<Fact, String> {
        if !self.shared.layers.memory {
            return Err("the memory layer is off".to_owned());
        }
        self.shared.state().memory.remember(text, scope)
    }

    /// Forgets the fact `id`, as the `forget` tool does: for the operator's own `/memory forget`.
    ///
    /// # Errors
    ///
    /// Says why when the memory layer is off, or there is no such fact.
    pub fn forget(&self, id: &str) -> Result<Fact, String> {
        if !self.shared.layers.memory {
            return Err("the memory layer is off".to_owned());
        }
        self.shared.state().memory.forget(id)
    }

    /// The prompt for a spark, when the layer is on and one may go out now.
    fn spark_prompt(&self, state: &mut State, why: &str) -> Option<String> {
        self.spark_model.as_ref()?;
        state.spark.take(why)
    }

    fn ask_spark(&self, prompt: String) {
        if let Some(model) = &self.spark_model {
            spark::ask(Arc::downgrade(&self.shared), model, prompt);
        }
    }

    fn new_run(&self, prompt: &str) {
        let mut state = self.shared.state();
        state.latest_prompt = Some(prompt.to_owned());
        let first = !state.seen_prompt;
        state.seen_prompt = true;
        state.work.new_run();
        state.guard.new_run();
        state.spark.new_run(prompt);
        let goal_changed = if self.shared.layers.goals && state.goal.is_none() {
            state.goal = goals::provisional(prompt);
            Some(state.goal.clone())
        } else {
            None
        };
        if self.shared.layers.memory {
            // The files are shared by every session of a daemon. Reading them again before the
            // recall is what makes a fact remembered in another chat reach this one at once.
            state.memory.reload();
            if let Some(text) = state.memory.recall(prompt) {
                state.outbox.offer(Pending::lasting("memory", text, 2));
            }
        }
        if self.shared.layers.intuition {
            let tip = state.intuition.new_run(prompt, first);
            if let Some(tip) = tip {
                state.outbox.offer(tip);
            }
        }
        drop(state);
        if let Some(goal) = goal_changed {
            self.shared.report(Report::Goal(goal));
        }
    }
}

/// The user's words in a turn, if it has any: text blocks, not tool results or notes.
fn prompt_text(content: &[ContentBlock]) -> Option<String> {
    let text: Vec<&str> = content
        .iter()
        .filter_map(|block| match block {
            // What the operator typed; files and command output they attached are not the request.
            ContentBlock::Text { text } if !is_attachment(text) => Some(text.as_str()),
            _ => None,
        })
        .collect();
    (!text.is_empty()).then(|| text.join("\n"))
}

/// Reads back what a past user turn told the model of its facts: plan-mode and model-switch
/// notes, and the answer to a plan accepted in plan mode.
fn recall_facts(state: &mut State, content: &[ContentBlock]) {
    for block in content {
        match block {
            ContentBlock::Note { source, text, .. } if source == plan::SOURCE => {
                state.outbox.learned(plan::SOURCE, plan::from_note(text));
            }
            ContentBlock::Note { source, text, .. } if source == WORKSPACE => {
                if let Some(workspace) = text
                    .strip_prefix(MOVED)
                    .and_then(|rest| rest.split_once("; "))
                    .map(|(workspace, _)| workspace)
                {
                    state.outbox.learned(WORKSPACE, workspace);
                }
            }
            ContentBlock::Note { source, text, .. } if source == MODEL => {
                // The spec ends at the first full stop followed by a space (a family note
                // follows), or at the last character: a spec holds dots (`v4.1`), never `. `.
                if let Some(spec) = text.strip_prefix(MODEL_SWITCHED).and_then(|rest| {
                    rest.split_once(". ")
                        .map(|(spec, _)| spec)
                        .or_else(|| rest.strip_suffix('.'))
                }) {
                    state.outbox.learned(MODEL, spec);
                }
            }
            ContentBlock::ToolResult {
                content,
                is_error: false,
                ..
            } => {
                if let Some(value) = plan::from_result(content) {
                    state.outbox.learned(plan::SOURCE, value);
                }
            }
            _ => {}
        }
    }
}

/// Applies a past call of one of the mind's tools to `state`.
fn replay(state: &mut State, packs: &[packs::Pack], name: &str, input: &serde_json::Value) {
    match name {
        "set_goal" => goals::replay(state, input),
        "todo" => todos::replay(state, input),
        "capabilities" => {
            // Packs loaded on demand stay off: loading them takes a call. The model can enable
            // them again.
            if let Some(pack) = input.get("enable").and_then(serde_json::Value::as_str)
                && packs
                    .iter()
                    .any(|known| known.name == pack && matches!(known.tools, PackTools::Ready(_)))
                && !state.enabled.iter().any(|enabled| enabled == pack)
            {
                state.enabled.push(pack.to_owned());
            }
        }
        _ => {}
    }
}

impl prometheus_agent::Mind for Mind {
    fn automatic_deliberation(&self) -> bool {
        self.shared.layers.deliberation
    }

    fn automatic_review(&self) -> bool {
        self.shared.layers.review
    }

    fn reopen_goal(&self) {
        goals::reopen(&mut self.shared.state());
    }

    fn change_evidence(&self) -> Option<prometheus_agent::evidence::ChangeEvidence> {
        Some(self.shared.state().work.evidence())
    }

    fn handoff(&self) -> Option<String> {
        let state = self.shared.state();
        let mut sections = Vec::new();
        if let Some(prompt) = &state.latest_prompt {
            sections.push(format!("Latest operator request:\n{prompt}"));
        }
        if let Some(goal) = goals::carry_over(&state) {
            sections.push(goal);
        }
        if let Some(constraints) = constraints::note(&self.shared.constraints) {
            sections.push(constraints);
        }
        if state.work.generation > 0 || !state.work.unverified.is_empty() {
            sections.push(format!(
                "Work generation: {}\nChanged files without a later passing check: {}\nLast \
                 recognized check passed: {:?}",
                state.work.generation,
                if state.work.unverified.is_empty() {
                    "none".to_owned()
                } else {
                    state.work.unverified.join(", ")
                },
                state.work.last_check
            ));
        }
        (!sections.is_empty()).then(|| sections.join("\n\n"))
    }

    fn open_todos(&self) -> Vec<String> {
        if !self.shared.layers.todos {
            return Vec::new();
        }
        self.todos()
            .into_iter()
            .filter(|todo| todo.status != todos::Status::Done)
            .map(|todo| todo.text)
            .collect()
    }

    fn observe(&self, event: &Event) {
        match event {
            Event::Appended(Message::User { content }) => {
                if let Some(prompt) = prompt_text(content) {
                    self.new_run(&prompt);
                }
            }
            Event::TurnEnded { usage, .. } => {
                let mut state = self.shared.state();
                state.prompt_tokens = prometheus_agent::prompt_size(*usage);
                if self.shared.layers.intuition {
                    let (tokens, limit) = (state.prompt_tokens, state.compact_at);
                    let todos = self.shared.layers.todos;
                    if let Some(tip) = state.intuition.pressure(tokens, limit, todos) {
                        state.outbox.offer(tip);
                    }
                }
            }
            Event::Trimmed { ids, .. } => self.shared.state().guard.cleared(ids),
            Event::Compacted { .. } => {
                let mut state = self.shared.state();
                // The results the guardrails remember went into the summary: a re-read is allowed.
                state.guard.compacted();
                state.intuition.compacted();
                state.outbox.compacted();
                if let Some(text) = goals::carry_over(&state) {
                    state.outbox.offer(Pending::lasting("goal", text, 3));
                }
            }
            _ => {}
        }
    }

    fn guard(&self, call: &ToolCall, read_only: bool) -> Option<String> {
        if self.shared.layers.plan
            && let Some(reason) = plan::guard(&self.shared, call, read_only)
        {
            return Some(reason);
        }
        if !self.shared.layers.guardrails {
            return None;
        }
        let mut state = self.shared.state();
        let generation = state.work.generation;
        state
            .guard
            .set_enhanced(self.shared.layers.deliberation || self.shared.layers.spark);
        if let Some(advisory) = state.guard.advisory(call) {
            state.outbox.offer(Pending::turn("guard", advisory, 2));
        }
        let reason = state.guard.check(call, generation);
        // A stopped loop is the clearest sign of a stuck run.
        let spark = reason
            .as_ref()
            .and_then(|reason| self.spark_prompt(&mut state, reason));
        drop(state);
        if let Some(prompt) = spark {
            self.ask_spark(prompt);
        }
        if let Some(reason) = &reason {
            self.shared.stops.fetch_add(1, Ordering::SeqCst);
            self.shared.report(Report::Stopped {
                tool: call.name.clone(),
                reason: reason.clone(),
            });
        }
        reason
    }

    fn halt(&self) -> Option<String> {
        if !self.shared.layers.guardrails {
            return None;
        }
        self.shared.state().guard.halt()
    }

    fn finished(&self, finished: &Finished<'_>) {
        let mut state = self.shared.state();
        let effect = state.work.record(finished);
        if self.shared.layers.guardrails && finished.ran {
            let generation = state.work.generation;
            state.guard.record(finished, generation);
        }
        if self.spark_model.is_some() {
            let summary = format!("{} {}", finished.call.name, finished.summary);
            let stuck = state.spark.record(
                summary,
                !finished.outcome.is_error,
                &finished.outcome.content,
            );
            let why = "four calls in a row failed";
            if let Some(prompt) = stuck.then(|| self.spark_prompt(&mut state, why)).flatten() {
                drop(state);
                self.ask_spark(prompt);
                return;
            }
        }
        if self.shared.layers.intuition {
            let tip = {
                let State {
                    intuition, work, ..
                } = &mut *state;
                intuition.after(&effect, work)
            };
            if let Some(tip) = tip {
                state.outbox.offer(tip);
            }
        }
    }

    fn footer(&self, finished: &Finished<'_>) -> Option<String> {
        if !finished.changes_files {
            return None;
        }
        let state = self.shared.state();
        let changed = state.work.unverified.len();
        // Named when there are few enough to read at a glance: `(a.rs, b.rs)`.
        let files = (changed <= 3).then(|| format!(" ({})", state.work.unverified.join(", ")));
        let last = match state.work.last_check {
            Some(true) => "the last check passed",
            Some(false) => "the last check failed",
            None => "no check has run this session",
        };
        drop(state);
        if changed == 0 {
            return None;
        }
        Some(format!(
            "[verification state] {changed} file{} changed since {last}{}",
            if changed == 1 { "" } else { "s" },
            files.unwrap_or_default(),
        ))
    }

    fn note(&self) -> Option<Note> {
        let mut state = self.shared.state();
        state.requests += 1;
        let request = state.requests;
        // The operator's constraints are a standing fact: offered until the model holds them,
        // and again after a compaction, when the summary may have left them out.
        if let Some(pending) = constraints::pending(&self.shared.constraints) {
            state.outbox.offer(pending);
        }
        // The facts as they stand now, first, so they win a tie: the model hears only those
        // that differ from what it holds.
        if self.shared.layers.plan {
            plan::restate(
                &mut state,
                self.shared.shell_sandboxed.load(Ordering::SeqCst),
            );
        }
        if let Some(model) = state.model.clone() {
            state
                .outbox
                .fact(MODEL, &model, self.shared.known_model.as_deref(), 3, || {
                    // The new model hears the note its family needs, as a session started on it
                    // would in its prompt.
                    prometheus_agent::family_note(&model).map_or_else(
                        || format!("{MODEL_SWITCHED}{model}."),
                        |note| format!("{MODEL_SWITCHED}{model}. {note}"),
                    )
                });
        }
        if let Some(workspace) = &self.shared.workspace {
            let old = state.came_from.clone().unwrap_or_default();
            state
                .outbox
                .fact(WORKSPACE, workspace, Some(workspace), 3, || {
                    format!(
                        "{MOVED}{workspace}; what came before happened in {old}, so paths from \
                         then are relative to it."
                    )
                });
        }
        if self.shared.layers.intuition {
            let has_todos = !state.todos.is_empty() || !self.shared.layers.todos;
            if let Some(tip) = state.intuition.before_request(has_todos) {
                state.outbox.offer(tip);
            }
        }
        state.outbox.take(request)
    }

    fn goal_loop(&self, elapsed: std::time::Duration, tokens: u64) -> prometheus_agent::goal::Loop {
        let mut state = self.shared.state();
        state.goal_tokens += tokens;
        let before = state.goal.as_ref().map(|goal| goal.status);
        let planned = goals::plan(&mut state, elapsed);
        let changed = before != state.goal.as_ref().map(|goal| goal.status);
        let goal = state.goal.clone();
        drop(state);
        if changed {
            self.shared.report(Report::Goal(goal));
        }
        planned
    }

    fn checked(&self, evidence: Evidence) -> LoopOutcome {
        let mut state = self.shared.state();
        let command = state
            .goal
            .as_ref()
            .and_then(|goal| goal.check.as_ref())
            .map_or_else(String::new, |check| check.command.clone());
        let call = prometheus_ai::ToolCall {
            id: format!("goal-{}", evidence.round),
            name: "bash".to_owned(),
            input: serde_json::json!({"command": command}),
            input_error: None,
        };
        let outcome = if evidence.ok {
            prometheus_agent::Outcome::ok(evidence.tail.clone())
                .with_exit(evidence.exit.unwrap_or(0))
        } else {
            prometheus_agent::Outcome::error(evidence.tail.clone())
        };
        state.work.record(&Finished {
            call: &call,
            summary: &command,
            ran: true,
            changes_files: true,
            outcome: &outcome,
        });
        let outcome = goals::checked(&mut state, &evidence);
        let goal = state.goal.clone();
        drop(state);
        self.shared.report(Report::Goal(goal));
        outcome
    }

    fn goal_event(&self) -> Option<GoalEvent> {
        let state = self.shared.state();
        let goal = state.goal.as_ref()?;
        Some(GoalEvent {
            text: goal.text.clone(),
            round: goal.progress.rounds,
            max_rounds: goal.bounds.max_rounds,
            status: goal.status,
            check: goal.check.clone(),
            evidence: goal.progress.evidence.clone(),
            reason: state.goal_reason.clone(),
        })
    }

    fn tools(&self) -> Vec<Arc<dyn Tool>> {
        let state = self.shared.state();
        let mut tools = self.base.clone();
        for name in &state.enabled {
            match self
                .packs
                .iter()
                .find(|pack| &pack.name == name)
                .map(|pack| &pack.tools)
            {
                Some(PackTools::Ready(ready)) => tools.extend(ready.iter().cloned()),
                Some(PackTools::Later(_)) => {
                    tools.extend(state.loaded.get(name).into_iter().flatten().cloned());
                }
                None => {}
            }
        }
        drop(state);
        tools
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use prometheus_agent::Context;
    use prometheus_agent::goal::{Bound, Bounds, Check, Evidence, Expect, Loop, Progress, Status};
    use prometheus_ai::scripted::{Scripted, reply};
    use prometheus_ai::{StopReason, ToolSpec};
    use prometheus_policy::{Access, Mode, Policy};
    use serde_json::json;
    use tempfile::TempDir;

    use super::*;

    #[test]
    fn attached_files_and_command_output_are_not_the_prompt() {
        let content = vec![
            ContentBlock::Text {
                text: "[the operator ran: ls · exit 0]\nsrc".to_owned(),
            },
            ContentBlock::Text {
                text: "[attached by the operator: a.txt · 1 line]\nhello".to_owned(),
            },
            ContentBlock::Text {
                text: "what is in a.txt?".to_owned(),
            },
        ];
        assert_eq!(prompt_text(&content).as_deref(), Some("what is in a.txt?"));
    }

    fn arm_goal(mind: &Mind, args: &str) {
        mind.arm_goal(args).expect("arm");
    }

    /// A mind with every layer on, for a temporary workspace.
    fn mind() -> (TempDir, Arc<Mind>, mpsc::UnboundedReceiver<Report>) {
        let dir = tempfile::tempdir().expect("temporary directory");
        let policy = Policy::new(Mode::WorkspaceWrite, dir.path(), true).expect("policy");
        let context = Context::new(policy, dir.path().join(".output"));
        let layers = Layers::default();
        let (mind, reports) = Mind::new(Settings {
            layers,
            approver: prometheus_agent::asking(Arc::new(Allow), "check"),
            locked: Arc::clone(&context.locked),
            shell_sandboxed: true,
            compact_at: None,
            memory: None,
            packs: Vec::new(),
            spark: None,
            model: None,
            workspace: None,
            constraints: Vec::new(),
        });
        (dir, Arc::new(mind), reports)
    }

    /// A pack on by default has its tools from the start and again after a conversation loads.
    #[test]
    fn a_pack_on_by_default_stays_on_across_a_load() {
        let (_dir, mind, _reports) = mind();
        let names = |mind: &Mind| -> Vec<String> {
            prometheus_agent::Mind::tools(mind)
                .iter()
                .map(|tool| tool.spec().name)
                .collect()
        };
        assert!(
            !names(&mind).contains(&"remember".to_owned()),
            "off at first"
        );
        assert!(!mind.enable_by_default("nonesuch"), "no such pack");
        assert!(mind.enable_by_default("memory"));
        assert!(names(&mind).contains(&"remember".to_owned()), "on at once");
        mind.load(&[]);
        assert!(
            names(&mind).contains(&"remember".to_owned()),
            "still on after a load"
        );
        assert!(names(&mind).contains(&"forget".to_owned()));
    }

    /// Another mind, beside one a test already has.
    fn new_mind() -> (TempDir, Arc<Mind>, mpsc::UnboundedReceiver<Report>) {
        mind()
    }

    /// A mind with memory kept in `files`.
    fn mind_with_memory(
        dir: &TempDir,
        files: &MemoryFiles,
    ) -> (Arc<Mind>, mpsc::UnboundedReceiver<Report>) {
        let policy = Policy::new(Mode::WorkspaceWrite, dir.path(), true).expect("policy");
        let context = Context::new(policy, dir.path().join(".output"));
        let (mind, reports) = Mind::new(Settings {
            layers: Layers::default(),
            approver: prometheus_agent::asking(Arc::new(Allow), "check"),
            locked: Arc::clone(&context.locked),
            shell_sandboxed: true,
            compact_at: None,
            memory: Some(files.clone()),
            packs: Vec::new(),
            spark: None,
            model: None,
            workspace: None,
            constraints: Vec::new(),
        });
        (Arc::new(mind), reports)
    }

    #[test]
    fn a_fact_remembered_in_one_session_reaches_another_at_its_next_request() {
        let dir = tempfile::tempdir().expect("temporary directory");
        let files = MemoryFiles {
            user: dir.path().join("user.jsonl"),
            project: dir.path().join("project.jsonl"),
        };
        let (room, _room_reports) = mind_with_memory(&dir, &files);
        let (thread, _thread_reports) = mind_with_memory(&dir, &files);
        room.remember("Master likes green tea.", Scope::Project)
            .expect("kept");
        thread.new_run("What does Master like to drink?");
        assert!(
            thread
                .facts()
                .iter()
                .any(|fact| fact.text == "Master likes green tea."),
            "the other session's next request sees the fact it did not open with"
        );
        room.forget("p1").expect("forgotten");
        thread.new_run("What does Master like to drink?");
        assert!(
            !thread.facts().iter().any(|fact| fact.id == "p1"),
            "a forget in one session is seen by the other"
        );
    }

    /// Approves everything.
    struct Allow;

    impl Approver for Allow {
        fn approve<'a>(
            &'a self,
            _approval: &'a prometheus_agent::Approval,
        ) -> futures_util::future::BoxFuture<'a, prometheus_agent::Verdict> {
            Box::pin(async { prometheus_agent::Verdict::Allow })
        }
    }

    /// The `bash` the check runs through, recording each command it is asked to run.
    #[derive(Default)]
    struct Shell {
        calls: AtomicUsize,
    }

    impl Tool for Shell {
        fn spec(&self) -> ToolSpec {
            ToolSpec {
                name: "bash".to_owned(),
                description: "A check.".to_owned(),
                input_schema: json!({"type": "object"}),
            }
        }

        fn is_read_only(&self, _input: &serde_json::Value) -> bool {
            false
        }

        fn access(&self, input: &serde_json::Value, _context: &Context) -> Result<Access, String> {
            Ok(Access::command(
                input
                    .get("command")
                    .and_then(serde_json::Value::as_str)
                    .unwrap_or(""),
            ))
        }

        fn summary(&self, input: &serde_json::Value) -> String {
            input
                .get("command")
                .and_then(serde_json::Value::as_str)
                .unwrap_or("")
                .to_owned()
        }

        fn run<'a>(
            &'a self,
            input: serde_json::Value,
            _context: &'a Context,
        ) -> futures_util::future::BoxFuture<'a, prometheus_agent::Outcome> {
            Box::pin(async move {
                let run = self.calls.fetch_add(1, Ordering::SeqCst);
                let command = input
                    .get("command")
                    .and_then(serde_json::Value::as_str)
                    .unwrap_or("");
                match command {
                    "missing" => prometheus_agent::Outcome::error(
                        "Cannot start the shell: No such file or directory.",
                    ),
                    "true" => prometheus_agent::Outcome::ok(""),
                    "false" => prometheus_agent::Outcome::error("\n[exit code 1]"),
                    "third" if run < 2 => {
                        prometheus_agent::Outcome::error("not yet\n[exit code 1]")
                    }
                    "third" => prometheus_agent::Outcome::ok("all ok"),
                    other => prometheus_agent::Outcome::error(format!("{other}\n[exit code 2]")),
                }
            })
        }
    }

    fn arm(mind: &Mind, command: &str, expect: Expect, bounds: Bounds) {
        let spec = GoalSpec {
            text: "make the check pass".to_owned(),
            success: None,
            out_of_scope: Vec::new(),
            stop_when: None,
            check: Some(Check {
                command: command.to_owned(),
                expect,
                timeout: 30,
            }),
            bounds,
        };
        let mut state = mind.shared.state();
        goals::arm(&mut state, &spec);
    }

    fn status(mind: &Mind) -> Status {
        mind.goal().expect("a goal").status
    }

    fn scripted(count: usize) -> Vec<prometheus_ai::Response> {
        (0..count)
            .map(|_| {
                let mut response = reply(
                    vec![prometheus_ai::ContentBlock::Text {
                        text: "done".to_owned(),
                    }],
                    StopReason::EndTurn,
                );
                response.usage = prometheus_ai::Usage {
                    input: 10,
                    output: 5,
                    cache_read: 0,
                    cache_write: 0,
                };
                response
            })
            .collect()
    }

    fn run(
        mind: &Arc<Mind>,
        shell: Arc<Shell>,
        replies: usize,
    ) -> (Vec<Event>, prometheus_agent::RunOutcome) {
        run_in(
            PathBuf::from("/tmp").as_path(),
            vec![shell as Arc<dyn Tool>],
            mind,
            replies,
        )
    }

    fn run_in(
        workspace: &std::path::Path,
        tools: Vec<Arc<dyn Tool>>,
        mind: &Arc<Mind>,
        replies: usize,
    ) -> (Vec<Event>, prometheus_agent::RunOutcome) {
        let policy = Policy::new(Mode::Unrestricted, workspace, true).expect("policy");
        let context = Context::new(policy, workspace.join(".output"));
        let mut agent = prometheus_agent::Agent::new(
            Arc::new(Scripted::new(scripted(replies))) as _,
            tools,
            Arc::new(Allow),
            context,
            prometheus_agent::Config {
                model: "scripted".to_owned(),
                system: Vec::new(),
                max_tokens: None,
                tool_deadline: std::time::Duration::from_secs(30),
                compact_at: None,
                report: None,
                style: None,
            },
        )
        .with_mind(Arc::clone(mind) as Arc<dyn prometheus_agent::Mind>);
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .expect("runtime");
        let mut events = Vec::new();
        let outcome = runtime
            .block_on(agent.run("do it", &mut |event| events.push(event)))
            .expect("run");
        (events, outcome)
    }

    #[test]
    fn a_real_check_that_flips_on_the_third_run_meets_the_goal() {
        use std::os::unix::fs::PermissionsExt as _;

        let (dir, mind, _reports) = mind();
        let counter = dir.path().join("runs");
        let script = dir.path().join("check.sh");
        std::fs::write(
            &script,
            format!(
                "n=$(cat '{counter}' 2>/dev/null || echo 0)\nn=$((n + 1))\necho \"$n\" > \
                 '{counter}'\necho \"run $n\"\ntest \"$n\" -ge 3\n",
                counter = counter.display()
            ),
        )
        .expect("script");
        std::fs::set_permissions(&script, std::fs::Permissions::from_mode(0o755)).expect("chmod");
        arm(
            &mind,
            &format!("{}", script.display()),
            Expect::ExitZero,
            Bounds::default(),
        );
        // The check runs through the real `bash` tool, in the workspace the agent uses.
        let bash = Arc::new(prometheus_tools::Bash::new(None));
        let (events, outcome) = run_in(dir.path(), vec![bash as Arc<dyn Tool>], &mind, 3);

        assert_eq!(outcome.turns, 3, "three rounds, the third proving it");
        assert_eq!(status(&mind), Status::Met);
        assert_eq!(
            std::fs::read_to_string(&counter).expect("count"),
            "3\n",
            "the harness itself ran the check three times"
        );
        let met = events.iter().find_map(|event| match event {
            Event::Goal(goal) if goal.status == Status::Met => Some(goal.clone()),
            _ => None,
        });
        let met = met.expect("a met goal event");
        assert_eq!(met.round, 3);
        assert!(met.line().contains("goal met"));
        assert_eq!(
            met.evidence.expect("evidence").exit,
            Some(0),
            "the check's own exit code is the proof"
        );
    }

    #[test]
    fn a_goal_without_a_check_never_loops() {
        let (_dir, mind, _reports) = mind();
        let mut state = mind.shared.state();
        state.goal = Some(Goal {
            text: "label".to_owned(),
            provisional: false,
            done: false,
            check: None,
            bounds: Bounds::default(),
            progress: Progress::default(),
            status: Status::Active,
            ..Goal::default()
        });
        assert_eq!(
            goals::plan(&mut state, std::time::Duration::ZERO),
            Loop::Idle
        );
        drop(state);
        let (_events, outcome) = run(&mind, Arc::new(Shell::default()), 1);
        assert_eq!(outcome.turns, 1);
        assert_eq!(status(&mind), Status::Active);
    }

    #[test]
    fn a_goal_loops_until_its_check_passes() {
        let (_dir, mind, _reports) = mind();
        arm(&mind, "third", Expect::ExitZero, Bounds::default());
        let shell = Arc::new(Shell::default());
        let (events, outcome) = run(&mind, Arc::clone(&shell), 3);

        assert_eq!(shell.calls.load(Ordering::SeqCst), 3, "three checks ran");
        assert_eq!(outcome.turns, 3);
        assert_eq!(status(&mind), Status::Met);
        let goal = mind.goal().expect("a goal");
        assert!(goal.done);
        assert_eq!(goal.progress.rounds, 3);
        assert!(events.iter().any(|event| matches!(
            event,
            Event::Goal(goal) if goal.status == Status::Met && goal.round == 3
        )));
        let (_events, outcome) = run(&mind, shell, 1);
        assert_eq!(outcome.turns, 1, "a met goal does not loop again");
        assert_eq!(status(&mind), Status::Met);
    }

    #[test]
    fn a_check_that_never_passes_stops_at_max_rounds() {
        let (_dir, mind, _reports) = mind();
        arm(
            &mind,
            "false",
            Expect::ExitZero,
            Bounds {
                max_rounds: 2,
                ..Bounds::default()
            },
        );
        let (_events, outcome) = run(&mind, Arc::new(Shell::default()), 3);
        assert_eq!(outcome.turns, 2);
        assert_eq!(status(&mind), Status::Exhausted);
        assert!(
            mind.shared
                .state()
                .goal_reason
                .as_deref()
                .is_some_and(|why| why.contains("--max-rounds"))
        );
    }

    #[test]
    fn a_check_that_passes_but_leaves_files_unverified_is_not_met() {
        let (_dir, mind, _reports) = mind();
        mind.shared.state().work.unverified = vec!["src/lib.rs".to_owned()];
        arm(
            &mind,
            "true",
            Expect::ExitZero,
            Bounds {
                max_rounds: 2,
                ..Bounds::default()
            },
        );
        let (events, outcome) = run(&mind, Arc::new(Shell::default()), 3);
        assert_eq!(outcome.turns, 2);
        let goal = mind.goal().expect("a goal");
        assert!(!goal.done);
        assert_eq!(goal.status, Status::Exhausted);
        assert!(events.iter().any(|event| matches!(
            event,
            Event::Appended(prometheus_ai::Message::User { content })
                if content.iter().any(|block| matches!(
                    block,
                    prometheus_ai::ContentBlock::Note { text, .. }
                        if text.contains("src/lib.rs")
                ))
        )));
    }

    #[test]
    fn identical_evidence_pauses_at_max_stalls() {
        let (_dir, mind, _reports) = mind();
        arm(
            &mind,
            "false",
            Expect::ExitZero,
            Bounds {
                max_stalls: 2,
                ..Bounds::default()
            },
        );
        // The first failed check is no stall; the second says the same, and the third says it
        // again: with `max_stalls: 2`, the goal pauses on the third round.
        let (_events, outcome) = run(&mind, Arc::new(Shell::default()), 3);
        assert_eq!(outcome.turns, 3);
        assert_eq!(status(&mind), Status::Paused);
        assert_eq!(
            mind.shared.state().goal_reason.as_deref(),
            Some(
                "the goal stopped making progress; the harness stops here rather than spend \
                 more. To go on, raise `--max-stalls` (`/goal resume` keeps these rounds)."
            )
        );
    }

    #[test]
    fn a_check_that_cannot_run_is_inconclusive() {
        let (_dir, mind, _reports) = mind();
        arm(
            &mind,
            "missing",
            Expect::NotContains("x".to_owned()),
            Bounds {
                max_stalls: 3,
                ..Bounds::default()
            },
        );
        // Each inconclusive check counts as a stall, so the goal pauses instead of looping on a
        // check that cannot prove anything.
        let (_events, outcome) = run(&mind, Arc::new(Shell::default()), 3);
        assert_eq!(outcome.turns, 3);
        let goal = mind.goal().expect("a goal");
        assert_eq!(goal.status, Status::Paused);
        let evidence = goal.progress.evidence.expect("evidence");
        assert!(!evidence.ok);
        assert_eq!(evidence.exit, None);
        assert_eq!(evidence.round, 2);
    }

    #[test]
    fn a_missing_check_command_is_no_pass() {
        // The agent runs no `bash` tool from the mind: without one the check cannot run.
        let (_dir, mind, _reports) = mind();
        arm(
            &mind,
            "true",
            Expect::ExitZero,
            Bounds {
                max_stalls: 1,
                ..Bounds::default()
            },
        );
        let policy =
            Policy::new(Mode::Unrestricted, PathBuf::from("/tmp").as_path(), true).expect("policy");
        let context = Context::new(policy, PathBuf::from("/tmp/prometheus-test-output"));
        let mut agent = prometheus_agent::Agent::new(
            Arc::new(Scripted::new(scripted(2))) as _,
            Vec::new(),
            Arc::new(Allow),
            context,
            prometheus_agent::Config {
                model: "scripted".to_owned(),
                system: Vec::new(),
                max_tokens: None,
                tool_deadline: std::time::Duration::from_secs(30),
                compact_at: None,
                report: None,
                style: None,
            },
        )
        .with_mind(Arc::clone(&mind) as Arc<dyn prometheus_agent::Mind>);
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .expect("runtime");
        let outcome = runtime
            .block_on(agent.run("do it", &mut |_event| {}))
            .expect("run");
        assert_eq!(outcome.turns, 1, "the stall bound ends it at once");
        assert_eq!(status(&mind), Status::Paused);
        assert!(!mind.goal().expect("a goal").done);
    }

    #[test]
    fn pause_resume_and_clear() {
        let (_dir, mind, _reports) = mind();
        mind.arm_goal("make it pass --check true --max-rounds 3")
            .expect("arm");
        assert!(mind.pause_goal());
        assert!(!mind.pause_goal(), "a paused goal stays paused");
        assert_eq!(status(&mind), Status::Paused);
        assert!(mind.resume_goal());
        assert_eq!(status(&mind), Status::Active);
        assert!(mind.clear_goal());
        assert_eq!(mind.goal(), None);
    }

    #[test]
    fn a_goal_with_nothing_to_loop_on_pauses_and_resumes_too() {
        let (_dir, mind, _reports) = mind();
        // Advisory: no check, so the harness never loops on it, and it still has to be holdable.
        mind.arm_goal("look around").expect("arm");
        assert!(mind.pause_goal());
        assert_eq!(status(&mind), Status::Paused);
        assert!(mind.resume_goal());
        assert_eq!(status(&mind), Status::Active);
        // A goal the agent called done is not paused: there is nothing left to hold back.
        {
            let mut state = mind.shared.state();
            if let Some(goal) = state.goal.as_mut() {
                goal.done = true;
            }
        }
        assert!(
            !mind.pause_goal(),
            "a goal the agent called done is not paused"
        );
        assert!(!mind.resume_goal(), "and there is nothing to resume");
    }

    #[test]
    fn a_goal_active_at_restart_comes_back_paused() {
        let (_dir, mind, _reports) = mind();
        arm_goal(&mind, "make it pass --check true --max-rounds 10");
        {
            let mut state = mind.shared.state();
            if let Some(goal) = &mut state.goal {
                goal.progress.rounds = 4;
                goal.progress.evidence = Some(Evidence {
                    at: 1,
                    round: 3,
                    ok: false,
                    exit: Some(1),
                    tail: "no".to_owned(),
                });
            }
        }
        let saved = mind.goal_state();
        let (_dir, restored, _reports) = new_mind();
        // As a resumed session: the model's own calls first, then the entry.
        restored.load(&[Message::user_text("make it pass")]);
        restored.load_goal_state(&saved);
        let goal = restored.goal().expect("a goal");
        assert_eq!(goal.status, Status::Paused);
        assert_eq!(goal.progress.rounds, 4, "the remaining rounds carry over");
        assert_eq!(goal.progress.evidence.expect("evidence").exit, Some(1));
        assert_eq!(
            restored.shared.state().goal_reason.as_deref(),
            Some("resumed after restart")
        );
    }

    #[test]
    fn the_time_and_token_bounds_end_the_loop() {
        let (_dir, mind, _reports) = mind();
        arm(
            &mind,
            "false",
            Expect::ExitZero,
            Bounds {
                max_seconds: Some(0),
                ..Bounds::default()
            },
        );
        let (_events, outcome) = run(&mind, Arc::new(Shell::default()), 1);
        assert_eq!(outcome.turns, 1);
        assert_eq!(status(&mind), Status::Exhausted);
        assert!(
            mind.shared
                .state()
                .goal_reason
                .as_deref()
                .is_some_and(|why| why.contains("--max-seconds"))
        );

        let (_dir, mind, _reports) = new_mind();
        arm(
            &mind,
            "false",
            Expect::ExitZero,
            Bounds {
                max_tokens: Some(1),
                ..Bounds::default()
            },
        );
        let (_events, outcome) = run(&mind, Arc::new(Shell::default()), 1);
        assert_eq!(outcome.turns, 1);
        assert_eq!(status(&mind), Status::Exhausted);
        assert!(
            mind.shared
                .state()
                .goal_reason
                .as_deref()
                .is_some_and(|why| why.contains("--max-tokens"))
        );
    }

    #[test]
    fn the_notice_names_the_bound_and_how_to_widen_it() {
        assert_eq!(Bound::Rounds.name(), "ran out of rounds");
        assert!(goals::widened(Bound::Stalls).contains("--max-stalls"));
    }

    #[test]
    fn parse_goal_args_reads_the_flags() {
        let spec =
            goals::parse_goal_args(r#"make tests pass --check "cargo test --all""#).expect("parse");
        assert_eq!(spec.text, "make tests pass");
        assert_eq!(
            spec.check,
            Some(Check {
                command: "cargo test --all".to_owned(),
                expect: Expect::ExitZero,
                timeout: 120,
            })
        );
        assert_eq!(spec.bounds, Bounds::default());

        let spec = goals::parse_goal_args(
            "ship it --check \"cargo run\" --expect exit:5 --timeout 30 --max-rounds 4 --max-stalls 2",
        )
        .expect("parse");
        let check = spec.check.expect("a check");
        assert_eq!(check.expect, Expect::ExitCode(5));
        assert_eq!(check.timeout, 30);
        assert_eq!((spec.bounds.max_rounds, spec.bounds.max_stalls), (4, 2));

        let spec = goals::parse_goal_args(r#"greet --check true --expect contains:"hello world""#)
            .expect("parse");
        assert_eq!(
            spec.check.expect("a check").expect,
            Expect::Contains("hello world".to_owned())
        );

        let spec = goals::parse_goal_args(r#"quiet --check true --expect not-contains:"error""#)
            .expect("parse");
        assert_eq!(
            spec.check.expect("a check").expect,
            Expect::NotContains("error".to_owned())
        );

        let spec = goals::parse_goal_args("just a label").expect("parse");
        assert_eq!(spec.check, None);

        goals::parse_goal_args("x --check").unwrap_err();
        goals::parse_goal_args("").unwrap_err();
        goals::parse_goal_args("x --nonsense 1").unwrap_err();
        goals::parse_goal_args("x --check true --expect exit:999").unwrap_err();
        goals::parse_goal_args("x --check true --expect nope:1").unwrap_err();
        goals::parse_goal_args("x --expect exit:0").unwrap_err();
        goals::parse_goal_args("x --check true --timeout soon").unwrap_err();
    }

    #[test]
    fn set_goal_cannot_complete_an_armed_goal_by_its_word() {
        let (_dir, mind, _reports) = mind();
        arm_goal(&mind, "make it pass --check true");
        let tool = goals::SetGoal::new(Arc::clone(&mind.shared));
        let input = json!({"done": true});
        let outcome = tool.set(&input);
        assert!(outcome.is_error);
        assert!(!mind.goal().expect("a goal").done);
    }

    fn assert_typed_properties(schema: &serde_json::Value, at: &str) {
        if let Some(properties) = schema
            .get("properties")
            .and_then(serde_json::Value::as_object)
        {
            for (name, property) in properties {
                let path = format!("{at}.properties.{name}");
                assert!(property.get("type").is_some(), "{path} has no type");
                assert_typed_properties(property, &path);
            }
        }
        for key in ["items", "additionalProperties", "not"] {
            if let Some(nested) = schema.get(key).filter(|value| value.is_object()) {
                assert_typed_properties(nested, &format!("{at}.{key}"));
            }
        }
        for key in ["oneOf", "anyOf", "allOf"] {
            for nested in schema
                .get(key)
                .and_then(serde_json::Value::as_array)
                .into_iter()
                .flatten()
            {
                assert_typed_properties(nested, &format!("{at}.{key}"));
            }
        }
    }

    #[test]
    fn every_mind_tool_property_has_a_type() {
        let (_dir, mind, _reports) = mind();
        for tool in prometheus_agent::Mind::tools(&*mind) {
            let spec = tool.spec();
            assert_typed_properties(&spec.input_schema, &spec.name);
        }
    }
}
