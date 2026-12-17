//! What every node and every unit of one run shares: the flow, its inputs, the host's pieces, the
//! record, and the money spent so far.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use prometheus_ai::Usage;
use prometheus_policy::{Lane, Lanes};
use tokio::sync::Semaphore;
use tokio_util::sync::CancellationToken;

use super::Sink;
use super::event::{FlowEvent, NodeState};
use super::model::{Flow, Node, Scope, Unit};
use super::store::{FlowStore, Learn, RunRecord, UnitRecord};
use crate::task::{READ_BRIEF, WRITE_BRIEF};
use crate::worktree::Worktree;
use crate::{Agent, Budget, Context, Event, Mode, Spawn, Spawner};

/// Whether the flow's commands are trusted to run.
#[derive(Clone)]
pub enum Trust {
    /// They are: the flow is the operator's own, or was trusted before.
    Yes,
    /// They are not yet: the runner lists them and asks once, and calls `remember` on a yes.
    Needed {
        /// Records that this version of the flow is trusted.
        remember: Arc<dyn Fn() + Send + Sync>,
    },
}

/// How one run is asked to behave.
#[derive(Clone)]
pub struct Options {
    /// Approve ship without asking, for a script. Only the units the gate opened are shipped:
    /// the case the method keeps for a person is the one this never skips.
    pub yes: bool,
    /// Whether the flow's commands are trusted.
    pub trust: Trust,
}

/// What came of one unit.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UnitResult {
    /// The work node.
    pub node: String,
    /// The unit.
    pub unit: String,
    /// Where it ended.
    pub state: NodeState,
    /// How many attempts it used.
    pub attempts: u8,
    /// Its lane.
    pub lane: Lane,
    /// What the worker said last.
    pub report: String,
    /// The last evidence, when it did not end well.
    pub evidence: String,
    /// Its branch, while the work is kept.
    pub branch: Option<String>,
    /// Whether it was sent back at least once.
    pub returned: bool,
    /// The reasons it was sent back.
    pub returns: Vec<super::store::ReturnRecord>,
}

/// Mutable state, held briefly and never across an await.
#[derive(Default)]
pub struct State {
    pub record: Option<RunRecord>,
    pub outputs: BTreeMap<String, String>,
    pub units: BTreeMap<String, Vec<Unit>>,
    pub kept: Vec<Worktree>,
    pub results: Vec<UnitResult>,
    pub tokens: u64,
    pub usd: f64,
    /// Set once the integration work was applied to the workspace and its branch removed.
    pub applied: bool,
    /// The first failure that is not one unit's: a check on the merged whole, a split that
    /// would not parse.
    pub failure: Option<String>,
    /// Set when the flow's budget ran out.
    pub budget_hit: Option<String>,
}

/// One run's shared pieces.
pub struct Shared {
    pub flow: Flow,
    pub run: String,
    pub inputs: BTreeMap<String, String>,
    pub brief: String,
    pub spawner: Arc<dyn Spawner>,
    pub context: Context,
    pub sink: Sink,
    pub store: Arc<dyn FlowStore>,
    pub learn: Option<Arc<dyn Learn>>,
    pub options: Options,
    pub cancel: CancellationToken,
    pub workspace: PathBuf,
    pub permits: Arc<Semaphore>,
    /// The checkout the opened units merge into, made when the first one needs it.
    integration: tokio::sync::OnceCell<Worktree>,
    /// One unit merges into the integration at a time.
    pub merge_lock: tokio::sync::Mutex<()>,
    state: Mutex<State>,
}

impl Shared {
    #[expect(
        clippy::too_many_arguments,
        reason = "one record of what a run is made of, filled once"
    )]
    pub fn new(
        flow: Flow,
        run: String,
        inputs: BTreeMap<String, String>,
        spawner: Arc<dyn Spawner>,
        context: Context,
        sink: Sink,
        store: Arc<dyn FlowStore>,
        learn: Option<Arc<dyn Learn>>,
        options: Options,
    ) -> Self {
        let brief = store.brief(&flow.name);
        let workspace = context.workspace().to_path_buf();
        let permits = Arc::new(Semaphore::new(flow.max_parallel));
        let record = RunRecord::begin(&run, &flow.name, inputs.clone(), prometheus_ai::now_ms());
        Self {
            cancel: context.cancel.child_token(),
            flow,
            run,
            inputs,
            brief,
            spawner,
            context,
            sink,
            store,
            learn,
            options,
            workspace,
            permits,
            integration: tokio::sync::OnceCell::new(),
            merge_lock: tokio::sync::Mutex::new(()),
            state: Mutex::new(State {
                record: Some(record),
                ..State::default()
            }),
        }
    }

    /// The risk lanes as they stand now. They are read from the policy at each use, not kept from
    /// the start of the run: a lane the operator changes applies to the next unit checked.
    pub fn lanes(&self) -> Lanes {
        self.context.policy.lanes()
    }

    /// The state, for a moment.
    pub fn state(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Reports `event` to whoever follows the run.
    pub fn emit(&self, event: FlowEvent) {
        (self.sink)(Event::Flow(event));
    }

    /// Reports that a node, or a unit of it, moved.
    #[expect(
        clippy::too_many_arguments,
        reason = "the fields of one event, named at each call"
    )]
    pub fn moved(
        &self,
        node: &str,
        unit: Option<&str>,
        state: NodeState,
        attempt: u8,
        max: u8,
        lane: Lane,
        why: &str,
    ) {
        self.emit(FlowEvent::Node {
            run: self.run.clone(),
            node: node.to_owned(),
            unit: unit.map(str::to_owned),
            state,
            attempt,
            max,
            lane,
            note: why.to_owned(),
        });
    }

    /// Writes the record as it stands.
    pub fn persist(&self) {
        let record = self.state().record.clone();
        if let Some(record) = record {
            self.store.record(&record);
        }
    }

    /// Sets a unit's line of the record, adding it when it is new, and writes the record.
    pub fn note_unit(&self, unit: UnitRecord) {
        {
            let mut state = self.state();
            if let Some(record) = state.record.as_mut() {
                match record
                    .units
                    .iter_mut()
                    .find(|held| held.node == unit.node && held.unit == unit.unit)
                {
                    Some(held) => *held = unit,
                    None => record.units.push(unit),
                }
            }
        }
        self.persist();
    }

    /// What a template may name now.
    pub fn scope<'a>(&self, unit: Option<&'a Unit>) -> Scope<'a> {
        Scope {
            inputs: self.inputs.clone(),
            brief: self.brief.clone(),
            unit,
            nodes: self.state().outputs.clone(),
            shell: false,
        }
    }

    /// What a command may name now: as [`Shared::scope`], but what a model produced is quoted.
    pub fn shell_scope<'a>(&self, unit: Option<&'a Unit>) -> Scope<'a> {
        Scope {
            shell: true,
            ..self.scope(unit)
        }
    }

    /// Notes what an agent spent, and whether the flow's budget is now gone.
    pub fn charge(
        &self,
        usage: Usage,
        price: Option<prometheus_ai::price::Price>,
    ) -> Option<String> {
        let mut state = self.state();
        state.tokens += usage.input + usage.output;
        if let Some(price) = price {
            state.usd += price.cost(usage);
        }
        let budget = self.flow.budget?;
        let over = if let Some(cap) = budget.usd
            && state.usd >= cap
        {
            Some(format!("${:.4} spent of the flow's ${cap:.4}", state.usd))
        } else if let Some(cap) = budget.tokens
            && state.tokens >= cap
        {
            Some(format!("{} tokens used of the flow's {cap}", state.tokens))
        } else {
            None
        };
        if over.is_some() {
            state.budget_hit.clone_from(&over);
        }
        over
    }

    /// The budget a new agent gets: what the flow has left.
    pub fn remaining(&self, price: Option<prometheus_ai::price::Price>) -> Budget {
        let state = self.state();
        let Some(budget) = self.flow.budget else {
            return Budget::default();
        };
        Budget {
            usd: budget.usd.map(|cap| (cap - state.usd).max(0.0)),
            tokens: budget.tokens.map(|cap| cap.saturating_sub(state.tokens)),
            turns: None,
            soft_usd: None,
            price,
        }
    }

    /// Builds the agent for `node`: its agent type, model and effort, in `mode`, rooted at `root`
    /// when it works in a checkout, limited to `tools` when it names them. It runs unattended.
    ///
    /// # Errors
    ///
    /// Says why the agent cannot be built: an unknown agent type, or a model the session lacks.
    pub fn build(
        &self,
        node: &Node,
        label: &str,
        mode: Mode,
        root: Option<&Path>,
        tools: Option<Vec<String>>,
    ) -> Result<Agent, String> {
        let kind = match &node.agent {
            Some(name) => Some(
                self.spawner
                    .agent_types()
                    .into_iter()
                    .find(|kind| kind.name == *name)
                    .ok_or_else(|| {
                        format!(
                            "`{}` uses the agent type `{name}`, which is not defined",
                            node.id
                        )
                    })?,
            ),
            None => None,
        };
        let standard = match mode {
            Mode::Write => WRITE_BRIEF,
            Mode::Read => READ_BRIEF,
        };
        let brief = match kind.as_ref().map(|kind| kind.brief.trim()) {
            Some(extra) if !extra.is_empty() => format!("{standard}\n\n{extra}"),
            _ => standard.to_owned(),
        };
        let spawn = Spawn {
            model: node
                .model
                .clone()
                .or_else(|| kind.as_ref().and_then(|kind| kind.model.clone())),
            effort: node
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
            tools: tools.or_else(|| kind.and_then(|kind| kind.tools)),
            brief,
            label: label.to_owned(),
            unattended: true,
        };
        let mut context = spawn.restrict(
            self.context
                .for_subagent(self.cancel.child_token(), mode == Mode::Read),
        );
        if let Some(root) = root {
            context = context
                .rooted_at(root)
                .map_err(|error| format!("cannot work in {}: {error}", root.display()))?;
        }
        let (mut agent, model) = self.spawner.build(&spawn, context)?;
        let price = prometheus_ai::price::builtin(&model);
        agent.set_budget(self.remaining(price));
        Ok(agent)
    }

    /// The integration checkout, made on first use.
    ///
    /// # Errors
    ///
    /// Says why git cannot make it.
    pub async fn integration(&self) -> Result<&Worktree, String> {
        self.integration
            .get_or_try_init(|| async {
                crate::worktree::create(&self.workspace, &format!("flow-{}-integration", self.run))
                    .await
            })
            .await
    }

    /// The integration checkout, if one was made.
    pub fn integration_if_made(&self) -> Option<&Worktree> {
        self.integration.get()
    }

    /// The price of the model an agent runs on, when it is known.
    pub fn price_of(&self, agent: &Agent) -> Option<prometheus_ai::price::Price> {
        prometheus_ai::price::builtin(agent.model_id())
    }
}
