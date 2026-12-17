//! The runner: it starts a flow's nodes as what they need finishes, and ends the run.
//!
//! Nodes are barriers, units are the state machine. A split, a code node and the ship wait for
//! everything they need to reach a final state. A work node does not: it fans out, and each unit
//! is driven on its own through work, gate and merge (see [`chain`](super::chain)), so the
//! gate and merge nodes after a work node are not scheduled here, they belong to its units.
//!
//! Before any model is called the run is checked for what would fail it unit by unit: a writing
//! flow needs a sandboxed shell or unrestricted mode, because units run unattended and every
//! approval would come back as a refusal; and it needs a git repository to give each unit a
//! checkout.

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::sync::Arc;

use prometheus_ai::Usage;
use prometheus_policy::{Lane, Mode as PolicyMode};
use serde_json::{Value, json};
use tokio::task::JoinSet;

use super::chain::{Chain, drive};
use super::event::{FlowEvent, NodeState, RunStatus};
use super::model::{Flow, Kind, Node, Unit, parse_units, render};
use super::report::{Ending, report};
use super::shared::{Options, Shared, Trust, UnitResult};
use super::store::{FlowStore, Learn, Lesson};
use super::unit::{Failed, UnitRun};
use super::verify::with_env;
use super::{Sink, ship};
use crate::goal::{Check, Expect};
use crate::worktree;
use crate::{Answer, Answers, Choice, Context, Mode, Question, Spawner};

/// How a run ended.
pub struct Finished {
    /// The run's id.
    pub run: String,
    /// How it ended.
    pub status: RunStatus,
    /// The report: what each unit came to, what is kept, what to do next.
    pub report: String,
}

/// What became of a node.
#[derive(Debug, Clone, PartialEq, Eq)]
enum NodeResult {
    /// It finished; what needs it may go on.
    Ok,
    /// It stopped the run with this status; what needs it is skipped.
    Halted(RunStatus),
    /// It did not run because something before it stopped.
    Skipped,
}

/// A flow, ready to run.
pub struct Runner {
    shared: Arc<Shared>,
}

impl Runner {
    /// A runner for `flow` with the inputs `given`.
    ///
    /// # Errors
    ///
    /// Says what is wrong with the flow or its inputs: the validation errors, an unknown input, a
    /// missing required one.
    #[expect(
        clippy::too_many_arguments,
        reason = "what a run is made of: the host's pieces, given once"
    )]
    pub fn new(
        flow: Flow,
        given: &BTreeMap<String, String>,
        spawner: Arc<dyn Spawner>,
        context: Context,
        sink: Sink,
        store: Arc<dyn FlowStore>,
        learn: Option<Arc<dyn Learn>>,
        options: Options,
    ) -> Result<Self, String> {
        let found = flow.validate();
        if !found.ok() {
            return Err(format!(
                "flow `{}` cannot run:\n  {}",
                flow.name,
                found.errors.join("\n  ")
            ));
        }
        let inputs = flow.resolve_inputs(given)?;
        let run = format!("r{}", prometheus_ai::now_ms());
        Ok(Self {
            shared: Arc::new(Shared::new(
                flow, run, inputs, spawner, context, sink, store, learn, options,
            )),
        })
    }

    /// The run's id.
    #[must_use]
    pub fn run_id(&self) -> &str {
        &self.shared.run
    }

    /// Runs the flow to its end.
    pub async fn run(self) -> Finished {
        let shared = self.shared;
        if let Err(why) = preflight(&shared).await {
            return end(&shared, Some(RunStatus::Failed), Some(why)).await;
        }
        if let Some(refusal) = trust(&shared).await {
            return end(&shared, Some(refusal.0), Some(refusal.1)).await;
        }
        let nodes: Vec<String> = shared.flow.waves().concat();
        shared.emit(FlowEvent::Started {
            run: shared.run.clone(),
            name: shared.flow.name.clone(),
            nodes,
        });
        shared.persist();
        let halt = graph(&shared).await;
        end(&shared, halt, None).await
    }
}

/// What would fail the run before a model is called.
async fn preflight(shared: &Shared) -> Result<(), String> {
    let writes = shared.flow.nodes.values().any(|node| {
        matches!(node.kind, Kind::Merge | Kind::Ship)
            || (node.kind == Kind::Work && node.run_mode() == Mode::Write)
    });
    if writes {
        let policy = &shared.context.policy;
        match policy.mode() {
            PolicyMode::ReadOnly => {
                return Err(
                    "this flow writes, and this session is read-only (--permissions read-only)"
                        .to_owned(),
                );
            }
            PolicyMode::WorkspaceWrite if !policy.shell_sandboxed() => {
                return Err(
                    "this flow's units run unattended and write, but the shell is not sandboxed on this \
                     system, so every command would need an approval nobody is there to give. Run \
                     with --permissions unrestricted, or on a system where the sandbox works."
                        .to_owned(),
                );
            }
            PolicyMode::WorkspaceWrite | PolicyMode::Unrestricted => {}
        }
        let workspace = shared.workspace.clone();
        let head = tokio::task::spawn_blocking(move || worktree::head(&workspace)).await;
        if !matches!(head, Ok(Ok(_))) {
            return Err(
                "each unit of a flow works in its own git worktree: this directory needs a git \
                 repository with at least one commit"
                    .to_owned(),
            );
        }
    }
    let types = shared.spawner.agent_types();
    for node in shared.flow.nodes.values() {
        if let Some(name) = &node.agent
            && !types.iter().any(|kind| kind.name == *name)
        {
            return Err(format!(
                "`{}` uses the agent type `{name}`, which is not defined",
                node.id
            ));
        }
    }
    Ok(())
}

/// Asks once whether to trust a flow that has not been trusted, by listing what it would run.
/// `None` when it may go on.
async fn trust(shared: &Shared) -> Option<(RunStatus, String)> {
    let Trust::Needed { remember } = &shared.options.trust else {
        return None;
    };
    let commands = shared.flow.commands();
    let mut question = format!(
        "The flow `{}` comes from this project and has not been trusted. It runs these \
         commands on this machine, and its workers can run others:\n",
        shared.flow.name
    );
    for command in &commands {
        let _ = writeln!(question, "  {command}");
    }
    if commands.is_empty() {
        question.push_str("  (no commands of its own)\n");
    }
    let asked = Question {
        question,
        header: "Trust flow".to_owned(),
        options: vec![
            Choice {
                label: "Trust and run".to_owned(),
                description: "remember this version of the flow file as trusted".to_owned(),
            },
            Choice {
                label: "Cancel".to_owned(),
                description: "do not run it".to_owned(),
            },
        ],
        multi_select: false,
    };
    match shared.context.asker.questions(&[asked]).await {
        Answers::Given(answers) if matches!(answers.first(), Some(Answer::Chose(chosen)) if chosen.first().is_some_and(|c| c == "Trust and run")) =>
        {
            remember();
            None
        }
        Answers::Given(_) | Answers::Dismissed => Some((
            RunStatus::Cancelled,
            "the flow was not trusted, so it did not run".to_owned(),
        )),
        Answers::Unanswered(_) => Some((
            RunStatus::Failed,
            format!(
                "the flow `{0}` comes from this project and has not been trusted. Read it, then run \
                 `prometheus flow trust {0}`.",
                shared.flow.name
            ),
        )),
    }
}

/// The nodes a work node's units travel through.
fn chain_for(flow: &Flow, work: &Node) -> Chain {
    let gate = flow
        .dependents(&work.id)
        .find(|node| node.kind == Kind::Gate)
        .cloned();
    let after = gate
        .as_ref()
        .map_or(work.id.as_str(), |gate| gate.id.as_str());
    let merge = flow
        .dependents(after)
        .find(|node| node.kind == Kind::Merge)
        .cloned();
    Chain {
        work: work.clone(),
        gate,
        merge,
    }
}

impl Chain {
    /// The ids of every node the chain covers.
    fn members(&self) -> Vec<String> {
        let mut ids = vec![self.work.id.clone()];
        ids.extend(self.gate.iter().map(|node| node.id.clone()));
        ids.extend(self.merge.iter().map(|node| node.id.clone()));
        ids
    }
}

/// Starts nodes as what they need finishes, until none can. Returns the status of the first
/// node that stopped the run.
async fn graph(shared: &Arc<Shared>) -> Option<RunStatus> {
    let mut waiting: Vec<String> = shared
        .flow
        .nodes
        .values()
        .filter(|node| !matches!(node.kind, Kind::Gate | Kind::Merge))
        .map(|node| node.id.clone())
        .collect();
    let mut done: BTreeMap<String, NodeResult> = BTreeMap::new();
    let mut running: JoinSet<(Vec<String>, NodeResult)> = JoinSet::new();
    let mut halt = None;
    loop {
        let ready: Vec<String> = waiting
            .iter()
            .filter(|id| {
                shared.flow.nodes[*id]
                    .needs
                    .iter()
                    .all(|need| done.contains_key(need))
            })
            .cloned()
            .collect();
        for id in ready {
            waiting.retain(|waiting| *waiting != id);
            let node = shared.flow.nodes[&id].clone();
            let stopped = node.needs.iter().any(|need| {
                matches!(
                    done.get(need),
                    Some(NodeResult::Halted(_) | NodeResult::Skipped)
                )
            });
            if stopped || shared.cancel.is_cancelled() {
                skip(shared, &node, &mut done);
                continue;
            }
            let shared = Arc::clone(shared);
            running.spawn(run_node(shared, node));
        }
        let Some(joined) = running.join_next().await else {
            break;
        };
        let (covered, result) = joined.unwrap_or_else(|error| {
            (Vec::new(), {
                shared
                    .state()
                    .failure
                    .get_or_insert_with(|| format!("a node's task failed: {error}"));
                NodeResult::Halted(RunStatus::Failed)
            })
        });
        if let NodeResult::Halted(status) = &result
            && halt.is_none()
        {
            halt = Some(*status);
        }
        for id in covered {
            done.insert(id, result.clone());
        }
    }
    halt
}

/// Marks a node, and the gate and merge a work node carries, as not run.
fn skip(shared: &Shared, node: &Node, done: &mut BTreeMap<String, NodeResult>) {
    let ids = if node.kind == Kind::Work {
        chain_for(&shared.flow, node).members()
    } else {
        vec![node.id.clone()]
    };
    for id in ids {
        shared.moved(
            &id,
            None,
            NodeState::Skipped,
            0,
            0,
            Lane::Contained,
            "what it needs did not finish",
        );
        done.insert(id, NodeResult::Skipped);
    }
}

async fn run_node(shared: Arc<Shared>, node: Node) -> (Vec<String>, NodeResult) {
    match node.kind {
        Kind::Work => work(shared, node).await,
        Kind::Split => {
            let result = split(&shared, &node).await;
            (vec![node.id], result)
        }
        Kind::Code => {
            let result = code(&shared, &node).await;
            (vec![node.id], result)
        }
        Kind::Ship => {
            let result = ship_node(&shared, &node).await;
            (vec![node.id], result)
        }
        Kind::Gate | Kind::Merge => (vec![node.id], NodeResult::Ok),
    }
}

/// What a node that stopped the run says, kept for the report.
fn fail(shared: &Shared, node: &Node, why: &str) -> NodeResult {
    shared.moved(
        &node.id,
        None,
        NodeState::Failed,
        1,
        node.max_attempts,
        Lane::Contained,
        why.lines().next().unwrap_or_default(),
    );
    shared
        .state()
        .failure
        .get_or_insert_with(|| format!("{} failed: {why}", node.id));
    NodeResult::Halted(RunStatus::Failed)
}

/// `later` less `earlier`.
const fn minus(later: Usage, earlier: Usage) -> Usage {
    Usage {
        input: later.input.saturating_sub(earlier.input),
        output: later.output.saturating_sub(earlier.output),
        cache_read: later.cache_read.saturating_sub(earlier.cache_read),
        cache_write: later.cache_write.saturating_sub(earlier.cache_write),
    }
}

/// The split: a read-only model whose reply is the list of units. The learned brief is put in
/// front of it, so the lessons of earlier runs shape how the work is cut.
async fn split(shared: &Shared, node: &Node) -> NodeResult {
    shared.moved(
        &node.id,
        None,
        NodeState::Running,
        1,
        node.max_attempts,
        Lane::Contained,
        "",
    );
    let agent = match shared.build(node, &format!("split:{}", node.id), Mode::Read, None, None) {
        Ok(agent) => agent,
        Err(why) => return fail(shared, node, &why),
    };
    let price = shared.price_of(&agent);
    let mut run = UnitRun::new(
        agent,
        Unit::single(&node.id),
        node.id.clone(),
        shared.run.clone(),
        std::sync::Arc::clone(&shared.sink),
        node.max_attempts,
    );
    let body = match render(&node.prompt, &shared.scope(None)) {
        Ok(body) => body,
        Err(why) => return fail(shared, node, &why),
    };
    let mut prompt = if shared.brief.trim().is_empty() {
        body
    } else {
        format!(
            "Constraints learned from earlier runs of this flow. They decide how the work is cut:\n{}\n\n{body}",
            shared.brief.trim()
        )
    };
    let mut charged = Usage::default();
    loop {
        let attempt = run.attempt(&prompt).await;
        let spent = minus(run.usage(), charged);
        charged = run.usage();
        if let Some(over) = shared.charge(spent, price) {
            return fail(shared, node, &over);
        }
        if let Err(failed) = attempt {
            return fail(shared, node, &failure_text(failed));
        }
        let reply = run.report();
        match parse_units(&reply, shared.flow.max_units) {
            Ok(units) => {
                let listed: Vec<Value> = units
                    .iter()
                    .map(|unit| {
                        let mut fields = unit.fields.clone();
                        fields.insert("unit".to_owned(), Value::String(unit.id.clone()));
                        Value::Object(fields)
                    })
                    .collect();
                let mut state = shared.state();
                state.units.insert(node.id.clone(), units);
                state
                    .outputs
                    .insert(node.id.clone(), Value::Array(listed).to_string());
                drop(state);
                shared.moved(
                    &node.id,
                    None,
                    NodeState::Green,
                    run.attempts(),
                    node.max_attempts,
                    Lane::Contained,
                    "",
                );
                return NodeResult::Ok;
            }
            Err(why) => {
                let head: String = reply.chars().take(600).collect();
                match run.send_back("units", &why, &head) {
                    Ok(next) => prompt = next,
                    Err(_) => return fail(shared, node, &why),
                }
            }
        }
    }
}

fn failure_text(failed: Failed) -> String {
    match failed {
        Failed::Cap(why) | Failed::Budget(why) | Failed::Model(why) => why,
        Failed::Cancelled => "the run was cancelled".to_owned(),
        Failed::Refused => "the unit stopped against the operator's check".to_owned(),
    }
}

/// A code node: a shell command, run where the node says, never by a model.
async fn code(shared: &Shared, node: &Node) -> NodeResult {
    shared.moved(
        &node.id,
        None,
        NodeState::Running,
        1,
        1,
        Lane::Contained,
        "",
    );
    let in_integration =
        node.cwd.as_deref() != Some("workspace") && shared.flow.has_ancestor(&node.id, Kind::Merge);
    let root = if in_integration {
        match shared.integration_if_made() {
            Some(tree) => Some(tree.path.clone()),
            None => {
                return fail(
                    shared,
                    node,
                    "nothing was merged, so there is nothing to run it on",
                );
            }
        }
    } else {
        None
    };
    let agent = match shared.build(
        node,
        &format!("code:{}", node.id),
        Mode::Write,
        root.as_deref(),
        Some(vec!["bash".to_owned()]),
    ) {
        Ok(agent) => agent,
        Err(why) => return fail(shared, node, &why),
    };
    let command = match render(&node.command, &shared.shell_scope(None))
        .and_then(|command| with_env(&command, &node.env))
    {
        Ok(command) => command,
        Err(why) => return fail(shared, node, &why),
    };
    let check = Check {
        command: node.command.clone(),
        expect: Expect::ExitZero,
        timeout: node.check.as_ref().map_or(600, |check| check.timeout),
    };
    let evidence = agent
        .check_command(&Check {
            command,
            ..check.clone()
        })
        .await;
    if evidence.ok {
        shared
            .state()
            .outputs
            .insert(node.id.clone(), evidence.tail);
        shared.moved(&node.id, None, NodeState::Green, 1, 1, Lane::Contained, "");
        NodeResult::Ok
    } else {
        let why = format!(
            "`{}` {}\n{}",
            node.command,
            evidence.exit.map_or_else(
                || "did not run to an exit code".to_owned(),
                |code| format!("exited {code}")
            ),
            evidence.tail
        );
        fail(shared, node, &why)
    }
}

/// The ship node, then the lessons the run proposes.
async fn ship_node(shared: &Shared, node: &Node) -> NodeResult {
    let shipped = ship::ship(shared, node).await;
    if let Some(record) = shared.state().record.as_mut() {
        record.summary.clone_from(&shipped.summary);
    }
    ship::offer_lessons(shared).await;
    if shipped.status == RunStatus::Done {
        NodeResult::Ok
    } else {
        NodeResult::Halted(shipped.status)
    }
}

/// A work node: its units, each on its own through work, gate and merge.
async fn work(shared: Arc<Shared>, node: Node) -> (Vec<String>, NodeResult) {
    let chain = Arc::new(chain_for(&shared.flow, &node));
    let covers = chain.members();
    let units: Vec<Unit> = match &node.each {
        Some(each) => shared.state().units.get(each).cloned().unwrap_or_default(),
        None => vec![Unit::single(&node.id)],
    };
    for unit in &units {
        shared.moved(
            &node.id,
            Some(&unit.id),
            NodeState::Pending,
            0,
            node.max_attempts,
            Lane::Contained,
            "",
        );
    }
    let mut set = JoinSet::new();
    for unit in units {
        set.spawn(drive(Arc::clone(&shared), Arc::clone(&chain), unit));
    }
    let mut results: Vec<UnitResult> = Vec::new();
    while let Some(joined) = set.join_next().await {
        match joined {
            Ok(result) => results.push(result),
            Err(error) => {
                shared
                    .state()
                    .failure
                    .get_or_insert_with(|| format!("a unit's task failed: {error}"));
            }
        }
    }
    results.sort_by(|a, b| a.unit.cmp(&b.unit));
    let listed: Vec<Value> = results
        .iter()
        .map(|result| {
            json!({
                "unit": result.unit,
                "state": result.state.name(),
                "attempts": result.attempts,
                "report": result.report,
            })
        })
        .collect();
    {
        let mut state = shared.state();
        for id in &covers {
            state
                .outputs
                .insert(id.clone(), Value::Array(listed.clone()).to_string());
        }
    }
    let returned = u32::try_from(results.iter().filter(|r| r.returned).count()).unwrap_or(u32::MAX);
    let total = u32::try_from(results.len()).unwrap_or(u32::MAX);
    shared
        .store
        .append_history(&shared.flow.name, &node.id, total, returned);
    learn(&shared, &results).await;
    let bad = results.iter().any(|r| {
        matches!(
            r.state,
            NodeState::Failed | NodeState::Blocked | NodeState::Held
        )
    });
    let good = results
        .iter()
        .filter(|r| matches!(r.state, NodeState::Merged | NodeState::Green))
        .count();
    let result = if (bad && !shared.flow.partial) || good == 0 {
        NodeResult::Halted(RunStatus::NeedsReplan)
    } else {
        NodeResult::Ok
    };
    (covers, result)
}

/// A line without its list marker, lowercased, for telling whether it is already known.
fn normal(line: &str) -> String {
    let line = line.split("<!--").next().unwrap_or(line);
    line.trim()
        .trim_start_matches(['-', '*', ' '])
        .trim()
        .to_lowercase()
}

/// Units that were sent back and then went green each teach at most one constraint, which is
/// proposed, never applied: a rule that shapes every later run is for a person to accept.
async fn learn(shared: &Shared, results: &[UnitResult]) {
    let Some(learn) = &shared.learn else {
        return;
    };
    let mut known: Vec<String> = shared.brief.lines().map(normal).collect();
    let mut proposed = Vec::new();
    for result in results
        .iter()
        .filter(|r| r.returned && matches!(r.state, NodeState::Merged | NodeState::Green))
    {
        let lesson = Lesson {
            flow: shared.flow.name.clone(),
            unit: result.unit.clone(),
            returns: result.returns.clone(),
            evidence: result
                .returns
                .iter()
                .map(|r| r.reason.clone())
                .collect::<Vec<_>>()
                .join("; "),
            report: result.report.clone(),
        };
        let Some(line) = learn.derive(&lesson).await else {
            continue;
        };
        let line = line.trim().to_owned();
        if line.is_empty() || known.contains(&normal(&line)) {
            continue;
        }
        known.push(normal(&line));
        proposed.push(line);
    }
    if proposed.is_empty() {
        return;
    }
    if let Some(record) = shared.state().record.as_mut() {
        record.proposals.extend(proposed.iter().cloned());
    }
    shared.emit(FlowEvent::Proposals {
        run: shared.run.clone(),
        lines: proposed,
    });
}

/// Ends the run: settles what became of it, puts the checkouts away, writes the record and the
/// units' reports, and builds the report.
async fn end(shared: &Shared, halt: Option<RunStatus>, early: Option<String>) -> Finished {
    let status = if shared.cancel.is_cancelled() {
        RunStatus::Cancelled
    } else if shared.state().budget_hit.is_some() {
        RunStatus::Budget
    } else {
        halt.unwrap_or(RunStatus::Done)
    };
    if let Some(tree) = shared.integration_if_made().cloned() {
        let applied = shared.state().applied;
        let named = shared
            .state()
            .record
            .as_ref()
            .is_some_and(|record| record.integration_branch.is_some());
        if !applied && !named {
            let branch = tree.branch.clone();
            tokio::task::spawn_blocking(move || worktree::detach(&tree))
                .await
                .ok();
            if let Some(record) = shared.state().record.as_mut() {
                record.integration_branch = Some(branch);
            }
        }
    }
    let results = shared.state().results.clone();
    for result in &results {
        if !result.report.is_empty() {
            shared.store.save_file(
                &shared.run,
                &format!("{}.report.md", result.unit),
                result.report.as_bytes(),
            );
        }
    }
    let merged = results
        .iter()
        .filter(|r| r.state == NodeState::Merged)
        .count();
    let summary = early.unwrap_or_else(|| summarize(shared, status, merged, results.len()));
    let (proposals, branch) = shared.state().record.as_ref().map_or_else(
        || (Vec::new(), None),
        |record| (record.proposals.clone(), record.integration_branch.clone()),
    );
    let mut kept: Vec<String> = shared
        .state()
        .kept
        .iter()
        .map(|tree| {
            format!(
                "a unit's work: {} on branch {}",
                tree.path.display(),
                tree.branch
            )
        })
        .collect();
    if let Some(branch) = branch {
        kept.push(format!("the merged work: branch {branch}"));
    }
    if let Some(record) = shared.state().record.as_mut() {
        status.name().clone_into(&mut record.status);
        record.finished_ms = Some(prometheus_ai::now_ms());
        record.summary.clone_from(&summary);
    }
    shared.persist();
    shared.emit(FlowEvent::Finished {
        run: shared.run.clone(),
        status,
        summary: summary.clone(),
    });
    let text = report(&Ending {
        flow: &shared.flow.name,
        run: &shared.run,
        status,
        summary: &summary,
        units: &results,
        proposals: &proposals,
        kept: &kept,
    });
    Finished {
        run: shared.run.clone(),
        status,
        report: text,
    }
}

/// What the run did, in a line.
fn summarize(shared: &Shared, status: RunStatus, merged: usize, units: usize) -> String {
    let (failure, shipped) = {
        let state = shared.state();
        (
            state.failure.clone(),
            state
                .record
                .as_ref()
                .map(|record| record.summary.clone())
                .filter(|text| !text.is_empty()),
        )
    };
    match status {
        RunStatus::Done => shipped.unwrap_or_else(|| {
            if units == 0 {
                "every node ran".to_owned()
            } else {
                format!("{merged} of {units} units came through")
            }
        }),
        RunStatus::NeedsReplan => {
            format!("{merged} of {units} units came through; the rest did not")
        }
        RunStatus::Budget => shared
            .state()
            .budget_hit
            .clone()
            .unwrap_or_else(|| "the budget ran out".to_owned()),
        RunStatus::Cancelled => "the run was stopped".to_owned(),
        _ => failure
            .or(shipped)
            .unwrap_or_else(|| "the run stopped".to_owned()),
    }
}
