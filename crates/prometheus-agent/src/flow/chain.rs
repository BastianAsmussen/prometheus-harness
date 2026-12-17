//! One unit's journey through a work node and the gate and merge after it.
//!
//! Every unit is driven by its own task, so units advance on their own: a slow one does not hold a
//! fast one at the gate. A unit may be sent back from any stage, which is why readiness cannot be
//! tracked per node. The unit's worker keeps its history from first attempt to last, so a return
//! continues the conversation it belongs to.

use std::path::PathBuf;
use std::sync::Arc;

use prometheus_ai::Usage;
use prometheus_policy::Lane;

use super::event::NodeState;
use super::model::{Node, Unit, render};
use super::shared::{Shared, UnitResult};
use super::stage::{self, Merge, Stage};
use super::store::UnitRecord;
use super::unit::{Failed, UnitRun};
use crate::Mode;
use crate::goal::Check;
use crate::worktree::{self, Worktree};

/// A work node and the gate and merge that follow it.
pub struct Chain {
    /// The work node.
    pub work: Node,
    /// The gate after it, if any.
    pub gate: Option<Node>,
    /// The merge after it (or after the gate), if any.
    pub merge: Option<Node>,
}

/// What to do after a stage.
enum Step {
    /// Send the worker this prompt: a return's note.
    Again(String),
    /// The unit is done, in this state, with this evidence.
    End(NodeState, String),
}

/// One unit's worker, checkout and bookkeeping.
struct Driver {
    shared: Arc<Shared>,
    chain: Arc<Chain>,
    run: UnitRun,
    tree: Option<Worktree>,
    since: String,
    lane: Lane,
    check: Option<Check>,
    charged: Usage,
}

/// `later` less `earlier`, field by field.
const fn minus(later: Usage, earlier: Usage) -> Usage {
    Usage {
        input: later.input.saturating_sub(earlier.input),
        output: later.output.saturating_sub(earlier.output),
        cache_read: later.cache_read.saturating_sub(earlier.cache_read),
        cache_write: later.cache_write.saturating_sub(earlier.cache_write),
    }
}

/// Drives `unit` through `chain` and says how it ended.
pub async fn drive(shared: Arc<Shared>, chain: Arc<Chain>, unit: Unit) -> UnitResult {
    // A permit for the whole journey, so no more units run at once than the flow allows.
    let _permit = Arc::clone(&shared.permits).acquire_owned().await.ok();
    let writes = chain.work.run_mode() == Mode::Write;
    let tree = if writes {
        let id = format!("flow-{}-{}", shared.run, unit.id);
        match worktree::create(&shared.workspace, &id).await {
            Ok(tree) => Some(tree),
            Err(why) => return failed_early(&shared, &chain, &unit, &why),
        }
    } else {
        None
    };
    let label = format!("{}:{}", chain.work.id, unit.id);
    let root = tree.as_ref().map(|tree| tree.path.clone());
    let agent = match shared.build(
        &chain.work,
        &label,
        chain.work.run_mode(),
        root.as_deref(),
        None,
    ) {
        Ok(agent) => agent,
        Err(why) => return failed_early(&shared, &chain, &unit, &why),
    };
    let check = match stage::rendered_check(&shared, &chain.work, &unit) {
        Ok(check) => check,
        Err(why) => return failed_early(&shared, &chain, &unit, &why),
    };
    let prompt = match render(&chain.work.prompt, &shared.scope(Some(&unit))) {
        Ok(prompt) => prompt,
        Err(why) => return failed_early(&shared, &chain, &unit, &why),
    };
    let run = UnitRun::new(
        agent,
        unit,
        chain.work.id.clone(),
        shared.run.clone(),
        std::sync::Arc::clone(&shared.sink),
        chain.work.max_attempts,
    );
    let since = tree
        .as_ref()
        .map(|tree| tree.base().to_owned())
        .unwrap_or_default();
    let mut driver = Driver {
        lane: chain.work.floor_lane(),
        shared,
        chain,
        run,
        tree,
        since,
        check,
        charged: Usage::default(),
    };
    driver.go(prompt).await
}

/// A unit that could not even start.
fn failed_early(shared: &Shared, chain: &Chain, unit: &Unit, why: &str) -> UnitResult {
    let result = UnitResult {
        node: chain.work.id.clone(),
        unit: unit.id.clone(),
        state: NodeState::Failed,
        attempts: 0,
        lane: Lane::Contained,
        report: String::new(),
        evidence: why.to_owned(),
        branch: None,
        returned: false,
        returns: Vec::new(),
    };
    record(shared, &result, &unit.files);
    shared.moved(
        &chain.work.id,
        Some(&unit.id),
        NodeState::Failed,
        0,
        chain.work.max_attempts,
        Lane::Contained,
        why,
    );
    shared.state().results.push(result.clone());
    result
}

/// Writes a unit's line of the record.
fn record(shared: &Shared, result: &UnitResult, files: &[String]) {
    shared.note_unit(UnitRecord {
        node: result.node.clone(),
        unit: result.unit.clone(),
        state: result.state.name().to_owned(),
        attempts: result.attempts,
        lane: result.lane.name().to_owned(),
        files: files.to_vec(),
        returns: result.returns.clone(),
        branch: result.branch.clone(),
        report: result.report.clone(),
        evidence: result.evidence.clone(),
    });
}

impl Driver {
    fn max(&self) -> u8 {
        self.chain.work.max_attempts
    }

    fn moved(&self, state: NodeState, note: &str) {
        self.shared.moved(
            &self.chain.work.id,
            Some(&self.run.unit().id),
            state,
            self.run.attempts(),
            self.max(),
            self.lane,
            note,
        );
    }

    async fn go(&mut self, first: String) -> UnitResult {
        let mut prompt = first;
        loop {
            if self.shared.cancel.is_cancelled() {
                return self
                    .finish(NodeState::Failed, "the run was cancelled".to_owned())
                    .await;
            }
            self.moved(
                if self.run.attempts() == 0 {
                    NodeState::Running
                } else {
                    NodeState::Returned
                },
                "",
            );
            if let Err(failed) = self.attempt(&prompt).await {
                let evidence = match failed {
                    Failed::Cap(why) | Failed::Budget(why) | Failed::Model(why) => why,
                    Failed::Cancelled => "the run was cancelled".to_owned(),
                    Failed::Refused => "the unit stopped against the operator's check".to_owned(),
                };
                return self.finish(NodeState::Failed, evidence).await;
            }
            match self.after_attempt().await {
                Step::Again(next) => prompt = next,
                Step::End(state, evidence) => return self.finish(state, evidence).await,
            }
        }
    }

    /// One run of the worker, and what it cost against the flow's budget.
    async fn attempt(&mut self, prompt: &str) -> Result<(), Failed> {
        let result = self.run.attempt(prompt).await;
        let spent = minus(self.run.usage(), self.charged);
        self.charged = self.run.usage();
        let price = self.shared.price_of(self.run.agent());
        if let Some(over) = self.shared.charge(spent, price) {
            return Err(Failed::Budget(over));
        }
        result
    }

    /// Verify, gate, merge: the first that sends the unit back or stops it decides.
    async fn after_attempt(&mut self) -> Step {
        if let Some(step) = self.verify().await {
            return step;
        }
        if let Some(step) = self.gate().await {
            return step;
        }
        self.merge().await
    }

    async fn verify(&mut self) -> Option<Step> {
        let verified = match &self.tree {
            Some(tree) => {
                stage::verify(
                    &self.shared,
                    &self.run,
                    &self.chain.work,
                    tree,
                    &self.since,
                    self.check.as_ref(),
                )
                .await
            }
            None => self.verify_read().await,
        };
        self.lane = verified.lane;
        self.step_for(verified.stage)
    }

    /// A read-only unit changes nothing, so only its check can fail it.
    async fn verify_read(&self) -> stage::Verified {
        let mut stage = Stage::Green;
        if let Some(check) = &self.check {
            let evidence = self.run.agent().check_command(check).await;
            if let Some(found) =
                stage::check_stage("check", super::verify::check_verdict(check, &evidence))
            {
                stage = found;
            }
        }
        stage::Verified {
            stage,
            lane: self.chain.work.floor_lane(),
        }
    }

    async fn gate(&mut self) -> Option<Step> {
        let gate = self.chain.gate.as_ref()?;
        self.tree.as_ref()?;
        let stage = stage::gate(&self.shared, &self.run, gate, &self.chain.work, self.lane).await;
        self.step_for(stage)
    }

    /// A stage's verdict as the next step, or `None` when the unit goes on to the next stage.
    fn step_for(&mut self, stage: Stage) -> Option<Step> {
        match stage {
            Stage::Green => None,
            Stage::Blocked(reason) => Some(Step::End(NodeState::Blocked, reason)),
            Stage::Hold(reason) => Some(Step::End(NodeState::Held, reason)),
            Stage::Red {
                source,
                reason,
                evidence,
            } => Some(self.back(source, &reason, &evidence)),
        }
    }

    /// Sends the unit back, or ends it when it has had every attempt it may.
    fn back(&mut self, source: &str, reason: &str, evidence: &str) -> Step {
        self.run.send_back(source, reason, evidence).map_or_else(
            |_| Step::End(NodeState::Failed, format!("{reason}\n{evidence}")),
            |note| {
                self.moved(NodeState::Returned, reason);
                Step::Again(note)
            },
        )
    }

    async fn merge(&mut self) -> Step {
        let (Some(_), Some(tree)) = (&self.chain.merge, self.tree.clone()) else {
            return Step::End(NodeState::Green, String::new());
        };
        match stage::merge(&self.shared, &tree, &self.run.unit().id).await {
            Merge::Merged => Step::End(NodeState::Merged, String::new()),
            Merge::Conflict { files, tip } => {
                self.since = tip;
                let list: Vec<String> = files
                    .iter()
                    .map(|path: &PathBuf| path.display().to_string())
                    .collect();
                let evidence = format!(
                    "units merged before this one changed the same lines. Your checkout now holds \
                     conflict markers in: {}. Resolve them, keeping what both sides meant, and \
                     touch no other file.",
                    list.join(", ")
                );
                self.back("merge", "it conflicts with units already merged", &evidence)
            }
            Merge::Failed(why) => Step::End(NodeState::Failed, why),
        }
    }

    /// Ends the unit: records it, reports it, and puts its checkout away.
    async fn finish(&mut self, state: NodeState, evidence: String) -> UnitResult {
        let kept = !matches!(state, NodeState::Merged);
        let branch = self
            .tree
            .as_ref()
            .filter(|_| kept)
            .map(|tree| tree.branch.clone());
        let result = UnitResult {
            node: self.chain.work.id.clone(),
            unit: self.run.unit().id.clone(),
            state,
            attempts: self.run.attempts(),
            lane: self.lane,
            report: self.run.report(),
            evidence: evidence.clone(),
            branch,
            returned: !self.run.returns().is_empty(),
            returns: self.run.returns().to_vec(),
        };
        record(&self.shared, &result, &self.run.unit().files);
        self.moved(state, evidence.lines().next().unwrap_or_default());
        if let Some(tree) = self.tree.take() {
            if kept {
                self.shared.state().kept.push(tree);
            } else {
                tokio::task::spawn_blocking(move || worktree::remove_all(&tree))
                    .await
                    .ok();
            }
        }
        self.shared.state().results.push(result.clone());
        result
    }
}
