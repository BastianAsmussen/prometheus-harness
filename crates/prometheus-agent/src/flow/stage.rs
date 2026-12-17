//! The stages a unit passes through after each attempt: verify, gate, merge.
//!
//! Each can send the unit back, and none of them asks a model. The order is cheap to dear:
//! leftover conflict markers, then the lane, then scope, then the check command; then the gate's
//! lane rules and trajectory; then the merge, which is last because a unit is returned only
//! *before* it enters the integration checkout, never after.

use std::path::PathBuf;

use prometheus_policy::Lane;

use super::model::{Kind, Node};
use super::shared::Shared;
use super::unit::UnitRun;
use super::verify::{Verdict, check_verdict, lane_verdict, scope_verdict, with_env};
use crate::goal::Check;
use crate::worktree::{self, Merged, Worktree};

/// What a stage decided about a unit.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Stage {
    /// It holds: on to the next stage.
    Green,
    /// Send it back, with this reason and evidence.
    Red {
        /// What sent it back: `markers`, `scope`, `check`, `gate` or `merge`.
        source: &'static str,
        /// Why, in a line.
        reason: String,
        /// What showed it.
        evidence: String,
    },
    /// It is in a closed lane: it does not open and is not retried.
    Blocked(String),
    /// A unit that is not sent back and not merged, for a person to decide at ship: a wide-lane
    /// unit without a clean record, or one whose check never ran.
    Hold(String),
}

/// A check's verdict as the stage it decides, or `None` when it holds. Every verdict is
/// matched, so one added later cannot pass a unit by being left out.
#[must_use]
pub fn check_stage(source: &'static str, verdict: Verdict) -> Option<Stage> {
    match verdict {
        Verdict::Green => None,
        Verdict::Red { reason, evidence } => Some(Stage::Red {
            source,
            reason,
            evidence,
        }),
        Verdict::Blocked { reason } => Some(Stage::Blocked(reason)),
        // A worker cannot make a check run that needs an approval nobody is there to give, so
        // sending the unit back would only spend its attempts.
        Verdict::Inconclusive { reason } => Some(Stage::Hold(reason)),
    }
}

/// Runs blocking git work off the async threads.
async fn git<T: Send + 'static>(
    work: impl FnOnce() -> Result<T, String> + Send + 'static,
) -> Result<T, String> {
    tokio::task::spawn_blocking(work)
        .await
        .map_err(|error| format!("the git task failed: {error}"))?
}

/// What verification found: the stage, and the lane the unit's changes are in.
pub struct Verified {
    /// What to do next.
    pub stage: Stage,
    /// The riskiest lane over the files the unit changed, at least the node's own floor.
    pub lane: Lane,
}

/// The checks a unit must pass after an attempt, in order: leftover conflict markers, lane, scope,
/// then `check`. `since` is the commit the unit's own changes are measured from.
pub async fn verify(
    shared: &Shared,
    run: &UnitRun,
    node: &Node,
    tree: &Worktree,
    since: &str,
    check: Option<&Check>,
) -> Verified {
    let dir = tree.path.clone();
    let from = since.to_owned();
    let (markers, changed) = match git(move || {
        let markers = worktree::conflict_markers(&dir)?;
        let changed = worktree::changed_paths(&dir, &from)?;
        Ok((markers, changed))
    })
    .await
    {
        Ok(found) => found,
        Err(why) => {
            return Verified {
                stage: Stage::Red {
                    source: "check",
                    reason: "git could not tell what the unit changed".to_owned(),
                    evidence: why,
                },
                lane: node.floor_lane(),
            };
        }
    };
    let lanes = shared.lanes();
    let lane = lanes
        .classify_all(changed.iter().map(PathBuf::as_path), &tree.path)
        .max(node.floor_lane());
    if !markers.is_empty() {
        let list: Vec<String> = markers
            .iter()
            .map(|path| path.display().to_string())
            .collect();
        return Verified {
            stage: Stage::Red {
                source: "markers",
                reason: "conflict markers are still in the files".to_owned(),
                evidence: format!("still holding <<<<<<< or >>>>>>>: {}", list.join(", ")),
            },
            lane,
        };
    }
    if let Verdict::Blocked { reason } = lane_verdict(&changed, &lanes, &tree.path) {
        return Verified {
            stage: Stage::Blocked(reason),
            lane: Lane::Closed,
        };
    }
    if let Verdict::Red { reason, evidence } = scope_verdict(&changed, &run.unit().files) {
        return Verified {
            stage: Stage::Red {
                source: "scope",
                reason,
                evidence,
            },
            lane,
        };
    }
    if let Some(check) = check {
        let evidence = run.agent().check_command(check).await;
        if let Some(stage) = check_stage("check", check_verdict(check, &evidence)) {
            return Verified { stage, lane };
        }
    }
    Verified {
        stage: Stage::Green,
        lane,
    }
}

/// The unit's own check, rendered: the command filled in from the unit and inputs, with the
/// node's environment set.
///
/// # Errors
///
/// Says what in the check could not be filled in, or which variable name is not usable.
pub fn rendered_check(
    shared: &Shared,
    node: &Node,
    unit: &super::model::Unit,
) -> Result<Option<Check>, String> {
    let Some(check) = &node.check else {
        return Ok(None);
    };
    let command = super::model::render(&check.command, &shared.shell_scope(Some(unit)))?;
    check.render(with_env(&command, &node.env)?).map(Some)
}

/// What the gate decides for a unit that passed verification: its lane, its extra check, its
/// trajectory and its node's record, in that order. The model's own confidence is not an input.
pub async fn gate(shared: &Shared, run: &UnitRun, gate: &Node, work: &Node, lane: Lane) -> Stage {
    if lane == Lane::Closed {
        return Stage::Blocked("its changes are in a closed lane".to_owned());
    }
    let check = match rendered_check(shared, gate, run.unit()) {
        Ok(check) => check,
        Err(why) => {
            return Stage::Red {
                source: "gate",
                reason: "the gate's check could not be built".to_owned(),
                evidence: why,
            };
        }
    };
    if let Some(check) = check {
        let evidence = run.agent().check_command(&check).await;
        if let Some(stage) = check_stage("gate", check_verdict(&check, &evidence)) {
            return stage;
        }
    }
    if lane == Lane::Wide {
        let history = shared.store.history(&shared.flow.name, &work.id);
        if !run.clean() {
            return Stage::Hold(format!(
                "a wide-lane unit that needed {} attempts{}",
                run.attempts(),
                if run.stalled() {
                    " and repeated itself"
                } else {
                    ""
                }
            ));
        }
        if history.units >= 3 && history.rate() > 0.34 {
            return Stage::Hold(format!(
                "a wide-lane unit from a node that was sent back for {} of {} units before",
                history.returned, history.units
            ));
        }
    }
    Stage::Green
}

/// What the merge found.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Merge {
    /// The unit is in the integration checkout.
    Merged,
    /// Its tree now holds markers for these files, because units merged before it changed them.
    /// `tip` is the integration commit it was merged with, which its own changes are now
    /// measured from.
    Conflict {
        /// The conflicted files.
        files: Vec<PathBuf>,
        /// The integration commit merged into the unit.
        tip: String,
    },
    /// Git failed in a way a worker cannot fix.
    Failed(String),
}

/// How often a merge into the integration is tried again when another unit got there first.
const MERGE_TRIES: usize = 8;

/// Brings the unit into the integration checkout.
///
/// It commits the unit's work, merges the integration's tip into the unit (where a conflict is the
/// worker's to resolve), then merges the unit into the integration under a lock. The merge into the integration is clean unless another unit merged
/// in between, which sends the unit round again at no cost.
pub async fn merge(shared: &Shared, tree: &Worktree, unit: &str) -> Merge {
    let integration = match shared.integration().await {
        Ok(integration) => integration,
        Err(why) => return Merge::Failed(why),
    };
    let dir = tree.path.clone();
    let message = format!("flow {}: unit {unit}", shared.run);
    if let Err(why) = git(move || worktree::commit_all(&dir, &message).map(|_| ())).await {
        return Merge::Failed(why);
    }
    for _ in 0..MERGE_TRIES {
        let (unit_dir, integration_dir, branch) = (
            tree.path.clone(),
            integration.path.clone(),
            integration.branch.clone(),
        );
        let step = git(move || {
            let tip = worktree::head(&integration_dir)?;
            Ok((tip, worktree::merge(&unit_dir, &branch)?))
        })
        .await;
        match step {
            Ok((tip, Merged::Conflicted(files))) => return Merge::Conflict { files, tip },
            Ok((_, Merged::Clean)) => {}
            Err(why) => return Merge::Failed(why),
        }
        let _one_at_a_time = shared.merge_lock.lock().await;
        let (integration_dir, branch) = (integration.path.clone(), tree.branch.clone());
        let landed = git(move || {
            let merged = worktree::merge(&integration_dir, &branch)?;
            if matches!(merged, Merged::Conflicted(_)) {
                worktree::abort_merge(&integration_dir);
            }
            Ok(merged)
        })
        .await;
        match landed {
            Ok(Merged::Clean) => return Merge::Merged,
            Ok(Merged::Conflicted(_)) => {}
            Err(why) => return Merge::Failed(why),
        }
    }
    Merge::Failed("other units kept merging first; the integration could not be reached".to_owned())
}

/// Whether `node` is one the gate and merge stages belong to: they are driven from the work node.
#[must_use]
pub const fn is_chain_member(node: &Node) -> bool {
    matches!(node.kind, Kind::Gate | Kind::Merge)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_check_verdict_decides_a_stage_and_none_passes_by_being_left_out() {
        assert_eq!(check_stage("check", Verdict::Green), None);
        assert_eq!(
            check_stage(
                "gate",
                Verdict::Red {
                    reason: "exited 1".to_owned(),
                    evidence: "boom".to_owned(),
                }
            ),
            Some(Stage::Red {
                source: "gate",
                reason: "exited 1".to_owned(),
                evidence: "boom".to_owned(),
            })
        );
        assert_eq!(
            check_stage(
                "check",
                Verdict::Blocked {
                    reason: "closed".to_owned()
                }
            ),
            Some(Stage::Blocked("closed".to_owned()))
        );
        // Not sent back, not merged: a person decides, since no worker can make it run.
        assert_eq!(
            check_stage(
                "check",
                Verdict::Inconclusive {
                    reason: "needs approval".to_owned()
                }
            ),
            Some(Stage::Hold("needs approval".to_owned()))
        );
    }
}
