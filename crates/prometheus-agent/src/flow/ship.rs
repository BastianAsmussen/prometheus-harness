//! Ship: the one step a person approves, and the one that cannot be undone, so it is guarded.
//!
//! What the units made is in the integration checkout, on a branch of its own. Nothing has
//! touched the person's workspace. Shipping applies that work to it, and only that:
//!
//! 1. The person is shown the units, their lanes and attempts, the ones held back, the proposed
//!    lessons and the diffstat, and chooses `Apply`, `Apply as a branch` or `Reject`.
//! 2. `Apply` first asks git whether the patch would apply (`git apply --check`): no `--3way`, no
//!    `--index`, so it cannot touch what the person staged or leave conflict markers in their
//!    files.
//! 3. If it would, a plain working-tree `git apply` follows and the index is as they left it.
//! 4. If it would not, **nothing in the workspace is touched**. The branch and the patch are kept,
//!    and the report names the files in the way and the command to merge by hand.
//!
//! A script's `--yes` approves the units the gate opened and nothing else: held units were never
//! merged, so there is nothing for it to approve on their behalf.

use std::fmt::Write as _;
use std::path::Path;

use super::event::{FlowEvent, NodeState, RunStatus};
use super::model::Node;
use super::shared::Shared;
use crate::worktree::{self, Worktree};
use crate::{Answer, Answers, Choice, Question};

/// How ship went.
pub struct Shipped {
    /// How the run ends.
    pub status: RunStatus,
    /// What happened, in a line.
    pub summary: String,
}

const APPLY: &str = "Apply";
const BRANCH: &str = "Apply as a branch";
const REJECT: &str = "Reject";

/// Runs the ship node.
pub async fn ship(shared: &Shared, node: &Node) -> Shipped {
    shared.moved(
        &node.id,
        None,
        NodeState::Running,
        1,
        1,
        prometheus_policy::Lane::Contained,
        "",
    );
    let Some(integration) = shared.integration_if_made() else {
        return finish(
            shared,
            node,
            RunStatus::Failed,
            "nothing was merged, so there is nothing to ship",
        );
    };
    let (dir, base) = (integration.path.clone(), integration.base().to_owned());
    let patch =
        tokio::task::spawn_blocking(move || worktree::diff_patch(&dir, &base, "HEAD")).await;
    let patch = match patch {
        Ok(Ok(patch)) => patch,
        Ok(Err(why)) => {
            return finish(
                shared,
                node,
                RunStatus::Failed,
                &format!("cannot read the integration: {why}"),
            );
        }
        Err(error) => {
            return finish(
                shared,
                node,
                RunStatus::Failed,
                &format!("the git task failed: {error}"),
            );
        }
    };
    if patch.is_empty() {
        return finish(
            shared,
            node,
            RunStatus::Done,
            "the merged units changed nothing, so there is nothing to apply",
        );
    }
    shared
        .store
        .save_file(&shared.run, "integration.patch", &patch);
    let summary = summary(shared, integration).await;
    let choice = if shared.options.yes {
        APPLY.to_owned()
    } else {
        shared.emit(FlowEvent::Awaiting {
            run: shared.run.clone(),
        });
        decide(shared, &summary).await
    };
    let shipped = match choice.as_str() {
        APPLY => apply(shared, integration, &patch).await,
        BRANCH => keep(
            shared,
            integration,
            RunStatus::Done,
            "left as a branch for you to merge",
        ),
        _ => keep(shared, integration, RunStatus::Rejected, "not applied"),
    };
    finish(shared, node, shipped.status, &shipped.summary)
}

fn finish(shared: &Shared, node: &Node, status: RunStatus, summary: &str) -> Shipped {
    let state = if status == RunStatus::Done {
        NodeState::Merged
    } else {
        NodeState::Failed
    };
    shared.moved(
        &node.id,
        None,
        state,
        1,
        1,
        prometheus_policy::Lane::Contained,
        summary,
    );
    Shipped {
        status,
        summary: summary.to_owned(),
    }
}

/// What the person is shown: the units that merged, the ones that did not and why, the lessons
/// proposed, and the diffstat.
async fn summary(shared: &Shared, integration: &Worktree) -> String {
    let results = shared.state().results.clone();
    let mut text = String::from("Ship the merged work to your workspace?\n\n");
    for result in &results {
        let _ = writeln!(
            text,
            "  {}:{} · {} · {} attempt{} · {} lane",
            result.node,
            result.unit,
            result.state.name(),
            result.attempts,
            if result.attempts == 1 { "" } else { "s" },
            result.lane.name()
        );
        if matches!(
            result.state,
            NodeState::Held | NodeState::Blocked | NodeState::Failed
        ) {
            let _ = writeln!(
                text,
                "      not shipped: {}",
                result.evidence.lines().next().unwrap_or_default()
            );
        }
    }
    let proposals = shared
        .state()
        .record
        .as_ref()
        .map(|record| record.proposals.len())
        .unwrap_or_default();
    if proposals > 0 {
        let _ = write!(
            text,
            "\n{proposals} proposed constraint(s) wait for your answer after this.\n"
        );
    }
    let (dir, base) = (integration.path.clone(), integration.base().to_owned());
    let stat = tokio::task::spawn_blocking(move || worktree::diff_stat(&dir, &base, "HEAD"))
        .await
        .ok()
        .and_then(Result::ok)
        .unwrap_or_default();
    if !stat.is_empty() {
        text.push('\n');
        text.push_str(&stat);
    }
    text
}

/// Asks the person once. Nobody to ask is a no: shipping is never decided on their behalf.
async fn decide(shared: &Shared, summary: &str) -> String {
    let question = Question {
        question: summary.to_owned(),
        header: "Ship".to_owned(),
        options: vec![
            Choice {
                label: APPLY.to_owned(),
                description: "apply the merged work to your workspace if it applies cleanly; \
                              otherwise nothing is touched and the branch is kept"
                    .to_owned(),
            },
            Choice {
                label: BRANCH.to_owned(),
                description: "leave the merged work on a branch and touch nothing here".to_owned(),
            },
            Choice {
                label: REJECT.to_owned(),
                description: "do not apply it; the branch is kept".to_owned(),
            },
        ],
        multi_select: false,
    };
    match shared.context.asker.questions(&[question]).await {
        Answers::Given(answers) => match answers.first() {
            Some(Answer::Chose(chosen)) => {
                chosen.first().cloned().unwrap_or_else(|| REJECT.to_owned())
            }
            _ => REJECT.to_owned(),
        },
        Answers::Dismissed | Answers::Unanswered(_) => REJECT.to_owned(),
    }
}

/// Applies the patch to the workspace, whole or not at all.
async fn apply(shared: &Shared, integration: &Worktree, patch: &[u8]) -> Shipped {
    let (workspace, bytes) = (shared.workspace.clone(), patch.to_vec());
    let outcome = tokio::task::spawn_blocking(move || {
        worktree::apply_check(&workspace, &bytes)?;
        worktree::apply(&workspace, &bytes)
    })
    .await;
    match outcome {
        Ok(Ok(())) => {
            let tree = integration.clone();
            tokio::task::spawn_blocking(move || worktree::remove_all(&tree))
                .await
                .ok();
            shared.state().applied = true;
            Shipped {
                status: RunStatus::Done,
                summary: "applied to your workspace (nothing was staged)".to_owned(),
            }
        }
        Ok(Err(why)) => {
            let mut shipped = keep(
                shared,
                integration,
                RunStatus::Failed,
                "your workspace was not touched",
            );
            shipped.summary = format!(
                "the patch does not apply to your workspace as it is, so nothing was changed: {}. \
                 The merged work is on branch {}; merge it with `git merge {}` when you are ready.",
                why.lines().next().unwrap_or("it conflicts with your edits"),
                integration.branch,
                integration.branch
            );
            shipped
        }
        Err(error) => keep(
            shared,
            integration,
            RunStatus::Failed,
            &format!("the git task failed: {error}"),
        ),
    }
}

/// Puts the integration checkout away and keeps its branch.
fn keep(shared: &Shared, integration: &Worktree, status: RunStatus, how: &str) -> Shipped {
    worktree::detach(integration);
    if let Some(record) = shared.state().record.as_mut() {
        record.integration_branch = Some(integration.branch.clone());
    }
    Shipped {
        status,
        summary: format!(
            "{how}; the merged work is kept on branch {}",
            integration.branch
        ),
    }
}

/// Offers the proposed lessons once and records the ones accepted. Nobody to ask leaves them
/// pending, for `flow learn`.
pub async fn offer_lessons(shared: &Shared) {
    let proposals = shared
        .state()
        .record
        .as_ref()
        .map(|record| record.proposals.clone())
        .unwrap_or_default();
    if proposals.is_empty() || shared.options.yes {
        return;
    }
    let question = Question {
        question: "These constraints came out of units that were sent back and then went green. \
                   Add the ones you agree with to this flow's brief; they shape how its next run \
                   cuts the work."
            .to_owned(),
        header: "Learn".to_owned(),
        options: proposals
            .iter()
            .map(|line| Choice {
                label: line.clone(),
                description: String::new(),
            })
            .collect(),
        multi_select: true,
    };
    let Answers::Given(answers) = shared.context.asker.questions(&[question]).await else {
        return;
    };
    let Some(Answer::Chose(chosen)) = answers.first() else {
        return;
    };
    if chosen.is_empty() {
        return;
    }
    if shared
        .store
        .accept(&shared.flow.name, &shared.run, chosen)
        .is_ok()
        && let Some(record) = shared.state().record.as_mut()
    {
        record.proposals.retain(|line| !chosen.contains(line));
    }
}

/// Whether `path` is inside the workspace: a guard for what a patch may name.
#[must_use]
pub fn inside(path: &Path, workspace: &Path) -> bool {
    path.starts_with(workspace)
}
