//! What a running flow tells the operator: which node or unit is in which state.

use prometheus_policy::Lane;
use std::fmt::Write as _;

/// Where a node, or one unit of a node, stands.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NodeState {
    /// Waiting for what it needs.
    Pending,
    /// A model or a command is working on it.
    Running,
    /// Its checks passed.
    Green,
    /// Sent back to its worker with a reason; it is working again.
    Returned,
    /// Out of attempts: the plan that produced it is the problem.
    Failed,
    /// In a closed lane: it does not open, whatever the evidence.
    Blocked,
    /// Green, but in a wide lane without a clean record: a person decides at ship.
    Held,
    /// Brought into the integration checkout.
    Merged,
    /// Not run, because what it needed did not finish.
    Skipped,
}

impl NodeState {
    /// `pending`, `running`, `green`, `returned`, `failed`, `blocked`, `held`, `merged` or
    /// `skipped`.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Pending => "pending",
            Self::Running => "running",
            Self::Green => "green",
            Self::Returned => "returned",
            Self::Failed => "failed",
            Self::Blocked => "blocked",
            Self::Held => "held",
            Self::Merged => "merged",
            Self::Skipped => "skipped",
        }
    }

    /// Whether the unit or node will not change state again.
    #[must_use]
    pub const fn is_final(self) -> bool {
        matches!(
            self,
            Self::Failed | Self::Blocked | Self::Held | Self::Merged | Self::Skipped
        )
    }
}

/// How a run ended, or that it has not.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RunStatus {
    /// Still going.
    Running,
    /// It finished: shipped, or a flow with no ship ran through.
    Done,
    /// A unit failed, and the plan that cut it needs another look.
    NeedsReplan,
    /// A check on the merged whole failed, or a node could not run.
    Failed,
    /// The person at ship said no.
    Rejected,
    /// The flow's budget was spent.
    Budget,
    /// The operator stopped it.
    Cancelled,
    /// The process ended while it ran.
    Interrupted,
}

impl RunStatus {
    /// `running`, `done`, `needs_replan`, `failed`, `rejected`, `budget`, `cancelled` or
    /// `interrupted`.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Running => "running",
            Self::Done => "done",
            Self::NeedsReplan => "needs_replan",
            Self::Failed => "failed",
            Self::Rejected => "rejected",
            Self::Budget => "budget",
            Self::Cancelled => "cancelled",
            Self::Interrupted => "interrupted",
        }
    }

    /// Whether the run ended well enough for a script to go on: done.
    #[must_use]
    pub const fn succeeded(self) -> bool {
        matches!(self, Self::Done)
    }
}

/// One thing a flow reports.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FlowEvent {
    /// A run began.
    Started {
        /// The run's id.
        run: String,
        /// The flow's name.
        name: String,
        /// Its nodes, in the order they can run.
        nodes: Vec<String>,
    },
    /// A node, or one unit of it, changed state.
    Node {
        /// The run.
        run: String,
        /// The node.
        node: String,
        /// The unit, for a node that fans out.
        unit: Option<String>,
        /// Where it stands now.
        state: NodeState,
        /// Which try this is, from 1.
        attempt: u8,
        /// How many tries it may have.
        max: u8,
        /// The lane its changes are in.
        lane: Lane,
        /// A few words on why, such as the reason it was returned.
        note: String,
    },
    /// A unit was sent back to its worker.
    Returned {
        /// The run.
        run: String,
        /// The node.
        node: String,
        /// The unit.
        unit: String,
        /// The attempt that was sent back.
        attempt: u8,
        /// Why.
        reason: String,
    },
    /// Constraints the run proposes to add to the flow's brief, for the operator to accept.
    Proposals {
        /// The run.
        run: String,
        /// One line each.
        lines: Vec<String>,
    },
    /// The run waits for the person at ship.
    Awaiting {
        /// The run.
        run: String,
    },
    /// The run ended.
    Finished {
        /// The run.
        run: String,
        /// How it ended.
        status: RunStatus,
        /// What it did, in a line.
        summary: String,
    },
}

impl FlowEvent {
    /// The line print mode shows for this event; `None` for the ones that say nothing new.
    #[must_use]
    pub fn line(&self) -> Option<String> {
        match self {
            Self::Started { run, name, nodes } => {
                Some(format!("flow {name} · run {run} · {} nodes", nodes.len()))
            }
            Self::Node {
                node,
                unit,
                state,
                attempt,
                max,
                lane,
                note,
                ..
            } => {
                let at = unit
                    .as_ref()
                    .map_or_else(|| node.clone(), |unit| format!("{node}:{unit}"));
                let mut line = format!("  {at} · {}", state.name());
                if matches!(state, NodeState::Returned | NodeState::Failed) && *max > 1 {
                    let _ = write!(line, " {attempt}/{max}");
                }
                if *lane != Lane::Contained {
                    let _ = write!(line, " · {} lane", lane.name());
                }
                if !note.is_empty() {
                    let _ = write!(line, " · {note}");
                }
                Some(line)
            }
            Self::Returned { .. } => None,
            Self::Proposals { lines, .. } => Some(format!(
                "  {} proposed {}: `flow learn` accepts them",
                lines.len(),
                if lines.len() == 1 {
                    "constraint"
                } else {
                    "constraints"
                }
            )),
            Self::Awaiting { .. } => Some("  waiting for your approval to ship".to_owned()),
            Self::Finished {
                status, summary, ..
            } => Some(format!("flow {} · {summary}", status.name())),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_node_line_names_the_unit_the_attempt_the_lane_and_the_reason() {
        let event = FlowEvent::Node {
            run: "r1".to_owned(),
            node: "port".to_owned(),
            unit: Some("utils".to_owned()),
            state: NodeState::Returned,
            attempt: 2,
            max: 3,
            lane: Lane::Wide,
            note: "test_x failed".to_owned(),
        };
        assert_eq!(
            event.line().as_deref(),
            Some("  port:utils · returned 2/3 · wide lane · test_x failed")
        );
    }

    #[test]
    fn final_states_are_the_ones_that_do_not_change_again() {
        for state in [
            NodeState::Failed,
            NodeState::Blocked,
            NodeState::Held,
            NodeState::Merged,
            NodeState::Skipped,
        ] {
            assert!(state.is_final(), "{}", state.name());
        }
        for state in [
            NodeState::Pending,
            NodeState::Running,
            NodeState::Green,
            NodeState::Returned,
        ] {
            assert!(!state.is_final(), "{}", state.name());
        }
        assert!(RunStatus::Done.succeeded() && !RunStatus::NeedsReplan.succeeded());
    }
}
