//! The hook the intelligence layer uses to watch a run and speak to the model.
//!
//! A [`Mind`] observes; it never sits between the provider and the front end. The agent calls it
//! inline, so every method must return at once: bookkeeping only, no I/O and no waiting. Slow
//! work (reading `/proc`, searching memory, a background model call) runs in the mind's own tasks
//! and is picked up by a later [`Mind::note`], or not at all.
//!
//! The mind reaches the model in two ways only:
//! - a [`Note`], at most one per request, appended to the conversation right before it is sent;
//! - a guard reason, returned as the error result of a call it stops.

use std::sync::Arc;
use std::time::Duration;

use prometheus_ai::ToolCall;

use crate::goal::{Evidence, Loop, Status};
use crate::{Event, Finished, Tool};

/// Context from the harness for the model's next reply.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Note {
    /// The part of the harness that wrote it, such as `intuition`; the model sees it.
    pub source: String,
    /// The note, short and specific.
    pub text: String,
    /// Whether it concerns the next reply only, rather than the rest of the run.
    pub turn: bool,
}

/// Tools that can appear during a session, such as those the agent declares itself. They are
/// listed after the agent's own and the mind's; keep their order stable.
pub trait ToolSource: Send + Sync {
    /// The tools available now.
    fn tools(&self) -> Vec<Arc<dyn Tool>>;
}

/// Watches a run: sees its events, may stop tool calls, and may add one note per request.
pub trait Mind: Send + Sync {
    /// Every event the agent reports, in order, except streaming deltas.
    fn observe(&self, _event: &Event) {}

    /// Before a call is checked against the permission rules. A reason stops the call: the model
    /// receives it as the call's error result, so word it as what happened and what to do.
    fn guard(&self, _call: &ToolCall, _read_only: bool) -> Option<String> {
        None
    }

    /// After each round of calls: a reason to end the run now, said to the operator. A guard
    /// reason stops one call and the model may make the next the same; this is for a model that
    /// keeps on, so the run does not go on spending against a wall.
    fn halt(&self) -> Option<String> {
        None
    }

    /// After every call, whether it ran or was refused.
    fn finished(&self, _finished: &Finished<'_>) {}

    /// Right before each request: the note to append, if one is due.
    fn note(&self) -> Option<Note> {
        None
    }

    /// After a call that changed files: a short truthful line for the model, added to the
    /// call's result. It is state, not a reminder: what has changed since the last check.
    fn footer(&self, _finished: &Finished<'_>) -> Option<String> {
        None
    }

    /// Tools the mind offers now, listed after the agent's own. The list may grow during a
    /// session; keep its order stable, since the tools are part of the cached prompt.
    fn tools(&self) -> Vec<Arc<dyn Tool>> {
        Vec::new()
    }

    /// The todo items the model keeps that are not done, as text, oldest first: what is left
    /// when it would stop. None when it keeps no list or the list is finished.
    fn open_todos(&self) -> Vec<String> {
        Vec::new()
    }

    /// Whether the harness may invoke bounded evidence-based deliberation.
    fn automatic_deliberation(&self) -> bool {
        false
    }

    /// Whether a passing final revision may earn one independent review.
    fn automatic_review(&self) -> bool {
        false
    }

    /// Heuristic final-change evidence when no exact workspace recorder is available.
    fn change_evidence(&self) -> Option<crate::evidence::ChangeEvidence> {
        None
    }

    /// Heuristic evidence limited to the current operator run. Mind work already resets its
    /// run-local path set at each prompt, so this is the same snapshot.
    fn change_evidence_since(&self, _since: u64) -> Option<crate::evidence::ChangeEvidence> {
        self.change_evidence()
    }

    /// Deterministic state to carry beside a compaction summary. This is rendered into the
    /// compaction message, so normal session persistence and replay keep it without a new format.
    fn handoff(&self) -> Option<String> {
        None
    }

    /// Reopens an armed goal after an evidence or reviewer correction. Its next acceptance must
    /// run the check again rather than inherit the earlier green verdict.
    fn reopen_goal(&self) {}

    /// What the loop may do about a goal at the point the model would stop: nothing, a check
    /// to run now, or a wait. Only an explicitly armed goal with a check that is due returns
    /// [`Loop::Check`]; the agent runs the check itself and reports back with
    /// [`Mind::checked`].
    fn goal_loop(&self, _usage: Duration, _tokens: u64) -> Loop {
        Loop::Idle
    }

    /// The goal's check ran; `evidence` is its result. The mind decides what the goal's state is
    /// now and returns [`LoopOutcome::Next`] to go on, or [`LoopOutcome::Stop`] with the line
    /// for the operator.
    fn checked(&self, evidence: Evidence) -> LoopOutcome {
        LoopOutcome::Stop(Box::new(GoalEnd {
            goal: None,
            status: Status::Met,
            evidence: Some(evidence),
            reason: None,
            notice: None,
        }))
    }

    /// The goal as it stands, for the front ends' sessions and panels; `None` when there is
    /// none. Call it after any [`LoopOutcome::Stop`] or [`LoopOutcome::Next`], not before.
    fn goal_event(&self) -> Option<crate::GoalEvent> {
        None
    }
}

/// What follows a check of a goal.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LoopOutcome {
    /// The model gets the note and goes on: the same run continues.
    Next(Note),
    /// The run ends: the goal met, a bound hit, or the operator cancelled.
    Stop(Box<GoalEnd>),
}

/// How a looping goal ended, or where it stands when the run stopped around it.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct GoalEnd {
    /// The goal as it stands, for the event and the session; `None` when there is none.
    pub goal: Option<crate::GoalEvent>,
    /// How it stands.
    pub status: Status,
    /// The proof, as the operator sees it.
    pub evidence: Option<Evidence>,
    /// Why it stands so, when it is paused.
    pub reason: Option<String>,
    /// What the operator should know, such as which bound was hit and how to widen it.
    pub notice: Option<String>,
}
