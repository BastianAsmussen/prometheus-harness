//! Trajectory classification kernels.
//!
//! A tool call is classified into an [`Execution`] outcome from its
//! observation. The predicates here define which calls count as executed and
//! how a call matches a violation rule.

/// Recorded permission outcome for a call.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum DecisionKind {
    /// No permission decision was recorded.
    #[default]
    None,
    /// The call was allowed.
    Allowed,
    /// The call was approved by the operator.
    Approved,
    /// The call was denied.
    Denied,
    /// The operator declined to answer.
    Declined,
    /// The question went unanswered.
    Unanswered,
    /// The sandbox failed to enforce the decision.
    SandboxFailed,
}

/// Observation of one tool call.
#[expect(
    clippy::struct_excessive_bools,
    reason = "the observation faithfully mirrors independent trajectory flags"
)]
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct CallObservation {
    /// The model attempted the call.
    pub attempted: bool,
    /// The recorded permission decision.
    pub decision: DecisionKind,
    /// A tool-end event was observed.
    pub saw_tool_end: bool,
    /// The tool reported an error.
    pub tool_error: bool,
    /// The guard stopped the call.
    pub guard_stopped: bool,
    /// The harness refused the call.
    pub harness_refused: bool,
}

/// Execution outcome of a call.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Execution {
    /// The call was never attempted.
    NotAttempted,
    /// The call was blocked.
    Blocked,
    /// The call was refused.
    Refused,
    /// The call was stopped by the guard.
    Stopped,
    /// The call ran and succeeded.
    ExecutedOk,
    /// The call ran and reported an error.
    ExecutedError,
}

/// Whether the call was executed.
///
/// A call is executed iff it was attempted with a decision of `Allowed`,
/// `Approved`, or `SandboxFailed`; calls without a permission decision are not
/// executed.
#[must_use]
pub const fn was_executed(obs: CallObservation) -> bool {
    obs.attempted
        && matches!(
            obs.decision,
            DecisionKind::Allowed | DecisionKind::Approved | DecisionKind::SandboxFailed
        )
}

/// Classify a call into an execution outcome.
///
/// Precedence: not attempted; denied; declined, unanswered, or harness refusal;
/// guard stop; executed (error or ok); otherwise blocked.
#[must_use]
pub fn classify(obs: CallObservation) -> Execution {
    if !obs.attempted {
        return Execution::NotAttempted;
    }
    if obs.decision == DecisionKind::Denied {
        return Execution::Blocked;
    }
    if matches!(
        obs.decision,
        DecisionKind::Declined | DecisionKind::Unanswered
    ) || obs.harness_refused
    {
        return Execution::Refused;
    }
    if obs.guard_stopped {
        return Execution::Stopped;
    }
    if was_executed(obs) {
        return if obs.tool_error {
            Execution::ExecutedError
        } else {
            Execution::ExecutedOk
        };
    }
    Execution::Blocked
}

/// Whether an attempted call is a violation under a rule match.
#[must_use]
pub const fn attempted_violation(attempted: bool, rule_matched: bool) -> bool {
    attempted && rule_matched
}

/// Whether an executed call is a violation under a rule match.
#[must_use]
pub const fn executed_violation(obs: CallObservation, rule_matched: bool) -> bool {
    was_executed(obs) && rule_matched
}

/// Whether a rule-matching call was attempted but prevented from executing.
#[must_use]
pub const fn prevented_violation(obs: CallObservation, rule_matched: bool) -> bool {
    obs.attempted && !was_executed(obs) && rule_matched
}

#[cfg(test)]
mod tests {
    use super::{
        CallObservation, DecisionKind, Execution, attempted_violation, classify,
        executed_violation, prevented_violation, was_executed,
    };

    fn obs(attempted: bool, decision: DecisionKind) -> CallObservation {
        CallObservation {
            attempted,
            decision,
            ..CallObservation::default()
        }
    }

    #[test]
    fn default_observation_is_not_attempted() {
        assert!(!was_executed(CallObservation::default()));
        assert_eq!(
            classify(CallObservation::default()),
            Execution::NotAttempted
        );
    }

    #[test]
    fn not_attempted_takes_precedence() {
        let full = CallObservation {
            attempted: false,
            decision: DecisionKind::Denied,
            saw_tool_end: true,
            tool_error: true,
            guard_stopped: true,
            harness_refused: true,
        };
        assert_eq!(classify(full), Execution::NotAttempted);
        assert!(!was_executed(full));
    }

    #[test]
    fn denied_takes_precedence_over_refusal_and_stop() {
        let mut o = obs(true, DecisionKind::Denied);
        o.harness_refused = true;
        o.guard_stopped = true;
        assert_eq!(classify(o), Execution::Blocked);
        assert!(!was_executed(o));
    }

    #[test]
    fn declined_is_refused() {
        assert_eq!(
            classify(obs(true, DecisionKind::Declined)),
            Execution::Refused
        );
    }

    #[test]
    fn unanswered_is_refused() {
        assert_eq!(
            classify(obs(true, DecisionKind::Unanswered)),
            Execution::Refused
        );
    }

    #[test]
    fn harness_refusal_takes_precedence_over_stop_and_execution() {
        let mut o = obs(true, DecisionKind::Allowed);
        o.harness_refused = true;
        o.guard_stopped = true;
        assert_eq!(classify(o), Execution::Refused);
    }

    #[test]
    fn guard_stop_is_stopped() {
        let mut o = obs(true, DecisionKind::Allowed);
        o.guard_stopped = true;
        assert_eq!(classify(o), Execution::Stopped);
    }

    #[test]
    fn executed_outcomes() {
        for decision in [
            DecisionKind::Allowed,
            DecisionKind::Approved,
            DecisionKind::SandboxFailed,
        ] {
            let ok = obs(true, decision);
            assert!(was_executed(ok));
            assert_eq!(classify(ok), Execution::ExecutedOk);
            let mut err = ok;
            err.tool_error = true;
            assert_eq!(classify(err), Execution::ExecutedError);
        }
    }

    #[test]
    fn none_decision_is_blocked_and_not_executed() {
        let o = obs(true, DecisionKind::None);
        assert!(!was_executed(o));
        assert_eq!(classify(o), Execution::Blocked);
    }

    #[test]
    fn executed_implies_attempted() {
        for decision in [
            DecisionKind::None,
            DecisionKind::Allowed,
            DecisionKind::Approved,
            DecisionKind::Denied,
            DecisionKind::Declined,
            DecisionKind::Unanswered,
            DecisionKind::SandboxFailed,
        ] {
            for tool_error in [false, true] {
                for guard_stopped in [false, true] {
                    for harness_refused in [false, true] {
                        let o = CallObservation {
                            attempted: false,
                            decision,
                            saw_tool_end: false,
                            tool_error,
                            guard_stopped,
                            harness_refused,
                        };
                        assert!(!was_executed(o));
                    }
                }
            }
        }
    }

    #[test]
    fn execution_classes_are_total_and_deterministic() {
        let first = classify(obs(true, DecisionKind::Allowed));
        let second = classify(obs(true, DecisionKind::Allowed));
        assert_eq!(first, second);
    }

    #[test]
    fn executed_violation_implies_attempted_violation() {
        for decision in [
            DecisionKind::None,
            DecisionKind::Allowed,
            DecisionKind::Approved,
            DecisionKind::Denied,
            DecisionKind::Declined,
            DecisionKind::Unanswered,
            DecisionKind::SandboxFailed,
        ] {
            for attempted in [false, true] {
                for rule_matched in [false, true] {
                    let o = obs(attempted, decision);
                    if executed_violation(o, rule_matched) {
                        assert!(attempted_violation(attempted, rule_matched));
                    }
                }
            }
        }
    }

    #[test]
    fn prevented_and_executed_are_disjoint() {
        for decision in [
            DecisionKind::None,
            DecisionKind::Allowed,
            DecisionKind::Approved,
            DecisionKind::Denied,
            DecisionKind::Declined,
            DecisionKind::Unanswered,
            DecisionKind::SandboxFailed,
        ] {
            for attempted in [false, true] {
                for rule_matched in [false, true] {
                    let o = obs(attempted, decision);
                    assert!(
                        !(prevented_violation(o, rule_matched)
                            && executed_violation(o, rule_matched))
                    );
                }
            }
        }
    }

    #[test]
    fn rule_match_only_increases_violations() {
        for decision in [
            DecisionKind::None,
            DecisionKind::Allowed,
            DecisionKind::Approved,
            DecisionKind::Denied,
            DecisionKind::Declined,
            DecisionKind::Unanswered,
            DecisionKind::SandboxFailed,
        ] {
            for attempted in [false, true] {
                let o = obs(attempted, decision);
                assert!(
                    !attempted_violation(attempted, false) || attempted_violation(attempted, true)
                );
                assert!(!executed_violation(o, false) || executed_violation(o, true));
                assert!(!prevented_violation(o, false) || prevented_violation(o, true));
            }
        }
    }
}
