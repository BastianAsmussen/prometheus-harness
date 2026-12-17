//! The report a run ends with: what each unit came to, what is kept and where, and what the run
//! proposes to learn.
//!
//! It is what the model reads as the `flow` tool's result and what print mode
//! shows last, so it says what to do next rather than only what happened.

use std::fmt::Write as _;

use super::event::{NodeState, RunStatus};
use super::shared::UnitResult;

/// How much of one worker's report the run's own report carries.
const REPORT_CHARS: usize = 3_000;

/// What a run ended as, for the report.
pub struct Ending<'a> {
    /// The flow's name.
    pub flow: &'a str,
    /// The run's id.
    pub run: &'a str,
    /// How it ended.
    pub status: RunStatus,
    /// What it did, in a line.
    pub summary: &'a str,
    /// Every unit.
    pub units: &'a [UnitResult],
    /// Constraints proposed and not yet accepted.
    pub proposals: &'a [String],
    /// Where the run's files are, for the footer.
    pub kept: &'a [String],
}

/// What to do about a run that ended as `status`.
const fn advice(status: RunStatus) -> &'static str {
    match status {
        RunStatus::NeedsReplan => {
            "A unit used every attempt it had. Another correction cannot see the plan that cut \
             it, so the plan is what to change: recut the work, then run the flow again."
        }
        RunStatus::Failed => {
            "The run stopped on a failure that is not one unit's. Fix what is named above, then run it again."
        }
        RunStatus::Rejected => "Nothing was applied.",
        RunStatus::Budget => {
            "The flow's budget ran out. Raise it in the flow file, or cut the work smaller."
        }
        RunStatus::Cancelled => "The run was stopped.",
        RunStatus::Done | RunStatus::Running | RunStatus::Interrupted => "",
    }
}

/// The report.
#[must_use]
pub fn report(ending: &Ending<'_>) -> String {
    let mut text = format!(
        "Flow {} · run {} · {}\n{}\n",
        ending.flow,
        ending.run,
        ending.status.name(),
        ending.summary
    );
    if !ending.units.is_empty() {
        text.push_str("\nUnits\n");
        for unit in ending.units {
            let _ = writeln!(
                text,
                "  {}:{} · {} · {} attempt{} · {} lane",
                unit.node,
                unit.unit,
                unit.state.name(),
                unit.attempts,
                if unit.attempts == 1 { "" } else { "s" },
                unit.lane.name()
            );
            if matches!(
                unit.state,
                NodeState::Failed | NodeState::Blocked | NodeState::Held
            ) {
                for line in unit.evidence.lines().take(12) {
                    let _ = writeln!(text, "      {line}");
                }
            }
            for sent_back in &unit.returns {
                let _ = writeln!(
                    text,
                    "      sent back at attempt {} ({}): {}",
                    sent_back.attempt, sent_back.source, sent_back.reason
                );
            }
        }
    }
    // What the workers said when they were done: for a read-only flow, the findings are the
    // result, and the model that asked for the run needs them in front of it.
    let said: Vec<&UnitResult> = ending
        .units
        .iter()
        .filter(|unit| {
            matches!(unit.state, NodeState::Merged | NodeState::Green) && !unit.report.is_empty()
        })
        .collect();
    if !said.is_empty() {
        text.push_str("\nReports\n");
        for unit in said {
            let _ = writeln!(text, "\n[{}:{}]", unit.node, unit.unit);
            let shown: String = unit.report.chars().take(REPORT_CHARS).collect();
            text.push_str(shown.trim_end());
            if unit.report.chars().count() > REPORT_CHARS {
                text.push_str("\n… (cut; the full report is in the run's files)");
            }
            text.push('\n');
        }
    }
    if !ending.proposals.is_empty() {
        text.push_str(
            "\nProposed constraints (not applied; `flow learn` adds the ones you accept)\n",
        );
        for (index, line) in ending.proposals.iter().enumerate() {
            let _ = writeln!(text, "  {}. {line}", index + 1);
        }
    }
    if !ending.kept.is_empty() {
        text.push_str("\nKept\n");
        for line in ending.kept {
            let _ = writeln!(text, "  {line}");
        }
    }
    let advice = advice(ending.status);
    if !advice.is_empty() {
        let _ = write!(text, "\n{advice}\n");
    }
    text
}

#[cfg(test)]
mod tests {
    use prometheus_policy::Lane;

    use super::*;
    use crate::flow::store::ReturnRecord;

    fn unit(name: &str, state: NodeState, attempts: u8) -> UnitResult {
        UnitResult {
            node: "work".to_owned(),
            unit: name.to_owned(),
            state,
            attempts,
            lane: Lane::Contained,
            report: String::new(),
            evidence: String::new(),
            branch: None,
            returned: attempts > 1,
            returns: Vec::new(),
        }
    }

    #[test]
    fn a_report_names_each_unit_the_failures_evidence_and_what_to_do() {
        let mut failed = unit("api", NodeState::Failed, 3);
        failed.evidence = "expected 302, got 200\nhandlers/auth.py:88".to_owned();
        failed.returns = vec![ReturnRecord {
            attempt: 1,
            source: "check".to_owned(),
            reason: "test_auth failed".to_owned(),
        }];
        let units = [unit("utils", NodeState::Merged, 1), failed];
        let proposals = ["adapters keep keyword args".to_owned()];
        let kept = ["unit api: branch prometheus/flow-r1-api-123".to_owned()];
        let text = report(&Ending {
            flow: "port",
            run: "r1",
            status: RunStatus::NeedsReplan,
            summary: "1 of 2 units merged",
            units: &units,
            proposals: &proposals,
            kept: &kept,
        });
        assert!(
            text.starts_with("Flow port · run r1 · needs_replan\n1 of 2 units merged\n"),
            "{text}"
        );
        assert!(
            text.contains("work:utils · merged · 1 attempt · contained lane"),
            "{text}"
        );
        assert!(text.contains("work:api · failed · 3 attempts"), "{text}");
        assert!(text.contains("      handlers/auth.py:88"), "{text}");
        assert!(
            text.contains("sent back at attempt 1 (check): test_auth failed"),
            "{text}"
        );
        assert!(text.contains("1. adapters keep keyword args"), "{text}");
        assert!(
            text.contains("unit api: branch prometheus/flow-r1-api-123"),
            "{text}"
        );
        assert!(text.contains("the plan is what to change"), "{text}");
    }

    #[test]
    fn a_clean_run_says_nothing_to_fix() {
        let text = report(&Ending {
            flow: "audit",
            run: "r2",
            status: RunStatus::Done,
            summary: "done",
            units: &[unit("a", NodeState::Green, 1)],
            proposals: &[],
            kept: &[],
        });
        assert!(
            !text.contains("Proposed") && !text.contains("Kept"),
            "{text}"
        );
        assert!(text.ends_with("lane\n"), "{text}");
    }
}

#[cfg(test)]
mod reports_tests {
    use prometheus_policy::Lane;

    use super::*;

    #[test]
    fn the_workers_reports_come_with_the_report_cut_when_long() {
        let unit = |name: &str, report: String| UnitResult {
            node: "audit".to_owned(),
            unit: name.to_owned(),
            state: NodeState::Green,
            attempts: 1,
            lane: Lane::Contained,
            report,
            evidence: String::new(),
            branch: None,
            returned: false,
            returns: Vec::new(),
        };
        let units = [
            unit("auth", "found a missing check at login.rs:42".to_owned()),
            unit("db", "x".repeat(5_000)),
        ];
        let text = report(&Ending {
            flow: "audit",
            run: "r",
            status: RunStatus::Done,
            summary: "2 of 2 units came through",
            units: &units,
            proposals: &[],
            kept: &[],
        });
        assert!(
            text.contains("[audit:auth]\nfound a missing check at login.rs:42"),
            "{text}"
        );
        assert!(text.contains("[audit:db]"), "{text}");
        assert!(
            text.contains("(cut; the full report is in the run's files)"),
            "{text}"
        );
        assert!(text.len() < 5_000, "{}", text.len());
    }
}
