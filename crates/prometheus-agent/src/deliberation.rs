//! Bounded automatic deliberation around final acceptance.
//!
//! The policy is deliberately deterministic. It spends no model call to guess whether a prompt is
//! difficult; it reacts to the observed final revision and verification evidence instead.

use serde::Deserialize;
use std::fmt::Write as _;

use crate::evidence::{ChangeEvidence, Verification};

/// The most evidence corrections one run may request before it ends as refused.
const MAX_CORRECTIONS: u32 = 2;
/// The most independent reviews one run may request.
const MAX_REVIEWS: u32 = 1;

/// State for one operator run.
#[derive(Debug, Default)]
pub struct Deliberation {
    enabled: bool,
    review: bool,
    start_revision: u64,
    corrections: u32,
    reviews: u32,
}

/// A closed, model-independent record of one automatic deliberation decision.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DeliberationEvent {
    /// The observed point that caused it: `acceptance` or `stuck`.
    pub trigger: String,
    /// What the harness did: `correct`, `review`, `accept`, `revise`, `inconclusive` or `refuse`.
    pub action: String,
    /// The change revision this concerns, or zero for a non-change trigger.
    pub revision: u64,
    /// The review model, when a model call was made.
    pub model: Option<String>,
}

impl Deliberation {
    /// Starts a run with evidence and independent-review policies set independently.
    pub const fn new_run(&mut self, enabled: bool, review: bool) {
        self.enabled = enabled;
        self.review = review;
        self.corrections = 0;
        self.reviews = 0;
    }

    /// Sets the session revision at which this run began.
    pub const fn start_at(&mut self, revision: u64) {
        self.start_revision = revision;
    }

    /// What should happen when every existing stop policy has finished.
    pub fn before_accept(&mut self, evidence: Option<&ChangeEvidence>) -> Acceptance {
        if !self.enabled && !self.review {
            return Acceptance::Pass;
        }
        let Some(evidence) = evidence else {
            return Acceptance::Pass;
        };
        if evidence.revision <= self.start_revision {
            return Acceptance::Pass;
        }
        if self.enabled
            && let Some(correction) = evidence.acceptance_correction()
        {
            if self.corrections < MAX_CORRECTIONS {
                self.corrections += 1;
                return Acceptance::Correct(correction);
            }
            return Acceptance::Refuse(format!(
                "automatic acceptance stopped after {MAX_CORRECTIONS} corrections: the final \
                 change still has no passing verification"
            ));
        }
        if self.review
            && self.reviews < MAX_REVIEWS
            && evidence.has_changes()
            && evidence.review_worthy()
            && matches!(evidence.verification, Verification::Passed { .. })
        {
            self.reviews += 1;
            return Acceptance::Review {
                revision: evidence.revision,
            };
        }
        Acceptance::Pass
    }

    /// Whether a critic's blocking correction may reopen work. It shares the same correction
    /// budget as deterministic evidence rather than creating a second loop allowance.
    pub const fn take_review_correction(&mut self) -> bool {
        if self.corrections >= MAX_CORRECTIONS {
            return false;
        }
        self.corrections += 1;
        true
    }

    /// A deterministic account of this run's deliberation state for compaction.
    #[must_use]
    pub fn handoff(&self) -> Option<String> {
        (self.enabled || self.review).then(|| {
            format!(
                "Automatic deliberation: evidence={}, independent review={}; run started at revision \
                 {}; {} of {MAX_CORRECTIONS} corrections used; {} of {MAX_REVIEWS} reviews used.",
                self.enabled, self.review, self.start_revision, self.corrections, self.reviews
            )
        })
    }
}

/// The controller's decision before final delivery.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Acceptance {
    /// Existing acceptance behavior may finish.
    Pass,
    /// Send this evidence back to the working agent.
    Correct(String),
    /// Ask an independent reviewer about this exact change revision.
    Review { revision: u64 },
    /// The correction budget is exhausted; this is not a clean finish.
    Refuse(String),
}

/// One finding from an independent review.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
pub struct ReviewFinding {
    /// Whether this finding blocks acceptance of the original request.
    #[serde(default)]
    pub blocking: bool,
    /// The most relevant file, when one exists.
    #[serde(default)]
    pub file: Option<String>,
    /// A one-based line, when known.
    #[serde(default)]
    pub line: Option<u32>,
    /// The original requirement at risk.
    pub requirement: String,
    /// What the reviewer actually observed.
    pub evidence: String,
    /// The bounded correction to verify.
    pub correction: String,
}

/// The independent review's verdict.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ReviewVerdict {
    /// No blocking mismatch with the original request was found.
    Accept {
        /// Nonblocking observations, suitable for the operator rather than automatic edits.
        notes: Vec<ReviewFinding>,
    },
    /// One or more evidence-backed findings block acceptance.
    Revise(Vec<ReviewFinding>),
    /// The reviewer could not support a verdict.
    Inconclusive(String),
}

#[derive(Deserialize)]
struct WireReview {
    verdict: String,
    #[serde(default)]
    reason: String,
    #[serde(default)]
    findings: Vec<ReviewFinding>,
}

/// Parses the strict JSON review response. Markdown fences are tolerated; malformed JSON, an
/// unknown verdict, and a blocking finding without evidence are all inconclusive, never acceptance.
pub fn parse_review(text: &str) -> ReviewVerdict {
    let trimmed = text.trim();
    let json = trimmed
        .strip_prefix("```json")
        .or_else(|| trimmed.strip_prefix("```"))
        .and_then(|body| body.strip_suffix("```"))
        .map_or(trimmed, str::trim);
    let Ok(wire) = serde_json::from_str::<WireReview>(json) else {
        return ReviewVerdict::Inconclusive("the reviewer returned malformed JSON".to_owned());
    };
    let unsupported = wire.findings.iter().any(|finding| {
        finding.blocking
            && (finding.requirement.trim().is_empty()
                || finding.evidence.trim().is_empty()
                || finding.correction.trim().is_empty())
    });
    if unsupported {
        return ReviewVerdict::Inconclusive(
            "a blocking review finding omitted its requirement, evidence or correction".to_owned(),
        );
    }
    match wire.verdict.as_str() {
        "accept" if wire.findings.iter().any(|finding| finding.blocking) => {
            ReviewVerdict::Inconclusive(
                "the reviewer said accept while returning a blocking finding".to_owned(),
            )
        }
        "accept" => ReviewVerdict::Accept {
            notes: wire.findings.into_iter().filter(|f| !f.blocking).collect(),
        },
        "revise" if wire.findings.iter().any(|finding| finding.blocking) => {
            ReviewVerdict::Revise(wire.findings.into_iter().filter(|f| f.blocking).collect())
        }
        "inconclusive" => ReviewVerdict::Inconclusive(if wire.reason.trim().is_empty() {
            "the reviewer gave no reason".to_owned()
        } else {
            wire.reason
        }),
        "revise" => ReviewVerdict::Inconclusive(
            "the reviewer said revise without a blocking finding".to_owned(),
        ),
        _ => ReviewVerdict::Inconclusive("the reviewer returned an unknown verdict".to_owned()),
    }
}

/// Formats blocking findings as one bounded correction for the working agent.
#[must_use]
pub fn review_correction(findings: &[ReviewFinding]) -> String {
    let mut text = String::from(
        "An independent reviewer found a possible mismatch with the original request. Verify each \
         finding against the code and request before changing anything. Fix only confirmed \
         blockers within the requested scope; do not implement optional suggestions.\n",
    );
    for finding in findings {
        let location = finding.file.as_deref().map_or_else(String::new, |file| {
            finding
                .line
                .map_or_else(|| format!(" ({file})"), |line| format!(" ({file}:{line})"))
        });
        let _ = write!(
            text,
            "\nBlocker{location}\nRequirement: {}\nEvidence: {}\nCorrection to verify: {}\n",
            finding.requirement, finding.evidence, finding.correction
        );
    }
    text
}

/// Formats nonblocking observations for the operator, bounded to three short items.
#[must_use]
pub fn review_notes(findings: &[ReviewFinding]) -> String {
    let mut text = String::new();
    for finding in findings.iter().take(3) {
        let location = finding.file.as_deref().map_or_else(String::new, |file| {
            finding
                .line
                .map_or_else(|| format!(" ({file})"), |line| format!(" ({file}:{line})"))
        });
        let _ = write!(
            text,
            "\nObservation{location}\nRequirement: {}\nEvidence: {}\n",
            finding.requirement, finding.evidence
        );
    }
    text
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::evidence::Verification;

    fn evidence(check: Verification) -> ChangeEvidence {
        ChangeEvidence {
            revision: 7,
            changed: vec!["src/lib.rs".to_owned()],
            verification: check,
            exact: true,
            ..ChangeEvidence::default()
        }
    }

    #[test]
    fn disabled_deliberation_preserves_the_fast_path() {
        let mut policy = Deliberation::default();
        policy.new_run(false, false);
        assert_eq!(
            policy.before_accept(Some(&evidence(Verification::NoCheckSinceChange))),
            Acceptance::Pass
        );
    }

    #[test]
    fn evidence_corrections_and_review_are_bounded() {
        let mut policy = Deliberation::default();
        policy.new_run(true, true);
        assert!(matches!(
            policy.before_accept(Some(&evidence(Verification::NoCheckSinceChange))),
            Acceptance::Correct(_)
        ));
        assert!(matches!(
            policy.before_accept(Some(&evidence(Verification::NoCheckSinceChange))),
            Acceptance::Correct(_)
        ));
        assert!(matches!(
            policy.before_accept(Some(&evidence(Verification::NoCheckSinceChange))),
            Acceptance::Refuse(_)
        ));

        policy.new_run(true, true);
        let passed = evidence(Verification::Passed {
            command: "cargo test".to_owned(),
        });
        assert_eq!(
            policy.before_accept(Some(&passed)),
            Acceptance::Review { revision: 7 }
        );
        assert_eq!(policy.before_accept(Some(&passed)), Acceptance::Pass);
        assert!(policy.take_review_correction());
        assert!(policy.take_review_correction());
        assert!(!policy.take_review_correction());
    }

    #[test]
    fn read_only_work_gets_no_review() {
        let mut policy = Deliberation::default();
        policy.new_run(true, true);
        assert_eq!(
            policy.before_accept(Some(&ChangeEvidence::default())),
            Acceptance::Pass
        );
        assert_eq!(policy.before_accept(None), Acceptance::Pass);

        let prose = ChangeEvidence {
            revision: 1,
            changed: vec!["ANSWER.md".to_owned()],
            verification: Verification::Passed {
                command: "sh check.sh".to_owned(),
            },
            exact: true,
            ..ChangeEvidence::default()
        };
        assert_eq!(policy.before_accept(Some(&prose)), Acceptance::Pass);

        policy.new_run(true, true);
        policy.start_at(7);
        assert_eq!(policy.before_accept(Some(&prose)), Acceptance::Pass);
    }

    #[test]
    fn evidence_only_never_requests_a_critic() {
        let mut policy = Deliberation::default();
        policy.new_run(true, false);
        let passed = evidence(Verification::Passed {
            command: "cargo test".to_owned(),
        });
        assert_eq!(policy.before_accept(Some(&passed)), Acceptance::Pass);
        assert!(matches!(
            policy.before_accept(Some(&evidence(Verification::NoCheckSinceChange))),
            Acceptance::Correct(_)
        ));
    }

    #[test]
    fn review_json_is_fail_closed_about_blocking_evidence() {
        let accepted = parse_review(r#"{"verdict":"accept","findings":[]}"#);
        assert_eq!(accepted, ReviewVerdict::Accept { notes: Vec::new() });
        let finding = ReviewFinding {
            blocking: true,
            file: Some("src/lib.rs".to_owned()),
            line: Some(4),
            requirement: "handle zero".to_owned(),
            evidence: "zero takes the empty branch".to_owned(),
            correction: "cover zero and return the documented value".to_owned(),
        };
        let revise = parse_review(
            r#"```json
            {"verdict":"revise","findings":[{"blocking":true,"file":"src/lib.rs","line":4,"requirement":"handle zero","evidence":"zero takes the empty branch","correction":"cover zero and return the documented value"}]}
            ```"#,
        );
        assert_eq!(revise, ReviewVerdict::Revise(vec![finding]));
        assert!(matches!(
            parse_review("not json"),
            ReviewVerdict::Inconclusive(_)
        ));
        assert!(matches!(
            parse_review(r#"{"verdict":"revise","findings":[]}"#),
            ReviewVerdict::Inconclusive(_)
        ));
        assert!(matches!(
            parse_review(
                r#"{"verdict":"accept","findings":[{"blocking":true,"requirement":"handle zero","evidence":"zero is empty","correction":"cover zero"}]}"#
            ),
            ReviewVerdict::Inconclusive(_)
        ));
        assert!(matches!(
            parse_review(
                r#"{"verdict":"accept","findings":[{"blocking":true,"requirement":"","evidence":"","correction":""}]}"#
            ),
            ReviewVerdict::Inconclusive(_)
        ));
    }
}
