//! The operator's standing constraints, as the model is told them.
//!
//! A constraint the harness can check is also enforced as a permission rule (in
//! `prometheus_policy`), so a weak model does not have to remember it: the call is stopped or
//! asked about whatever the model thinks. The ones that cannot be checked are only words here,
//! and the model is told plainly that they are a request rather than a boundary, so the operator
//! is never misled about what will hold.
//!
//! The list is stable for a session, so it is a fact in the outbox: the model hears it once, and
//! hears it again after a compaction, when it has forgotten what the summary left out.

use crate::outbox::Pending;

/// The source of the note that states the constraints, and of what the model holds.
pub const SOURCE: &str = "constraints";

/// One constraint as the model is told it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Constraint {
    /// The rule, in the operator's words.
    pub text: String,
    /// A short name, when it has one.
    pub id: Option<String>,
    /// Whether the harness enforces it, rather than only asking the model to follow it.
    pub enforced: bool,
    /// Whether it is a boundary (hard) rather than a preference (soft).
    pub hard: bool,
}

impl Constraint {
    /// The constraint as one line of the note.
    fn line(&self) -> String {
        let name = self
            .id
            .as_deref()
            .map_or_else(String::new, |id| format!("{id}: "));
        let kind = match (self.hard, self.enforced) {
            (true, true) => "hard, enforced by the harness",
            (true, false) => "hard, a request the harness cannot check",
            (false, true) => "soft, enforced by the harness",
            (false, false) => "soft",
        };
        format!("- {name}{} [{kind}]", self.text)
    }
}

/// The note that states `constraints`, or `None` when there are none. Every constraint is
/// named, with whether the harness enforces it, so a model does not treat a request as a
/// boundary or a boundary as a suggestion.
#[must_use]
pub fn note(constraints: &[Constraint]) -> Option<String> {
    if constraints.is_empty() {
        return None;
    }
    let mut text = String::from(
        "The operator set these constraints on this session. A hard one is a boundary; one the \
         harness enforces is stopped or asked about before a matching call runs, whatever you \
         decide, so do not test it: it will not pass. A hard one the harness cannot check is a \
         request you must keep, and say so if it conflicts with the task. Break a soft one only \
         with a stated reason.\n",
    );
    for constraint in constraints {
        text.push_str(&constraint.line());
        text.push('\n');
    }
    Some(text)
}

/// The note for `constraints`, as a lasting one: the fact's value is their combined text, so
/// changing the set re-offers the note and leaving it unchanged does not.
#[must_use]
pub fn pending(constraints: &[Constraint]) -> Option<Pending> {
    let text = note(constraints)?;
    let value = constraints
        .iter()
        .map(Constraint::line)
        .collect::<Vec<_>>()
        .join("\n");
    Some(Pending {
        fact: Some(value),
        ..Pending::lasting(SOURCE, text, 3)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rule(text: &str, enforced: bool, hard: bool) -> Constraint {
        Constraint {
            text: text.to_owned(),
            id: None,
            enforced,
            hard,
        }
    }

    #[test]
    fn nothing_is_said_without_constraints() {
        assert_eq!(note(&[]), None);
        assert_eq!(pending(&[]), None);
    }

    #[test]
    fn a_constraint_says_whether_the_harness_enforces_it() {
        let text = note(&[rule("Do not modify package-lock.json.", true, true)]).expect("a note");
        assert!(text.contains("enforced by the harness"), "{text}");
        assert!(text.contains("Do not modify package-lock.json."), "{text}");

        let text = note(&[rule("Prefer tabs.", false, false)]).expect("a note");
        assert!(text.contains("[soft]"), "{text}");
        assert!(
            !text.contains("enforced by the harness"),
            "a soft, unchecked rule claims no enforcement: {text}"
        );
    }

    #[test]
    fn the_fact_value_is_the_rule_set_so_only_a_change_re_offers_it() {
        let one = pending(&[rule("Do not commit.", true, true)]).expect("a note");
        let same = pending(&[rule("Do not commit.", true, true)]).expect("a note");
        let other = pending(&[rule("Do not push.", true, true)]).expect("a note");
        assert_eq!(one.fact, same.fact);
        assert_ne!(one.fact, other.fact);
        assert_eq!(one.source, SOURCE);
    }
}
