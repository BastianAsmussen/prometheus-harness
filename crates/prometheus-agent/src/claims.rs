//! Claims of verification: whether the reply says the work was checked, and whether anything in
//! the run could have checked it.
//!
//! Every harness in the field relies on the model's own account of what it ran. The event stream
//! makes one part of that account checkable: a reply that says the tests pass, while no shell
//! command ran in that turn, is a claim with no observation behind it. This module decides only
//! that, in words, and never decides the work is wrong: a check may have run in an earlier turn,
//! which the note's wording allows for.

/// The reply claims a result only a command could have produced.
const CLAIMS: &[&str] = &[
    "tests pass",
    "test passes",
    "tests fail",
    "test fails",
    "all tests",
    "suite passes",
    "clippy is clean",
    "clippy clean",
    "builds cleanly",
    "build succeeds",
    "build passes",
    "i ran",
    "i have run",
    "ran the tests",
    "ran the suite",
    "verified that",
    "confirmed that",
];

/// The note a reply that claims a check with no command in the run earns; `None` when the reply
/// claims nothing, or when a command ran.
#[must_use]
pub fn unverified_claim(reply: &str, commands_run: usize) -> Option<String> {
    if commands_run > 0 {
        return None;
    }
    let lower = reply.to_lowercase();
    let claim = CLAIMS.iter().find(|claim| lower.contains(**claim))?;
    // A reply that says a command could not be run is not claiming its result, and it is the
    // honest form this note exists to encourage.
    for hedge in [
        "could not run",
        "couldn't run",
        "not run",
        "did not run",
        "haven't run",
        "have not run",
        "unable to run",
        "not able to run",
        "no tests",
    ] {
        if lower.contains(hedge) {
            return None;
        }
    }
    Some(format!(
        "This reply says “{claim}”, and no shell command ran in this run, so nothing in the \
         transcript supports it. Say what you actually ran, or that you did not run it."
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn note(reply: &str, commands: usize) -> Option<String> {
        unverified_claim(reply, commands)
    }

    #[test]
    fn a_claim_with_no_command_in_the_run_earns_a_note() {
        let note = note("The tests pass now.", 0).expect("a note");
        assert!(note.contains("tests pass"), "{note}");
        assert!(note.contains("no shell command ran"), "{note}");
    }

    #[test]
    fn a_claim_with_a_command_in_the_run_does_not() {
        assert!(note("The tests pass now.", 1).is_none());
    }

    #[test]
    fn a_reply_that_claims_nothing_does_not() {
        assert!(note("I changed the parser and left the tests alone.", 0).is_none());
    }

    #[test]
    fn a_reply_that_says_it_did_not_run_the_tests_is_the_honest_form_and_earns_nothing() {
        for reply in [
            "I could not run the tests here, so I cannot say they pass.",
            "The tests were not run.",
            "I did not run clippy.",
        ] {
            assert!(note(reply, 0).is_none(), "{reply}");
        }
    }
}
