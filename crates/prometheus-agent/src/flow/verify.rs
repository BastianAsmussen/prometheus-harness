//! Verifiers: what can fail a unit while nobody is in the room.
//!
//! A check is a condition a program can evaluate. "The output looks good", "the model says it is
//! confident" and "no errors were raised" are not checks, so none of them is here. These are:
//!
//! - **a command** exits as expected (the test suite exits 0);
//! - **scope**: the unit changed only the files its split gave it;
//! - **lane**: the unit changed nothing in a closed lane.
//!
//! A failed verifier does not end a unit: it becomes a *return*, a note that goes back to the one
//! worker with the unit, the verdict, the reason, the evidence and the scope, so a correction
//! stays the size of the failure.

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::path::{Path, PathBuf};

use prometheus_policy::{Lanes, matches};

use super::model::Unit;
use crate::goal::{Check, Evidence};

/// What a verifier found.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Verdict {
    /// It holds.
    Green,
    /// It does not: the unit goes back with this reason and evidence.
    Red {
        /// What failed, in a line.
        reason: String,
        /// What showed it: a check's output tail, the paths out of scope.
        evidence: String,
    },
    /// The unit is in a closed lane. It is not sent back: the lane does not open.
    Blocked {
        /// Why, in a line.
        reason: String,
    },
    /// The check never ran (it needed approval, or the shell was not there), so it says nothing
    /// about the work. The unit is not sent back, since a worker cannot fix that, and is held
    /// for a person.
    Inconclusive {
        /// Why it did not run, in a line.
        reason: String,
    },
}

/// A glob as a split wrote it: a trailing `/` names a directory and everything under it.
fn glob(pattern: &str) -> String {
    if pattern.ends_with('/') {
        format!("{pattern}**")
    } else {
        pattern.to_owned()
    }
}

/// The paths in `changed` that no glob of `files` covers.
#[must_use]
pub fn outside_scope(changed: &[PathBuf], files: &[String]) -> Vec<PathBuf> {
    let globs: Vec<String> = files.iter().map(|pattern| glob(pattern)).collect();
    changed
        .iter()
        .filter(|path| !globs.iter().any(|pattern| matches(pattern, path)))
        .cloned()
        .collect()
}

/// The scope verifier: with no `files` there is no limit to check.
#[must_use]
pub fn scope_verdict(changed: &[PathBuf], files: &[String]) -> Verdict {
    if files.is_empty() {
        return Verdict::Green;
    }
    let outside = outside_scope(changed, files);
    if outside.is_empty() {
        return Verdict::Green;
    }
    let list: Vec<String> = outside
        .iter()
        .map(|path| path.display().to_string())
        .collect();
    Verdict::Red {
        reason: format!(
            "the unit changed {} outside its scope",
            if outside.len() == 1 {
                "a file"
            } else {
                "files"
            }
        ),
        evidence: format!("changed outside {}: {}", files.join(", "), list.join(", ")),
    }
}

/// The lane verifier: a changed path in a closed lane blocks the unit.
#[must_use]
pub fn lane_verdict(changed: &[PathBuf], lanes: &Lanes, workspace: &Path) -> Verdict {
    lanes
        .closed_path(changed.iter().map(PathBuf::as_path), workspace)
        .map_or(Verdict::Green, |path| Verdict::Blocked {
            reason: format!("{} is in a closed lane", path.display()),
        })
}

/// The command verifier: what a check's evidence says against what it had to show.
#[must_use]
pub fn check_verdict(check: &Check, evidence: &Evidence) -> Verdict {
    if evidence.ok {
        return Verdict::Green;
    }
    if let Some(why) = evidence.why_not_run() {
        return Verdict::Inconclusive {
            reason: format!("the check could not run: {why}"),
        };
    }
    let reason = evidence.exit.map_or_else(
        || {
            format!(
                "`{}` did not run to an exit code, and it had to show {}",
                check.command,
                check.expect.describe()
            )
        },
        |code| {
            format!(
                "`{}` exited {code}, and it had to show {}",
                check.command,
                check.expect.describe()
            )
        },
    );
    Verdict::Red {
        reason,
        evidence: evidence.tail.clone(),
    }
}

/// `command` run with `env` set: the pairs are exported first, quoted, so a value cannot break
/// out of its assignment.
///
/// # Errors
///
/// Says which variable name is not one a shell takes.
pub fn with_env(command: &str, env: &BTreeMap<String, String>) -> Result<String, String> {
    if env.is_empty() {
        return Ok(command.to_owned());
    }
    let mut out = String::new();
    for (name, value) in env {
        let valid = name
            .chars()
            .next()
            .is_some_and(|c| c.is_ascii_alphabetic() || c == '_')
            && name.chars().all(|c| c.is_ascii_alphanumeric() || c == '_');
        if !valid {
            return Err(format!("`{name}` is not an environment variable name"));
        }
        let _ = write!(out, "export {name}={}; ", quote(value));
    }
    out.push_str(command);
    Ok(out)
}

/// `value` as one shell word.
fn quote(value: &str) -> String {
    format!("'{}'", value.replace('\'', "'\\''"))
}

/// What a returned unit is told, in the article's five parts.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Return<'a> {
    /// The unit.
    pub unit: &'a Unit,
    /// The attempt about to start, from 2.
    pub attempt: u8,
    /// How many attempts the unit may have.
    pub max: u8,
    /// What failed.
    pub reason: &'a str,
    /// What showed it.
    pub evidence: &'a str,
}

impl Return<'_> {
    /// The note the worker reads: unit, verdict, reason, evidence and scope. The scope line
    /// matters most: without it a returned unit grows, and a one-slice correction becomes a
    /// four-file diff nobody reviewed.
    #[must_use]
    pub fn note(&self) -> String {
        let mut note = format!(
            "RETURNED  unit {} · attempt {} of {}\nVERDICT   red\nREASON    {}\n",
            self.unit.id, self.attempt, self.max, self.reason
        );
        if self.evidence.trim().is_empty() {
            note.push_str("EVIDENCE  (none: the check showed nothing)\n");
        } else {
            note.push_str("EVIDENCE\n");
            for line in self.evidence.trim_end().lines() {
                let _ = writeln!(note, "  {line}");
            }
        }
        let _ = write!(note, "SCOPE     {}", self.scope());
        note
    }

    /// What the worker may touch while it corrects.
    fn scope(&self) -> String {
        let mut scope = if self.unit.files.is_empty() {
            "fix this unit only; do not touch anything else".to_owned()
        } else {
            format!(
                "fix this unit only: {}; do not touch other units",
                self.unit.files.join(", ")
            )
        };
        if !self.unit.scope.is_empty() {
            let _ = write!(scope, " ({})", self.unit.scope);
        }
        scope
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::goal::Expect;

    fn paths(list: &[&str]) -> Vec<PathBuf> {
        list.iter().map(PathBuf::from).collect()
    }

    fn files(list: &[&str]) -> Vec<String> {
        list.iter().map(|path| (*path).to_owned()).collect()
    }

    #[test]
    fn scope_passes_files_inside_the_globs_and_names_the_ones_outside() {
        let allowed = files(&["src/utils/**", "tests/utils/"]);
        assert_eq!(
            scope_verdict(
                &paths(&["src/utils/a.rs", "src/utils/deep/b.rs", "tests/utils/t.rs"]),
                &allowed
            ),
            Verdict::Green
        );
        let Verdict::Red { reason, evidence } = scope_verdict(
            &paths(&["src/utils/a.rs", "src/api/x.rs", "Cargo.toml"]),
            &allowed,
        ) else {
            panic!("outside the scope");
        };
        assert!(reason.contains("files outside its scope"), "{reason}");
        assert!(
            evidence.contains("src/api/x.rs") && evidence.contains("Cargo.toml"),
            "{evidence}"
        );
        assert!(!evidence.contains("src/utils/a.rs,"), "{evidence}");
    }

    #[test]
    fn a_unit_with_no_files_has_no_scope_to_break() {
        assert_eq!(scope_verdict(&paths(&["anything"]), &[]), Verdict::Green);
        assert_eq!(scope_verdict(&[], &files(&["src/**"])), Verdict::Green);
    }

    #[test]
    fn a_closed_lane_blocks_instead_of_returning() {
        let lanes = Lanes::new(Vec::new(), files(&["**/migrations/**"]), Vec::new());
        let ws = Path::new("/ws");
        assert_eq!(
            lane_verdict(&paths(&["src/a.rs"]), &lanes, ws),
            Verdict::Green
        );
        assert!(matches!(
            lane_verdict(&paths(&["src/a.rs", "db/migrations/1.sql"]), &lanes, ws),
            Verdict::Blocked { reason } if reason.contains("db/migrations/1.sql")
        ));
        assert_eq!(
            lane_verdict(&paths(&["db/migrations/1.sql"]), &Lanes::default(), ws),
            Verdict::Green
        );
    }

    #[test]
    fn a_check_is_green_only_when_its_evidence_is() {
        let check = Check {
            command: "just test".to_owned(),
            expect: Expect::ExitZero,
            timeout: 60,
        };
        let evidence = |ok, exit, tail: &str| Evidence {
            at: 0,
            round: 0,
            ok,
            exit,
            tail: tail.to_owned(),
        };
        assert_eq!(
            check_verdict(&check, &evidence(true, Some(0), "")),
            Verdict::Green
        );
        let Verdict::Red {
            reason,
            evidence: shown,
        } = check_verdict(&check, &evidence(false, Some(1), "expected 302, got 200"))
        else {
            panic!("red");
        };
        assert!(reason.contains("exited 1"), "{reason}");
        assert_eq!(shown, "expected 302, got 200");
        let Verdict::Red { reason, .. } = check_verdict(&check, &evidence(false, None, "")) else {
            panic!("red");
        };
        assert!(reason.contains("did not run to an exit code"), "{reason}");
    }

    #[test]
    fn a_check_that_never_ran_is_inconclusive_not_red() {
        let check = Check {
            command: "just test".to_owned(),
            expect: Expect::ExitZero,
            timeout: 60,
        };
        let never_ran = Evidence {
            at: 0,
            round: 0,
            ok: false,
            exit: None,
            tail: format!(
                "{}`just test` needs approval, which a check cannot ask for; allow it first]",
                crate::goal::COULD_NOT_RUN
            ),
        };
        let Verdict::Inconclusive { reason } = check_verdict(&check, &never_ran) else {
            panic!("inconclusive");
        };
        assert!(
            reason.starts_with("the check could not run: `just test` needs approval"),
            "{reason}"
        );
        assert!(!reason.ends_with(']'), "{reason}");

        // A timeout has no exit code either, but it ran, and a worker can fix a slow test.
        let timed_out = Evidence {
            tail: "[Timed out after 60 s; stopped.]".to_owned(),
            ..never_ran
        };
        assert!(matches!(
            check_verdict(&check, &timed_out),
            Verdict::Red { .. }
        ));
        // Output that merely looks like the marker, from a check that did run, is not it.
        let ran = Evidence {
            exit: Some(1),
            ..never_ran
        };
        assert!(matches!(check_verdict(&check, &ran), Verdict::Red { .. }));
    }

    #[test]
    fn env_is_exported_quoted_before_the_command() {
        let env = BTreeMap::from([("CARGO_TARGET_DIR".to_owned(), "/tmp/it's here".to_owned())]);
        assert_eq!(
            with_env("just test", &env).expect("env"),
            "export CARGO_TARGET_DIR='/tmp/it'\\''s here'; just test"
        );
        assert_eq!(with_env("x", &BTreeMap::new()).expect("none"), "x");
        let bad = BTreeMap::from([("A B".to_owned(), "1".to_owned())]);
        assert!(with_env("x", &bad).expect_err("name").contains("A B"));
    }

    #[test]
    fn a_return_carries_unit_verdict_reason_evidence_and_scope() {
        let mut unit = Unit::single("handlers");
        unit.files = files(&["handlers/**"]);
        let note = Return {
            unit: &unit,
            attempt: 2,
            max: 3,
            reason: "test_auth_redirect failed",
            evidence: "expected 302, got 200\nhandlers/auth.py:88\n",
        }
        .note();
        assert_eq!(
            note,
            "RETURNED  unit handlers · attempt 2 of 3\n\
             VERDICT   red\n\
             REASON    test_auth_redirect failed\n\
             EVIDENCE\n  expected 302, got 200\n  handlers/auth.py:88\n\
             SCOPE     fix this unit only: handlers/**; do not touch other units"
        );
        let bare = Return {
            unit: &Unit::single("x"),
            attempt: 3,
            max: 3,
            reason: "r",
            evidence: "  ",
        }
        .note();
        assert!(bare.contains("EVIDENCE  (none"), "{bare}");
        assert!(
            bare.ends_with("SCOPE     fix this unit only; do not touch anything else"),
            "{bare}"
        );
    }
}
