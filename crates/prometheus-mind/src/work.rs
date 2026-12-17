//! What the run did to the workspace: which files changed, and whether a check ran since.

use std::collections::BTreeSet;

use prometheus_agent::Finished;
use prometheus_agent::evidence::{
    ChangeEvidence, Verification, command_may_write, is_generated_output, is_verification_command,
    verification_pending,
};
use serde_json::Value;

/// Tools that change files by path.
const EDIT_TOOLS: &[&str] = &["edit", "write"];

/// What a finished call amounted to.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Effect {
    /// A file was changed through `edit` or `write`.
    Edit(String),
    /// A check ran; whether it passed.
    Check(bool),
    /// Another shell command ran.
    Command,
    /// A read-only call.
    Read,
    /// The call failed or did not run.
    Nothing,
}

/// Edits and checks so far.
#[derive(Debug, Default)]
pub struct Work {
    /// Successful edits in the session; a call repeated at the same generation saw the same files.
    pub generation: u64,
    /// Files changed since the last check that passed, in the order first changed.
    pub unverified: Vec<String>,
    /// A shell, script or subagent changed files whose paths this heuristic layer cannot see.
    pub untracked_unverified: bool,
    /// Any unrecorded shell change, retained after a check so review knows paths are missing.
    pub untracked_change: bool,
    /// Files changed in this run.
    pub run_files: BTreeSet<String>,
    /// Read-only calls since the last change, in this run.
    pub reads_since_change: u32,
    /// Whether the last check passed, if one ran.
    pub last_check: Option<bool>,
    /// The command that produced `last_check`, for evidence rather than a generic claim.
    pub last_check_command: Option<String>,
    /// The edit generation at which `last_check` ran.
    pub last_check_generation: Option<u64>,
    /// Whether the latest recognized check is still running in the background.
    pub pending_check: bool,
}

impl Work {
    /// Starts counting a new run. What is unverified stays so.
    pub fn new_run(&mut self) {
        self.run_files.clear();
        self.untracked_change = false;
        self.reads_since_change = 0;
    }

    /// Records a finished call.
    pub fn record(&mut self, finished: &Finished<'_>) -> Effect {
        let call = finished.call;
        if !finished.ran {
            return Effect::Nothing;
        }
        let ok = !finished.outcome.is_error;
        if EDIT_TOOLS.contains(&call.name.as_str()) {
            let Some(path) = call.input.get("path").and_then(Value::as_str) else {
                return Effect::Nothing;
            };
            if !ok {
                return Effect::Nothing;
            }
            self.generation += 1;
            self.reads_since_change = 0;
            if !self.unverified.iter().any(|known| known == path) {
                self.unverified.push(path.to_owned());
            }
            self.run_files.insert(path.to_owned());
            return Effect::Edit(path.to_owned());
        }
        if call.name == "bash" {
            let command = call
                .input
                .get("command")
                .and_then(Value::as_str)
                .unwrap_or("");
            if is_check(command) {
                let pending = verification_pending(!ok, &finished.outcome.content);
                self.pending_check = pending;
                self.last_check = (!pending).then_some(ok);
                self.last_check_command = Some(command.to_owned());
                self.last_check_generation = Some(self.generation);
                if ok && !pending {
                    self.unverified.clear();
                    self.untracked_unverified = false;
                }
                return Effect::Check(ok && !pending);
            }
            if ok && shell_writes_work(command) {
                self.generation += 1;
                self.untracked_unverified = true;
                self.untracked_change = true;
            }
            return Effect::Command;
        }
        if finished.changes_files {
            // A script, a subagent or a code run that wrote files moves the world on as an edit
            // does: the same test run after it is a new run, not a repeat.
            if ok {
                self.generation += 1;
                self.untracked_unverified = true;
                self.untracked_change = true;
            }
            return Effect::Command;
        }
        self.reads_since_change += 1;
        Effect::Read
    }
    /// The final revision as this heuristic layer can prove it. Exact recorder evidence is
    /// preferred whenever it exists; unknown shell paths are marked rather than omitted.
    #[must_use]
    pub fn evidence(&self) -> ChangeEvidence {
        let mut changed: Vec<String> = self
            .run_files
            .iter()
            .filter(|path| !is_generated_output(path))
            .cloned()
            .collect();
        if self.untracked_change {
            changed.push(
                "(additional shell/script paths not recorded by the heuristic tracker)".to_owned(),
            );
        }
        let verification = if changed.is_empty() {
            Verification::NoChanges
        } else if self.pending_check && self.last_check_generation == Some(self.generation) {
            Verification::Pending {
                command: self.last_check_command.clone().unwrap_or_default(),
            }
        } else if self.last_check_generation == Some(self.generation) {
            match (self.last_check, self.last_check_command.clone()) {
                (Some(true), Some(command)) => Verification::Passed { command },
                (Some(false), Some(command)) => Verification::CheckFailed {
                    command,
                    result: "the recognized check failed".to_owned(),
                },
                _ => Verification::NoCheckSinceChange,
            }
        } else {
            Verification::NoCheckSinceChange
        };
        ChangeEvidence {
            revision: self.generation,
            changed,
            unread: Vec::new(),
            undeclared: Vec::new(),
            external: Vec::new(),
            verification,
            exact: false,
        }
    }
}

/// Whether `command` looks like a check: a test run, a build, a linter.
pub fn is_check(command: &str) -> bool {
    is_verification_command(command)
}

/// Whether a finished call moved the session's files on, so that the generation went up: the one
/// answer `Work::record` and the loop guard both go by. A shell command that is a check
/// (a test run, a build) is not counted, though it may write build output: running the same
/// check again after nothing else changed is a repeat.
#[must_use]
pub fn moves_files_on(finished: &Finished<'_>) -> bool {
    if finished.outcome.is_error || !finished.ran {
        return false;
    }
    let call = finished.call;
    if EDIT_TOOLS.contains(&call.name.as_str()) {
        return call.input.get("path").and_then(Value::as_str).is_some();
    }
    if call.name == "bash" {
        let command = call
            .input
            .get("command")
            .and_then(Value::as_str)
            .unwrap_or("");
        return shell_writes_work(command);
    }
    finished.changes_files
}

/// Whether a shell command contains a write construct or a known mutating program. Bash's
/// `changes_files` flag is conservative, so build and search output cannot advance work by itself.
fn shell_writes_work(command: &str) -> bool {
    const WRITERS: &[&str] = &[
        "sed -i",
        "tee ",
        "mv ",
        "cp ",
        "rm ",
        "mkdir ",
        "touch ",
        "ln ",
        "chmod ",
        "chown ",
        "truncate ",
        "dd ",
        "patch ",
        "applypatch",
        "install ",
        "git checkout",
        "git restore",
        "git reset",
        "git apply",
        "git merge",
        "git rebase",
        "git commit",
        "git cherry-pick",
        "git stash",
        "cargo add",
        "cargo remove",
        "npm install",
        "pnpm install",
        "yarn add",
        "pip install",
    ];
    if is_check(command) || !command_may_write(command) {
        return false;
    }
    command.contains('>') || WRITERS.iter().any(|writer| command.contains(writer))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn checks_are_told_from_other_commands() {
        for check in [
            "cargo test -p x",
            "npm run lint",
            "pytest -q tests/",
            "go vet ./...",
            "./run_tests.sh",
            "make",
        ] {
            assert!(is_check(check), "{check}");
        }
        for other in ["ls -la", "git status", "cat latest.log", "rg foo"] {
            assert!(!is_check(other), "{other}");
        }
    }

    #[test]
    fn fallback_evidence_follows_the_edit_generation() {
        fn call(name: &str, command: &str) -> prometheus_ai::ToolCall {
            prometheus_ai::ToolCall {
                id: command.to_owned(),
                name: name.to_owned(),
                input: serde_json::json!({"path": "a.rs", "command": command}),
                input_error: None,
            }
        }
        fn record(work: &mut Work, name: &str, command: &str, changes: bool, error: bool) {
            let call = call(name, command);
            work.record(&prometheus_agent::Finished {
                call: &call,
                summary: command,
                ran: true,
                changes_files: changes,
                outcome: &if error {
                    prometheus_agent::Outcome::error("failed")
                } else {
                    prometheus_agent::Outcome::ok("ok")
                },
            });
        }

        let mut work = Work::default();
        record(&mut work, "edit", "edit a.rs", true, false);
        record(&mut work, "bash", "cargo test", false, false);
        assert!(matches!(
            work.evidence().verification,
            Verification::Passed { .. }
        ));
        let generation = work.generation;
        record(&mut work, "bash", "git status", true, false);
        assert_eq!(work.generation, generation);
        assert!(matches!(
            work.evidence().verification,
            Verification::Passed { .. }
        ));
        record(&mut work, "edit", "edit a.rs again", true, false);
        assert_eq!(
            work.evidence().verification,
            Verification::NoCheckSinceChange
        );

        let mut shell = Work::default();
        record(&mut shell, "bash", "sed -i s/a/b/ a.rs", true, false);
        let evidence = shell.evidence();
        assert!(evidence.changed[0].contains("not recorded"));
        assert_eq!(evidence.verification, Verification::NoCheckSinceChange);
        record(&mut shell, "bash", "cargo test", false, false);
        assert!(matches!(
            shell.evidence().verification,
            Verification::Passed { .. }
        ));

        let call = call("bash", "cargo test");
        shell.record(&prometheus_agent::Finished {
            call: &call,
            summary: "cargo test",
            ran: true,
            changes_files: true,
            outcome: &prometheus_agent::Outcome::ok("runs in the background as job 3"),
        });
        assert_eq!(
            shell.evidence().verification,
            Verification::Pending {
                command: "cargo test".to_owned()
            }
        );
    }

    #[test]
    fn reported_build_artifacts_do_not_advance_the_fallback_generation() {
        assert!(!shell_writes_work("git status"));
        assert!(!shell_writes_work("ls -la"));
        assert!(shell_writes_work("sed -i s/a/b/ src/lib.rs"));
        assert!(shell_writes_work("echo change > src/lib.rs"));
        assert!(!shell_writes_work("cargo test"));

        let call = prometheus_ai::ToolCall {
            id: "test".to_owned(),
            name: "bash".to_owned(),
            input: serde_json::json!({"command": "cargo test"}),
            input_error: None,
        };
        let finished = prometheus_agent::Finished {
            call: &call,
            summary: "cargo test",
            ran: true,
            changes_files: true,
            outcome: &prometheus_agent::Outcome::ok("built target/debug/deps/lib.rlib"),
        };
        assert!(!moves_files_on(&finished));
    }
}
