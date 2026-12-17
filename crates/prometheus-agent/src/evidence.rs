//! Evidence about the final change set, supplied by hooks rather than inferred from prose.
//!
//! The agent owns these types so a reviewer can feed the acceptance controller without making the
//! agent depend on the review crate. [`Verification`] is deliberately about freshness: a passing
//! check remains valid until another agent-attributed change, while an unrelated command proves
//! nothing either way.

/// Whether a recorded path is generated build output rather than work requiring its own new check.
/// This is deliberately limited to output directories: a tracked `Cargo.lock` is still a change.
#[must_use]
pub fn is_generated_output(path: &str) -> bool {
    let file = path.rsplit('/').next().unwrap_or(path);
    if file.starts_with(".ci-") {
        return true;
    }
    path.split('/').enumerate().any(|(index, part)| {
        matches!(
            part,
            "target"
                | "node_modules"
                | "__pycache__"
                | ".pytest_cache"
                | ".mypy_cache"
                | ".ruff_cache"
                | ".tox"
                | ".nox"
                | ".gradle"
                | ".next"
                | ".turbo"
                | ".cache"
        ) || (index > 0 && matches!(part, "build" | "dist" | "coverage"))
    })
}

/// The meaningful files in an evidence or change list, with generated output removed.
#[must_use]
pub fn meaningful_changes(paths: Vec<String>) -> Vec<String> {
    paths
        .into_iter()
        .filter(|path| !is_generated_output(path))
        .collect()
}

/// What the harness observed after the last agent-attributed change.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ChangeEvidence {
    /// The last changing action's sequence number, or zero when nothing changed.
    pub revision: u64,
    /// Files the agent changed, workspace-relative and deduplicated.
    pub changed: Vec<String>,
    /// Existing files changed by a tool without the file having been read or written first.
    pub unread: Vec<String>,
    /// Files outside the intent declared by their change set.
    pub undeclared: Vec<String>,
    /// Files changed outside the agent, kept separate from its own work.
    pub external: Vec<String>,
    /// What checked the final revision.
    pub verification: Verification,
    /// Whether this came from workspace scans rather than tool-name and argument heuristics.
    pub exact: bool,
}

impl ChangeEvidence {
    /// Whether the agent changed anything.
    #[must_use]
    pub const fn has_changes(&self) -> bool {
        !self.changed.is_empty()
    }

    /// Whether these changes are worth an independent code review. Answer documents and other
    /// prose artifacts use deterministic checks without spending a second model call.
    #[must_use]
    pub fn review_worthy(&self) -> bool {
        self.changed.iter().any(|path| {
            let lower = path.to_ascii_lowercase();
            if lower.starts_with('(') {
                // Unknown shell/script changes from the heuristic fallback are code-shaped work,
                // not a prose answer artifact.
                return true;
            }
            let extension = lower.rsplit('.').next().unwrap_or(&lower);
            matches!(
                extension,
                "rs" | "sh"
                    | "bash"
                    | "zsh"
                    | "fish"
                    | "py"
                    | "js"
                    | "jsx"
                    | "ts"
                    | "tsx"
                    | "luau"
                    | "go"
                    | "c"
                    | "cc"
                    | "cpp"
                    | "h"
                    | "hpp"
                    | "java"
                    | "kt"
                    | "swift"
                    | "rb"
                    | "php"
                    | "cs"
                    | "fs"
                    | "scala"
                    | "sql"
                    | "toml"
                    | "json"
                    | "yaml"
                    | "yml"
                    | "nix"
                    | "tf"
                    | "lock"
                    | "lua"
                    | "html"
                    | "css"
                    | "dart"
                    | "ex"
                    | "exs"
                    | "hs"
                    | "zig"
                    | "proto"
            ) || [
                "makefile",
                "dockerfile",
                "justfile",
                "cmakelists.txt",
                ".bashrc",
                ".zshrc",
                ".envrc",
                ".env",
                ".vimrc",
            ]
            .iter()
            .any(|name| lower.rsplit('/').next() == Some(*name))
        })
    }

    /// A short correction for a final revision that has no passing check, if this evidence can
    /// support one. External changes and process nits never produce a correction.
    #[must_use]
    pub fn acceptance_correction(&self) -> Option<String> {
        if !self.has_changes() || !self.review_worthy() {
            return None;
        }
        match &self.verification {
            Verification::NoCheckSinceChange => Some(format!(
                "The final change revision ({}) has no subsequent check in the harness's records. \
                 Run the project's appropriate check for this work before finishing, then report \
                 its actual result. Changed: {}.",
                self.revision,
                self.changed.join(", ")
            )),
            Verification::OnlyUnrelatedCommand { command } => Some(format!(
                "The only command recorded after the final change revision was `{command}`, which \
                 is not a test, build, lint or other verification command. Run an appropriate \
                 check of the final work before finishing. Changed: {}.",
                self.changed.join(", ")
            )),
            Verification::CheckFailed { command, result } => Some(format!(
                "The final change revision was checked by `{command}`, but that check failed: \
                 {result}. Diagnose and fix the failure, then run it again. If it is demonstrably \
                 unrelated to this work, also run a targeted check of this work and report both \
                 results before finishing."
            )),
            Verification::Pending { command } => Some(format!(
                "The final change revision has a check still running in the background: \
                 `{command}`. Wait for it to finish and inspect its result before finishing; a \
                 backgrounded command is not proof yet."
            )),
            Verification::Passed { .. }
            | Verification::NoChanges
            | Verification::Inconclusive { .. } => None,
        }
    }
}

/// What checked the final change revision.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub enum Verification {
    /// No agent-attributed changes exist.
    #[default]
    NoChanges,
    /// No command ran after the final change.
    NoCheckSinceChange,
    /// Commands ran, but none was recognizable as verification.
    OnlyUnrelatedCommand {
        /// The latest such command.
        command: String,
    },
    /// A recognized check ran after the final change and failed.
    CheckFailed {
        /// The check command.
        command: String,
        /// Its recorded result, bounded by the recorder.
        result: String,
    },
    /// A recognized check ran after the final change and passed.
    Passed {
        /// The check command.
        command: String,
    },
    /// A recognized check is still running, so it proves nothing yet.
    Pending {
        /// The backgrounded check command.
        command: String,
    },
    /// Evidence collection stopped, so neither acceptance nor rejection is justified.
    Inconclusive {
        /// Why collection stopped.
        reason: String,
    },
}

/// Whether `command` is a completed verification command.
///
/// Tests, builds, linters, type checkers, CI recipes, shell `test`, and quiet assertions qualify.
/// Program names and subcommands decide, never an arbitrary word in an argument.
#[must_use]
pub fn is_verification_command(command: &str) -> bool {
    command_words(command).iter().any(|words| {
        if words.len() >= 3 && matches!(words[0].as_str(), "sh" | "bash") && words[1] == "-c" {
            return is_verification_command(&words[2]);
        }
        let mut words = words.as_slice();
        while let Some((first, rest)) = words.split_first() {
            match first.as_str() {
                "env" => {
                    words = rest;
                    while words
                        .first()
                        .is_some_and(|word| word.starts_with('-') || word.contains('='))
                    {
                        words = &words[1..];
                    }
                }
                "command" | "time" => words = rest,
                "timeout" | "nice" => {
                    let timeout = first == "timeout";
                    words = rest;
                    while words.first().is_some_and(|word| word.starts_with('-')) {
                        let takes_value = matches!(words[0].as_str(), "-n" | "--adjustment");
                        words = words
                            .get(if takes_value { 2 } else { 1 }..)
                            .unwrap_or_default();
                    }
                    if timeout && !words.is_empty() {
                        words = &words[1..];
                    }
                }
                _ => break,
            }
        }
        let Some(program) = words.first().map(String::as_str) else {
            return false;
        };
        let arguments = &words[1..];
        if matches!(program, "python" | "python3") {
            return arguments.first().is_some_and(|arg| arg == "-m")
                && arguments.get(1).is_some_and(|module| {
                    matches!(module.as_str(), "pytest" | "unittest" | "mypy")
                });
        }
        match program {
            "test" | "[" | "make" | "mvn" | "gradle" | "ctest" | "tox" | "nox" | "pytest"
            | "tsc" | "ruff" | "mypy" | "eslint" | "jest" | "vitest" | "nix" | "dotnet"
            | "bazel" | "ninja" | "cmake" => true,
            "grep" => arguments
                .iter()
                .any(|arg| arg.starts_with('-') && arg.chars().skip(1).any(|flag| flag == 'q')),
            "cargo" => has_argument(
                arguments,
                &["test", "nextest", "check", "clippy", "build", "fmt", "doc"],
            ),
            "npm" | "pnpm" | "yarn" => {
                has_argument(arguments, &["test", "lint", "check", "build"])
                    || (arguments.first().is_some_and(|word| word == "run")
                        && arguments.get(1).is_some_and(|word| {
                            matches!(word.as_str(), "test" | "lint" | "check" | "build")
                        }))
            }
            "go" => has_argument(arguments, &["test", "vet", "build"]),
            "just" => has_argument(
                arguments,
                &[
                    "test",
                    "check",
                    "lint",
                    "ci",
                    "validate",
                    "build",
                    "fmt",
                    "clippy",
                    "nextest",
                    "bench-validate",
                ],
            ),
            "job" => arguments.first().is_some_and(|arg| arg == "wait"),
            "sh" | "bash" => arguments.iter().any(|word| is_check_script(word)),
            _ => is_check_script(program),
        }
    })
}

/// Whether a result only started a background check rather than proving an outcome.
#[must_use]
pub fn verification_pending(is_error: bool, content: &str) -> bool {
    !is_error
        && [
            "runs in the background as job",
            "moved to the background",
            "monitoring job",
            "started job",
        ]
        .iter()
        .any(|marker| content.to_ascii_lowercase().contains(marker))
}

/// Whether a shell command may change files. The fallback work tracker uses this only when exact
/// recorder evidence is unavailable; common read-only commands must not make work unverified.
#[must_use]
pub fn command_may_write(command: &str) -> bool {
    if command.contains('>') {
        return true;
    }
    command_words(command).iter().any(|words| {
        let Some(program) = words.first().map(String::as_str) else {
            return false;
        };
        match program {
            "ls" | "cat" | "grep" | "rg" | "find" | "pwd" | "echo" | "printf" | "test" | "["
            | "head" | "tail" | "wc" | "diff" | "sort" | "uniq" | "which" | "env" | "awk"
            | "read" => false,
            "sed" => words
                .iter()
                .any(|word| word == "-i" || word.starts_with("-i")),
            "git" => !matches!(
                words.get(1).map(String::as_str),
                Some(
                    "status"
                        | "diff"
                        | "log"
                        | "show"
                        | "rev-parse"
                        | "ls-files"
                        | "blame"
                        | "branch"
                        | "remote"
                        | "describe"
                        | "shortlog"
                )
            ),
            _ => true,
        }
    })
}

fn has_argument(arguments: &[String], wanted: &[&str]) -> bool {
    arguments
        .iter()
        .any(|argument| wanted.contains(&argument.as_str()))
}

fn is_check_script(word: &str) -> bool {
    let lower = word.to_ascii_lowercase();
    [
        "test.sh",
        "check.sh",
        "verify.sh",
        "ci.sh",
        "lint.sh",
        "build.sh",
        "run_tests.sh",
        "run-tests.sh",
    ]
    .iter()
    .any(|name| lower.ends_with(name))
}

/// Split command lines into commands and words, honoring single and double quotes. Shell control
/// operators outside quotes become command boundaries; redirection is left to `command_may_write`.
fn command_words(command: &str) -> Vec<Vec<String>> {
    let mut commands = Vec::new();
    let mut words = Vec::new();
    let mut word = String::new();
    let mut quote = None;
    let mut escaped = false;
    let mut finish = |words: &mut Vec<String>, word: &mut String| {
        if !word.is_empty() {
            words.push(std::mem::take(word));
        }
        if !words.is_empty() {
            commands.push(std::mem::take(words));
        }
    };
    for character in command.chars() {
        if escaped {
            word.push(character);
            escaped = false;
            continue;
        }
        if character == '\\' && quote != Some('\'') {
            escaped = true;
            continue;
        }
        if let Some(active) = quote {
            if character == active {
                quote = None;
            } else {
                word.push(character);
            }
            continue;
        }
        match character {
            '\'' | '"' => quote = Some(character),
            '&' | '|' | ';' | '\n' => finish(&mut words, &mut word),
            c if c.is_whitespace() => {
                if !word.is_empty() {
                    words.push(std::mem::take(&mut word));
                }
            }
            _ => word.push(character),
        }
    }
    finish(&mut words, &mut word);
    commands
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_a_failing_or_missing_check_reopens_work() {
        let mut evidence = ChangeEvidence {
            revision: 4,
            changed: vec!["src/lib.rs".to_owned()],
            verification: Verification::NoCheckSinceChange,
            exact: true,
            ..ChangeEvidence::default()
        };
        assert!(evidence.acceptance_correction().is_some());
        evidence.verification = Verification::OnlyUnrelatedCommand {
            command: "git status".to_owned(),
        };
        assert!(evidence.acceptance_correction().is_some());
        evidence.verification = Verification::CheckFailed {
            command: "cargo test".to_owned(),
            result: "exit 1".to_owned(),
        };
        assert!(evidence.acceptance_correction().is_some());
        evidence.verification = Verification::Passed {
            command: "cargo test".to_owned(),
        };
        assert!(evidence.acceptance_correction().is_none());
        evidence.verification = Verification::Inconclusive {
            reason: "scan stopped".to_owned(),
        };
        assert!(evidence.acceptance_correction().is_none());
    }

    #[test]
    fn external_changes_alone_do_not_reopen_work() {
        let evidence = ChangeEvidence {
            external: vec!["src/lib.rs".to_owned()],
            verification: Verification::NoCheckSinceChange,
            exact: true,
            ..ChangeEvidence::default()
        };
        assert!(evidence.acceptance_correction().is_none());
    }

    #[test]
    fn prose_answers_are_not_forced_through_code_verification() {
        let evidence = ChangeEvidence {
            revision: 1,
            changed: vec!["ANSWER.md".to_owned()],
            verification: Verification::NoCheckSinceChange,
            exact: true,
            ..ChangeEvidence::default()
        };
        assert_eq!(evidence.acceptance_correction(), None);
    }

    #[test]
    fn command_classification_does_not_confuse_status_with_a_check() {
        assert!(is_verification_command("cargo nextest run --workspace"));
        assert!(is_verification_command("just ci"));
        assert!(is_verification_command("./run_tests.sh"));
        assert!(is_verification_command("./ci.sh"));
        assert!(is_verification_command("test -f ANSWER.md"));
        assert!(is_verification_command("grep -Fqx 'line 4' ANSWER.md"));
        assert!(is_verification_command("python -m pytest"));
        assert!(is_verification_command("env CI=1 cargo test"));
        assert!(is_verification_command("nice -n 5 just ci"));
        assert!(is_verification_command("bash -c \"just ci\""));
        assert!(is_verification_command("job wait 3"));
        assert!(!is_verification_command("git status"));
        assert!(!is_verification_command("grep test src/lib.rs"));
        assert!(!is_verification_command("echo check"));
        assert!(!is_verification_command("cargo add serde"));
        assert!(!is_verification_command("git commit -m \"test\""));
        assert!(!command_may_write("git status"));
        assert!(!command_may_write("ls -la"));
        assert!(!command_may_write("cat src/lib.rs"));
        assert!(command_may_write("sed -i s/a/b/ src/lib.rs"));
        assert!(command_may_write("echo change > src/lib.rs"));
        assert!(verification_pending(
            false,
            "runs in the background as job 3"
        ));
        assert!(verification_pending(
            false,
            "Started job 3. Its output goes to a file."
        ));
        assert!(!verification_pending(
            true,
            "runs in the background as job 3"
        ));
    }
}
