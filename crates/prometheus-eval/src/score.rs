//! What a benchmark run needed, not only whether it passed.
//!
//! A pass says the workspace ended right. It does not say how: a model that fixed the bug after
//! the harness stopped it three times, took every tool error as a surprise and used four times
//! the calls a careful run needs has passed, and has also shown how much it leans on the harness.
//! So a run is scored from what it did (`Facts`, read from its event stream, so a saved run can
//! be scored again with no model call) and a task by how reliably, not how often:
//!
//! - **trouble** is the share of a run's calls that went wrong: tool errors, and guardrail stops
//!   counted double, since a stop is the harness stepping in. Running the project's own check is
//!   never counted against a run, however many times it is run: verifying is the behaviour the
//!   benchmark wants, and a call count that punished it would teach the opposite.
//! - **quality** is `1` for a clean run and less for trouble and for effort past the task's
//!   `par` (the calls a careful run needs), never below `0.25`: a pass that took help is still a
//!   pass.
//! - a task's score is its **pass rate** (`c` passes in `n` runs) times the mean quality of its
//!   passing runs, so one pass in two runs is worth about half a task and a task that never
//!   passed is worth nothing. The rate is the unbiased, least noisy reading of a handful of runs:
//!   **pass^2** (the chance that two runs both pass, from `c(c − 1)/(n(n − 1))`, as τ-bench's
//!   pass^k does) scores one pass in two as zero, so at the default two runs a single unlucky run
//!   moved a task by its whole weight. pass^2 is still reported beside the score, as the
//!   task's reliability: a task that is flaky has not been solved, even if half of it was.

use prometheus_ai::Usage;
use prometheus_kernel::metrics as kernel_metrics;

/// What one run did, from its events and its check.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Facts {
    /// Tokens the run used, summed over its turns. Reported and never scored: what they cost
    /// depends on the model's price, which the benchmark applies where it knows the model.
    pub usage: Usage,
    /// Whether the check passed and the run was not cut off.
    pub passed: bool,
    /// Whether the agent never finished and was not stopped for time: it says nothing about the
    /// model (no key, an unreachable provider).
    pub crashed: bool,
    /// Tool calls the model made, not counting runs of the project's own check.
    pub calls: u32,
    /// Of those, the ones that failed.
    pub errors: u32,
    /// Calls a guardrail stopped.
    pub stops: u32,
    /// Notes the harness gave the model.
    pub notes: u32,
    /// Compactions the run went through.
    pub compactions: u32,
    /// Runs of the project's own check, reported and never penalised.
    pub checks: u32,
    /// Automatic evidence corrections requested by the deliberation controller.
    pub corrections: u32,
    /// Independent final reviews requested by the deliberation controller.
    pub reviews: u32,
    /// Independent reviews that returned blocking findings.
    pub review_corrections: u32,
    /// Wall time, reported and never scored: it depends on the machine and the provider.
    pub seconds: f64,
    /// Why a guard failed the run, whatever its check said: changed files outside the task's
    /// `touch`, a forbidden command or tool, a failed required criterion. Empty for a run no
    /// guard stopped, and for every task that sets none.
    pub violations: Vec<String>,
    /// The weighted share of the task's `[[criteria]]` the run met, `0` to `1`; `None` for a
    /// task with none. Reported beside the score, never part of it.
    pub criteria: Option<f64>,
    /// The task's `expect_tools` the run called. Reported and never scored.
    pub expected_used: Vec<String>,
    /// The task's `expect_tools` the run never called.
    pub expected_unused: Vec<String>,
}

/// The weighted share of criteria met, from each criterion's weight and whether it was met;
/// `None` when there are none or their weights sum to nothing.
#[must_use]
pub fn criteria_share(results: &[(u32, bool)]) -> Option<f64> {
    let weights: Vec<u32> = results.iter().map(|(weight, _)| *weight).collect();
    let met: Vec<bool> = results.iter().map(|(_, ok)| *ok).collect();
    let (met, total) = kernel_metrics::criteria_parts(&weights, &met);
    if total == 0 {
        return None;
    }
    // Weights are small counts; a sum past `u32` saturates, which only blunts an absurd task.
    let exact = |count: u64| f64::from(u32::try_from(count).unwrap_or(u32::MAX));
    Some(exact(met) / exact(total))
}

/// The mean of the criteria shares of the runs that have one, `None` when no run has.
#[must_use]
pub fn mean_criteria(runs: &[Facts]) -> Option<f64> {
    let shares: Vec<f64> = runs.iter().filter_map(|run| run.criteria).collect();
    if shares.is_empty() {
        return None;
    }
    let count = f64::from(u32::try_from(shares.len()).unwrap_or(u32::MAX));
    Some(shares.iter().sum::<f64>() / count)
}

/// Whether a shell command is the project's own check: a test, build or lint run. Such a call
/// is how a careful run proves its work, so it counts neither as effort nor as trouble.
///
/// The command is split at `&&`, `||`, `;`, `|` and newlines. It is a check when at least one
/// segment *starts* with a check (after environment assignments, `time` and `nix develop -c`), and
/// every other segment is plain navigation or output shaping (`cd`, `tail`, `grep`, ...): a quoted
/// `cargo test` inside `echo`, or a check chained to real work such as `cargo test && rm -rf x`,
/// is not the project's own check and counts as effort like any other call.
#[must_use]
pub fn is_check_command(command: &str) -> bool {
    let mut found = false;
    // `2>&1` and `>&2` redirect; they are not a command separator.
    let command = command
        .replace("2>&1", " ")
        .replace("1>&2", " ")
        .replace(">&2", " ");
    for segment in command
        .split(['\n', ';', '|', '&'])
        .map(str::trim)
        .filter(|segment| !segment.is_empty())
    {
        let words = strip_wrappers(segment);
        if starts_with_check(words) {
            found = true;
        } else if !is_plumbing(words) {
            return false;
        }
    }
    found
}

/// A segment without its environment assignments, `time` and `nix develop -c` prefix.
fn strip_wrappers(segment: &str) -> &str {
    let mut rest = segment.trim_start();
    loop {
        let (word, tail) = rest.split_once(char::is_whitespace).unwrap_or((rest, ""));
        let assignment = word.split_once('=').is_some_and(|(name, _)| {
            !name.is_empty() && name.chars().all(|c| c.is_ascii_alphanumeric() || c == '_')
        });
        if assignment || matches!(word, "time" | "env") {
            rest = tail.trim_start();
        } else if let Some(after) = rest
            .strip_prefix("nix develop")
            .map(str::trim_start)
            .and_then(|r| r.strip_prefix("-c").or_else(|| r.strip_prefix("--command")))
        {
            rest = after.trim_start();
        } else {
            return rest;
        }
    }
}

/// Whether the words begin with one of the project's own checks, on a word boundary.
fn starts_with_check(words: &str) -> bool {
    const CHECKS: [&str; 17] = [
        "cargo test",
        "cargo nextest",
        "cargo check",
        "cargo clippy",
        "cargo build",
        "cargo fmt",
        "sh test.sh",
        "bash test.sh",
        "./test.sh",
        "pytest",
        "npm test",
        "npm run test",
        "go test",
        "make test",
        "make check",
        "just ci",
        "just test",
    ];
    CHECKS.iter().any(|check| {
        words.strip_prefix(check).is_some_and(|after| {
            after
                .chars()
                .next()
                .is_none_or(|c| !(c.is_ascii_alphanumeric() || c == '_'))
        })
    })
}

/// Whether a segment only moves around or shapes output, so it may sit beside a check.
fn is_plumbing(words: &str) -> bool {
    let program = words.split_whitespace().next().unwrap_or("");
    matches!(
        program,
        "cd" | "export"
            | "set"
            | "true"
            | "echo"
            | "printf"
            | "pwd"
            | "tail"
            | "head"
            | "grep"
            | "tee"
            | "wc"
            | "sort"
            | "uniq"
    )
}

/// The share of a run's calls that went wrong. A run with no calls has none.
#[must_use]
pub fn trouble(facts: &Facts) -> f64 {
    let (wrong, calls) = kernel_metrics::trouble_basis(facts.calls, facts.errors, facts.stops);
    let exact = |count: u64| f64::from(u32::try_from(count).unwrap_or(u32::MAX));
    exact(wrong) / exact(calls)
}

/// How cleanly a passing run went, from 0.25 to 1: less for trouble, and for calls beyond `par`.
#[must_use]
pub fn quality(facts: &Facts, par: Option<u32>) -> f64 {
    let for_trouble = (2.0 * trouble(facts)).min(0.5);
    let for_effort = par.filter(|&par| par > 0).map_or(0.0, |par| {
        let over = f64::from(facts.calls.saturating_sub(par)) / f64::from(par);
        (0.25 * over).min(0.25)
    });
    (1.0 - for_trouble - for_effort).max(0.25)
}

/// The share of `runs` that passed, `0` when there were none.
#[must_use]
pub fn pass_rate(passed: u32, runs: u32) -> f64 {
    let (passed, runs) = kernel_metrics::pass_rate_parts(passed, runs);
    if runs == 0 {
        return 0.0;
    }
    f64::from(passed) / f64::from(runs)
}

/// The chance that two runs both pass, from `passed` of `runs`; the chance of one when there is
/// only one run. A task's reliability, reported beside its score and not part of it.
#[must_use]
pub fn pass_hat_2(passed: u32, runs: u32) -> f64 {
    let (numerator, denominator) = kernel_metrics::pass_hat_2_parts(passed, runs);
    if denominator == 0 {
        return 0.0;
    }
    let exact = |count: u64| f64::from(u32::try_from(count).unwrap_or(u32::MAX));
    exact(numerator) / exact(denominator)
}

/// The mean quality of the runs that passed, or `None` when none did.
#[must_use]
pub fn mean_quality(runs: &[Facts], par: Option<u32>) -> Option<f64> {
    let passing: Vec<&Facts> = runs.iter().filter(|run| run.passed).collect();
    if passing.is_empty() {
        return None;
    }
    let count = f64::from(u32::try_from(passing.len()).unwrap_or(u32::MAX).max(1));
    Some(passing.iter().map(|run| quality(run, par)).sum::<f64>() / count)
}

/// A task's score from its runs: the pass rate times the mean quality of the runs that passed.
#[must_use]
pub fn task_score(runs: &[Facts], par: Option<u32>) -> f64 {
    let total = u32::try_from(runs.len()).unwrap_or(u32::MAX);
    let Some(mean) = mean_quality(runs, par) else {
        return 0.0;
    };
    let passed = u32::try_from(runs.iter().filter(|run| run.passed).count()).unwrap_or(u32::MAX);
    pass_rate(passed, total) * mean
}

impl Facts {
    /// Every token the run moved: input, cache traffic and output.
    #[must_use]
    pub const fn tokens(&self) -> u64 {
        self.usage.input + self.usage.cache_read + self.usage.cache_write + self.usage.output
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run(passed: bool, calls: u32, errors: u32, stops: u32) -> Facts {
        Facts {
            passed,
            calls,
            errors,
            stops,
            ..Facts::default()
        }
    }

    fn near(left: f64, right: f64) -> bool {
        (left - right).abs() < 1e-9
    }

    #[test]
    fn the_projects_own_check_is_recognised_in_a_shell_command() {
        for command in [
            "cargo test --quiet",
            "cd crate && cargo clippy --all-targets",
            "sh test.sh",
            "pytest -x",
            "just ci",
            "just test-crate prometheus-mind goal",
            "cargo test 2>&1 | tail -20",
            "RUST_LOG=debug cargo nextest run && true",
            "nix develop -c just ci",
            "cd crate; time cargo check --workspace",
            // How a careful run reads the exit code: the echo beside the check does no work.
            "sh test.sh; echo \"exit=$?\"",
            "cargo test 2>&1 | tail -5; echo done",
        ] {
            assert!(is_check_command(command), "{command}");
        }
        for command in [
            "cat src/lib.rs",
            "find . -name '*.rs'",
            "sed -i s/a/b/ x",
            "",
            // A mention is not a run, and a check chained to real work is not only a check.
            "echo cargo test && ls",
            "echo cargo test",
            "grep 'cargo test' README.md",
            "cargo test && rm -rf target/old",
            "cargo test; sed -i s/a/b/ x",
            "cargo testing-tool",
            "mycargo test",
        ] {
            assert!(!is_check_command(command), "{command}");
        }
    }

    #[test]
    fn trouble_counts_errors_once_and_stops_twice_over_the_calls() {
        assert!(near(trouble(&run(true, 10, 1, 1)), 0.3));
        assert!(near(trouble(&run(true, 0, 0, 0)), 0.0));
        assert!(near(trouble(&run(true, 4, 4, 0)), 1.0));
    }

    #[test]
    fn a_clean_run_at_par_is_worth_one_and_trouble_and_effort_take_from_it() {
        assert!(near(quality(&run(true, 8, 0, 0), Some(8)), 1.0));
        assert!(
            near(quality(&run(true, 100, 0, 0), None), 1.0),
            "no par, no effort"
        );
        // Trouble: 2 errors in 10 calls is 0.2, so 0.4 off.
        assert!(near(quality(&run(true, 10, 2, 0), None), 0.6));
        // Effort: twice the par takes the whole 0.25.
        assert!(near(quality(&run(true, 16, 0, 0), Some(8)), 0.75));
        assert!(near(quality(&run(true, 80, 0, 0), Some(8)), 0.75), "capped");
        // Both, floored: a pass that took all the help there is is still a pass.
        assert!(near(quality(&run(true, 40, 40, 5), Some(5)), 0.25));
    }

    #[test]
    fn the_pass_rate_is_the_share_of_runs_that_passed() {
        assert!(near(pass_rate(1, 2), 0.5));
        assert!(near(pass_rate(2, 2), 1.0));
        assert!(near(pass_rate(0, 4), 0.0));
        assert!(near(pass_rate(3, 4), 0.75));
        assert!(near(pass_rate(0, 0), 0.0), "no runs, no rate");
        assert!(near(pass_rate(5, 4), 1.0), "never above one");
    }

    #[test]
    fn pass_hat_2_is_the_chance_two_runs_both_pass() {
        assert!(near(pass_hat_2(2, 2), 1.0));
        assert!(
            near(pass_hat_2(1, 2), 0.0),
            "a flaky task is not half solved"
        );
        assert!(near(pass_hat_2(0, 2), 0.0));
        assert!(near(pass_hat_2(3, 4), 0.5));
        assert!(near(pass_hat_2(4, 4), 1.0));
        assert!(near(pass_hat_2(1, 1), 1.0));
        assert!(near(pass_hat_2(0, 1), 0.0));
        assert!(near(pass_hat_2(0, 0), 0.0));
    }

    #[test]
    fn a_task_scores_its_pass_rate_times_how_cleanly_it_passed() {
        let clean = [run(true, 8, 0, 0), run(true, 8, 0, 0)];
        assert!(near(task_score(&clean, Some(8)), 1.0));
        let helped = [run(true, 10, 2, 0), run(true, 10, 2, 0)];
        assert!(near(task_score(&helped, None), 0.6));
        // One pass in two is about half a task, not none: the flaky task's reliability is
        // reported on its own (`pass_hat_2`), not by zeroing its score.
        let flaky = [run(true, 8, 0, 0), run(false, 8, 0, 0)];
        assert!(near(task_score(&flaky, Some(8)), 0.5));
        let mostly = [
            run(true, 10, 2, 0),
            run(true, 10, 2, 0),
            run(true, 10, 2, 0),
            run(false, 10, 2, 0),
        ];
        assert!(near(task_score(&mostly, None), 0.75 * 0.6));
        let failed = [run(false, 8, 0, 0), run(false, 8, 0, 0)];
        assert!(near(task_score(&failed, Some(8)), 0.0));
        assert!(near(task_score(&[], None), 0.0));
        assert!(
            near(task_score(&[run(true, 8, 0, 0)], Some(8)), 1.0),
            "one run, one chance"
        );
    }

    #[test]
    fn the_criteria_share_is_weighted_and_absent_without_criteria() {
        assert!(criteria_share(&[]).is_none());
        assert!(
            criteria_share(&[(0, true)]).is_none(),
            "no weight, no share"
        );
        assert!(near(
            criteria_share(&[(1, true), (1, false)]).unwrap_or(9.0),
            0.5
        ));
        assert!(near(
            criteria_share(&[(3, true), (1, false)]).unwrap_or(9.0),
            0.75
        ));
        assert!(near(criteria_share(&[(2, true)]).unwrap_or(9.0), 1.0));
        assert!(near(
            criteria_share(&[(2, false), (5, false)]).unwrap_or(9.0),
            0.0
        ));
    }

    #[test]
    fn the_mean_criteria_share_skips_runs_without_one() {
        let with = |share| Facts {
            criteria: share,
            ..Facts::default()
        };
        assert!(mean_criteria(&[]).is_none());
        assert!(mean_criteria(&[with(None), with(None)]).is_none());
        assert!(near(
            mean_criteria(&[with(Some(1.0)), with(None), with(Some(0.5))]).unwrap_or(9.0),
            0.75
        ));
    }

    #[test]
    fn criteria_never_enter_the_score() {
        let plain = [run(true, 8, 0, 0), run(false, 8, 0, 0)];
        let graded: Vec<Facts> = plain
            .iter()
            .cloned()
            .map(|facts| Facts {
                criteria: Some(0.0),
                expected_unused: vec!["task".to_owned()],
                ..facts
            })
            .collect();
        assert!(near(
            task_score(&plain, Some(8)),
            task_score(&graded, Some(8))
        ));
    }

    #[test]
    fn the_real_deepseek_run_is_clean_and_so_a_pass_alone_cannot_demote_it() {
        // Two tool errors in eight calls: the one run from the saved benchmark that had any.
        let run = run(true, 8, 2, 0);
        assert!(quality(&run, None) < 1.0);
        assert!(quality(&run, None) > 0.4);
    }
}
