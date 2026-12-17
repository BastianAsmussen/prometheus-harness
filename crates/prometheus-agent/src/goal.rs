//! The types of a goal that loops until a check proves it, as the mind keeps it.

use std::time::Duration;

use serde::{Deserialize, Serialize};

/// How many rounds a goal runs before the harness stops it.
pub const DEFAULT_MAX_ROUNDS: u32 = 50;
/// How many rounds in a row may prove nothing new before the harness pauses the goal.
pub const DEFAULT_MAX_STALLS: u32 = 3;
/// How long the goal's check may run, in seconds.
pub const DEFAULT_TIMEOUT: u64 = 120;

/// How the harness decides whether a goal is met: a command it runs itself, and what its
/// result must show.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Check {
    /// The command, run through the shell as `bash` runs it.
    pub command: String,
    /// What its result must show.
    #[serde(default)]
    pub expect: Expect,
    /// How long it may run, in seconds.
    #[serde(default = "default_timeout")]
    pub timeout: u64,
}

const fn default_timeout() -> u64 {
    DEFAULT_TIMEOUT
}

/// What a check's result must show for the goal to be met.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", content = "value", rename_all = "snake_case")]
pub enum Expect {
    /// It exited with code 0.
    #[default]
    ExitZero,
    /// It exited with this code.
    ExitCode(u8),
    /// Its output contains this text.
    Contains(String),
    /// Its output does not contain this text.
    NotContains(String),
}

impl Expect {
    /// Whether a check's result shows what this expectation asks: `exit` and `output` are the
    /// check's. A check that could not run, or timed out, never satisfies any expectation but
    /// [`Expect::ExitCode`] for the code a timeout uses: it is not a pass.
    #[must_use]
    pub fn met(&self, exit: Option<i32>, output: &str) -> bool {
        match self {
            Self::ExitZero => exit == Some(0),
            Self::ExitCode(code) => exit == Some(i32::from(*code)),
            Self::Contains(text) => exit.is_some() && output.contains(text),
            Self::NotContains(text) => exit.is_some() && !output.contains(text),
        }
    }

    /// The expectation in the words of `--expect`, such as `exit:0`.
    #[must_use]
    pub fn flag(&self) -> String {
        match self {
            Self::ExitZero => "exit:0".to_owned(),
            Self::ExitCode(code) => format!("exit:{code}"),
            Self::Contains(text) => format!("contains:{text}"),
            Self::NotContains(text) => format!("not-contains:{text}"),
        }
    }

    /// The expectation in a sentence, for the operator and the model.
    #[must_use]
    pub fn describe(&self) -> String {
        match self {
            Self::ExitZero => "exit code 0".to_owned(),
            Self::ExitCode(code) => format!("exit code {code}"),
            Self::Contains(text) => format!("output containing `{text}`"),
            Self::NotContains(text) => format!("output without `{text}`"),
        }
    }
}

/// How far a looping goal may go before the harness stops it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Bounds {
    /// The most rounds the harness runs.
    #[serde(default = "default_max_rounds")]
    pub max_rounds: u32,
    /// The most rounds in a row that may prove nothing new, before the goal is paused.
    #[serde(default = "default_max_stalls")]
    pub max_stalls: u32,
    /// The most seconds the goal may run; `None` is no limit.
    #[serde(default)]
    pub max_seconds: Option<u64>,
    /// The most tokens the goal may use; `None` is no limit.
    #[serde(default)]
    pub max_tokens: Option<u64>,
}

const fn default_max_rounds() -> u32 {
    DEFAULT_MAX_ROUNDS
}

const fn default_max_stalls() -> u32 {
    DEFAULT_MAX_STALLS
}

impl Default for Bounds {
    fn default() -> Self {
        Self {
            max_rounds: DEFAULT_MAX_ROUNDS,
            max_stalls: DEFAULT_MAX_STALLS,
            max_seconds: None,
            max_tokens: None,
        }
    }
}

impl Bounds {
    /// The first bound `rounds`, `stalls`, `elapsed`, `tokens` hit, in the words of
    /// `--max-*`, so a notice can say which one stopped the goal.
    #[must_use]
    pub fn hit(&self, rounds: u32, stalls: u32, elapsed: Duration, tokens: u64) -> Option<Bound> {
        if stalls >= self.max_stalls {
            return Some(Bound::Stalls);
        }
        if rounds >= self.max_rounds {
            return Some(Bound::Rounds);
        }
        if self.max_seconds.is_some_and(|max| elapsed.as_secs() >= max) {
            return Some(Bound::Seconds);
        }
        if self.max_tokens.is_some_and(|max| tokens >= max) {
            return Some(Bound::Tokens);
        }
        None
    }
}

/// The bound that ended a looping goal.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Bound {
    /// `--max-rounds`.
    Rounds,
    /// `--max-stalls`: rounds in a row that proved nothing new.
    Stalls,
    /// `--max-seconds`.
    Seconds,
    /// `--max-tokens`.
    Tokens,
}

impl Bound {
    /// The word for the bound, as the notice uses it.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Rounds => "ran out of rounds",
            Self::Stalls => "stopped making progress",
            Self::Seconds => "ran out of time",
            Self::Tokens => "ran out of tokens",
        }
    }

    /// How to widen the bound.
    #[must_use]
    pub const fn widen(self) -> &'static str {
        match self {
            Self::Rounds => "raise `--max-rounds`",
            Self::Stalls => "raise `--max-stalls`",
            Self::Seconds => "raise `--max-seconds`",
            Self::Tokens => "raise `--max-tokens`",
        }
    }
}

/// How far a looping goal has come.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Progress {
    /// Checks run against the goal.
    #[serde(default)]
    pub rounds: u32,
    /// Rounds in a row that proved nothing new.
    #[serde(default)]
    pub stalls: u32,
    /// When the goal was first armed, Unix milliseconds.
    #[serde(default)]
    pub started_at: u64,
    /// The last check's result.
    #[serde(default)]
    pub evidence: Option<Evidence>,
    /// Tokens the goal's rounds used, as its bounds count them.
    #[serde(default)]
    pub tokens: u64,
}

impl Progress {
    /// Starts over from `started_at` (Unix milliseconds), as when the goal is armed or resumed.
    #[must_use]
    pub const fn started(started_at: u64) -> Self {
        Self {
            rounds: 0,
            stalls: 0,
            started_at,
            evidence: None,
            tokens: 0,
        }
    }
}

/// What a check's last run showed: the proof kept for the operator and the model.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Evidence {
    /// When it ran, Unix milliseconds.
    pub at: u64,
    /// The round it ran in, counted from 0.
    pub round: u32,
    /// Whether it showed what the expectation asks.
    pub ok: bool,
    /// Its exit code; `None` when it could not run or timed out.
    pub exit: Option<i32>,
    /// The end of its output, bounded.
    pub tail: String,
}

/// What the tail of evidence for a check that never ran opens with, up to the reason.
pub const COULD_NOT_RUN: &str = "[the check could not run: ";

impl Evidence {
    /// Why the check never ran, when that is what this evidence says: it needed approval, had no
    /// shell, or had arguments the shell cannot take. Not a check that ran and failed, and not
    /// one that timed out: those have output a worker can act on, and these have none.
    #[must_use]
    pub fn why_not_run(&self) -> Option<&str> {
        if self.ok || self.exit.is_some() {
            return None;
        }
        self.tail
            .strip_prefix(COULD_NOT_RUN)
            .map(|rest| rest.strip_suffix(']').unwrap_or(rest))
    }
}

/// How a goal stands.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Status {
    /// The harness is driving it: its check runs whenever the model would stop.
    #[default]
    Active,
    /// It waits for the operator, such as after a restart: its check does not run.
    Paused,
    /// Its check passed, and nothing the run changed is unverified.
    Met,
    /// The operator cleared it.
    Cleared,
    /// A bound ended it without the check passing.
    Exhausted,
}

impl Status {
    /// Whether the harness drives the goal: its check runs and its rounds are counted.
    #[must_use]
    pub const fn is_active(self) -> bool {
        matches!(self, Self::Active)
    }
}

/// What the loop may do about a goal at the point the model would stop: the mind's answer to
/// the agent, which it decides by checkable evidence rather than by the model's word.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Loop {
    /// No looping goal is armed: end the run as usual.
    Idle,
    /// The goal ended or paused without a check, as when a bound is already spent: end the run,
    /// with `notice` for the operator when there is something to say.
    Stop {
        /// What to tell the operator, such as which bound was hit and how to widen it.
        notice: Option<String>,
    },
    /// Run this check now: round `round` of `max_rounds`.
    Check {
        /// The command to run, through the shell as `bash` runs it.
        command: String,
        /// What its result must show.
        expect: Expect,
        /// The most seconds it may run.
        timeout: u64,
        /// The round it is, counted from 0.
        round: u32,
    },
}

/// The note the harness adds after a goal's check that did not show it met, for the model: it
/// continues the goal, so the model keeps working instead of claiming completion.
#[must_use]
pub fn continuation(expect: &Expect) -> String {
    format!(
        "The harness ran the check again and it does not show the goal met: it must show {}. \
         Your last reply did not prove the goal, so it is not complete, whatever you wrote. \
         Keep working on it: use the evidence above to find what is wrong, change what is \
         needed, and answer again once you believe it is done; the harness checks again. Do \
         not claim completion without the check passing.",
        expect.describe()
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn expectations_read_a_result() {
        assert!(Expect::ExitZero.met(Some(0), ""));
        assert!(!Expect::ExitZero.met(Some(1), ""));
        assert!(Expect::ExitCode(5).met(Some(5), ""));
        assert!(!Expect::ExitCode(5).met(Some(0), ""));
        assert!(Expect::Contains("ok".to_owned()).met(Some(0), "all ok"));
        assert!(!Expect::Contains("ok".to_owned()).met(Some(0), "all bad"));
        assert!(Expect::NotContains("error".to_owned()).met(Some(0), "fine"));
        assert!(!Expect::NotContains("error".to_owned()).met(Some(0), "an error"));
        // A check that did not run is no pass.
        for expect in [
            Expect::ExitZero,
            Expect::ExitCode(0),
            Expect::Contains(String::new()),
            Expect::NotContains("x".to_owned()),
        ] {
            assert!(!expect.met(None, "x"), "{expect:?}");
        }
    }

    #[test]
    fn bounds_report_the_first_one_hit() {
        let bounds = Bounds {
            max_rounds: 3,
            max_stalls: 2,
            max_seconds: Some(60),
            max_tokens: Some(1_000),
        };
        let none = Duration::ZERO;
        assert_eq!(bounds.hit(0, 0, none, 0), None);
        assert_eq!(bounds.hit(3, 0, none, 0), Some(Bound::Rounds));
        assert_eq!(bounds.hit(1, 2, none, 0), Some(Bound::Stalls));
        assert_eq!(
            bounds.hit(1, 0, Duration::from_secs(60), 0),
            Some(Bound::Seconds)
        );
        assert_eq!(bounds.hit(1, 0, none, 1_000), Some(Bound::Tokens));
    }

    #[test]
    fn an_expectation_round_trips_through_serde() {
        for expect in [
            Expect::ExitZero,
            Expect::ExitCode(5),
            Expect::Contains("all ok".to_owned()),
            Expect::NotContains("error".to_owned()),
        ] {
            let text = serde_json::to_string(&expect).expect("serialize");
            let back: Expect = serde_json::from_str(&text).expect("deserialize");
            assert_eq!(back, expect);
        }
    }
}
