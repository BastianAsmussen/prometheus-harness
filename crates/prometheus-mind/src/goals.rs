//! The session's goal: provisional from the first request, then stated by the agent, and done
//! only once the last change was checked.
//!
//! A goal can also be **armed** by the operator, with a check the harness runs itself: the goal
//! then loops, proof first, until the check passes or a bound ends it. The acceptance test is
//! evidence, never the model's word.

use prometheus_ai::now_ms;
use std::sync::Arc;
use std::time::Duration;

use futures_util::future::BoxFuture;
use prometheus_agent::goal::{
    self, Bound, Bounds, Check, Evidence, Expect, Loop, Progress, Status,
};
use prometheus_agent::{Context, LoopOutcome, Note, Outcome, Tool};
use prometheus_ai::ToolSpec;
use prometheus_policy::Access;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::{Report, Shared, State};

/// How much of the first request a provisional goal keeps.
const PROVISIONAL_CHARS: usize = 200;

/// What the session is for.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Goal {
    /// The goal, in one sentence.
    pub text: String,
    /// Whether it was taken from the first request rather than stated by the agent.
    pub provisional: bool,
    /// Whether it is done.
    pub done: bool,
    /// How the agent will know it has met the goal, in words, when that is not a command the
    /// harness runs. A goal with neither this nor a `check` cannot be marked done: there is
    /// nothing to show it was met.
    #[serde(default)]
    pub success: Option<String>,
    /// Work the goal does not include, so a side quest does not become the goal by accident.
    #[serde(default)]
    pub out_of_scope: Vec<String>,
    /// When to stop even if the goal is not met, such as "the operator says stop".
    #[serde(default)]
    pub stop_when: Option<String>,
    /// How the harness decides whether it is met; `None` makes the goal advisory: it shows, and
    /// the agent may mark it done, but the harness never loops on it.
    #[serde(default)]
    pub check: Option<Check>,
    /// How far it may go before the harness stops it.
    #[serde(default)]
    pub bounds: Bounds,
    /// How far it has come.
    #[serde(default)]
    pub progress: Progress,
    /// How it stands.
    #[serde(default)]
    pub status: Status,
}

impl Default for Goal {
    /// No goal in words, and nothing to check: what a literal fills in with `..Goal::default()`.
    fn default() -> Self {
        Self::advisory(String::new(), false)
    }
}

impl Goal {
    /// A goal only the agent's word and the verification gate settle: no check, so no loop.
    fn advisory(text: String, provisional: bool) -> Self {
        Self {
            text,
            provisional,
            done: false,
            success: None,
            out_of_scope: Vec::new(),
            stop_when: None,
            check: None,
            bounds: Bounds::default(),
            progress: Progress::default(),
            status: Status::Active,
        }
    }

    /// Whether the harness loops on the goal: it has a check, and it is active. A provisional
    /// goal and an advisory one never loop; nor does a goal that is done, paused, met, cleared
    /// or exhausted.
    #[must_use]
    pub const fn is_looping(&self) -> bool {
        !self.provisional && self.check.is_some() && !self.done && self.status.is_active()
    }
}

/// What a verified change list proves: nothing the run changed is left unchecked.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Work {
    /// Files changed since the last check that passed, in the order first changed.
    pub unverified: Vec<String>,
    /// Whether the last check passed, if one ran.
    pub last_check: Option<bool>,
}

impl Work {
    /// The work of these files, as [`crate::work::Work`] records it.
    fn of(work: &crate::work::Work) -> Self {
        Self {
            unverified: work.unverified.clone(),
            last_check: work.last_check,
        }
    }
}

/// The goal as a session keeps it: what the model never sees, such as the check, the bounds and
/// the evidence, as `Goal::replay` rebuilds the rest.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GoalState {
    /// The goal; `None` once there is none.
    #[serde(default)]
    pub goal: Option<Goal>,
    /// Why it is paused or exhausted, when it is.
    #[serde(default)]
    pub reason: Option<String>,
    /// The files the run changed that no check has covered since.
    #[serde(default)]
    pub work: Work,
}

/// What `/goal <objective> --check …` asks for, once its flags are read. The slash command is
/// the interface's; this is the part it parses.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GoalSpec {
    /// The objective, in the operator's words.
    pub text: String,
    /// How the agent will show the goal is met, in words, when the harness does not run a check.
    pub success: Option<String>,
    /// Work the goal does not include.
    pub out_of_scope: Vec<String>,
    /// When to stop even if the goal is not met.
    pub stop_when: Option<String>,
    /// The command the harness runs to decide whether the goal is met; `None` makes the goal
    /// advisory.
    pub check: Option<Check>,
    /// How far it may go.
    pub bounds: Bounds,
}

/// Reads the flags of `/goal` after its subcommand.
///
/// The objective comes first, then `--check`, `--expect`, `--timeout`, `--max-rounds` and
/// `--max-stalls`. Bare words before the first flag are the objective; the objective may also be
/// quoted.
///
/// # Errors
///
/// Returns a message naming the flag at fault when one is unknown, lacks its value, or has a
/// value of the wrong kind.
pub fn parse_goal_args(text: &str) -> Result<GoalSpec, String> {
    let mut words: Vec<String> = Vec::new();
    let mut check = None;
    let mut expect = Expect::ExitZero;
    let mut expect_given = false;
    let mut timeout = goal::DEFAULT_TIMEOUT;
    let mut bounds = Bounds::default();
    let mut success = None;
    let mut out_of_scope: Vec<String> = Vec::new();
    let mut stop_when = None;
    let mut rest = text.trim();
    while !rest.is_empty() {
        if let Some(flag) = rest.strip_prefix("--") {
            let (name, after) = flag.split_once('=').map_or_else(
                || {
                    flag.split_once(char::is_whitespace)
                        .map_or((flag, ""), |(name, after)| (name, after))
                },
                |(name, after)| (name, after.trim_start()),
            );
            let name = name.to_owned();
            let with_equals = flag.contains('=') && !after.is_empty();
            let value = if with_equals {
                // `--flag=value`: the value is everything up to a space or quote.
                let (value, left) = take_value(after);
                rest = left;
                value
            } else {
                let (value, left) = take_value(after.trim_start());
                rest = left;
                value
            };
            match name.as_str() {
                "check" if value.is_empty() => {
                    return Err("`--check` needs the command to run".to_owned());
                }
                "check" => check = Some(value),
                "expect" => {
                    expect = parse_expect(&value)?;
                    expect_given = true;
                }
                "timeout" => timeout = parse_number(&value, "--timeout")?,
                "max-rounds" => bounds.max_rounds = parse_number(&value, "--max-rounds")?,
                "max-stalls" => bounds.max_stalls = parse_number(&value, "--max-stalls")?,
                "max-seconds" => bounds.max_seconds = Some(parse_number(&value, "--max-seconds")?),
                "max-tokens" => bounds.max_tokens = Some(parse_number(&value, "--max-tokens")?),
                "success" => success = Some(value),
                "out-of-scope" => out_of_scope.push(value),
                "stop-when" => stop_when = Some(value),
                other => return Err(format!("`--{other}` is not a `/goal` flag")),
            }
        } else {
            let (word, left) = take_value(rest);
            words.push(word);
            rest = left;
        }
    }
    let text = words.join(" ").trim().to_owned();
    if text.is_empty() {
        return Err("give the goal: `/goal <objective> [--check \"<command>\"]`".to_owned());
    }
    let Some(command) = check else {
        if expect_given {
            return Err(
                "`--expect` needs `--check`: without a check, the goal does not loop".to_owned(),
            );
        }
        return Ok(GoalSpec {
            text,
            success,
            out_of_scope,
            stop_when,
            check: None,
            bounds,
        });
    };
    Ok(GoalSpec {
        text,
        success,
        out_of_scope,
        stop_when,
        check: Some(Check {
            command,
            expect,
            timeout,
        }),
        bounds,
    })
}

/// Takes one word from `rest`, quoted or not, and returns it with the rest that follows, trimmed
/// of the whitespace between them.
fn take_value(rest: &str) -> (String, &str) {
    let rest = rest.trim_start();
    let mut quoted = false;
    for (cut, ch) in rest.char_indices() {
        match ch {
            '"' => quoted = !quoted,
            space if space.is_whitespace() && !quoted => {
                return (unquote(&rest[..cut]), rest[cut..].trim_start());
            }
            _ => {}
        }
    }
    (unquote(rest), "")
}

/// `"a b"` as `a b`; anything else as it is.
fn unquote(value: &str) -> String {
    value
        .strip_prefix('"')
        .and_then(|value| value.strip_suffix('"'))
        .unwrap_or(value)
        .to_owned()
}

/// `exit:0`, `exit:5`, `contains:"text"`, `not-contains:"text"`, `notcontains:"text"`.
fn parse_expect(value: &str) -> Result<Expect, String> {
    let value = value.trim();
    let (kind, rest) = value
        .split_once(':')
        .ok_or_else(|| format!("`--expect {value}` is not exit:N, contains:S or not-contains:S"))?;
    let text = || {
        rest.trim()
            .strip_prefix('"')
            .and_then(|rest| rest.strip_suffix('"'))
            .unwrap_or_else(|| rest.trim())
            .to_owned()
    };
    match kind.trim() {
        "exit" => match rest.trim().parse::<u8>() {
            Ok(0) => Ok(Expect::ExitZero),
            Ok(code) => Ok(Expect::ExitCode(code)),
            Err(_) => Err(format!(
                "`exit:{}` is no exit code between 0 and 255",
                rest.trim()
            )),
        },
        // Nothing to look for is not an expectation: every output contains it, so it would be met
        // by anything at all.
        "contains" | "not-contains" | "notcontains" if text().is_empty() => Err(format!(
            "`--expect {}:` needs the text to look for",
            kind.trim()
        )),
        "contains" => Ok(Expect::Contains(text())),
        "not-contains" | "notcontains" => Ok(Expect::NotContains(text())),
        other => Err(format!(
            "`--expect {other}:…` is not `exit:N`, `contains:S` or `not-contains:S`"
        )),
    }
}

fn parse_number<T: std::str::FromStr>(value: &str, flag: &str) -> Result<T, String> {
    value
        .trim()
        .parse()
        .map_err(|_| format!("`{flag} {value}` is not a number"))
}

/// The words of small talk: a line made only of these is no request.
const SMALL_TALK: &[&str] = &[
    "hi",
    "hey",
    "hello",
    "yo",
    "hiya",
    "howdy",
    "sup",
    "there",
    "thanks",
    "thank",
    "you",
    "ok",
    "okay",
    "cool",
    "nice",
    "great",
    "good",
    "morning",
    "afternoon",
    "evening",
    "how",
    "how's",
    "it",
    "going",
    "are",
    "doing",
    "what's",
    "up",
    "all",
];

/// The provisional goal for a first request: its first line, shortened. Small talk, such as
/// "hi" or "hey, how's it going?", is no goal; the next request may be.
pub fn provisional(prompt: &str) -> Option<Goal> {
    let line = prompt
        .lines()
        .map(str::trim)
        .find(|line| !line.is_empty())?;
    if small_talk(line) {
        return None;
    }
    // Never silently clipped: the tail of a request is usually its constraints, so a cut one
    // says it is cut and that the agent must confirm the whole goal before committing to it.
    let text = match line.char_indices().nth(PROVISIONAL_CHARS) {
        Some((cut, _)) => format!(
            "{}… [cut off; the rest of the request holds the details. Say the goal in full and \
             confirm it before starting]",
            &line[..cut]
        ),
        None => line.to_owned(),
    };
    Some(Goal::advisory(text, true))
}

/// Puts a model's wording of the first request on a goal that is still provisional, in place of
/// the request's own first line. A goal the agent stated, or the operator armed, is never
/// touched. Returns whether the goal changed.
pub fn reword(state: &mut State, text: &str) -> bool {
    let text = text.trim();
    let Some(goal) = state.goal.as_mut().filter(|goal| goal.provisional) else {
        return false;
    };
    if text.is_empty() || goal.text == text {
        return false;
    }
    text.clone_into(&mut goal.text);
    true
}

/// Whether `line` is a greeting or an aside rather than work: only small-talk words.
fn small_talk(line: &str) -> bool {
    line.split_whitespace()
        .map(|word| {
            word.trim_matches(|c: char| !c.is_alphanumeric())
                .to_lowercase()
                .replace('’', "'")
        })
        .filter(|word| !word.is_empty())
        .all(|word| SMALL_TALK.contains(&word.as_str()))
}

/// The goal and todo list as a note, so they survive compaction. A provisional goal is left
/// out: it is the first request, which the summary keeps anyway.
pub fn carry_over(state: &State) -> Option<String> {
    let mut lines = Vec::new();
    if let Some(goal) = state.goal.as_ref().filter(|goal| !goal.provisional) {
        let status = if goal.done { " (done)" } else { "" };
        lines.push(format!("Goal: {}{status}", goal.text));
        if let Some(success) = &goal.success {
            lines.push(format!("Done when: {success}"));
        }
        if let Some(stop_when) = &goal.stop_when {
            lines.push(format!("Stop when: {stop_when}"));
        }
        if !goal.out_of_scope.is_empty() {
            lines.push(format!("Out of scope: {}", goal.out_of_scope.join("; ")));
        }
        if let Some(check) = &goal.check {
            lines.push(format!(
                "Its check (`{}`, which must show {}) had run {} of {} rounds.",
                check.command,
                check.expect.describe(),
                goal.progress.rounds,
                goal.bounds.max_rounds
            ));
        }
    }
    if !state.todos.is_empty() {
        lines.push(format!(
            "Todo list:\n{}",
            crate::todos::render(&state.todos)
        ));
    }
    (!lines.is_empty()).then(|| lines.join("\n"))
}

/// Re-opens an armed goal after a correction. A passing review or check does not end here: the
/// next goal round must prove the repaired revision too.
pub fn reopen(state: &mut State) {
    let Some(goal) = state.goal.as_mut().filter(|goal| goal.check.is_some()) else {
        return;
    };
    goal.done = false;
    goal.status = Status::Active;
    goal.progress = Progress::started(now_ms());
    state.goal_reason = None;
}

/// Applies a past `set_goal` call.
pub fn replay(state: &mut State, input: &Value) {
    if let Some(text) = input.get("goal").and_then(Value::as_str) {
        // A goal the operator armed keeps its check and bounds: the tool states the words.
        match &mut state.goal {
            Some(goal) => {
                text.clone_into(&mut goal.text);
                goal.provisional = false;
            }
            None => state.goal = Some(Goal::advisory(text.to_owned(), false)),
        }
    }
    if input.get("done").and_then(Value::as_bool) == Some(true)
        && let Some(goal) = &mut state.goal
    {
        goal.done = true;
        if goal.is_looping() {
            goal.status = Status::Met;
        }
    }
}

/// The goal as a session entry keeps it.
#[must_use]
pub fn state_of(state: &State) -> GoalState {
    GoalState {
        goal: state.goal.clone(),
        reason: state.goal_reason.clone(),
        work: Work::of(&state.work),
    }
}

/// Rebuilds the goal's check, bounds and progress from a `goal-state` entry: what the model's
/// own calls say stays as `replay` left it. A goal that was active when the session stopped is
/// paused here, so nothing spends tokens on a goal the operator did not arm again.
pub fn restore(state: &mut State, entry: &GoalState) {
    let Some(saved) = &entry.goal else {
        return;
    };
    // The model-facing words and whether it was done come from `replay`; the check, the bounds
    // and the proof come from the entry, which is where the model never looked.
    let mut goal = state.goal.clone().map_or_else(
        || saved.clone(),
        |goal| Goal {
            text: goal.text,
            provisional: false,
            done: goal.done || saved.done,
            success: saved.success.clone(),
            out_of_scope: saved.out_of_scope.clone(),
            stop_when: saved.stop_when.clone(),
            check: saved.check.clone(),
            bounds: saved.bounds.clone(),
            progress: saved.progress.clone(),
            status: saved.status,
        },
    );
    // A goal active when the process died waits for the operator: nothing spends tokens on a
    // goal that was not armed again.
    let reason = if saved.status.is_active() {
        goal.status = Status::Paused;
        Some("resumed after restart".to_owned())
    } else {
        entry.reason.clone()
    };
    if goal.done && goal.check.is_some() {
        goal.status = Status::Met;
    }
    state.goal_reason = reason;
    state.goal = Some(goal);
    if !entry.work.unverified.is_empty() {
        state.work.unverified.clone_from(&entry.work.unverified);
        state.work.last_check = entry.work.last_check;
    }
}

/// Arms a goal from `/goal`: the operator's words, and the check the harness runs. If it was
/// armed, the goal starts over.
pub fn arm(state: &mut State, spec: &GoalSpec) {
    // A goal's bound counts what it spent, not what an earlier goal of the session did.
    state.goal_tokens = 0;
    state.goal = Some(Goal {
        text: spec.text.clone(),
        provisional: false,
        done: false,
        success: spec.success.clone(),
        out_of_scope: spec.out_of_scope.clone(),
        stop_when: spec.stop_when.clone(),
        check: spec.check.clone(),
        bounds: spec.bounds.clone(),
        progress: Progress::started(now_ms()),
        status: Status::Active,
    });
    state.goal_reason = None;
}

/// Pauses the goal, keeping its rounds, so its check does not run. Returns whether the goal
/// changed: a goal that is looping, and equally one that has nothing to loop on (advisory, or
/// taken from the first request), which the operator still wants held back. A goal that is
/// already paused, met or cleared is left as it is.
pub fn pause(state: &mut State, reason: &str) -> bool {
    let Some(goal) = state
        .goal
        .as_mut()
        .filter(|goal| !goal.done && matches!(goal.status, Status::Active | Status::Exhausted))
    else {
        return false;
    };
    goal.status = Status::Paused;
    state.goal_reason = Some(reason.to_owned());
    true
}

/// Resumes a paused goal from its remaining rounds.
pub fn resume(state: &mut State) -> bool {
    let Some(goal) = state
        .goal
        .as_mut()
        .filter(|goal| goal.status == Status::Paused && !goal.done)
    else {
        return false;
    };
    goal.status = Status::Active;
    state.goal_reason = None;
    true
}

/// Clears the goal, and stops the loop.
pub fn clear(state: &mut State) -> bool {
    state.goal_reason = None;
    state.goal.take().is_some()
}

/// What the agent should do about the goal, from where it stands: run its check when the goal
/// loops and its last check did not pass, or end as usual. `elapsed` is how long this run took
/// and the tokens the goal has spent are in the state; together with the goal's own counts, they say whether a bound is
/// already hit, which ends the goal without another round.
pub fn plan(state: &mut State, elapsed: Duration) -> Loop {
    let (bounds, round, started, progress_tokens) = match &state.goal {
        Some(goal) if goal.is_looping() => (
            goal.bounds.clone(),
            goal.progress.rounds,
            goal.progress.started_at,
            goal.progress.tokens,
        ),
        _ => return Loop::Idle,
    };
    // Whichever is longer: this run, or everything since the goal was armed.
    let waited = elapsed.max(elapsed_since(started));
    // One count for the whole goal, kept by the caller: `tokens` is only this round's.
    let spent = state.goal_tokens.max(progress_tokens);
    if let Some(bound) = bounds.hit(round, 0, waited, spent) {
        let notice = widened(bound);
        let goal = state.goal.as_mut();
        if let Some(goal) = goal {
            goal.status = Status::Exhausted;
        }
        state.goal_reason = Some(notice.clone());
        return Loop::Stop {
            notice: Some(notice),
        };
    }
    let Some(check) = state.goal.as_ref().and_then(|goal| goal.check.as_ref()) else {
        return Loop::Idle;
    };
    Loop::Check {
        command: check.command.clone(),
        expect: check.expect.clone(),
        timeout: check.timeout,
        round,
    }
}

/// Applies a check's evidence: met ends the goal, a bound ends it without, and otherwise the
/// goal goes on from the proof. The verification gate is the second half of acceptance: a
/// passing check does not complete a goal while files the run changed are unverified.
pub fn checked(state: &mut State, evidence: &Evidence) -> LoopOutcome {
    let Some(goal) = state.goal.as_mut() else {
        return LoopOutcome::Stop(Box::default());
    };
    let Some(check) = goal.check.clone() else {
        return LoopOutcome::Stop(Box::default());
    };
    let round = evidence.round;
    let rounds = round + 1;
    let unmet = check.expect.describe();
    let verified = state.work.unverified.is_empty() && !state.work.untracked_unverified;
    let spent = state.goal_tokens;
    let previous = goal.progress.evidence.clone();
    goal.progress.rounds = rounds;
    goal.progress.evidence = Some(evidence.clone());
    if evidence.ok && verified {
        goal.status = Status::Met;
        goal.done = true;
        state.goal_reason = None;
        return LoopOutcome::Stop(Box::default());
    }
    // Nothing changed since the last round and the evidence says the same: the run is going
    // round in circles. A passing check that the gate does not confirm is a stall too.
    let changed = state.work.generation != state.goal_generation;
    state.goal_generation = state.work.generation;
    let stalled = evidence.ok
        || evidence.exit.is_none()
        || (!changed
            && previous.as_ref().is_some_and(|previous| {
                previous.ok == evidence.ok
                    && previous.exit == evidence.exit
                    && previous.tail == evidence.tail
            }));
    goal.progress.stalls = if stalled { goal.progress.stalls + 1 } else { 0 };
    let (bounds, stalls, started) = (
        goal.bounds.clone(),
        goal.progress.stalls,
        goal.progress.started_at,
    );
    let waited = elapsed_since(started);
    if let Some(bound) = bounds.hit(rounds, stalls, waited, spent) {
        // Stalls mean the run is going round in circles, so the goal waits for the operator;
        // any other bound is the end of what the goal may spend.
        let paused = bound == Bound::Stalls;
        let reason = widened(bound);
        goal.status = if paused {
            Status::Paused
        } else {
            Status::Exhausted
        };
        state.goal_reason = Some(reason);
        return LoopOutcome::Stop(Box::default());
    }
    let unverified = if verified {
        String::new()
    } else {
        format!(
            "\nFiles the run changed that no check has covered since: {}.",
            if state.work.untracked_unverified {
                "shell, script or subagent changes with paths not recorded by the heuristic tracker"
                    .to_owned()
            } else {
                state.work.unverified.join(", ")
            }
        )
    };
    let text = format!(
        "Goal: {}\nThe harness's check: `{}`, which must show {unmet}.\nRound {rounds} of {}: \
         {}{unverified}\n{}",
        goal.text,
        check.command,
        bounds.max_rounds,
        proof(evidence),
        goal::continuation(&check.expect),
    );
    LoopOutcome::Next(Note {
        source: "goal".to_owned(),
        text,
        turn: false,
    })
}

/// The proof, as the model reads it: the exit code and the end of the output.
fn proof(evidence: &Evidence) -> String {
    let exit = evidence.exit.map_or_else(
        || {
            "it did not run to an exit code (a missing command, a spawn error or a timeout)"
                .to_owned()
        },
        |code| format!("it exited {code}"),
    );
    if evidence.tail.trim().is_empty() {
        format!("{exit}.")
    } else {
        format!("{exit}.\n{}", evidence.tail)
    }
}

/// How to widen a bound, in a notice: which one, and the flag.
pub fn widened(bound: Bound) -> String {
    format!(
        "the goal {}; the harness stops here rather than spend more. To go on, {} (`/goal \
         resume` keeps these rounds).",
        bound.name(),
        bound.widen()
    )
}

/// How long ago `at` (Unix milliseconds) was.
fn elapsed_since(at: u64) -> Duration {
    Duration::from_millis(now_ms().saturating_sub(at))
}

/// The parts of a goal that say how it is known to be met, as `set_goal` takes them.
struct GoalContract {
    success: Option<String>,
    out_of_scope: Vec<String>,
    stop_when: Option<String>,
}

impl GoalContract {
    /// The contract in a `set_goal` input, leaving out anything it does not state.
    fn from(input: &Value) -> Self {
        let text = |key: &str| {
            input
                .get(key)
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|value| !value.is_empty())
                .map(str::to_owned)
        };
        let out_of_scope = input
            .get("out_of_scope")
            .and_then(Value::as_array)
            .map(|items| {
                items
                    .iter()
                    .filter_map(Value::as_str)
                    .map(str::trim)
                    .filter(|item| !item.is_empty())
                    .map(str::to_owned)
                    .collect()
            })
            .unwrap_or_default();
        Self {
            success: text("success"),
            out_of_scope,
            stop_when: text("stop_when"),
        }
    }

    /// Applies the parts that were given, leaving the parts that were not.
    fn apply(self, goal: &mut Goal) {
        if self.success.is_some() {
            goal.success = self.success;
        }
        if self.stop_when.is_some() {
            goal.stop_when = self.stop_when;
        }
        if !self.out_of_scope.is_empty() {
            goal.out_of_scope = self.out_of_scope;
        }
    }
}

/// `set_goal`: state the goal, or mark it done.
pub struct SetGoal {
    shared: Arc<Shared>,
}

impl SetGoal {
    pub const fn new(shared: Arc<Shared>) -> Self {
        Self { shared }
    }

    pub(crate) fn set(&self, input: &Value) -> Outcome {
        let goal = input
            .get("goal")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|goal| !goal.is_empty());
        let done = input.get("done").and_then(Value::as_bool) == Some(true);
        if goal.is_none() && !done {
            return Outcome::error("Give `goal` (one sentence), or `done: true`.");
        }
        let contract = GoalContract::from(input);
        let mut state = self.shared.state();
        if let Some(text) = goal {
            // A goal the operator armed keeps its check, bounds and rounds: the tool states the
            // goal in words, it does not arm or disarm the loop.
            if let Some(existing) = state.goal.as_mut() {
                text.clone_into(&mut existing.text);
                existing.provisional = false;
                contract.apply(existing);
            } else {
                let mut goal = Goal::advisory(text.to_owned(), false);
                contract.apply(&mut goal);
                state.goal = Some(goal);
            }
        }
        let mut message = goal.map_or_else(String::new, |text| format!("Goal set: {text}"));
        if done {
            let Some((checked, met)) = state.goal.as_ref().map(|existing| {
                (
                    existing.check.as_ref().map(|check| check.command.clone()),
                    existing.status == Status::Met,
                )
            }) else {
                return Outcome::error("There is no goal to mark done; set one first.");
            };
            if !state.work.unverified.is_empty() {
                let files = state.work.unverified.join(", ");
                let failed = state.work.last_check == Some(false);
                drop(state);
                return Outcome::error(format!(
                    "Not marked done: {files} changed after the last check that passed{}. Run \
                     the project's checks (tests, build, linter) first; if none can run, tell \
                     the user what is unverified instead.",
                    if failed {
                        " (the last check failed)"
                    } else {
                        ""
                    }
                ));
            }
            if let Some(goal) = state.goal.as_ref()
                && goal.success.is_none()
                && goal.check.is_none()
                && state.work.last_check.is_none()
            {
                drop(state);
                return Outcome::error(
                    "Not marked done: this goal has no success condition and no check has \
                     passed, so there is nothing showing it was met. State what done looks like \
                     (`success`), or run a check and try again. Do not claim it done on your word \
                     alone.",
                );
            }
            // An armed goal's acceptance is its check: the model's word does not meet it.
            if let Some(command) = checked {
                drop(state);
                return if met {
                    Outcome::ok("Goal marked done: its check passed.")
                } else {
                    Outcome::error(format!(
                        "Not marked done: the operator armed this goal with a check (`{command}`) \
                         the harness runs itself, and it has not passed. Keep working until it \
                         does."
                    ))
                };
            }
            if let Some(goal) = &mut state.goal {
                goal.done = true;
            }
            message = if message.is_empty() {
                "Goal marked done.".to_owned()
            } else {
                format!("{message}. Marked done.")
            };
        }
        let goal = state.goal.clone();
        drop(state);
        self.shared.report(Report::Goal(goal));
        Outcome::ok(message)
    }
}

impl Tool for SetGoal {
    fn spec(&self) -> ToolSpec {
        ToolSpec {
            name: "set_goal".to_owned(),
            description: "Record the session's goal in one sentence once the request is clear; it \
                          survives compaction. Give `success`: how the goal will be known to be \
                          met, and `out_of_scope` / `stop_when` when they apply. Mark it done \
                          (`done: true`) only after a check passed since the last change, or \
                          when `success` is met."
                .to_owned(),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "goal": {"type": "string"},
                    "success": {
                        "type": "string",
                        "description": "How the goal is known to be met, such as \"all tests pass and clippy is clean\"."
                    },
                    "out_of_scope": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Work the goal does not include."
                    },
                    "stop_when": {
                        "type": "string",
                        "description": "When to stop even if the goal is not met."
                    },
                    "done": {"type": "boolean"}
                },
                "additionalProperties": false
            }),
        }
    }

    fn is_read_only(&self, _input: &Value) -> bool {
        true
    }

    fn access(&self, _input: &Value, _context: &Context) -> Result<Access, String> {
        Ok(Access::default())
    }

    fn summary(&self, input: &Value) -> String {
        match (
            input.get("goal").and_then(Value::as_str),
            input.get("done").and_then(Value::as_bool),
        ) {
            (Some(goal), Some(true)) => format!("{goal} (done)"),
            (Some(goal), _) => goal.to_owned(),
            (None, Some(true)) => "done".to_owned(),
            (None, _) => String::new(),
        }
    }

    fn run<'a>(&'a self, input: Value, _context: &'a Context) -> BoxFuture<'a, Outcome> {
        Box::pin(async move { self.set(&input) })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_expectation_with_no_text_to_look_for_is_refused() {
        for empty in ["contains:", "contains:\"\"", "not-contains:   "] {
            parse_expect(empty).unwrap_err();
        }
        assert_eq!(
            parse_expect("contains:ok").expect("a real one"),
            Expect::Contains("ok".to_owned())
        );
    }

    #[test]
    fn small_talk_is_no_goal_but_short_requests_are() {
        for talk in [
            "hi",
            "Hey, how's it going?",
            "hey, how’s it going",
            "thanks!",
            "ok cool",
        ] {
            assert_eq!(provisional(talk), None, "{talk}");
        }
        for request in ["fix tests", "ok fix the tests", "hi, the build is broken"] {
            assert_eq!(
                provisional(request).map(|goal| goal.text),
                Some(request.to_owned()),
                "{request}"
            );
        }
    }

    #[test]
    fn a_provisional_goal_never_loops() {
        let goal = provisional("fix the tests").expect("a goal");
        assert!(!goal.is_looping());
    }

    #[test]
    fn a_reworded_goal_replaces_only_a_provisional_one() {
        let mut state = State {
            goal: provisional("fix the failing import tests"),
            ..State::default()
        };
        assert!(reword(&mut state, "  Make the import tests pass.  "));
        let goal = state.goal.as_ref().expect("a goal");
        assert_eq!(goal.text, "Make the import tests pass.");
        assert!(goal.provisional, "still taken from the request");
        assert!(!goal.is_looping());
        assert!(
            !reword(&mut state, "Make the import tests pass."),
            "no change"
        );
        assert!(!reword(&mut state, "  "), "no empty goal");

        // The agent states the goal: a late rewording never overwrites it.
        state.goal = Some(Goal::advisory("ship the flag".to_owned(), false));
        assert!(!reword(&mut state, "Something else."));
        assert_eq!(
            state.goal.as_ref().map(|g| g.text.as_str()),
            Some("ship the flag")
        );
        state.goal = None;
        assert!(!reword(&mut state, "Something else."), "no goal to word");
    }

    #[test]
    fn a_long_request_is_cut_but_says_so() {
        let request = "fix the failing import tests and do not change the public CLI ".repeat(6);
        let goal = provisional(&request).expect("a goal");
        assert!(goal.text.len() < request.len(), "it is shortened");
        assert!(
            goal.text.contains("cut off") && goal.text.contains("confirm"),
            "the cut is named, and the agent is told to confirm: {}",
            goal.text
        );
    }

    #[test]
    fn a_correction_reopens_an_armed_goal_with_fresh_proof() {
        let mut goal = Goal::advisory("ship the flag".to_owned(), false);
        goal.done = true;
        goal.status = Status::Met;
        goal.check = Some(Check {
            command: "cargo test".to_owned(),
            expect: Expect::ExitZero,
            timeout: 60,
        });
        goal.progress.rounds = 4;
        goal.progress.stalls = 2;
        let mut state = State {
            goal: Some(goal),
            ..State::default()
        };
        reopen(&mut state);
        let goal = state.goal.as_ref().expect("goal");
        assert!(!goal.done);
        assert_eq!(goal.status, Status::Active);
        assert_eq!(goal.progress.rounds, 0);
        assert_eq!(goal.progress.stalls, 0);
        assert!(goal.progress.evidence.is_none());
    }

    #[test]
    fn the_goal_contract_survives_compaction() {
        let mut goal = Goal::advisory("ship the flag".to_owned(), false);
        goal.success = Some("`cargo test` passes".to_owned());
        goal.stop_when = Some("the operator says stop".to_owned());
        goal.out_of_scope = vec!["the docs".to_owned()];
        let mut state = State {
            goal: Some(goal),
            ..State::default()
        };
        let _ = &mut state;
        let text = carry_over(&state).expect("a note");
        assert!(text.contains("Done when: `cargo test` passes"), "{text}");
        assert!(text.contains("Stop when: the operator says stop"), "{text}");
        assert!(text.contains("Out of scope: the docs"), "{text}");
    }

    #[test]
    fn a_goal_survives_a_round_trip_through_serde() {
        let goal = Goal {
            text: "make tests pass".to_owned(),
            provisional: false,
            done: false,
            check: Some(Check {
                command: "cargo test".to_owned(),
                expect: Expect::ExitZero,
                timeout: 60,
            }),
            bounds: Bounds {
                max_rounds: 5,
                max_stalls: 2,
                max_seconds: Some(600),
                max_tokens: Some(100_000),
            },
            progress: Progress {
                rounds: 3,
                stalls: 1,
                started_at: 1_000,
                evidence: Some(Evidence {
                    at: 2_000,
                    round: 2,
                    ok: false,
                    exit: Some(1),
                    tail: "test failed".to_owned(),
                }),
                tokens: 1_500,
            },
            status: Status::Paused,
            ..Goal::default()
        };
        let text = serde_json::to_string(&goal).expect("serialize");
        let back: Goal = serde_json::from_str(&text).expect("deserialize");
        assert_eq!(back, goal);
    }

    #[test]
    fn an_old_goal_without_a_check_loads_with_defaults() {
        let old = r#"{"text":"make it work","provisional":false,"done":false}"#;
        let goal: Goal = serde_json::from_str(old).expect("old sessions load");
        assert_eq!(goal.check, None);
        assert_eq!(goal.bounds, Bounds::default());
        assert_eq!(goal.status, Status::Active);
    }
}
