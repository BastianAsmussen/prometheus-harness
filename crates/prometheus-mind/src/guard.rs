//! Guardrails: stop a call that repeats a loop, and say which loop.
//!
//! - **Identical calls.** The same call, with the same files, that already returned the same
//!   result twice.
//! - **Cycles.** Two or three calls repeating in the same order, three times over, with no file
//!   changed in between.
//! - **Re-reads.** A `read` of lines an earlier read of the same file already covered, with no
//!   file changed in between, however the offset and limit were varied.
//! - **Failure streaks.** One tool failing with the same error three times in a row, or six times
//!   in a row with any errors: the next call to it is stopped once, and the streak starts over.
//!   Different errors are what trying alternatives looks like, so they count for less.
//!
//! A stopped call is only that call: the turn goes on. So the guardrails also count the stops in a
//! row, and [`Guardrails::halt`] says when the model has kept at it and the run should end.
//!
//! Everything is per run; a new request from the user starts clean. So does a compaction, for the
//! calls it remembers: [`Guardrails::compacted`] forgets them, because the results of the earlier
//! calls went into the summary and a repeat is then how the model gets the text back, not a loop.

use std::collections::HashMap;
use std::hash::{DefaultHasher, Hash, Hasher};

use prometheus_agent::Finished;
use serde_json::Value;

use crate::strictness::Strictness;
use prometheus_ai::ToolCall;

/// How many recent calls are remembered.
const MEMORY: usize = 256;

/// The lines `read` shows when it is given no limit: what a bare read covers.
const READ_LINES: u64 = 2_000;

/// A tool's current run of failures.
#[derive(Debug, Default)]
struct Streak {
    count: u32,
    /// How many of the last failures had the same error as the last one.
    same: u32,
    last: String,
}

/// One finished call, as the guardrails remember it.
#[derive(Debug, Clone, PartialEq, Eq)]
struct Seen {
    /// The call's id, so it can be forgotten when its result is cleared from what is sent.
    id: String,
    call: u64,
    outcome: u64,
    generation: u64,
    /// The lines of a file this call read, when it was a `read` that succeeded.
    span: Option<Span>,
}

/// A range of lines of one file, `start` up to but not including `end`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Span {
    path: u64,
    start: u64,
    end: u64,
}

impl Span {
    const fn covers(self, other: Self) -> bool {
        self.path == other.path && self.start <= other.start && self.end >= other.end
    }
}

/// What the guardrails remember of this run.
#[derive(Debug, Default)]
pub struct Guardrails {
    seen: Vec<Seen>,
    failures: HashMap<String, Streak>,
    /// Failures associated with one path, reset by a successful call that touches it.
    path_failures: HashMap<String, Streak>,
    /// Typed advisories and path stops, enabled only for measured deliberation layers.
    enhanced: bool,
    limits: Strictness,
    /// Calls stopped one after another: a call that ran starts the count again.
    stopped_in_a_row: u32,
    /// How many times the conversation was compacted in this run: the stops say so, so the model
    /// knows the result it is told to reuse is one it has read since.
    compactions: u32,
}

impl Guardrails {
    /// Enables or disables typed advisories and path stops independently of the original guards.
    pub const fn set_enhanced(&mut self, on: bool) {
        self.enhanced = on;
    }

    /// Stops at `limits` from now on.
    pub const fn set_limits(&mut self, limits: Strictness) {
        self.limits = limits;
    }

    /// What it stops at.
    #[must_use]
    pub const fn limits(&self) -> Strictness {
        self.limits
    }

    /// Forgets the previous run.
    pub fn new_run(&mut self) {
        self.seen.clear();
        self.failures.clear();
        self.path_failures.clear();
        self.stopped_in_a_row = 0;
        self.compactions = 0;
    }

    /// The conversation was replaced by its summary: the results of the calls so far are no longer
    /// in front of the model, so reading or running the same thing again is not a loop. Forgets
    /// the calls (repeats, cycles and re-reads count from here) and keeps the failure streaks and
    /// the stops in a row, which are about what the model does next, not what it can still see.
    pub fn compacted(&mut self) {
        self.seen.clear();
        self.compactions = self.compactions.saturating_add(1);
    }

    /// The results of these calls were cleared from what is sent, leaving a stub that says to
    /// run the call again if it is needed: forgets those calls, so doing that is not a loop. The
    /// calls whose results are still there stay counted.
    pub fn cleared(&mut self, ids: &[String]) {
        self.seen.retain(|seen| !ids.contains(&seen.id));
    }

    /// Why the run should end now, if the model kept calling after the guardrails stopped it:
    /// [`Strictness::halt_after`] stops in a row. Said once; a stop is only one call, and this is
    /// what makes it matter.
    pub fn halt(&mut self) -> Option<String> {
        if self.stopped_in_a_row < self.limits.halt_after {
            return None;
        }
        let stops = std::mem::take(&mut self.stopped_in_a_row);
        Some(format!(
            "The guardrails stopped {stops} calls in a row and the model went on making them: \
             the run is ended so it does not keep spending. Say what is wanted, or ask again \
             differently."
        ))
    }

    /// A one-time advisory immediately before a failure threshold, so the model can change route
    /// before the harness has to stop the next call.
    pub fn advisory(&self, call: &ToolCall) -> Option<String> {
        if !self.enhanced {
            return None;
        }
        let tool = self.failures.get(&call.name).filter(|streak| {
            streak.same + 1 == self.limits.same_failures || streak.count + 1 == self.limits.failures
        });
        if let Some(streak) = tool {
            return Some(format!(
                "`{}` is one repeated failure away from a guard stop. Its last error signature \
                 was: {}. Check the cause and change route before trying it again.",
                call.name, streak.last
            ));
        }
        let path = call_path(call)?;
        let streak = self
            .path_failures
            .get(path)
            .filter(|streak| streak.count + 1 == self.limits.failures)?;
        Some(format!(
            "{path} has failed {} times in a row and is one failure away from a guard stop. Re-read \
             the actual state and try a different approach.",
            streak.count
        ))
    }

    /// Why `call` should not run, if it repeats a loop. `generation` counts the session's
    /// edits, so a repeat after a change is not a repeat.
    pub fn check(&mut self, call: &ToolCall, generation: u64) -> Option<String> {
        let reason = self.reason(call, generation);
        if reason.is_some() {
            self.stopped_in_a_row = self.stopped_in_a_row.saturating_add(1);
        }
        reason
    }

    fn reason(&mut self, call: &ToolCall, generation: u64) -> Option<String> {
        let key = call_key(call);
        let mut same = self
            .seen
            .iter()
            .filter(|seen| seen.call == key && seen.generation == generation);
        if let Some(first) = same.next() {
            let repeats = 1 + same.filter(|seen| seen.outcome == first.outcome).count();
            if repeats >= self.limits.repeats {
                return Some(format!(
                    "Stopped: this exact `{}` call already ran {repeats} times with nothing \
                     changed in between, and returned the same result each time.{} Use that \
                     result, or change the call.",
                    call.name,
                    self.since_compaction()
                ));
            }
        }
        if let Some(span) = read_span(call) {
            let covered = self
                .seen
                .iter()
                .filter(|seen| {
                    seen.generation == generation && seen.span.is_some_and(|read| read.covers(span))
                })
                .count();
            if covered >= self.limits.rereads {
                let path = call
                    .input
                    .get("path")
                    .and_then(Value::as_str)
                    .unwrap_or("?");
                return Some(format!(
                    "Stopped: lines of `{path}` you are asking for were already read {covered} \
                     times, and nothing has changed since.{} Use what you read, or say what you \
                     are still looking for.",
                    self.since_compaction()
                ));
            }
        }
        if let Some(length) = self.cycle(key, generation) {
            return Some(format!(
                "Stopped: the last {} calls went round the same {length} calls {} times with \
                 nothing changed. Step back: say what you are trying to find out, then take a \
                 different route.",
                length * self.limits.laps,
                self.limits.laps
            ));
        }
        if self.enhanced
            && let Some((path, count, last)) = call_path(call).and_then(|path| {
                self.path_failures
                    .get(path)
                    .filter(|streak| streak.count >= self.limits.failures)
                    .map(|streak| (path.to_owned(), streak.count, streak.last.clone()))
            })
        {
            self.path_failures.remove(&path);
            return Some(format!(
                "Stopped: {path} has been involved in {count} failures in a row; the last error \
                 signature was: {last}. Re-read its current state and use a different approach \
                 before changing it again."
            ));
        }
        if let Some(streak) = self.failures.get(&call.name)
            && (streak.same >= self.limits.same_failures || streak.count >= self.limits.failures)
        {
            let message = if streak.same >= self.limits.same_failures {
                format!(
                    "Stopped: `{}` failed {} times in a row with the same error: {} Find out \
                     why before trying again; repeating the call will not change it.",
                    call.name, streak.same, streak.last
                )
            } else {
                format!(
                    "Stopped: `{}` failed {} times in a row; the last error was: {} Re-read \
                     what you are working on and try a different approach before using it \
                     again.",
                    call.name, streak.count, streak.last
                )
            };
            self.failures.remove(&call.name);
            return Some(message);
        }
        None
    }

    /// Records a call that ran.
    pub fn record(&mut self, finished: &Finished<'_>, generation_after: u64) {
        let call = finished.call;
        // The generation the call ran at: an edit raises it as it finishes.
        // Decided as `Work` decided it when it raised the number, or the two disagree: a check
        // that wrote nothing the session counts would take one off a first generation of 0.
        let changed = crate::work::moves_files_on(finished);
        let generation = generation_after.saturating_sub(u64::from(changed));
        if self.seen.len() >= MEMORY {
            self.seen.remove(0);
        }
        self.seen.push(Seen {
            id: call.id.clone(),
            call: call_key(call),
            outcome: hash(&finished.outcome.content),
            generation,
            span: if finished.outcome.is_error {
                None
            } else {
                read_span(call)
            },
        });
        if finished.ran {
            self.stopped_in_a_row = 0;
        }
        if finished.outcome.is_error {
            let signature = failure_signature(&finished.outcome.content);
            record_failure(
                self.failures.entry(call.name.clone()).or_default(),
                &signature,
            );
            if let Some(path) = call_path(call) {
                record_failure(
                    self.path_failures.entry(path.to_owned()).or_default(),
                    &signature,
                );
            }
        } else {
            self.failures.remove(&call.name);
            if let Some(path) = call_path(call) {
                self.path_failures.remove(path);
            }
        }
    }

    /// Said in a stop after a compaction, so the model knows the result it is pointed at is from
    /// after the summary, in its context now, and that a read from before it was free to repeat.
    const fn since_compaction(&self) -> &'static str {
        if self.compactions > 0 {
            " Counted since the conversation was last compacted: those results are in your context now."
        } else {
            ""
        }
    }

    /// The length of a cycle that `key` would continue for the third time, if any.
    fn cycle(&self, key: u64, generation: u64) -> Option<usize> {
        let recent: Vec<u64> = self
            .seen
            .iter()
            .rev()
            .take_while(|seen| seen.generation == generation)
            .map(|seen| seen.call)
            .collect::<Vec<_>>()
            .into_iter()
            .rev()
            .chain(std::iter::once(key))
            .collect();
        (2..=3).find(|&length| {
            let needed = length * self.limits.laps + 1;
            if recent.len() < needed {
                return false;
            }
            let tail = &recent[recent.len() - needed..];
            let pattern = &tail[..length];
            // A cycle of distinct calls: repeats of one call are the identical-call rule's.
            pattern.iter().any(|call| *call != pattern[0])
                && tail
                    .iter()
                    .enumerate()
                    .all(|(index, call)| *call == pattern[index % length])
        })
    }
}

fn call_path(call: &ToolCall) -> Option<&str> {
    call.input
        .get("path")
        .and_then(serde_json::Value::as_str)
        .filter(|path| !path.is_empty())
}

fn failure_signature(text: &str) -> String {
    let mut location = false;
    text.lines()
        .next()
        .unwrap_or("")
        .split_whitespace()
        .map(|word| {
            let normalized = if location {
                word.chars()
                    .map(|character| {
                        if character.is_ascii_digit() {
                            '#'
                        } else {
                            character
                        }
                    })
                    .collect::<String>()
            } else {
                word.to_owned()
            };
            let word = word.trim_matches(|character: char| {
                matches!(character, ':' | ';' | ',' | '.' | '(' | ')' | '[' | ']')
            });
            location = matches!(word, "line" | "column");
            normalized
        })
        .collect::<Vec<_>>()
        .join(" ")
        .chars()
        .take(200)
        .collect()
}

fn record_failure(streak: &mut Streak, signature: &str) {
    streak.count += 1;
    streak.same = if streak.count > 1 && streak.last == signature {
        streak.same + 1
    } else {
        1
    };
    signature.clone_into(&mut streak.last);
}

fn call_key(call: &ToolCall) -> u64 {
    let mut hasher = DefaultHasher::new();
    call.name.hash(&mut hasher);
    // serde_json keeps object keys sorted, so equal inputs print the same.
    call.input.to_string().hash(&mut hasher);
    hasher.finish()
}

/// The lines of a file a `read` shows, or `None` for any other call, and for a read of pages,
/// which is not counted in lines.
fn read_span(call: &ToolCall) -> Option<Span> {
    if call.name != "read" {
        return None;
    }
    let input = call.input.as_object()?;
    if input.contains_key("pages") {
        return None;
    }
    let path = input.get("path")?.as_str()?;
    let start = input
        .get("offset")
        .and_then(Value::as_u64)
        .unwrap_or(1)
        .max(1);
    let lines = input
        .get("limit")
        .and_then(Value::as_u64)
        .unwrap_or(READ_LINES)
        .max(1);
    Some(Span {
        path: hash(path),
        start,
        end: start.saturating_add(lines),
    })
}

fn hash(text: &str) -> u64 {
    let mut hasher = DefaultHasher::new();
    text.hash(&mut hasher);
    hasher.finish()
}

#[cfg(test)]
mod tests {
    use prometheus_agent::Outcome;
    use serde_json::json;

    use super::*;

    fn call(name: &str, input: serde_json::Value) -> ToolCall {
        ToolCall {
            id: "id".to_owned(),
            name: name.to_owned(),
            input,
            input_error: None,
        }
    }

    fn ran(guard: &mut Guardrails, call: &ToolCall, outcome: &Outcome, generation: u64) {
        guard.record(
            &Finished {
                call,
                summary: "",
                ran: true,
                changes_files: false,
                outcome,
            },
            generation,
        );
    }

    #[test]
    fn a_third_identical_call_with_the_same_result_is_stopped() {
        let mut guard = Guardrails::default();
        let read = call("read", json!({"path": "a.rs"}));
        let same = Outcome::ok("contents");
        for _ in 0..2 {
            assert_eq!(guard.check(&read, 0), None);
            ran(&mut guard, &read, &same, 0);
        }
        let stopped = guard.check(&read, 0).expect("stopped");
        assert!(stopped.contains("already ran 2 times"), "{stopped}");
        assert_eq!(guard.check(&read, 1), None, "a change in between resets it");
    }

    #[test]
    fn a_read_repeated_after_a_compaction_is_not_a_repeat() {
        let mut guard = Guardrails::default();
        let read = call("read", json!({"path": "a.rs"}));
        let same = Outcome::ok("contents");
        for _ in 0..2 {
            assert_eq!(guard.check(&read, 0), None);
            ran(&mut guard, &read, &same, 0);
        }
        assert!(
            guard.check(&read, 0).is_some(),
            "two reads in view stop a third"
        );
        // The summary replaced both results: reading again is how the text comes back.
        guard.compacted();
        assert_eq!(guard.check(&read, 0), None);
        ran(&mut guard, &read, &same, 0);
        assert_eq!(guard.check(&read, 0), None);
        ran(&mut guard, &read, &same, 0);
        // Reads after the compaction count as before, and the stop says where they are counted from.
        let stopped = guard.check(&read, 0).expect("stopped again");
        assert!(stopped.contains("already ran 2 times"), "{stopped}");
        assert!(stopped.contains("last compacted"), "{stopped}");
    }

    #[test]
    fn a_read_whose_result_was_cleared_is_not_a_repeat() {
        let mut guard = Guardrails::default();
        let read = |id: &str| ToolCall {
            id: id.to_owned(),
            ..call("read", json!({"path": "a.rs"}))
        };
        let same = Outcome::ok("contents");
        for id in ["first", "second"] {
            assert_eq!(guard.check(&read(id), 0), None);
            ran(&mut guard, &read(id), &same, 0);
        }
        // Another call's result going says nothing about these.
        guard.cleared(&["other".to_owned()]);
        assert!(guard.check(&read("third"), 0).is_some());
        // One of the two is stubbed: one copy is in view, so one more read is allowed, not two.
        guard.cleared(&["first".to_owned()]);
        assert_eq!(guard.check(&read("fourth"), 0), None);
        ran(&mut guard, &read("fourth"), &same, 0);
        assert!(guard.check(&read("fifth"), 0).is_some());
    }

    #[test]
    fn a_reread_of_covered_lines_after_a_compaction_is_allowed_once_more() {
        let mut guard = Guardrails::default();
        let whole = call("read", json!({"path": "m.rs"}));
        let part = call("read", json!({"path": "m.rs", "offset": 10, "limit": 5}));
        for _ in 0..2 {
            ran(&mut guard, &whole, &Outcome::ok("all"), 0);
        }
        let stopped = guard.check(&part, 0).expect("stopped");
        assert!(stopped.contains("already read 2 times"), "{stopped}");
        assert!(!stopped.contains("compacted"), "{stopped}");
        guard.compacted();
        assert_eq!(guard.check(&part, 0), None);
        for _ in 0..2 {
            ran(&mut guard, &part, &Outcome::ok("some"), 0);
        }
        let stopped = guard.check(&part, 0).expect("stopped");
        assert!(stopped.contains("last compacted"), "{stopped}");
        // A new request starts the count over, compactions included.
        guard.new_run();
        assert_eq!(guard.check(&part, 0), None);
        assert!(!guard.since_compaction().contains("compacted"));
    }

    #[test]
    fn a_compaction_keeps_the_failure_streaks_and_the_stops_in_a_row() {
        let mut guard = Guardrails::default();
        for attempt in 0..Strictness::default().same_failures {
            let edit = call("edit", json!({"path": "a.rs", "attempt": attempt}));
            ran(&mut guard, &edit, &Outcome::error("no match"), 0);
        }
        guard.compacted();
        let next = call("edit", json!({"path": "a.rs", "attempt": 99}));
        let stopped = guard
            .check(&next, 0)
            .expect("the streak outlives the summary");
        assert!(stopped.contains("with the same error"), "{stopped}");
    }

    #[test]
    fn a_repeated_cycle_is_stopped_on_its_third_lap() {
        let mut guard = Guardrails::default();
        let a = call("grep", json!({"pattern": "x"}));
        let b = call("glob", json!({"pattern": "*.rs"}));
        let mut stopped = None;
        for step in 0..7 {
            let next = if step % 2 == 0 { &a } else { &b };
            stopped = guard.check(next, 0);
            if stopped.is_some() {
                break;
            }
            // Different results each time, so only the cycle rule can fire.
            ran(&mut guard, next, &Outcome::ok(format!("result {step}")), 0);
        }
        let stopped = stopped.expect("the cycle is stopped");
        assert!(stopped.contains("same 2 calls 3 times"), "{stopped}");
    }

    #[test]
    fn the_same_error_three_times_stops_the_next_call_once() {
        let mut guard = Guardrails::default();
        for attempt in 0..Strictness::default().same_failures {
            let edit = call("edit", json!({"path": "a.rs", "attempt": attempt}));
            assert_eq!(guard.check(&edit, 0), None);
            ran(&mut guard, &edit, &Outcome::error("no match"), 0);
        }
        let next = call("edit", json!({"path": "a.rs", "attempt": 99}));
        let stopped = guard.check(&next, 0).expect("stopped");
        assert!(
            stopped.contains("3 times in a row with the same error: no match"),
            "{stopped}"
        );
        assert_eq!(guard.check(&next, 0), None, "once per streak");
    }

    #[test]
    fn different_errors_are_trying_alternatives_until_six() {
        let mut guard = Guardrails::default();
        for attempt in 0..Strictness::default().failures {
            let bash = call("bash", json!({"command": format!("try {attempt}")}));
            assert_eq!(guard.check(&bash, 0), None, "attempt {attempt}");
            ran(
                &mut guard,
                &bash,
                &Outcome::error(format!("error {attempt}")),
                0,
            );
        }
        let next = call("bash", json!({"command": "try again"}));
        let stopped = guard.check(&next, 0).expect("stopped");
        assert!(stopped.contains("failed 6 times in a row"), "{stopped}");
    }

    #[test]
    fn a_strictness_of_three_stops_the_second_repeat_of_an_error_and_the_cycle_a_lap_sooner() {
        let mut guard = Guardrails::default();
        guard.set_limits(Strictness::level(3));
        for attempt in 0..2 {
            let edit = call("edit", json!({"path": "a.rs", "attempt": attempt}));
            assert_eq!(guard.check(&edit, 0), None);
            ran(&mut guard, &edit, &Outcome::error("no match"), 0);
        }
        let next = call("edit", json!({"path": "a.rs", "attempt": 99}));
        let stopped = guard.check(&next, 0).expect("stopped a call sooner");
        assert!(
            stopped.contains("2 times in a row with the same error"),
            "{stopped}"
        );

        let mut cycling = Guardrails::default();
        cycling.set_limits(Strictness::level(2));
        let a = call("grep", json!({"pattern": "x"}));
        let b = call("glob", json!({"pattern": "*.rs"}));
        let mut stopped = None;
        for step in 0..7 {
            let next = if step % 2 == 0 { &a } else { &b };
            stopped = cycling.check(next, 0);
            if stopped.is_some() {
                break;
            }
            ran(
                &mut cycling,
                next,
                &Outcome::ok(format!("result {step}")),
                0,
            );
        }
        let stopped = stopped.expect("the cycle is stopped");
        assert!(stopped.contains("same 2 calls 2 times"), "{stopped}");
    }

    fn read_of(path: &str, offset: u64, limit: u64) -> ToolCall {
        call(
            "read",
            json!({"path": path, "offset": offset, "limit": limit}),
        )
    }

    #[test]
    fn a_read_of_lines_already_read_is_stopped_however_the_range_is_varied() {
        let mut guard = Guardrails::default();
        // Different ranges return different text, so only the re-read rule can fire.
        for (step, (offset, limit)) in [(1, 400), (100, 50)].into_iter().enumerate() {
            let read = read_of("a.rs", offset, limit);
            assert_eq!(guard.check(&read, 0), None, "step {step}");
            ran(&mut guard, &read, &Outcome::ok(format!("text {step}")), 0);
        }
        // Inside the first read: the second read already covered it too.
        let again = read_of("a.rs", 120, 20);
        let stopped = guard.check(&again, 0).expect("stopped");
        assert!(stopped.contains("`a.rs`"), "{stopped}");
        assert!(stopped.contains("already read 2 times"), "{stopped}");
        // Lines nobody has read, another file, and a change in between are not re-reads.
        assert_eq!(guard.check(&read_of("a.rs", 401, 50), 0), None);
        assert_eq!(guard.check(&read_of("b.rs", 120, 20), 0), None);
        assert_eq!(guard.check(&again, 1), None);
    }

    #[test]
    fn a_bare_read_covers_what_the_tool_shows_and_no_more() {
        let mut guard = Guardrails::default();
        for step in 0..2 {
            let whole = call("read", json!({"path": "a.rs"}));
            assert_eq!(guard.check(&whole, 0), None);
            ran(&mut guard, &whole, &Outcome::ok(format!("text {step}")), 0);
        }
        assert!(guard.check(&read_of("a.rs", 50, 10), 0).is_some());
        assert_eq!(
            guard.check(&read_of("a.rs", 2_500, 100), 0),
            None,
            "past the two thousand lines a bare read shows"
        );
    }

    #[test]
    fn reads_of_pages_and_failed_reads_are_not_counted_as_lines_read() {
        let mut guard = Guardrails::default();
        for step in 0..3 {
            let pages = call("read", json!({"path": "p.pdf", "pages": "1-2"}));
            ran(&mut guard, &pages, &Outcome::ok(format!("page {step}")), 0);
            let missing = read_of("gone.rs", 1, 10);
            ran(
                &mut guard,
                &missing,
                &Outcome::error(format!("no file {step}")),
                0,
            );
        }
        assert_eq!(
            guard.check(&call("read", json!({"path": "p.pdf", "pages": "1"})), 0),
            None
        );
        assert_eq!(guard.check(&read_of("gone.rs", 1, 10), 0), None);
    }

    /// Records `call` as stopped, the way the agent does for a call the guard refused.
    fn refused(guard: &mut Guardrails, call: &ToolCall) {
        guard.record(
            &Finished {
                call,
                summary: "",
                ran: false,
                changes_files: false,
                outcome: &Outcome::error("Stopped"),
            },
            0,
        );
    }

    #[test]
    fn a_model_that_keeps_on_after_the_stops_ends_the_run() {
        let mut guard = Guardrails::default();
        let read = call("read", json!({"path": "a.rs"}));
        for _ in 0..2 {
            assert_eq!(guard.check(&read, 0), None);
            ran(&mut guard, &read, &Outcome::ok("same"), 0);
        }
        let limit = Strictness::default().halt_after;
        for stop in 1..=limit {
            assert_eq!(guard.halt(), None, "after {} stops", stop - 1);
            assert!(guard.check(&read, 0).is_some());
            refused(&mut guard, &read);
        }
        let why = guard.halt().expect("the run is ended");
        assert!(
            why.contains(&format!("stopped {limit} calls in a row")),
            "{why}"
        );
        assert_eq!(guard.halt(), None, "said once");
    }

    #[test]
    fn a_call_that_runs_starts_the_count_of_stops_again() {
        let mut guard = Guardrails::default();
        let read = call("read", json!({"path": "a.rs"}));
        for _ in 0..2 {
            ran(&mut guard, &read, &Outcome::ok("same"), 0);
        }
        for _ in 0..Strictness::default().halt_after - 1 {
            assert!(guard.check(&read, 0).is_some());
            refused(&mut guard, &read);
        }
        let other = call("grep", json!({"pattern": "x"}));
        assert_eq!(guard.check(&other, 0), None);
        ran(&mut guard, &other, &Outcome::ok("hit"), 0);
        assert!(guard.check(&read, 0).is_some());
        refused(&mut guard, &read);
        assert_eq!(guard.halt(), None);
        guard.new_run();
        assert_eq!(guard.halt(), None);
    }

    #[test]
    fn an_advisory_precedes_the_typed_failure_stop() {
        let mut guard = Guardrails::default();
        guard.set_enhanced(true);
        let first = call("edit", json!({"path": "a.rs", "attempt": 1}));
        ran(&mut guard, &first, &Outcome::error("missing at line 12"), 0);
        assert!(guard.advisory(&first).is_none());
        let second = call("edit", json!({"path": "a.rs", "attempt": 2}));
        ran(
            &mut guard,
            &second,
            &Outcome::error("missing at line 99"),
            0,
        );
        let advisory = guard.advisory(&second).expect("advisory before the third");
        assert!(advisory.contains("one repeated failure away"), "{advisory}");
        assert!(advisory.contains("missing at line ##"), "{advisory}");
    }

    #[test]
    fn a_path_streak_spans_tools_and_success_resets_it() {
        let mut guard = Guardrails::default();
        guard.set_enhanced(true);
        for attempt in 0..5 {
            let next = call(
                if attempt % 2 == 0 { "edit" } else { "write" },
                json!({"path": "a.rs", "attempt": attempt}),
            );
            ran(
                &mut guard,
                &next,
                &Outcome::error(format!("different failure {attempt}")),
                0,
            );
        }
        let next = call("edit", json!({"path": "a.rs", "attempt": 6}));
        assert!(
            guard
                .advisory(&next)
                .is_some_and(|note| note.contains("a.rs"))
        );
        ran(&mut guard, &next, &Outcome::error("another"), 0);
        assert!(
            guard
                .check(&next, 0)
                .is_some_and(|stop| stop.contains("a.rs"))
        );

        let success = call("edit", json!({"path": "a.rs", "attempt": 7}));
        ran(&mut guard, &success, &Outcome::ok("changed"), 1);
        assert!(guard.advisory(&success).is_none());
    }

    #[test]
    fn enhanced_path_guards_do_not_change_the_baseline_arm() {
        let mut guard = Guardrails::default();
        for attempt in 0..6 {
            let next = call(
                if attempt % 2 == 0 { "edit" } else { "write" },
                json!({"path": "a.rs", "attempt": attempt}),
            );
            ran(
                &mut guard,
                &next,
                &Outcome::error(format!("different failure {attempt}")),
                0,
            );
        }
        let next = call("edit", json!({"path": "a.rs", "attempt": 7}));
        assert_eq!(guard.advisory(&next), None);
        assert_eq!(guard.check(&next, 0), None);
    }

    #[test]
    fn the_default_limits_are_untouched_by_the_setter_existing() {
        let mut guard = Guardrails::default();
        guard.set_limits(Strictness::default());
        let read = call("read", json!({"path": "a.rs"}));
        for _ in 0..2 {
            assert_eq!(guard.check(&read, 0), None);
            ran(&mut guard, &read, &Outcome::ok("same"), 0);
        }
        assert!(guard.check(&read, 0).is_some());
    }
}
