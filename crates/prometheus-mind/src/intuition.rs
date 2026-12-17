//! Intuition: short tips from what the run did, each said at most once until things change.
//!
//! - **Edits without a check:** several files changed since a check last passed.
//! - **Scope growth:** the run has changed many files.
//! - **Context pressure:** the context nears the compaction point.
//! - **Planning need:** a request with several parts, and no todo list after the first reply.
//! - **Ambiguity:** a first request that points at something ("fix it") with nothing before it.
//! - **Reading without acting:** many read-only calls since the last change.

use crate::outbox::Pending;
use crate::strictness::Strictness;
use crate::work::{Effect, Work};

/// Files changed in one run before the scope tip.
const SCOPE_FILES: usize = 8;
/// The share of the compaction point, in percent, at which the pressure tip comes.
const PRESSURE_PERCENT: u64 = 85;
/// List items or characters that make a request "several parts".
const PARTS: usize = 3;
const LONG_REQUEST: usize = 800;
/// Requests at most this many words long count as short.
const SHORT_WORDS: usize = 6;

const SOURCE: &str = "intuition";

/// What has been said, so nothing is said twice.
#[derive(Debug, Default)]
#[expect(
    clippy::struct_excessive_bools,
    reason = "one flag per tip already given"
)]
pub struct Intuition {
    told_unchecked: bool,
    told_scope: bool,
    told_pressure: bool,
    told_reads: bool,
    /// The parts of this run's request, if it has several and no list was suggested yet.
    parts: Option<usize>,
    /// Requests since the run started.
    requests: u32,
    /// How early the tips about unchecked edits and about reading come.
    limits: Strictness,
}

impl Intuition {
    /// Gives the tips at `limits` from now on.
    pub const fn set_limits(&mut self, limits: Strictness) {
        self.limits = limits;
    }

    /// A new request from the user. Returns a tip for an unclear first request.
    pub fn new_run(&mut self, prompt: &str, first: bool) -> Option<Pending> {
        self.told_scope = false;
        self.told_reads = false;
        self.requests = 0;
        self.parts = Some(parts(prompt)).filter(|&parts| parts >= PARTS);
        if !first {
            return None;
        }
        let word = vague_reference(prompt)?;
        Some(Pending::turn(
            SOURCE,
            format!(
                "The request is short and points at \"{word}\" with nothing earlier in the \
                 conversation. Find the likely target first (recent changes, failing checks); \
                 if it stays unclear, ask."
            ),
            1,
        ))
    }

    /// Before each request: the planning tip, once the first reply came without a list.
    pub fn before_request(&mut self, has_todos: bool) -> Option<Pending> {
        self.requests += 1;
        if self.requests < 2 || has_todos {
            return None;
        }
        let parts = self.parts.take()?;
        Some(Pending::turn(
            SOURCE,
            format!(
                "The request has about {parts} parts. A todo list (the `todo` tool) keeps them \
                 on track and shows the user where you are."
            ),
            1,
        ))
    }

    /// After a call: tips about edits, scope and reading.
    pub fn after(&mut self, effect: &Effect, work: &Work) -> Option<Pending> {
        match effect {
            Effect::Check(true) => {
                self.told_unchecked = false;
                None
            }
            Effect::Edit(_) => {
                if !self.told_unchecked && work.unverified.len() >= self.limits.unchecked_edits {
                    self.told_unchecked = true;
                    return Some(Pending::turn(
                        SOURCE,
                        format!(
                            "{} files changed since a check last passed ({}). Run the project's \
                             checks before changing more.",
                            work.unverified.len(),
                            listing(&work.unverified)
                        ),
                        1,
                    ));
                }
                if !self.told_scope && work.run_files.len() >= SCOPE_FILES {
                    self.told_scope = true;
                    return Some(Pending::turn(
                        SOURCE,
                        format!(
                            "This request has changed {} files so far. If that is more than it \
                             needs, check the scope with the user.",
                            work.run_files.len()
                        ),
                        1,
                    ));
                }
                None
            }
            Effect::Read if !self.told_reads && work.reads_since_change >= self.limits.reads => {
                self.told_reads = true;
                Some(Pending::turn(
                    SOURCE,
                    format!(
                        "{} read-only calls since the last change. If you know enough, act; if \
                         something is unclear, say what.",
                        work.reads_since_change
                    ),
                    1,
                ))
            }
            _ => None,
        }
    }

    /// After a reply: the context-pressure tip.
    pub fn pressure(&mut self, tokens: u64, limit: Option<u64>, todos: bool) -> Option<Pending> {
        let limit = limit.filter(|&limit| limit > 0)?;
        if self.told_pressure || tokens * 100 < limit * PRESSURE_PERCENT {
            return None;
        }
        self.told_pressure = true;
        let keep = if todos {
            "Keep the todo list current: it carries over."
        } else {
            "Say what remains in your next reply, so the summary keeps it."
        };
        Some(Pending::turn(
            SOURCE,
            format!(
                "The context is {}% of the way to compaction, when the conversation is replaced \
                 by a summary. {keep}",
                tokens * 100 / limit
            ),
            2,
        ))
    }

    /// The conversation was compacted: pressure starts over.
    pub const fn compacted(&mut self) {
        self.told_pressure = false;
    }
}

/// How many parts a request has: its list items, or a few for a long one.
fn parts(prompt: &str) -> usize {
    let items = prompt
        .lines()
        .map(str::trim_start)
        .filter(|line| {
            line.starts_with("- ")
                || line.starts_with("* ")
                || line.split_once(['.', ')']).is_some_and(|(number, rest)| {
                    !number.is_empty()
                        && number.chars().all(|c| c.is_ascii_digit())
                        && rest.starts_with(' ')
                })
        })
        .count();
    if items == 0 && prompt.len() >= LONG_REQUEST {
        PARTS
    } else {
        items
    }
}

/// The vague word a short request leans on, such as "it" in "fix it".
fn vague_reference(prompt: &str) -> Option<&'static str> {
    let words: Vec<String> = prompt
        .split_whitespace()
        .map(|word| {
            word.trim_matches(|c: char| !c.is_alphanumeric())
                .to_lowercase()
        })
        .filter(|word| !word.is_empty())
        .collect();
    if words.is_empty() || words.len() > SHORT_WORDS {
        return None;
    }
    ["it", "this", "that", "them", "these", "those"]
        .into_iter()
        .find(|vague| words.iter().any(|word| word == vague))
}

fn listing(files: &[String]) -> String {
    let shown: Vec<&str> = files.iter().take(4).map(String::as_str).collect();
    if files.len() > shown.len() {
        format!("{}, …", shown.join(", "))
    } else {
        shown.join(", ")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn requests_with_several_parts_are_counted() {
        assert_eq!(parts("Do these:\n- one\n- two\n- three"), 3);
        assert_eq!(parts("1. a\n2) b\n3. c\n4. d"), 4);
        assert_eq!(parts("Fix the bug in the parser."), 0);
        assert_eq!(parts(&"word ".repeat(200)), PARTS);
    }

    #[test]
    fn only_short_requests_that_lean_on_a_pronoun_are_unclear() {
        assert_eq!(vague_reference("fix it"), Some("it"));
        assert_eq!(vague_reference("Why does this fail?"), Some("this"));
        assert_eq!(vague_reference("Fix the off-by-one in parse_args"), None);
        assert_eq!(
            vague_reference("it would be great if the parser accepted tabs too"),
            None
        );
    }

    #[test]
    fn the_planning_tip_waits_for_the_first_reply_and_a_missing_list() {
        let mut intuition = Intuition::default();
        intuition.new_run("- a\n- b\n- c", false);
        assert_eq!(intuition.before_request(false), None, "the first request");
        assert!(intuition.before_request(false).is_some());
        assert_eq!(intuition.before_request(false), None, "said once");

        intuition.new_run("- a\n- b\n- c", false);
        intuition.before_request(false);
        assert_eq!(intuition.before_request(true), None, "a list exists");
    }

    #[test]
    fn pressure_is_told_once_per_compaction() {
        let mut intuition = Intuition::default();
        assert_eq!(intuition.pressure(800, Some(1_000), true), None);
        let tip = intuition.pressure(900, Some(1_000), true).expect("a tip");
        assert!(tip.text.contains("90%"), "{}", tip.text);
        assert_eq!(intuition.pressure(950, Some(1_000), true), None);
        intuition.compacted();
        assert!(intuition.pressure(900, Some(1_000), true).is_some());
    }
}
