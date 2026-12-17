//! Notes waiting for the next request.
//!
//! Every layer offers notes here; each request takes at most one, the most important. A note
//! is capped in length, the session in total, and a newer offer from a source replaces the older
//! one, so nothing piles up.
//!
//! Some notes state a fact that has one value at a time, such as plan mode or the model in use.
//! The outbox remembers what the model was last told of each, so the model hears of a fact only
//! when it differs from what it holds: a switch flipped and flipped back between two requests
//! reaches it as nothing.

use std::collections::HashMap;

use prometheus_agent::Note;

/// The longest a note may be, in bytes: about 200 tokens.
pub const NOTE_BYTES: usize = 800;
/// What all notes in a session may add up to, in bytes: about 4,000 tokens.
pub const SESSION_BYTES: usize = 16_000;
/// How many requests an unsent note stays relevant.
const SHELF_LIFE: u64 = 3;

/// A note offered for a coming request.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Pending {
    /// The layer that wrote it.
    pub source: &'static str,
    /// The note.
    pub text: String,
    /// Whether it concerns the next reply only.
    pub turn: bool,
    /// Higher goes first.
    pub priority: u8,
    /// The request it was offered before; it expires a few requests later.
    pub offered: u64,
    /// The value it states, when it states a fact: once sent, the model holds that value.
    pub fact: Option<String>,
}

impl Pending {
    /// A note for the next reply only.
    pub const fn turn(source: &'static str, text: String, priority: u8) -> Self {
        Self {
            source,
            text,
            turn: true,
            priority,
            offered: 0,
            fact: None,
        }
    }

    /// A note that holds for the rest of the run.
    pub fn lasting(source: &'static str, text: String, priority: u8) -> Self {
        Self {
            turn: false,
            ..Self::turn(source, text, priority)
        }
    }
}

/// The queue of notes and the session's budget.
#[derive(Debug, Default)]
pub struct Outbox {
    pending: Vec<Pending>,
    /// Bytes sent this session.
    spent: usize,
    /// The number of the request being prepared, for expiry.
    request: u64,
    /// What the model was last told of each fact, by source.
    told: HashMap<&'static str, String>,
}

impl Outbox {
    /// Offers a note, replacing any unsent one from the same source.
    pub fn offer(&mut self, mut pending: Pending) {
        pending.offered = self.request;
        self.withdraw(pending.source);
        self.pending.push(pending);
    }

    /// Takes back the unsent note from `source`, if there is one.
    fn withdraw(&mut self, source: &str) {
        self.pending.retain(|other| other.source != source);
    }

    /// States a fact as it is now: `value`, the fact's value, and `known`, what the model holds
    /// without being told (what the system prompt says, or `None` when it says nothing).
    ///
    /// The model holds what it was last told, or `known` when it was never told. When `value`
    /// is what it holds, any note still waiting about the fact is taken back; otherwise a
    /// lasting note in `text`'s words is offered. Call it before every request with the fact
    /// as it stands, and the model hears only of changes that change its picture.
    pub fn fact(
        &mut self,
        source: &'static str,
        value: &str,
        known: Option<&str>,
        priority: u8,
        text: impl FnOnce() -> String,
    ) {
        let holds = self.told.get(source).map(String::as_str).or(known);
        if holds == Some(value) {
            self.withdraw(source);
            return;
        }
        // The same word still waiting keeps its place in the queue, fresh again.
        let request = self.request;
        if let Some(waiting) = self
            .pending
            .iter_mut()
            .find(|waiting| waiting.source == source && waiting.fact.as_deref() == Some(value))
        {
            waiting.offered = request;
            return;
        }
        self.offer(Pending {
            fact: Some(value.to_owned()),
            ..Pending::lasting(source, text(), priority)
        });
    }

    /// The model learned a fact's value another way, such as from a tool's result or from the
    /// conversation it picks up.
    pub fn learned(&mut self, source: &'static str, value: &str) {
        self.told.insert(source, value.to_owned());
    }

    /// The conversation was compacted: every message went into the summary, the notes that
    /// told the model its facts with them, and only the system prompt remains.
    pub fn compacted(&mut self) {
        self.told.clear();
    }

    /// The note for request number `request`, if one is due and the budget allows it.
    pub fn take(&mut self, request: u64) -> Option<Note> {
        self.request = request;
        self.pending
            .retain(|pending| request <= pending.offered + 1 + SHELF_LIFE);
        let best = self
            .pending
            .iter()
            .enumerate()
            .max_by_key(|(index, pending)| (pending.priority, std::cmp::Reverse(*index)))
            .map(|(index, _)| index)?;
        let pending = self.pending.remove(best);
        let text = clip(&pending.text, NOTE_BYTES);
        if self.spent + text.len() > SESSION_BYTES {
            // The budget is spent: nothing more reaches the model this session.
            self.pending.clear();
            return None;
        }
        self.spent += text.len();
        if let Some(value) = pending.fact {
            self.told.insert(pending.source, value);
        }
        Some(Note {
            source: pending.source.to_owned(),
            text,
            turn: pending.turn,
        })
    }

    /// Bytes of notes sent so far.
    #[cfg(test)]
    pub const fn spent(&self) -> usize {
        self.spent
    }
}

/// `text` cut to at most `limit` bytes, on a character boundary, marked when cut.
fn clip(text: &str, limit: usize) -> String {
    if text.len() <= limit {
        return text.to_owned();
    }
    let mut end = limit.saturating_sub('…'.len_utf8());
    while !text.is_char_boundary(end) {
        end -= 1;
    }
    format!("{}…", &text[..end])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_most_important_note_goes_first_and_one_per_request() {
        let mut outbox = Outbox::default();
        outbox.offer(Pending::turn("intuition", "tip".to_owned(), 1));
        outbox.offer(Pending::lasting("memory", "fact".to_owned(), 2));
        let first = outbox.take(1).expect("a note");
        assert_eq!((first.source.as_str(), first.turn), ("memory", false));
        assert_eq!(outbox.take(2).map(|note| note.text), Some("tip".to_owned()));
        assert_eq!(outbox.take(3), None);
    }

    #[test]
    fn a_newer_offer_replaces_the_older_and_stale_ones_expire() {
        let mut outbox = Outbox::default();
        outbox.offer(Pending::turn("intuition", "old".to_owned(), 1));
        outbox.offer(Pending::turn("intuition", "new".to_owned(), 1));
        assert_eq!(outbox.take(1).map(|note| note.text), Some("new".to_owned()));

        outbox.offer(Pending::turn("intuition", "late".to_owned(), 1));
        assert_eq!(
            outbox.take(10),
            None,
            "offered before request 2, stale by 10"
        );
    }

    fn say(value: &str) -> impl FnOnce() -> String + '_ {
        move || format!("it is {value}")
    }

    #[test]
    fn a_fact_flipped_and_flipped_back_before_a_request_says_nothing() {
        let mut outbox = Outbox::default();
        outbox.fact("plan", "on", Some("off"), 4, say("on"));
        outbox.fact("plan", "off", Some("off"), 4, say("off"));
        outbox.fact("plan", "on", Some("off"), 4, say("on"));
        outbox.fact("plan", "off", Some("off"), 4, say("off"));
        assert_eq!(outbox.take(1), None, "the model already holds off");
    }

    #[test]
    fn a_fact_is_told_once_and_then_only_when_it_changes() {
        let mut outbox = Outbox::default();
        outbox.fact("plan", "on", Some("off"), 4, say("on"));
        assert_eq!(
            outbox.take(1).map(|note| note.text),
            Some("it is on".to_owned())
        );
        // Still on: the model knows.
        outbox.fact("plan", "on", Some("off"), 4, say("on"));
        assert_eq!(outbox.take(2), None);
        // Off, on again: back where the model has it.
        outbox.fact("plan", "off", Some("off"), 4, say("off"));
        outbox.fact("plan", "on", Some("off"), 4, say("on"));
        assert_eq!(outbox.take(3), None);
        // Off for real: the model hears it, as a lasting note.
        outbox.fact("plan", "off", Some("off"), 4, say("off"));
        let note = outbox.take(4).expect("a note");
        assert_eq!((note.text.as_str(), note.turn), ("it is off", false));
    }

    #[test]
    fn a_fact_learned_another_way_is_not_told_and_compaction_forgets() {
        let mut outbox = Outbox::default();
        outbox.learned("model", "b");
        outbox.fact("model", "b", Some("a"), 3, say("b"));
        assert_eq!(outbox.take(1), None, "a tool result already said so");
        // The summary keeps only the system prompt, which says `a`.
        outbox.compacted();
        outbox.fact("model", "b", Some("a"), 3, say("b"));
        assert_eq!(
            outbox.take(2).map(|note| note.text),
            Some("it is b".to_owned())
        );
        // A fact at what the system prompt says needs no word after compaction.
        outbox.compacted();
        outbox.fact("model", "a", Some("a"), 3, say("a"));
        assert_eq!(outbox.take(3), None);
    }

    #[test]
    fn a_fact_the_system_prompt_never_states_is_told() {
        let mut outbox = Outbox::default();
        outbox.fact("model", "a", None, 3, say("a"));
        assert!(outbox.take(1).is_some());
    }

    #[test]
    fn notes_are_clipped_and_the_session_budget_holds() {
        let mut outbox = Outbox::default();
        outbox.offer(Pending::turn("intuition", "é".repeat(NOTE_BYTES), 1));
        let note = outbox.take(1).expect("a note");
        assert!(note.text.len() <= NOTE_BYTES && note.text.ends_with('…'));

        let mut request = 1;
        while outbox.spent() + NOTE_BYTES <= SESSION_BYTES {
            request += 1;
            outbox.offer(Pending::turn("intuition", "x".repeat(NOTE_BYTES), 1));
            assert!(outbox.take(request).is_some());
        }
        outbox.offer(Pending::turn("intuition", "x".repeat(NOTE_BYTES), 1));
        assert_eq!(outbox.take(request + 1), None);
        assert!(outbox.spent() <= SESSION_BYTES);
    }
}
