//! Notices a reply that has fallen into saying the same words over and over.
//!
//! Some models, mostly in their reasoning, repeat a phrase until the output limit stops them.
//! The test is deliberately blunt: a phrase of up to forty words, back to back twenty times and
//! over at least sixty words. A model that keeps rephrasing itself is not caught, nor is text
//! without spaces; what is caught is not deliberation. Lines inside a code fence are not counted,
//! since data and tables repeat for good reason.

use prometheus_ai::StreamEvent;

/// The longest phrase looked for, in words.
const PHRASE: usize = 40;

/// Back-to-back copies of a phrase that make a loop.
const COPIES: u32 = 20;

/// The fewest words a loop covers, so a short phrase needs more copies.
const WORDS: u32 = 60;

/// Watches one stream of text, given in pieces.
#[derive(Debug, Default)]
pub struct Detector {
    /// The word still arriving.
    partial: String,
    /// Hashes of the latest words, newest last.
    recent: Vec<u64>,
    /// For each phrase length, how many words in a row equal the one that far back.
    runs: Vec<u32>,
    fenced: bool,
}

impl Detector {
    /// Takes the next piece of text; `true` once it has looped.
    pub fn push(&mut self, piece: &str) -> bool {
        let mut looped = false;
        for character in piece.chars() {
            if character.is_whitespace() {
                looped |= self.word();
            } else {
                self.partial.push(character);
            }
        }
        looped
    }

    /// Takes the word that just ended.
    fn word(&mut self) -> bool {
        if self.partial.is_empty() {
            return false;
        }
        if self.partial.starts_with("```") {
            self.fenced = !self.fenced;
            self.recent.clear();
            self.runs.clear();
        }
        let hash = {
            use std::hash::{Hash as _, Hasher as _};
            let mut hasher = std::collections::hash_map::DefaultHasher::new();
            self.partial.hash(&mut hasher);
            hasher.finish()
        };
        self.partial.clear();
        if self.fenced {
            return false;
        }
        let mut looped = false;
        self.runs.resize(PHRASE, 0);
        for (length, run) in (1_u32..).zip(&mut self.runs) {
            let back = self
                .recent
                .len()
                .checked_sub(length as usize)
                .map(|index| self.recent[index]);
            *run = if back == Some(hash) {
                run.saturating_add(1)
            } else {
                0
            };
            // A run of `n` words equal to those `length` back is `n / length + 1` copies.
            looped |= *run / length + 1 >= COPIES && run.saturating_add(length) >= WORDS;
        }
        if self.recent.len() == PHRASE {
            self.recent.remove(0);
        }
        self.recent.push(hash);
        looped
    }
}

/// Watches a reply's reasoning and its text, each on its own.
#[derive(Debug, Default)]
pub struct Reply {
    thinking: Detector,
    said: Detector,
}

impl Reply {
    /// The index of the block that `event` shows to have looped, if it does.
    pub fn looped(&mut self, event: &StreamEvent) -> Option<usize> {
        match event {
            StreamEvent::ThinkingDelta { index, text } => {
                self.thinking.push(text).then_some(*index)
            }
            StreamEvent::TextDelta { index, text } => self.said.push(text).then_some(*index),
            _ => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use std::fmt::Write as _;

    use super::*;

    fn loops(text: &str) -> bool {
        Detector::default().push(text)
    }

    #[test]
    fn a_phrase_said_over_and_over_is_a_loop_however_it_arrives() {
        assert!(loops(&"let me check that ".repeat(30)));
        assert!(loops(&"wait ".repeat(80)));
        let mut detector = Detector::default();
        let text = "wait, let me think. ".repeat(30);
        let pieces: Vec<String> = text.chars().map(String::from).collect();
        assert!(pieces.iter().any(|piece| detector.push(piece)));
    }

    #[test]
    fn ordinary_repetition_is_not_a_loop() {
        assert!(!loops(&"let me check that ".repeat(14)));
        assert!(!loops(&"wait ".repeat(59)));
        let mut varied = String::new();
        for n in 0..200 {
            write!(varied, "row {n} is fine. ").expect("written to a string");
        }
        assert!(!loops(&varied));
        assert!(!loops(&format!("```\n{}```\n", "0, 0, 0,\n".repeat(100))));
    }
}
