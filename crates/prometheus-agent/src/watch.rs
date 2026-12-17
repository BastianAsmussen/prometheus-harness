//! A small observation interface between the agent loop and a response-style watcher.
//!
//! The implementation lives in the binary, which may use model profiles and a knowledge bank;
//! the agent sees only text boundaries and a bounded stop refusal. Deltas arrive live, while
//! reminders and repairs can be added only where a complete request has not begun.

/// Which output stream produced a delta.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Stream {
    /// The reply shown to the operator.
    Text,
    /// The model's visible reasoning.
    Thinking,
}

/// A legal place to add a reminder before a request.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Boundary {
    /// Between two model replies in one operator turn.
    Round,
    /// Immediately after a new operator prompt.
    Prompt,
}

/// The end of one model reply.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ReplyEnd {
    /// Tool calls made by the reply.
    pub tool_calls: usize,
    /// Whether the agent would otherwise stop on this reply.
    pub is_final: bool,
}

/// What the watcher asks the agent to do with a completed reply.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum WatchVerdict {
    /// Leave the turn alone.
    Pass,
    /// Add context without requiring another reply.
    Note(String),
    /// Regenerate a final reply through the bounded stop-refusal path.
    Repair(String),
}

/// Observes output and supplies style reminders at legal request boundaries.
pub trait Watch: Send {
    /// Records a live text or reasoning delta. This must stay cheap and never call a model.
    fn delta(&mut self, kind: Stream, text: &str);

    /// Closes a reply and returns any immediate action.
    fn reply_end(&mut self, end: ReplyEnd) -> WatchVerdict;

    /// Returns a reminder due before the next request at `at`.
    fn due(&mut self, at: Boundary) -> Option<String>;

    /// Starts an operator turn.
    fn user_turn(&mut self, _text: &str) {}

    /// Re-arms a reminder after the conversation was replaced by a summary.
    fn compacted(&mut self) {}
}
