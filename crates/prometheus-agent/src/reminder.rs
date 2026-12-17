//! When a standing reminder, such as the response style or the benchmark tips, is put in front of
//! the model again.
//!
//! A reminder is a note in the conversation, so it is lost when a summary replaces the
//! conversation and falls further behind as the conversation grows. It is due again in either
//! case, and after enough operator requests, however short they were.

/// Where a reminder stands in the conversation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Shown {
    /// It was put in front of the model when the conversation held this many bytes of text.
    At(usize),
    /// The conversation no longer holds it: it is due at the next boundary.
    Lost,
}

/// Whether a reminder is due: it was lost, the conversation grew by `every_bytes` or more since it
/// was shown, or `every_runs` operator requests have gone by.
#[must_use]
pub const fn due(
    shown: Shown,
    weight: usize,
    every_bytes: usize,
    runs: u32,
    every_runs: u32,
) -> bool {
    let grown = match shown {
        Shown::Lost => true,
        Shown::At(at) => weight >= at.saturating_add(every_bytes),
    };
    grown || runs >= every_runs
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_reminder_is_due_when_lost_grown_or_after_enough_requests() {
        assert!(due(Shown::Lost, 0, 10, 0, 5));
        assert!(!due(Shown::At(3), 12, 10, 4, 5));
        assert!(due(Shown::At(3), 13, 10, 4, 5));
        assert!(due(Shown::At(3), 12, 10, 5, 5));
    }
}
