//! How early the mind steps in.
//!
//! The guardrails and the intuition tips each have thresholds: how many identical calls, how many
//! failures in a row, how many unchecked edits before a nudge. They are fixed numbers that suit a
//! model that mostly gets it right. A model that does not is helped by smaller ones, and that
//! costs nothing: no extra request, only an earlier word. So the numbers are a value the
//! harness chooses per session ([`Strictness::level`]), and their default is exactly what they
//! were before, so a session that asks for nothing changes nothing.

/// The thresholds of the guardrails and the intuition tips.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Strictness {
    /// Times an identical call may return the same result before the next one is stopped.
    pub repeats: usize,
    /// Times a cycle of calls may go round before its next call is stopped.
    pub laps: usize,
    /// Times lines already read may be read again, nothing changed, before the next read of them
    /// is stopped.
    pub rereads: usize,
    /// Calls stopped one after another before the run itself is ended.
    pub halt_after: u32,
    /// Failures in a row of one tool, with the same error, before its next call is stopped.
    pub same_failures: u32,
    /// Failures in a row of one tool, with any errors, before its next call is stopped.
    pub failures: u32,
    /// Files changed since a passing check before the tip about it.
    pub unchecked_edits: usize,
    /// Read-only calls since the last change before the tip about them.
    pub reads: u32,
}

impl Default for Strictness {
    /// What the thresholds always were.
    fn default() -> Self {
        Self {
            repeats: 2,
            laps: 3,
            rereads: 2,
            halt_after: 4,
            same_failures: 3,
            failures: 6,
            unchecked_edits: 4,
            reads: 30,
        }
    }
}

impl Strictness {
    /// The thresholds for a help level, 0 (the default) to 3 (the strictest). Levels above 3
    /// are the strictest.
    ///
    /// Repeating an identical call is not tightened: a call that is repeated and returns
    /// something new (polling a log) is not a loop, and stopping it would be a mistake rather
    /// than help.
    #[must_use]
    pub const fn level(level: u8) -> Self {
        let base = Self {
            repeats: 2,
            laps: 3,
            rereads: 2,
            halt_after: 4,
            same_failures: 3,
            failures: 6,
            unchecked_edits: 4,
            reads: 30,
        };
        match level {
            0 | 1 => base,
            2 => Self {
                laps: 2,
                failures: 5,
                unchecked_edits: 3,
                reads: 20,
                ..base
            },
            _ => Self {
                laps: 2,
                halt_after: 3,
                same_failures: 2,
                failures: 4,
                unchecked_edits: 2,
                reads: 15,
                ..base
            },
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_default_is_what_the_thresholds_always_were() {
        let default = Strictness::default();
        assert_eq!(default.repeats, 2);
        assert_eq!(default.laps, 3);
        assert_eq!(default.same_failures, 3);
        assert_eq!(default.failures, 6);
        assert_eq!(default.unchecked_edits, 4);
        assert_eq!(default.reads, 30);
        assert_eq!(default.rereads, 2);
        assert_eq!(default.halt_after, 4);
    }

    #[test]
    fn levels_zero_and_one_change_nothing_and_each_level_above_is_no_looser() {
        assert_eq!(Strictness::level(0), Strictness::default());
        assert_eq!(Strictness::level(1), Strictness::default());
        let (two, three) = (Strictness::level(2), Strictness::level(3));
        let default = Strictness::default();
        for (looser, stricter) in [(default, two), (two, three)] {
            assert!(stricter.laps <= looser.laps);
            assert!(stricter.same_failures <= looser.same_failures);
            assert!(stricter.failures <= looser.failures);
            assert!(stricter.unchecked_edits <= looser.unchecked_edits);
            assert!(stricter.reads <= looser.reads);
            assert!(stricter.halt_after <= looser.halt_after);
        }
        assert_ne!(two, default);
        assert_ne!(three, two);
        assert_eq!(Strictness::level(9), three);
    }

    #[test]
    fn an_identical_call_is_never_stopped_sooner_than_by_default() {
        for level in 0..=3 {
            assert_eq!(Strictness::level(level).repeats, 2, "level {level}");
        }
    }
}
