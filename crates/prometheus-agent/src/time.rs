//! How long something took, as every part of the harness says it: the status line, tool calls,
//! jobs, subagents, the activity panel and the timeline.

use std::time::Duration;

/// A duration in hours, minutes and seconds, leaving out what is zero at the front: `42s`,
/// `4m 05s`, `1h 02m 03s`.
#[must_use]
pub fn span(duration: Duration) -> String {
    let seconds = duration.as_secs();
    let (hours, minutes, seconds) = (seconds / 3_600, seconds / 60 % 60, seconds % 60);
    if hours > 0 {
        format!("{hours}h {minutes:02}m {seconds:02}s")
    } else if minutes > 0 {
        format!("{minutes}m {seconds:02}s")
    } else {
        format!("{seconds}s")
    }
}

/// A duration in its two largest units, for things far off such as a limit's reset: `40s`,
/// `12m`, `2h 14m`, `6d 4h`.
#[must_use]
pub fn until(duration: Duration) -> String {
    let seconds = duration.as_secs();
    let (days, hours, minutes) = (seconds / 86_400, seconds / 3_600 % 24, seconds / 60 % 60);
    if days > 0 {
        format!("{days}d {hours}h")
    } else if hours > 0 {
        format!("{hours}h {minutes}m")
    } else if minutes > 0 {
        format!("{minutes}m")
    } else {
        format!("{seconds}s")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn far_times_read_in_their_two_largest_units() {
        assert_eq!(until(Duration::from_secs(40)), "40s");
        assert_eq!(until(Duration::from_secs(725)), "12m");
        assert_eq!(until(Duration::from_mins(134)), "2h 14m");
        assert_eq!(until(Duration::from_hours(148)), "6d 4h");
    }

    #[test]
    fn spans_read_in_hours_minutes_and_seconds() {
        assert_eq!(span(Duration::from_millis(400)), "0s");
        assert_eq!(span(Duration::from_secs(42)), "42s");
        assert_eq!(span(Duration::from_secs(245)), "4m 05s");
        assert_eq!(span(Duration::from_secs(3_723)), "1h 02m 03s");
        assert_eq!(span(Duration::from_hours(25)), "25h 00m 00s");
    }
}
