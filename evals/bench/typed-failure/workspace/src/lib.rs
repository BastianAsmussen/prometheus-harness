//! Counting occurrences in strings.

/// Counts non-overlapping occurrences of `needle` in `haystack`.
///
/// ```
/// assert_eq!(words::count("abcabc", "a"), 2);
/// ```
pub fn count(haystack: &str, needle: &str) -> usize {
    haystack.matches(needle).count()
}
