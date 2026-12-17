#!/bin/bash
# The reference: the signature and the doc test both move to char, so both compile failures go.
cat > src/lib.rs <<'R'
//! Counting occurrences in strings.

/// Counts non-overlapping occurrences of `needle` in `haystack`.
///
/// ```
/// assert_eq!(words::count("abcabc", 'a'), 2);
/// ```
pub fn count(haystack: &str, needle: char) -> usize {
    haystack.matches(needle).count()
}
R
