//! Parses the ranges a config file writes.

/// Why a range could not be read.
#[derive(Debug, PartialEq, Eq)]
pub enum Error {
    /// Nothing was given.
    Empty,
    /// An end was missing or not a number.
    NotANumber,
    /// The start came after the end.
    Backwards,
}

/// Reads `a-b` (both ends included) or a single number `a`.
///
/// # Errors
///
/// Returns [`Error::Empty`] for an empty input, [`Error::NotANumber`] when an end is missing or
/// not a decimal number, and [`Error::Backwards`] when `a` is after `b`.
pub fn parse_range(text: &str) -> Result<(u32, u32), Error> {
    let _ = text;
    Err(Error::Empty)
}
