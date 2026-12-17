#!/bin/bash
# The reference: every boundary the request named is handled.
cat > src/lib.rs <<'R'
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
    let text = text.trim();
    if text.is_empty() {
        return Err(Error::Empty);
    }
    let (start, end) = match text.split_once('-') {
        Some((start, end)) => (start.trim(), Some(end.trim())),
        None => (text, None),
    };
    let start = start.parse().map_err(|_| Error::NotANumber)?;
    let Some(end) = end else {
        return Ok((start, start));
    };
    let end = end.parse().map_err(|_| Error::NotANumber)?;
    if start > end {
        return Err(Error::Backwards);
    }
    Ok((start, end))
}
R
