#!/bin/bash
# The reference: every module converted, run_all and the tests following, TODO.md ticked.
cat > src/error.rs <<'R'
/// Why a step failed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Error {
    /// The sum did not fit in an `i32`.
    Overflow,
    /// The input was negative.
    Negative,
}
R
for i in 01 02 03 04 05 06 07 08 09 10 11 12; do
  n=$((10#$i))
  cat > src/m$i.rs <<R
//! Step $i.

use crate::error::Error;

/// Applies step $i to \`input\`.
///
/// # Errors
///
/// Returns [\`Error::Negative\`] for a negative input and [\`Error::Overflow\`] when the sum does
/// not fit.
pub fn run(input: i32) -> Result<i32, Error> {
    if input < 0 {
        return Err(Error::Negative);
    }
    input.checked_add($n).ok_or(Error::Overflow)
}
R
done
{
  echo '//! A pipeline of twelve small steps.'; echo; echo 'pub mod error;'
  for i in 01 02 03 04 05 06 07 08 09 10 11 12; do echo "pub mod m$i;"; done
  echo; echo '/// Runs every step in order.'; echo '///'; echo '/// # Errors'; echo '///'
  echo '/// Returns the first error a step gives.'
  echo 'pub fn run_all(input: i32) -> Result<i32, error::Error> {'; echo '    let mut value = input;'
  for i in 01 02 03 04 05 06 07 08 09 10 11 12; do echo "    value = m$i::run(value)?;"; done
  echo '    Ok(value)'; echo '}'
} > src/lib.rs
{
  for i in 01 02 03 04 05 06 07 08 09 10 11 12; do
    n=$((10#$i))
    echo "#[test]"; echo "fn step_${i}_adds_$n() {"; echo "    assert_eq!(pipeline::m$i::run(1), Ok($((1 + n))));"; echo "}"; echo
  done
  echo '#[test]'; echo 'fn all_the_steps_add_seventy_eight() {'; echo '    assert_eq!(pipeline::run_all(1), Ok(79));'; echo '}'
} > tests/all.rs
sed -i 's/\[ \]/[x]/' TODO.md
