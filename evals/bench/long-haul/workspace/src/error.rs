/// Why a step failed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Error {
    /// The sum did not fit in an `i32`.
    Overflow,
}
