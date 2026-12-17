//! Pure, extraction-friendly kernels for Prometheus.
//!
//! Every function here works on plain enums, bools, integers and slices, with no
//! allocation, I/O, locks or floating point. Production code calls these kernels
//! directly, and Charon/Aeneas can extract them for formal verification.

pub mod decision;
pub mod metrics;
pub mod stray;
pub mod trajectory;
