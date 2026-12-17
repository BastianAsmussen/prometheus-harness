//! Notes the harness has for the files a call touched.
//!
//! Standing instructions are read once, when a session starts, and go into the system prompt so
//! that its cache holds. A repository's subdirectory can have instructions of its own
//! (`crates/foo/AGENTS.md`) that apply only to the files under it, and a session started at the
//! root never sees them. So after a call has read or written a file, the agent asks a
//! [`PathNotes`] what it has for the places the call touched, and what it answers goes to the
//! model as a note after the results, never into the system prompt.

use std::path::PathBuf;

/// What the harness knows about places in the workspace, asked when a call touches them.
pub trait PathNotes: Send + Sync {
    /// The notes for `touched`, the paths a batch of calls read or wrote: each one a text for the
    /// model. An answer is given once; asking again about the same place returns nothing new
    /// until [`reset`](Self::reset).
    fn notes_for(&self, touched: &[PathBuf]) -> Vec<String>;

    /// Forgets what was given, so it is given again: the conversation was compacted, and a note
    /// the summary no longer carries has to be able to come back.
    fn reset(&self) {}
}
