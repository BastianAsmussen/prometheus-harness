//! The environment variables a child process does not inherit.
//!
//! The harness holds the API keys of its providers and of its web tools in its own environment.
//! A shell the model starts, a language server, a hook or an MCP server inherits that
//! environment by default, so a command the model runs, or one a prompt injected into it, could
//! print them or send them away. The controller installs the names once at start; every place
//! that starts a child removes them first, each caller writing
//! `for name in scrub::names() { command.env_remove(name); }`, which both `std` and `tokio`
//! commands take.
//!
//! A variable an MCP server's configuration sets itself (`[mcp.NAME] env`) is applied after, so
//! it still reaches that server.

use std::sync::OnceLock;

static NAMES: OnceLock<Vec<String>> = OnceLock::new();

/// Sets the names to remove, once. Returns whether this call set them: a second call, as in a
/// test that starts the harness twice, changes nothing.
pub fn install(names: Vec<String>) -> bool {
    NAMES.set(names).is_ok()
}

/// The names to remove from a child's environment; empty until [`install`] is called, and when
/// scrubbing is switched off.
#[must_use]
pub fn names() -> &'static [String] {
    NAMES.get().map_or(&[], Vec::as_slice)
}
