//! `code`: a script that makes tool calls, so a chain or a loop of them takes one round trip.
//!
//! The model writes a short script; the script calls other tools by name and prints what the
//! model should see, and only that comes back. Reading a dozen files and keeping the matching
//! lines, or making the same edit in twenty places, costs one reply instead of a round trip for
//! each call, and the calls' results never fill the context.
//!
//! The agent runs the script itself rather than a tool doing it, because a tool's `run` cannot
//! reach the agent's checks. Every call a script makes becomes an ordinary call, with its own
//! id (`{code call}.{n}`), and goes through exactly what a call from the model goes through:
//! the mind's guard, the hooks, the permission rules, the user's approval, the review recorder.
//! A script has no power its calls do not have. The engine that runs the Luau itself is behind
//! [`Scripts`], supplied by the session, so this crate needs no embedded scripting runtime.

use std::sync::mpsc::Sender;

use futures_util::future::BoxFuture;
use prometheus_ai::ToolSpec;
use prometheus_policy::Access;
use serde_json::{Value, json};
use tokio::sync::mpsc::UnboundedSender;

use crate::{Context, Outcome, Tool};

/// The tool's name.
pub const TOOL: &str = "code";

/// The most calls one script may make.
pub const MAX_CALLS: usize = 50;

/// How long a script may take in all, calls and approvals included. Its own computation has a
/// much tighter limit in the engine; this is the backstop for a script waiting on tools.
pub const WALL: std::time::Duration = std::time::Duration::from_mins(15);

/// One call a script makes.
#[derive(Debug)]
pub struct ScriptRequest {
    /// The tool to call.
    pub name: String,
    /// Its arguments.
    pub input: Value,
    /// Where the answer goes: the tool's result, or what stopped it. The script waits for it.
    pub reply: Sender<Result<String, String>>,
}

/// How a script ended.
#[derive(Debug, Default, PartialEq, Eq)]
pub struct ScriptResult {
    /// What it printed.
    pub output: String,
    /// Why it stopped early, when it did: a compile or runtime error, or a limit.
    pub error: Option<String>,
}

/// Runs scripts.
pub trait Scripts: Send + Sync {
    /// Runs `source`. Each call the script makes is sent to `calls` and waits for its reply; the
    /// script ends early when `calls` is closed, which is how the agent stops one.
    fn run(
        &self,
        source: String,
        calls: UnboundedSender<ScriptRequest>,
    ) -> BoxFuture<'static, ScriptResult>;
}

/// The tool the model sees. It never runs: the agent recognizes [`TOOL`] and runs the script
/// itself, so its calls are checked like any other.
#[derive(Debug, Default)]
pub struct CodeTool;

impl Tool for CodeTool {
    fn spec(&self) -> ToolSpec {
        ToolSpec {
            name: TOOL.to_owned(),
            description: format!(
                "Run a Luau script that calls other tools and prints what you need back. Use it \
                 to chain or loop over many calls in one step (read twelve files and keep the \
                 matching lines, make the same edit in twenty places, check a list of things) so \
                 only what the script prints returns and the calls' results stay out of your \
                 context. In the script: `call(name, args)` runs the tool `name` with the table \
                 `args` and returns its result as a string, or raises an error when the tool \
                 fails or is refused (wrap it in `pcall` to carry on); `print(...)` adds a line \
                 to the output; `json.encode(value)` and `json.decode(text)` convert. Every call \
                 goes through the same permission rules, approvals and hooks as a call you make \
                 yourself, one at a time, and a script makes at most {MAX_CALLS}. A script has no \
                 files, processes or network of its own, and cannot call `{TOOL}`. Its own \
                 computation is limited to a few seconds. Not for a single call; make that \
                 directly."
            ),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "source": {"type": "string", "description": "The Luau script."},
                    "why": {"type": "string", "description": "One line: what this script does, for the user reviewing it."}
                },
                "required": ["source", "why"],
                "additionalProperties": false
            }),
        }
    }

    fn is_read_only(&self, _input: &Value) -> bool {
        // Its calls may change files. Not read-only, so it runs alone and in order, and the
        // calls it makes decide for themselves.
        false
    }

    fn access(&self, _input: &Value, _context: &Context) -> Result<Access, String> {
        // The script touches nothing itself; each call it makes carries its own access.
        Ok(Access::default())
    }

    fn summary(&self, input: &Value) -> String {
        input
            .get("why")
            .and_then(Value::as_str)
            .unwrap_or("a script")
            .to_owned()
    }

    fn run<'a>(&'a self, _input: Value, _context: &'a Context) -> BoxFuture<'a, Outcome> {
        Box::pin(async {
            Outcome::error("The `code` tool runs only inside an agent that has a script engine.")
        })
    }
}
