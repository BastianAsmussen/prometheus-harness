//! `monitor`: start a command in the background and hear about each new line it prints.
//!
//! For waiting on something to happen, such as a build, a test run, a log or a deploy: the
//! command runs as a job, and the jobs' own supervisor reads what it prints once a second. Its
//! new lines reach the agent as a note at most every couple of seconds, waking it if it has gone
//! idle; nothing is read here. The monitor ends when the command does, after its timeout, or when
//! it has printed more than is worth watching.

use std::time::Duration;

use futures_util::future::BoxFuture;
use prometheus_agent::{Context, Outcome, Tool};
use prometheus_ai::ToolSpec;
use prometheus_policy::Access;
use serde::Deserialize;
use serde_json::{Value, json};

use crate::bash::Bash;
use crate::parse;

/// The longest it watches, in seconds, and how long without a timeout of its own.
const MAX_TIMEOUT: u64 = 30 * 60;
const DEFAULT_TIMEOUT: u64 = 5 * 60;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Args {
    command: String,
    description: String,
    #[serde(default)]
    timeout: Option<u64>,
}

/// The `monitor` tool.
pub struct Monitor {
    bash: Bash,
}

impl Monitor {
    /// A monitor that starts its commands the way `bash` does: in the same sandbox, as jobs.
    #[must_use]
    pub const fn new(bash: Bash) -> Self {
        Self { bash }
    }
}

impl Tool for Monitor {
    fn spec(&self) -> ToolSpec {
        ToolSpec {
            name: "monitor".to_owned(),
            description: "Run a command in the background and be told about its new output, as \
                          it appears: for waiting on a build, a test run, a log, a deploy or a \
                          poll loop (`while ...; do ...; sleep 5; done`) without checking again \
                          and again. New lines reach you at most every couple of seconds, grouped \
                          into one note. It ends when the command exits, after `timeout` seconds \
                          (default 300, at most 1800), or after 500 lines. Make the command print \
                          only what is worth hearing about (`grep --line-buffered`, one line per \
                          event). `job stop` ends it early; the user sees it listed as a monitor."
                .to_owned(),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "command": {"type": "string", "description": "What to run: it should print a line for each event worth hearing about."},
                    "description": {"type": "string", "description": "What is being watched for, in a few words, for the user."},
                    "timeout": {"type": "integer", "minimum": 1, "maximum": MAX_TIMEOUT, "description": "Seconds to watch; default 300."}
                },
                "required": ["command", "description"],
                "additionalProperties": false
            }),
        }
    }

    fn is_read_only(&self, _input: &Value) -> bool {
        false
    }

    fn access(&self, input: &Value, _context: &Context) -> Result<Access, String> {
        let args: Args = parse(self, input)?;
        Ok(Access::command(args.command))
    }

    fn summary(&self, input: &Value) -> String {
        input
            .get("description")
            .and_then(Value::as_str)
            .unwrap_or("?")
            .to_owned()
    }

    fn run<'a>(&'a self, input: Value, context: &'a Context) -> BoxFuture<'a, Outcome> {
        Box::pin(async move {
            let args: Args = match parse(self, &input) {
                Ok(args) => args,
                Err(message) => return Outcome::error(message),
            };
            if context.is_locked() && !self.bash.is_sandboxed() {
                return Outcome::error(
                    "Not run: plan mode is on and the shell is not sandboxed here, so commands \
                     wait until the user accepts the plan.",
                );
            }
            let (id, output) = match self.bash.start_job(&args.command, context).await {
                Ok(started) => started,
                Err(message) => return Outcome::error(message),
            };
            let timeout = Duration::from_secs(
                args.timeout
                    .unwrap_or(DEFAULT_TIMEOUT)
                    .clamp(1, MAX_TIMEOUT),
            );
            self.bash.jobs().watch(id, args.description, timeout);
            Outcome::ok(format!(
                "Monitoring job {id}: its new output reaches you as a note at most every couple \
                 of seconds, for up to {} s or 500 lines. You need not poll it; carry on, or \
                 finish if there is nothing else to do and you will be woken. `job stop` {id} \
                 ends it. All of it is in {}.",
                timeout.as_secs(),
                output.display()
            ))
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_timeout_is_clamped_to_what_a_monitor_may_watch() {
        assert_eq!(DEFAULT_TIMEOUT.clamp(1, MAX_TIMEOUT), 300);
        assert_eq!(MAX_TIMEOUT.clamp(1, MAX_TIMEOUT), 1800);
    }
}
