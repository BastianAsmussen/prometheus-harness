//! Core built-in tools for the evaluation harness: `read`, `write`, `edit`, `grep`, `glob`,
//! `bash`, `job`, `monitor` and `notebook`. Web, desktop, datasource, Discord and other session
//! plugins are intentionally absent.

mod bash;
mod coerce;
mod confine;
pub mod edit;
mod files;
mod habits;
mod jobs;
mod monitor;
mod notebook;
mod pdf;
mod read;
mod search;
mod sockets;
mod write;

use std::fmt::Write as _;
use std::sync::Arc;

use prometheus_agent::Tool;
use serde::de::DeserializeOwned;
use serde_json::Value;

pub use bash::{Bash, Sandbox};
pub use edit::Edit;
pub use jobs::{
    JobInfo, JobTool, Jobs, Kind as JobKind, State as JobState, describe as describe_job,
};
pub use monitor::Monitor;
pub use notebook::NotebookEdit;
pub use read::{MAX_FILE_BYTES, Read};
pub use search::{
    Found, Glob, Grep, Hit, SEARCH_WITHIN, mention_files, search_hits, search_hits_within,
    top_level_files, workspace_files,
};
pub use sockets::{NIX_DAEMON, Sockets};
pub use write::Write;

/// The core tool registry used by evaluation runs.
#[must_use]
pub fn core_tools(bash: Bash) -> Vec<Arc<dyn Tool>> {
    let jobs = bash.jobs();
    let sockets = bash.sockets();
    let monitor = Monitor::new(bash.clone());
    vec![
        Arc::new(Read),
        Arc::new(Grep),
        Arc::new(Glob),
        Arc::new(Edit),
        Arc::new(Write),
        Arc::new(NotebookEdit),
        Arc::new(bash),
        Arc::new(jobs.tool_with_sockets(sockets)),
        Arc::new(monitor),
    ]
}

/// The built-in tools with `bash` as configured and no extras.
#[must_use]
pub fn builtin(bash: Bash) -> Vec<Arc<dyn Tool>> {
    core_tools(bash)
}

/// Parses a tool's arguments, with an error the model can act on: a near miss against the names
/// the tool's own schema declares is named, so `file` becomes `path` instead of the model
/// reading a bare serde message and guessing.
///
/// Arguments that do not parse are first read against the schema, which repairs their form
/// (`"limit": "20"` for an integer, a list sent as a string of JSON); see [`coerce`]. The error,
/// when there still is one, is for the arguments as the model sent them.
fn parse<T: DeserializeOwned>(tool: &dyn Tool, input: &Value) -> Result<T, String> {
    let error = match serde_json::from_value(input.clone()) {
        Ok(parsed) => return Ok(parsed),
        Err(error) => error,
    };
    let spec = tool.spec();
    if let Some(fixed) = coerce::coerce(input, &spec.input_schema)
        && let Ok(parsed) = serde_json::from_value(fixed)
    {
        return Ok(parsed);
    }
    let names: Vec<String> = spec.input_schema["properties"]
        .as_object()
        .map(|properties| properties.keys().cloned().collect())
        .unwrap_or_default();
    let tool_name = spec.name.as_str();
    let mut message = format!("Invalid arguments for `{tool_name}`: {error}.");
    if !names.is_empty() {
        let asked: Vec<&str> = input
            .as_object()
            .map(|object| object.keys().map(String::as_str).collect())
            .unwrap_or_default();
        let meant: Vec<&str> = asked
            .iter()
            .filter(|asked| !names.iter().any(|name| name == *asked))
            .flat_map(|asked| prometheus_agent::nearest(asked, names.iter().map(String::as_str)))
            .collect();
        if !meant.is_empty() {
            let _ = write!(
                message,
                " Perhaps {} is meant: {}.",
                if meant.len() == 1 {
                    "this name"
                } else {
                    "these names"
                },
                meant.join(", ")
            );
        }
    }
    Err(message)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde::Deserialize;

    #[derive(Deserialize, Debug, PartialEq)]
    struct Timed {
        command: String,
        timeout: Option<u64>,
        #[serde(default)]
        background: bool,
    }

    #[test]
    fn arguments_spelt_as_strings_are_repaired_against_the_tools_own_schema() {
        let bash = Bash::new(None);
        let parsed = parse::<Timed>(
            &bash,
            &serde_json::json!({"command": "ls", "timeout": "30", "background": "true"}),
        )
        .expect("the digits and the word are read as what the schema says");
        assert_eq!(
            parsed,
            Timed {
                command: "ls".to_owned(),
                timeout: Some(30),
                background: true,
            }
        );
        let error = parse::<Timed>(
            &bash,
            &serde_json::json!({"command": "ls", "timeout": "soon"}),
        )
        .expect_err("not a number");
        assert!(error.contains("Invalid arguments for `bash`"), "{error}");
        assert!(error.contains("soon"), "{error}");
    }

    #[test]
    fn a_near_miss_argument_is_named_for_any_tool_with_a_schema() {
        let bash = Bash::new(None);
        let error = parse::<Timed>(&bash, &serde_json::json!({"commands": "ls"}))
            .expect_err("the argument is named wrongly");
        assert!(error.starts_with("Invalid arguments for `bash`"), "{error}");
        assert!(
            error.contains("Perhaps this name is meant: command"),
            "{error}"
        );
    }
}
