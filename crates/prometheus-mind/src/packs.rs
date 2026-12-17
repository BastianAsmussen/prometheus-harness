//! Capability packs: optional tools the model enables when it needs them.
//!
//! Keeping rarely used tools out of the default list keeps every request smaller. Enabling a
//! pack is the one change to the prompt prefix the harness makes during a session, so the
//! cache misses once, at that point. The pack's instructions arrive as the `capabilities`
//! result rather than in the system prompt.
//!
//! A pack's tools can be known up front, or loaded when it is enabled, as an MCP server's are:
//! the server starts only when the model asks for it.

use std::fmt::Write as _;
use std::sync::Arc;
use std::time::Duration;

use futures_util::future::BoxFuture;
use prometheus_agent::{Context, Outcome, Tool};
use prometheus_ai::ToolSpec;
use prometheus_policy::Access;
use serde_json::{Value, json};

use crate::{Report, Shared};

/// How long loading a pack's tools may take.
const LOAD_TIMEOUT: Duration = Duration::from_secs(30);

/// Loads a pack's tools, such as by starting an MCP server and listing what it offers.
pub type Loader =
    Arc<dyn Fn() -> BoxFuture<'static, Result<Vec<Arc<dyn Tool>>, String>> + Send + Sync>;

/// A pack's tools.
#[derive(Clone)]
pub enum PackTools {
    /// Known up front.
    Ready(Vec<Arc<dyn Tool>>),
    /// Loaded when the pack is enabled.
    Later(Loader),
}

/// A set of tools enabled together.
#[derive(Clone)]
pub struct Pack {
    /// The name `capabilities` takes.
    pub name: String,
    /// What it is for, in a few words.
    pub summary: String,
    /// How to use it, returned when it is enabled.
    pub instructions: String,
    /// Its tools.
    pub tools: PackTools,
}

/// How a pack stands, for the operator.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PackStatus {
    /// Its name.
    pub name: String,
    /// Whether the agent enabled it.
    pub enabled: bool,
    /// Its tools, when known: up front, or once loaded.
    pub tools: Option<Vec<String>>,
    /// Why it last failed to load.
    pub error: Option<String>,
}

impl Pack {
    /// The tool names, when they are known up front.
    pub(crate) fn names(&self) -> Option<Vec<String>> {
        match &self.tools {
            PackTools::Ready(tools) => Some(tools.iter().map(|tool| tool.spec().name).collect()),
            PackTools::Later(_) => None,
        }
    }
}

/// `capabilities`: list the packs, or enable one.
pub struct Capabilities {
    shared: Arc<Shared>,
    packs: Vec<Pack>,
}

impl Capabilities {
    pub fn new(shared: Arc<Shared>, packs: &[Pack]) -> Self {
        Self {
            shared,
            packs: packs.to_vec(),
        }
    }

    async fn enable(&self, name: &str) -> Outcome {
        let known = self
            .shared
            .state()
            .enabled
            .iter()
            .any(|enabled| enabled == name);
        match enable(&self.shared, &self.packs, name).await {
            Err(reason) => Outcome::error(reason),
            Ok(names) if known => Outcome::ok(format!(
                "`{name}` is already enabled: {}.",
                names.join(", ")
            )),
            Ok(names) => {
                let listed = if names.is_empty() {
                    "no tools".to_owned()
                } else {
                    names
                        .iter()
                        .map(|tool| format!("`{tool}`"))
                        .collect::<Vec<_>>()
                        .join(", ")
                };
                let instructions = self
                    .packs
                    .iter()
                    .find(|pack| pack.name == name)
                    .map(|pack| pack.instructions.clone())
                    .unwrap_or_default();
                Outcome::ok(format!(
                    "Enabled `{name}`; {listed} can be called from your next reply. {instructions}"
                ))
            }
        }
    }

    fn list(&self) -> Outcome {
        let enabled = self.shared.state().enabled.clone();
        let mut text = String::from("Packs:");
        for pack in &self.packs {
            let status = if enabled.contains(&pack.name) {
                "enabled"
            } else {
                "off"
            };
            let tools = pack.names().map_or_else(
                || "tools listed when enabled".to_owned(),
                |names| format!("tools {}", names.join(", ")),
            );
            let _ = write!(
                text,
                "\n- {} ({status}): {}; {tools}",
                pack.name, pack.summary
            );
        }
        Outcome::ok(text)
    }
}

impl Tool for Capabilities {
    fn spec(&self) -> ToolSpec {
        let names: Vec<String> = self
            .packs
            .iter()
            .map(|pack| format!("{} ({})", pack.name, pack.summary))
            .collect();
        ToolSpec {
            name: "capabilities".to_owned(),
            description: format!(
                "Enable an optional tool pack with `enable`, or list them. Packs: {}.",
                names.join("; ")
            ),
            input_schema: json!({
                "type": "object",
                "properties": {"enable": {"type": "string"}},
                "additionalProperties": false
            }),
        }
    }

    /// Not read-only: enabling may start a server, so it runs on its own.
    fn is_read_only(&self, input: &Value) -> bool {
        input.get("enable").is_none()
    }

    fn access(&self, _input: &Value, _context: &Context) -> Result<Access, String> {
        Ok(Access::default())
    }

    fn summary(&self, input: &Value) -> String {
        input
            .get("enable")
            .and_then(Value::as_str)
            .map_or_else(|| "list".to_owned(), |name| format!("enable {name}"))
    }

    fn run<'a>(&'a self, input: Value, _context: &'a Context) -> BoxFuture<'a, Outcome> {
        Box::pin(async move {
            match input.get("enable").and_then(Value::as_str) {
                Some(name) => self.enable(name).await,
                None => self.list(),
            }
        })
    }
}

/// Enables `name`, loading its tools if that has not happened yet, and tells the interface. The
/// names are the pack's tools'. An already enabled pack only says its names.
pub async fn enable(
    shared: &Arc<Shared>,
    packs: &[Pack],
    name: &str,
) -> Result<Vec<String>, String> {
    let Some(pack) = packs.iter().find(|pack| pack.name == name) else {
        let names: Vec<&str> = packs.iter().map(|pack| pack.name.as_str()).collect();
        return Err(format!(
            "No pack is named `{name}`. The packs are: {}.",
            names.join(", ")
        ));
    };
    let known = shared.state().enabled.iter().any(|enabled| enabled == name);
    let names = if let PackTools::Later(loader) = &pack.tools {
        let cached = shared.state().loaded.get(name).cloned();
        let tools = if let Some(tools) = cached {
            tools
        } else {
            let failure = match tokio::time::timeout(LOAD_TIMEOUT, loader()).await {
                Ok(Ok(tools)) => Ok(tools),
                Ok(Err(reason)) => Err(reason),
                Err(_) => Err(format!(
                    "it did not load within {} s",
                    LOAD_TIMEOUT.as_secs()
                )),
            };
            match failure {
                Ok(tools) => tools,
                Err(reason) => {
                    shared
                        .state()
                        .pack_errors
                        .insert(name.to_owned(), reason.clone());
                    return Err(format!("`{name}` could not be loaded: {reason}"));
                }
            }
        };
        let names: Vec<String> = tools.iter().map(|tool| tool.spec().name).collect();
        {
            let mut state = shared.state();
            state.loaded.insert(name.to_owned(), tools);
            state.pack_errors.remove(name);
        }
        names
    } else {
        pack.names().unwrap_or_default()
    };
    if !known {
        shared.state().enabled.push(name.to_owned());
        shared.report(Report::Pack(name.to_owned()));
    }
    Ok(names)
}
