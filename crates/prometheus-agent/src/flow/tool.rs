//! The `flow` tool, and what a host supplies to run flows at all.
//!
//! The agent crate does not know where flows live, who trusts them or where a run keeps its
//! files: that is the host's ([`FlowHost`]). The tool is the model's way in; the slash command and
//! the shell command are the operator's, and all three run the same [`Runner`].

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::sync::Arc;

use futures_util::future::BoxFuture;
use prometheus_policy::Access;
use serde_json::{Value, json};

use super::model::Flow;
use super::run::Runner;
use super::shared::{Options, Trust};
use super::store::{FlowStore, Learn};
use crate::{Context, Event, Outcome, Spawner, Tool};

/// A flow the host can offer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FlowInfo {
    /// Its name.
    pub name: String,
    /// What it is for.
    pub description: String,
    /// Where it comes from: `built in`, `user` or `project`.
    pub source: String,
}

/// A flow read from where it lives, with whether its commands are trusted.
pub struct Loaded {
    /// The flow.
    pub flow: Flow,
    /// Whether it may run its commands.
    pub trust: Trust,
}

/// What the host gives a run.
pub trait FlowHost: Send + Sync {
    /// The flows on offer.
    fn flows(&self) -> Vec<FlowInfo>;

    /// The flow called `name`, read now.
    ///
    /// # Errors
    ///
    /// Says why it cannot be had: no such flow, a file that does not parse.
    fn load(&self, name: &str) -> Result<Loaded, String>;

    /// Builds the agents of a run.
    fn spawner(&self) -> Arc<dyn Spawner>;

    /// Keeps what a run makes.
    fn store(&self) -> Arc<dyn FlowStore>;

    /// Derives lessons from units that went wrong and were put right; `None` learns nothing.
    fn learn(&self) -> Option<Arc<dyn Learn>>;
}

/// What a dry run says about a flow: the parallel waves, the lints and the commands it would run.
///
/// # Errors
///
/// Says what is wrong with the flow or its inputs.
pub fn plan(flow: &Flow, given: &BTreeMap<String, String>) -> Result<String, String> {
    let found = flow.validate();
    if !found.ok() {
        return Err(format!(
            "flow `{}` cannot run:\n  {}",
            flow.name,
            found.errors.join("\n  ")
        ));
    }
    flow.resolve_inputs(given)?;
    let mut text = format!("Flow {} · {}\n", flow.name, flow.description);
    text.push_str("\nWaves (nodes in a wave can run together)\n");
    for (index, wave) in flow.waves().iter().enumerate() {
        let _ = writeln!(text, "  {}. {}", index + 1, wave.join(", "));
    }
    if !found.lints.is_empty() {
        text.push_str("\nLints\n");
        for lint in &found.lints {
            let _ = writeln!(text, "  {lint}");
        }
    }
    let commands = flow.commands();
    if !commands.is_empty() {
        text.push_str("\nCommands it would run\n");
        for command in &commands {
            let _ = writeln!(text, "  {command}");
        }
    }
    Ok(text)
}

/// `flow`: run a flow, or plan one.
pub struct FlowTool {
    host: Arc<dyn FlowHost>,
}

impl FlowTool {
    /// A tool over `host`'s flows.
    #[must_use]
    pub fn new(host: Arc<dyn FlowHost>) -> Self {
        Self { host }
    }
}

/// The inputs a call gives, as strings.
fn inputs(input: &Value) -> Result<BTreeMap<String, String>, String> {
    let Some(given) = input.get("inputs") else {
        return Ok(BTreeMap::new());
    };
    let Value::Object(given) = given else {
        return Err("`inputs` is an object of name: value".to_owned());
    };
    Ok(given
        .iter()
        .map(|(name, value)| {
            (
                name.clone(),
                value
                    .as_str()
                    .map_or_else(|| value.to_string(), str::to_owned),
            )
        })
        .collect())
}

impl Tool for FlowTool {
    fn spec(&self) -> prometheus_ai::ToolSpec {
        let flows = self.host.flows();
        let listed = if flows.is_empty() {
            "none are defined".to_owned()
        } else {
            flows
                .iter()
                .map(|flow| format!("`{}` ({}): {}", flow.name, flow.source, flow.description))
                .collect::<Vec<_>>()
                .join("; ")
        };
        prometheus_ai::ToolSpec {
            name: "flow".to_owned(),
            description: format!(
                "Run a flow: a graph of agents declared in a file. A split cuts the work into \
                 units, each worker does one unit in its own checkout with its own check, a gate \
                 decides which units open, a merge brings them together, and one ship asks the \
                 operator. A unit that fails its check goes back alone, with the evidence, up to \
                 its attempts. It returns a report of what each unit came to. `dry_run` plans it \
                 without calling a model. Flows: {listed}."
            ),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "name": {"type": "string", "description": "The flow to run."},
                    "inputs": {"type": "object", "description": "The flow's inputs, name to value."},
                    "dry_run": {"type": "boolean", "description": "Only validate and show the waves, the lints and the commands."}
                },
                "required": ["name"],
                "additionalProperties": false
            }),
        }
    }

    fn is_read_only(&self, _input: &Value) -> bool {
        false
    }

    fn access(&self, input: &Value, _context: &Context) -> Result<Access, String> {
        input
            .get("name")
            .and_then(Value::as_str)
            .ok_or("Give the flow's `name`.")?;
        inputs(input)?;
        Ok(Access::default())
    }

    fn summary(&self, input: &Value) -> String {
        input
            .get("name")
            .and_then(Value::as_str)
            .unwrap_or("?")
            .to_owned()
    }

    fn run<'a>(&'a self, input: Value, context: &'a Context) -> BoxFuture<'a, Outcome> {
        Box::pin(async move {
            let Some(name) = input.get("name").and_then(Value::as_str) else {
                return Outcome::error("Give the flow's `name`.");
            };
            let given = match inputs(&input) {
                Ok(given) => given,
                Err(why) => return Outcome::error(why),
            };
            let loaded = match self.host.load(name) {
                Ok(loaded) => loaded,
                Err(why) => return Outcome::error(why),
            };
            if input.get("dry_run").and_then(Value::as_bool) == Some(true) {
                return match plan(&loaded.flow, &given) {
                    Ok(text) => Outcome::ok(text),
                    Err(why) => Outcome::error(why),
                };
            }
            let call = context.call.clone().unwrap_or_default();
            let nested = context.nested.clone();
            let sink: super::Sink = Arc::new(move |event: Event| {
                if let Some(nested) = &nested {
                    nested.send((call.clone(), event)).ok();
                }
            });
            let runner = match Runner::new(
                loaded.flow,
                &given,
                self.host.spawner(),
                context.clone(),
                sink,
                self.host.store(),
                self.host.learn(),
                Options {
                    yes: false,
                    trust: loaded.trust,
                },
            ) {
                Ok(runner) => runner,
                Err(why) => return Outcome::error(why),
            };
            let finished = runner.run().await;
            if finished.status.succeeded() {
                Outcome::ok(finished.report)
            } else {
                Outcome::error(finished.report)
            }
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::flow::MemoryStore;
    use crate::flow::testing::{FakeSpawner, context, repo};
    use prometheus_policy::Lanes;

    struct Host {
        flow: Flow,
        spawner: Arc<FakeSpawner>,
    }

    impl FlowHost for Host {
        fn flows(&self) -> Vec<FlowInfo> {
            vec![FlowInfo {
                name: self.flow.name.clone(),
                description: "a test flow".to_owned(),
                source: "project".to_owned(),
            }]
        }

        fn load(&self, name: &str) -> Result<Loaded, String> {
            (name == self.flow.name)
                .then(|| Loaded {
                    flow: self.flow.clone(),
                    trust: Trust::Yes,
                })
                .ok_or_else(|| format!("there is no flow `{name}`"))
        }

        fn spawner(&self) -> Arc<dyn Spawner> {
            Arc::clone(&self.spawner) as _
        }

        fn store(&self) -> Arc<dyn FlowStore> {
            Arc::new(MemoryStore::default())
        }

        fn learn(&self) -> Option<Arc<dyn Learn>> {
            None
        }
    }

    fn tiny() -> Flow {
        toml::from_str::<Flow>(
            "[nodes.hello]\nkind = \"code\"\ncommand = \"echo hi\"\ncwd = \"workspace\"\n",
        )
        .expect("flow")
        .named("tiny")
    }

    #[test]
    fn the_description_lists_the_flows_on_offer_and_the_schema_takes_a_name() {
        let tool = FlowTool::new(Arc::new(Host {
            flow: tiny(),
            spawner: Arc::new(FakeSpawner::new()),
        }));
        let spec = tool.spec();
        assert_eq!(spec.name, "flow");
        assert!(
            spec.description.contains("`tiny` (project): a test flow"),
            "{}",
            spec.description
        );
        assert_eq!(spec.input_schema["required"], json!(["name"]));
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn a_dry_run_plans_without_calling_a_model_and_a_run_reports() {
        let dir = repo();
        let spawner = Arc::new(FakeSpawner::new());
        spawner.script("code:hello", Vec::new());
        let tool = FlowTool::new(Arc::new(Host {
            flow: tiny(),
            spawner: Arc::clone(&spawner),
        }));
        let ctx = context(dir.path(), Lanes::default(), None);
        let planned = tool
            .run(json!({"name": "tiny", "dry_run": true}), &ctx)
            .await;
        assert!(!planned.is_error, "{}", planned.content);
        assert!(
            planned.content.contains("1. hello") && planned.content.contains("echo hi"),
            "{}",
            planned.content
        );
        assert!(spawner.model("code:hello").is_none(), "no agent was built");

        let ran = tool.run(json!({"name": "tiny"}), &ctx).await;
        assert!(!ran.is_error, "{}", ran.content);
        assert!(
            ran.content.starts_with("Flow tiny · run "),
            "{}",
            ran.content
        );
        assert!(ran.content.contains("done"), "{}", ran.content);
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn a_bad_call_is_an_error_the_model_can_act_on() {
        let dir = repo();
        let tool = FlowTool::new(Arc::new(Host {
            flow: tiny(),
            spawner: Arc::new(FakeSpawner::new()),
        }));
        let ctx = context(dir.path(), Lanes::default(), None);
        let missing = tool.run(json!({"name": "nope"}), &ctx).await;
        assert!(
            missing.is_error && missing.content.contains("no flow `nope`"),
            "{}",
            missing.content
        );
        let wrong = tool
            .run(json!({"name": "tiny", "inputs": {"x": 1}}), &ctx)
            .await;
        assert!(
            wrong.is_error && wrong.content.contains("no input `x`"),
            "{}",
            wrong.content
        );
    }
}
