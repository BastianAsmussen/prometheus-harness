//! Provider-facing schemas for tools owned by the agent crate.

use std::path::PathBuf;
use std::sync::Arc;

use prometheus_agent::{
    Agent, AgentType, Background, CodeTool, Context, ModelChoice, ModelsTool, Spawn, Spawner,
    Subagents, TaskTool, Tool,
};
use serde_json::Value;

struct NoAgents {
    kinds: Vec<AgentType>,
}

impl Spawner for NoAgents {
    fn build(&self, _spawn: &Spawn, _context: Context) -> Result<(Agent, String), String> {
        Err("not used by this schema test".to_owned())
    }

    fn models(&self) -> Vec<ModelChoice> {
        Vec::new()
    }

    fn agent_types(&self) -> Vec<AgentType> {
        self.kinds.clone()
    }

    fn background(&self) -> Option<Arc<dyn Background>> {
        None
    }
}

fn assert_typed_properties(schema: &Value, at: &str) {
    if let Some(properties) = schema.get("properties").and_then(Value::as_object) {
        for (name, property) in properties {
            let path = format!("{at}.properties.{name}");
            assert!(property.get("type").is_some(), "{path} has no type");
            assert_typed_properties(property, &path);
        }
    }
    for key in ["items", "additionalProperties", "not"] {
        if let Some(nested) = schema.get(key).filter(|value| value.is_object()) {
            assert_typed_properties(nested, &format!("{at}.{key}"));
        }
    }
    for key in ["oneOf", "anyOf", "allOf"] {
        for nested in schema
            .get(key)
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
        {
            assert_typed_properties(nested, &format!("{at}.{key}"));
        }
    }
}

fn check(tool: &dyn Tool) {
    let spec = tool.spec();
    assert_typed_properties(&spec.input_schema, &spec.name);
}

#[test]
fn agent_tool_properties_have_types_with_and_without_custom_agents() {
    check(&CodeTool);
    for kinds in [
        Vec::new(),
        vec![AgentType {
            name: "reviewer".to_owned(),
            description: "Reviews code".to_owned(),
            model: None,
            effort: None,
            mode: None,
            tools: None,
            isolated: false,
            deny_commands: Vec::new(),
            deny_paths: Vec::new(),
            brief: "Review".to_owned(),
            path: PathBuf::from("reviewer.md"),
        }],
    ] {
        let spawner: Arc<dyn Spawner> = Arc::new(NoAgents { kinds });
        check(&TaskTool::new(Arc::clone(&spawner), Subagents::default()));
        check(&ModelsTool::new(spawner));
    }
}
