//! The todo list: the agent sends it whole, the user sees it, and it survives compaction.

use std::fmt::Write as _;
use std::sync::Arc;

use futures_util::future::BoxFuture;
use prometheus_agent::{Context, Outcome, Tool};
use prometheus_ai::ToolSpec;
use prometheus_policy::Access;
use serde::Deserialize;
use serde_json::{Value, json};

use crate::{Report, Shared, State};

/// The most items a list may hold.
const MAX_ITEMS: usize = 50;

/// One item.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Todo {
    /// What to do.
    pub text: String,
    /// Where it stands.
    pub status: Status,
}

/// Where an item stands.
///
/// The names models reach for are accepted too: `todo`, `open` and `not_started` are
/// [`Status::Pending`], `in_progress`, `in-progress`, `doing` and
/// `running` are [`Status::Active`], and `completed`, `complete` and `finished` are
/// [`Status::Done`], because rejecting the list teaches nothing and costs a round trip.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Status {
    /// Not started.
    #[serde(
        alias = "todo",
        alias = "open",
        alias = "not_started",
        alias = "not-started"
    )]
    Pending,
    /// Being worked on.
    #[serde(
        alias = "in_progress",
        alias = "in-progress",
        alias = "doing",
        alias = "running"
    )]
    Active,
    /// Finished.
    #[serde(alias = "completed", alias = "complete", alias = "finished")]
    Done,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Input {
    items: Vec<Item>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Item {
    text: String,
    status: Status,
}

fn parse(input: &Value) -> Result<Vec<Todo>, String> {
    let input: Input = serde_json::from_value(input.clone()).map_err(|error| {
        format!(
            "Unusable list: {error}. Send `items`, each with `text` and a `status` of `pending`, \
             `active` or `done`."
        )
    })?;
    if input.items.len() > MAX_ITEMS {
        return Err(format!(
            "The list has {} items; keep it to {MAX_ITEMS} by grouping steps.",
            input.items.len()
        ));
    }
    let todos: Vec<Todo> = input
        .items
        .into_iter()
        .map(|item| Todo {
            text: item.text.trim().to_owned(),
            status: item.status,
        })
        .collect();
    if todos.iter().any(|todo| todo.text.is_empty()) {
        return Err("Every item needs `text`.".to_owned());
    }
    Ok(todos)
}

/// The list as checkbox lines.
pub fn render(todos: &[Todo]) -> String {
    let mut out = String::new();
    for todo in todos {
        let mark = match todo.status {
            Status::Pending => "[ ]",
            Status::Active => "[>]",
            Status::Done => "[x]",
        };
        let _ = writeln!(out, "{mark} {}", todo.text);
    }
    out.trim_end().to_owned()
}

/// Applies a past `todo` call.
pub fn replay(state: &mut State, input: &Value) {
    if let Ok(todos) = parse(input) {
        state.todos = todos;
    }
}

/// `todo`: replace the list.
pub struct TodoTool {
    shared: Arc<Shared>,
}

impl TodoTool {
    pub const fn new(shared: Arc<Shared>) -> Self {
        Self { shared }
    }
}

impl Tool for TodoTool {
    fn spec(&self) -> ToolSpec {
        ToolSpec {
            name: "todo".to_owned(),
            description: "Keep a task list for work with several steps. Send the whole list each \
                          time, each item `pending`, `active` or `done`. The user sees it, and it \
                          survives compaction."
                .to_owned(),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "items": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "text": {"type": "string"},
                                "status": {"type": "string", "enum": ["pending", "active", "done"]}
                            },
                            "required": ["text", "status"],
                            "additionalProperties": false
                        }
                    }
                },
                "required": ["items"],
                "additionalProperties": false
            }),
        }
    }

    fn is_read_only(&self, _input: &Value) -> bool {
        true
    }

    fn access(&self, _input: &Value, _context: &Context) -> Result<Access, String> {
        Ok(Access::default())
    }

    fn summary(&self, input: &Value) -> String {
        parse(input).map_or_else(
            |_| String::new(),
            |todos| {
                let done = todos
                    .iter()
                    .filter(|todo| todo.status == Status::Done)
                    .count();
                format!("{done}/{} done", todos.len())
            },
        )
    }

    fn run<'a>(&'a self, input: Value, _context: &'a Context) -> BoxFuture<'a, Outcome> {
        Box::pin(async move {
            let todos = match parse(&input) {
                Ok(todos) => todos,
                Err(message) => return Outcome::error(message),
            };
            let mut text = if todos.is_empty() {
                "The list is empty.".to_owned()
            } else {
                render(&todos)
            };
            let finished =
                !todos.is_empty() && todos.iter().all(|todo| todo.status == Status::Done);
            let unverified = {
                let mut state = self.shared.state();
                state.todos.clone_from(&todos);
                state.work.unverified.clone()
            };
            // The last item closing is when "done" gets said: so the check comes first.
            if finished && !unverified.is_empty() {
                let _ = write!(
                    text,
                    "\n\nEvery item is done, but {} changed file{} not checked since ({}). Run \
                     the build or tests now, and fix what they find, before you say you are \
                     finished.",
                    unverified.len(),
                    if unverified.len() == 1 {
                        " is"
                    } else {
                        "s are"
                    },
                    unverified.join(", ")
                );
            }
            self.shared.report(Report::Todos(todos));
            Outcome::ok(text)
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_status_names_models_reach_for_are_understood() {
        let parse = |status: &str| {
            parse(&json!({"items": [{"text": "x", "status": status}]})).map(|todos| todos[0].status)
        };
        for (name, status) in [
            ("pending", Status::Pending),
            ("todo", Status::Pending),
            ("active", Status::Active),
            ("in_progress", Status::Active),
            ("in-progress", Status::Active),
            ("doing", Status::Active),
            ("done", Status::Done),
            ("completed", Status::Done),
            ("finished", Status::Done),
        ] {
            assert_eq!(parse(name), Ok(status), "{name}");
        }
        // A name that means none of the three is still refused, with the list that works.
        assert!(parse("blocked").is_err(), "blocked is not a status");
    }
}
