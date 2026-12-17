//! `write`: create a file or replace one the model has read.

use futures_util::future::BoxFuture;
use prometheus_agent::{Context, Outcome, Tool};
use prometheus_ai::ToolSpec;
use prometheus_policy::Access;
use serde::Deserialize;
use serde_json::{Value, json};

use crate::files::{Change, check_fresh, lock_for_change, shown, write_stamped};
use crate::parse;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Args {
    path: String,
    content: String,
    #[expect(dead_code, reason = "the review recorder reads it from the raw input")]
    why: Option<String>,
}

/// Creates and overwrites files.
#[derive(Debug, Default)]
pub struct Write;

impl Tool for Write {
    fn spec(&self) -> ToolSpec {
        ToolSpec {
            name: "write".to_owned(),
            description: "Create a file, or replace a whole file you have read in this session. \
                          Missing parent directories are created. For partial changes use edit. \
                          To copy a file use `bash cp`; if you retype one, compare the result \
                          (`diff`, or the byte count this reports) with the source."
                .to_owned(),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Relative to the workspace or absolute."},
                    "content": {"type": "string", "description": "The complete new content."},
                    "why": {"type": "string", "description": "One line: why this change, for the user reviewing it."}
                },
                "required": ["path", "content", "why"],
                "additionalProperties": false
            }),
        }
    }

    fn is_read_only(&self, _input: &Value) -> bool {
        false
    }

    fn access(&self, input: &Value, context: &Context) -> Result<Access, String> {
        let args: Args = parse(self, input)?;
        Ok(Access::write(context.resolve(&args.path)))
    }

    fn summary(&self, input: &Value) -> String {
        input
            .get("path")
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
            let path = context.resolve(&args.path);
            let display = shown(context, &path);
            let _changing = lock_for_change(&path).await;
            let existed = match tokio::fs::metadata(&path).await {
                Ok(metadata) if metadata.is_dir() => {
                    return Outcome::error(format!("{display} is a directory."));
                }
                Ok(_) => true,
                Err(_) => false,
            };
            if existed
                && let Err(message) =
                    check_fresh(context, &path, &Change::write(&args.content)).await
            {
                return Outcome::error(format!("{message} To change part of the file, use edit."));
            }
            if let Some(parent) = path.parent()
                && let Err(error) = tokio::fs::create_dir_all(parent).await
            {
                return Outcome::error(format!(
                    "Cannot create the directory {}: {error}.",
                    shown(context, parent)
                ));
            }
            let lines = args.content.lines().count();
            let bytes = args.content.len();
            match write_stamped(&path, args.content).await {
                Ok(stamp) => context.record_read(path.clone(), stamp),
                Err(error) => return Outcome::error(format!("Cannot write {display}: {error}.")),
            }
            Outcome::ok(format!(
                "{} {display} ({lines} lines, {bytes} bytes).",
                if existed { "Replaced" } else { "Created" },
            ))
        })
    }
}
