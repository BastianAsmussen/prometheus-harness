//! Jupyter notebooks: how `read` shows one, and `notebook_edit`, which changes its cells.
//!
//! A notebook is JSON whose cells hold their source as a list of lines, so `edit` on the raw text
//! would be fragile and a whole-file `write` would have the model retype every output. `read`
//! shows the cells as text, each under a header naming its index and id; `notebook_edit` replaces,
//! inserts or deletes one cell and writes the file back in the form Jupyter writes it (keys
//! sorted, one space of indent, a final newline), so a notebook nobody changed comes back byte
//! for byte and the diff of a change is the cell. `set_outputs` is how a code cell's printed text
//! and run count are refreshed, in the same layout, touching nothing else: re-saving a whole
//! notebook through a library rewrites its metadata and the keys of its markdown cells.

use std::fmt::Write as _;

use futures_util::future::BoxFuture;
use prometheus_agent::{Context, Outcome, Tool};
use prometheus_ai::ToolSpec;
use prometheus_policy::Access;
use serde::Deserialize;
use serde_json::{Map, Value, json};

use crate::files::{Change, check_fresh, lock_for_change, shown, write_stamped};
use crate::parse;

/// The most of one output shown, in bytes: a plot's data or a table can be megabytes.
const OUTPUT_BYTES: usize = 4_000;

/// Whether `path` names a notebook.
pub fn is_notebook(path: &std::path::Path) -> bool {
    path.extension()
        .is_some_and(|extension| extension.eq_ignore_ascii_case("ipynb"))
}

/// A cell's text: Jupyter stores it as a list of lines or as one string.
fn joined(value: &Value) -> String {
    match value {
        Value::String(text) => text.clone(),
        Value::Array(lines) => lines.iter().filter_map(Value::as_str).collect(),
        _ => String::new(),
    }
}

/// `text` cut to [`OUTPUT_BYTES`] at a character boundary, saying how much was left out.
fn clipped(text: &str) -> String {
    if text.len() <= OUTPUT_BYTES {
        return text.to_owned();
    }
    let mut end = OUTPUT_BYTES;
    while !text.is_char_boundary(end) {
        end -= 1;
    }
    format!(
        "{}\n[... {} more bytes of this output left out]",
        &text[..end],
        text.len() - end
    )
}

/// `text` without the colour codes terminals use in tracebacks.
fn plain(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut characters = text.chars().peekable();
    while let Some(character) = characters.next() {
        if character == '\u{1b}' && characters.peek() == Some(&'[') {
            for next in characters.by_ref() {
                if next.is_ascii_alphabetic() {
                    break;
                }
            }
        } else {
            out.push(character);
        }
    }
    out
}

/// One output of a code cell, as text.
fn output_text(output: &Value) -> String {
    match output["output_type"].as_str() {
        Some("stream") => format!(
            "[output · {}]\n{}",
            output["name"].as_str().unwrap_or("stream"),
            clipped(&joined(&output["text"]))
        ),
        Some("error") => {
            let traceback: Vec<String> = output["traceback"]
                .as_array()
                .map(|lines| lines.iter().filter_map(Value::as_str).map(plain).collect())
                .unwrap_or_default();
            format!(
                "[output · error] {}: {}\n{}",
                output["ename"].as_str().unwrap_or("error"),
                output["evalue"].as_str().unwrap_or_default(),
                clipped(&traceback.join("\n"))
            )
        }
        Some(kind @ ("display_data" | "execute_result")) => {
            let data = &output["data"];
            data.get("text/plain").map_or_else(
                || {
                    let kinds: Vec<&str> = data
                        .as_object()
                        .map(|map| map.keys().map(String::as_str).collect())
                        .unwrap_or_default();
                    format!("[output · {kind}] ({} not shown)", kinds.join(", "))
                },
                |text| {
                    let images: Vec<&str> = data
                        .as_object()
                        .map(|map| {
                            map.keys()
                                .map(String::as_str)
                                .filter(|key| key.starts_with("image/"))
                                .collect()
                        })
                        .unwrap_or_default();
                    let mut out = format!("[output · {kind}]\n{}", clipped(&joined(text)));
                    if !images.is_empty() {
                        let _ = write!(out, "\n[{} output not shown]", images.join(", "));
                    }
                    out
                },
            )
        }
        other => format!("[output · {}]", other.unwrap_or("unknown")),
    }
}

/// The cells of the notebook `text` as text, or `None` when it is not one. Each cell sits under a
/// header with its index (from 0) and id, which `notebook_edit` takes to name it.
#[must_use]
pub fn render(text: &str, name: &str) -> Option<String> {
    let notebook: Value = serde_json::from_str(text).ok()?;
    let cells = notebook.get("cells")?.as_array()?;
    let language = notebook["metadata"]["kernelspec"]["language"]
        .as_str()
        .or_else(|| notebook["metadata"]["language_info"]["name"].as_str())
        .unwrap_or("unknown");
    let mut out = format!(
        "Notebook {name} (nbformat {}.{}, {} {}, language {language})\n",
        notebook["nbformat"],
        notebook["nbformat_minor"],
        cells.len(),
        if cells.len() == 1 { "cell" } else { "cells" },
    );
    for (index, cell) in cells.iter().enumerate() {
        out.push('\n');
        let kind = cell["cell_type"].as_str().unwrap_or("unknown");
        let _ = write!(out, "[cell {index} · {kind}");
        if let Some(id) = cell["id"].as_str() {
            let _ = write!(out, " · id={id}");
        }
        if let Some(count) = cell["execution_count"].as_u64() {
            let _ = write!(out, " · run {count}");
        }
        out.push_str("]\n");
        let source = joined(&cell["source"]);
        out.push_str(source.trim_end_matches('\n'));
        out.push('\n');
        if let Some(outputs) = cell["outputs"].as_array() {
            for output in outputs {
                out.push_str(&output_text(output));
                out.push('\n');
            }
        }
    }
    Some(out)
}

/// `source` as Jupyter stores it: a list of lines, each but the last keeping its newline.
fn lines(source: &str) -> Value {
    Value::Array(
        source
            .split_inclusive('\n')
            .map(|line| Value::String(line.to_owned()))
            .collect(),
    )
}

/// `notebook` as Jupyter writes it: keys sorted (a `serde_json` map is), one space of indent, a
/// final newline, text left as it is.
fn written(notebook: &Value) -> Result<String, String> {
    use serde::Serialize as _;
    let mut bytes = Vec::new();
    let formatter = serde_json::ser::PrettyFormatter::with_indent(b" ");
    let mut serializer = serde_json::Serializer::with_formatter(&mut bytes, formatter);
    notebook
        .serialize(&mut serializer)
        .map_err(|error| error.to_string())?;
    bytes.push(b'\n');
    String::from_utf8(bytes).map_err(|error| error.to_string())
}

/// The index of the cell `which` names: its id, else its index from 0.
fn resolve(cells: &[Value], which: &str) -> Result<usize, String> {
    if let Some(index) = cells
        .iter()
        .position(|cell| cell["id"].as_str() == Some(which))
    {
        return Ok(index);
    }
    which
        .trim()
        .parse::<usize>()
        .ok()
        .filter(|&index| index < cells.len())
        .ok_or_else(|| {
            format!(
                "There is no cell `{which}`: the notebook has {} cells, indexed from 0, and ids \
                 are in the headers `read` shows.",
                cells.len()
            )
        })
}

/// A cell id not used yet: eight hex digits from the cell's place and text, the same for the same
/// notebook, so an edit is reproducible.
fn fresh_id(cells: &[Value], seed: &str) -> String {
    let mut salt = 0_u32;
    loop {
        let digest = blake3::hash(format!("{seed}{salt}").as_bytes()).to_hex();
        let id = digest[..8].to_owned();
        if !cells.iter().any(|cell| cell["id"].as_str() == Some(&id)) {
            return id;
        }
        salt += 1;
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Args {
    path: String,
    action: String,
    cell: Option<String>,
    source: Option<String>,
    cell_type: Option<String>,
    outputs: Option<Vec<StreamOutput>>,
    execution_count: Option<u64>,
    #[expect(dead_code, reason = "the review recorder reads it from the raw input")]
    why: Option<String>,
}

/// One text output of a code cell, for `set_outputs`.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct StreamOutput {
    text: String,
    /// `stdout` (default) or `stderr`.
    stream: Option<String>,
}

impl StreamOutput {
    /// The output as Jupyter stores a stream.
    fn value(&self) -> Result<Value, String> {
        let name = self.stream.as_deref().unwrap_or("stdout");
        if !matches!(name, "stdout" | "stderr") {
            return Err(format!(
                "An output's `stream` is stdout or stderr, not `{name}`."
            ));
        }
        Ok(json!({"name": name, "output_type": "stream", "text": lines(&self.text)}))
    }
}

/// What an edit did, for the result.
struct Done {
    notebook: Value,
    said: String,
}

/// Applies `args` to the notebook in `text`.
fn apply(text: &str, args: &Args) -> Result<Done, String> {
    let mut notebook: Value = serde_json::from_str(text)
        .map_err(|error| format!("The file is not valid notebook JSON: {error}."))?;
    let minor = notebook["nbformat_minor"].as_u64().unwrap_or(0);
    let cells = notebook
        .get_mut("cells")
        .and_then(Value::as_array_mut)
        .ok_or("The file has no `cells` list, so it is not a notebook.")?;
    let kind = args.cell_type.as_deref().unwrap_or("code");
    if !matches!(kind, "code" | "markdown" | "raw") {
        return Err(format!(
            "`cell_type` is code, markdown or raw, not `{kind}`."
        ));
    }
    let said = match args.action.as_str() {
        "replace" => {
            let which = args.cell.as_deref().ok_or("`replace` needs `cell`.")?;
            let source = args.source.as_deref().ok_or("`replace` needs `source`.")?;
            let index = resolve(cells, which)?;
            let cell = cells[index]
                .as_object_mut()
                .ok_or("The cell is not an object.")?;
            cell.insert("source".to_owned(), lines(source));
            if args.cell_type.is_some() {
                cell.insert("cell_type".to_owned(), json!(kind));
            }
            if cell.get("cell_type").and_then(Value::as_str) == Some("code") {
                // What the old source printed is not what the new one will: stale output misleads.
                cell.insert("outputs".to_owned(), json!([]));
                cell.insert("execution_count".to_owned(), Value::Null);
            } else {
                cell.remove("outputs");
                cell.remove("execution_count");
            }
            format!("Replaced the source of cell {index}")
        }
        "set_outputs" => {
            let which = args.cell.as_deref().ok_or("`set_outputs` needs `cell`.")?;
            if args.outputs.is_none() && args.execution_count.is_none() {
                return Err("`set_outputs` needs `outputs`, `execution_count`, or both.".to_owned());
            }
            let index = resolve(cells, which)?;
            let cell = cells[index]
                .as_object_mut()
                .ok_or("The cell is not an object.")?;
            if cell.get("cell_type").and_then(Value::as_str) != Some("code") {
                return Err(format!(
                    "Cell {index} is not a code cell: only code cells have outputs, and none is \
                     added to another kind."
                ));
            }
            if let Some(outputs) = &args.outputs {
                let values = outputs
                    .iter()
                    .map(StreamOutput::value)
                    .collect::<Result<Vec<_>, _>>()?;
                cell.insert("outputs".to_owned(), Value::Array(values));
            }
            if let Some(count) = args.execution_count {
                cell.insert("execution_count".to_owned(), json!(count));
            }
            format!("Set the outputs of cell {index}")
        }
        "insert" => {
            let source = args.source.as_deref().ok_or("`insert` needs `source`.")?;
            let at = match args.cell.as_deref() {
                Some(which) => resolve(cells, which)? + 1,
                None => 0,
            };
            let mut cell = Map::new();
            cell.insert("cell_type".to_owned(), json!(kind));
            if minor >= 5 {
                cell.insert(
                    "id".to_owned(),
                    json!(fresh_id(cells, &format!("{at}{source}"))),
                );
            }
            cell.insert("metadata".to_owned(), json!({}));
            cell.insert("source".to_owned(), lines(source));
            if kind == "code" {
                cell.insert("execution_count".to_owned(), Value::Null);
                cell.insert("outputs".to_owned(), json!([]));
            }
            cells.insert(at, Value::Object(cell));
            format!("Inserted a {kind} cell at index {at}")
        }
        "delete" => {
            let which = args.cell.as_deref().ok_or("`delete` needs `cell`.")?;
            let index = resolve(cells, which)?;
            cells.remove(index);
            format!("Deleted cell {index}")
        }
        other => {
            return Err(format!(
                "`action` is replace, insert, delete or set_outputs, not `{other}`."
            ));
        }
    };
    Ok(Done { notebook, said })
}

/// Edits the cells of a Jupyter notebook.
#[derive(Debug, Default)]
pub struct NotebookEdit;

impl Tool for NotebookEdit {
    fn spec(&self) -> ToolSpec {
        ToolSpec {
            name: "notebook_edit".to_owned(),
            description: "Change one cell of a Jupyter notebook (.ipynb) you have read in this \
                          session: `replace` its source, `insert` a cell after another (or at the \
                          start), or `delete` one. Name a cell by the id or index in the headers \
                          `read` shows. A replaced code cell loses its outputs. To refresh \
                          outputs, change only code cells' `outputs` and `execution_count` with \
                          `set_outputs` (text outputs only); never re-save a notebook through \
                          nbformat or json.dump, which rewrites its metadata, markdown cells \
                          and layout. Use this, not edit, for notebooks."
                .to_owned(),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "The notebook, relative to the workspace or absolute."},
                    "action": {"type": "string", "enum": ["replace", "insert", "delete", "set_outputs"]},
                    "cell": {"type": "string", "description": "The cell's id or index from 0. For insert, the cell to insert after; without it the new cell goes first."},
                    "source": {"type": "string", "description": "The cell's new source (replace, insert)."},
                    "cell_type": {"type": "string", "enum": ["code", "markdown", "raw"], "description": "For insert (default code), or to change a replaced cell's type."},
                    "outputs": {
                        "type": "array",
                        "description": "For set_outputs: the code cell's new text outputs, replacing its old ones ([] clears them).",
                        "items": {
                            "type": "object",
                            "properties": {
                                "text": {"type": "string"},
                                "stream": {"type": "string", "enum": ["stdout", "stderr"], "description": "Default stdout."}
                            },
                            "required": ["text"],
                            "additionalProperties": false
                        }
                    },
                    "execution_count": {"type": "integer", "minimum": 0, "description": "For set_outputs: the code cell's run count."},
                    "why": {"type": "string", "description": "One line: why this change, for the user reviewing it."}
                },
                "required": ["path", "action", "why"],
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
        let path = input.get("path").and_then(Value::as_str).unwrap_or("?");
        input
            .get("action")
            .and_then(Value::as_str)
            .map_or_else(|| path.to_owned(), |action| format!("{action} {path}"))
    }

    fn run<'a>(&'a self, input: Value, context: &'a Context) -> BoxFuture<'a, Outcome> {
        Box::pin(async move {
            let args: Args = match parse(self, &input) {
                Ok(args) => args,
                Err(message) => return Outcome::error(message),
            };
            let path = context.resolve(&args.path);
            let display = shown(context, &path);
            if !is_notebook(&path) {
                return Outcome::error(format!(
                    "{display} is not a notebook (.ipynb). Use edit for other files."
                ));
            }
            let _changing = lock_for_change(&path).await;
            let bytes = match tokio::fs::read(&path).await {
                Ok(read) => read,
                Err(error) => {
                    return Outcome::error(format!("Cannot read {display}: {error}."));
                }
            };
            let Ok(text) = String::from_utf8(bytes) else {
                return Outcome::error(format!("{display} is not UTF-8 text."));
            };
            let done = match apply(&text, &args) {
                Ok(done) => done,
                Err(message) => return Outcome::error(format!("{display}: {message}")),
            };
            let new = match written(&done.notebook) {
                Ok(new) => new,
                Err(error) => return Outcome::error(format!("Cannot write {display}: {error}.")),
            };
            if let Err(message) = check_fresh(context, &path, &Change::write(&new)).await {
                return Outcome::error(message);
            }
            match write_stamped(&path, new).await {
                Ok(stamp) => context.record_read(path.clone(), stamp),
                Err(error) => return Outcome::error(format!("Cannot write {display}: {error}.")),
            }
            let cells = done.notebook["cells"].as_array().map_or(0, Vec::len);
            Outcome::ok(format!("{} in {display} ({cells} cells now).", done.said))
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const NOTEBOOK: &str = r##"{
 "cells": [
  {
   "cell_type": "markdown",
   "id": "intro0001",
   "metadata": {},
   "source": [
    "# Title\n",
    "text"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 3,
   "id": "calc00002",
   "metadata": {},
   "outputs": [
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "4\n"
     ]
    },
    {
     "ename": "ValueError",
     "evalue": "bad",
     "output_type": "error",
     "traceback": [
      "\u001b[0;31mValueError\u001b[0m: bad"
     ]
    },
    {
     "data": {
      "image/png": "AAAA",
      "text/plain": [
       "<Figure>"
      ]
     },
     "execution_count": 3,
     "metadata": {},
     "output_type": "execute_result"
    }
   ],
   "source": [
    "print(2 + 2)"
   ]
  }
 ],
 "metadata": {
  "kernelspec": {
   "display_name": "Python 3",
   "language": "python",
   "name": "python3"
  }
 },
 "nbformat": 4,
 "nbformat_minor": 5
}
"##;

    fn args(action: &str, cell: Option<&str>, source: Option<&str>) -> Args {
        Args {
            path: "n.ipynb".to_owned(),
            action: action.to_owned(),
            cell: cell.map(str::to_owned),
            source: source.map(str::to_owned),
            cell_type: None,
            outputs: None,
            execution_count: None,
            why: None,
        }
    }

    #[test]
    fn a_notebook_is_shown_as_cells_with_their_outputs() {
        let shown = render(NOTEBOOK, "n.ipynb").expect("a notebook");
        assert!(
            shown.contains("nbformat 4.5, 2 cells, language python"),
            "{shown}"
        );
        assert!(
            shown.contains("[cell 0 · markdown · id=intro0001]\n# Title\ntext"),
            "{shown}"
        );
        assert!(
            shown.contains("[cell 1 · code · id=calc00002 · run 3]\nprint(2 + 2)"),
            "{shown}"
        );
        assert!(shown.contains("[output · stdout]\n4"), "{shown}");
        assert!(
            shown.contains("[output · error] ValueError: bad\nValueError: bad"),
            "no colour codes: {shown}"
        );
        assert!(
            shown.contains("<Figure>") && shown.contains("image/png output not shown"),
            "{shown}"
        );
        assert!(render("{\"not\": \"a notebook\"}", "x").is_none());
        assert!(render("plain text", "x").is_none());
    }

    #[test]
    fn a_notebook_nobody_changed_is_written_back_byte_for_byte() {
        let notebook: Value = serde_json::from_str(NOTEBOOK).expect("JSON");
        assert_eq!(written(&notebook).expect("written"), NOTEBOOK);
    }

    #[test]
    fn replacing_a_code_cell_clears_what_it_printed() {
        let done = apply(
            NOTEBOOK,
            &args("replace", Some("calc00002"), Some("x = 1\nx")),
        )
        .expect("replaced");
        let cell = &done.notebook["cells"][1];
        assert_eq!(cell["source"], json!(["x = 1\n", "x"]));
        assert_eq!(cell["outputs"], json!([]));
        assert_eq!(cell["execution_count"], Value::Null);
        assert_eq!(
            done.notebook["cells"][0]["id"], "intro0001",
            "the other cell is untouched"
        );
    }

    #[test]
    fn a_cell_is_inserted_after_another_or_first_with_a_fresh_id() {
        let done = apply(NOTEBOOK, &args("insert", Some("0"), Some("more"))).expect("inserted");
        let cells = done.notebook["cells"].as_array().expect("cells");
        assert_eq!(cells.len(), 3);
        assert_eq!(cells[1]["source"], json!(["more"]));
        assert_eq!(cells[1]["cell_type"], "code");
        let id = cells[1]["id"].as_str().expect("an id");
        assert_eq!(id.len(), 8);
        assert!(
            cells
                .iter()
                .enumerate()
                .all(|(i, c)| i == 1 || c["id"] != id)
        );
        let first = apply(NOTEBOOK, &args("insert", None, Some("top"))).expect("inserted");
        assert_eq!(first.notebook["cells"][0]["source"], json!(["top"]));
        let again = apply(NOTEBOOK, &args("insert", None, Some("top"))).expect("inserted");
        assert_eq!(
            first.notebook["cells"][0]["id"], again.notebook["cells"][0]["id"],
            "reproducible"
        );
    }

    #[test]
    fn a_cell_is_deleted_by_id_or_index_and_mistakes_say_what_is_there() {
        let by_id = apply(NOTEBOOK, &args("delete", Some("intro0001"), None)).expect("deleted");
        assert_eq!(by_id.notebook["cells"].as_array().map(Vec::len), Some(1));
        let by_index = apply(NOTEBOOK, &args("delete", Some("1"), None)).expect("deleted");
        assert_eq!(by_index.notebook["cells"][0]["id"], "intro0001");
        let missing = apply(NOTEBOOK, &args("delete", Some("7"), None))
            .err()
            .expect("an error");
        assert!(
            missing.contains("no cell `7`") && missing.contains("2 cells"),
            "{missing}"
        );
        assert!(apply(NOTEBOOK, &args("replace", Some("0"), None)).is_err());
        assert!(apply(NOTEBOOK, &args("shuffle", None, None)).is_err());
        assert!(apply("{}", &args("delete", Some("0"), None)).is_err());
    }

    fn text_output(text: &str) -> StreamOutput {
        StreamOutput {
            text: text.to_owned(),
            stream: None,
        }
    }

    #[test]
    fn a_code_cells_outputs_are_set_in_jupyters_layout_and_nothing_else_moves() {
        let mut set = args("set_outputs", Some("calc00002"), None);
        set.outputs = Some(vec![text_output("5\n6\n")]);
        set.execution_count = Some(7);
        let done = apply(NOTEBOOK, &set).expect("set");
        let cell = &done.notebook["cells"][1];
        assert_eq!(
            cell["outputs"],
            json!([{"name": "stdout", "output_type": "stream", "text": ["5\n", "6\n"]}])
        );
        assert_eq!(cell["execution_count"], 7);
        assert_eq!(
            cell["source"],
            json!(["print(2 + 2)"]),
            "the source is kept"
        );
        let new = written(&done.notebook).expect("written");
        assert!(
            new.contains("   \"outputs\": [\n    {\n     \"name\": \"stdout\",\n     \"output_type\": \"stream\",\n     \"text\": [\n      \"5\\n\","),
            "{new}"
        );
        // Everything outside the cell is byte for byte what it was.
        let before: Value = serde_json::from_str(NOTEBOOK).expect("JSON");
        assert_eq!(done.notebook["cells"][0], before["cells"][0]);
        assert_eq!(done.notebook["metadata"], before["metadata"]);
        assert_eq!(done.notebook["nbformat_minor"], before["nbformat_minor"]);
    }

    #[test]
    fn only_the_given_half_of_a_cells_outputs_changes_and_stderr_is_named() {
        let mut count = args("set_outputs", Some("1"), None);
        count.execution_count = Some(9);
        let done = apply(NOTEBOOK, &count).expect("set");
        assert_eq!(done.notebook["cells"][1]["execution_count"], 9);
        assert_eq!(
            done.notebook["cells"][1]["outputs"]
                .as_array()
                .map(Vec::len),
            Some(3),
            "outputs kept when only the count is given"
        );
        let mut clear = args("set_outputs", Some("1"), None);
        clear.outputs = Some(vec![StreamOutput {
            text: "oops".to_owned(),
            stream: Some("stderr".to_owned()),
        }]);
        let done = apply(NOTEBOOK, &clear).expect("set");
        assert_eq!(done.notebook["cells"][1]["outputs"][0]["name"], "stderr");
        assert_eq!(
            done.notebook["cells"][1]["execution_count"], 3,
            "count kept"
        );
        clear.outputs = Some(vec![]);
        let done = apply(NOTEBOOK, &clear).expect("set");
        assert_eq!(done.notebook["cells"][1]["outputs"], json!([]));
    }

    #[test]
    fn outputs_are_never_added_to_a_markdown_cell() {
        let mut set = args("set_outputs", Some("intro0001"), None);
        set.outputs = Some(vec![text_output("x")]);
        set.execution_count = Some(1);
        let error = apply(NOTEBOOK, &set).err().expect("an error");
        assert!(error.contains("not a code cell"), "{error}");
        let none = args("set_outputs", Some("calc00002"), None);
        assert!(apply(NOTEBOOK, &none).is_err(), "nothing to set");
        let mut bad = args("set_outputs", Some("calc00002"), None);
        bad.outputs = Some(vec![StreamOutput {
            text: "x".to_owned(),
            stream: Some("stdin".to_owned()),
        }]);
        assert!(
            apply(NOTEBOOK, &bad)
                .err()
                .expect("an error")
                .contains("stdout or stderr")
        );
    }
}
