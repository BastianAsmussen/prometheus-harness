//! `edit`: replace an exact string in a file the model has read.

use std::fmt::Write as _;

use futures_util::future::BoxFuture;
use prometheus_agent::{Context, Outcome, Tool};
use prometheus_ai::ToolSpec;
use prometheus_policy::Access;
use serde::Deserialize;
use serde_json::{Value, json};

use crate::files::{
    Change, check_fresh_bytes, lock_for_change, shown, write_atomic, write_stamped,
};
use crate::parse;

/// Lines of context shown around an edit.
const CONTEXT: usize = 3;
/// Most lines of the edited region shown back.
const MAX_SHOWN: usize = 30;
/// The line a report starts with: the file line the replaced text sat at.
///
/// A preview numbers the change's rows from it, as an editor does.
/// same prefix before it draws the rows; `the_at_line_prefix` test keeps the two in step. The
/// rest of the report is prose for the model.
pub const AT_LINE: &str = "at line ";

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Args {
    path: String,
    old_string: String,
    new_string: String,
    #[serde(default)]
    replace_all: bool,
    #[expect(dead_code, reason = "the review recorder reads it from the raw input")]
    why: Option<String>,
}

/// Replaces exact text in files.
#[derive(Debug, Default)]
pub struct Edit;

impl Tool for Edit {
    fn spec(&self) -> ToolSpec {
        ToolSpec {
            name: "edit".to_owned(),
            description: "Replace exact text in a file. `old_string` must match the file exactly, \
                          including indentation, and without the `N<tab>` line-number prefix that \
                          read shows. It must occur once, unless `replace_all` is true. A file you \
                          have not read in this session is edited only when `old_string` matches \
                          it exactly once and `replace_all` is off; otherwise read it first."
                .to_owned(),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Relative to the workspace or absolute."},
                    "old_string": {"type": "string", "description": "The exact text to replace; include enough lines to make it unique."},
                    "new_string": {"type": "string", "description": "The replacement text."},
                    "replace_all": {"type": "boolean", "description": "Replace every occurrence. Default false."},
                    "why": {"type": "string", "description": "One line: why this change, for the user reviewing it."}
                },
                "required": ["path", "old_string", "new_string", "why"],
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
            if crate::notebook::is_notebook(&path) {
                return Outcome::error(format!(
                    "{display} is a notebook: change its cells with notebook_edit, which keeps the \
                     file valid and drops the outputs of a cell it replaces."
                ));
            }
            let _changing = lock_for_change(&path).await;
            if tokio::fs::metadata(&path).await.is_err() {
                return Outcome::error(format!(
                    "{display} does not exist. Use write to create a file."
                ));
            }
            // The same guard `read` has: a FIFO would block here for ever, and a huge file is
            // not something to load whole just to edit a line of it.
            let meta = match tokio::fs::metadata(&path).await {
                Ok(meta) => meta,
                Err(error) => return Outcome::error(format!("Cannot read {display}: {error}.")),
            };
            if !meta.is_file() {
                return Outcome::error(format!(
                    "{display} is not a regular file; edit changes files only."
                ));
            }
            if meta.len() > crate::read::MAX_FILE_BYTES {
                return Outcome::error(format!(
                    "{display} is {} bytes, over the {} byte limit; use write, or a narrower tool.",
                    meta.len(),
                    crate::read::MAX_FILE_BYTES
                ));
            }
            let unread = context.read_hash(&path).is_none();
            // One read serves the freshness check, the edit and the comparison.
            let bytes = match tokio::fs::read(&path).await {
                Ok(bytes) => bytes,
                Err(error) => return Outcome::error(format!("Cannot read {display}: {error}.")),
            };
            if !unread
                && let Err(message) = check_fresh_bytes(
                    context,
                    &path,
                    &bytes,
                    &Change::edit(&args.old_string, &args.new_string),
                )
            {
                return Outcome::error(message);
            }
            let Ok(text) = String::from_utf8(bytes) else {
                return Outcome::error(format!(
                    "{display} is not valid UTF-8 text; edit cannot change it. write replaces the whole file, and \
                     bash can convert it."
                ));
            };
            // A file never read: the text it was asked to change is the proof it was known. Exactly
            // once, as written, and not everywhere: anything looser needs the read.
            if unread && let Some(why) = unproven(&text, &args) {
                return Outcome::error(format!(
                    "{display} has not been read in this session, and {why}. Read it first, so the \
                     change is based on its current content."
                ));
            }
            let (updated, report) = match apply(&text, &args) {
                Ok(edited) => edited,
                Err(message) => return Outcome::error(format!("{display}: {message}")),
            };
            // An edit that proved only its own text does not make the file read: a later write over
            // it must still be based on a read. The stamp is made of the text just written, while
            // the write waits for the disk.
            if unread {
                if let Err(error) = write_atomic(&path, updated.as_bytes()).await {
                    return Outcome::error(format!("Cannot write {display}: {error}."));
                }
            } else {
                match write_stamped(&path, updated).await {
                    Ok(stamp) => context.record_read(path.clone(), stamp),
                    Err(error) => {
                        return Outcome::error(format!("Cannot write {display}: {error}."));
                    }
                }
            }
            Outcome::ok(format!("Edited {display}: {report}"))
        })
    }
}

/// Why an edit of a file that was never read cannot go ahead on its own text, or `None` when
/// `old_string` is in the file exactly once as written and `replace_all` is off.
fn unproven(text: &str, args: &Args) -> Option<String> {
    // An empty old_string matches everywhere (`len + 1` places), which would otherwise be
    // reported as naming no one place; it is a missing argument, not an ambiguous one.
    if args.old_string.is_empty() {
        return Some(
            "old_string is empty. To create a file, use write; to insert text, name what it goes \
             next to."
                .to_owned(),
        );
    }
    if args.replace_all {
        return Some("replace_all needs a read to know what it replaces".to_owned());
    }
    match text.matches(args.old_string.as_str()).count() {
        1 => None,
        0 => Some("old_string is not in it exactly as written".to_owned()),
        count => Some(format!(
            "old_string occurs {count} times, so it names no one place"
        )),
    }
}

/// Why an edit whose two strings are equal changes nothing, and where the text already sits.
///
/// It is not a mistake to retry: the file is as it was asked to be. Its line is named the way
/// every other report names one, so no preview has to count from the top of a change.
fn unchanged(text: &str, old: &str) -> String {
    text.find(old).map_or_else(
        || {
            "old_string and new_string are identical, so nothing would change; the file does not \
             hold that text."
                .to_owned()
        },
        |at| {
            format!(
                "old_string and new_string are identical, so nothing would change: the text is \
                 already at line {}.",
                line_of(text, at)
            )
        },
    )
}

/// Applies the edit to `text` and returns the new text and a report for the model.
fn apply(text: &str, args: &Args) -> Result<(String, String), String> {
    if args.old_string.is_empty() {
        return Err("old_string is empty. To create a file, use write.".to_owned());
    }
    if args.old_string == args.new_string {
        return Err(unchanged(text, &args.old_string));
    }
    let (old, new) = match text.matches(args.old_string.as_str()).count() {
        // The model writes `\n`; match a file with CRLF line endings in its own style.
        0 if text.contains("\r\n") && !args.old_string.contains('\r') => (
            args.old_string.replace('\n', "\r\n"),
            args.new_string.replace('\n', "\r\n"),
        ),
        _ => (args.old_string.clone(), args.new_string.clone()),
    };
    let exact: Vec<(usize, usize)> = text
        .match_indices(old.as_str())
        .map(|(at, found)| (at, at + found.len()))
        .collect();
    // A model types straight quotes where a file has curly ones, and keeps or drops trailing
    // spaces it cannot see. Text that matches once ignoring only those is the text it meant.
    // Indentation is never ignored: it can change what a file means.
    let (spans, new, lenient) = if exact.is_empty() {
        let mut found = lenient_spans(text, &args.old_string);
        if found.is_empty() {
            found = lenient_line_spans(text, &args.old_string);
        }
        if found.is_empty() {
            return Err(no_match(text, &args.old_string));
        }
        let mut new = restyled(
            &text[found[0].0..found[0].1],
            &args.old_string,
            &args.new_string,
        );
        if text.contains("\r\n") && !new.contains('\r') {
            new = new.replace('\n', "\r\n");
        }
        (found, new, true)
    } else {
        // A one-line match inside a CRLF file, replaced by several lines: the new lines end
        // as the file's do, or the file ends up with both kinds.
        let lined = if !old.contains('\n') && text.contains("\r\n") && !new.contains('\r') {
            new.replace('\n', "\r\n")
        } else {
            new
        };
        (exact, lined, false)
    };
    if spans.len() > 1 && !args.replace_all {
        let lines: Vec<String> = spans
            .iter()
            .take(10)
            .map(|&(at, _)| line_of(text, at).to_string())
            .collect();
        return Err(format!(
            "old_string occurs {} times (at lines {}). Include more surrounding lines to pick \
             one, or set replace_all to change all of them.",
            spans.len(),
            lines.join(", ")
        ));
    }
    let mut updated = String::with_capacity(text.len() + new.len());
    let mut copied = 0;
    for &(start, end) in &spans {
        updated.push_str(&text[copied..start]);
        updated.push_str(&new);
        copied = end;
    }
    updated.push_str(&text[copied..]);
    let first = spans[0].0;
    let first_line = line_of(text, first);
    let changed_lines = new.lines().count().max(1);
    let mut report = if spans.len() == 1 {
        format!("replaced 1 occurrence at line {first_line}.")
    } else {
        format!(
            "replaced {} occurrences; the first is at line {first_line}.",
            spans.len()
        )
    };
    // The machine-readable half: a transcript draws the change's diff numbered from the file, and
    // this is the only place that knows where the old text was. Before the prose, so a model
    // reading the report sees the line first and the echo of the result last.
    report.insert_str(0, &format!("{AT_LINE}{first_line}\n"));
    if lenient {
        report.push_str(
            " old_string matched once the file's curly quotes and trailing spaces were ignored; \
             the file's own text was replaced.",
        );
    }
    let from = first_line.saturating_sub(CONTEXT).max(1);
    let to = (first_line + changed_lines + CONTEXT - 1).min(from + MAX_SHOWN - 1);
    // Where the show starts, so a preview can number its lines from the file and not from one.
    let _ = writeln!(report, " The result, from line {from}:");
    for (number, line) in updated.lines().enumerate().take(to).skip(from - 1) {
        let _ = writeln!(report, "{}\t{line}", number + 1);
    }
    Ok((updated, report))
}

/// `c` as the plain character a model types for it: straight quotes for curly ones, a hyphen for
/// a dash, a space for a no-break space.
const fn plain(c: char) -> char {
    match c {
        '\u{2018}' | '\u{2019}' | '\u{201a}' | '\u{201b}' => '\'',
        '\u{201c}' | '\u{201d}' | '\u{201e}' | '\u{201f}' => '"',
        '\u{2013}' | '\u{2014}' => '-',
        '\u{a0}' | '\u{2009}' | '\u{202f}' => ' ',
        other => other,
    }
}

/// Where `old` occurs in `text` when look-alike characters count as equal, as byte ranges.
fn lenient_spans(text: &str, old: &str) -> Vec<(usize, usize)> {
    let needle: Vec<char> = old.chars().map(plain).collect();
    let hay: Vec<(usize, char)> = text.char_indices().map(|(at, c)| (at, plain(c))).collect();
    let mut spans = Vec::new();
    let mut at = 0;
    while at + needle.len() <= hay.len() {
        let window = &hay[at..at + needle.len()];
        if window.iter().map(|&(_, c)| c).eq(needle.iter().copied()) {
            let end = hay
                .get(at + needle.len())
                .map_or(text.len(), |&(start, _)| start);
            spans.push((window[0].0, end));
            at += needle.len();
        } else {
            at += 1;
        }
    }
    spans
}

/// `line` without trailing spaces or a carriage return, with look-alikes made plain.
fn lenient_line(line: &str) -> String {
    line.trim_end_matches([' ', '\t', '\r', '\u{a0}'])
        .chars()
        .map(plain)
        .collect()
}

/// Where `old`'s lines occur in `text` as whole lines, ignoring trailing spaces and look-alike
/// characters, as byte ranges. The range ends before the last line's newline unless `old` ends
/// with one.
fn lenient_line_spans(text: &str, old: &str) -> Vec<(usize, usize)> {
    let ends_with_newline = old.ends_with('\n');
    let wanted: Vec<String> = old
        .strip_suffix('\n')
        .unwrap_or(old)
        .split('\n')
        .map(lenient_line)
        .collect();
    let mut lines = Vec::new();
    let mut at = 0;
    for line in text.split_inclusive('\n') {
        lines.push((at, line));
        at += line.len();
    }
    let mut spans = Vec::new();
    let mut index = 0;
    while index + wanted.len() <= lines.len() {
        let window = &lines[index..index + wanted.len()];
        let same = window
            .iter()
            .zip(&wanted)
            .all(|(&(_, line), want)| lenient_line(line.trim_end_matches('\n')) == *want);
        if same {
            let (start, _) = window[0];
            let &(last_start, last) = &window[window.len() - 1];
            let end = last_start
                + if ends_with_newline {
                    last.len()
                } else {
                    last.trim_end_matches('\n').trim_end_matches('\r').len()
                };
            spans.push((start, end));
            index += wanted.len();
        } else {
            index += 1;
        }
    }
    spans
}

/// `new` in the file's quote style: when the file's text has curly quotes where the model typed
/// straight ones, the quotes it adds are curly too, so an edit does not leave a mixed file.
fn restyled(found: &str, old: &str, new: &str) -> String {
    let curly = |text: &str| {
        text.chars()
            .any(|c| plain(c) != c && matches!(plain(c), '\'' | '"'))
    };
    if !curly(found) || curly(old) {
        return new.to_owned();
    }
    let mut out = String::with_capacity(new.len());
    let mut before: Option<char> = None;
    for c in new.chars() {
        out.push(match c {
            '\'' => '\u{2019}',
            '"' if before.is_none_or(|b| b.is_whitespace() || "([{".contains(b)) => '\u{201c}',
            '"' => '\u{201d}',
            other => other,
        });
        before = Some(c);
    }
    out
}

/// The 1-based line containing byte `at`.
fn line_of(text: &str, at: usize) -> usize {
    text[..at].matches('\n').count() + 1
}

/// Explains a failed match and points at the most likely intended text.
fn no_match(text: &str, old: &str) -> String {
    // Some of the lines carrying the prefix is enough: a mixed copy (a paste that caught only
    // part of the numbered text) is still a numbered copy, not a whitespace problem.
    let prefixed = old
        .lines()
        .filter(|line| !line.trim().is_empty())
        .any(|line| {
            let line = line.trim_start();
            let digits = line.chars().take_while(char::is_ascii_digit).count();
            digits > 0 && line[digits..].starts_with('\t')
        });
    if prefixed {
        return "old_string not found. It starts with the line-number prefixes that read shows; \
                remove the `N<tab>` from each line."
            .to_owned();
    }
    let Some(first) = old.lines().map(str::trim).find(|line| !line.is_empty()) else {
        return "old_string not found; it contains only whitespace.".to_owned();
    };
    if let Some((number, line)) = text
        .lines()
        .enumerate()
        .find(|(_, line)| line.trim() == first)
    {
        return format!(
            "old_string not found. Line {} has the same text with different indentation or \
             whitespace: `{}`. Copy the text exactly as read shows it.",
            number + 1,
            line
        );
    }
    // Compare identifiers and numbers, not whitespace-separated words, so `f(x)` and `f(y)`
    // count as similar.
    let tokens = |line: &'_ str| -> Vec<String> {
        line.split(|c: char| !c.is_alphanumeric() && c != '_')
            .filter(|token| !token.is_empty())
            .map(str::to_owned)
            .collect()
    };
    let words = tokens(first);
    let best = text
        .lines()
        .enumerate()
        .map(|(number, line)| {
            let theirs = tokens(line);
            let shared = words.iter().filter(|word| theirs.contains(word)).count();
            (shared, number, line)
        })
        .max_by_key(|&(shared, number, _)| (shared, std::cmp::Reverse(number)));
    match best {
        Some((shared, number, line)) if shared * 2 >= words.len() && shared > 0 => format!(
            "old_string not found. The closest line is {}: `{}`. The file may have changed; read \
             it again and copy the text exactly.",
            number + 1,
            line.trim()
        ),
        _ => "old_string not found, and no line resembles its first line. Read the file again \
              and copy the text exactly."
            .to_owned(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn args(old: &str, new: &str, replace_all: bool) -> Args {
        Args {
            path: "f".to_owned(),
            old_string: old.to_owned(),
            new_string: new.to_owned(),
            replace_all,
            why: None,
        }
    }

    const SOURCE: &str = "fn main() {\n    let x = 1;\n    println!(\"{x}\");\n}\n";

    #[test]
    fn replaces_a_unique_match_and_shows_the_result() {
        let (updated, report) =
            apply(SOURCE, &args("let x = 1;", "let x = 2;", false)).expect("edit");
        assert_eq!(updated, SOURCE.replace("let x = 1;", "let x = 2;"));
        assert!(
            report.starts_with("at line 2\nreplaced 1 occurrence at line 2."),
            "{report}"
        );
        assert!(report.contains("2\t    let x = 2;"), "{report}");
    }

    #[test]
    fn multiple_matches_need_more_context_or_replace_all() {
        let text = "a = 1\nb = 1\nc = 1\n";
        let error = apply(text, &args("= 1", "= 2", false)).expect_err("ambiguous");
        assert!(
            error.contains("occurs 3 times (at lines 1, 2, 3)"),
            "{error}"
        );

        let (updated, report) = apply(text, &args("= 1", "= 2", true)).expect("replace all");
        assert_eq!(updated, "a = 2\nb = 2\nc = 2\n");
        assert!(
            report.starts_with("at line 1\nreplaced 3 occurrences"),
            "{report}"
        );
    }

    #[test]
    fn whitespace_differences_point_at_the_line() {
        let error = apply(SOURCE, &args("\tlet x = 1;", "", false)).expect_err("no match");
        assert!(error.contains("Line 2 has the same text"), "{error}");
    }

    #[test]
    fn line_number_prefixes_are_recognized() {
        let error = apply(SOURCE, &args("2\t    let x = 1;", "", false)).expect_err("no match");
        assert!(error.contains("line-number prefixes"), "{error}");
    }

    #[test]
    fn a_partly_numbered_old_string_is_called_a_numbered_copy() {
        let error = apply(
            SOURCE,
            &args("2\t    let x = 1;\n    println!(\"{x}\");", "", false),
        )
        .expect_err("no match");
        assert!(error.contains("line-number prefixes"), "{error}");
    }

    #[test]
    fn an_empty_old_string_says_so_rather_than_counting_matches() {
        let error = apply(SOURCE, &args("", "a new line", false)).expect_err("empty");
        assert!(error.contains("old_string is empty"), "{error}");
        assert!(!error.contains("occurs"), "{error}");
    }

    #[test]
    fn a_similar_line_is_suggested() {
        let error = apply(SOURCE, &args("println!(\"{y}\");", "", false)).expect_err("no match");
        assert!(error.contains("closest line is 3"), "{error}");
    }

    #[test]
    fn a_one_line_match_in_a_crlf_file_gets_crlf_in_its_new_lines() {
        let text = "fn a() {}\r\nfn b() {}\r\n";
        let (updated, _) =
            apply(text, &args("fn a() {}", "fn a() {\n    body\n}", false)).expect("edit");
        assert_eq!(updated, "fn a() {\r\n    body\r\n}\r\nfn b() {}\r\n");
    }
    #[test]
    fn crlf_files_match_lf_text() {
        let text = "one\r\ntwo\r\nthree\r\n";
        let (updated, _) = apply(text, &args("one\ntwo", "uno\ndos", false)).expect("edit");
        assert_eq!(updated, "uno\r\ndos\r\nthree\r\n");
    }

    #[test]
    fn straight_quotes_match_curly_ones_and_the_edit_keeps_the_files_style() {
        let text = "She said \u{201c}hello\u{201d} and it\u{2019}s done.\n";
        let (updated, report) = apply(
            text,
            &args("\"hello\" and it's", "\"goodbye\" and it's", false),
        )
        .expect("edit");
        assert_eq!(
            updated,
            "She said \u{201c}goodbye\u{201d} and it\u{2019}s done.\n"
        );
        assert!(report.contains("curly quotes"), "{report}");
    }

    #[test]
    fn trailing_spaces_the_model_cannot_see_do_not_fail_the_match() {
        let text = "one  \ntwo\t\nthree\n";
        let (updated, _) = apply(text, &args("one\ntwo", "uno\ndos", false)).expect("edit");
        assert_eq!(updated, "uno\ndos\nthree\n");
        let (updated, _) = apply(text, &args("one\ntwo\n", "uno\ndos\n", false)).expect("edit");
        assert_eq!(updated, "uno\ndos\nthree\n");
    }

    #[test]
    fn a_lenient_match_must_still_be_unique() {
        let text = "x = \u{2018}a\u{2019}\ny = \u{2018}a\u{2019}\n";
        let error = apply(text, &args("= 'a'", "= 'b'", false)).expect_err("ambiguous");
        assert!(error.contains("occurs 2 times"), "{error}");
    }

    #[test]
    fn indentation_is_never_ignored() {
        let text = "if x:\n    run()\n";
        apply(text, &args("\trun()", "go()", false)).expect_err("different indentation");
    }

    #[test]
    fn empty_or_identical_strings_are_rejected() {
        apply(SOURCE, &args("", "x", false)).expect_err("empty");
        let identical = apply(SOURCE, &args("main", "main", false)).expect_err("identical");
        let line = SOURCE[..SOURCE.find("main").expect("main")]
            .matches('\n')
            .count()
            + 1;
        assert!(
            identical.contains(&format!("already at line {line}")),
            "{identical}"
        );
        assert!(identical.contains("nothing would change"), "{identical}");
        let absent = apply(SOURCE, &args("nowhere", "nowhere", false)).expect_err("identical");
        assert!(absent.contains("does not hold that text"), "{absent}");
    }

    #[test]
    fn a_report_starts_with_the_line_the_replaced_text_sat_at() {
        let at = SOURCE.find("main").expect("main");
        let line = SOURCE[..at].matches('\n').count() + 1;
        let (_, report) = apply(SOURCE, &args("main", "other", false)).expect("edit");
        let first = report.lines().next().expect("a first line");
        assert_eq!(first, format!("{AT_LINE}{line}"), "{report}");
        // The prose the model reads is still there, under it.
        assert!(report.contains("replaced 1 occurrence"), "{report}");
        assert_eq!(AT_LINE, "at line ");
    }
}

#[cfg(test)]
mod guard_tests {
    use std::os::unix::fs::FileTypeExt as _;

    use prometheus_agent::{Context, Tool as _};
    use serde_json::json;

    use crate::Edit;

    fn context(dir: &std::path::Path) -> Context {
        let policy =
            prometheus_policy::Policy::new(prometheus_policy::Mode::WorkspaceWrite, dir, true)
                .expect("policy");
        Context::new(policy, dir.to_path_buf())
    }

    /// An edit of a FIFO fails at once instead of blocking for ever.
    #[tokio::test]
    async fn editing_a_fifo_does_not_block() {
        let dir = tempfile::tempdir().expect("dir");
        let fifo = dir.path().join("pipe");
        let made = std::process::Command::new("mkfifo")
            .arg(&fifo)
            .status()
            .is_ok_and(|status| status.success());
        if !made {
            eprintln!("skipping: mkfifo is unavailable");
            return;
        }
        assert!(
            std::fs::metadata(&fifo)
                .expect("fifo")
                .file_type()
                .is_fifo(),
            "a fifo was made"
        );
        let context = context(dir.path());
        let outcome = tokio::time::timeout(
            std::time::Duration::from_secs(5),
            Edit.run(
                json!({"path": fifo.to_string_lossy(), "old_string": "a", "new_string": "b"}),
                &context,
            ),
        )
        .await
        .expect("it returns instead of blocking");
        assert!(outcome.is_error, "{outcome:?}");
        assert!(
            outcome.content.contains("not a regular file"),
            "{}",
            outcome.content
        );
    }
}
