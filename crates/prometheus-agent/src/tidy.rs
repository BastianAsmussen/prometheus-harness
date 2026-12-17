//! Tidying a tool's output before the model reads it.
//!
//! Two deterministic savers, both lossless for meaning and both off the model's critical path:
//!
//! - **JSON minification**: when the whole output is one JSON document, the spacing outside its
//!   strings goes. The text is scanned, not re-serialised, so key order and number spelling
//!   (`1.0`, `1e5`) stay exactly as the tool wrote them.
//! - **Whitespace normalisation**: trailing spaces go, runs of spaces inside a line become one,
//!   and runs of blank lines become one.
//!
//! Most output is text the model copies from: source lines, diffs, grep hits, edit anchors. Those
//! must stay byte-exact, so nothing is tidied unless its tool opts in with a [`Tidy`] level.
//! `bash` asks for [`Tidy::Json`] only, because its output is raw `cat`, `git diff` and tables;
//! prose-like results (a fetched page, a subagent's report) ask for [`Tidy::Prose`], which also
//! leaves indentation, tabs, fenced code and diff or list lines alone.
//!
//! A trailing `[exit code N]` line is set aside first and put back untouched: the loop parses it
//! to read a check's result. The transform is idempotent and runs once, when the result is made,
//! so the saved file, the session record and every later request agree and the prompt cache sees
//! stable text.

use std::borrow::Cow;

use serde::de::IgnoredAny;

/// How far a tool's output may be tidied.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Tidy {
    /// Byte-exact. The default: most output is text the model copies from.
    #[default]
    None,
    /// Minify the output when it is one JSON document; change nothing else.
    Json,
    /// Minify JSON, and normalise the whitespace of prose-like text.
    Prose,
}

/// Which savers are switched on.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Settings {
    /// Minify JSON output.
    pub json: bool,
    /// Normalise whitespace in prose-like output.
    pub whitespace: bool,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            json: true,
            whitespace: true,
        }
    }
}

/// The output as the model should read it: `content` tidied as far as `level` and `settings`
/// allow, borrowed when nothing changed.
#[must_use]
pub fn tidy(content: &str, level: Tidy, settings: Settings) -> Cow<'_, str> {
    if level == Tidy::None || !(settings.json || settings.whitespace) {
        return Cow::Borrowed(content);
    }
    let (body, tail) = split_exit_line(content);
    let tidied = if settings.json
        && let Some(minified) = minify_json(body)
    {
        minified
    } else if level == Tidy::Prose && settings.whitespace {
        normalise(body)
    } else {
        return Cow::Borrowed(content);
    };
    if tidied == body {
        return Cow::Borrowed(content);
    }
    Cow::Owned(format!("{tidied}{tail}"))
}

/// The output without its trailing `[exit code N]` line, and that line with the newline before
/// it (empty when there is none).
fn split_exit_line(content: &str) -> (&str, &str) {
    let is_exit = |line: &str| line.starts_with("[exit code ") && line.ends_with(']');
    match content.rfind('\n') {
        Some(at) if is_exit(&content[at + 1..]) => content.split_at(at),
        None if is_exit(content) => content.split_at(0),
        _ => (content, ""),
    }
}

/// `text` with the whitespace outside its strings removed, if it is one JSON object or array.
/// `None` when it is anything else, or when minifying would not make it shorter.
fn minify_json(text: &str) -> Option<String> {
    let trimmed = text.trim();
    if !(trimmed.starts_with('{') || trimmed.starts_with('[')) {
        return None;
    }
    serde_json::from_str::<IgnoredAny>(trimmed).ok()?;
    let mut out = String::with_capacity(trimmed.len());
    let (mut in_string, mut escaped) = (false, false);
    for ch in trimmed.chars() {
        if in_string {
            out.push(ch);
            match (escaped, ch) {
                (true, _) => escaped = false,
                (false, '\\') => escaped = true,
                (false, '"') => in_string = false,
                _ => {}
            }
        } else if ch == '"' {
            in_string = true;
            out.push(ch);
        } else if !matches!(ch, ' ' | '\n' | '\r' | '\t') {
            out.push(ch);
        }
    }
    (out.len() < text.len()).then_some(out)
}

/// `text` with trailing spaces stripped, inner space runs and blank-line runs collapsed to one.
///
/// Lines that must stay as written are copied through: fenced code, anything with a tab or a
/// carriage return, indented lines, and lines that open with a diff or list marker (`+`, `-`,
/// `>`), so a pasted diff keeps its hunk counts.
fn normalise(text: &str) -> String {
    let (text, newline) = text
        .strip_suffix('\n')
        .map_or((text, ""), |rest| (rest, "\n"));
    let mut lines: Vec<Cow<'_, str>> = Vec::new();
    let (mut in_fence, mut after_blank) = (false, false);
    for line in text.split('\n') {
        let fence = line.trim_start().starts_with("```") || line.trim_start().starts_with("~~~");
        if fence {
            in_fence = !in_fence;
        }
        if in_fence || fence {
            lines.push(Cow::Borrowed(line));
            after_blank = false;
        } else if line.bytes().all(|byte| byte == b' ') {
            if !after_blank {
                lines.push(Cow::Borrowed(""));
            }
            after_blank = true;
        } else {
            lines.push(tidy_line(line));
            after_blank = false;
        }
    }
    format!("{}{newline}", lines.join("\n"))
}

/// One prose line with its trailing spaces gone and its inner space runs collapsed.
fn tidy_line(line: &str) -> Cow<'_, str> {
    let keep = line.contains(['\t', '\r']) || line.starts_with([' ', '+', '-', '>']);
    if keep {
        return Cow::Borrowed(line);
    }
    let line = line.trim_end_matches(' ');
    if !line.contains("  ") {
        return Cow::Borrowed(line);
    }
    let mut out = String::with_capacity(line.len());
    let mut previous_space = false;
    for ch in line.chars() {
        let space = ch == ' ';
        if !(space && previous_space) {
            out.push(ch);
        }
        previous_space = space;
    }
    Cow::Owned(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    const ON: Settings = Settings {
        json: true,
        whitespace: true,
    };

    #[test]
    fn minifies_an_object_and_an_array() {
        let object = "{\n  \"a\": 1,\n  \"b\": [1, 2, {\"c\": null}]\n}\n";
        assert_eq!(
            tidy(object, Tidy::Json, ON),
            "{\"a\":1,\"b\":[1,2,{\"c\":null}]}"
        );
        assert_eq!(tidy("[ 1 ,\n 2 ]", Tidy::Json, ON), "[1,2]");
    }

    #[test]
    fn keeps_strings_escapes_order_and_number_spelling() {
        let text = "{ \"z\": \"a  b \\\" c\", \"a\": 1.0, \"n\": 1e5, \"s\": \"x\\\\\" }";
        assert_eq!(
            tidy(text, Tidy::Json, ON),
            "{\"z\":\"a  b \\\" c\",\"a\":1.0,\"n\":1e5,\"s\":\"x\\\\\"}"
        );
    }

    #[test]
    fn leaves_what_is_not_one_json_document_alone() {
        for text in [
            "{ \"a\": ",
            "{ \"a\": 1 } trailing",
            "plain  text",
            "\"  a  \"",
            "{\"a\":1}",
        ] {
            assert_eq!(tidy(text, Tidy::Json, ON), text, "{text}");
        }
    }

    #[test]
    fn keeps_the_exit_code_line() {
        assert_eq!(
            tidy("{ \"a\": 1 }\n[exit code 2]", Tidy::Json, ON),
            "{\"a\":1}\n[exit code 2]"
        );
        assert_eq!(
            tidy("a  b\n\n\n\nc\n[exit code 1]", Tidy::Prose, ON),
            "a b\n\nc\n[exit code 1]"
        );
        assert_eq!(tidy("[exit code 1]", Tidy::Prose, ON), "[exit code 1]");
    }

    #[test]
    fn none_is_byte_exact() {
        let text = "{ \"a\": 1 }  \n\n\n\nb   c";
        assert_eq!(tidy(text, Tidy::None, ON), text);
    }

    #[test]
    fn json_level_changes_no_whitespace_of_other_text() {
        let diff = "diff --git a/x b/x\n@@ -1,3 +1,3 @@\n a\n \n-b  \n+c\n";
        assert_eq!(tidy(diff, Tidy::Json, ON), diff);
        let python = "import os\n\n\ndef f():\n    return  1\n\n\nclass A:\n    pass  \n";
        assert_eq!(tidy(python, Tidy::Json, ON), python);
    }

    #[test]
    fn prose_collapses_spaces_and_blank_runs() {
        let text = "Title  here   \n\n\n\nbody   text  \n\nend\n";
        assert_eq!(
            tidy(text, Tidy::Prose, ON),
            "Title here\n\nbody text\n\nend\n"
        );
        assert_eq!(tidy("a\n  \n \nb", Tidy::Prose, ON), "a\n\nb");
    }

    #[test]
    fn prose_keeps_fences_indentation_tabs_and_marker_lines() {
        let text = "intro   x\n```\n  code   here  \n\n\n\nmore\n```\n    indented   line  \ntab\there   x\n+ added   line\n- item   two\n> quote   x\nafter   x\n";
        let want = "intro x\n```\n  code   here  \n\n\n\nmore\n```\n    indented   line  \ntab\there   x\n+ added   line\n- item   two\n> quote   x\nafter x\n";
        assert_eq!(tidy(text, Tidy::Prose, ON), want);
    }

    #[test]
    fn settings_switch_each_saver_off() {
        let json = Settings {
            json: false,
            whitespace: true,
        };
        let spaces = Settings {
            json: true,
            whitespace: false,
        };
        let text = "{ \"a\": 1 }";
        assert_eq!(tidy(text, Tidy::Prose, json), text);
        assert_eq!(tidy("a  b", Tidy::Prose, spaces), "a  b");
        assert_eq!(tidy(text, Tidy::Prose, spaces), "{\"a\":1}");
        let off = Settings {
            json: false,
            whitespace: false,
        };
        assert_eq!(tidy("a  b\n\n\n", Tidy::Prose, off), "a  b\n\n\n");
    }

    #[test]
    fn is_idempotent() {
        for text in [
            "{ \"a\": [1,  2] }\n[exit code 0]",
            "a   b\n\n\n\n```\nx  y\n```\n\n\nz  \n",
            "x\n",
            "",
        ] {
            for level in [Tidy::None, Tidy::Json, Tidy::Prose] {
                let once = tidy(text, level, ON).into_owned();
                assert_eq!(tidy(&once, level, ON), once.as_str(), "{text:?} {level:?}");
            }
        }
    }
}
