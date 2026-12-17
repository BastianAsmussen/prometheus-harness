//! `read`: a file with line numbers, a PDF's text, an image, or a directory listing.

use std::fmt::Write as _;

use futures_util::future::BoxFuture;
use prometheus_agent::{Context, Outcome, Tool};
use prometheus_ai::ToolSpec;
use prometheus_policy::Access;
use serde::Deserialize;
use serde_json::{Value, json};

use crate::files::{is_binary, missing, read_stamped, shown};
use crate::parse;

const DEFAULT_LIMIT: usize = 2_000;
const MAX_LINE_CHARS: usize = 2_000;
/// Below the agent's size limit, so `read` output is never saved to a file and read again.
const MAX_BYTES: usize = 25_000;
const MAX_ENTRIES: usize = 500;
/// The largest file `read` opens: it is read whole to stamp it, so a bigger one would sit in
/// memory to show a few thousand lines of it.
pub const MAX_FILE_BYTES: u64 = 64 * 1024 * 1024;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Args {
    path: String,
    offset: Option<usize>,
    limit: Option<usize>,
    /// For a PDF: the pages to read, such as `3`, `3-7` or `3-`.
    pages: Option<String>,
}

/// Reads files and lists directories.
#[derive(Debug, Default)]
pub struct Read;

impl Tool for Read {
    fn spec(&self) -> ToolSpec {
        ToolSpec {
            name: "read".to_owned(),
            description: "Read a text file, shown with line numbers (`N<tab>text`), view an \
                          image (PNG, JPEG, GIF or WebP), read a PDF's text (`pages` picks \
                          them, 20 by default), or list a directory. Long files come in pages: \
                          pass `offset` (first line, from 1) and `limit` (lines, default 2000) \
                          to read further. The last line says how many bytes the file has and whether it \
                          ends with a newline."
                .to_owned(),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "File or directory, relative to the workspace or absolute."},
                    "offset": {"type": "integer", "minimum": 1, "description": "First line to show."},
                    "limit": {"type": "integer", "minimum": 1, "description": "Lines to show."},
                    "pages": {"type": "string", "description": "For a PDF: pages to read, like `3`, `3-7` or `3-`."}
                },
                "required": ["path"],
                "additionalProperties": false
            }),
        }
    }

    fn is_read_only(&self, _input: &Value) -> bool {
        true
    }

    fn access(&self, input: &Value, context: &Context) -> Result<Access, String> {
        let args: Args = parse(self, input)?;
        Ok(Access::read(context.resolve(&args.path)))
    }

    fn summary(&self, input: &Value) -> String {
        let path = input.get("path").and_then(Value::as_str).unwrap_or("?");
        input.get("offset").and_then(Value::as_u64).map_or_else(
            || path.to_owned(),
            |offset| format!("{path} from line {offset}"),
        )
    }

    fn saves_large_output(&self) -> bool {
        false
    }

    fn run<'a>(&'a self, input: Value, context: &'a Context) -> BoxFuture<'a, Outcome> {
        Box::pin(async move {
            let args: Args = match parse(self, &input) {
                Ok(args) => args,
                Err(message) => return Outcome::error(message),
            };
            let path = context.resolve(&args.path);
            let Ok(metadata) = tokio::fs::metadata(&path).await else {
                return Outcome::error(missing(context, &path));
            };
            if metadata.is_dir() {
                return list(context, &path).await;
            }
            // A pipe, a socket or a device has no end to read to: opening a FIFO nobody writes
            // blocks for good, on a thread that is never given back.
            if !metadata.is_file() {
                return Outcome::error(format!(
                    "{} is not a regular file (a pipe, socket or device), so read cannot open it.",
                    shown(context, &path)
                ));
            }
            // The whole file is read to stamp it, whatever part is shown.
            if metadata.len() > MAX_FILE_BYTES {
                return Outcome::error(format!(
                    "{} is {} MB, too large to read. Search it with grep, or look at part of it \
                     with bash (`head -c`, `tail -c`, `sed -n`).",
                    shown(context, &path),
                    metadata.len() / 1_000_000
                ));
            }
            let (bytes, stamp) = match read_stamped(&path).await {
                Ok(read) => read,
                Err(error) => {
                    return Outcome::error(format!(
                        "Cannot read {}: {error}.",
                        shown(context, &path)
                    ));
                }
            };
            // An image the model can see: it goes with the result, for a model that takes
            // images; one that does not is told so instead.
            if prometheus_ai::image::sniff(&bytes).is_some() {
                // Read as far as an edit's freshness check is concerned: the model has seen the
                // file, so a later write must not claim it was never read.
                context.record_read(path.clone(), stamp);
                let shown = shown(context, &path);
                return match prometheus_ai::image::Picture::from_bytes(&bytes) {
                    Ok(picture) => Outcome::ok(format!(
                        "{shown} is an image ({}, {}); it follows these results.",
                        picture.media_type,
                        picture.details()
                    ))
                    .with_image(picture.block()),
                    Err(why) => Outcome::error(format!("{shown} is an image, but {why}.")),
                };
            }
            // A PDF is binary to look at and text to read, once poppler has made it so.
            if bytes.starts_with(b"%PDF-") {
                context.record_read(path.clone(), stamp);
                return read_pdf(
                    &shown(context, &path),
                    &path,
                    args.pages.as_deref(),
                    args.offset.unwrap_or(1),
                    args.limit,
                )
                .await;
            }
            if is_binary(&bytes) {
                context.record_read(path.clone(), stamp);
                return Outcome::ok(format!(
                    "{} is a binary file ({} bytes) and is not shown. Inspect it with bash, for \
                     example `file` or `xxd | head`.",
                    shown(context, &path),
                    bytes.len()
                ));
            }
            context.record_read(path.clone(), stamp);
            let text = String::from_utf8_lossy(&bytes);
            // A notebook is shown as its cells, not as the JSON they are stored in.
            if crate::notebook::is_notebook(&path)
                && let Some(cells) = crate::notebook::render(&text, &shown(context, &path))
            {
                return Outcome::ok(numbered(&cells, args.offset.unwrap_or(1), args.limit));
            }
            let mut shown_text = numbered(&text, args.offset.unwrap_or(1), args.limit);
            if !bytes.is_empty() && !shown_text.starts_with("The file has ") {
                // A copy typed from this output has no way to see a final newline unless told.
                if !shown_text.ends_with('\n') {
                    shown_text.push('\n');
                }
                shown_text.push_str(&ending(&bytes));
            }
            Outcome::ok(shown_text)
        })
    }
}

/// The text of a PDF's pages: those asked for, or the first few, with a line saying which and how
/// many there are, and how to go on.
async fn read_pdf(
    name: &str,
    path: &std::path::Path,
    pages: Option<&str>,
    offset: usize,
    limit: Option<usize>,
) -> Outcome {
    let asked = pages.is_some();
    let range = match pages.map(crate::pdf::parse_pages) {
        Some(Ok(range)) => range,
        Some(Err(message)) => return Outcome::error(message),
        None => crate::pdf::Pages {
            first: 1,
            last: Some(crate::pdf::DEFAULT_PAGES),
        },
    };
    let total = crate::pdf::page_count(path).await;
    if let Some(total) = total
        && range.first > total
    {
        return Outcome::error(format!(
            "{name} has only {total} page{}; `pages` starts at {}.",
            if total == 1 { "" } else { "s" },
            range.first
        ));
    }
    let last = match (range.last, total) {
        (Some(last), Some(total)) => Some(last.min(total)),
        (last, total) => last.or(total),
    };
    let text = match crate::pdf::text(path, range.first, last).await {
        Ok(text) => text,
        Err(failure) => return Outcome::error(failure.said()),
    };
    let of = total.map_or_else(String::new, |total| format!(" of {total}"));
    let span = last.map_or_else(
        || format!("{} on", range.first),
        |last| format!("{}\u{2013}{last}", range.first),
    );
    let head = format!("{name} · PDF, pages {span}{of}");
    if text
        .lines()
        .all(|line| line.starts_with("--- page ") || line.trim().is_empty())
    {
        return Outcome::ok(format!(
            "{head}\n(no text in these pages: a scan has only pictures of text, which needs an OCR \
             tool)"
        ));
    }
    let mut out = format!("{head}\n{}", numbered(&text, offset, limit));
    if let (Some(last), Some(total)) = (last, total)
        && last < total
    {
        let count = crate::pdf::DEFAULT_PAGES;
        let _ = write!(
            out,
            "\n[{} more page{} after this: continue with pages={}-{}.]",
            total - last,
            if total - last == 1 { "" } else { "s" },
            last + 1,
            (last + count).min(total)
        );
    } else if !asked && total.is_none() {
        out.push_str("\n[Only the first pages were read; pass `pages` for others.]");
    }
    Outcome::ok(out)
}

/// The footer line for a text file: its whole size and whether it ends with a newline.
fn ending(bytes: &[u8]) -> String {
    format!(
        "[{} bytes, {}.]",
        bytes.len(),
        if bytes.ends_with(b"\n") {
            "ends with a newline"
        } else {
            "no newline at the end"
        }
    )
}

/// Lines `offset..` of `text`, numbered, within the line and byte limits.
fn numbered(text: &str, offset: usize, limit: Option<usize>) -> String {
    if text.is_empty() {
        return "(empty file)".to_owned();
    }
    let total = text.lines().count();
    let first = offset.max(1);
    if first > total {
        return format!("The file has {total} lines; offset {first} is past the end.");
    }
    let limit = limit.unwrap_or(DEFAULT_LIMIT).max(1);
    let mut out = String::new();
    let mut last = first - 1;
    for (number, line) in text.lines().enumerate().skip(first - 1).take(limit) {
        let line = match line.char_indices().nth(MAX_LINE_CHARS) {
            Some((cut, _)) => format!("{}… [line truncated]", &line[..cut]),
            None => line.to_owned(),
        };
        let entry = format!("{}\t{line}\n", number + 1);
        if out.len() + entry.len() > MAX_BYTES && last >= first {
            break;
        }
        out.push_str(&entry);
        last = number + 1;
    }
    if first > 1 || last < total {
        let _ = write!(out, "[Showing lines {first}–{last} of {total}.");
        if last < total {
            let _ = write!(out, " Continue with offset={}.", last + 1);
        }
        out.push(']');
    }
    out
}

async fn list(context: &Context, path: &std::path::Path) -> Outcome {
    let mut reader = match tokio::fs::read_dir(path).await {
        Ok(reader) => reader,
        Err(error) => {
            return Outcome::error(format!("Cannot list {}: {error}.", shown(context, path)));
        }
    };
    let mut entries = Vec::new();
    while let Ok(Some(entry)) = reader.next_entry().await {
        let mut name = entry.file_name().to_string_lossy().into_owned();
        if entry.file_type().await.is_ok_and(|kind| kind.is_dir()) {
            name.push('/');
        }
        entries.push(name);
    }
    entries.sort();
    let total = entries.len();
    let mut out = format!("Directory {} ({total} entries):\n", shown(context, path));
    for name in entries.iter().take(MAX_ENTRIES) {
        out.push_str(name);
        out.push('\n');
    }
    if total > MAX_ENTRIES {
        let _ = write!(
            out,
            "[{} more entries not shown. Use glob to narrow the listing.]",
            total - MAX_ENTRIES
        );
    }
    Outcome::ok(out)
}

#[cfg(test)]
mod pdf_tests {
    use prometheus_agent::{Context, Tool as _};
    use prometheus_policy::{Mode, Policy};
    use serde_json::json;

    use std::fmt::Write as _;

    use super::Read;

    /// Whether poppler is here: the tests that need it say so and pass without it, as the
    /// datasource tests do, and the nix check provides it so a green run there means they ran.
    fn poppler() -> bool {
        let found = std::process::Command::new("pdftotext")
            .arg("-v")
            .output()
            .is_ok()
            && std::process::Command::new("pdfinfo")
                .arg("-v")
                .output()
                .is_ok();
        if !found {
            eprintln!("skipped: pdftotext and pdfinfo (poppler-utils) are not installed");
        }
        found
    }

    /// A PDF with one page per text (an empty text is a page with nothing on it), uncompressed
    /// and with a correct cross-reference table.
    fn pdf(pages: &[&str]) -> Vec<u8> {
        let count = pages.len();
        let font = 3 + 2 * count;
        let kids = (0..count)
            .map(|i| format!("{} 0 R", 3 + 2 * i))
            .collect::<Vec<_>>()
            .join(" ");
        let mut objects = vec![
            "<< /Type /Catalog /Pages 2 0 R >>".to_owned(),
            format!("<< /Type /Pages /Kids [{kids}] /Count {count} >>"),
        ];
        for (i, text) in pages.iter().enumerate() {
            let content = if text.is_empty() {
                String::new()
            } else {
                format!("BT /F1 12 Tf 72 700 Td ({text}) Tj ET")
            };
            objects.push(format!(
                "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents {} 0 R \
                 /Resources << /Font << /F1 {font} 0 R >> >> >>",
                4 + 2 * i
            ));
            objects.push(format!(
                "<< /Length {} >>\nstream\n{content}\nendstream",
                content.len()
            ));
        }
        objects.push("<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_owned());
        let mut out = String::from("%PDF-1.4\n");
        let mut offsets = Vec::new();
        for (i, object) in objects.iter().enumerate() {
            offsets.push(out.len());
            let _ = write!(out, "{} 0 obj\n{object}\nendobj\n", i + 1);
        }
        let xref = out.len();
        let _ = write!(
            out,
            "xref
0 {}
0000000000 65535 f 
",
            objects.len() + 1
        );
        for offset in offsets {
            let _ = writeln!(out, "{offset:010} 00000 n ");
        }
        let _ = write!(
            out,
            "trailer
<< /Size {} /Root 1 0 R >>
startxref
{xref}
%%EOF
",
            objects.len() + 1
        );
        out.into_bytes()
    }

    async fn read(dir: &std::path::Path, input: serde_json::Value) -> prometheus_agent::Outcome {
        let policy = Policy::new(Mode::WorkspaceWrite, dir, true).expect("policy");
        let context = Context::new(policy, dir.join(".output"));
        Read.run(input, &context).await
    }

    #[tokio::test]
    async fn a_pdf_is_read_as_text_a_range_of_pages_at_a_time() {
        if !poppler() {
            return;
        }
        let dir = tempfile::tempdir().expect("directory");
        let words = ["Alpha", "Bravo", "Charlie", "Delta", "Echo"];
        std::fs::write(dir.path().join("paper.pdf"), pdf(&words)).expect("pdf");

        let some = read(dir.path(), json!({"path": "paper.pdf", "pages": "2-3"})).await;
        assert!(!some.is_error, "{}", some.content);
        assert!(
            some.content.contains("PDF, pages 2\u{2013}3 of 5"),
            "{}",
            some.content
        );
        assert!(some.content.contains("--- page 2 ---") && some.content.contains("Bravo"));
        assert!(some.content.contains("--- page 3 ---") && some.content.contains("Charlie"));
        assert!(!some.content.contains("Alpha") && !some.content.contains("Delta"));
        assert!(
            some.content.contains("more page"),
            "says how to go on: {}",
            some.content
        );
        assert!(some.content.contains("pages=4-5"), "{}", some.content);

        // With no range, the first pages: here all five, and nothing more to say.
        let all = read(dir.path(), json!({"path": "paper.pdf"})).await;
        assert!(
            all.content.contains("PDF, pages 1\u{2013}5 of 5"),
            "{}",
            all.content
        );
        assert!(all.content.contains("Echo") && !all.content.contains("more page"));
        // A single page, and one to the end.
        assert!(
            read(dir.path(), json!({"path": "paper.pdf", "pages": "4"}))
                .await
                .content
                .contains("Delta")
        );
        let tail = read(dir.path(), json!({"path": "paper.pdf", "pages": "4-"})).await;
        assert!(
            tail.content.contains("Delta") && tail.content.contains("Echo"),
            "{}",
            tail.content
        );
    }

    #[tokio::test]
    async fn the_first_twenty_pages_are_the_default_and_the_rest_is_pointed_to() {
        if !poppler() {
            return;
        }
        let dir = tempfile::tempdir().expect("directory");
        let words: Vec<String> = (1..=25).map(|n| format!("Section{n}")).collect();
        let refs: Vec<&str> = words.iter().map(String::as_str).collect();
        std::fs::write(dir.path().join("long.pdf"), pdf(&refs)).expect("pdf");
        let out = read(dir.path(), json!({"path": "long.pdf"})).await;
        assert!(
            out.content.contains("PDF, pages 1\u{2013}20 of 25"),
            "{}",
            out.content
        );
        assert!(out.content.contains("Section20") && !out.content.contains("Section21"));
        assert!(
            out.content.contains("5 more pages") && out.content.contains("pages=21-25"),
            "{}",
            out.content
        );
    }

    #[tokio::test]
    async fn a_range_past_the_end_a_bad_range_and_a_page_with_no_text_say_so() {
        if !poppler() {
            return;
        }
        let dir = tempfile::tempdir().expect("directory");
        std::fs::write(dir.path().join("p.pdf"), pdf(&["One", "Two"])).expect("pdf");
        let past = read(dir.path(), json!({"path": "p.pdf", "pages": "9"})).await;
        assert!(
            past.is_error && past.content.contains("has only 2 pages"),
            "{}",
            past.content
        );
        let bad = read(dir.path(), json!({"path": "p.pdf", "pages": "five"})).await;
        assert!(
            bad.is_error && bad.content.contains("`pages` is"),
            "{}",
            bad.content
        );
        std::fs::write(dir.path().join("scan.pdf"), pdf(&["", ""])).expect("pdf");
        let scan = read(dir.path(), json!({"path": "scan.pdf"})).await;
        assert!(
            !scan.is_error && scan.content.contains("no text in these pages"),
            "{}",
            scan.content
        );
        assert!(scan.content.contains("OCR"), "{}", scan.content);
    }

    #[tokio::test]
    async fn a_file_that_is_not_a_pdf_is_still_what_it_was() {
        let dir = tempfile::tempdir().expect("directory");
        std::fs::write(dir.path().join("a.txt"), "plain\ntext\n").expect("file");
        let out = read(dir.path(), json!({"path": "a.txt", "pages": "1"})).await;
        assert!(
            !out.is_error && out.content.contains("1\tplain"),
            "{}",
            out.content
        );
    }
}

#[cfg(test)]
mod tests {
    use super::numbered;

    #[test]
    fn numbers_lines_and_pages() {
        let text = "a\nb\nc\nd\n";
        assert_eq!(numbered(text, 1, None), "1\ta\n2\tb\n3\tc\n4\td\n");
        assert_eq!(
            numbered(text, 2, Some(2)),
            "2\tb\n3\tc\n[Showing lines 2–3 of 4. Continue with offset=4.]"
        );
        assert_eq!(numbered(text, 4, None), "4\td\n[Showing lines 4–4 of 4.]");
        assert!(numbered(text, 9, None).contains("past the end"));
        assert_eq!(numbered("", 1, None), "(empty file)");
    }

    #[test]
    fn stops_at_the_byte_limit() {
        let text = format!("{}\n", "x".repeat(1_000)).repeat(100);
        let out = numbered(&text, 1, None);
        assert!(out.len() < super::MAX_BYTES + 200);
        assert!(
            out.contains("Continue with offset="),
            "{}",
            &out[out.len() - 80..]
        );
    }
}
