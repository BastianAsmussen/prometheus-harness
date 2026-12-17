//! A local PDF as text for `read`: a range of pages, extracted with `pdftotext` and counted with
//! `pdfinfo` (both from poppler-utils).
//!
//! Both are separate programs, so a machine without them gets a message that says what to
//! install, not a silent failure. A PDF's pages are taken a range at a time, since a paper is
//! hundreds of kilobytes of text and the model rarely wants all of it: with no range, the first
//! [`DEFAULT_PAGES`]. What the extraction prints between pages (a form feed) becomes a visible
//! `--- page N ---` line, so a page can be cited.

use std::fmt::Write as _;
use std::path::Path;
use std::process::Stdio;
use std::time::Duration;

/// How many pages are read when the call names none.
pub const DEFAULT_PAGES: u32 = 20;

/// How long `pdftotext` and `pdfinfo` each get.
const TIMEOUT: Duration = Duration::from_secs(30);

/// The pages a call asks for: `3`, `3-7`, or `3-` (to the end). One-based, both ends included.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Pages {
    /// The first page.
    pub first: u32,
    /// The last page, or the end of the document when `None`.
    pub last: Option<u32>,
}

/// The pages named in `text`, or why it names none.
///
/// # Errors
///
/// Says what a page range looks like when `text` is not one.
pub fn parse_pages(text: &str) -> Result<Pages, String> {
    let bad = || format!("`pages` is `3`, `3-7` or `3-`, not `{text}`");
    let number = |part: &str| part.trim().parse::<u32>().ok().filter(|n| *n >= 1);
    match text.trim().split_once('-') {
        None => number(text)
            .map(|page| Pages {
                first: page,
                last: Some(page),
            })
            .ok_or_else(bad),
        Some((first, "")) => number(first)
            .map(|first| Pages { first, last: None })
            .ok_or_else(bad),
        Some((first, last)) => {
            let (first, last) = (
                number(first).ok_or_else(bad)?,
                number(last).ok_or_else(bad)?,
            );
            if last < first {
                return Err(format!("`pages` ends before it starts: `{text}`"));
            }
            Ok(Pages {
                first,
                last: Some(last),
            })
        }
    }
}

/// Why a PDF could not be turned into text.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Failure {
    /// The program is not installed.
    Missing(&'static str),
    /// It needs a password to open.
    Password,
    /// Anything else, in poppler's own words.
    Other(String),
}

impl Failure {
    /// What to tell the model.
    #[must_use]
    pub fn said(&self) -> String {
        match self {
            Self::Missing(program) => format!(
                "`{program}` is not installed, so a PDF cannot be read. It comes with poppler \
                 (`poppler-utils`); the operator can install it."
            ),
            Self::Password => "This PDF is password-protected, so it cannot be read without the \
                               password. Ask the operator for the text, or for an unlocked copy."
                .to_owned(),
            Self::Other(why) => format!("Cannot read this PDF: {why}"),
        }
    }
}

/// What a failed poppler run was, from what it printed. A PDF that has an owner password only
/// opens without a prompt and never reaches here: this is for one that really needs a password.
#[must_use]
pub fn classify(stderr: &str) -> Failure {
    let lower = stderr.to_ascii_lowercase();
    if lower.contains("incorrect password")
        || lower.contains("password") && lower.contains("encrypt")
    {
        return Failure::Password;
    }
    let said = stderr.trim();
    Failure::Other(if said.is_empty() {
        "the extraction failed without a message".to_owned()
    } else {
        said.lines().next().unwrap_or(said).to_owned()
    })
}

/// How many pages the document has, when `pdfinfo` is there to say.
pub async fn page_count(path: &Path) -> Option<u32> {
    let output = run("pdfinfo", &[path.as_os_str()]).await.ok()?;
    String::from_utf8_lossy(&output.stdout)
        .lines()
        .find_map(|line| line.strip_prefix("Pages:"))
        .and_then(|rest| rest.trim().parse().ok())
}

/// The text of `first..=last` (to the end without `last`), pages told apart by a marker line.
///
/// # Errors
///
/// Says why the PDF could not be read: no `pdftotext`, a password, or what poppler said.
pub async fn text(path: &Path, first: u32, last: Option<u32>) -> Result<String, Failure> {
    let mut args = vec!["-layout".into(), "-f".into(), first.to_string().into()];
    if let Some(last) = last {
        args.push("-l".into());
        args.push(last.to_string().into());
    }
    args.push(path.as_os_str().to_owned());
    args.push("-".into());
    let args: Vec<&std::ffi::OsStr> = args.iter().map(std::ffi::OsString::as_os_str).collect();
    let output = run("pdftotext", &args).await?;
    if !output.status.success() {
        return Err(classify(&String::from_utf8_lossy(&output.stderr)));
    }
    Ok(with_page_markers(
        &String::from_utf8_lossy(&output.stdout),
        first,
    ))
}

/// `pdftotext` ends each page with a form feed; each becomes a `--- page N ---` line before it.
#[must_use]
pub fn with_page_markers(text: &str, first: u32) -> String {
    let mut out = String::new();
    let mut pages = text.split('\u{c}').collect::<Vec<_>>();
    // The last form feed ends the last page and starts nothing.
    if pages.last().is_some_and(|page| page.trim().is_empty()) {
        pages.pop();
    }
    for (offset, page) in pages.iter().enumerate() {
        let number = first + u32::try_from(offset).unwrap_or(0);
        let _ = writeln!(out, "--- page {number} ---");
        out.push_str(page.trim_matches('\n'));
        out.push('\n');
    }
    out
}

async fn run(
    program: &'static str,
    args: &[&std::ffi::OsStr],
) -> Result<std::process::Output, Failure> {
    let command = tokio::process::Command::new(program)
        .args(args)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true)
        .output();
    match tokio::time::timeout(TIMEOUT, command).await {
        Ok(Ok(output)) => Ok(output),
        Ok(Err(error)) if error.kind() == std::io::ErrorKind::NotFound => {
            Err(Failure::Missing(program))
        }
        Ok(Err(error)) => Err(Failure::Other(format!("{program} failed to run: {error}"))),
        Err(_) => Err(Failure::Other(format!(
            "{program} took more than {} s",
            TIMEOUT.as_secs()
        ))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_page_range_is_a_page_a_span_or_an_open_end() {
        let pages = |first, last| Ok(Pages { first, last });
        assert_eq!(parse_pages("3"), pages(3, Some(3)));
        assert_eq!(parse_pages("3-7"), pages(3, Some(7)));
        assert_eq!(parse_pages(" 3 - 7 "), pages(3, Some(7)));
        assert_eq!(parse_pages("3-"), pages(3, None));
        for bad in ["", "0", "0-3", "a", "3-b", "-5", "1-2-3", "5-2"] {
            let error = parse_pages(bad).expect_err(bad);
            assert!(error.contains("`pages`"), "{bad}: {error}");
        }
    }

    #[test]
    fn what_poppler_says_tells_a_password_from_any_other_failure() {
        assert_eq!(
            classify("Command Line Error: Incorrect password\n"),
            Failure::Password
        );
        assert_eq!(
            classify("Error: Document is encrypted, a password is needed"),
            Failure::Password
        );
        assert_eq!(
            classify("Syntax Error: Couldn't read xref table\nmore"),
            Failure::Other("Syntax Error: Couldn't read xref table".to_owned())
        );
        assert!(matches!(classify(""), Failure::Other(text) if text.contains("without a message")));
        assert!(Failure::Password.said().contains("password-protected"));
        assert!(
            Failure::Missing("pdftotext")
                .said()
                .contains("poppler-utils")
        );
    }

    #[test]
    fn pages_are_told_apart_by_a_marker_and_a_trailing_form_feed_starts_none() {
        let text = "one\nline\n\u{c}two\n\u{c}three\n\u{c}";
        assert_eq!(
            with_page_markers(text, 4),
            "--- page 4 ---\none\nline\n--- page 5 ---\ntwo\n--- page 6 ---\nthree\n"
        );
        assert_eq!(with_page_markers("", 1), "");
    }
}
