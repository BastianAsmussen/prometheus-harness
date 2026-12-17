//! `grep` and `glob`: search file contents and names, respecting `.gitignore`.

use std::fmt::Write as _;
use std::path::{Path, PathBuf};

use futures_util::future::BoxFuture;
use globset::{GlobBuilder, GlobMatcher};
use grep_regex::{RegexMatcher, RegexMatcherBuilder};
use grep_searcher::{BinaryDetection, Searcher, SearcherBuilder, Sink, SinkContext, SinkMatch};
use prometheus_agent::{Context, Outcome, Tool};
use prometheus_ai::ToolSpec;
use prometheus_policy::Access;
use serde::Deserialize;
use serde_json::{Value, json};

use crate::files::{shown, shown_in};
use crate::parse;

const DEFAULT_LIMIT: usize = 200;
const MAX_LINE_CHARS: usize = 500;

/// How long a search walks the tree before it stops and says so.
///
/// The whole of a very large tree (the home directory) would take minutes, and a search that
/// cannot be stopped is worse than one that says it stopped. `PROMETHEUS_SEARCH_SECONDS` sets it.
pub const SEARCH_WITHIN: std::time::Duration = std::time::Duration::from_secs(10);

/// How long a search may walk: [`SEARCH_WITHIN`], or what `PROMETHEUS_SEARCH_SECONDS` says.
#[must_use]
pub fn search_within() -> std::time::Duration {
    std::env::var("PROMETHEUS_SEARCH_SECONDS")
        .ok()
        .and_then(|seconds| seconds.trim().parse::<u64>().ok())
        .map_or(SEARCH_WITHIN, std::time::Duration::from_secs)
}

/// What bounds a walk: a time, and the turn being cancelled. It remembers whether it ran out, so
/// a result that is only part of the tree can say so.
struct Budget {
    started: std::time::Instant,
    within: Option<std::time::Duration>,
    cancelled: Box<dyn Fn() -> bool>,
    cut: std::cell::Cell<bool>,
}

impl Budget {
    fn new(within: Option<std::time::Duration>, cancelled: Box<dyn Fn() -> bool>) -> Self {
        Self {
            started: std::time::Instant::now(),
            within,
            cancelled,
            cut: std::cell::Cell::new(false),
        }
    }

    /// No bound: for a caller that wants the whole tree however long it takes.
    fn unlimited() -> Self {
        Self::new(None, Box::new(|| false))
    }

    /// The bound a `grep` or `glob` of this turn has.
    fn for_search(context: &Context) -> Self {
        let cancel = context.cancel.clone();
        Self::new(
            Some(search_within()),
            Box::new(move || cancel.is_cancelled()),
        )
    }

    fn spent(&self) -> bool {
        (self.cancelled)()
            || self
                .within
                .is_some_and(|within| self.started.elapsed() >= within)
    }

    /// Whether the walk stopped for want of time (or because the turn was cancelled): what it
    /// found is only part of the tree.
    const fn ran_out(&self) -> bool {
        self.cut.get()
    }

    /// The seconds it was given, for the note a cut-short result ends with.
    fn seconds(&self) -> u64 {
        self.within.map_or(0, |within| within.as_secs())
    }
}

/// [`walk`], ending when `budget` is spent. The walk itself is not interrupted, only stopped at
/// the next file: a single huge directory still has to be read.
fn walk_within<'a>(root: &'a Path, budget: &'a Budget) -> impl Iterator<Item = PathBuf> + 'a {
    walk(root).take_while(move |_| {
        if budget.spent() {
            budget.cut.set(true);
            false
        } else {
            true
        }
    })
}

/// Whether a link at `path` leads to a regular file inside `root`: one that leads out
/// (`notes -> ~/.ssh/config`) would show text `read` would have asked about.
fn link_inside(path: &Path, root: Option<&Path>) -> bool {
    std::fs::canonicalize(path)
        .is_ok_and(|target| target.is_file() && root.is_some_and(|root| target.starts_with(root)))
}

/// Walks files beneath `root`: hidden files included, `.git` and ignored files excluded, in a
/// stable order.
fn walk(root: &Path) -> impl Iterator<Item = PathBuf> {
    walk_skipping(root, &[])
}

/// [`walk`], also leaving out every directory called one of `skipped`.
#[expect(
    clippy::filetype_is_file,
    reason = "regular files only, on purpose: grep opens what it finds, and a pipe or a device never ends"
)]
fn walk_skipping(root: &Path, skipped: &'static [&'static str]) -> impl Iterator<Item = PathBuf> {
    let inside = root.canonicalize().ok();
    ignore::WalkBuilder::new(root)
        .hidden(false)
        .require_git(false)
        .filter_entry(move |entry| {
            entry.file_name() != ".git"
                && !skipped
                    .iter()
                    .any(|name| entry.file_name() == std::ffi::OsStr::new(name))
        })
        .sort_by_file_name(std::cmp::Ord::cmp)
        .build()
        .filter_map(Result::ok)
        .filter(move |entry| {
            entry.file_type().is_some_and(|kind| {
                // Regular files only: grep opens what it finds, and a pipe or a device never
                // ends. A link counts when what it points at is a regular file inside the
                // searched tree.
                kind.is_file()
                    || (kind.is_symlink() && link_inside(entry.path(), inside.as_deref()))
            })
        })
        .map(ignore::DirEntry::into_path)
}

/// The files beneath `root`, relative to it, in the order `grep` and `glob` walk them.
///
/// Hidden files are included, `.git` and ignored files left out. At most `limit` of them. All of
/// them, however long that takes: the repo map and the flow view need the whole list, and a list
/// cut short without saying so is worse than a slow one. The interface's `@` index, which must
/// not wait, is [`mention_files`].
#[must_use]
pub fn workspace_files(root: &Path, limit: usize) -> Vec<String> {
    walk(root)
        .filter_map(|path| {
            path.strip_prefix(root)
                .ok()
                .map(|relative| relative.to_string_lossy().into_owned())
        })
        .take(limit)
        .collect()
}

/// Directories that are never worth completing into, left out of the walk `@` falls back to
/// outside a git repository (inside one, `.gitignore` already says).
const SKIPPED: &[&str] = &[
    "node_modules",
    "__pycache__",
    ".cache",
    ".npm",
    ".gradle",
    ".m2",
    ".rustup",
    ".venv",
];
/// How long asking git for the files may take, and how long the walk it falls back to may.
const GIT_WITHIN: std::time::Duration = std::time::Duration::from_secs(2);
const WALK_WITHIN: std::time::Duration = std::time::Duration::from_millis(400);

/// The files for `@` completion, relative to `root`.
///
/// In a git repository, what git says is there (tracked and untracked files that are not
/// ignored, in a few milliseconds); anywhere else, a walk that leaves out the heavy directories
/// and stops after a moment. A very large tree gives what was listed: the interface must not
/// wait on it.
#[must_use]
pub fn mention_files(root: &Path, limit: usize) -> Vec<String> {
    mention_files_with(root, limit, "git", GIT_WITHIN, WALK_WITHIN)
}

fn mention_files_with(
    root: &Path,
    limit: usize,
    git: &str,
    git_within: std::time::Duration,
    walk_within: std::time::Duration,
) -> Vec<String> {
    if let Some(files) = git_files(root, limit, git_within, git).filter(|files| !files.is_empty()) {
        return files;
    }
    let started = std::time::Instant::now();
    walk_skipping(root, SKIPPED)
        .take_while(|_| started.elapsed() < walk_within)
        .filter_map(|path| {
            path.strip_prefix(root)
                .ok()
                .map(|relative| relative.to_string_lossy().into_owned())
        })
        .take(limit)
        .collect()
}

/// The files `git ls-files` lists under `root`, sorted, that are regular files (or links to
/// one inside `root`), at most `limit`; or `None` when git is not there, `root` is not in a
/// repository, or it failed.
///
/// A watchdog thread kills git when `within` is up, which closes its pipe and ends the read, so
/// a huge repository gives what had been read and never a hang: a blocking read could not check
/// the clock itself.
fn git_files(
    root: &Path,
    limit: usize,
    within: std::time::Duration,
    program: &str,
) -> Option<Vec<String>> {
    use std::io::BufRead as _;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::{Arc, mpsc};

    let mut child = std::process::Command::new(program)
        .arg("-C")
        .arg(root)
        .args([
            "--no-optional-locks",
            "ls-files",
            "-z",
            "--cached",
            "--others",
            "--exclude-standard",
        ])
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::null())
        .spawn()
        .ok()?;
    let stdout = child.stdout.take()?;
    let timed_out = Arc::new(AtomicBool::new(false));
    let (finished, wait) = mpsc::channel::<()>();
    let watchdog = {
        let timed_out = Arc::clone(&timed_out);
        std::thread::spawn(move || {
            if wait.recv_timeout(within).is_err() {
                timed_out.store(true, Ordering::Relaxed);
                child.kill().ok();
            }
            child.wait().ok()
        })
    };

    let inside = root.canonicalize().ok();
    let mut files = Vec::new();
    let mut stopped_early = false;
    let mut reader = std::io::BufReader::new(stdout);
    let mut entry = Vec::new();
    loop {
        entry.clear();
        match reader.read_until(0, &mut entry) {
            Ok(0) | Err(_) => break,
            Ok(_) => {}
        }
        if entry.last() == Some(&0) {
            entry.pop();
        }
        let Ok(relative) = String::from_utf8(entry.clone()) else {
            continue;
        };
        let path = root.join(&relative);
        let regular = std::fs::symlink_metadata(&path).is_ok_and(|metadata| {
            metadata.is_file()
                || (metadata.file_type().is_symlink() && link_inside(&path, inside.as_deref()))
        });
        if regular {
            files.push(relative);
            if files.len() >= limit {
                stopped_early = true;
                break;
            }
        }
    }
    // Closing the pipe stops git if it is still writing; then the watchdog may go.
    drop(reader);
    finished.send(()).ok();
    let status = watchdog.join().ok()?;
    let accepted = stopped_early
        || timed_out.load(Ordering::Relaxed)
        || status.is_some_and(|status| status.success());
    if !accepted {
        return None;
    }
    files.sort();
    Some(files)
}

/// The files directly in `root`, sorted: for a directory too broad to walk.
///
/// Not its subdirectories, and not hidden ones, as in the home directory. At most `limit` of them.
#[expect(
    clippy::filetype_is_file,
    reason = "regular files only, on purpose: a directory, a link or a device is not a file to complete"
)]
#[must_use]
pub fn top_level_files(root: &Path, limit: usize) -> Vec<String> {
    let mut names: Vec<String> = std::fs::read_dir(root)
        .into_iter()
        .flatten()
        .flatten()
        .filter(|entry| entry.file_type().is_ok_and(|kind| kind.is_file()))
        .filter_map(|entry| entry.file_name().into_string().ok())
        .filter(|name| !name.starts_with('.'))
        .collect();
    names.sort();
    names.truncate(limit);
    names
}

/// One line a search found.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Hit {
    /// The file, relative to the root searched.
    pub path: String,
    /// The line, from 1.
    pub line: usize,
    /// The line's text, trimmed.
    pub text: String,
}

/// The lines under `root` that match the regular expression `pattern`, at most `limit`.
///
/// They come in the order `grep` walks the files. Case does not matter unless the pattern has a
/// capital. For the interface's own search: the same matcher and the same files as the tool,
/// structured.
///
/// # Errors
///
/// Says why when `pattern` is not a regular expression.
pub fn search_hits(root: &Path, pattern: &str, limit: usize) -> Result<Vec<Hit>, String> {
    search(root, pattern, limit, &Budget::unlimited()).map(|found| found.hits)
}

/// What a search found, and whether it stopped for want of time with part of the tree unsearched.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Found {
    /// The lines, as [`search_hits`] gives them.
    pub hits: Vec<Hit>,
    /// Whether it ran out of time: there may be more than it found.
    pub stopped: bool,
}

/// [`search_hits`] that stops after `within` and says so, for the interface's `/search`, which
/// must not wait on a very large tree.
///
/// # Errors
///
/// Says why when `pattern` is not a regular expression.
pub fn search_hits_within(
    root: &Path,
    pattern: &str,
    limit: usize,
    within: std::time::Duration,
) -> Result<Found, String> {
    search(
        root,
        pattern,
        limit,
        &Budget::new(Some(within), Box::new(|| false)),
    )
}

fn search(root: &Path, pattern: &str, limit: usize, budget: &Budget) -> Result<Found, String> {
    let matcher = RegexMatcherBuilder::new()
        .case_insensitive(!pattern.chars().any(char::is_uppercase))
        .build(pattern)
        .map_err(|error| format!("invalid regex `{pattern}`: {error}"))?;
    let mut searcher = SearcherBuilder::new()
        .line_number(true)
        .binary_detection(BinaryDetection::quit(0))
        .build();
    let mut hits = Vec::new();
    for path in walk_within(root, budget) {
        let name = path
            .strip_prefix(root)
            .unwrap_or(&path)
            .to_string_lossy()
            .into_owned();
        let mut in_file = 0;
        searcher
            .search_path(
                &matcher,
                &path,
                grep_searcher::sinks::UTF8(|number, text| {
                    hits.push(Hit {
                        path: name.clone(),
                        line: usize::try_from(number).unwrap_or(0),
                        text: text.trim().chars().take(MAX_LINE_CHARS).collect(),
                    });
                    in_file += 1;
                    // A few lines of a file, so one that says it everywhere does not take the list.
                    Ok(in_file < 5 && hits.len() < limit)
                }),
            )
            .ok();
        if hits.len() >= limit {
            break;
        }
    }
    Ok(Found {
        hits,
        stopped: budget.ran_out(),
    })
}

/// A glob that matches the relative path when it contains `/`, and the file name otherwise, so
/// `*.rs` finds Rust files at any depth.
struct NameGlob {
    matcher: GlobMatcher,
    by_path: bool,
}

impl NameGlob {
    fn new(pattern: &str) -> Result<Self, String> {
        let glob = GlobBuilder::new(pattern)
            .literal_separator(true)
            .build()
            .map_err(|error| format!("Invalid glob `{pattern}`: {error}."))?;
        Ok(Self {
            matcher: glob.compile_matcher(),
            by_path: pattern.contains('/'),
        })
    }

    fn matches(&self, root: &Path, path: &Path) -> bool {
        if self.by_path {
            path.strip_prefix(root)
                .is_ok_and(|relative| self.matcher.is_match(relative))
        } else {
            path.file_name()
                .is_some_and(|name| self.matcher.is_match(Path::new(name)))
        }
    }
}

#[derive(Deserialize, Clone, Copy, Default)]
#[serde(rename_all = "snake_case")]
enum Mode {
    #[default]
    Content,
    Files,
    Count,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct GrepArgs {
    pattern: String,
    path: Option<String>,
    glob: Option<String>,
    #[serde(default)]
    ignore_case: bool,
    #[serde(default)]
    mode: Mode,
    context: Option<usize>,
    limit: Option<usize>,
}

/// Searches file contents with a regular expression.
#[derive(Debug, Default)]
pub struct Grep;

impl Tool for Grep {
    fn spec(&self) -> ToolSpec {
        ToolSpec {
            name: "grep".to_owned(),
            description: "Search file contents with a regular expression (Rust regex syntax), \
                          skipping .gitignore'd and binary files. Modes: `content` (matching lines \
                          as path:line:text, the default), `files` (paths only), `count`. Use it \
                          instead of grep, rg or find in the shell."
                .to_owned(),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "pattern": {"type": "string"},
                    "path": {"type": "string", "description": "File or directory to search. Default: the workspace."},
                    "glob": {"type": "string", "description": "Only search files matching this glob, such as `*.rs` or `src/**/*.ts`."},
                    "ignore_case": {"type": "boolean"},
                    "mode": {"type": "string", "enum": ["content", "files", "count"]},
                    "context": {"type": "integer", "minimum": 0, "description": "Lines of context around each match (content mode)."},
                    "limit": {"type": "integer", "minimum": 1, "description": "Most lines or files to return (default 200)."}
                },
                "required": ["pattern"],
                "additionalProperties": false
            }),
        }
    }

    fn is_read_only(&self, _input: &Value) -> bool {
        true
    }

    fn sweeps(&self, _input: &Value) -> bool {
        true
    }

    fn access(&self, input: &Value, context: &Context) -> Result<Access, String> {
        let args: GrepArgs = parse(self, input)?;
        Ok(Access::read(
            context.resolve(args.path.as_deref().unwrap_or(".")),
        ))
    }

    fn summary(&self, input: &Value) -> String {
        let pattern = input.get("pattern").and_then(Value::as_str).unwrap_or("?");
        let path = input.get("path").and_then(Value::as_str).unwrap_or(".");
        format!("`{pattern}` in {path}")
    }

    fn run<'a>(&'a self, input: Value, context: &'a Context) -> BoxFuture<'a, Outcome> {
        Box::pin(async move {
            let args: GrepArgs = match parse(self, &input) {
                Ok(args) => args,
                Err(message) => return Outcome::error(message),
            };
            let context = context.clone();
            tokio::task::spawn_blocking(move || grep(&args, &context))
                .await
                .unwrap_or_else(|error| Outcome::error(format!("The search failed: {error}.")))
        })
    }
}

fn grep(args: &GrepArgs, context: &Context) -> Outcome {
    let threads = std::thread::available_parallelism().map_or(1, std::num::NonZero::get);
    grep_on(args, context, threads.min(SEARCH_THREADS))
}

/// [`grep`] with its files searched on `workers` threads at most (`1` for the calling thread alone).
fn grep_on(args: &GrepArgs, context: &Context, workers: usize) -> Outcome {
    let root = context.resolve(args.path.as_deref().unwrap_or("."));
    if !root.exists() {
        return Outcome::error(crate::files::missing(context, &root));
    }
    let matcher = match RegexMatcherBuilder::new()
        .case_insensitive(args.ignore_case)
        .build(&args.pattern)
    {
        Ok(matcher) => matcher,
        Err(error) => return Outcome::error(format!("Invalid regex `{}`: {error}.", args.pattern)),
    };
    let filter = match args.glob.as_deref().map(NameGlob::new).transpose() {
        Ok(filter) => filter,
        Err(message) => return Outcome::error(message),
    };
    let context_lines = args.context.unwrap_or(0);
    let limit = args.limit.unwrap_or(DEFAULT_LIMIT).max(1);
    let budget = Budget::for_search(context);
    let spec = Spec {
        workspace: context.workspace(),
        mode: args.mode,
        context: context_lines,
    };
    let mut found = Gathered {
        lines: Vec::new(),
        matched_files: 0,
        truncated: false,
        limit,
        spec,
    };

    // The files are walked in order, on this thread, and searched on as many as the machine has
    // to spare; the answers are taken back in walk order. Which lines the limit keeps, where the
    // `--` separators go and what the cut-off says are decided one file at a time in that order,
    // as they always were, so threads change how long a search takes and nothing it says.
    std::thread::scope(|scope| {
        let mut own = searcher(context_lines);
        let mut pool: Option<Pool> = None;
        let mut searched = 0_usize;
        for path in walk_within(&root, &budget) {
            if filter
                .as_ref()
                .is_some_and(|filter| !filter.matches(&root, &path))
            {
                continue;
            }
            if workers < 2 || (pool.is_none() && searched < SEARCHED_ALONE) {
                searched += 1;
                let hit = search_file(&mut own, &matcher, &spec, &path);
                if hit.is_some_and(|lines| found.add(lines)) {
                    return;
                }
                continue;
            }
            let pool = pool.get_or_insert_with(|| Pool::start(scope, workers, &matcher, &spec));
            if pool.submit(path, &mut found) {
                return;
            }
        }
        if let Some(mut pool) = pool {
            pool.finish(&mut found);
        }
    });

    let Gathered {
        lines,
        matched_files,
        truncated,
        ..
    } = found;
    let cut_short = budget.ran_out() && !truncated;
    if lines.is_empty() {
        let mut out = format!(
            "No matches for `{}` in {}",
            args.pattern,
            shown(context, &root)
        );
        // Never "no matches" alone when the search did not finish: it did not look everywhere.
        out.push_str(if cut_short {
            " in the part that was searched."
        } else {
            "."
        });
        if cut_short {
            out.push_str(&cut_short_note(&budget, "searched", "path or glob"));
        }
        return Outcome::ok(out);
    }
    let mut out = lines.join("\n");
    if truncated {
        let _ = write!(
            out,
            "\n[Stopped at {limit} results after {matched_files} files. Narrow the search with \
             path or glob, or raise limit.]"
        );
    } else if cut_short {
        out.push_str(&cut_short_note(&budget, "searched", "path or glob"));
    }
    Outcome::ok(out)
}

/// Most threads a `grep` searches files on.
const SEARCH_THREADS: usize = 8;
/// Files a `grep` searches on its own thread before it starts others: a small tree is done
/// before a thread would have started.
const SEARCHED_ALONE: usize = 48;

fn searcher(context_lines: usize) -> Searcher {
    SearcherBuilder::new()
        .line_number(true)
        .binary_detection(BinaryDetection::quit(0))
        .before_context(context_lines)
        .after_context(context_lines)
        .build()
}

/// What a search is looking for in each file and how it reports it.
#[derive(Clone, Copy)]
struct Spec<'a> {
    /// Paths are shown relative to it (see [`shown`]).
    workspace: &'a Path,
    mode: Mode,
    /// Lines of context around a match; `0` for none.
    context: usize,
}

/// What a `grep` has gathered so far, taking files one at a time in walk order.
struct Gathered<'a> {
    lines: Vec<String>,
    matched_files: usize,
    truncated: bool,
    limit: usize,
    spec: Spec<'a>,
}

impl Gathered<'_> {
    /// Adds the lines of one more file that matched, and says whether the limit is reached: the
    /// search is over, and what is left of the tree needs no looking at.
    fn add(&mut self, new_lines: Vec<String>) -> bool {
        self.matched_files += 1;
        if self.spec.mode == Mode::Content
            && self.spec.context > 0
            && !self.lines.is_empty()
            && self.lines.len() < self.limit
        {
            self.lines.push("--".to_owned());
        }
        for line in new_lines {
            if self.lines.len() >= self.limit {
                self.truncated = true;
                break;
            }
            self.lines.push(line);
        }
        self.truncated
    }
}

/// The lines `path` adds to the answer, or `None` when it has no match (or cannot be searched).
fn search_file(
    searcher: &mut Searcher,
    matcher: &RegexMatcher,
    spec: &Spec<'_>,
    path: &Path,
) -> Option<Vec<String>> {
    let mut sink = Collect {
        workspace: spec.workspace,
        path,
        name: std::cell::OnceCell::new(),
        mode: spec.mode,
        lines: Vec::new(),
        matches: 0,
        context: spec.context > 0,
    };
    if searcher.search_path(matcher, path, &mut sink).is_err() || sink.matches == 0 {
        return None;
    }
    Some(match spec.mode {
        Mode::Content => sink.lines,
        Mode::Files => vec![sink.name().to_owned()],
        Mode::Count => vec![format!("{}: {}", sink.name(), sink.matches)],
    })
}

/// Files handed to a thread at a time: a thread is woken once for several files, not once each.
const BATCH: usize = 8;

/// The answers for a run of files, in the order the files were handed over.
type Answers = Vec<Option<Vec<String>>>;

/// Threads searching the files `grep` hands them, whose answers come back in the order the files
/// were handed over.
struct Pool {
    jobs: Option<std::sync::mpsc::SyncSender<(usize, Vec<PathBuf>)>>,
    answers: std::sync::mpsc::Receiver<(usize, Answers)>,
    stop: std::sync::Arc<std::sync::atomic::AtomicBool>,
    /// Files not yet sent: they go in batches.
    waiting: Vec<PathBuf>,
    /// Answers that came before an earlier run's, by the number of the run's first file.
    early: std::collections::HashMap<usize, Answers>,
    /// Files sent so far, and the number of the next one to take an answer for.
    submitted: usize,
    next: usize,
}

impl Pool {
    fn start<'scope, 'env>(
        scope: &'scope std::thread::Scope<'scope, 'env>,
        threads: usize,
        matcher: &'env RegexMatcher,
        spec: &'env Spec<'env>,
    ) -> Self {
        use std::sync::atomic::Ordering;
        use std::sync::{Arc, Mutex, PoisonError, mpsc};
        let (jobs, taken) = mpsc::sync_channel::<(usize, Vec<PathBuf>)>(threads * 2);
        let (answer, answers) = mpsc::channel();
        let taken = Arc::new(Mutex::new(taken));
        let stop = Arc::new(std::sync::atomic::AtomicBool::new(false));
        for _ in 0..threads {
            let (taken, answer, stop) = (Arc::clone(&taken), answer.clone(), Arc::clone(&stop));
            scope.spawn(move || {
                let mut own = searcher(spec.context);
                loop {
                    let job = taken.lock().unwrap_or_else(PoisonError::into_inner).recv();
                    let Ok((first, paths)) = job else { break };
                    // Once the answer is complete the rest of the files are not looked at.
                    let lines = paths
                        .iter()
                        .map(|path| {
                            if stop.load(Ordering::Relaxed) {
                                None
                            } else {
                                search_file(&mut own, matcher, spec, path)
                            }
                        })
                        .collect();
                    if answer.send((first, lines)).is_err() {
                        break;
                    }
                }
            });
        }
        Self {
            jobs: Some(jobs),
            answers,
            stop,
            waiting: Vec::with_capacity(BATCH),
            early: std::collections::HashMap::new(),
            submitted: 0,
            next: 0,
        }
    }

    /// Takes `path` to be searched and takes in the answers that are ready. `true` when they
    /// complete the search.
    fn submit(&mut self, path: PathBuf, found: &mut Gathered<'_>) -> bool {
        self.waiting.push(path);
        if self.waiting.len() >= BATCH {
            self.send();
        }
        self.take(false, found)
    }

    /// Sends what is waiting.
    fn send(&mut self) {
        if self.waiting.is_empty() {
            return;
        }
        let paths = std::mem::replace(&mut self.waiting, Vec::with_capacity(BATCH));
        let count = paths.len();
        if let Some(jobs) = &self.jobs
            && jobs.send((self.submitted, paths)).is_ok()
        {
            self.submitted += count;
        }
    }

    /// Takes in the answers of the files handed over, waiting for them all.
    fn finish(&mut self, found: &mut Gathered<'_>) {
        self.send();
        // No more files are coming: when the threads have taken what was sent they end, so a thread
        // that panicked cannot leave this waiting for an answer for ever; the scope re-raises it.
        self.jobs.take();
        self.take(true, found);
    }

    /// Takes in answers in file order, those that are ready or, with `wait`, every one.
    fn take(&mut self, wait: bool, found: &mut Gathered<'_>) -> bool {
        use std::sync::mpsc::TryRecvError;
        while self.next < self.submitted {
            if let Some(run) = self.early.remove(&self.next) {
                self.next += run.len();
                if run
                    .into_iter()
                    .any(|lines| lines.is_some_and(|lines| found.add(lines)))
                {
                    return true;
                }
                continue;
            }
            let answer = if wait {
                self.answers.recv().map_err(|_| TryRecvError::Disconnected)
            } else {
                self.answers.try_recv()
            };
            let Ok((first, run)) = answer else {
                return false;
            };
            self.early.insert(first, run);
        }
        false
    }
}

impl Drop for Pool {
    fn drop(&mut self) {
        self.stop.store(true, std::sync::atomic::Ordering::Relaxed);
        self.jobs.take();
    }
}

/// The note a `grep` or `glob` that ran out of time ends with: it did not see the whole tree.
fn cut_short_note(budget: &Budget, done: &str, narrower: &str) -> String {
    format!(
        "\n[Stopped after {} s: the tree is large, so only part of it was {done}. Narrow it with \
         a {narrower}.]",
        budget.seconds()
    )
}

impl PartialEq for Mode {
    fn eq(&self, other: &Self) -> bool {
        std::mem::discriminant(self) == std::mem::discriminant(other)
    }
}

/// Collects one file's results.
struct Collect<'a> {
    workspace: &'a Path,
    path: &'a Path,
    /// How the file is shown, worked out when something first needs it: a file with no match
    /// never needs it.
    name: std::cell::OnceCell<String>,
    mode: Mode,
    lines: Vec<String>,
    matches: u64,
    context: bool,
}

impl Collect<'_> {
    fn name(&self) -> &str {
        self.name
            .get_or_init(|| shown_in(self.workspace, self.path))
    }

    fn line(&mut self, separator: char, number: Option<u64>, bytes: &[u8]) {
        let text = String::from_utf8_lossy(bytes);
        let text = text.trim_end_matches(['\n', '\r']);
        let name = self
            .name
            .get_or_init(|| shown_in(self.workspace, self.path));
        let number = number.unwrap_or(0);
        self.lines
            .push(match text.char_indices().nth(MAX_LINE_CHARS) {
                Some((cut, _)) => format!("{name}{separator}{number}{separator}{}…", &text[..cut]),
                None => format!("{name}{separator}{number}{separator}{text}"),
            });
    }
}

impl Sink for Collect<'_> {
    type Error = std::io::Error;

    fn matched(&mut self, _: &Searcher, found: &SinkMatch<'_>) -> Result<bool, Self::Error> {
        self.matches += 1;
        match self.mode {
            Mode::Content => {
                self.line(':', found.line_number(), found.bytes());
                Ok(true)
            }
            Mode::Files => Ok(false),
            Mode::Count => Ok(true),
        }
    }

    fn context(&mut self, _: &Searcher, found: &SinkContext<'_>) -> Result<bool, Self::Error> {
        if self.context && self.mode == Mode::Content {
            self.line('-', found.line_number(), found.bytes());
        }
        Ok(true)
    }

    fn context_break(&mut self, _: &Searcher) -> Result<bool, Self::Error> {
        if self.context && self.mode == Mode::Content {
            self.lines.push("--".to_owned());
        }
        Ok(true)
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct GlobArgs {
    pattern: String,
    path: Option<String>,
}

const MAX_FILES: usize = 500;

/// Finds files by name pattern.
#[derive(Debug, Default)]
pub struct Glob;

impl Tool for Glob {
    fn spec(&self) -> ToolSpec {
        ToolSpec {
            name: "glob".to_owned(),
            description: "Find files by glob, skipping .gitignore'd files. A pattern without `/` \
                          matches file names at any depth (`*.rs`); with `/` it matches paths \
                          relative to `path` (`src/**/*.rs`). Use it instead of find or ls in \
                          the shell."
                .to_owned(),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "pattern": {"type": "string"},
                    "path": {"type": "string", "description": "Directory to search. Default: the workspace."}
                },
                "required": ["pattern"],
                "additionalProperties": false
            }),
        }
    }

    fn is_read_only(&self, _input: &Value) -> bool {
        true
    }

    fn access(&self, input: &Value, context: &Context) -> Result<Access, String> {
        let args: GlobArgs = parse(self, input)?;
        Ok(Access::read(
            context.resolve(args.path.as_deref().unwrap_or(".")),
        ))
    }

    fn summary(&self, input: &Value) -> String {
        input
            .get("pattern")
            .and_then(Value::as_str)
            .unwrap_or("?")
            .to_owned()
    }

    fn run<'a>(&'a self, input: Value, context: &'a Context) -> BoxFuture<'a, Outcome> {
        Box::pin(async move {
            let args: GlobArgs = match parse(self, &input) {
                Ok(args) => args,
                Err(message) => return Outcome::error(message),
            };
            let context = context.clone();
            tokio::task::spawn_blocking(move || glob(&args, &context))
                .await
                .unwrap_or_else(|error| Outcome::error(format!("The search failed: {error}.")))
        })
    }
}

fn glob(args: &GlobArgs, context: &Context) -> Outcome {
    let root = context.resolve(args.path.as_deref().unwrap_or("."));
    if !root.is_dir() {
        return Outcome::error(format!("{} is not a directory.", shown(context, &root)));
    }
    let pattern = match NameGlob::new(&args.pattern) {
        Ok(pattern) => pattern,
        Err(message) => return Outcome::error(message),
    };
    let budget = Budget::for_search(context);
    let found: Vec<String> = walk_within(&root, &budget)
        .filter(|path| pattern.matches(&root, path))
        .map(|path| shown(context, &path))
        .collect();
    if found.is_empty() {
        let mut out = format!(
            "No files match `{}` in {}",
            args.pattern,
            shown(context, &root)
        );
        out.push_str(if budget.ran_out() {
            " in the part that was listed."
        } else {
            "."
        });
        if budget.ran_out() {
            out.push_str(&cut_short_note(&budget, "listed", "path or pattern"));
        }
        return Outcome::ok(out);
    }
    let mut out = found
        .iter()
        .take(MAX_FILES)
        .cloned()
        .collect::<Vec<_>>()
        .join("\n");
    if found.len() > MAX_FILES {
        let _ = write!(
            out,
            "\n[{} more files not shown. Use a narrower pattern or path.]",
            found.len() - MAX_FILES
        );
    }
    if budget.ran_out() {
        out.push_str(&cut_short_note(&budget, "listed", "path or pattern"));
    }
    Outcome::ok(out)
}

#[cfg(test)]
mod listing_tests {
    use super::*;

    #[test]
    fn the_top_level_of_a_directory_is_its_own_files_only_sorted_and_not_hidden() {
        let dir = tempfile::tempdir().expect("temporary directory");
        std::fs::create_dir_all(dir.path().join("sub")).expect("directory");
        for name in ["b.txt", "a.txt", ".secret", "sub/deep.txt"] {
            std::fs::write(dir.path().join(name), "x").expect("write");
        }
        assert_eq!(top_level_files(dir.path(), 10), ["a.txt", "b.txt"]);
        assert_eq!(top_level_files(dir.path(), 1), ["a.txt"], "up to the limit");
        assert_eq!(
            top_level_files(&dir.path().join("missing"), 10),
            Vec::<String>::new()
        );
    }
}

#[cfg(test)]
mod mention_tests {
    use std::time::Duration;

    use super::*;

    /// Runs git in `dir` without this machine's git configuration (it may sign commits, which a
    /// test must never wait on); nothing here ever commits.
    fn git(dir: &Path, args: &[&str]) {
        let status = std::process::Command::new("git")
            .arg("-C")
            .arg(dir)
            .args(args)
            .env("GIT_CONFIG_GLOBAL", "/dev/null")
            .env("GIT_CONFIG_NOSYSTEM", "1")
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .status()
            .expect("git runs");
        assert!(status.success(), "git {args:?}");
    }

    fn write(dir: &Path, name: &str) {
        let path = dir.join(name);
        std::fs::create_dir_all(path.parent().expect("a parent")).expect("directory");
        std::fs::write(path, "x").expect("write");
    }

    const LONG: Duration = Duration::from_secs(30);

    #[test]
    fn in_a_repository_git_says_which_files_are_there() {
        let dir = tempfile::tempdir().expect("temporary directory");
        let outside = tempfile::tempdir().expect("outside directory");
        let root = dir.path();
        git(root, &["init", "-q"]);
        write(root, ".gitignore");
        std::fs::write(root.join(".gitignore"), "*.log\n").expect("ignore file");
        for name in ["tracked.txt", "gone.txt", "forced.log"] {
            write(root, name);
        }
        git(
            root,
            &["add", "tracked.txt", "gone.txt", "-f", "forced.log"],
        );
        write(root, "untracked.txt");
        write(root, "ignored.log");
        // Indexed but deleted from disk; a nested repository; a link that leads out of the tree.
        std::fs::remove_file(root.join("gone.txt")).expect("remove");
        write(root, "nested/inner.txt");
        git(&root.join("nested"), &["init", "-q"]);
        write(outside.path(), "secret.txt");
        std::os::unix::fs::symlink(outside.path().join("secret.txt"), root.join("leak.txt"))
            .expect("link");

        let files = git_files(root, 1000, LONG, "git").expect("a repository");
        assert_eq!(
            files,
            [".gitignore", "forced.log", "tracked.txt", "untracked.txt"],
            "tracked and untracked files not ignored; a tracked-but-ignored one too; not an \
             ignored one, a deleted one, a nested repository or a link out of the tree"
        );
        assert_eq!(
            mention_files(root, 1000),
            files,
            "and that is what @ offers"
        );
        assert_eq!(
            git_files(root, 2, LONG, "git").expect("a repository").len(),
            2,
            "a limit"
        );
    }

    #[test]
    fn outside_a_repository_the_walk_is_used_and_skips_the_heavy_directories() {
        let dir = tempfile::tempdir().expect("temporary directory");
        let root = dir.path().join("plain");
        write(&root, "src/a.rs");
        write(&root, "node_modules/pkg/index.js");
        write(&root, ".cache/blob");
        write(&root, "notes.md");
        // Not a repository of its own: git either fails or (inside a parent repository that
        // ignores the directory) lists nothing, and either way the walk answers.
        assert_eq!(
            mention_files_with(&root, 1000, "git", LONG, LONG),
            ["notes.md", "src/a.rs"]
        );
        assert_eq!(
            workspace_files(&root, 1000),
            [
                ".cache/blob",
                "node_modules/pkg/index.js",
                "notes.md",
                "src/a.rs"
            ],
            "the repo map and the flow view still get everything the walk finds"
        );
    }

    #[test]
    fn without_git_the_walk_answers_and_with_no_time_git_never_hangs() {
        let dir = tempfile::tempdir().expect("temporary directory");
        let root = dir.path();
        git(root, &["init", "-q"]);
        write(root, "only.txt");
        git(root, &["add", "only.txt"]);

        assert_eq!(
            mention_files_with(root, 1000, "no-such-git-binary-for-this-test", LONG, LONG),
            ["only.txt"],
            "git is not there"
        );
        // No time at all: the watchdog kills git at once; what was read is kept or the walk
        // answers, and either way it is the one file, and quickly.
        let started = std::time::Instant::now();
        assert_eq!(
            mention_files_with(root, 1000, "git", Duration::ZERO, LONG),
            ["only.txt"]
        );
        assert!(started.elapsed() < Duration::from_secs(20), "no hang");
    }

    #[test]
    fn the_whole_list_is_workspace_files_to_the_limit_and_no_matter_the_time() {
        let dir = tempfile::tempdir().expect("temporary directory");
        for n in 0..300 {
            write(dir.path(), &format!("d{}/f{n}.txt", n % 7));
        }
        assert_eq!(workspace_files(dir.path(), 100_000).len(), 300);
        assert_eq!(workspace_files(dir.path(), 10).len(), 10, "up to the limit");
    }
}

#[cfg(test)]
mod budget_tests {
    use std::time::Duration;

    use super::*;

    fn tree(files: usize) -> tempfile::TempDir {
        let dir = tempfile::tempdir().expect("temporary directory");
        for n in 0..files {
            std::fs::write(dir.path().join(format!("f{n}.txt")), "needle\n").expect("write");
        }
        dir
    }

    #[test]
    fn a_walk_with_no_time_stops_at_once_and_remembers_it_did() {
        let dir = tree(20);
        let spent = Budget::new(Some(Duration::ZERO), Box::new(|| false));
        assert_eq!(walk_within(dir.path(), &spent).count(), 0);
        assert!(spent.ran_out(), "it says it ran out");

        let unlimited = Budget::unlimited();
        assert_eq!(walk_within(dir.path(), &unlimited).count(), 20);
        assert!(!unlimited.ran_out(), "a walk that finished did not run out");

        let plenty = Budget::new(Some(Duration::from_secs(60)), Box::new(|| false));
        assert_eq!(walk_within(dir.path(), &plenty).count(), 20);
        assert!(!plenty.ran_out());
    }

    #[test]
    fn a_cancelled_turn_stops_the_walk_too() {
        let dir = tree(20);
        let cancelled = Budget::new(None, Box::new(|| true));
        assert_eq!(walk_within(dir.path(), &cancelled).count(), 0);
        assert!(cancelled.ran_out());
    }

    #[test]
    fn the_interfaces_search_says_when_it_stopped_for_time() {
        let dir = tree(20);
        let cut = search_hits_within(dir.path(), "needle", 100, Duration::ZERO).expect("a search");
        assert!(
            cut.hits.is_empty() && cut.stopped,
            "nothing was searched, and it says so"
        );

        let whole = search_hits_within(dir.path(), "needle", 100, Duration::from_secs(60))
            .expect("a search");
        assert_eq!(whole.hits.len(), 20);
        assert!(!whole.stopped);
        assert_eq!(
            search_hits(dir.path(), "needle", 100)
                .expect("a search")
                .len(),
            20,
            "the plain version has no bound"
        );
    }

    #[test]
    fn the_time_a_search_has_is_ten_seconds_unless_the_environment_says_otherwise() {
        // The environment is not touched here (that is racy); the default is what is pinned.
        assert_eq!(SEARCH_WITHIN, Duration::from_secs(10));
        let note = cut_short_note(
            &Budget::new(Some(Duration::from_secs(10)), Box::new(|| false)),
            "searched",
            "path or glob",
        );
        assert!(
            note.contains("Stopped after 10 s") && note.contains("only part of it was searched"),
            "{note}"
        );
    }
}

#[cfg(test)]
mod parallel_tests {
    use prometheus_policy::{Mode as Access, Policy};

    use super::*;

    /// A workspace of about 330 files in directories whose names sort in the awkward ways (`a`
    /// before `a.rs` before `a-b.rs`, a capital, nested directories), some with no match, some
    /// with several, one binary, one in an ignored directory and one with a very long line.
    fn tree() -> (tempfile::TempDir, Context) {
        let dir = tempfile::tempdir().expect("temporary directory");
        let write = |name: &str, text: &str| {
            let path = dir.path().join(name);
            std::fs::create_dir_all(path.parent().expect("parent")).expect("directory");
            std::fs::write(path, text).expect("file");
        };
        write(".gitignore", "ignored/\n");
        write("ignored/x.txt", "needle\n");
        write("a.rs", "needle in a.rs\n");
        write("a/b.rs", "needle in a/b.rs\n");
        write("a-b.rs", "needle in a-b.rs\n");
        write("A.rs", "Needle in A.rs\n");
        write("bin.dat", "needle\0needle\n");
        write("long.txt", &format!("needle {}\n", "x".repeat(2_000)));
        for dir in 0..12 {
            for file in 0..27 {
                let mut text = String::new();
                for line in 0..(file % 5) {
                    let _ = writeln!(text, "context before {line}\nneedle {dir} {file} {line}");
                }
                text.push_str("Needle once\ntail\n");
                write(&format!("d{dir}/n{}/f{file}.txt", file % 3), &text);
            }
        }
        let policy = Policy::new(Access::WorkspaceWrite, dir.path(), false).expect("policy");
        let context = Context::new(policy, dir.path().join(".output"));
        (dir, context)
    }

    fn run(context: &Context, args: Value, workers: usize) -> String {
        let args: GrepArgs = serde_json::from_value(args).expect("arguments");
        let outcome = grep_on(&args, context, workers);
        assert!(!outcome.is_error, "{}", outcome.content);
        outcome.content
    }

    #[test]
    fn threads_change_how_long_a_search_takes_and_nothing_it_says() {
        let (_dir, context) = tree();
        let searches = [
            json!({"pattern": "needle"}),
            json!({"pattern": "needle", "limit": 1}),
            json!({"pattern": "needle", "limit": 7}),
            json!({"pattern": "needle", "limit": 61}),
            json!({"pattern": "needle", "limit": 100_000}),
            json!({"pattern": "needle", "ignore_case": true, "limit": 100_000}),
            json!({"pattern": "needle", "context": 1, "limit": 90}),
            json!({"pattern": "needle", "context": 2, "limit": 100_000}),
            json!({"pattern": "needle", "mode": "files", "limit": 100_000}),
            json!({"pattern": "needle", "mode": "files", "limit": 50}),
            json!({"pattern": "needle", "mode": "count", "limit": 100_000}),
            json!({"pattern": "needle", "mode": "count", "limit": 49}),
            json!({"pattern": "needle", "mode": "count", "glob": "*.txt", "limit": 300}),
            json!({"pattern": "needle", "glob": "d3/**/*.txt", "limit": 100_000}),
            json!({"pattern": "needle", "path": "d4", "mode": "files"}),
            json!({"pattern": "Needle once", "mode": "count", "limit": 100_000}),
            json!({"pattern": "nothing like this"}),
        ];
        for search in searches {
            let alone = run(&context, search.clone(), 1);
            for workers in [2, 4, 8] {
                assert_eq!(
                    run(&context, search.clone(), workers),
                    alone,
                    "{workers} threads, {search}"
                );
            }
        }
    }

    #[test]
    fn files_come_in_walk_order_and_the_limit_cuts_after_that_order() {
        let (_dir, context) = tree();
        let files = run(
            &context,
            json!({"pattern": "needle", "mode": "files", "limit": 100_000}),
            8,
        );
        let names: Vec<&str> = files.lines().collect();
        assert_eq!(&names[..3], ["a/b.rs", "a-b.rs", "a.rs"], "{names:?}");
        assert!(
            names
                .iter()
                .all(|name| !name.starts_with("ignored/") && *name != "bin.dat"),
            "ignored and binary files are left out"
        );
        let mut sorted = names.clone();
        sorted.sort_by(|a, b| Path::new(a).cmp(Path::new(b)));
        assert_eq!(names, sorted, "path order, as the walk gives it");

        let cut = run(
            &context,
            json!({"pattern": "needle", "mode": "files", "limit": 60}),
            8,
        );
        let cut: Vec<&str> = cut.lines().collect();
        assert_eq!(cut.len(), 61, "sixty files and the note");
        assert_eq!(&cut[..60], &names[..60]);
        assert_eq!(
            cut[60],
            "[Stopped at 60 results after 61 files. Narrow the search with path or glob, or \
             raise limit.]"
        );
    }

    #[test]
    fn the_same_search_gives_the_same_answer_every_time() {
        let (_dir, context) = tree();
        let search = json!({"pattern": "needle", "context": 1, "limit": 150});
        let first = run(&context, search.clone(), 8);
        for _ in 0..20 {
            assert_eq!(run(&context, search.clone(), 8), first);
        }
    }

    #[test]
    fn a_long_line_is_cut_and_only_files_that_match_are_named() {
        let (_dir, context) = tree();
        let found = run(
            &context,
            json!({"pattern": "needle x+", "glob": "long.txt"}),
            8,
        );
        assert!(found.starts_with("long.txt:1:needle xxx"), "{found}");
        assert!(found.ends_with('…'), "cut at 500 characters");
        assert_eq!(found.chars().count(), "long.txt:1:".len() + 500 + 1);
    }
}
