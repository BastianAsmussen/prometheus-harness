//! Keeping credentials away from the model, on both sides of a tool call.
//!
//! A harness reads whatever a call names, and a model reads whatever the harness hands back. A
//! key on disk is one call away from the provider's logs, so the guard has two halves:
//!
//! - **The door**: a call whose declared access reaches a place credentials live (an `.env`, an
//!   SSH private key, `credentials.toml`, the cloud CLIs' config) never runs. It is refused
//!   before the permission rules answer it, so no mode and no saved rule lets it through, and the
//!   model is told the call was *blocked, not refused*: the operator's guard against handing
//!   credentials to a model, which the same call keeps hitting. The list of places is
//!   [`sensitive`], and the paths a shell command names are read by [`names`]. A file a project
//!   commits on purpose (`.env.example`, `.env.defaults`) is not such a place, and a shell command
//!   that can only report a place's size or existence (`wc -c`, `ls`, `stat`, `test -f`, `file`)
//!   does not reach what is in it: see [`metadata_only`].
//! - **The egress**: every tool result, the operator's prompt, and everything else on its way to
//!   the model is masked by [`text`], which finds what has the *shape* of a secret: the token
//!   formats GitHub's secret scanning and gitleaks know by regex, PEM private keys, bearer and
//!   basic credentials, a URL's password, a secret-named assignment's value, and a long random
//!   value assigned to a name that sounds like a credential. A value masked this way is
//!   replaced by [`MASK`] before it leaves the process, and the model is told a credential was
//!   taken out of its result.
//!
//! The shape rules are the same ones `/export` uses ([`text`] is the binary's only masker), so a
//! conversation shared from the interface and a result sent to a provider agree on what a secret
//! is.
//!
//! What this cannot do is said plainly: a secret in a format none of these know, or a value a
//! tool assembled from pieces (`printf '%s%s' "$A" "$B"`), goes out as it was. The mask is a net
//! for the plain accident and a wall for the advertised places, not a proof.

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, PoisonError};

use prometheus_ai::{ContentBlock, Message};
use prometheus_policy::matches;
use serde_json::Value;

/// What stands where a secret was.
pub const MASK: &str = "[redacted]";

/// A kind of secret the detector knows, named as the model is told it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    /// A `-----BEGIN … PRIVATE KEY-----` block.
    PrivateKey,
    /// A token with a provider's own prefix: `sk-…`, `ghp_…`, `AKIA…`.
    Token,
    /// A credential after `Bearer`, or an `Authorization` header's value.
    Credential,
    /// The password in `scheme://user:password@host`.
    UrlPassword,
    /// The value of an assignment whose name ends in `token`, `secret`, `password` and the like.
    Assignment,
}

impl Kind {
    /// What to call it, for a person and for the model.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::PrivateKey => "a private key",
            Self::Token => "an API token",
            Self::Credential => "an access credential",
            Self::UrlPassword => "a password in a URL",
            Self::Assignment => "a credential's value",
        }
    }
}

/// `input` with its secrets masked, and how many of each kind there were.
#[must_use]
pub fn text(input: &str) -> (String, Vec<Kind>) {
    let mut found = Vec::new();
    let mut out = input.to_owned();
    for pass in [
        private_keys,
        url_passwords,
        credentials,
        assignments,
        tokens,
    ] {
        let (next, count, kind) = pass(&out);
        out = next;
        found.extend(std::iter::repeat_n(kind, count));
    }
    (out, found)
}

/// Whether `input` holds anything the detector knows.
#[must_use]
pub fn holds(input: &str) -> bool {
    !text(input).1.is_empty()
}

/// Why a place holds credentials, for the model and the operator; `None` when it is ordinary.
///
/// The places are named by what lives there rather than by who uses them: a model told "this is
/// where a service's key is kept" adjusts, one told only the file name guesses.
#[must_use]
pub fn sensitive(path: &Path) -> Option<&'static str> {
    let name = path
        .file_name()
        .map(|name| name.to_string_lossy().into_owned())
        .unwrap_or_default();
    let parts: Vec<String> = path
        .components()
        .map(|part| part.as_os_str().to_string_lossy().into_owned())
        .collect();
    if parts.iter().any(|part| part == ".ssh") {
        return Some("`~/.ssh` holds SSH keys, and the private ones sign in as the operator");
    }
    if parts.iter().any(|part| {
        matches!(
            part.as_str(),
            ".aws" | ".azure" | ".boto" | ".kube" | ".docker"
        )
    }) || parts
        .windows(2)
        .any(|pair| pair[0] == ".config" && pair[1] == "gcloud")
    {
        return Some("a cloud CLI's config directory holds keys");
    }
    if parts.iter().any(|part| part == ".gnupg") {
        return Some("GnuPG's config directory holds the operator's private keys");
    }
    if private_key_name(&name) {
        return Some("a private key file");
    }
    let secret_file = matches!(
        name.as_str(),
        ".netrc"
            | ".pgpass"
            | ".git-credentials"
            | ".gitconfig-credentials"
            | ".my.cnf"
            | ".terraformrc"
            | ".npmrc"
            | ".yarnrc.yml"
            | ".pypirc"
            | ".htpasswd"
            | "credentials.toml"
            | "auth.json"
            | "hosts.yml"
            | ".credentials.json"
            | "kimi-code.json"
            | "secrets.toml"
            | "secrets.json"
            | "secrets.yaml"
            | "secrets.yml"
    );
    // `.env` and its variants, but not `.envrc` (direnv reads it and it names paths more than
    // values) and not what merely starts with `.env` as a word. What a project commits as a
    // template or as defaults (`.env.example`, `.env.defaults`) holds no credential by
    // convention; a value in one that has the shape of a secret is still masked in a result.
    let template = name
        .rsplit_once('.')
        .is_some_and(|(_, ext)| TEMPLATE_EXTENSIONS.contains(&ext));
    let env_file = name == ".env" || name.starts_with(".env.");
    if secret_file || (env_file && !template) {
        return Some("a file where credentials are kept");
    }
    if parts.iter().any(|part| part == "credentials") {
        return Some("a credentials directory");
    }
    None
}

/// The last extension of an `.env.*` file that marks it as one a project commits on purpose: a
/// template (`example`, `sample`, `template`, `dist`) or the values every environment shares
/// (`defaults`). `.env.local`, `.env.production` and `.env.test.local` are not among them.
const TEMPLATE_EXTENSIONS: &[&str] = &["example", "sample", "template", "dist", "defaults"];

/// Whether a file name is a key's, by the names and extensions keys are written with.
fn private_key_name(name: &str) -> bool {
    if matches!(
        name,
        "id_rsa" | "id_dsa" | "id_ecdsa" | "id_ed25519" | "id_ecdsa_sk"
    ) || name.starts_with("id_rsa")
        || name.starts_with("id_ed25519")
    {
        return true;
    }
    let lower = name.to_ascii_lowercase();
    [".pem", ".key", ".p12", ".pfx", ".kdbx", ".jks", ".keystore"]
        .iter()
        .any(|extension| lower.ends_with(extension))
}

/// The paths `command` names, as far as its words can be read.
///
/// Every word after a redirection, and every word that starts with `.`, `/` or `~` and has a `/`
/// in it. This is a reading of the words, not a shell parse, so a path built at run time
/// (`f=~/.aws; cat "$f/x"`) is missed here and caught only if what it prints has the shape of a
/// secret.
///
/// The word has to look like a path: a bare `credentials` is a word a command may also be about
/// (`gh auth login` prints it), and stopping those would stop ordinary work for no gain.
#[must_use]
pub fn names(command: &str) -> Vec<PathBuf> {
    let mut paths = Vec::new();
    for word in command.split_whitespace() {
        let word = word.trim_matches(['"', '\'', ',', ';', '(', ')']);
        // `cat -- ~/.ssh/id_rsa`, and a flag's value (`--file=x`).
        let candidate = word.rsplit_once('=').map_or(word, |(_, value)| value);
        if candidate.is_empty() || candidate.starts_with('-') {
            continue;
        }
        let redirect = word.starts_with('<') || word.starts_with('>');
        let looks = candidate.starts_with(['.', '/', '~']) && candidate.contains('/');
        // A bare file name in the working directory is a path too: `cat .env`, `cat id_rsa`.
        // The detector decides, not the punctuation: a `.` anywhere, or a key's own name.
        let named = candidate.starts_with('.')
            || private_key_name(candidate)
            || (candidate.contains('.') && sensitive(Path::new(candidate)).is_some());
        if redirect || looks || named {
            paths.push(PathBuf::from(candidate.trim_start_matches(['<', '>'])));
        }
    }
    paths
}

/// A place a call would reach that holds credentials: the path as a person would name it, and
/// why the guard stops there.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Reached {
    /// The path, as the call or the command named it.
    pub path: String,
    /// Why it lives there: one of [`sensitive`]'s reasons.
    pub why: &'static str,
    /// Whether the call names it and the tree under it (`grep` of the workspace, `repo_map` of
    /// it) rather than the place itself.
    pub sweeps: bool,
    /// For a sweep: directories under the tree it names that hold nothing sensitive, as a place
    /// to point the call at instead. Empty otherwise, and when there is none.
    pub clean: Vec<String>,
}

/// The first place a call's declared access reaches that holds credentials, as [`sensitive`]
/// describes it.
///
/// What a call names itself is checked first: a `read` of `.env` is a call for the credentials,
/// whatever else it would touch. Then the paths a shell command names, and then, for a call that
/// reads a whole tree, the tree itself when something sensitive lives in it.
#[must_use]
pub fn reached(
    reads: &[PathBuf],
    writes: &[PathBuf],
    command: Option<&str>,
    workspace: &Path,
    sweeps: bool,
) -> Option<Reached> {
    let named = |path: &Path| {
        expanded(path).and_then(|full| {
            Some(Reached {
                path: path.display().to_string(),
                why: sensitive(&full)?,
                sweeps: false,
                clean: Vec::new(),
            })
        })
    };
    reads
        .iter()
        .chain(writes)
        .find_map(|path| named(path))
        .or_else(|| {
            command
                .into_iter()
                .flat_map(names_beyond_metadata)
                .find_map(|path| named(&path))
        })
        .or_else(|| {
            if !sweeps {
                return None;
            }
            let (root, found) = trees(reads, writes, workspace)?;
            Some(Reached {
                path: found.display().to_string(),
                why: sensitive(&found)?,
                sweeps: true,
                clean: clean_subtrees(&root, workspace),
            })
        })
}

/// The paths `command` names, leaving out the simple commands that only report a place's size or
/// existence ([`metadata_only`]): `wc -c .env.local` names it without reading it, and
/// `wc -c .env.local; cat .env.local` is judged command by command, so its `cat` still counts.
///
/// A command too tangled to read (a pipe, a redirection, a substitution, a backslash) is not
/// split at all: every word of it counts, as [`names`] reads them.
fn names_beyond_metadata(command: &str) -> Vec<PathBuf> {
    simple_commands(command).map_or_else(
        || names(command),
        |commands| {
            commands
                .iter()
                .filter(|words| !metadata_only(words))
                .flat_map(|words| names(&words.join(" ")))
                .collect()
        },
    )
}

/// The simple commands of `command`, each as its words with the quotes taken off, when the
/// command joins them only with `;`, `&&`, `||` or a newline.
///
/// `None` when anything else could make a command read what its words do not name: a pipe or `&`
/// (`ls .env | xargs cat`), a redirection, a substitution or expansion (`$(cat .env)`, `$f`),
/// a group, a backslash, an unclosed quote. Single quotes keep everything as it is; inside double
/// quotes only `$`, a backtick and a backslash are more than text.
fn simple_commands(command: &str) -> Option<Vec<Vec<String>>> {
    fn end_word(word: &mut Option<String>, words: &mut Vec<String>) {
        words.extend(word.take());
    }
    fn end_command(words: &mut Vec<String>, commands: &mut Vec<Vec<String>>) {
        if !words.is_empty() {
            commands.push(std::mem::take(words));
        }
    }
    let mut commands = Vec::new();
    let mut words = Vec::new();
    let mut word: Option<String> = None;
    let mut quote: Option<char> = None;
    let mut chars = command.chars().peekable();
    while let Some(c) = chars.next() {
        match (quote, c) {
            (Some('\''), '\'') | (Some('"'), '"') => quote = None,
            (Some('\''), _) => word.get_or_insert_default().push(c),
            (Some(_), '$' | '`' | '\\')
            | (None, '\\' | '$' | '`' | '<' | '>' | '(' | ')' | '{' | '}') => return None,
            (None, '\'' | '"') => {
                quote = Some(c);
                word.get_or_insert_default();
            }
            (None, '|' | '&') => {
                chars.next_if_eq(&c)?;
                end_word(&mut word, &mut words);
                end_command(&mut words, &mut commands);
            }
            (None, ';' | '\n') => {
                end_word(&mut word, &mut words);
                end_command(&mut words, &mut commands);
            }
            (None, _) if c.is_whitespace() => end_word(&mut word, &mut words),
            _ => word.get_or_insert_default().push(c),
        }
    }
    if quote.is_some() {
        return None;
    }
    end_word(&mut word, &mut words);
    end_command(&mut words, &mut commands);
    Some(commands)
}

/// Whether a simple command can only report a path's size, existence or kind, and so does not
/// reach what is in it: `wc -c`, `ls`, `stat`, `file`, `test -f`, `[ -e … ]`.
///
/// Judged by the command and its flags together, on a short list of both: a flag that reads a
/// list of names from a file (`wc --files0-from=.env`, `file -f .env`) is not on it, since the
/// error it prints can quote the file. Everything else, `cat`, `head`, `grep`, `cp`, a shell, is a
/// reader and is not metadata whatever its arguments.
fn metadata_only(words: &[String]) -> bool {
    let Some((head, rest)) = words.split_first() else {
        return false;
    };
    match head.as_str() {
        "wc" => flags_only(
            rest,
            "clwmL",
            &[
                "--bytes",
                "--chars",
                "--lines",
                "--words",
                "--max-line-length",
            ],
            false,
        ),
        "ls" => flags_only(
            rest,
            "aAlhdFi1tSrRsGpnLcu",
            &[
                "--all",
                "--almost-all",
                "--human-readable",
                "--directory",
                "--size",
                "--classify",
                "--recursive",
                "--reverse",
                "--inode",
            ],
            false,
        ),
        "stat" => flags_only(
            rest,
            "Lft",
            &["--dereference", "--terse", "--file-system"],
            true,
        ),
        "file" => flags_only(
            rest,
            "biL",
            &[
                "--brief",
                "--mime",
                "--mime-type",
                "--mime-encoding",
                "--dereference",
            ],
            false,
        ),
        "test" => file_test(rest),
        "[" => rest
            .split_last()
            .is_some_and(|(close, inner)| close == "]" && file_test(inner)),
        _ => false,
    }
}

/// Whether `words` are only flags from the lists, then operands: `short` is the letters a
/// combined short flag (`-cl`) may be made of and `long` the long flags allowed whole.
/// `format` also allows what `stat` takes for the shape of its output (`-c`/`--format=…`).
fn flags_only(words: &[String], short: &str, long: &[&str], format: bool) -> bool {
    let mut words = words.iter();
    while let Some(word) = words.next() {
        if word == "--" {
            return true;
        }
        if let Some(name) = word.strip_prefix("--") {
            let formatted = format && (name.starts_with("format=") || name.starts_with("printf="));
            if !formatted && !long.contains(&word.as_str()) {
                return false;
            }
        } else if let Some(letters) = word.strip_prefix('-').filter(|rest| !rest.is_empty()) {
            if format && letters == "c" {
                // The next word is the format, not a path.
                if words.next().is_none() {
                    return false;
                }
            } else if !letters.chars().all(|letter| short.contains(letter)) {
                return false;
            }
        }
    }
    true
}

/// Whether `words` are one test of a file's existence or kind and a path: `-f x`, `-e x`.
fn file_test(words: &[String]) -> bool {
    matches!(words, [op, _]
    if matches!(
        op.as_str(),
        "-e" | "-f" | "-d" | "-s" | "-r" | "-w" | "-x" | "-L" | "-h" | "-S" | "-b" | "-c" | "-p"
    ))
}

/// Directories directly under `root` whose trees hold nothing [`sensitive`], a few of them, as
/// the places a sweep can be pointed at instead.
fn clean_subtrees(root: &Path, workspace: &Path) -> Vec<String> {
    let Ok(entries) = std::fs::read_dir(root) else {
        return Vec::new();
    };
    let mut dirs: Vec<PathBuf> = entries
        .flatten()
        .filter(|entry| {
            entry.file_type().is_ok_and(|kind| kind.is_dir())
                && !SKIPPED.contains(&entry.file_name().to_string_lossy().as_ref())
        })
        .map(|entry| entry.path())
        .collect();
    dirs.sort();
    dirs.into_iter()
        .filter(|dir| {
            sensitive(dir).is_none()
                && first_sensitive(dir, workspace, 1, FIRST_SENSITIVE_ENTRIES).is_none()
        })
        .take(CLEAN_SUGGESTIONS)
        .map(|dir| dir.display().to_string())
        .collect()
}

/// How many clean directories a blocked sweep names.
const CLEAN_SUGGESTIONS: usize = 4;

/// `path` with a leading `~` read as the operator's home, since a word of a command names one
/// that way and only the shell would expand it.
fn expanded(path: &Path) -> Option<PathBuf> {
    let text = path.to_string_lossy();
    if let Some(rest) = text.strip_prefix("~/") {
        let home = std::env::var_os("HOME").map(PathBuf::from)?;
        return Some(home.join(rest));
    }
    Some(path.to_path_buf())
}

/// The tree a call would read whole, when something sensitive lives in it, with the first such
/// place: `grep` of a tree, `repo_map` of one.
///
/// Such a call is not stopped for what it is for but for what it would reach: walking from the
/// root it names, it meets an `.env` or a key under it. So it runs only when the tree holds
/// nothing [`sensitive`]. It exists for the tools that walk every file regardless of
/// `.gitignore` (`repo_map` keeps a parse cache keyed by path).
///
/// Only a call that says it sweeps is asked ([`crate::Tool::sweeps`]): `ls` of one directory, a
/// path that names a file, and a `glob` that lists names read no content they did not ask for.
#[must_use]
pub fn trees(
    reads: &[PathBuf],
    writes: &[PathBuf],
    workspace: &Path,
) -> Option<(PathBuf, PathBuf)> {
    let mut candidates: Vec<PathBuf> = reads
        .iter()
        .chain(writes)
        .filter_map(|root| expanded(root))
        .collect();
    candidates.sort();
    candidates.dedup();
    let swept = candidates.into_iter().find(|full| {
        // Whether it is a directory inside the workspace is the resolver's answer, since a
        // symlink on the way there (a `/tmp` that is really `/private/tmp`) makes the plain
        // path differ from the one the policy holds.
        let resolved = prometheus_policy::resolve(workspace, full);
        resolved.is_dir() && resolved.starts_with(workspace)
    })?;
    let found = first_sensitive(&swept, workspace, 0, FIRST_SENSITIVE_ENTRIES)?;
    Some((swept, found))
}

/// How many files a sweep's check reads before it gives up and takes the tree for clean. A walk
/// that meets no credential in that many ordinary files is the ordinary case, and a whole tree
/// must not sit between a model and its first `grep`.
const FIRST_SENSITIVE_ENTRIES: usize = 20_000;

/// The first place under `dir` that [`sensitive`] names, depth first, in name order, looking at
/// no more than `budget` entries in all.
fn first_sensitive(dir: &Path, workspace: &Path, depth: usize, budget: usize) -> Option<PathBuf> {
    if budget == 0 || depth > MAX_DEPTH {
        return None;
    }
    let mut entries: Vec<std::fs::DirEntry> = std::fs::read_dir(dir)
        .ok()?
        .flatten()
        .filter(|entry| !SKIPPED.contains(&entry.file_name().to_string_lossy().as_ref()))
        .collect();
    entries.sort_by_key(std::fs::DirEntry::file_name);
    for entry in entries {
        let path = entry.path();
        if sensitive(&path).is_some() {
            return Some(path);
        }
        if !entry.file_type().is_ok_and(|kind| kind.is_dir()) || !path.starts_with(workspace) {
            continue;
        }
        if let Some(found) = first_sensitive(&path, workspace, depth + 1, budget / 2) {
            return Some(found);
        }
    }
    None
}

/// Directories a sweep's check does not enter: a build's output, a package cache and git's own
/// state hold no credential a `grep` would show, and walking them can be the whole tree.
const SKIPPED: &[&str] = &[
    ".git",
    // The harness's own state and data: a sweep of a project does not read into them, and a
    // test sets them inside its workspace. Naming one as the path still checks it.
    ".state",
    ".data",
    "target",
    "node_modules",
    "__pycache__",
    ".cache",
    ".venv",
    ".gradle",
    ".next",
];

/// How deep the sweep's check looks: deep enough for `crates/x/src/.env`-shaped trees, shallow
/// enough not to descend into a checked-out dependency.
const MAX_DEPTH: usize = 12;

/// What the model is told when a call was stopped at the door: what was blocked and why, what to
/// do instead, and that the value is not to be guessed.
#[must_use]
pub fn blocked(reached: &Reached) -> String {
    let what = if reached.sweeps {
        format!(
            "Blocked before it ran: it reads a whole tree, and `{}` in it is {}",
            reached.path, reached.why
        )
    } else {
        format!(
            "Blocked before it ran: `{}` is {}",
            reached.path, reached.why
        )
    };
    let way_out = if reached.sweeps {
        let instead = if reached.clean.is_empty() {
            String::new()
        } else {
            format!(" (for example {})", reached.clean.join(", "))
        };
        format!(
            "Narrow the call to the files you need: give `path` a directory that does not hold \
             that file{instead}, or `read` files by name. A `glob` does not help: the guard \
             checks the path, not the glob."
        )
    } else {
        "Do not retry it or work around it (`cat`, `cp`, `base64`, another tool, a path that \
         means the same file). Whether it exists and how big it is can still be asked (`ls`, \
         `wc -c`, `test -f`)."
            .to_owned()
    };
    format!(
        "{what}. The operator's guard against handing credentials to a model stops this, so the \
         same call keeps failing whatever the permissions and whatever was allowed before. This is \
         a block, not a refusal of the work: {way_out} If the task needs a value from it, ask the \
         operator for that value or have them do the step. Do not guess or invent the value: say \
         it is unavailable."
    )
}

/// The gate that keeps credentials out of what a session sends to a model, shared by the main
/// agent and every subagent it starts: the settings, and what the operator has been told so far.
///
/// The door ([`reached`]) and the egress are both decided here, so a session has one answer to
/// "is this allowed" whoever asks.
#[derive(Debug, Clone, Default)]
pub struct Guard(Arc<Mutex<State>>);

/// What the guard holds besides its settings.
#[derive(Debug, Default)]
struct State {
    settings: Settings,
    /// The kinds of secret removed so far, for the operator's notice: told once per kind.
    told: BTreeSet<&'static str>,
}

/// How far a session's guard goes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Settings {
    /// Whether a call that would reach a credential is stopped. Off only when the operator turned
    /// it off, and says so: then a secret in a result is still masked on its way out.
    pub block: bool,
    /// Places an operator vouched for: a fixture holding a made-up key, a test's own tree.
    pub allow: Vec<PathBuf>,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            block: true,
            allow: Vec::new(),
        }
    }
}

impl Guard {
    /// A guard that stops calls and masks results, as the session starts.
    #[must_use]
    pub fn new(settings: Settings) -> Self {
        Self(Arc::new(Mutex::new(State {
            settings,
            told: BTreeSet::new(),
        })))
    }

    /// A guard whose door is open but whose mask is on: what a context made by hand starts with,
    /// and what a session that did not configure one gets. A result's credential is still
    /// removed before the model reads it.
    #[must_use]
    pub fn unlocked() -> Self {
        Self::new(Settings {
            block: false,
            allow: Vec::new(),
        })
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, State> {
        self.0.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// The settings, as they are now.
    #[must_use]
    pub fn settings(&self) -> Settings {
        self.lock().settings.clone()
    }

    /// The place `call` would reach that holds credentials, when the guard stops it: `None` when
    /// nothing sensitive is reached, when the operator allowed that place, or when the guard is
    /// only masking.
    #[must_use]
    pub fn door(
        &self,
        reads: &[PathBuf],
        writes: &[PathBuf],
        command: Option<&str>,
        workspace: &Path,
        sweeps: bool,
    ) -> Option<Reached> {
        let settings = self.settings();
        if !settings.block {
            return None;
        }
        let reached = reached(reads, writes, command, workspace, sweeps)?;
        let named = Path::new(&reached.path);
        let allowed = settings
            .allow
            .iter()
            .any(|root| matches(&root.to_string_lossy(), named));
        (!allowed).then_some(reached)
    }

    /// `input` with credentials masked, and the kind of each found.
    #[must_use]
    pub fn mask(&self, input: &str) -> (String, Vec<Kind>) {
        text(input)
    }

    /// Records that the operator is to be told about `found`, returning the kind if this is the
    /// first of it this session.
    #[must_use]
    pub fn tell(&self, found: &[Kind]) -> Option<&'static str> {
        let mut fresh = None;
        let mut state = self.lock();
        for kind in found {
            if state.told.insert(kind.name()) {
                fresh = Some(kind.name());
            }
        }
        fresh
    }
}

/// `blocks` with their text masked, and what was found.
///
/// The kinds come back each once, and the way they are named for the model. Images and provider
/// blocks are left as they are: a picture's pixels are nothing a masker of text can read.
#[must_use]
pub fn mask_blocks(blocks: Vec<ContentBlock>) -> (Vec<ContentBlock>, Vec<Kind>, Vec<&'static str>) {
    let mut found: Vec<Kind> = Vec::new();
    let masked = blocks
        .into_iter()
        .map(|block| mask_block(block, &mut found))
        .collect();
    let mut names: Vec<&'static str> = Vec::new();
    for kind in &found {
        if !names.contains(&kind.name()) {
            names.push(kind.name());
        }
    }
    (masked, found, names)
}

/// What the operator is told, once per kind of secret, when one is taken out of a result: the
/// value is named by what it is, never shown, and the model is told in its own result too.
#[must_use]
pub fn notice(kind: &'static str) -> String {
    format!(
        "a secret was masked before the model read it: {kind}. The value is not in the \
         conversation or the session file, and the model was told a credential was taken out."
    )
}

/// `message` with its text masked, in place. What the guard has already been told is not told
/// again: this is the last checkpoint before a request, and the notes came with the text.
pub fn mask_message(message: &mut Message) {
    let (Message::User { content } | Message::Assistant { content }) = message;
    let blocks = std::mem::take(content);
    *content = mask_blocks(blocks).0;
}

/// `block` with its text masked, and what was found added to `found`: its text, its reasoning,
/// a call's arguments and a result's content. A provider block this crate does not model stays
/// as it was: echoing it back unchanged is what the provider that sent it expects.
fn mask_block(block: ContentBlock, found: &mut Vec<Kind>) -> ContentBlock {
    match block {
        ContentBlock::Text { text: body } => {
            let (masked, kinds) = text(&body);
            found.extend(kinds);
            ContentBlock::Text { text: masked }
        }
        ContentBlock::Thinking {
            thinking,
            signature,
        } => {
            let (masked, kinds) = text(&thinking);
            found.extend(kinds);
            ContentBlock::Thinking {
                thinking: masked,
                signature,
            }
        }
        ContentBlock::ToolResult {
            tool_use_id,
            content,
            is_error,
        } => {
            let (masked, kinds) = text(&content);
            found.extend(kinds);
            ContentBlock::ToolResult {
                tool_use_id,
                content: masked,
                is_error,
            }
        }
        ContentBlock::ToolUse {
            id,
            name,
            input,
            input_error,
        } => ContentBlock::ToolUse {
            id,
            name,
            input: mask_value(input, found),
            input_error: input_error.map(|raw| {
                let (masked, kinds) = text(&raw);
                found.extend(kinds);
                masked
            }),
        },
        ContentBlock::Note {
            source,
            text: note,
            turn,
        } => {
            let (masked, kinds) = text(&note);
            found.extend(kinds);
            ContentBlock::Note {
                source,
                text: masked,
                turn,
            }
        }
        other => other,
    }
}

/// A JSON value with its strings masked, and a string under a secret-sounding name masked whole.
fn mask_value(input: Value, found: &mut Vec<Kind>) -> Value {
    match input {
        Value::String(string) => {
            let (string, kinds) = text(&string);
            found.extend(kinds);
            Value::String(string)
        }
        Value::Array(items) => Value::Array(
            items
                .into_iter()
                .map(|item| mask_value(item, found))
                .collect(),
        ),
        Value::Object(object) => Value::Object(
            object
                .into_iter()
                .map(|(name, inner)| {
                    let replaced = match inner {
                        Value::String(string) if masks_whole(&name, &string) => {
                            found.push(Kind::Assignment);
                            Value::String(MASK.to_owned())
                        }
                        other => mask_value(other, found),
                    };
                    (name, replaced)
                })
                .collect(),
        ),
        other => other,
    }
}

/// What is added to a result a secret was taken out of, so the model knows it is not looking at
/// what the tool actually wrote.
#[must_use]
pub fn taken(count: usize, kinds: &[Kind]) -> String {
    let mut named: Vec<&'static str> = kinds.iter().map(|kind| kind.name()).collect();
    named.dedup();
    format!(
        "\n[{} {} removed from this result before you saw it: {}. The harness blocks credentials \
         from reaching a model, so the value is not available this way, and the call that read it \
         was not refused but stopped at that guard. Do not repeat the call to see the value. If \
         you need it, ask the operator.]",
        count,
        if count == 1 {
            "secret was"
        } else {
            "secrets were"
        },
        named.join(", "),
    )
}

// ---- the shapes ----

/// Whether `byte` can be part of a token or a name.
const fn token_byte(byte: u8) -> bool {
    byte.is_ascii_alphanumeric() || matches!(byte, b'_' | b'-' | b'.')
}

/// `-----BEGIN … PRIVATE KEY-----` up to its `-----END …-----`, or to the end of the text when
/// there is none.
fn private_keys(input: &str) -> (String, usize, Kind) {
    const BEGIN: &str = "-----BEGIN ";
    let mut out = String::with_capacity(input.len());
    let mut rest = input;
    let mut masked = 0;
    while let Some(start) = rest.find(BEGIN) {
        let after = &rest[start + BEGIN.len()..];
        let label_end = after.find("-----").unwrap_or(after.len());
        if !after[..label_end].contains("PRIVATE KEY") {
            out.push_str(&rest[..start + BEGIN.len()]);
            rest = after;
            continue;
        }
        out.push_str(&rest[..start]);
        out.push_str(MASK);
        masked += 1;
        rest = after.find("-----END ").map_or("", |end| {
            let tail = &after[end + "-----END ".len()..];
            tail.find("-----")
                .map_or("", |close| &tail[close + "-----".len()..])
        });
    }
    out.push_str(rest);
    (out, masked, Kind::PrivateKey)
}

/// The password of `scheme://user:password@host`.
fn url_passwords(input: &str) -> (String, usize, Kind) {
    let mut out = String::with_capacity(input.len());
    let mut rest = input;
    let mut masked = 0;
    while let Some(at) = rest.find("://") {
        let head = at + 3;
        out.push_str(&rest[..head]);
        rest = &rest[head..];
        let end = rest
            .find(|c: char| {
                c == '/' || c == '?' || c == '#' || c.is_whitespace() || c == '"' || c == '\''
            })
            .unwrap_or(rest.len());
        let authority = &rest[..end];
        if let Some(sign) = authority.rfind('@')
            && let Some(colon) = authority[..sign].find(':')
            && sign > colon + 1
            && !authority[colon + 1..sign].starts_with("[redacted")
        {
            out.push_str(&authority[..=colon]);
            out.push_str(MASK);
            out.push_str(&authority[sign..]);
            masked += 1;
        } else {
            out.push_str(authority);
        }
        rest = &rest[end..];
    }
    out.push_str(rest);
    (out, masked, Kind::UrlPassword)
}

/// The token after `Bearer`, and the credential of an `Authorization:` header.
fn credentials(input: &str) -> (String, usize, Kind) {
    let lower = input.to_ascii_lowercase();
    let mut out = String::with_capacity(input.len());
    let mut at = 0;
    let mut masked = 0;
    while at < input.len() {
        let bearer = lower[at..]
            .find("bearer ")
            .map(|i| (at + i, "bearer ".len()));
        let header = lower[at..]
            .find("authorization:")
            .map(|i| (at + i, "authorization:".len()));
        let Some((found, width)) = [bearer, header]
            .into_iter()
            .flatten()
            .min_by_key(|(i, _)| *i)
        else {
            break;
        };
        let mut start = found + width;
        // After `Authorization:` comes a scheme (`Bearer`, `Basic`, `Token`), then the credential.
        if lower[found..].starts_with("authorization:") {
            start += input[start..].len() - input[start..].trim_start().len();
            let scheme = input[start..]
                .find(char::is_whitespace)
                .unwrap_or(input.len() - start);
            start += scheme;
        }
        start += input[start..].len() - input[start..].trim_start_matches([' ', '\t']).len();
        let length = input.as_bytes()[start..]
            .iter()
            .take_while(|byte| token_byte(**byte) || matches!(byte, b'~' | b'+' | b'/' | b'='))
            .count();
        out.push_str(&input[at..start]);
        if length >= 8 && !input[start..start + length].starts_with("[redacted") {
            out.push_str(MASK);
            masked += 1;
        } else {
            out.push_str(&input[start..start + length]);
        }
        at = start + length;
    }
    out.push_str(&input[at..]);
    (out, masked, Kind::Credential)
}

/// Names whose value is a secret: they end in one of these, so `max_tokens` and `tokenizer` do
/// not, and `OPENAI_API_KEY` and `db-password` do.
const SECRET_SUFFIXES: &[&str] = &[
    "API_KEY",
    "APIKEY",
    "SECRET",
    "SECRET_KEY",
    "ACCESS_KEY",
    "PRIVATE_KEY",
    "PASSWORD",
    "PASSWD",
    "PASSPHRASE",
    "TOKEN",
    "CREDENTIAL",
    "CREDENTIALS",
];

fn secret_name(name: &str) -> bool {
    let upper = name.to_ascii_uppercase().replace('-', "_");
    SECRET_SUFFIXES.iter().any(|suffix| upper.ends_with(suffix))
}

/// Whether `value`, kept under `name`, is a secret even though it has no shape of its own.
///
/// A value under `api_key` is one, a value under `max_tokens` or a placeholder is not. The masker
/// of a JSON object reads its keys through this.
#[must_use]
pub fn masks_whole(name: &str, value: &str) -> bool {
    secret_name(name) && worth_masking(value)
}

/// Whether a value given to a secret-sounding name is worth masking: long enough, not a plain
/// number, not code (`Option<String>`, `$TOKEN`, `foo()`), not already a placeholder.
fn worth_masking(value: &str) -> bool {
    let value = value.trim();
    if value.len() < 8 || value.bytes().all(|byte| byte.is_ascii_digit()) {
        return false;
    }
    if value.starts_with(['$', '%', '<', '{', '@', '*', '[', '(']) {
        return false;
    }
    if value.contains(['<', '>', '(', ')', '[', ']', '{', '}']) || value.contains("::") {
        return false;
    }
    let lower = value.to_ascii_lowercase();
    if lower.starts_with("xxx") || ["null", "none", "true", "false"].contains(&lower.as_str()) {
        return false;
    }
    // Words and identifiers are not secrets; a secret has a digit in it, or is long.
    value.bytes().any(|byte| byte.is_ascii_digit()) || value.len() >= 16
}

/// The value of `NAME=value`, `name: value` and `"name": "value"` where the name is a secret's.
fn assignments(input: &str) -> (String, usize, Kind) {
    let bytes = input.as_bytes();
    let mut out = String::with_capacity(input.len());
    let mut at = 0;
    let mut cursor = 0;
    let mut masked = 0;
    while cursor < bytes.len() {
        if !token_byte(bytes[cursor]) {
            cursor += 1;
            continue;
        }
        let name_start = cursor;
        while cursor < bytes.len() && token_byte(bytes[cursor]) {
            cursor += 1;
        }
        let name = &input[name_start..cursor];
        if !secret_name(name) {
            continue;
        }
        let mut probe = cursor;
        if matches!(bytes.get(probe), Some(b'"' | b'\'')) {
            probe += 1;
        }
        while matches!(bytes.get(probe), Some(b' ' | b'\t')) {
            probe += 1;
        }
        if !matches!(bytes.get(probe), Some(b'=' | b':')) || bytes.get(probe + 1) == Some(&b':') {
            continue;
        }
        probe += 1;
        while matches!(bytes.get(probe), Some(b' ' | b'\t')) {
            probe += 1;
        }
        let quote = match bytes.get(probe) {
            Some(&q @ (b'"' | b'\'')) => {
                probe += 1;
                Some(q)
            }
            _ => None,
        };
        let end = bytes[probe..]
            .iter()
            .position(|byte| {
                quote.map_or_else(
                    || {
                        byte.is_ascii_whitespace()
                            || matches!(byte, b',' | b';' | b'}' | b')' | b'&' | b'"' | b'\'')
                    },
                    |q| *byte == q || *byte == b'\n',
                )
            })
            .map_or(bytes.len(), |offset| probe + offset);
        if !worth_masking(&input[probe..end]) {
            continue;
        }
        out.push_str(&input[at..probe]);
        out.push_str(MASK);
        masked += 1;
        at = end;
        cursor = end;
    }
    out.push_str(&input[at..]);
    (out, masked, Kind::Assignment)
}

/// Whether a run of token characters is a well-known secret format.
fn secret_token(run: &str) -> bool {
    let length = run.len();
    let tail_is =
        |prefix: &str, check: &dyn Fn(&str) -> bool| run.strip_prefix(prefix).is_some_and(check);
    if tail_is("sk-", &|rest| rest.len() >= 17) {
        return true;
    }
    if ["sk_live_", "sk_test_", "rk_live_", "glpat-", "github_pat_"]
        .iter()
        .any(|prefix| run.starts_with(prefix) && length >= prefix.len() + 12)
    {
        return true;
    }
    if ["ghp_", "gho_", "ghu_", "ghs_", "ghr_", "npm_", "hf_"]
        .iter()
        .any(|prefix| run.starts_with(prefix) && length >= prefix.len() + 20)
    {
        return true;
    }
    if (run.starts_with("AKIA") || run.starts_with("ASIA"))
        && length == 20
        && run
            .bytes()
            .all(|byte| byte.is_ascii_uppercase() || byte.is_ascii_digit())
    {
        return true;
    }
    if run.starts_with("AIza") && length == 39 {
        return true;
    }
    if run.len() >= 15
        && run.starts_with("xox")
        && matches!(
            run.as_bytes().get(3),
            Some(b'a' | b'b' | b'p' | b'r' | b's')
        )
        && run.as_bytes().get(4) == Some(&b'-')
    {
        return true;
    }
    // A JWT: three base64url parts, the first of which opens a JSON object.
    if run.starts_with("eyJ") && length >= 30 {
        let parts: Vec<&str> = run.split('.').collect();
        return parts.len() == 3 && parts.iter().all(|part| !part.is_empty());
    }
    false
}

/// Well-known secret formats, wherever they stand.
fn tokens(input: &str) -> (String, usize, Kind) {
    let bytes = input.as_bytes();
    let mut out = String::with_capacity(input.len());
    let mut at = 0;
    let mut cursor = 0;
    let mut masked = 0;
    while cursor < bytes.len() {
        if !token_byte(bytes[cursor]) {
            cursor += 1;
            continue;
        }
        let start = cursor;
        while cursor < bytes.len() && token_byte(bytes[cursor]) {
            cursor += 1;
        }
        // A sentence's full stop is not part of the token.
        let mut end = cursor;
        while end > start && bytes[end - 1] == b'.' {
            end -= 1;
        }
        if secret_token(&input[start..end]) {
            out.push_str(&input[at..start]);
            out.push_str(MASK);
            masked += 1;
            at = end;
        }
    }
    out.push_str(&input[at..]);
    (out, masked, Kind::Token)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn masked(input: &str) -> String {
        text(input).0
    }

    #[test]
    fn well_known_token_formats_are_masked_wherever_they_stand() {
        for secret in [
            "sk-proj-abcdefghijklmnopqrstuvwx",
            "sk-ant-api03-AbCdEfGhIjKlMnOpQrStUv",
            "ghp_abcdefghijklmnopqrstuvwxyz0123456789",
            "github_pat_11ABCDEFG0abcdefghijkl",
            "AKIAIOSFODNN7EXAMPLE",
            "xoxb-123456789012-abcdefghijkl",
            "AIzaSyA-abcdefghijklmnopqrstuvwxyz01234",
            "glpat-abcdefghijklmnopqrst",
            "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.dBjftJeZ4CVPmB92K27uhbUJU1p1r",
        ] {
            let (out, found) = text(&format!("use {secret}. then go on"));
            assert_eq!(out, "use [redacted]. then go on", "{secret}");
            assert_eq!(found, [Kind::Token], "{secret}");
        }
    }

    #[test]
    fn a_private_key_block_is_masked_whole() {
        let pem = "before\n-----BEGIN OPENSSH PRIVATE KEY-----\nb3BlbnNzaC1rZXk\nAAAA\n-----END OPENSSH PRIVATE KEY-----\nafter";
        assert_eq!(masked(pem), "before\n[redacted]\nafter");
        // A public key or a certificate is not one.
        let cert = "-----BEGIN CERTIFICATE-----\nMIIB\n-----END CERTIFICATE-----";
        assert_eq!(masked(cert), cert);
        // An unterminated block is masked to the end rather than left half in view.
        assert_eq!(
            masked("x\n-----BEGIN RSA PRIVATE KEY-----\nMIIEow"),
            "x\n[redacted]"
        );
    }

    #[test]
    fn bearer_tokens_and_authorization_headers_lose_their_credential() {
        assert_eq!(
            masked("curl -H 'Authorization: Bearer abcDEF123456789' https://x"),
            "curl -H 'Authorization: Bearer [redacted]' https://x"
        );
        assert_eq!(
            masked("Authorization: Basic dXNlcjpwYXNzd29yZA=="),
            "Authorization: Basic [redacted]"
        );
        assert_eq!(
            masked("send a bearer of bad news"),
            "send a bearer of bad news"
        );
    }

    #[test]
    fn a_password_in_a_url_is_masked_and_the_rest_of_it_stays() {
        assert_eq!(
            masked("clone https://alice:hunter2hunter2@git.example.com/repo.git now"),
            "clone https://alice:[redacted]@git.example.com/repo.git now"
        );
        assert_eq!(
            masked("https://git.example.com/a@b"),
            "https://git.example.com/a@b"
        );
        assert_eq!(masked("ssh://git@host/x"), "ssh://git@host/x");
    }

    #[test]
    fn the_value_of_a_secret_named_assignment_is_masked_in_each_spelling() {
        assert_eq!(
            masked("OPENAI_API_KEY=abc123def456ghi\nnext"),
            "OPENAI_API_KEY=[redacted]\nnext"
        );
        assert_eq!(
            masked(r#"{"client_secret": "s3cr3tValue99", "name": "x"}"#),
            r#"{"client_secret": "[redacted]", "name": "x"}"#
        );
        assert_eq!(
            masked("db_password = 'correct horse battery'"),
            "db_password = '[redacted]'"
        );
        assert_eq!(
            masked("password: hunter2hunter2, user: bob"),
            "password: [redacted], user: bob"
        );
    }

    #[test]
    fn code_placeholders_numbers_and_ordinary_names_are_left_alone() {
        for fine in [
            "api_key: Option<String>,",
            "pub token: String,",
            "let password = read_password();",
            "TOKEN=$TOKEN",
            "export API_KEY=${API_KEY}",
            "max_tokens=4096",
            "token_count = 12345678",
            "tokenizer: bert-base-uncased",
            "secret: null",
            "password: ********",
            "API_KEY=<your key here>",
            "the token is stored in the keychain",
            "sk-learn is a library",
        ] {
            let (out, found) = text(fine);
            assert_eq!((out.as_str(), found.len()), (fine, 0), "{fine}");
        }
    }

    #[test]
    fn each_kind_is_named_once_in_the_order_its_pass_runs() {
        let (_, found) = text(
            "DB_PASSWORD=hunter2hunter2\nBearer abcDEF123456789\nghp_abcdefghijklmnopqrstuvwxyz0123456789",
        );
        assert_eq!(found, [Kind::Credential, Kind::Assignment, Kind::Token]);
    }

    #[test]
    fn the_places_credentials_live_are_named_wherever_they_are() {
        for (path, said) in [
            ("/home/x/.ssh/id_rsa.pub", "SSH keys"),
            ("/home/x/.ssh/config", "SSH keys"),
            ("/w/.env", "credentials are kept"),
            ("/w/.env.local", "credentials are kept"),
            ("/w/sub/.env.production", "credentials are kept"),
            ("/w/.netrc", "credentials are kept"),
            ("/w/.git-credentials", "credentials are kept"),
            ("/w/deploy/server.pem", "private key"),
            ("/w/deploy/id_ed25519", "private key"),
            ("/w/.aws/credentials", "cloud CLI"),
            ("/w/.gnupg/trustdb.gpg", "GnuPG"),
            ("/state/prometheus/credentials.toml", "credentials are kept"),
            ("/w/config/auth.json", "credentials are kept"),
            ("/w/credentials/service.json", "credentials directory"),
        ] {
            let found = sensitive(Path::new(path)).unwrap_or_else(|| panic!("{path} is ordinary"));
            assert!(found.contains(said), "{path}: {found}");
        }
    }

    #[test]
    fn ordinary_files_and_a_template_are_not_sensitive() {
        for path in [
            "/w/src/main.rs",
            "/w/.env.example",
            "/w/.env.defaults",
            "/w/services/gateway/.env.defaults",
            "/w/.env.sample",
            "/w/.env.template",
            "/w/.env.dist",
            "/w/.env.production.example",
            "/w/.envrc",
            "/w/.envx",
            "/w/environment.py",
            "/w/keys.rs",
            "/w/docs/keyboard.md",
            "/w/Cargo.lock",
        ] {
            assert_eq!(sensitive(Path::new(path)), None, "{path}");
        }
    }

    #[test]
    fn a_command_names_the_paths_it_reads_even_behind_quotes_and_redirections() {
        let here = Path::new("/w");
        let found = reached(&[], &[], Some("cat ~/.ssh/id_rsa"), here, false).expect("sensitive");
        assert_eq!(found.path, "~/.ssh/id_rsa");
        assert!(found.why.contains("SSH keys"), "{found:?}");
        for command in [
            "grep -R AKIA /home/x/.aws/",
            "sed -n '1,5p' '.env'",
            "sh -c 'cat x > /w/.env.local'",
            "cat .git/credentials",
        ] {
            assert!(
                reached(&[], &[], Some(command), here, false).is_some(),
                "{command}"
            );
        }
        for ordinary in [
            "ls -la src",
            "git status",
            "cargo test --workspace",
            "gh auth status",
        ] {
            assert_eq!(
                reached(&[], &[], Some(ordinary), here, false),
                None,
                "{ordinary}"
            );
        }
        assert_eq!(
            reached(
                &[PathBuf::from("README.md")],
                &[PathBuf::from("src/x.rs")],
                None,
                here,
                false
            ),
            None
        );
    }

    #[test]
    fn a_sweep_of_a_tree_is_stopped_only_when_the_tree_holds_a_credential() {
        let dir = tempfile::tempdir().expect("directory");
        let workspace = dir.path();
        std::fs::create_dir_all(workspace.join("crates/deep/src")).expect("tree");
        std::fs::write(workspace.join("README.md"), "hi").expect("file");
        std::fs::write(workspace.join("crates/deep/src/main.rs"), "fn main() {}").expect("file");
        let root = [workspace.to_path_buf()];
        // An ordinary tree is swept freely; so is one holding nothing but a template.
        std::fs::write(workspace.join(".env.example"), "KEY=").expect("file");
        assert_eq!(reached(&root, &[], None, workspace, true), None);
        // A key under it is what stops the sweep, and the words name it, not the tree.
        std::fs::write(workspace.join("crates/deep/src/.env"), "KEY=x").expect("file");
        let found = reached(&root, &[], None, workspace, true).expect("sensitive");
        assert!(found.sweeps);
        assert!(
            found.path.ends_with("crates/deep/src/.env"),
            "{}",
            found.path
        );
        let said = blocked(&found);
        assert!(said.contains("reads a whole tree"), "{said}");
        assert!(said.contains("Narrow the call"), "{said}");
        // A sweep of a subdirectory is checked from that subdirectory, so a key under it is
        // found too; one with nothing sensitive runs.
        std::fs::create_dir_all(workspace.join("clean")).expect("tree");
        assert!(
            reached(&[workspace.join("crates")], &[], None, workspace, true).is_some(),
            "the key under crates is reached"
        );
        assert_eq!(
            reached(&[workspace.join("clean")], &[], None, workspace, true),
            None
        );
        // And a call that does not sweep is not held to the tree at all.
        assert_eq!(
            reached(&[workspace.join("crates")], &[], None, workspace, false),
            None
        );
    }

    /// The paths a command reaches, as the door reads them.
    fn reaches(command: &str) -> Option<String> {
        reached(&[], &[], Some(command), Path::new("/w"), false).map(|found| found.path)
    }

    #[test]
    fn the_names_that_stay_protected_are_the_same_as_before() {
        for path in [
            "/w/.env",
            "/w/services/gateway/.env",
            "/w/.env.local",
            "/w/.env.production",
            "/w/.env.development.local",
            "/w/.env.test.local",
            "/w/.env.secrets",
            "/w/id_rsa",
            "/w/.ssh/id_ed25519",
            "/w/credentials.toml",
            "/w/deploy/server.key",
            "/w/.npmrc",
        ] {
            assert!(sensitive(Path::new(path)).is_some(), "{path} is open");
        }
        // Not a template because of what it is next to: only the last extension counts.
        assert!(sensitive(Path::new("/w/.env.example.local")).is_some());
        assert!(sensitive(Path::new("/w/.env.defaults.local")).is_some());
        assert_eq!(sensitive(Path::new("/w/.envrc")), None);
    }

    #[test]
    fn a_committed_template_or_defaults_file_can_be_read_by_a_command() {
        for command in [
            "cat .env.defaults",
            "cat services/gateway/.env.defaults",
            "grep PORT ./services/gateway/.env.defaults",
            "head -n 3 .env.example",
            "sed -n 1,5p .env.sample",
            "diff .env.template .env.dist",
        ] {
            assert_eq!(reaches(command), None, "{command}");
        }
        for command in [
            "cat .env",
            "cat .env.local",
            "cat services/gateway/.env.production",
            "cat .env.defaults .env.local",
        ] {
            assert!(reaches(command).is_some(), "{command}");
        }
    }

    #[test]
    fn a_call_that_only_reports_size_or_existence_does_not_reach_the_contents() {
        for command in [
            "wc -c .env.local",
            "wc -l -c .env.local",
            "wc -cl .env.local ./a/.env",
            "ls -la .env",
            "ls -l ~/.ssh/id_rsa",
            "ls ~/.aws",
            "ls -R /w/credentials",
            "stat .env.local",
            "stat -c %s .env.local",
            "stat --format=%s .env.local",
            "file .env.local",
            "file -b --mime-type deploy/server.pem",
            "test -f .env.local",
            "[ -f .env.local ]",
            "[ -e .env ] && echo present",
            "test -s ./secrets.toml || echo empty",
            "wc -c '.env.local'",
            "wc -c .env.local\nwc -c .env",
        ] {
            assert_eq!(reaches(command), None, "{command}");
        }
    }

    #[test]
    fn metadata_does_not_cover_what_comes_next_beside_it_or_through_it() {
        for command in [
            // The reader beside the metadata command is judged on its own.
            "wc -c .env.local; cat .env.local",
            "wc -c .env.local && cat .env.local",
            "ls .env || head .env",
            "test -f .env.local\ncat .env.local",
            "wc -c a; sh -c 'cat .env.local'",
            // Anything that joins commands in a way the words do not show.
            "ls .env | xargs cat",
            "wc -c .env.local | cat .env.local",
            "wc -c .env.local & cat .env.local",
            "wc -c .env.local > out; cat .env.local",
            "wc -c $(cat .env.local)",
            "wc -c `cat .env.local`",
            "wc -c .env.local $(cat .env)",
            "wc -c < .env.local",
            "wc -c .env.local \\; cat .env.local",
            // A flag that reads names from the file prints it in the error.
            "wc --files0-from=.env.local",
            "wc --files0-from .env.local",
            "file -f .env.local",
            "file -C -m .env.local",
            "ls --color=always .env",
            "stat -c %s .env.local; cat .env.local",
            "stat --printf=x .env.local && cat .env.local",
            // Readers are readers.
            "cat .env.local",
            "head -c 5 .env.local",
            "grep -c . .env.local",
            "less .env.local",
            "cp .env.local /tmp/x",
            "env wc -c .env.local; cat .env.local",
            // A test of more than a file's kind.
            "test .env.local",
            "[ -f .env.local -a -f x ]; cat .env.local",
            "wc -c '.env.local",
        ] {
            assert!(reaches(command).is_some(), "{command}");
        }
    }

    #[test]
    fn a_quoted_semicolon_is_not_a_second_command() {
        let found = simple_commands("wc -c 'a;b' \"c d\"; ls");
        assert_eq!(
            found,
            Some(vec![
                vec![
                    "wc".to_owned(),
                    "-c".to_owned(),
                    "a;b".to_owned(),
                    "c d".to_owned()
                ],
                vec!["ls".to_owned()],
            ])
        );
        assert_eq!(simple_commands("echo \"$HOME\""), None);
        assert_eq!(
            simple_commands("echo '$HOME' && true"),
            Some(vec![
                vec!["echo".to_owned(), "$HOME".to_owned()],
                vec!["true".to_owned()],
            ])
        );
    }

    #[test]
    fn a_blocked_sweep_names_the_file_and_the_directories_that_would_run() {
        let dir = tempfile::tempdir().expect("directory");
        let workspace = dir.path();
        for sub in ["services/gateway/src", "services/billing", "docs", "target"] {
            std::fs::create_dir_all(workspace.join(sub)).expect("tree");
        }
        std::fs::write(
            workspace.join("services/gateway/.env.defaults"),
            "PORT=8080",
        )
        .expect("file");
        std::fs::write(workspace.join("services/gateway/.env.local"), "KEY=x").expect("file");
        let root = [workspace.to_path_buf()];
        let found = reached(&root, &[], None, workspace, true).expect("the tree holds a key");
        assert!(
            found.path.ends_with("services/gateway/.env.local"),
            "{}",
            found.path
        );
        let docs = workspace.join("docs").display().to_string();
        assert_eq!(found.clean, [docs.as_str()], "{:?}", found.clean);
        let said = blocked(&found);
        assert!(said.contains(".env.local"), "{said}");
        assert!(said.contains("reads a whole tree"), "{said}");
        assert!(said.contains(&format!("for example {docs}")), "{said}");
        assert!(said.contains("not the glob"), "{said}");
        assert!(said.contains("Do not guess or invent the value"), "{said}");
        // Pointed at a directory without the file, the sweep runs, and so with only the defaults.
        assert_eq!(
            reached(&[workspace.join("docs")], &[], None, workspace, true),
            None
        );
        std::fs::remove_file(workspace.join("services/gateway/.env.local")).expect("remove");
        assert_eq!(reached(&root, &[], None, workspace, true), None);
    }

    #[test]
    fn the_models_words_say_blocked_not_refused_and_do_not_quote_the_value() {
        let named = Reached {
            path: "~/.ssh/id_rsa".to_owned(),
            why: "a private key file",
            sweeps: false,
            clean: Vec::new(),
        };
        let said = blocked(&named);
        assert!(said.contains("Blocked before it ran"), "{said}");
        assert!(said.contains("block, not a refusal"), "{said}");
        assert!(said.contains("Do not retry"), "{said}");
        assert!(said.contains("Do not guess or invent the value"), "{said}");
        assert!(said.contains("say it is unavailable"), "{said}");
        assert!(said.contains("`wc -c`"), "what can still be asked: {said}");
        let more = taken(2, &[Kind::Token, Kind::Token]);
        assert!(more.contains("2 secrets were"), "{more}");
        assert!(more.contains("an API token"), "{more}");
        assert!(
            taken(1, &[Kind::Assignment]).contains("1 secret was"),
            "one"
        );
    }
}
