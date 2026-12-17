//! `bash`: run a shell command, sandboxed by Landlock when the kernel supports it.
//!
//! Each command runs in a fresh `bash -c` in the workspace, in its own process group. When the
//! command ends, times out or is cancelled, the whole group is killed, including background
//! processes it started.

use std::collections::VecDeque;
use std::fmt::Write as _;
use std::io::Write as _;
use std::os::unix::process::ExitStatusExt;
use std::path::PathBuf;
use std::process::{ExitStatus, Stdio};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Duration;

use futures_util::future::BoxFuture;
use prometheus_agent::{Context, Outcome, Tidy, Tool};
use prometheus_ai::ToolSpec;
use prometheus_policy::Access;
use rustix::process::{Pid, Signal, kill_process_group};
use serde::Deserialize;
use serde_json::{Value, json};
use tokio::io::{AsyncRead, AsyncReadExt};
use tokio::process::Command;

use crate::jobs::Jobs;
use crate::parse;

const DEFAULT_TIMEOUT: u64 = 120;
const MAX_TIMEOUT: u64 = 600;
/// Bytes kept from the start and from the end of each output stream.
const KEEP: usize = 512 * 1024;
/// How long background processes may hold the output open after the shell exits.
const DRAIN_GRACE: Duration = Duration::from_millis(200);
/// How long a stopped command gets between SIGTERM and SIGKILL.
const KILL_GRACE: Duration = Duration::from_secs(2);

/// How the shell is confined.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Sandbox {
    /// The `prometheus` binary, re-executed as `prometheus sandbox-exec`.
    pub exe: PathBuf,
    /// What the command may read, besides what it may write. Empty means everything on the machine
    /// (`--read /`); otherwise only these paths and the ones in `writes`.
    pub reads: Vec<PathBuf>,
    /// Paths the command may write; everything else is read-only.
    pub writes: Vec<PathBuf>,
    /// A private temporary directory, passed as `TMPDIR`. Shared `/tmp` stays read-only.
    pub tmpdir: Option<PathBuf>,
    /// Deny network access (TCP, UDP and raw sockets).
    pub deny_network: bool,
    /// Unix sockets commands may connect to: none unless the operator named them, and more when
    /// they allow one as a command is refused. Shared with every clone, subagents' included.
    pub sockets: crate::sockets::Sockets,
}

/// How many times a start that finds its program busy is tried again.
const BUSY_RETRIES: u32 = 5;

/// Whether `error` is the kernel saying the program is open for writing somewhere.
fn is_busy(error: &std::io::Error) -> bool {
    error.kind() == std::io::ErrorKind::ExecutableFileBusy
}

impl Sandbox {
    /// The `sandbox-exec` arguments. While `locked` is set, paths inside `workspace` are left
    /// out, so the command can still use its temporary directory and caches but not change
    /// the workspace.
    pub(crate) fn args(
        &self,
        workspace: &std::path::Path,
        locked: bool,
    ) -> Vec<std::ffi::OsString> {
        let mut args: Vec<std::ffi::OsString> = vec!["sandbox-exec".into()];
        if self.reads.is_empty() {
            args.push("--read".into());
            args.push("/".into());
        }
        for path in &self.reads {
            args.push("--read".into());
            args.push(path.into());
        }
        args.extend([
            // Shells and build tools routinely redirect output here. It is a device, not storage.
            "--write".into(),
            "/dev/null".into(),
        ]);
        for path in self
            .writes
            .iter()
            // A root that contains the workspace is as good as the workspace itself.
            .filter(|path| {
                !(locked && (path.starts_with(workspace) || workspace.starts_with(path)))
            })
        {
            args.push("--write".into());
            args.push(path.into());
        }
        for socket in self.sockets.list() {
            args.push("--socket".into());
            args.push(socket.into());
        }
        if self.deny_network {
            args.push("--deny-network".into());
        }
        args.push("--".into());
        args
    }

    /// Checks that the sandbox works by applying it, with `sandbox-exec --check`: the policy is put
    /// on a process that then runs nothing. (It used to run `true` in it, which cost a second
    /// process start and a search of `PATH`, and called a machine without a `true` unsandboxed.) On
    /// success returns the enforcement report `sandbox-exec` printed (`enforcement: partial, landlock abi: 5, ...`), which is
    /// empty when it printed none: whether the kernel enforces all of the policy or only part.
    ///
    /// # Errors
    ///
    /// Returns why the sandbox is unavailable, as `sandbox-exec` reported it.
    pub fn probe(&self) -> Result<String, String> {
        let mut args = self.args(std::path::Path::new("/"), false);
        // `--report` and `--check` are options of `sandbox-exec`, so they go right after the
        // subcommand.
        args.splice(1..1, ["--report".into(), "--check".into()]);
        let output = std::process::Command::new(&self.exe)
            .args(args)
            .stdin(Stdio::null())
            .output()
            .map_err(|error| format!("cannot run {}: {error}", self.exe.display()))?;
        let stderr = String::from_utf8_lossy(&output.stderr);
        if output.status.success() {
            Ok(stderr
                .lines()
                .find(|line| line.contains("enforcement: "))
                .unwrap_or_default()
                .to_owned())
        } else {
            Err(stderr
                .lines()
                .last()
                .unwrap_or("sandbox-exec failed")
                .trim_start_matches("prometheus: ")
                .to_owned())
        }
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Args {
    command: String,
    timeout: Option<u64>,
    #[serde(default)]
    background: bool,
    #[expect(
        dead_code,
        reason = "accepted so the arguments validate; `summary` reads it from the raw input"
    )]
    description: Option<String>,
}

/// Runs shell commands.
#[derive(Debug, Clone)]
pub struct Bash {
    /// The sandbox, when there is one: shared, so the operator can turn it off and on in a
    /// running session and every clone of this tool (the `monitor`, a subagent's) follows.
    sandbox: Arc<Mutex<Option<Sandbox>>>,
    jobs: Jobs,
    /// How long a command with no `timeout` of its own runs before it moves to the background.
    default_timeout: Duration,
}

impl Bash {
    /// A shell confined by `sandbox`, or unconfined when it is `None`.
    #[must_use]
    pub fn new(sandbox: Option<Sandbox>) -> Self {
        Self {
            sandbox: Arc::new(Mutex::new(sandbox)),
            jobs: Jobs::default(),
            default_timeout: Duration::from_secs(DEFAULT_TIMEOUT),
        }
    }

    /// The sandbox as it stands now.
    fn sandbox(&self) -> Option<Sandbox> {
        self.sandbox
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }

    /// Puts a sandbox in place, or takes it away, for this shell and every clone of it.
    pub fn set_sandbox(&self, sandbox: Option<Sandbox>) {
        *self.sandbox.lock().unwrap_or_else(PoisonError::into_inner) = sandbox;
    }

    /// This shell with `timeout` in place of the default 120 s, for tests.
    #[must_use]
    pub const fn with_default_timeout(mut self, timeout: Duration) -> Self {
        self.default_timeout = timeout;
        self
    }

    /// The jobs started with `background: true`, shared by every clone of this tool.
    #[must_use]
    pub fn jobs(&self) -> Jobs {
        self.jobs.clone()
    }

    /// The session's socket grants, when this shell is sandboxed.
    pub(crate) fn sockets(&self) -> Option<crate::sockets::Sockets> {
        self.sandbox().map(|sandbox| sandbox.sockets)
    }
}

impl Tool for Bash {
    fn spec(&self) -> ToolSpec {
        ToolSpec {
            name: "bash".to_owned(),
            description: "Run a command with `bash -c` in the workspace. Each call starts a fresh \
                          shell (no state carries over), stdin is empty, and stderr is merged into \
                          stdout. The command and anything it started in the background are \
                          stopped when it ends or its `timeout` runs out, unless `background` is \
                          true (a command with no `timeout` that is still running after 120 s \
                          moves to the background by itself): then \
                          it starts as a job and the call returns with its number once it has \
                          started (its first output appears or `job list` shows it, within \
                          about 100 ms), for servers, watchers and long builds; the `job` tool \
                          reads its output, waits for it and stops it. Jobs stop when the \
                          session ends. Quote \
                          paths that have spaces; run commands that depend on each other in one \
                          call joined with `&&`, and independent ones as separate calls in one \
                          reply. Not for reading or searching files (use read, grep and glob) \
                          nor for editing them (use edit and write). When the shell is \
                          sandboxed, a sandbox of its own (bwrap, unshare, firejail, rootless \
                          podman) cannot start inside it; if a command fails because of the \
                          sandbox, say which limit it hit rather than work around it."
                .to_owned(),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "command": {"type": "string"},
                    "timeout": {"type": "integer", "minimum": 1, "maximum": MAX_TIMEOUT, "description": "Seconds before it is stopped. Without it, a command still running after 120 s moves to the background as a job instead of being stopped."},
                    "description": {"type": "string", "description": "What the command does and why, in a few words, for the user."},
                    "background": {"type": "boolean", "description": "Start it as a background job and return once it has started."}
                },
                "required": ["command"],
                "additionalProperties": false
            }),
        }
    }

    fn is_read_only(&self, _input: &Value) -> bool {
        false
    }

    fn access(&self, input: &Value, _context: &Context) -> Result<Access, String> {
        let args: Args = parse(self, input)?;
        Ok(Access::command(args.command))
    }

    fn summary(&self, input: &Value) -> String {
        let text = input
            .get("description")
            .or_else(|| input.get("command"))
            .and_then(Value::as_str)
            .unwrap_or("?");
        let line = text.lines().next().unwrap_or("");
        match line.char_indices().nth(100) {
            Some((cut, _)) => format!("{}…", &line[..cut]),
            None if text.lines().nth(1).is_some() => format!("{line} …"),
            None => line.to_owned(),
        }
    }

    // Raw `cat`, `git diff` and tables: only a command's JSON document is minified.
    fn tidy(&self, _input: &Value) -> Tidy {
        Tidy::Json
    }

    fn run<'a>(&'a self, input: Value, context: &'a Context) -> BoxFuture<'a, Outcome> {
        Box::pin(async move {
            let args: Args = match parse(self, &input) {
                Ok(args) => args,
                Err(message) => return Outcome::error(message),
            };
            if context.is_locked() && self.sandbox().is_none() {
                return Outcome::error(
                    "Not run: plan mode is on and the shell is not sandboxed here, so commands wait \
                     until the user accepts the plan. Explore with read, grep and glob.",
                );
            }
            if args.background {
                return self.start(&args.command, context).await;
            }
            // A timeout the model chose means "stop it after this long". The default one only
            // means the call has gone on long enough: a build or a server it did not know would
            // take that long keeps running as a job instead of being lost.
            let moves_on = args.timeout.is_none();
            let timeout = args.timeout.map_or(self.default_timeout, |seconds| {
                Duration::from_secs(seconds.clamp(1, MAX_TIMEOUT))
            });
            let outcome = self
                .execute(&args.command, timeout, moves_on, context, false)
                .await;
            // A refusal by the sandbox of a Unix socket is the operator's to settle.
            match self.sandbox() {
                Some(sandbox) => {
                    let outcome =
                        crate::sockets::offer(&sandbox.sockets, outcome, &args.command, context)
                            .await;
                    self.explain(outcome, &sandbox, &args.command, timeout, context)
                        .await
                }
                None => outcome,
            }
        })
    }
}

impl Bash {
    /// Says on `outcome` when the sandbox, not the command, is why it failed: a sandbox of its own
    /// that cannot start inside this one (and then asks the operator whether to run it once
    /// outside), or a write outside the writable paths. A command that only reads files printed
    /// refusals it found in them, so it is left alone.
    async fn explain(
        &self,
        mut outcome: Outcome,
        sandbox: &Sandbox,
        command: &str,
        timeout: Duration,
        context: &Context,
    ) -> Outcome {
        if crate::habits::peeks(command) {
            return outcome;
        }
        if let Some(failure) = crate::confine::nested_failure(&outcome.content) {
            let failure = failure.to_owned();
            return self
                .offer_outside(outcome, command, &failure, timeout, context)
                .await;
        }
        if let Some(path) = crate::confine::refused_write(&outcome.content, sandbox) {
            let home = std::env::var_os("HOME").map(PathBuf::from);
            let note = crate::confine::write_note(&path, sandbox, home.as_deref());
            // The note goes in place of the tail of a result already at the size the harness
            // keeps, so a large build log does not grow past it by one line.
            let room = KEEP.saturating_sub(note.len() + 3);
            if outcome.content.len() > room {
                outcome.content = cut_for(&outcome.content, room);
            }
            let _ = write!(outcome.content, "\n[{note}]");
        }
        outcome
    }

    /// Asks the operator whether to run `command`, whose nested sandbox could not start, once
    /// outside the sandbox, and runs it there if they allow it. Nobody else may answer: not a
    /// rule, a mode or the model. In plan mode, or with nobody to ask, the command is only
    /// explained.
    async fn offer_outside(
        &self,
        mut outcome: Outcome,
        command: &str,
        failure: &str,
        timeout: Duration,
        context: &Context,
    ) -> Outcome {
        let note = crate::confine::NESTED_NOTE;
        if context.is_locked() {
            let _ = write!(outcome.content, "\n[{note}]");
            return outcome;
        }
        let approval = crate::confine::rerun_request(command, failure);
        let verdict = tokio::select! {
            verdict = context.asker.ask(&approval) => verdict,
            () = context.cancel.cancelled() => {
                let _ = write!(outcome.content, "\n[{note}]");
                return outcome;
            }
        };
        match verdict {
            prometheus_agent::Verdict::Allow => {
                // The rerun is a foreground run like the first: a run that outlasts the timeout
                // moves to a job rather than being killed, as the first one would have.
                let mut rerun = self.execute(command, timeout, true, context, true).await;
                rerun.content = format!(
                    "[The sandboxed run failed ({failure}). The operator allowed running the \
                     command once outside the sandbox; this is the output of that run.]\n{}",
                    rerun.content
                );
                rerun
            }
            prometheus_agent::Verdict::Deny(_) => {
                let _ = write!(
                    outcome.content,
                    "\n[A sandbox of its own cannot start inside the harness's sandbox, and the \
                     operator declined running this command outside it. Do not retry it or work \
                     around it; use another way.]"
                );
                outcome
            }
            prometheus_agent::Verdict::Unanswered(why) => {
                let _ = write!(
                    outcome.content,
                    "\n[{note} Nobody could be asked to run it outside the sandbox ({why}).]"
                );
                outcome
            }
        }
    }
}

/// How the command ended.
#[derive(Clone, Copy)]
enum End {
    Exited(ExitStatus),
    TimedOut,
    Cancelled,
}

impl Bash {
    async fn execute(
        &self,
        command: &str,
        timeout: Duration,
        moves_on: bool,
        context: &Context,
        outside: bool,
    ) -> Outcome {
        let mut shell = self.command(command, context, outside);
        let mut tries = 0;
        let mut child = loop {
            match shell.spawn() {
                Ok(child) => break child,
                // A program written a moment ago can be held open for writing by a process
                // another thread is forking, which the kernel calls a busy file until that
                // child execs: it is asked for again.
                Err(error) if is_busy(&error) && tries < BUSY_RETRIES => {
                    tries += 1;
                    tokio::time::sleep(Duration::from_millis(20)).await;
                }
                Err(error) => {
                    return Outcome::error(format!("Cannot start the shell: {error}."));
                }
            }
        };
        let group = child
            .id()
            .and_then(|id| i32::try_from(id).ok())
            .and_then(Pid::from_raw)
            .map(Group);
        let (Some(stdout), Some(stderr)) = (child.stdout.take(), child.stderr.take()) else {
            return Outcome::error("Cannot capture the command's output.");
        };
        let out = Sink::shared();
        let err = Sink::shared();
        // The command runs in a task of its own, so the operator can move it to the
        // background without stopping it.
        let mut running = tokio::spawn({
            let (out, err) = (Arc::clone(&out), Arc::clone(&err));
            async move { finish(&mut child, stdout, stderr, &out, &err).await }
        });
        // Ctrl+B moves this call alone: it is one of the calls the operator can pick from.
        let detach_watch = context
            .detach
            .watch(context.call.as_deref().unwrap_or_default());
        let end = tokio::select! {
            status = &mut running => match status {
                Ok(Ok(status)) => End::Exited(status),
                Ok(Err(error)) => {
                    return Outcome::error(format!("Waiting for the command failed: {error}."));
                }
                Err(error) => return Outcome::error(format!("The command's task failed: {error}.")),
            },
            () = tokio::time::sleep(timeout) => {
                if moves_on {
                    let why = format!(
                        "This command was still running after {} s, so it was moved to the \
                         background",
                        timeout.as_secs()
                    );
                    return self.detach(command, group, running, (&out, &err), &why, context);
                }
                End::TimedOut
            }
            () = context.cancel.cancelled() => End::Cancelled,
            () = detach_watch.requested() => {
                return self.detach(
                    command,
                    group,
                    running,
                    (&out, &err),
                    "The operator moved this command to the background",
                    context,
                );
            }
        };
        let grace = if matches!(end, End::Cancelled) {
            Duration::ZERO
        } else {
            KILL_GRACE
        };
        if !matches!(end, End::Exited(_)) {
            if let Some(group) = &group {
                group.signal(Signal::TERM);
                if !group.gone_within(grace).await {
                    group.signal(Signal::KILL);
                }
            }
            running.abort();
        }
        // Dropping the group kills whatever the command left running in the background.
        drop(group);
        if matches!(end, End::Cancelled) {
            return Outcome::error("Cancelled by the user; the command was stopped.");
        }
        report(end, Sink::take(&out), Sink::take(&err), timeout, command)
    }

    /// The operator moved the running command to the background (Ctrl+B): its output so far
    /// goes to a job file, and what follows is copied there as it comes. It keeps running as a
    /// job, and the agent hears when it exits.
    fn detach(
        &self,
        command: &str,
        group: Option<Group>,
        running: tokio::task::JoinHandle<std::io::Result<ExitStatus>>,
        (out, err): (&Arc<Mutex<Sink>>, &Arc<Mutex<Sink>>),
        why: &str,
        context: &Context,
    ) -> Outcome {
        let output = job_file(context);
        let file = std::fs::create_dir_all(&context.output_dir)
            .and_then(|()| std::fs::File::create(&output));
        let mut file = match file {
            Ok(file) => file,
            Err(error) => {
                return Outcome::error(format!(
                    "Cannot move the command to the background: {error}. It is still running."
                ));
            }
        };
        for sink in std::iter::once(out).chain(Some(err)) {
            let mut sink = sink.lock().unwrap_or_else(PoisonError::into_inner);
            file.write_all(sink.capture.text().as_bytes()).ok();
            sink.tee = file.try_clone().ok();
        }
        // The job owns the process now: the group is not killed when this call returns.
        let pid = group.map(|group| {
            let pid = group.0;
            std::mem::forget(group);
            pid
        });
        let finished = async move {
            running
                .await
                .ok()
                .and_then(Result::ok)
                .and_then(|status| status.code())
        };
        let id = self.jobs.adopt(
            command,
            output.clone(),
            pid,
            finished,
            context.inbox.clone(),
        );
        Outcome::ok(format!(
            "{why} as job {id}; it is still running. Its output so far and what follows go to {}; you will be told when it \
             exits. `job` with `output`, `wait` or `stop` and id {id} checks on it.",
            output.display()
        ))
    }

    /// Starts `command` as a background job writing to a file, and returns once it has begun
    /// running (its first output, or a short settle).
    async fn start(&self, command: &str, context: &Context) -> Outcome {
        match self.start_job(command, context).await {
            Ok((id, output)) => Outcome::ok(format!(
                "Started job {id}. Its output goes to {}; `job` with `output`, `wait` or \
                 `stop` and id {id} checks on it.",
                output.display()
            )),
            Err(message) => Outcome::error(message),
        }
    }

    /// Starts `command` as a job writing to a file: its number and the file, or why not. Returns
    /// once the job has begun running: it has printed, has ended, or a short settle has passed,
    /// never longer, so a start does not race what the same reply does next.
    pub(crate) async fn start_job(
        &self,
        command: &str,
        context: &Context,
    ) -> Result<(u32, PathBuf), String> {
        std::fs::create_dir_all(&context.output_dir)
            .map_err(|error| format!("Cannot create the output directory: {error}."))?;
        let output = job_file(context);
        let file = std::fs::File::create(&output)
            .map_err(|error| format!("Cannot create {}: {error}.", output.display()))?;
        let mut process = self.command(command, context, false);
        // The script merges stderr into stdout itself, so one file holds both.
        process.stdout(file).stderr(Stdio::null());
        let mut tries = 0;
        let child = loop {
            match process.spawn() {
                Ok(child) => break child,
                Err(error) if is_busy(&error) && tries < BUSY_RETRIES => {
                    tries += 1;
                    std::thread::sleep(Duration::from_millis(20));
                }
                Err(error) => return Err(format!("Cannot start the shell: {error}.")),
            }
        };
        let id = self
            .jobs
            .add(command, output.clone(), child, context.inbox.clone())?;
        self.jobs.settled(id, &output).await;
        Ok((id, output))
    }

    /// Whether commands run inside a sandbox.
    pub(crate) fn is_sandboxed(&self) -> bool {
        self.sandbox().is_some()
    }

    /// The process for `command`: in the sandbox when there is one, unless `outside` (a run the
    /// operator allowed once outside it), with the same environment either way.
    fn command(&self, command: &str, context: &Context, outside: bool) -> Command {
        let sandbox = self.sandbox();
        let confined = sandbox.as_ref().filter(|_| !outside);
        let mut process = confined.map_or_else(
            || Command::new("bash"),
            |sandbox| {
                let mut process = Command::new(&sandbox.exe);
                process
                    .args(sandbox.args(context.workspace(), context.is_locked()))
                    .arg("bash");
                process
            },
        );
        // Without the harness's own API keys: a command the model runs must not be able to print
        // or send them.
        for name in prometheus_policy::scrub::names() {
            process.env_remove(name);
        }
        process
            .arg("-c")
            .arg(format!("exec 2>&1\n{command}"))
            .current_dir(context.workspace())
            .env("PAGER", "cat")
            .env("GIT_PAGER", "cat")
            .env("GIT_TERMINAL_PROMPT", "0")
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .process_group(0)
            .kill_on_drop(true);
        if let Some(tmpdir) = sandbox.as_ref().and_then(|sandbox| sandbox.tmpdir.as_ref()) {
            // Every name tools look a temporary directory up by: the shared `/tmp` is read-only,
            // and one that never asks is told where it may write.
            for name in ["TMPDIR", "TMP", "TEMP", "TEMPDIR"] {
                process.env(name, tmpdir);
            }
        }
        process
    }
}

/// Waits for the shell to exit while capturing its output. Background processes that keep the
/// output open get a short grace period, then the capture stops.
/// Told apart from another job started in the same millisecond, whose log would be truncated.
static NEXT_JOB_FILE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Where a background job's output goes.
fn job_file(context: &Context) -> PathBuf {
    let millis = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |elapsed| elapsed.as_millis());
    context.output_dir.join(format!(
        "job-{millis}-{}-{}.log",
        std::process::id(),
        NEXT_JOB_FILE.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
    ))
}

async fn finish(
    child: &mut tokio::process::Child,
    stdout: impl AsyncRead + Unpin,
    stderr: impl AsyncRead + Unpin,
    out: &Mutex<Sink>,
    err: &Mutex<Sink>,
) -> std::io::Result<ExitStatus> {
    let pumps = async {
        tokio::join!(pump(stdout, out), pump(stderr, err));
    };
    tokio::pin!(pumps);
    let wait = child.wait();
    tokio::pin!(wait);
    let mut drained = false;
    loop {
        tokio::select! {
            () = &mut pumps, if !drained => drained = true,
            status = &mut wait => {
                if !drained {
                    let _ = tokio::time::timeout(DRAIN_GRACE, &mut pumps).await;
                }
                return status;
            }
        }
    }
}

/// What a nonzero exit means when it is an answer and no failure: `grep` and `rg` exit 1 for no
/// match, `diff` and `cmp` for a difference, `test` and `[` for false. `None` for any other exit
/// or command, and for a command line where the 1 could be another command's.
///
/// Only a single simple command or the last stage of a pipeline qualifies: in `make && grep x`
/// the 1 may be make's, and a `;`, `||` or subshell is no better. The shell's `pipefail` option
/// makes an earlier stage's exit the pipeline's, so a line that sets it never qualifies.
fn answer_not_failure(command: &str, code: i32) -> Option<&'static str> {
    if code != 1 {
        return None;
    }
    // `2>&1` only joins two streams; any other `&` puts something in the background.
    let command = command.replace("2>&1", "").replace(">&2", "");
    let single = ["&&", "||", ";", "\n", "(", ")", "`", "$(", "pipefail", "&"];
    if single.iter().any(|token| command.contains(token)) {
        return None;
    }
    let last = command.rsplit('|').next()?.trim();
    let program = last
        .split_whitespace()
        .find(|word| !word.contains('='))?
        .rsplit('/')
        .next()?;
    match program {
        "grep" | "egrep" | "fgrep" | "rg" | "ag" | "ack" => Some("no matches"),
        "diff" | "cmp" => Some("the files differ"),
        "test" | "[" => Some("false"),
        _ => None,
    }
}

/// The result the model sees: the output, then how the command ended. `command` is the line
/// that ran, to tell an answer such as "no matches" from a failure.
fn report(end: End, out: Capture, err: Capture, timeout: Duration, command: &str) -> Outcome {
    let mut output = out.into_text();
    // Only `sandbox-exec` writes to stderr; the shell's stderr is merged into stdout.
    let errors = err.into_text();
    if !errors.trim().is_empty() {
        if !output.is_empty() && !output.ends_with('\n') {
            output.push('\n');
        }
        output.push_str(&errors);
    }
    // An answer, not a failure: the model is told what it means, the call is no error (so no red
    // mark and no count toward the guardrails), and the code stays on the outcome for a check
    // that wants it.
    if let End::Exited(status) = end
        && let Some(code) = status.code()
        && let Some(why) = answer_not_failure(command, code)
    {
        let text = if output.trim().is_empty() {
            format!("(no output; exit {code}: {why})")
        } else {
            format!("{}\n[exit code {code}: {why}]", output.trim_end())
        };
        return Outcome::ok(text).with_exit(code);
    }
    // A failed, silent command says how it ended on the same line: "(no output; exit 1)" beats
    // a bare "(no output)", which says nothing about what happened. A timeout or a cancellation
    // keeps its own bracketed sentence, after whatever the command printed first.
    let text = match end {
        End::TimedOut => format!(
            "{}[Timed out after {} s; the command and its processes were stopped. Raise `timeout` \
             (up to {MAX_TIMEOUT}) or run something shorter.]",
            printed(&output),
            timeout.as_secs()
        ),
        End::Cancelled => format!(
            "{}[Cancelled by the user; the command was stopped.]",
            printed(&output)
        ),
        End::Exited(status) if status.success() => {
            if output.trim().is_empty() {
                return Outcome::ok("(no output; exit 0)".to_owned()).with_exit(0);
            }
            return Outcome::ok(output.trim_end().to_owned()).with_exit(0);
        }
        End::Exited(status) => {
            let ending = match (status.code(), status.signal()) {
                (Some(code), _) => format!("exit code {code}"),
                (None, Some(signal)) => format!("killed by signal {signal}"),
                (None, None) => "exited abnormally".to_owned(),
            };
            if output.trim().is_empty() {
                format!("(no output; {ending})")
            } else {
                format!("{}\n[{ending}]", output.trim_end())
            }
        }
    };
    let outcome = Outcome::error(text);
    let code = match end {
        End::Exited(status) => status.code(),
        _ => None,
    };
    match code {
        Some(code) => outcome.with_exit(code),
        None => outcome,
    }
}

/// Whatever a command printed, with a newline after it so a sentence can follow, or nothing for
/// a command that printed nothing.
fn printed(output: &str) -> String {
    if output.trim().is_empty() {
        String::new()
    } else {
        format!("{}\n", output.trim_end())
    }
}

/// A process group, killed when dropped so nothing the command started outlives it.
struct Group(Pid);

impl Group {
    fn signal(&self, signal: Signal) {
        // The group may already be gone; there is nothing to do then.
        let _ = kill_process_group(self.0, signal);
    }

    /// Waits up to `grace` for every process of the group to be gone. The shell going is not
    /// that: what it started may be cleaning up after the `TERM` it was sent, and ending the
    /// wait when the shell exits sent them `KILL` within a moment.
    async fn gone_within(&self, grace: Duration) -> bool {
        if grace.is_zero() {
            return false;
        }
        let deadline = tokio::time::Instant::now() + grace;
        loop {
            if rustix::process::test_kill_process_group(self.0).is_err() {
                return true;
            }
            if tokio::time::Instant::now() >= deadline {
                return false;
            }
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
    }
}

impl Drop for Group {
    fn drop(&mut self) {
        self.signal(Signal::KILL);
    }
}

/// The start and end of a stream, with the size of what was dropped in between.
#[derive(Default)]
struct Capture {
    head: Vec<u8>,
    tail: VecDeque<u8>,
    dropped: u64,
}

impl Capture {
    fn push(&mut self, mut bytes: &[u8]) {
        let room = KEEP.saturating_sub(self.head.len());
        let (into_head, rest) = bytes.split_at(room.min(bytes.len()));
        self.head.extend_from_slice(into_head);
        bytes = rest;
        self.tail.extend(bytes);
        let excess = self.tail.len().saturating_sub(KEEP);
        self.tail.drain(..excess);
        self.dropped += excess as u64;
    }

    fn into_text(self) -> String {
        self.text()
    }

    fn text(&self) -> String {
        let (front, back) = self.tail.as_slices();
        let mut tail = front.to_vec();
        tail.extend_from_slice(back);
        if self.dropped == 0 {
            // Nothing was dropped, so the head runs straight into the tail: a character the
            // split fell inside is one character, not two replacement marks.
            let mut all = self.head.clone();
            all.extend_from_slice(&tail);
            return String::from_utf8_lossy(&all).into_owned();
        }
        // The cut falls where it falls, possibly inside a character: the halves of it are dropped
        // rather than shown as two replacement marks.
        let head_end = match std::str::from_utf8(&self.head) {
            Err(error) if error.error_len().is_none() => error.valid_up_to(),
            _ => self.head.len(),
        };
        let tail_start = tail
            .iter()
            .position(|byte| byte & 0xC0 != 0x80)
            .unwrap_or(tail.len());
        let mut text = String::from_utf8_lossy(&self.head[..head_end]).into_owned();
        let _ = write!(text, "\n… [{} bytes of output not kept] …\n", self.dropped);
        text.push_str(&String::from_utf8_lossy(&tail[tail_start..]));
        text
    }
}

#[cfg(test)]
mod capture_tests {
    use super::*;

    #[test]
    fn reads_are_everything_unless_roots_are_named() {
        let mut sandbox = Sandbox {
            exe: PathBuf::from("prometheus"),
            reads: Vec::new(),
            writes: Vec::new(),
            tmpdir: None,
            deny_network: false,
            sockets: crate::sockets::Sockets::default(),
        };
        let workspace = std::path::Path::new("/w");
        let reads = |sandbox: &Sandbox| -> Vec<String> {
            let args = sandbox.args(workspace, false);
            args.windows(2)
                .filter(|pair| pair[0] == "--read")
                .map(|pair| pair[1].to_string_lossy().into_owned())
                .collect()
        };
        assert_eq!(reads(&sandbox), ["/"], "open: the whole machine");
        sandbox.reads = vec![PathBuf::from("/usr"), PathBuf::from("/w")];
        assert_eq!(reads(&sandbox), ["/usr", "/w"], "strict: only the roots");
    }

    #[test]
    fn a_locked_shell_loses_every_write_root_that_holds_the_workspace() {
        let sandbox = Sandbox {
            exe: PathBuf::from("prometheus"),
            reads: Vec::new(),
            writes: vec![
                PathBuf::from("/home/u/proj"),
                PathBuf::from("/home/u/proj/target"),
                PathBuf::from("/home/u"),
                PathBuf::from("/home/u/.cache/prometheus"),
            ],
            tmpdir: None,
            deny_network: false,
            sockets: crate::sockets::Sockets::default(),
        };
        let workspace = std::path::Path::new("/home/u/proj");
        let granted = |locked| -> Vec<String> {
            let args = sandbox.args(workspace, locked);
            args.windows(2)
                .filter(|pair| pair[0] == "--write")
                .map(|pair| pair[1].to_string_lossy().into_owned())
                .collect()
        };
        assert_eq!(granted(true), ["/dev/null", "/home/u/.cache/prometheus"]);
        assert_eq!(granted(false).len(), 5);
    }

    #[test]
    fn every_allowed_socket_is_passed_to_sandbox_exec() {
        let sandbox = Sandbox {
            exe: PathBuf::from("prometheus"),
            reads: Vec::new(),
            writes: Vec::new(),
            tmpdir: None,
            deny_network: false,
            sockets: crate::sockets::Sockets::with(vec![
                PathBuf::from("/run/one.sock"),
                PathBuf::from("/run/two.sock"),
            ]),
        };
        let args = sandbox.args(std::path::Path::new("/home/u/proj"), false);
        let granted: Vec<String> = args
            .windows(2)
            .filter(|pair| pair[0] == "--socket")
            .map(|pair| pair[1].to_string_lossy().into_owned())
            .collect();
        assert_eq!(granted, ["/run/one.sock", "/run/two.sock"]);
    }

    #[test]
    fn a_sandbox_can_be_taken_away_and_put_back_for_every_clone() {
        let sandbox = Sandbox {
            exe: PathBuf::from("prometheus"),
            reads: Vec::new(),
            writes: Vec::new(),
            tmpdir: None,
            deny_network: false,
            sockets: crate::sockets::Sockets::default(),
        };
        let shell = Bash::new(Some(sandbox.clone()));
        let monitor = shell.clone();
        assert!(shell.is_sandboxed() && monitor.is_sandboxed());
        shell.set_sandbox(None);
        assert!(
            !monitor.is_sandboxed(),
            "a clone made before the change follows it"
        );
        shell.set_sandbox(Some(sandbox));
        assert!(shell.is_sandboxed() && monitor.is_sandboxed());
    }

    #[test]
    fn a_character_split_where_the_head_ends_is_kept_whole_when_nothing_was_dropped() {
        let mut capture = Capture::default();
        // Two bytes of `é` straddle the head's end.
        let mut bytes = vec![b'a'; KEEP - 1];
        bytes.extend_from_slice("é and the rest".as_bytes());
        capture.push(&bytes);

        let text = capture.text();

        assert!(
            text.contains("é and the rest"),
            "{}",
            &text[text.len() - 20..]
        );
        assert!(!text.contains('\u{fffd}'), "no replacement marks");
    }

    #[test]
    fn a_cut_inside_a_character_shows_no_replacement_marks() {
        let mut capture = Capture::default();
        // Enough multibyte text that both ends are cut, mid-character.
        let text = format!("a{}", "é".repeat(KEEP * 2));
        capture.push(text.as_bytes());

        let shown = capture.text();

        assert!(shown.contains("bytes of output not kept"));
        assert!(!shown.contains('\u{fffd}'), "no replacement marks");
    }
}

/// Where a stream's output goes: kept for the result, and, once the command is moved to the
/// background, copied to its job file too.
#[derive(Default)]
struct Sink {
    capture: Capture,
    tee: Option<std::fs::File>,
}

impl Sink {
    fn shared() -> Arc<Mutex<Self>> {
        Arc::default()
    }

    fn take(sink: &Mutex<Self>) -> Capture {
        std::mem::take(&mut sink.lock().unwrap_or_else(PoisonError::into_inner).capture)
    }
}

async fn pump(mut stream: impl AsyncRead + Unpin, sink: &Mutex<Sink>) {
    let mut buffer = vec![0; 64 * 1024];
    while let Ok(read) = stream.read(&mut buffer).await {
        if read == 0 {
            break;
        }
        let mut sink = sink.lock().unwrap_or_else(PoisonError::into_inner);
        sink.capture.push(&buffer[..read]);
        if let Some(tee) = &mut sink.tee {
            tee.write_all(&buffer[..read]).ok();
        }
    }
}

#[cfg(test)]
mod confinement_tests {
    use std::os::unix::fs::PermissionsExt as _;

    use prometheus_agent::{Approval, Approver, Asker, Verdict};

    use super::*;

    /// A stand-in for `prometheus sandbox-exec` that ignores its arguments and prints `output`, as
    /// the sandbox would when something inside it is refused.
    fn failing_sandbox(dir: &std::path::Path, output: &str) -> Sandbox {
        let exe = dir.join("fake-sandbox-exec");
        std::fs::write(
            &exe,
            format!("#!/bin/sh\ncat <<'EOT'\n{output}\nEOT\nexit 1\n"),
        )
        .expect("script");
        std::fs::set_permissions(&exe, std::fs::Permissions::from_mode(0o755)).expect("mode");
        Sandbox {
            exe,
            reads: Vec::new(),
            writes: vec![dir.to_path_buf()],
            tmpdir: None,
            deny_network: false,
            sockets: crate::sockets::Sockets::default(),
        }
    }

    const BWRAP: &str = "bwrap: setting up uid map: Permission denied";

    struct Answering(Verdict, Arc<Mutex<Vec<Approval>>>);

    impl Approver for Answering {
        fn approve<'a>(&'a self, approval: &'a Approval) -> BoxFuture<'a, Verdict> {
            assert!(approval.needs_a_person(), "only a person may answer it");
            assert_eq!(approval.rule, None);
            self.1.lock().expect("asked").push(approval.clone());
            let verdict = self.0.clone();
            Box::pin(async move { verdict })
        }
    }

    fn context(
        dir: &std::path::Path,
        verdict: Option<Verdict>,
    ) -> (Context, Arc<Mutex<Vec<Approval>>>) {
        let policy =
            prometheus_policy::Policy::new(prometheus_policy::Mode::WorkspaceWrite, dir, true)
                .expect("policy");
        let mut context = Context::new(policy, dir.to_path_buf());
        let asked = Arc::new(Mutex::new(Vec::new()));
        if let Some(verdict) = verdict {
            context.asker = Asker::new(Arc::new(Answering(verdict, Arc::clone(&asked))));
        }
        (context, asked)
    }

    async fn run(shell: &Bash, command: &str, context: &Context) -> Outcome {
        shell.run(json!({"command": command}), context).await
    }

    #[test]
    fn only_a_plain_no_match_exit_is_an_answer_and_no_failure() {
        for (command, code, why) in [
            ("grep zzz f.txt", 1, Some("no matches")),
            ("rg -n zzz src", 1, Some("no matches")),
            ("/usr/bin/grep -q zzz f.txt", 1, Some("no matches")),
            ("cat f.txt | grep zzz", 1, Some("no matches")),
            ("grep zzz f.txt 2>&1", 1, Some("no matches")),
            ("LC_ALL=C grep zzz f.txt", 1, Some("no matches")),
            ("diff a.txt b.txt", 1, Some("the files differ")),
            ("cmp a b", 1, Some("the files differ")),
            ("test -f nope", 1, Some("false")),
            ("[ -f nope ]", 1, Some("false")),
            // Not the exit that means an answer: grep's 2 is a real error, and 0 is a success.
            ("grep zzz f.txt", 2, None),
            ("grep zzz f.txt", 0, None),
            // Another program, or another command's 1.
            ("false", 1, None),
            ("make test", 1, None),
            ("cargo test", 1, None),
            ("make && grep zzz f.txt", 1, None),
            ("grep zzz f.txt || false", 1, None),
            ("cd src; grep zzz f.txt", 1, None),
            ("(grep zzz f.txt)", 1, None),
            ("grep zzz f.txt\nfalse", 1, None),
            ("grep zzz f.txt &", 1, None),
            ("set -o pipefail; false | grep zzz", 1, None),
            ("false | cat", 1, None),
        ] {
            assert_eq!(
                answer_not_failure(command, code),
                why,
                "{command} exited {code}"
            );
        }
    }

    #[tokio::test]
    async fn a_miss_is_an_answer_and_no_error_but_keeps_its_exit_code_for_a_check() {
        let dir = tempfile::tempdir().expect("directory");
        std::fs::write(dir.path().join("f.txt"), "alpha\n").expect("write");
        std::fs::write(dir.path().join("g.txt"), "beta\n").expect("write");
        let shell = Bash::new(None);
        let (context, _) = context(dir.path(), None);

        let miss = run(&shell, "grep zzz f.txt", &context).await;
        assert!(!miss.is_error, "{miss:?}");
        assert_eq!(
            miss.exit,
            Some(1),
            "a check on this command still sees the 1"
        );
        assert!(miss.content.contains("no matches"), "{}", miss.content);

        let differ = run(&shell, "diff f.txt g.txt", &context).await;
        assert!(!differ.is_error, "{differ:?}");
        assert_eq!(differ.exit, Some(1));
        assert!(
            differ.content.contains("< alpha"),
            "the diff is shown: {}",
            differ.content
        );
        assert!(
            differ.content.contains("the files differ"),
            "{}",
            differ.content
        );

        let hit = run(&shell, "grep alpha f.txt", &context).await;
        assert_eq!((hit.is_error, hit.exit), (false, Some(0)));
    }

    #[tokio::test]
    async fn a_real_failure_stays_an_error_with_its_code() {
        let dir = tempfile::tempdir().expect("directory");
        std::fs::write(dir.path().join("f.txt"), "alpha\n").expect("write");
        let shell = Bash::new(None);
        let (context, _) = context(dir.path(), None);
        for (command, code) in [
            ("false", 1),
            ("grep zzz missing.txt", 2),
            ("true && grep zzz f.txt", 1),
            ("grep zzz f.txt || false", 1),
        ] {
            let outcome = run(&shell, command, &context).await;
            assert!(outcome.is_error, "{command}: {outcome:?}");
            assert_eq!(outcome.exit, Some(code), "{command}");
            assert!(
                outcome.content.contains(&format!("exit code {code}")),
                "{command}: {}",
                outcome.content
            );
        }
    }

    #[tokio::test]
    async fn ctrl_b_moves_one_of_two_parallel_commands_and_leaves_the_other() {
        let dir = tempfile::tempdir().expect("directory");
        let shell = Arc::new(Bash::new(None));
        let (context, _) = context(dir.path(), None);
        let start = |call: &str| {
            let shell = Arc::clone(&shell);
            let mut context = context.clone();
            context.call = Some(call.to_owned());
            tokio::spawn(async move { run(&shell, "sleep 2", &context).await })
        };
        let first = start("a");
        let second = start("b");
        // Both are waiting in the foreground before the operator presses it.
        for _ in 0..200 {
            if context.detach.len() == 2 {
                break;
            }
            tokio::time::sleep(std::time::Duration::from_millis(10)).await;
        }
        assert_eq!(
            context.detach.len(),
            2,
            "both commands are in the foreground"
        );

        let moved = context.detach_running();
        let outcome = tokio::time::timeout(std::time::Duration::from_secs(1), async {
            // Whichever started first is the oldest; it returns at once, the other keeps the turn.
            tokio::select! { out = first => ("a", out), out = second => ("b", out) }
        })
        .await
        .expect("one command comes back without waiting for sleep to finish");
        assert_eq!(Some(outcome.0.to_owned()), moved);
        let outcome = outcome.1.expect("the task");
        assert!(
            outcome
                .content
                .contains("moved this command to the background"),
            "{}",
            outcome.content
        );
        assert_eq!(
            context.detach.len(),
            1,
            "the other is still in the foreground"
        );
    }

    #[tokio::test]
    async fn an_allowed_nested_sandbox_runs_once_outside_and_says_so() {
        let dir = tempfile::tempdir().expect("directory");
        let shell = Bash::new(Some(failing_sandbox(dir.path(), BWRAP)));
        let (context, asked) = context(dir.path(), Some(Verdict::Allow));

        let outcome = run(&shell, "echo ran-outside", &context).await;

        assert!(!outcome.is_error, "{outcome:?}");
        assert!(
            outcome.content.contains("ran-outside"),
            "{}",
            outcome.content
        );
        assert!(
            outcome.content.contains("outside the sandbox"),
            "{}",
            outcome.content
        );
        let asked = asked.lock().expect("asked");
        assert_eq!(asked.len(), 1);
        assert!(asked[0].reason.contains("--no-network"));
        assert_eq!(asked[0].input["command"], "echo ran-outside");
    }

    #[tokio::test]
    async fn a_declined_nested_sandbox_is_not_run_and_the_model_is_told_not_to_work_around_it() {
        let dir = tempfile::tempdir().expect("directory");
        let shell = Bash::new(Some(failing_sandbox(dir.path(), BWRAP)));
        let (context, asked) = context(dir.path(), Some(Verdict::Deny(None)));

        let outcome = run(&shell, "echo ran-outside", &context).await;

        assert!(outcome.is_error, "{outcome:?}");
        assert!(
            !outcome.content.contains("ran-outside"),
            "{}",
            outcome.content
        );
        assert!(outcome.content.contains("declined"), "{}", outcome.content);
        assert!(
            outcome.content.contains("work around"),
            "{}",
            outcome.content
        );
        assert_eq!(asked.lock().expect("asked").len(), 1);
    }

    #[tokio::test]
    async fn with_nobody_to_ask_the_failure_is_explained_and_nothing_runs_outside() {
        let dir = tempfile::tempdir().expect("directory");
        let shell = Bash::new(Some(failing_sandbox(dir.path(), BWRAP)));
        let (context, _) = context(dir.path(), None);

        let outcome = run(&shell, "echo ran-outside", &context).await;

        assert!(outcome.is_error, "{outcome:?}");
        assert!(!outcome.content.contains("ran-outside"));
        assert!(
            outcome.content.contains("Nobody could be asked"),
            "{}",
            outcome.content
        );
        assert!(
            outcome.content.contains("/permissions"),
            "{}",
            outcome.content
        );
    }

    #[tokio::test]
    async fn a_shell_locked_by_plan_mode_never_asks_and_never_runs_outside() {
        let dir = tempfile::tempdir().expect("directory");
        let shell = Bash::new(Some(failing_sandbox(dir.path(), BWRAP)));
        let (context, asked) = context(dir.path(), Some(Verdict::Allow));
        context
            .locked
            .store(true, std::sync::atomic::Ordering::SeqCst);

        let outcome = run(&shell, "echo ran-outside", &context).await;

        assert!(outcome.is_error, "{outcome:?}");
        assert!(!outcome.content.contains("ran-outside"));
        assert!(
            outcome.content.contains("sandbox of its own"),
            "{}",
            outcome.content
        );
        assert!(asked.lock().expect("asked").is_empty());
    }

    #[tokio::test]
    async fn a_background_command_is_never_offered_a_run_outside() {
        let dir = tempfile::tempdir().expect("directory");
        let shell = Bash::new(Some(failing_sandbox(dir.path(), BWRAP)));
        let (context, asked) = context(dir.path(), Some(Verdict::Allow));

        let outcome = shell
            .run(json!({"command": "echo x", "background": true}), &context)
            .await;

        assert!(
            outcome.content.contains("Started job"),
            "{}",
            outcome.content
        );
        assert!(asked.lock().expect("asked").is_empty());
    }

    #[tokio::test]
    async fn a_reader_printing_a_log_of_the_failure_is_left_alone() {
        let dir = tempfile::tempdir().expect("directory");
        let shell = Bash::new(Some(failing_sandbox(dir.path(), BWRAP)));
        let (context, asked) = context(dir.path(), Some(Verdict::Allow));

        let outcome = run(&shell, "cat build.log", &context).await;

        assert!(outcome.content.contains(BWRAP), "{}", outcome.content);
        assert!(!outcome.content.contains("sandbox of its own"));
        assert!(asked.lock().expect("asked").is_empty());
    }

    #[tokio::test]
    async fn a_write_the_sandbox_refused_is_explained_and_an_ordinary_error_is_not() {
        let dir = tempfile::tempdir().expect("directory");
        let elsewhere = tempfile::tempdir().expect("elsewhere");
        let target = elsewhere.path().join("out.txt");
        let refused = format!("sh: line 1: {}: Permission denied", target.display());
        let shell = Bash::new(Some(failing_sandbox(dir.path(), &refused)));
        let (context, asked) = context(dir.path(), Some(Verdict::Allow));

        let outcome = run(&shell, "echo hi > out.txt", &context).await;

        assert!(
            outcome.content.contains("The shell's sandbox refused"),
            "{}",
            outcome.content
        );
        assert!(
            outcome.content.contains("chmod, sudo"),
            "{}",
            outcome.content
        );
        assert!(
            asked.lock().expect("asked").is_empty(),
            "no run outside for a write"
        );

        let shell = Bash::new(Some(failing_sandbox(
            dir.path(),
            "cat: /etc/shadow: Permission denied",
        )));
        let outcome = run(&shell, "cat /etc/shadow", &context).await;
        assert!(
            !outcome.content.contains("sandbox refused"),
            "{}",
            outcome.content
        );
    }
}

/// `text` cut to at most `room` bytes at a character boundary, for a result a note must fit
/// inside.
fn cut_for(text: &str, room: usize) -> String {
    if text.len() <= room {
        return text.to_owned();
    }
    let mut end = room;
    while end > 0 && !text.is_char_boundary(end) {
        end -= 1;
    }
    format!("{}\n… [cut to make room for the note]", &text[..end])
}
