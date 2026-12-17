//! Background jobs: commands started with `bash` and `background: true` or moved there with
//! Ctrl+B, such as a dev server, a watcher or a long build, and subagents sent to the
//! background. They keep running while the agent works; the `job` tool, `/tasks` and the agent
//! panel list them, read their output, wait for them and stop them. A command that exits tells
//! the agent at its next step; a subagent's report wakes it. Every job stops with the session.
//!
//! One supervisor watches them all: a single task, once a second, reads what each running job
//! printed since it last looked, so the panel and every row can say how much a job has said and
//! when it last said it. Only a change worth telling someone about wakes anything: a monitor's
//! new lines (at most every few seconds), a job gone quiet at a prompt, a job that ended.

use std::fmt::Write as _;
use std::path::PathBuf;
use std::sync::{Arc, Mutex, PoisonError};
use std::time::{Duration, Instant};

use futures_util::future::BoxFuture;
use prometheus_agent::{Background, Context, Inbox, Late, Outcome, Report, Tool};
use prometheus_ai::ToolSpec;
use prometheus_policy::Access;
use rustix::process::{Pid, Signal, kill_process_group};
use serde::Deserialize;
use serde_json::{Value, json};
use tokio::sync::watch;
use tokio_util::sync::CancellationToken;

use crate::parse;

/// Lines of output `job` shows by default.
const DEFAULT_LINES: usize = 40;
/// The most lines `job` shows.
const MAX_LINES: usize = 400;
/// The longest `wait`, in seconds.
const MAX_WAIT: u64 = 600;
/// How long a stopped job gets to exit before it is killed.
const STOP_GRACE: Duration = Duration::from_secs(2);

/// How often a running job is looked at: what it printed since, and whether it got stuck.
const POLL: Duration = Duration::from_secs(1);
/// The most bytes of a job's new output read in one look.
const READ_CHUNK: u64 = 64 * 1024;
/// The most one job's output file may grow to before the job is stopped: a runaway loop that
/// prints forever must not fill the disk.
const MAX_OUTPUT: u64 = 256 * 1024 * 1024;
/// The most jobs that may run at once. A model that keeps starting servers without stopping
/// them hears about this rather than the machine running out of processes.
const MAX_RUNNING: usize = 64;
/// The longest a background start waits for the job's first output before it returns anyway.
const SETTLE: Duration = Duration::from_millis(100);
/// How often that wait looks at the job.
const SETTLE_POLL: Duration = Duration::from_millis(2);
/// How many finished jobs stay on the list after newer ones start.
const KEEP_FINISHED: usize = 32;

/// How a job stands.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum State {
    /// Still running.
    Running,
    /// Exited with this code; `None` when a signal ended it.
    Exited(Option<i32>),
    /// Stopped by `job` or by the operator.
    Stopped,
}

/// What a job is: a command, a command watched for its output, or a subagent.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    /// A command that runs to its end, whether it was started in the background or moved there.
    Command,
    /// A command started to watch what it prints (`monitor`).
    Monitor,
    /// A subagent sent to the background.
    Subagent,
}

impl Kind {
    /// The word the interface uses for it.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Command => "job",
            Self::Monitor => "monitor",
            Self::Subagent => "agent",
        }
    }
}

/// A job, as the interface and `job` show it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct JobInfo {
    /// Its number, from 1.
    pub id: u32,
    /// The command, or what a subagent was asked to do.
    pub command: String,
    /// How it stands.
    pub state: State,
    /// What it is.
    pub kind: Kind,
    /// How long it has run, or ran.
    pub elapsed: Duration,
    /// The file its output goes to.
    pub output: PathBuf,
    /// Whether it is running but quiet at what looks like a prompt for input, which nothing can
    /// answer: stuck.
    pub waiting: bool,
    /// Whether it may still change files. A read-only subagent may not.
    pub writes: bool,
    /// Lines it has printed so far.
    pub lines: u64,
    /// Bytes it has printed so far.
    pub bytes: u64,
    /// How long ago it last printed, for a running job.
    pub since_output: Option<Duration>,
    /// The last line it printed, shortened.
    pub last_line: Option<String>,
}

impl JobInfo {
    /// Whether it was started to watch its output, rather than to run.
    #[must_use]
    pub const fn monitor(&self) -> bool {
        matches!(self.kind, Kind::Monitor)
    }
}

/// A job started to watch its output: what the panel calls it, how long it watches, and how much
/// of what it printed has been told to the agent.
struct Watch {
    description: String,
    timeout: Duration,
    /// Lines already sent, over the life of the watch.
    sent: usize,
    /// When the agent was last told about new lines: they are gathered into one note per period,
    /// so a command printing a hundred lines a second does not become a hundred turns.
    noted: Option<Instant>,
}

struct Job {
    id: u32,
    command: String,
    started: Instant,
    ended: Option<Instant>,
    state: State,
    kind: Kind,
    /// Whether it may still change files: a read-only subagent may not, and a mode that freezes
    /// the workspace leaves it running.
    writes: bool,
    output: PathBuf,
    group: Option<Pid>,
    /// What stops work that is not a process, such as a subagent.
    stop: Option<CancellationToken>,
    /// Who hears when this job needs a word: a shell command's worker, or nobody for work whose
    /// report is posted by whoever started it.
    inbox: Option<Inbox>,
    /// How far into the output file the supervisor has read.
    offset: u64,
    lines: u64,
    bytes: u64,
    last_output: Option<Instant>,
    last_line: Option<String>,
    waiting: bool,
    /// Whether the agent has already been told this job waits at a prompt.
    told_waiting: bool,
    watch: Option<Watch>,
}

impl Job {
    fn info(&self) -> JobInfo {
        JobInfo {
            id: self.id,
            command: self.command.clone(),
            state: self.state,
            kind: self.kind,
            elapsed: self.ended.unwrap_or_else(Instant::now) - self.started,
            output: self.output.clone(),
            waiting: self.waiting,
            writes: self.writes,
            lines: self.lines,
            bytes: self.bytes,
            since_output: self
                .last_output
                .filter(|_| self.state == State::Running)
                .map(|at| at.elapsed()),
            last_line: self.last_line.clone(),
        }
    }
}

/// How long a job's output must have been still before a prompt at its end means it is stuck.
const STALL: Duration = Duration::from_secs(45);
/// How often, at most, a monitor's new output reaches the agent.
const NOTE_EVERY: Duration = Duration::from_secs(2);

/// Whether `line` is a question a person would answer: a yes or no, a password, a key press.
fn looks_like_prompt(line: &str) -> bool {
    let line = line.trim().to_lowercase();
    [
        "(y/n)",
        "[y/n]",
        "(yes/no)",
        "[yes/no]",
        "[y/n/",
        "press enter to continue",
    ]
    .iter()
    .any(|prompt| line.contains(prompt))
        || ["password:", "passphrase:", "[sudo] password for"]
            .iter()
            .any(|prompt| line.ends_with(prompt) || line.contains(prompt))
}

#[derive(Default)]
struct Inner {
    next: u32,
    jobs: Vec<Job>,
    /// Whether the supervisor task is running; `false` when nothing has been started yet, or
    /// when nothing is running any more.
    supervised: bool,
}

impl Drop for Inner {
    // Nothing a job started outlives the session.
    fn drop(&mut self) {
        for job in &self.jobs {
            if let (State::Running, Some(group)) = (job.state, job.group) {
                let _ = kill_process_group(group, Signal::KILL);
            }
            if let (State::Running, Some(stop)) = (job.state, &job.stop) {
                stop.cancel();
            }
        }
    }
}

/// The session's background jobs, shared by `bash` and `job`.
#[derive(Clone)]
pub struct Jobs {
    inner: Arc<Mutex<Inner>>,
    changed: Arc<watch::Sender<u64>>,
}

/// How often a job whose shell has exited is checked for what it left running.
const LINGER_POLL: Duration = Duration::from_millis(500);

/// Waits, once a job's shell has exited, until nothing of its process group is left; false when
/// the jobs were dropped meanwhile (the session ended, which kills the group itself). A command
/// such as `server &` returns at once and leaves the server running in the group: the job is
/// still running then, `job stop` can end it, and ending the session does. A group that is
/// already empty is not signalled or waited for, so a group id that has since been reused is
/// never touched.
async fn outlived(group: Option<Pid>, jobs: &WeakJobs) -> bool {
    let Some(group) = group else {
        return true;
    };
    while rustix::process::test_kill_process_group(group).is_ok() {
        if jobs.upgrade().is_none() {
            return false;
        }
        tokio::time::sleep(LINGER_POLL).await;
    }
    true
}

/// A hold on the jobs that does not keep them alive.
pub struct WeakJobs {
    inner: std::sync::Weak<Mutex<Inner>>,
    changed: Arc<watch::Sender<u64>>,
}

impl WeakJobs {
    /// The jobs, if the session still has them.
    #[must_use]
    pub fn upgrade(&self) -> Option<Jobs> {
        Some(Jobs {
            inner: self.inner.upgrade()?,
            changed: Arc::clone(&self.changed),
        })
    }
}

impl std::fmt::Debug for Jobs {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("Jobs")
            .field("count", &self.list().len())
            .finish()
    }
}

impl Default for Jobs {
    fn default() -> Self {
        Self {
            inner: Arc::default(),
            changed: Arc::new(watch::channel(0).0),
        }
    }
}

impl Jobs {
    fn inner(&self) -> std::sync::MutexGuard<'_, Inner> {
        self.inner.lock().unwrap_or_else(PoisonError::into_inner)
    }

    #[must_use]
    pub fn downgrade(&self) -> WeakJobs {
        WeakJobs {
            inner: Arc::downgrade(&self.inner),
            changed: Arc::clone(&self.changed),
        }
    }

    fn notify(&self) {
        self.changed.send_modify(|version| *version += 1);
    }

    /// Every job, oldest first.
    #[must_use]
    pub fn list(&self) -> Vec<JobInfo> {
        self.inner().jobs.iter().map(Job::info).collect()
    }

    /// Job `id` and the last `lines` lines of its output, for the operator to read; `None` when
    /// there is no such job.
    #[must_use]
    pub fn output(&self, id: u32, lines: usize) -> Option<(JobInfo, String)> {
        let job = self.list().into_iter().find(|job| job.id == id)?;
        let text = tail(&job, lines);
        Some((job, text))
    }

    /// Changes whenever a job starts, ends, is stopped, or prints something worth telling.
    #[must_use]
    pub fn subscribe(&self) -> watch::Receiver<u64> {
        self.changed.subscribe()
    }

    /// Whether another job may start: when too many already run, the model hears to stop some
    /// rather than the machine running out of processes.
    fn room(&self) -> Result<(), String> {
        let running = self
            .inner()
            .jobs
            .iter()
            .filter(|job| job.state == State::Running)
            .count();
        if running >= MAX_RUNNING {
            return Err(format!(
                "Not started: {running} background jobs are already running, which is the most \
                 this session keeps. Stop some with `job stop` and start this again."
            ));
        }
        Ok(())
    }

    fn push(
        &self,
        command: &str,
        output: PathBuf,
        kind: Kind,
        group: Option<Pid>,
        stop: Option<CancellationToken>,
        inbox: Option<Inbox>,
    ) -> u32 {
        let id = {
            let mut inner = self.inner();
            inner.next += 1;
            let id = inner.next;
            inner.jobs.push(Job {
                id,
                command: command.to_owned(),
                started: Instant::now(),
                ended: None,
                state: State::Running,
                kind,
                writes: true,
                output,
                group,
                stop,
                inbox,
                offset: 0,
                lines: 0,
                bytes: 0,
                last_output: None,
                last_line: None,
                waiting: false,
                told_waiting: false,
                watch: None,
            });
            // Older finished jobs go once there are more than the list keeps: the panel is not
            // a history, and a session that starts many short commands must not grow forever.
            let finished = inner
                .jobs
                .iter()
                .filter(|job| job.state != State::Running)
                .count();
            if finished > KEEP_FINISHED {
                let mut excess = finished - KEEP_FINISHED;
                inner.jobs.retain(|job| {
                    if job.state == State::Running || excess == 0 {
                        return true;
                    }
                    excess -= 1;
                    false
                });
            }
            id
        };
        self.notify();
        id
    }

    /// Tracks `child`, which writes to `output`, as a new job; returns its number, or why it
    /// cannot start. When it exits, `inbox` hears so at the agent's next step.
    pub(crate) fn add(
        &self,
        command: &str,
        output: PathBuf,
        mut child: tokio::process::Child,
        inbox: Inbox,
    ) -> Result<u32, String> {
        self.room()?;
        let group = child
            .id()
            .and_then(|id| i32::try_from(id).ok())
            .and_then(Pid::from_raw);
        let id = self.push(
            command,
            output,
            Kind::Command,
            group,
            None,
            Some(inbox.clone()),
        );
        self.supervise();
        // The waiting task holds the jobs weakly: a strong hold would keep them alive until the
        // process ended, and their drop is what stops what they started with the session.
        let jobs = self.downgrade();
        tokio::spawn(async move {
            let code = child.wait().await.ok().and_then(|status| status.code());
            if !outlived(group, &jobs).await {
                return;
            }
            if let Some(jobs) = jobs.upgrade() {
                jobs.exited(id, code, &inbox);
            }
        });
        Ok(id)
    }

    /// Waits until job `id` has begun running: its output file has its first byte, or it has
    /// already ended, or `SETTLE` has passed, whichever comes first. A process that has only been
    /// spawned may not have run its first command yet, so a job reported as started at once
    /// could still be unborn when the next tool call in the same reply (an edit of a file the
    /// script reads) ran.
    pub(crate) async fn settled(&self, id: u32, output: &std::path::Path) {
        let deadline = tokio::time::Instant::now() + SETTLE;
        loop {
            let ended = self
                .inner()
                .jobs
                .iter()
                .find(|job| job.id == id)
                .is_none_or(|job| job.state != State::Running);
            let printed = std::fs::metadata(output).is_ok_and(|meta| meta.len() > 0);
            if ended || printed || tokio::time::Instant::now() >= deadline {
                return;
            }
            tokio::time::sleep(SETTLE_POLL).await;
        }
    }

    /// Tracks a command already running as a job, as when the operator moves it to the
    /// background: `group` is its process group, `finished` resolves to its exit code, and its
    /// output goes to `output`. When it exits, `inbox` hears so at the agent's next step.
    pub(crate) fn adopt(
        &self,
        command: &str,
        output: PathBuf,
        group: Option<Pid>,
        finished: impl std::future::Future<Output = Option<i32>> + Send + 'static,
        inbox: Inbox,
    ) -> u32 {
        let id = self.push(command, output, Kind::Command, group, None, None);
        self.supervise();
        let jobs = self.downgrade();
        tokio::spawn(async move {
            let code = finished.await;
            if !outlived(group, &jobs).await {
                return;
            }
            if let Some(jobs) = jobs.upgrade() {
                jobs.exited(id, code, &inbox);
            }
        });
        id
    }

    /// Makes job `id` one that watches its output: its new lines reach the agent at most every
    /// [`NOTE_EVERY`], for `timeout`, up to [`crate::monitor::MAX_LINES`] in all.
    pub(crate) fn watch(&self, id: u32, description: String, timeout: Duration) {
        self.update(id, |job| {
            job.kind = Kind::Monitor;
            job.watch = Some(Watch {
                description,
                timeout,
                sent: 0,
                noted: None,
            });
        });
        self.notify();
    }

    /// Applies `change` to job `id`, if there is one, holding the lock only meanwhile.
    fn update<T>(&self, id: u32, change: impl FnOnce(&mut Job) -> T) -> Option<T> {
        self.inner()
            .jobs
            .iter_mut()
            .find(|job| job.id == id)
            .map(change)
    }

    fn finish(&self, id: u32, code: Option<i32>) -> Option<JobInfo> {
        let found = self.update(id, |job| {
            job.ended = Some(Instant::now());
            if job.state == State::Running {
                job.state = State::Exited(code);
            }
            job.waiting = false;
            job.info()
        });
        if found.is_some() {
            self.notify();
        }
        found
    }

    /// A command job ended: the agent hears at its next step, unless it was stopped on
    /// purpose or it was a monitor, whose end the supervisor already reported.
    fn exited(&self, id: u32, code: Option<i32>, inbox: &Inbox) {
        // Whoever the job reports to now: its starter may have ended and handed it on.
        let current = self.update(id, |job| job.inbox.clone()).flatten();
        let inbox = current.as_ref().unwrap_or(inbox);
        let Some(job) = self.finish(id, code) else {
            return;
        };
        if job.state == State::Stopped {
            return;
        }
        // A monitor told the agent what it printed while it ran; its end is the last thing it
        // has to say, and the agent would otherwise keep waiting for lines that never come.
        let text = match job.kind {
            Kind::Monitor => format!(
                "Monitor {} `{}` ended: {}. Its last output:\n{}",
                job.id,
                job.command,
                describe(&job),
                tail(&job, 10)
            ),
            Kind::Command | Kind::Subagent => format!(
                "Background job {} `{}` {}. Its last output:\n{}",
                job.id,
                job.command,
                describe(&job),
                tail(&job, 10)
            ),
        };
        inbox.post_quietly(Late {
            source: "job".to_owned(),
            call: None,
            report: Report::calm(text),
        });
    }

    /// Stops job `id` and whatever it started: asked to end, then killed after a moment.
    ///
    /// # Errors
    ///
    /// Says why when there is no such job or it is not running.
    pub fn stop(&self, id: u32) -> Result<(), String> {
        let group = self
            .update(id, |job| {
                if job.state != State::Running {
                    return Err(format!("Job {id} is not running."));
                }
                job.state = State::Stopped;
                job.waiting = false;
                Ok(job.group)
            })
            .ok_or_else(|| format!("There is no job {id}."))??;
        if let Some(group) = group {
            let _ = kill_process_group(group, Signal::TERM);
            tokio::spawn(async move {
                tokio::time::sleep(STOP_GRACE).await;
                let _ = kill_process_group(group, Signal::KILL);
            });
        }
        if let Some(stop) = self.update(id, |job| job.stop.clone()).flatten() {
            stop.cancel();
        }
        self.notify();
        Ok(())
    }

    /// The one task that looks at every running job, once a second, for as long as the session
    /// has them. It reads what each printed since it last looked, so the list can say how much
    /// and how recently; posts a monitor's new lines, at most every [`NOTE_EVERY`]; and tells
    /// the agent once about a job gone quiet at a prompt nothing can answer. It starts with the
    /// first job and ends when nothing runs any more, so an idle session wakes for nothing.
    fn supervise(&self) {
        if std::mem::replace(&mut self.inner().supervised, true) {
            return;
        }
        let jobs = self.downgrade();
        let changed = Arc::clone(&self.changed);
        tokio::spawn(async move {
            loop {
                tokio::time::sleep(POLL).await;
                let Some(jobs) = jobs.upgrade() else {
                    return;
                };
                let notes = jobs.observe_all();
                // One wake for the whole round: the interface redraws once, whatever it heard,
                // and the last note before a job ends is still posted.
                changed.send_modify(|version| *version += 1);
                for (inbox, late) in notes {
                    inbox.post_quietly(late);
                }
                let emptied = {
                    let mut inner = jobs.inner();
                    if inner.jobs.iter().any(|job| job.state == State::Running) {
                        false
                    } else {
                        inner.supervised = false;
                        true
                    }
                };
                if emptied {
                    return;
                }
            }
        });
    }

    /// Looks at every running job once; returns what has to be said, and wakes nobody by itself.
    fn observe_all(&self) -> Vec<(Inbox, Late)> {
        let mut notes = Vec::new();
        {
            let mut inner = self.inner();
            for job in &mut inner.jobs {
                if job.state != State::Running {
                    continue;
                }
                let grew = job.poll_output();
                if grew && job.kind != Kind::Monitor {
                    // Something was printed: it is not stuck at a prompt, whatever it looked like.
                    job.waiting = false;
                    job.told_waiting = false;
                }
                if !job.waiting
                    && !job.told_waiting
                    && matches!(job.kind, Kind::Command)
                    && job.quiet_for(STALL)
                    && job.ends_at_a_prompt()
                {
                    job.waiting = true;
                    job.told_waiting = true;
                    if let Some(inbox) = &job.inbox {
                        notes.push((
                            inbox.clone(),
                            Late {
                                source: "job".to_owned(),
                                call: None,
                                report: Report::calm(format!(
                                    "Background job {} `{}` has been quiet at what looks like a \
                                     prompt for input:\n{}\nNothing can answer it. Stop it with \
                                     `job stop`, or start it again with the answer given up front \
                                     (`yes |`, a flag).",
                                    job.id,
                                    job.command,
                                    tail(&job.info(), 3)
                                )),
                            },
                        ));
                    }
                    continue;
                }
                let Some(inbox) = job.inbox.clone() else {
                    continue;
                };
                if let Some(late) = job.monitor_note() {
                    notes.push((inbox, late));
                }
            }
        }
        notes
    }

    /// The tool that checks on these jobs, without a sandbox whose socket refusals it could offer.
    #[must_use]
    pub fn tool(&self) -> JobTool {
        self.tool_with_sockets(None)
    }

    /// The tool that checks on these jobs and can ask about sockets refused by sandboxed jobs.
    #[must_use]
    pub fn tool_with_sockets(&self, sockets: Option<crate::sockets::Sockets>) -> JobTool {
        JobTool {
            jobs: self.clone(),
            sockets,
        }
    }
}

impl Job {
    /// How long its output has been still, when it has been long enough to matter.
    fn quiet_for(&self, span: Duration) -> bool {
        self.last_output.is_none_or(|at| at.elapsed() >= span) && self.started.elapsed() >= span
    }

    /// Whether the end of its output is a question a person would answer.
    fn ends_at_a_prompt(&self) -> bool {
        self.last_line.as_deref().is_some_and(looks_like_prompt)
    }

    /// Reads what job printed since the last look, updating its counters; whether it printed
    /// anything. A job that outgrew [`MAX_OUTPUT`] is stopped.
    fn poll_output(&mut self) -> bool {
        // A job already stopped is not stopped again: the poller runs on a clock, and a second
        // look before the state settles would send a second TERM/KILL pair (`L9`'s audit).
        if self.state != State::Running {
            return false;
        }
        let Ok(meta) = std::fs::metadata(&self.output) else {
            return false;
        };
        let length = meta.len();
        if length >= MAX_OUTPUT {
            kill_process_group_opt(self.group, Signal::TERM);
            // Whatever ignores TERM is stopped soon after: a job over its log is over, and a
            // process still writing to a full file is one nothing can stop any more.
            let group = self.group;
            tokio::spawn(async move {
                tokio::time::sleep(STOP_GRACE).await;
                kill_process_group_opt(group, Signal::KILL);
            });
            if let Some(stop) = &self.stop {
                stop.cancel();
            }
            self.state = State::Stopped;
            return false;
        }
        self.bytes = length;
        if length <= self.offset {
            return false;
        }
        let Some((lines, last, read)) = read_lines(&self.output, self.offset, READ_CHUNK) else {
            return false;
        };
        self.offset += read;
        self.lines += lines;
        if last.is_some() {
            self.last_line = last;
        }
        self.last_output = Some(Instant::now());
        true
    }

    /// What a monitor's new lines say, when it is time to say them: one note at most every
    /// [`NOTE_EVERY`] with its newest lines, or word that its time ran out or that it prints
    /// more than [`MONITOR_MAX_LINES`] in all. `None` when there is nothing to say yet.
    fn monitor_note(&mut self) -> Option<Late> {
        let watch = self.watch.as_mut()?;
        let overdue = self.started.elapsed() >= watch.timeout;
        let overlong = self.lines >= u64::try_from(MONITOR_MAX_LINES).unwrap_or(u64::MAX);
        if overdue || overlong {
            self.state = State::Stopped;
            self.waiting = false;
            kill_process_group_opt(self.group, Signal::KILL);
            if let Some(stop) = &self.stop {
                stop.cancel();
            }
            let why = if overdue {
                format!("its {} s ran out", watch.timeout.as_secs())
            } else {
                format!(
                    "it printed {MONITOR_MAX_LINES} lines in all, more than is worth watching: \
                     filter it (`grep --line-buffered`) and start it again"
                )
            };
            return Some(Late {
                source: "monitor".to_owned(),
                call: None,
                report: Report::calm(format!(
                    "Monitor {} ({}) stopped: {why}.",
                    self.id, watch.description
                )),
            });
        }
        let lines = usize::try_from(self.lines).unwrap_or(usize::MAX);
        if watch.noted.is_some_and(|at| at.elapsed() < NOTE_EVERY) || lines <= watch.sent {
            return None;
        }
        watch.noted = Some(Instant::now());
        let shown = lines.saturating_sub(watch.sent);
        let description = watch.description.clone();
        watch.sent = lines;
        let info = self.info();
        Some(Late {
            source: "monitor".to_owned(),
            call: None,
            report: Report::calm(format!(
                "Monitor {} ({}) — {shown} new line{}, {} in all:\n{}",
                info.id,
                description,
                if shown == 1 { "" } else { "s" },
                info.lines,
                // Only what was not said before, through the same offset the counters read.
                tail_until(&info, shown.min(NOTE_LINES), self.offset),
            )),
        })
    }
}

/// How many of a monitor's newest lines one note carries.
const NOTE_LINES: usize = 25;
/// The most lines a monitor may print in all before it is stopped as too noisy to watch.
const MONITOR_MAX_LINES: usize = 500;

/// Signals `group`, when there is one.
fn kill_process_group_opt(group: Option<Pid>, signal: Signal) {
    if let Some(group) = group {
        let _ = kill_process_group(group, signal);
    }
}

/// Whole lines starting at `offset` in `path`, up to `limit` bytes: how many there were, the last
/// one, and how many bytes were read (a partial last line is left for the next look).
fn read_lines(
    path: &std::path::Path,
    offset: u64,
    limit: u64,
) -> Option<(u64, Option<String>, u64)> {
    use std::io::{Read as _, Seek as _};
    let mut file = std::fs::File::open(path).ok()?;
    file.seek(std::io::SeekFrom::Start(offset)).ok()?;
    let mut bytes = Vec::new();
    file.take(limit).read_to_end(&mut bytes).ok()?;
    let whole = bytes
        .iter()
        .rposition(|byte| *byte == b'\n')
        .map_or(0, |at| at + 1);
    let text = String::from_utf8_lossy(&bytes[..whole]);
    let lines = u64::try_from(text.lines().count()).unwrap_or(0);
    let last = text
        .lines()
        .rev()
        .find(|line| !line.trim().is_empty())
        .map(|line| match line.char_indices().nth(MAX_LINE_CHARS) {
            Some((at, _)) => format!("{}…", &line[..at]),
            None => line.to_owned(),
        });
    Some((lines, last, u64::try_from(whole).unwrap_or(0)))
}

impl Background for Jobs {
    fn track(&self, label: &str, output: PathBuf, stop: CancellationToken, writes: bool) -> u32 {
        let id = self.push(label, output, Kind::Subagent, None, Some(stop), None);
        if !writes {
            self.update(id, |job| job.writes = false);
        }
        self.supervise();
        id
    }

    fn ended(&self, id: u32, ok: bool) {
        self.finish(id, Some(i32::from(!ok)));
    }

    fn release(&self, from: &Inbox, to: &Inbox) {
        let mut inner = self.inner();
        for job in &mut inner.jobs {
            if job.state == State::Running
                && job.inbox.as_ref().is_some_and(|inbox| inbox.same(from))
            {
                job.inbox = Some(to.clone());
            }
        }
    }
}

/// A job's state in a few words: `running 1:20`, `exited 0 after 12s`.
#[must_use]
pub fn describe(job: &JobInfo) -> String {
    let elapsed = prometheus_agent::span(job.elapsed);
    match job.state {
        State::Running if job.waiting => format!("running {elapsed} · waiting for input"),
        State::Running => format!("running {elapsed}"),
        State::Exited(Some(code)) => format!("exited {code} after {elapsed}"),
        State::Exited(None) => format!("ended by a signal after {elapsed}"),
        State::Stopped => format!("stopped after {elapsed}"),
    }
}

/// The most of a job's output read to show its end: a build log of gigabytes must not be loaded
/// to look at its last lines.
const TAIL_BYTES: u64 = 256 * 1024;
/// The most of one line of a job's output shown.
const MAX_LINE_CHARS: usize = 2_000;

/// The last `lines` lines of `job`'s output.
fn tail(job: &JobInfo, lines: usize) -> String {
    tail_until(job, lines, u64::MAX)
}

/// The last `lines` lines of `job`'s output through `end`, even while the file keeps growing.
fn tail_until(job: &JobInfo, lines: usize, end: u64) -> String {
    use std::io::{Read as _, Seek as _};
    let mut cut = false;
    let bytes = std::fs::File::open(&job.output)
        .and_then(|mut file| {
            let length = file.metadata()?.len().min(end);
            let mut bytes = Vec::new();
            if length > TAIL_BYTES {
                cut = true;
                file.seek(std::io::SeekFrom::Start(length - TAIL_BYTES))?;
            }
            file.take(TAIL_BYTES).read_to_end(&mut bytes)?;
            Ok(bytes)
        })
        .unwrap_or_default();
    let mut text = String::from_utf8_lossy(&bytes).into_owned();
    if cut {
        // The read began mid-line: drop that piece.
        text = text
            .split_once('\n')
            .map_or_else(String::new, |(_, rest)| rest.to_owned());
    }
    let all: Vec<&str> = text.lines().collect();
    let shown = &all[all.len().saturating_sub(lines)..];
    let mut out = String::new();
    if cut {
        let _ = writeln!(
            out,
            "[earlier output left out; all of it is in {}]",
            job.output.display()
        );
    } else if all.len() > shown.len() {
        let _ = writeln!(
            out,
            "[{} earlier lines; all of it is in {}]",
            all.len() - shown.len(),
            job.output.display()
        );
    }
    if shown.is_empty() {
        out.push_str("(no output yet)");
    } else {
        // A progress bar or a minified file is one enormous line: each is cut, so the tail stays
        // small enough to put in front of the model.
        let cut_line = |line: &str| match line.char_indices().nth(MAX_LINE_CHARS) {
            Some((at, _)) => format!("{}… [line cut]", &line[..at]),
            None => line.to_owned(),
        };
        out.push_str(
            &shown
                .iter()
                .map(|line| cut_line(line))
                .collect::<Vec<_>>()
                .join("\n"),
        );
    }
    out
}

/// The jobs as `job list` shows them: what each one is, how it stands, how much it printed and
/// what it printed last. One `job` has no history to speak of, so an empty list says so.
fn listing(jobs: &[JobInfo]) -> String {
    if jobs.is_empty() {
        return "No background jobs.".to_owned();
    }
    jobs.iter()
        .map(|job| {
            let said = if job.lines == 0 {
                "no output yet".to_owned()
            } else {
                format!(
                    "{} line{}",
                    job.lines,
                    if job.lines == 1 { "" } else { "s" }
                )
            };
            let last = job
                .last_line
                .as_ref()
                .map_or_else(String::new, |line| format!(" · last: {line}"));
            format!(
                "{} {} {} `{}` · {said}{last}",
                job.kind.name(),
                job.id,
                describe(job),
                job.command
            )
        })
        .collect::<Vec<_>>()
        .join("\n")
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Args {
    action: Action,
    id: Option<u32>,
    lines: Option<usize>,
    timeout: Option<u64>,
}

#[derive(Deserialize, Clone, Copy, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
enum Action {
    List,
    Output,
    Wait,
    Stop,
}

/// `job`: checks on background jobs.
#[derive(Debug, Clone)]
pub struct JobTool {
    jobs: Jobs,
    sockets: Option<crate::sockets::Sockets>,
}

impl JobTool {
    fn find(&self, id: Option<u32>) -> Result<JobInfo, String> {
        let id = id.ok_or("This action needs the job's `id`.")?;
        self.jobs
            .list()
            .into_iter()
            .find(|job| job.id == id)
            .ok_or_else(|| format!("There is no job {id}; `list` shows the jobs."))
    }

    /// A finished, unsuccessful sandboxed job gets the same socket offer as a foreground command.
    /// A running job may print anything and carry on, and a stopped job was the operator's choice.
    async fn offer_socket(&self, job: &JobInfo, outcome: Outcome, context: &Context) -> Outcome {
        let failed = matches!(job.state, State::Exited(None))
            || matches!(job.state, State::Exited(Some(code)) if code != 0);
        let (true, Some(sockets)) = (failed, &self.sockets) else {
            return outcome;
        };
        crate::sockets::offer(sockets, outcome, &job.command, context).await
    }
}

impl Tool for JobTool {
    fn spec(&self) -> ToolSpec {
        ToolSpec {
            name: "job".to_owned(),
            description: "Check on background work: jobs started with `bash` and `background: \
                          true` or moved there with ctrl+b, monitors started with `monitor`, and \
                          subagents sent to the background. `list` shows each one, what it is, \
                          how much it printed and what it printed last; `output` shows the last \
                          `lines` of its output; `wait` waits up to `timeout` seconds for it to \
                          end, or ends early when the operator steers a message, then shows its \
                          output; `stop` stops it and what it started."
                .to_owned(),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "action": {"type": "string", "enum": ["list", "output", "wait", "stop"]},
                    "id": {"type": "integer", "minimum": 1, "description": "The job, for output, wait and stop."},
                    "lines": {"type": "integer", "minimum": 1, "maximum": MAX_LINES, "description": "Output lines to show (default 40)."},
                    "timeout": {"type": "integer", "minimum": 1, "maximum": MAX_WAIT, "description": "Seconds to wait (default 30)."}
                },
                "required": ["action"],
                "additionalProperties": false
            }),
        }
    }

    fn is_read_only(&self, input: &Value) -> bool {
        input.get("action").and_then(Value::as_str) != Some("stop")
    }

    fn access(&self, input: &Value, _context: &Context) -> Result<Access, String> {
        // It acts only on the agent's own jobs, which `bash` was allowed to start.
        parse::<Args>(self, input)?;
        Ok(Access::default())
    }

    fn summary(&self, input: &Value) -> String {
        let action = input.get("action").and_then(Value::as_str).unwrap_or("?");
        input
            .get("id")
            .and_then(Value::as_u64)
            .map_or_else(|| action.to_owned(), |id| format!("{action} job {id}"))
    }

    fn run<'a>(&'a self, input: Value, context: &'a Context) -> BoxFuture<'a, Outcome> {
        Box::pin(async move {
            let args: Args = match parse(self, &input) {
                Ok(args) => args,
                Err(message) => return Outcome::error(message),
            };
            let lines = args.lines.unwrap_or(DEFAULT_LINES).clamp(1, MAX_LINES);
            match args.action {
                Action::List => Outcome::ok(listing(&self.jobs.list())),
                Action::Output => match self.find(args.id) {
                    Ok(job) => {
                        let outcome = Outcome::ok(format!(
                            "Job {} {}.\n{}",
                            job.id,
                            describe(&job),
                            tail(&job, lines)
                        ));
                        self.offer_socket(&job, outcome, context).await
                    }
                    Err(message) => Outcome::error(message),
                },
                Action::Wait => {
                    let job = match self.find(args.id) {
                        Ok(job) => job,
                        Err(message) => return Outcome::error(message),
                    };
                    let limit = Duration::from_secs(args.timeout.unwrap_or(30).clamp(1, MAX_WAIT));
                    let mut changes = self.jobs.subscribe();
                    let mut steered = context.steered.subscribe();
                    let deadline = tokio::time::sleep(limit);
                    tokio::pin!(deadline);
                    loop {
                        let now = self.find(Some(job.id)).unwrap_or_else(|_| job.clone());
                        if now.state != State::Running {
                            let outcome = Outcome::ok(format!(
                                "Job {} {}.\n{}",
                                now.id,
                                describe(&now),
                                tail(&now, lines)
                            ));
                            return self.offer_socket(&now, outcome, context).await;
                        }
                        if context.has_steers() {
                            break;
                        }
                        tokio::select! {
                            update = changes.changed() => if update.is_err() { break },
                            update = steered.changed() => if update.is_err() { break },
                            () = &mut deadline => break,
                            () = context.cancel.cancelled() => break,
                        }
                    }
                    let now = self.find(Some(job.id)).unwrap_or(job);
                    let outcome = Outcome::ok(format!(
                        "Job {} is still {}.\n{}",
                        now.id,
                        describe(&now),
                        tail(&now, lines)
                    ));
                    self.offer_socket(&now, outcome, context).await
                }
                Action::Stop => {
                    let job = match self.find(args.id) {
                        Ok(job) => job,
                        Err(message) => return Outcome::error(message),
                    };
                    match self.jobs.stop(job.id) {
                        Ok(()) => Outcome::ok(format!(
                            "Stopped job {}. Its last output:\n{}",
                            job.id,
                            tail(&job, lines.min(10))
                        )),
                        Err(message) => Outcome::error(message),
                    }
                }
            }
        })
    }
}

#[cfg(test)]
mod lifetime_tests {
    use super::*;

    /// A shell that runs `script` with its output going to a fresh `out` file in `dir`.
    fn job_with(dir: &std::path::Path, script: &str) -> tokio::process::Child {
        let output = std::fs::File::create(dir.join("out")).expect("file");
        tokio::process::Command::new("sh")
            .arg("-c")
            .arg(script)
            .stdout(output)
            .stderr(std::process::Stdio::null())
            .process_group(0)
            .kill_on_drop(true)
            .spawn()
            .expect("started")
    }

    fn context() -> Context {
        let policy = prometheus_policy::Policy::new(
            prometheus_policy::Mode::WorkspaceWrite,
            &std::env::temp_dir(),
            true,
        )
        .expect("policy");
        Context::new(policy, std::env::temp_dir())
    }

    fn running_job(jobs: &Jobs, dir: &std::path::Path) -> u32 {
        let child = job_with(dir, "sleep 30");
        jobs.add("sleep 30", dir.join("out"), child, Inbox::default())
            .expect("a job")
    }

    #[tokio::test]
    async fn a_wait_ends_when_the_operator_steers_without_stopping_the_job() {
        let dir = tempfile::tempdir().expect("directory");
        let jobs = Jobs::default();
        let id = running_job(&jobs, dir.path());
        let tool = jobs.tool();
        let context = context();

        let outcome = tokio::time::timeout(Duration::from_secs(3), async {
            tokio::join!(
                tool.run(
                    json!({"action": "wait", "id": id, "timeout": 600}),
                    &context
                ),
                async {
                    tokio::time::sleep(Duration::from_millis(200)).await;
                    context.steer(1, Vec::new());
                }
            )
            .0
        })
        .await
        .expect("the steer ends the wait before its deadline");

        assert!(outcome.content.contains("is still"), "{outcome:?}");
        assert_eq!(jobs.list()[0].state, State::Running);
        jobs.stop(id).expect("running");
    }

    #[tokio::test]
    async fn a_wait_with_a_steer_already_queued_does_not_park() {
        let dir = tempfile::tempdir().expect("directory");
        let jobs = Jobs::default();
        let id = running_job(&jobs, dir.path());
        let tool = jobs.tool();
        let context = context();
        context.steer(1, Vec::new());

        let outcome = tokio::time::timeout(
            Duration::from_secs(1),
            tool.run(
                json!({"action": "wait", "id": id, "timeout": 600}),
                &context,
            ),
        )
        .await
        .expect("the queued steer is seen before waiting");

        assert!(outcome.content.contains("is still"), "{outcome:?}");
        assert_eq!(jobs.list()[0].state, State::Running);
        jobs.stop(id).expect("running");
    }

    #[tokio::test]
    async fn what_a_job_prints_is_counted_and_dated_as_it_comes() {
        let dir = tempfile::tempdir().expect("directory");
        let child = job_with(dir.path(), "echo one; echo two; sleep 3");
        let jobs = Jobs::default();
        let id = jobs
            .add("prints", dir.path().join("out"), child, Inbox::default())
            .expect("a job");

        // The supervisor looks once a second; both lines are there by then.
        tokio::time::sleep(Duration::from_millis(1500)).await;
        let job = jobs
            .list()
            .into_iter()
            .find(|job| job.id == id)
            .expect("job");
        assert_eq!(job.lines, 2, "{job:?}");
        assert_eq!(job.last_line.as_deref(), Some("two"));
        assert!(
            job.since_output.is_some(),
            "a running job dates its last line"
        );
        assert!(!job.waiting, "printing is not waiting at a prompt");

        jobs.stop(id).expect("running");
    }

    #[tokio::test]
    async fn a_job_that_outgrows_its_log_is_stopped() {
        let dir = tempfile::tempdir().expect("directory");
        let log = dir.path().join("out");
        let child = job_with(dir.path(), "sleep 5");
        let jobs = Jobs::default();
        let id = jobs
            .add("noisy", log.clone(), child, Inbox::default())
            .expect("a job");
        // Over the cap without writing the cap: the supervisor only needs the size.
        std::fs::OpenOptions::new()
            .write(true)
            .open(&log)
            .expect("open")
            .set_len(MAX_OUTPUT)
            .expect("grow to the cap");

        tokio::time::sleep(Duration::from_millis(1500)).await;
        assert_eq!(
            jobs.list()
                .into_iter()
                .find(|job| job.id == id)
                .map(|job| job.state),
            Some(State::Stopped),
            "a job that fills the disk is stopped"
        );
    }

    #[tokio::test]
    async fn a_job_left_by_an_ended_agent_reports_to_the_agent_that_started_it() {
        let dir = tempfile::tempdir().expect("directory");
        let child = job_with(dir.path(), "sleep 0.3; echo done");
        let jobs = Jobs::default();
        let (subagent, parent) = (Inbox::default(), Inbox::default());
        let id = jobs
            .add("later", dir.path().join("out"), child, subagent.clone())
            .expect("a job");
        // The subagent ends with the job still running.
        Background::release(&jobs, &subagent, &parent);

        let told = tokio::time::timeout(Duration::from_secs(8), async {
            loop {
                let notes = parent.collect();
                if !notes.is_empty() {
                    break notes;
                }
                tokio::time::sleep(Duration::from_millis(50)).await;
            }
        })
        .await
        .expect("the job's end reached the parent");
        assert!(
            told[0]
                .report
                .text
                .contains(&format!("Background job {id}")),
            "{told:?}"
        );
        assert!(
            subagent.collect().is_empty(),
            "nothing is said to the dead inbox"
        );
    }

    #[tokio::test]
    async fn a_monitor_gets_one_note_at_a_time_and_not_one_per_line() {
        let dir = tempfile::tempdir().expect("directory");
        let child = job_with(
            dir.path(),
            "for n in 1 2 3 4 5; do echo $n; sleep 0.2; done; sleep 4",
        );
        let jobs = Jobs::default();
        let inbox = Inbox::default();
        let id = jobs
            .add("watch", dir.path().join("out"), child, inbox.clone())
            .expect("a job");
        jobs.watch(id, "a counter".to_owned(), Duration::from_secs(30));

        let notes = tokio::time::timeout(Duration::from_secs(8), async {
            let mut notes = Vec::new();
            loop {
                notes.extend(inbox.collect());
                if notes
                    .iter()
                    .any(|note| note.report.text.lines().any(|line| line == "5"))
                {
                    break notes;
                }
                tokio::time::sleep(Duration::from_millis(50)).await;
            }
        })
        .await
        .expect("the monitor's newest line reached the agent");
        assert!(!notes.is_empty(), "the monitor's output reached the agent");
        assert!(
            notes.len() <= 2,
            "one note per couple of seconds, not one per line: {notes:?}"
        );
        assert!(notes.iter().all(|note| note.source == "monitor"));
        assert!(notes[0].report.text.contains("a counter"), "{notes:?}");
        // No line is said twice, and the newest is said.
        let said: Vec<&str> = notes
            .iter()
            .flat_map(|note| note.report.text.lines().skip(1))
            .filter(|line| !line.starts_with('['))
            .collect();
        assert_eq!(said, ["1", "2", "3", "4", "5"], "{notes:?}");

        jobs.stop(id).expect("running");
    }

    #[tokio::test]
    async fn a_monitor_that_prints_too_much_is_stopped_and_told_so() {
        let dir = tempfile::tempdir().expect("directory");
        let child = job_with(dir.path(), "seq 1 600; sleep 4");
        let jobs = Jobs::default();
        let inbox = Inbox::default();
        let id = jobs
            .add("noisy", dir.path().join("out"), child, inbox.clone())
            .expect("a job");
        jobs.watch(id, "everything".to_owned(), Duration::from_secs(30));

        tokio::time::sleep(Duration::from_millis(2500)).await;
        assert_eq!(
            jobs.list()
                .into_iter()
                .find(|job| job.id == id)
                .map(|job| job.state),
            Some(State::Stopped),
            "too much to watch"
        );
        let last = inbox.collect().pop().expect("a note");
        assert!(
            last.report.text.contains("grep --line-buffered"),
            "{:?}",
            last.report.text
        );
    }

    #[tokio::test]
    async fn a_read_only_subagent_is_a_job_that_cannot_write() {
        let jobs = Jobs::default();
        let writes = jobs.track(
            "subagent: survey",
            PathBuf::from("out"),
            CancellationToken::new(),
            true,
        );
        let reads = jobs.track(
            "subagent: look",
            PathBuf::from("out2"),
            CancellationToken::new(),
            false,
        );

        let list = jobs.list();
        assert!(
            list.iter()
                .find(|job| job.id == writes)
                .expect("a job")
                .writes
        );
        assert!(
            !list
                .iter()
                .find(|job| job.id == reads)
                .expect("a job")
                .writes,
            "plan mode may leave this one running"
        );
        assert!(list.iter().all(|job| job.kind == Kind::Subagent));
    }

    #[tokio::test]
    async fn dropping_the_jobs_stops_what_a_still_waited_for_job_started() {
        let dir = tempfile::tempdir().expect("directory");
        let marker = dir.path().join("survived");
        let child = tokio::process::Command::new("sh")
            .arg("-c")
            .arg(format!("(sleep 2; touch {}) & wait", marker.display()))
            .process_group(0)
            .kill_on_drop(true)
            .spawn()
            .expect("started");
        let jobs = Jobs::default();
        jobs.add("sleeper", dir.path().join("out"), child, Inbox::default())
            .expect("a job");

        // The session ends: its jobs go. The task that waits for the child must not keep them.
        drop(jobs);

        tokio::time::sleep(Duration::from_millis(2600)).await;
        assert!(!marker.exists(), "the job's own child outlived the session");
    }

    /// A shell that starts `sleep` in the background and exits at once, as `server &` does.
    fn leaves_a_sleeper() -> tokio::process::Child {
        tokio::process::Command::new("sh")
            .arg("-c")
            .arg("sleep 30 & echo started")
            .process_group(0)
            .kill_on_drop(true)
            .spawn()
            .expect("started")
    }

    #[tokio::test]
    async fn a_job_whose_shell_exited_but_left_a_child_running_is_still_running_and_can_be_stopped()
    {
        let dir = tempfile::tempdir().expect("directory");
        let child = leaves_a_sleeper();
        let group = Pid::from_raw(i32::try_from(child.id().expect("a pid")).expect("small"))
            .expect("a pid");
        let jobs = Jobs::default();
        let id = jobs
            .add("server &", dir.path().join("out"), child, Inbox::default())
            .expect("a job");

        // The shell is long gone, the sleeper is not.
        tokio::time::sleep(Duration::from_millis(1200)).await;
        assert_eq!(
            jobs.list()[0].state,
            State::Running,
            "marked exited with a child alive"
        );
        rustix::process::test_kill_process_group(group).expect("the child is still there");

        jobs.stop(id).expect("a running job can be stopped");
        tokio::time::sleep(Duration::from_millis(500)).await;
        assert!(
            rustix::process::test_kill_process_group(group).is_err(),
            "the child was left running"
        );
    }

    #[tokio::test]
    async fn dropping_the_jobs_kills_what_an_exited_shell_left_behind() {
        let dir = tempfile::tempdir().expect("directory");
        let child = leaves_a_sleeper();
        let group = Pid::from_raw(i32::try_from(child.id().expect("a pid")).expect("small"))
            .expect("a pid");
        let jobs = Jobs::default();
        jobs.add("server &", dir.path().join("out"), child, Inbox::default())
            .expect("a job");
        tokio::time::sleep(Duration::from_millis(800)).await;
        rustix::process::test_kill_process_group(group).expect("the child is still there");

        drop(jobs);

        tokio::time::sleep(Duration::from_millis(300)).await;
        assert!(rustix::process::test_kill_process_group(group).is_err());
    }

    #[tokio::test]
    async fn a_job_that_left_nothing_behind_becomes_exited_at_once() {
        let dir = tempfile::tempdir().expect("directory");
        let child = tokio::process::Command::new("sh")
            .arg("-c")
            .arg("true")
            .process_group(0)
            .spawn()
            .expect("started");
        let jobs = Jobs::default();
        jobs.add("true", dir.path().join("out"), child, Inbox::default())
            .expect("a job");

        tokio::time::sleep(Duration::from_millis(400)).await;

        assert_eq!(jobs.list()[0].state, State::Exited(Some(0)));
    }
}

#[cfg(test)]
mod socket_tests {
    use std::os::unix::net::UnixListener;
    use std::sync::Arc;

    use futures_util::future::BoxFuture;
    use prometheus_agent::{Approval, Approver, Asker, Verdict};

    use super::*;

    struct Allow;

    impl Approver for Allow {
        fn approve<'a>(&'a self, approval: &'a Approval) -> BoxFuture<'a, Verdict> {
            assert!(approval.needs_a_person());
            Box::pin(async { Verdict::Allow })
        }
    }

    fn context() -> Context {
        let policy = prometheus_policy::Policy::new(
            prometheus_policy::Mode::WorkspaceWrite,
            &std::env::temp_dir(),
            true,
        )
        .expect("policy");
        let mut context = Context::new(policy, std::env::temp_dir());
        context.asker = Asker::new(Arc::new(Allow));
        context
    }

    #[tokio::test]
    async fn only_an_unsuccessful_finished_job_offers_its_refused_socket() {
        let dir = tempfile::tempdir().expect("directory");
        let socket = dir.path().join("service.sock");
        let _listener = UnixListener::bind(&socket).expect("listen");
        let log = dir.path().join("job.log");
        std::fs::write(
            &log,
            format!(
                "error: cannot connect to socket at '{}': Permission denied\n",
                socket.display()
            ),
        )
        .expect("log");
        let jobs = Jobs::default();
        let sockets = crate::sockets::Sockets::default();
        let tool = jobs.tool_with_sockets(Some(sockets.clone()));
        let context = context();
        let output = |id| json!({"action": "output", "id": id});

        let running = jobs.push("nix-shell", log.clone(), Kind::Command, None, None, None);
        let outcome = tool.run(output(running), &context).await;
        assert!(!outcome.content.contains("Run the command again"));
        assert_eq!(sockets.list(), Vec::<PathBuf>::new());

        let succeeded = jobs.push("nix-shell", log.clone(), Kind::Command, None, None, None);
        jobs.finish(succeeded, Some(0));
        let outcome = tool.run(output(succeeded), &context).await;
        assert!(!outcome.content.contains("Run the command again"));
        assert_eq!(sockets.list(), Vec::<PathBuf>::new());

        let failed = jobs.push("nix-shell", log, Kind::Command, None, None, None);
        jobs.finish(failed, Some(1));
        let outcome = tool.run(output(failed), &context).await;
        assert!(
            outcome.content.contains("Run the command again"),
            "{outcome:?}"
        );
        assert_eq!(sockets.list(), [socket.canonicalize().expect("path")]);
    }
}
