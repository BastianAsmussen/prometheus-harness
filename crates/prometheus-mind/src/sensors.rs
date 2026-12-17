//! Sensors: watch the processes the agent runs, from `/proc`, and alert the user.
//!
//! Only the harness's own process tree is read. Alerts go to the user (the activity panel), not
//! the model: it is waiting for the command anyway, and the shell reports how it ended.

use std::collections::{HashMap, HashSet};
use std::sync::Weak;
use std::time::Duration;

use crate::{Report, Shared};

/// How often the process tree is read.
const PERIOD: Duration = Duration::from_secs(2);
/// Resident memory, in bytes, above which a process is reported.
const MEMORY_ALERT: u64 = 2 << 30;
/// How long a process may run before it is reported.
const AGE_ALERT: Duration = Duration::from_mins(10);
/// Free memory, as a share of the total in percent, below which the system is reported.
const LOW_MEMORY_PERCENT: u64 = 5;

/// A process in the harness's tree.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Process {
    /// Its id.
    pub pid: u32,
    /// Its parent's id.
    pub parent: u32,
    /// Its command line, or its name when the command line is unreadable.
    pub command: String,
    /// Resident memory, in bytes.
    pub memory: u64,
    /// CPU time used.
    pub cpu: Duration,
    /// How long it has run.
    pub age: Duration,
    /// Whether it is the harness's own, such as a language server it started.
    pub internal: bool,
}

/// The processes below `root`, read from `/proc`. Empty where `/proc` is unavailable.
#[must_use]
pub fn descendants(root: u32) -> Vec<Process> {
    let Ok(entries) = std::fs::read_dir("/proc") else {
        return Vec::new();
    };
    let ticks = rustix::param::clock_ticks_per_second();
    let page = u64::try_from(rustix::param::page_size()).unwrap_or(4096);
    let uptime = std::fs::read_to_string("/proc/uptime")
        .ok()
        .and_then(|text| text.split_whitespace().next()?.parse::<f64>().ok())
        .map_or(Duration::ZERO, Duration::from_secs_f64);
    let all: Vec<Process> = entries
        .filter_map(Result::ok)
        .filter_map(|entry| entry.file_name().to_str()?.parse::<u32>().ok())
        .filter_map(|pid| read(pid, ticks, page, uptime))
        .collect();
    let mut children: HashMap<u32, Vec<usize>> = HashMap::new();
    for (index, process) in all.iter().enumerate() {
        children.entry(process.parent).or_default().push(index);
    }
    let mut found = Vec::new();
    let mut queue = vec![root];
    let mut visited = HashSet::new();
    while let Some(pid) = queue.pop() {
        if !visited.insert(pid) {
            continue;
        }
        for &index in children.get(&pid).map_or(&[][..], Vec::as_slice) {
            queue.push(all[index].pid);
            found.push(all[index].clone());
        }
    }
    found.sort_by_key(|process| process.pid);
    found
}

fn read(pid: u32, ticks: u64, page: u64, uptime: Duration) -> Option<Process> {
    let record = std::fs::read_to_string(format!("/proc/{pid}/stat")).ok()?;
    // The name is in parentheses and may contain spaces; the fields follow the last `)`.
    let (head, rest) = record.rsplit_once(')')?;
    let name = head.split_once('(')?.1;
    let fields: Vec<&str> = rest.split_whitespace().collect();
    // Field 4 of the record is the parent; 14 and 15 user and system time; 22 the start.
    let parent = fields.get(1)?.parse().ok()?;
    let user: u64 = fields.get(11)?.parse().ok()?;
    let system: u64 = fields.get(12)?.parse().ok()?;
    let started: u64 = fields.get(19)?.parse().ok()?;
    let ticks = ticks.max(1);
    let cpu = Duration::from_millis((user + system) * 1000 / ticks);
    let age = uptime.saturating_sub(Duration::from_millis(started * 1000 / ticks));
    let memory = std::fs::read_to_string(format!("/proc/{pid}/statm"))
        .ok()
        .and_then(|statm| statm.split_whitespace().nth(1)?.parse::<u64>().ok())
        .map_or(0, |pages| pages * page);
    let command = std::fs::read(format!("/proc/{pid}/cmdline"))
        .ok()
        .map(|bytes| {
            String::from_utf8_lossy(&bytes)
                .split('\0')
                .filter(|part| !part.is_empty())
                .collect::<Vec<_>>()
                .join(" ")
        })
        .filter(|command| !command.is_empty())
        .unwrap_or_else(|| name.to_owned());
    Some(Process {
        pid,
        parent,
        command,
        memory,
        cpu,
        age,
        internal: marked(pid),
    })
}

/// Whether `pid` carries the harness's own mark in its environment.
fn marked(pid: u32) -> bool {
    let mark = format!("{INTERNAL}=1");
    std::fs::read(format!("/proc/{pid}/environ")).is_ok_and(|bytes| {
        bytes
            .split(|byte| *byte == 0)
            .any(|entry| entry == mark.as_bytes())
    })
}

/// Free and total memory, in bytes, from `/proc/meminfo`.
fn memory_info() -> Option<(u64, u64)> {
    let text = std::fs::read_to_string("/proc/meminfo").ok()?;
    let field = |name: &str| -> Option<u64> {
        let line = text.lines().find(|line| line.starts_with(name))?;
        let kilobytes: u64 = line.split_whitespace().nth(1)?.parse().ok()?;
        Some(kilobytes * 1024)
    };
    Some((field("MemAvailable:")?, field("MemTotal:")?))
}

/// What has been reported, so each alert comes once.
#[derive(Default)]
struct Alerts {
    memory: HashSet<u32>,
    age: HashSet<u32>,
    low_memory: bool,
}

/// The variable that marks a process as the harness's own, such as a language server it
/// started: those are not the agent's work, and a long-running one is expected.
const INTERNAL: &str = "PROMETHEUS_INTERNAL";

/// The pids that are not the agent's work, and everything they started.
///
/// A language server runs `cargo check`, and neither is worth a report. A browser opener
/// (`xdg-open`, `open`, `wslview`) is how sign-in opens a URL. It often stays running after the
/// browser does, and so does the browser it started. That is not a job to stop.
fn quiet_pids(processes: &[Process]) -> HashSet<u32> {
    let mut quiet: HashSet<u32> = processes
        .iter()
        .filter(|process| process.internal || browser_opener(&process.command))
        .map(|process| process.pid)
        .collect();
    // The list is flat and sorted by pid, not by tree, so this walks until nothing new is found.
    loop {
        let before = quiet.len();
        for process in processes {
            if !quiet.contains(&process.pid) && quiet.contains(&process.parent) {
                quiet.insert(process.pid);
            }
        }
        if quiet.len() == before {
            return quiet;
        }
    }
}

/// Whether `command` is a browser opener, or a shell script whose path is one.
///
/// `open` matches only the program itself. It is a common word, and a later argument of that
/// name is still the agent's work.
fn browser_opener(command: &str) -> bool {
    let mut parts = command.split_whitespace();
    let Some(program) = parts.next() else {
        return false;
    };
    if is_opener(program, true) {
        return true;
    }
    parts.any(|part| is_opener(part, false))
}

fn is_opener(part: &str, allow_open: bool) -> bool {
    let name = part.rsplit(['/', '\\']).next().unwrap_or(part);
    matches!(name, "xdg-open" | "wslview") || (allow_open && name == "open")
}

impl Alerts {
    fn check(&mut self, processes: &[Process], memory: Option<(u64, u64)>) -> Vec<String> {
        let mut alerts = Vec::new();
        // A language server indexes for as long as it likes, and so does what it starts, such
        // as `cargo check`. A browser opener is fire-and-forget: the whole subtree is quiet.
        let quiet = quiet_pids(processes);
        for process in processes
            .iter()
            .filter(|process| !quiet.contains(&process.pid))
        {
            if process.memory >= MEMORY_ALERT && self.memory.insert(process.pid) {
                alerts.push(format!(
                    "`{}` (pid {}) uses {} of memory",
                    short(&process.command),
                    process.pid,
                    gigabytes(process.memory)
                ));
            }
            if process.age >= AGE_ALERT && self.age.insert(process.pid) {
                alerts.push(format!(
                    "`{}` (pid {}) has run for {} minutes",
                    short(&process.command),
                    process.pid,
                    process.age.as_secs() / 60
                ));
            }
        }
        let live: HashSet<u32> = processes.iter().map(|process| process.pid).collect();
        self.memory.retain(|pid| live.contains(pid));
        self.age.retain(|pid| live.contains(pid));
        if let Some((free, total)) = memory {
            let low = total > 0 && free * 100 < total * LOW_MEMORY_PERCENT;
            if low && !self.low_memory {
                alerts.push(format!(
                    "the system is low on memory: {} free of {}",
                    gigabytes(free),
                    gigabytes(total)
                ));
            }
            self.low_memory = low;
        }
        alerts
    }
}

/// Watches the tree until the mind is gone.
pub fn spawn(shared: Weak<Shared>) {
    tokio::spawn(async move {
        let root = std::process::id();
        let mut alerts = Alerts::default();
        loop {
            tokio::time::sleep(PERIOD).await;
            let Some(shared) = shared.upgrade() else {
                return;
            };
            if shared.reports.is_closed() {
                return;
            }
            let (processes, memory) =
                tokio::task::spawn_blocking(move || (descendants(root), memory_info()))
                    .await
                    .unwrap_or_default();
            for alert in alerts.check(&processes, memory) {
                shared.report(Report::Alert(alert));
            }
        }
    });
}

fn short(command: &str) -> String {
    match command.char_indices().nth(60) {
        Some((cut, _)) => format!("{}…", &command[..cut]),
        None => command.to_owned(),
    }
}

fn gigabytes(bytes: u64) -> String {
    let tenths = bytes * 10 / (1 << 30);
    format!("{}.{} GB", tenths / 10, tenths % 10)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_child_process_is_found_with_its_command() {
        let mut child = std::process::Command::new("sleep")
            .arg("5")
            .spawn()
            .expect("sleep");
        let found = descendants(std::process::id());
        child.kill().ok();
        child.wait().ok();
        let sleep = found
            .iter()
            .find(|process| process.pid == child.id())
            .expect("the child is listed");
        assert_eq!(sleep.command, "sleep 5");
        assert_eq!(sleep.parent, std::process::id());
        assert!(sleep.memory > 0);
    }

    fn process(pid: u32, parent: u32, internal: bool) -> Process {
        Process {
            pid,
            parent,
            command: format!("process {pid}"),
            memory: 3 << 30,
            cpu: Duration::ZERO,
            age: Duration::from_mins(11),
            internal,
        }
    }

    #[test]
    fn each_alert_comes_once() {
        let mut alerts = Alerts::default();
        let big = process(7, 1, false);
        let first = alerts.check(std::slice::from_ref(&big), Some((1 << 30, 64 << 30)));
        assert_eq!(first.len(), 3, "{first:?}");
        assert!(first[0].contains("3.0 GB"), "{first:?}");
        assert_eq!(
            alerts.check(&[big], Some((1 << 30, 64 << 30))),
            Vec::<String>::new()
        );
    }

    #[test]
    fn the_harness_own_servers_and_what_they_start_are_not_reported() {
        let mut alerts = Alerts::default();
        let server = process(20, 1, true);
        let check = process(21, 20, false);
        let deeper = process(22, 21, false);
        let agent = process(30, 1, false);
        let reported = alerts.check(&[server, check, deeper, agent], Some((1 << 30, 64 << 30)));
        assert!(
            reported
                .iter()
                .all(|alert| alert.contains("process 30") || alert.contains("low on memory")),
            "only the agent's own work is worth a word\n{reported:?}"
        );
    }

    fn named(pid: u32, parent: u32, command: &str) -> Process {
        let mut process = process(pid, parent, false);
        process.command = command.to_owned();
        process
    }

    #[test]
    fn a_browser_opener_and_what_it_starts_are_not_reported() {
        let mut alerts = Alerts::default();
        let opener = named(40, 1, "xdg-open https://example.test/login");
        let browser = named(41, 40, "/usr/bin/firefox --new-window");
        let script = named(
            42,
            1,
            "/bin/sh /usr/bin/xdg-open https://example.test/login",
        );
        let portal = named(43, 42, "gio open https://example.test/login");
        let wsl = named(44, 1, "wslview https://example.test/login");
        let mac = named(45, 1, "/usr/bin/open https://example.test/login");
        let editor = named(46, 1, "vim src/open.rs");
        let reported = alerts.check(
            &[opener, browser, script, portal, wsl, mac, editor],
            Some((32 << 30, 64 << 30)),
        );
        assert!(
            reported
                .iter()
                .all(|alert| alert.contains("vim src/open.rs")),
            "only a real command is worth a word\n{reported:?}"
        );
        assert_eq!(reported.len(), 2, "{reported:?}");
    }
}
