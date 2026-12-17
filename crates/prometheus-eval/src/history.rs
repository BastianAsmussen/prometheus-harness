//! Every benchmark saved, in the order they were made.
//!
//! `grades.json` keeps one grade per model (see [`crate::grades`]) because that is all a session
//! needs; this file keeps the rest. `<state>/bench-history.jsonl` takes one [`Record`] a line,
//! appended and never rewritten, with what a later benchmark needs to be compared against: the
//! score and its interval ([`crate::noise`]), each task's, the tokens and the cost. [`list`] reads
//! them back and [`compare`] sets two side by side.
//!
//! Two benchmarks can be compared when they measured the same thing: the same suite, at the same
//! version, with the same tasks (a filtered run is not the whole suite), in the same arm (the
//! tips on or off). A change is called *significant* when 95% of paired draws from the two
//! benchmarks' posteriors agree on its direction (see [`crate::noise::chance_of_a_fall`]) and both
//! were measured on at least [`MIN_RUNS_FOR_SIGNIFICANCE`] runs per task; below that the table
//! still shows the change and says what it would take to believe it. The two 90% intervals are
//! shown but not compared: with a handful of runs they overlap even a grade apart.
//!
//! A record also keeps each skill's score and how far past `par` the passing runs went, and a
//! comparison shows their change with what a pass cost (dollars and tokens): none of it part of
//! the score, and only [`cost_growth`] can act on it.

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::io::Write as _;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::noise::{self, CONFIDENCE, Interval, MIN_RUNS_FOR_SIGNIFICANCE, Sample};

/// One task in a [`Record`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TaskRecord {
    /// The task's directory name.
    pub name: String,
    /// Runs that passed.
    pub passed: u32,
    /// Runs made.
    pub runs: u32,
    /// The task's score, 0 to 1.
    pub score: f64,
    /// The interval around the task's score.
    pub interval: Interval,
    /// How much the task counted in the suite's score. Missing (0) in a record from before this
    /// was kept: nothing can be said about such a record, so nothing against it is significant.
    #[serde(default)]
    pub weight: u32,
    /// The mean quality of the passing runs, kept so a record can be read without its runs;
    /// `None` when none passed.
    #[serde(default)]
    pub quality: Option<f64>,
    /// The mean share of the task's `[[criteria]]` its runs met (0 to 1); `None` for a task
    /// without criteria and for a record from before they were kept. Reported, never scored.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub criteria: Option<f64>,
}

impl TaskRecord {
    /// What the runs say, to draw the score again.
    const fn sample(&self) -> Sample {
        Sample {
            weight: self.weight,
            passed: self.passed,
            runs: self.runs,
            quality: self.quality,
        }
    }
}

/// One benchmark.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Record {
    /// The model, as `provider/id`.
    pub model: String,
    /// The suite's name.
    pub suite: String,
    /// The suite's version when it was measured.
    pub suite_version: u32,
    /// `base` (no tips), `tips`, or the name `--arm` gave a policy experiment.
    #[serde(default = "default_arm")]
    pub arm: String,
    /// The extra agent arguments every run got after `--`, exactly as given: the policy flags an
    /// arm experiments with. Missing in a record from before this was kept, which means none.
    #[serde(default)]
    pub agent_args: Vec<String>,
    /// The runs every task was asked for (`--runs`), which is what two benchmarks must share to
    /// compare by default. A task whose runs disagreed may have more (`--max-runs`: see
    /// [`TaskRecord::runs`]), and none has fewer. Read from the tasks when a rescore cannot say,
    /// as the fewest any task had.
    pub runs: u32,
    /// The weighted score, 0 to 1.
    pub score: f64,
    /// The interval around the score.
    pub interval: Interval,
    /// The grade the score earns.
    pub grade: String,
    /// Each task.
    pub tasks: Vec<TaskRecord>,
    /// Every token the runs moved.
    pub tokens: u64,
    /// What they cost in dollars, when the model's price is known.
    pub cost_usd: Option<f64>,
    /// What each passing run cost: all the runs' cost divided by the runs that passed, when the
    /// model's price is known and something passed. `None` otherwise.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cost_per_success_usd: Option<f64>,
    /// The runs' wall time added together.
    pub seconds: f64,
    /// When it was measured, in milliseconds since the epoch.
    pub at_ms: u64,
    /// Each skill tag's score: the weighted mean of the scores of the tasks that carry it (a task
    /// with several tags counts in each). Empty in a record from before they were kept. Reported
    /// and compared, never part of the score.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub skills: BTreeMap<String, f64>,
    /// How far past `par` the passing runs went: the mean over them, for the tasks that have a
    /// `par`, of `max(calls - par, 0) / par`. `None` without a task that has one, and in a record
    /// from before it was kept. Reported, never part of the score.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub calls_over_par: Option<f64>,
}

impl Record {
    /// The runs that passed, over every task.
    #[must_use]
    pub fn passes(&self) -> u32 {
        self.tasks.iter().map(|task| task.passed).sum()
    }

    /// What one passing run moved: every token of every run (the failed ones too) over the passes,
    /// `None` when nothing passed. The cost axis when no price is known.
    #[must_use]
    pub fn tokens_per_pass(&self) -> Option<f64> {
        let passes = self.passes();
        #[expect(
            clippy::cast_precision_loss,
            reason = "token counts are far below 2^52"
        )]
        (passes > 0).then(|| self.tokens as f64 / f64::from(passes))
    }
}

/// The arm of a record written before arms were named beyond `base` and `tips`.
fn default_arm() -> String {
    "base".to_owned()
}

/// Where the history is kept, under the state directory of this harness:
/// `$XDG_STATE_HOME/prometheus/bench-history.jsonl`, or
/// `~/.local/state/prometheus/bench-history.jsonl`.
#[must_use]
pub fn default_path() -> PathBuf {
    state_dir().join("bench-history.jsonl")
}

/// The history file under `state_dir`.
#[must_use]
pub fn path_in(state_dir: &Path) -> PathBuf {
    state_dir.join("bench-history.jsonl")
}

/// The state directory this harness keeps its files under: `$XDG_STATE_HOME/prometheus`, or
/// `~/.local/state/prometheus`.
fn state_dir() -> PathBuf {
    std::env::var_os("XDG_STATE_HOME")
        .filter(|value| Path::new(value).is_absolute())
        .map(PathBuf::from)
        .or_else(|| {
            std::env::var_os("HOME")
                .filter(|home| Path::new(home).is_absolute())
                .map(|home| PathBuf::from(home).join(".local/state"))
        })
        .unwrap_or_else(std::env::temp_dir)
        .join("prometheus")
}

/// A Unix time in seconds as `YYYY-MM-DD HH:MM` UTC.
fn utc(seconds: u64) -> String {
    let days = i64::try_from(seconds / 86_400).unwrap_or(0);
    let (year, month, day) = civil_from_days(days);
    let minutes = seconds % 86_400 / 60;
    format!(
        "{year:04}-{month:02}-{day:02} {:02}:{:02}",
        minutes / 60,
        minutes % 60
    )
}

/// Converts days since 1970-01-01 to a proleptic Gregorian date (Howard Hinnant's algorithm).
const fn civil_from_days(days: i64) -> (i64, i64, i64) {
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = yoe + era * 400 + if month <= 2 { 1 } else { 0 };
    (year, month, day)
}

/// Appends `record` to `file`.
///
/// # Errors
///
/// Returns a message when the file cannot be written.
pub fn append_to(file: &Path, record: &Record) -> Result<(), String> {
    let failed =
        |error: &dyn std::fmt::Display| format!("cannot write {}: {error}", file.display());
    if let Some(parent) = file.parent() {
        std::fs::create_dir_all(parent).map_err(|error| failed(&error))?;
    }
    let line = serde_json::to_string(record).map_err(|error| failed(&error))?;
    let mut handle = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(file)
        .map_err(|error| failed(&error))?;
    // One write, so two benchmarks finishing together never interleave half a line each.
    handle
        .write_all(format!("{line}\n").as_bytes())
        .map_err(|error| failed(&error))
}

/// Every record in `file`, oldest first. A missing file is no history, and a line that is not a
/// record (an older format, a torn write) is skipped, not fatal.
#[must_use]
pub fn load_from(file: &Path) -> Vec<Record> {
    std::fs::read_to_string(file)
        .map(|text| {
            text.lines()
                .filter_map(|line| serde_json::from_str(line).ok())
                .collect()
        })
        .unwrap_or_default()
}

/// The names of `record`'s tasks, sorted.
fn task_names(record: &Record) -> Vec<&str> {
    let mut names: Vec<&str> = record.tasks.iter().map(|task| task.name.as_str()).collect();
    names.sort_unstable();
    names
}

/// Whether `new` measured what `old` did, or why not.
///
/// # Errors
///
/// Returns what differs: the suite, its version, the arm or the tasks.
pub fn comparable(old: &Record, new: &Record) -> Result<(), String> {
    if old.suite != new.suite {
        return Err(format!("different suites: {} and {}", old.suite, new.suite));
    }
    if old.suite_version != new.suite_version {
        return Err(format!(
            "suite version {} and {} score differently",
            old.suite_version, new.suite_version
        ));
    }
    if old.arm != new.arm {
        return Err(format!("`{}` and `{}` arms", old.arm, new.arm));
    }
    if old.agent_args != new.agent_args {
        return Err(format!(
            "different agent arguments: `{}` and `{}`",
            old.agent_args.join(" "),
            new.agent_args.join(" ")
        ));
    }
    if task_names(old) != task_names(new) {
        return Err("different tasks (was one run with --filter?)".to_owned());
    }
    Ok(())
}

/// The latest of the `earlier` records that `new` can be compared with by default: the same model
/// and the same number of runs as well as the same measurement.
#[must_use]
pub fn previous(earlier: &[Record], new: &Record) -> Option<usize> {
    earlier.iter().rposition(|old| {
        old.model == new.model && old.runs == new.runs && comparable(old, new).is_ok()
    })
}

/// A score in two benchmarks.
#[derive(Debug, Clone, PartialEq)]
pub struct Delta {
    /// What was scored: a task's name, or `suite`.
    pub name: String,
    /// The earlier score.
    pub old: f64,
    /// The later score.
    pub new: f64,
    /// The share of paired draws in which the later score was below the earlier; `None` when
    /// there were too few runs, or the records say too little, to tell.
    pub chance_of_a_fall: Option<f64>,
}

impl Delta {
    /// Whether the change is more than noise: nearly every paired draw agrees on its direction,
    /// and there is a direction to agree on.
    #[must_use]
    pub fn significant(&self) -> bool {
        let change = self.change();
        self.chance_of_a_fall.is_some_and(|chance| {
            if change > 0.0 {
                chance <= 1.0 - CONFIDENCE
            } else if change < 0.0 {
                chance >= CONFIDENCE
            } else {
                false
            }
        })
    }

    /// Whether the score fell by more than noise.
    #[must_use]
    pub fn fell(&self) -> bool {
        self.chance_of_a_fall
            .is_some_and(|chance| chance >= CONFIDENCE)
    }

    /// How far the score moved.
    #[must_use]
    pub fn change(&self) -> f64 {
        self.new - self.old
    }
}

/// What an effort measure is counted in, which decides how its change reads.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Unit {
    /// Dollars: the change is a percentage.
    Dollars,
    /// Tokens: the change is a percentage.
    Tokens,
    /// A plain ratio (calls over par): the change is a difference, since it may start at 0.
    Ratio,
}

/// A measure of what a pass costs, in two benchmarks: reported beside the score and never part
/// of it.
#[derive(Debug, Clone, PartialEq)]
pub struct Effort {
    /// What it measures.
    pub name: &'static str,
    /// What it is counted in.
    pub unit: Unit,
    /// The earlier benchmark's value, when it had one.
    pub old: Option<f64>,
    /// The later benchmark's value, when it had one.
    pub new: Option<f64>,
}

impl Effort {
    /// How much it grew, in percent of the earlier value; `None` when either is missing or the
    /// earlier one is zero.
    #[must_use]
    pub fn growth_percent(&self) -> Option<f64> {
        let (old, new) = (self.old?, self.new?);
        (old > 0.0).then(|| (new - old) / old * 100.0)
    }

    fn show(&self, value: Option<f64>) -> String {
        value.map_or_else(
            || "-".to_owned(),
            |value| match self.unit {
                Unit::Dollars => format!("${value:.2}"),
                Unit::Tokens => format!("{:.1}k", value / 1000.0),
                Unit::Ratio => format!("{value:.2}"),
            },
        )
    }

    fn change(&self) -> String {
        match (self.unit, self.old, self.new) {
            (Unit::Ratio, Some(old), Some(new)) => format!("{:+.2}", new - old),
            _ => self
                .growth_percent()
                .map_or_else(|| "-".to_owned(), |percent| format!("{percent:+.0}%")),
        }
    }
}

/// Two benchmarks side by side.
#[derive(Debug, Clone, PartialEq)]
pub struct Comparison {
    /// The suite's score.
    pub suite: Delta,
    /// Each task's, in the later record's order.
    pub tasks: Vec<Delta>,
    /// Each skill tag both records have a score for, sorted by tag. Never significant: a tag is
    /// a mean of a few tasks, so these are for reading, not for a gate.
    pub skills: Vec<Delta>,
    /// What a pass cost in each: cost, tokens, calls over par. Only the measures at least one of
    /// the two has.
    pub efforts: Vec<Effort>,
    /// Whether both had the runs per task for a difference to count.
    pub enough_runs: bool,
}

impl Comparison {
    /// Whether the suite's score fell by more than noise.
    #[must_use]
    pub fn regressed(&self) -> bool {
        self.suite.fell()
    }

    /// The table, with a word on whether to believe it.
    #[must_use]
    pub fn table(&self) -> String {
        let mut text = format!("{:<24} {:>6} {:>6} {:>7}", "task", "was", "now", "change");
        for delta in self.tasks.iter().chain(std::iter::once(&self.suite)) {
            let _ = write!(
                text,
                "\n{:<24} {:>6.2} {:>6.2} {:>+7.2}{}",
                delta.name,
                delta.old,
                delta.new,
                delta.change(),
                if delta.significant() { "  *" } else { "" }
            );
        }
        text.push_str(if self.enough_runs {
            "\n* more than noise: at least 95% of draws from the two benchmarks agree on the direction"
        } else {
            "\nwith fewer than 4 runs per task nothing is called significant: use --runs 4 or more"
        });
        if !self.skills.is_empty() {
            let _ = write!(
                text,
                "\n\n{:<24} {:>6} {:>6} {:>7}",
                "skill", "was", "now", "change"
            );
            for delta in &self.skills {
                let _ = write!(
                    text,
                    "\n{:<24} {:>6.2} {:>6.2} {:>+7.2}",
                    delta.name,
                    delta.old,
                    delta.new,
                    delta.change()
                );
            }
        }
        if !self.efforts.is_empty() {
            let _ = write!(
                text,
                "\n\n{:<24} {:>8} {:>8} {:>8}",
                "per pass (not scored)", "was", "now", "change"
            );
            for effort in &self.efforts {
                let _ = write!(
                    text,
                    "\n{:<24} {:>8} {:>8} {:>8}",
                    effort.name,
                    effort.show(effort.old),
                    effort.show(effort.new),
                    effort.change()
                );
            }
        }
        text
    }
}

/// The skill tags `old` and `new` both have a score for, as changes.
fn skill_deltas(old: &Record, new: &Record) -> Vec<Delta> {
    new.skills
        .iter()
        .filter_map(|(tag, now)| {
            Some(Delta {
                name: tag.clone(),
                old: *old.skills.get(tag)?,
                new: *now,
                chance_of_a_fall: None,
            })
        })
        .collect()
}

/// What a pass cost in `old` and in `new`: cost per pass, tokens per pass, calls over par. A
/// measure neither record has is left out.
fn efforts(old: &Record, new: &Record) -> Vec<Effort> {
    [
        Effort {
            name: "cost per pass",
            unit: Unit::Dollars,
            old: old.cost_per_success_usd,
            new: new.cost_per_success_usd,
        },
        Effort {
            name: "tokens per pass",
            unit: Unit::Tokens,
            old: old.tokens_per_pass(),
            new: new.tokens_per_pass(),
        },
        Effort {
            name: "calls over par",
            unit: Unit::Ratio,
            old: old.calls_over_par,
            new: new.calls_over_par,
        },
    ]
    .into_iter()
    .filter(|effort| effort.old.is_some() || effort.new.is_some())
    .collect()
}

/// How much more a pass cost in a benchmark than in an earlier one.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CostGrowth {
    /// What was compared: `cost per pass` or, with no price, `tokens per pass`.
    pub what: &'static str,
    /// The earlier value.
    pub old: f64,
    /// The later value.
    pub new: f64,
}

impl CostGrowth {
    /// The growth in percent of the earlier value (negative when it fell).
    #[must_use]
    pub fn percent(&self) -> f64 {
        (self.new - self.old) / self.old * 100.0
    }

    /// Whether the cost grew by more than `limit` percent (a growth of exactly `limit` is within
    /// it, whatever the last digit of the division says).
    #[must_use]
    pub fn exceeds(&self, limit: f64) -> bool {
        self.percent() > limit + 1e-9
    }

    /// `cost per pass $0.25 → $0.40 (+60%)`.
    #[must_use]
    pub fn said(&self) -> String {
        let show = |value: f64| {
            if self.what == "cost per pass" {
                format!("${value:.3}")
            } else {
                format!("{value:.0}")
            }
        };
        format!(
            "{} {} → {} ({:+.0}%)",
            self.what,
            show(self.old),
            show(self.new),
            self.percent()
        )
    }
}

/// What a pass cost in `new` against `old`: dollars when both have a cost per pass, otherwise
/// tokens (so a model with no known price is still held to something).
///
/// # Errors
///
/// Returns why there is nothing to compare: a benchmark with no passes, or with no cost and no
/// tokens, has no cost per pass to be measured against.
pub fn cost_growth(old: &Record, new: &Record) -> Result<CostGrowth, String> {
    let positive = |value: Option<f64>| value.filter(|value| *value > 0.0);
    if let (Some(old), Some(new)) = (
        positive(old.cost_per_success_usd),
        positive(new.cost_per_success_usd),
    ) {
        return Ok(CostGrowth {
            what: "cost per pass",
            old,
            new,
        });
    }
    if let (Some(old), Some(new)) = (
        positive(old.tokens_per_pass()),
        positive(new.tokens_per_pass()),
    ) {
        return Ok(CostGrowth {
            what: "tokens per pass",
            old,
            new,
        });
    }
    Err(
        "one of the two benchmarks has no passes or no tokens, so there is no cost per pass to \
         compare"
            .to_owned(),
    )
}

/// The skills as one line, the weakest first: `skills: scope 0.62  verify 0.88  edit 0.97`.
/// `None` when there are none.
#[must_use]
pub fn skills_line(skills: &BTreeMap<String, f64>) -> Option<String> {
    if skills.is_empty() {
        return None;
    }
    let mut sorted: Vec<(&String, &f64)> = skills.iter().collect();
    sorted.sort_by(|a, b| a.1.total_cmp(b.1).then_with(|| a.0.cmp(b.0)));
    let parts: Vec<String> = sorted
        .into_iter()
        .map(|(tag, score)| format!("{tag} {score:.2}"))
        .collect();
    Some(format!("skills: {}", parts.join("  ")))
}

/// What a pass cost, as one line: `per pass: $0.06, 21.0k tokens, 0.12 calls over par`. Reported,
/// never scored.
#[must_use]
pub fn effort_line(record: &Record) -> String {
    let mut parts = vec![
        record
            .cost_per_success_usd
            .map_or_else(|| "$-".to_owned(), |cost| format!("${cost:.3}")),
        record.tokens_per_pass().map_or_else(
            || "- tokens".to_owned(),
            |tokens| format!("{:.1}k tokens", tokens / 1000.0),
        ),
    ];
    if let Some(over) = record.calls_over_par {
        parts.push(format!("{over:.2} calls over par"));
    }
    format!("per pass: {}", parts.join(", "))
}

/// `old` and `new` side by side.
///
/// # Errors
///
/// Returns why they cannot be compared (see [`comparable`]).
pub fn compare(old: &Record, new: &Record) -> Result<Comparison, String> {
    comparable(old, new)?;
    let enough_runs =
        old.runs >= MIN_RUNS_FOR_SIGNIFICANCE && new.runs >= MIN_RUNS_FOR_SIGNIFICANCE;
    let delta = |name: &str, old: (f64, &[Sample]), new: (f64, &[Sample])| Delta {
        name: name.to_owned(),
        old: old.0,
        new: new.0,
        chance_of_a_fall: if enough_runs {
            noise::chance_of_a_fall(old.1, new.1)
        } else {
            None
        },
    };
    let samples =
        |record: &Record| -> Vec<Sample> { record.tasks.iter().map(TaskRecord::sample).collect() };
    let tasks = new
        .tasks
        .iter()
        .filter_map(|task| {
            let before = old.tasks.iter().find(|other| other.name == task.name)?;
            Some(delta(
                &task.name,
                (before.score, &[before.sample()]),
                (task.score, &[task.sample()]),
            ))
        })
        .collect();
    Ok(Comparison {
        suite: delta(
            "suite",
            (old.score, &samples(old)),
            (new.score, &samples(new)),
        ),
        tasks,
        skills: skill_deltas(old, new),
        efforts: efforts(old, new),
        enough_runs,
    })
}

/// The records as a numbered list, newest last; the numbers are what `--compare` takes.
#[must_use]
pub fn list(records: &[Record], model: Option<&str>) -> String {
    let mut text = format!(
        "{:>3}  {:<16}  {:<28} {:<12} {:>4} {:>6} {:<13} {:>5} {:>8} {:>8} {:>8}",
        "no",
        "when (UTC)",
        "model",
        "arm",
        "runs",
        "score",
        "interval",
        "grade",
        "tokens",
        "cost",
        "$/pass"
    );
    for (number, record) in records.iter().enumerate() {
        if model.is_some_and(|model| model != record.model) {
            continue;
        }
        let interval = record.interval;
        let _ = write!(
            text,
            "\n{:>3}  {:<16}  {:<28} {:<12} {:>4} {:>6.2} {:<13} {:>5} {:>7}k {:>8} {:>8}",
            number + 1,
            utc(record.at_ms / 1000),
            record.model,
            record.arm,
            record.runs,
            record.score,
            format!("{:.2}–{:.2}", interval.low, interval.high),
            record.grade,
            record.tokens / 1000,
            record
                .cost_usd
                .map_or_else(|| "-".to_owned(), |cost| format!("${cost:.2}")),
            record
                .cost_per_success_usd
                .map_or_else(|| "-".to_owned(), |cost| format!("${cost:.2}")),
        );
    }
    text
}

#[cfg(test)]
mod tests {
    use super::*;

    fn task(name: &str, score: f64, spread: f64, runs: u32) -> TaskRecord {
        TaskRecord {
            name: name.to_owned(),
            passed: runs,
            runs,
            score,
            interval: Interval {
                low: score - spread,
                high: score + spread,
            },
            weight: 1,
            quality: Some(score),
            criteria: None,
        }
    }

    fn record(score: f64, spread: f64, runs: u32) -> Record {
        Record {
            model: "p/m".to_owned(),
            suite: "bench".to_owned(),
            suite_version: 2,
            arm: "base".to_owned(),
            agent_args: Vec::new(),
            runs,
            score,
            interval: Interval {
                low: score - spread,
                high: score + spread,
            },
            grade: "B".to_owned(),
            tasks: vec![
                task("a", score, spread, runs),
                task("b", score, spread, runs),
            ],
            tokens: 12_345,
            cost_usd: Some(0.5),
            cost_per_success_usd: Some(0.25),
            seconds: 60.0,
            at_ms: 1_700_000_000_000,
            skills: BTreeMap::new(),
            calls_over_par: None,
        }
    }

    #[test]
    fn records_are_appended_and_read_back_in_order() {
        let dir = tempfile::tempdir().expect("a temp dir");
        let file = dir.path().join("nested/history.jsonl");
        assert_eq!(load_from(&file), Vec::<Record>::new());
        let first = record(0.5, 0.1, 4);
        let second = Record {
            cost_usd: None,
            ..record(0.7, 0.1, 4)
        };
        append_to(&file, &first).expect("append");
        append_to(&file, &second).expect("append");
        assert_eq!(load_from(&file), vec![first, second]);
    }

    #[test]
    fn a_line_that_is_not_a_record_is_skipped() {
        let dir = tempfile::tempdir().expect("a temp dir");
        let file = dir.path().join("history.jsonl");
        append_to(&file, &record(0.5, 0.1, 4)).expect("append");
        std::fs::write(
            &file,
            format!(
                "not json\n{}\n{{\"model\":1}}\n",
                std::fs::read_to_string(&file).expect("read").trim()
            ),
        )
        .expect("write");
        assert_eq!(load_from(&file).len(), 1);
    }

    #[test]
    fn another_suite_version_arm_or_task_list_is_refused() {
        let base = record(0.5, 0.1, 4);
        let version = Record {
            suite_version: 3,
            ..base.clone()
        };
        assert!(
            compare(&base, &version)
                .expect_err("version")
                .contains("version")
        );
        let tips = Record {
            arm: "tips".to_owned(),
            ..base.clone()
        };
        assert!(compare(&base, &tips).expect_err("arm").contains("arms"));
        let policy = Record {
            agent_args: vec!["--permissions".to_owned(), "read-only".to_owned()],
            ..base.clone()
        };
        assert!(
            compare(&base, &policy)
                .expect_err("agent args")
                .contains("agent arguments")
        );
        let fewer = Record {
            tasks: vec![task("a", 0.5, 0.1, 4)],
            ..base.clone()
        };
        assert!(compare(&base, &fewer).expect_err("tasks").contains("tasks"));
        compare(&base, &base).expect("the same measurement compares");
    }

    #[test]
    fn an_older_line_reads_back_with_the_arm_and_arguments_defaulted() {
        let line = r#"{"model":"p/m","suite":"bench","suite_version":2,"runs":4,"score":0.5,"interval":{"low":0.4,"high":0.6},"grade":"C","tasks":[{"name":"a","passed":4,"runs":4,"score":0.5,"interval":{"low":0.4,"high":0.6}}],"tokens":10,"cost_usd":0.2,"seconds":1.0,"at_ms":0}"#;
        let record: Record = serde_json::from_str(line).expect("an older record");
        assert_eq!(record.arm, "base");
        assert_eq!(record.agent_args, Vec::<String>::new());
        assert_eq!(record.cost_per_success_usd, None);
    }

    #[test]
    fn a_change_is_significant_only_when_paired_draws_agree_on_it() {
        let was = record(0.5, 0.05, 4);
        let near = compare(&was, &record(0.55, 0.05, 4)).expect("comparable");
        assert!(!near.suite.significant() && !near.regressed(), "{near:?}");
        let rose = compare(&record(0.4, 0.05, 4), &record(0.9, 0.05, 4)).expect("comparable");
        assert!(rose.suite.significant() && !rose.regressed(), "{rose:?}");
        let fell = compare(&record(0.9, 0.05, 4), &record(0.4, 0.05, 4)).expect("comparable");
        assert!(fell.regressed() && fell.suite.fell(), "{fell:?}");
        assert!(fell.table().contains('*'));
    }

    #[test]
    fn nothing_is_significant_below_the_minimum_runs() {
        let fell = compare(&record(0.9, 0.01, 2), &record(0.1, 0.01, 2)).expect("comparable");
        assert!(!fell.enough_runs && !fell.suite.significant() && !fell.regressed());
        assert!(fell.table().contains("--runs 4"));
        let one_short = compare(&record(0.9, 0.01, 4), &record(0.1, 0.01, 3)).expect("comparable");
        assert!(!one_short.regressed());
    }

    #[test]
    fn a_record_from_before_weights_were_kept_is_never_called_significant() {
        let mut old = record(0.9, 0.05, 4);
        for task in &mut old.tasks {
            task.weight = 0;
            task.quality = None;
        }
        let fell = compare(&old, &record(0.1, 0.05, 4)).expect("comparable");
        assert!(!fell.suite.significant() && !fell.regressed(), "{fell:?}");
        // A line written before the fields existed reads back with the defaults.
        let line =
            r#"{"name":"a","passed":4,"runs":4,"score":0.5,"interval":{"low":0.4,"high":0.6}}"#;
        let read: TaskRecord = serde_json::from_str(line).expect("an older task record");
        assert_eq!((read.weight, read.quality), (0, None));
        assert_eq!(
            read.criteria, None,
            "records from before criteria load as none"
        );
        // And criteria, when kept, round-trip; a task without them writes no key at all.
        let mut graded = task("g", 0.5, 0.1, 2);
        graded.criteria = Some(0.75);
        let text = serde_json::to_string(&graded).expect("write");
        assert!(text.contains("\"criteria\":0.75"), "{text}");
        let back: TaskRecord = serde_json::from_str(&text).expect("read");
        assert_eq!(back, graded);
        let plain = serde_json::to_string(&task("p", 0.5, 0.1, 2)).expect("write");
        assert!(!plain.contains("criteria"), "{plain}");
    }

    #[test]
    fn the_previous_record_has_the_same_model_runs_and_measurement() {
        let other_model = Record {
            model: "p/other".to_owned(),
            ..record(0.4, 0.1, 4)
        };
        let fewer_runs = record(0.5, 0.1, 2);
        let filtered = Record {
            tasks: vec![task("a", 0.5, 0.1, 4)],
            ..record(0.5, 0.1, 4)
        };
        let good = record(0.6, 0.1, 4);
        let latest = record(0.7, 0.1, 4);
        let earlier = vec![good, other_model, fewer_runs, filtered];
        assert_eq!(previous(&earlier, &latest), Some(0));
        assert_eq!(previous(&[], &latest), None);
        assert_eq!(previous(&earlier[1..], &latest), None);
    }

    fn with_skills(mut record: Record, skills: &[(&str, f64)]) -> Record {
        record.skills = skills
            .iter()
            .map(|(tag, score)| ((*tag).to_owned(), *score))
            .collect();
        record
    }

    #[test]
    fn skills_and_calls_over_par_load_from_an_older_record_and_round_trip() {
        // A record from before they were kept reads back with neither, and writes neither.
        let line = r#"{"model":"p/m","suite":"bench","suite_version":2,"runs":4,"score":0.5,"interval":{"low":0.4,"high":0.6},"grade":"C","tasks":[],"tokens":10,"cost_usd":0.2,"seconds":1.0,"at_ms":0}"#;
        let old: Record = serde_json::from_str(line).expect("an older record");
        assert!(old.skills.is_empty() && old.calls_over_par.is_none());
        let text = serde_json::to_string(&old).expect("write");
        assert!(
            !text.contains("skills") && !text.contains("calls_over_par"),
            "{text}"
        );
        let mut kept = with_skills(record(0.5, 0.1, 4), &[("scope", 0.9), ("verify", 0.4)]);
        kept.calls_over_par = Some(0.3);
        let back: Record =
            serde_json::from_str(&serde_json::to_string(&kept).expect("write")).expect("read");
        assert_eq!(back, kept);
        assert_eq!(back.skills["verify"], 0.4);
    }

    #[test]
    fn the_skills_line_puts_the_weakest_first() {
        let skills = with_skills(
            record(0.5, 0.1, 4),
            &[
                ("scope", 0.97),
                ("verify", 0.5),
                ("edit", 0.97),
                ("search", 0.0),
            ],
        )
        .skills;
        assert_eq!(
            skills_line(&skills).as_deref(),
            Some("skills: search 0.00  verify 0.50  edit 0.97  scope 0.97"),
            "ties by name"
        );
        assert_eq!(skills_line(&BTreeMap::new()), None);
    }

    #[test]
    fn a_comparison_shows_each_skills_change_and_what_a_pass_cost() {
        let mut was = with_skills(
            record(0.5, 0.05, 4),
            &[("scope", 0.9), ("verify", 0.8), ("gone", 0.5)],
        );
        was.calls_over_par = Some(0.10);
        let mut now = with_skills(
            record(0.5, 0.05, 4),
            &[("scope", 0.7), ("verify", 0.85), ("new", 0.5)],
        );
        now.calls_over_par = Some(0.25);
        now.cost_per_success_usd = Some(0.30);
        now.tokens = 24_690;
        let comparison = compare(&was, &now).expect("comparable");
        // Only the tags both records have.
        let tags: Vec<&str> = comparison.skills.iter().map(|d| d.name.as_str()).collect();
        assert_eq!(tags, ["scope", "verify"]);
        assert!(comparison.skills.iter().all(|d| !d.significant()));
        let text = comparison.table();
        assert!(text.contains("skill"), "{text}");
        assert!(text.contains("-0.20") && text.contains("+0.05"), "{text}");
        // Cost per pass $0.25 → $0.30, tokens per pass (8 passes) 12,345 → 24,690 over 8: +100%.
        let find = |name: &str| {
            comparison
                .efforts
                .iter()
                .find(|e| e.name == name)
                .expect(name)
        };
        assert!((find("cost per pass").growth_percent().expect("both") - 20.0).abs() < 1e-9);
        assert!((find("tokens per pass").growth_percent().expect("both") - 100.0).abs() < 1e-9);
        let over = find("calls over par");
        assert!((over.new.expect("new") - over.old.expect("old") - 0.15).abs() < 1e-9);
        for shown in [
            "per pass",
            "cost per pass",
            "$0.25",
            "$0.30",
            "+20%",
            "+100%",
            "+0.15",
        ] {
            assert!(text.contains(shown), "{shown}: {text}");
        }
        // Nothing is shown for a measure neither has, and the score table is as it was.
        let bare = compare(&record(0.5, 0.05, 4), &record(0.5, 0.05, 4)).expect("comparable");
        assert!(bare.skills.is_empty() && bare.efforts.iter().all(|e| e.name != "calls over par"));
        assert!(!bare.table().contains("skill"));
    }

    #[test]
    fn cost_growth_prefers_dollars_and_falls_back_to_tokens() {
        let mut was = record(0.5, 0.1, 4);
        let mut now = record(0.5, 0.1, 4);
        now.cost_per_success_usd = Some(0.40);
        let growth = cost_growth(&was, &now).expect("priced");
        assert_eq!(growth.what, "cost per pass");
        assert!((growth.percent() - 60.0).abs() < 1e-9);
        assert!(growth.exceeds(50.0) && !growth.exceeds(60.0) && !growth.exceeds(75.0));
        assert!(growth.said().contains("+60%"), "{}", growth.said());
        // No price in one of them: tokens per pass, which includes the failed runs.
        now.cost_per_success_usd = None;
        now.tokens = 24_690;
        let growth = cost_growth(&was, &now).expect("tokens");
        assert_eq!(growth.what, "tokens per pass");
        assert!((growth.percent() - 100.0).abs() < 1e-9);
        // Getting cheaper is a negative growth and never exceeds a limit.
        now.tokens = 6_000;
        assert!(!cost_growth(&was, &now).expect("tokens").exceeds(0.0));
        // Nothing passed, or no tokens: there is nothing to compare, and it says so.
        for task in &mut now.tasks {
            task.passed = 0;
        }
        assert!(cost_growth(&was, &now).unwrap_err().contains("no passes"));
        was.tokens = 0;
        was.cost_per_success_usd = None;
        cost_growth(&was, &record(0.5, 0.1, 4)).unwrap_err();
    }

    #[test]
    fn the_list_numbers_every_record_and_filters_by_model() {
        let other = Record {
            model: "p/other".to_owned(),
            ..record(0.4, 0.1, 4)
        };
        let records = vec![record(0.6, 0.1, 4), other];
        let all = list(&records, None);
        assert!(all.contains("p/m") && all.contains("p/other") && all.contains("$0.50"));
        assert!(all.contains("$0.25"), "cost per pass is listed: {all}");
        let only = list(&records, Some("p/other"));
        assert!(!only.contains("p/m ") && only.contains("  2  "), "{only}");
    }

    #[test]
    fn the_history_file_lives_under_the_state_directory_and_times_read_as_utc() {
        let dir = tempfile::tempdir().expect("directory");
        let state = dir.path().join("state");
        assert_eq!(path_in(&state), state.join("bench-history.jsonl"));
        let default = default_path();
        assert!(
            default.ends_with("prometheus/bench-history.jsonl"),
            "{default:?}"
        );
        assert!(default.is_absolute(), "{default:?}");
        // The list column: 2023-11-14 22:13 UTC, the timestamp the fixtures carry.
        assert_eq!(utc(1_700_000_000), "2023-11-14 22:13");
        assert_eq!(utc(0), "1970-01-01 00:00");
    }
}
