//! What a run leaves behind, and the two things a run asks of its host.
//!
//! The agent crate does no file layout of its own: where a run's record, its patches and a flow's
//! learned brief live is the host's to decide ([`FlowStore`]), and so is how a one-line
//! constraint is derived from a unit that went wrong and was put right ([`Learn`]). Both are
//! traits so a test can hold them in memory, and so a host with no small model simply learns
//! nothing.

use std::collections::BTreeMap;

use futures_util::future::BoxFuture;
use serde::{Deserialize, Serialize};

/// A unit sent back once: which attempt, by what, and why.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReturnRecord {
    /// The attempt that was sent back, from 1.
    pub attempt: u8,
    /// What sent it back: `check`, `scope`, `markers`, `gate` or `merge`.
    pub source: String,
    /// Why, in a line.
    pub reason: String,
}

/// One unit of a run.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct UnitRecord {
    /// The work node.
    pub node: String,
    /// The unit.
    pub unit: String,
    /// Where it ended, or stands: a [`NodeState`](super::NodeState) name.
    pub state: String,
    /// How many attempts it used.
    pub attempts: u8,
    /// Its lane: `contained`, `wide` or `closed`.
    pub lane: String,
    /// The globs the split gave it.
    pub files: Vec<String>,
    /// Each time it was sent back.
    pub returns: Vec<ReturnRecord>,
    /// Its branch, while the work is kept.
    pub branch: Option<String>,
    /// What the worker said last.
    pub report: String,
    /// The last evidence, when it failed or was blocked.
    pub evidence: String,
}

/// A run, as `run.json` holds it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RunRecord {
    /// The run's id.
    pub run: String,
    /// The flow.
    pub flow: String,
    /// The inputs it ran with.
    pub inputs: BTreeMap<String, String>,
    /// How it stands: a [`RunStatus`](super::RunStatus) name.
    pub status: String,
    /// When it began, in milliseconds since the epoch.
    pub started_ms: u64,
    /// When it ended.
    pub finished_ms: Option<u64>,
    /// Every unit.
    pub units: Vec<UnitRecord>,
    /// The integration branch, while it is kept.
    pub integration_branch: Option<String>,
    /// The order units merged in, which arrival decided.
    pub merge_order: Vec<String>,
    /// Constraints proposed and not yet accepted.
    pub proposals: Vec<String>,
    /// What the run did, in a line.
    pub summary: String,
}

impl RunRecord {
    /// A record for a run that is starting.
    #[must_use]
    pub fn begin(run: &str, flow: &str, inputs: BTreeMap<String, String>, now_ms: u64) -> Self {
        Self {
            run: run.to_owned(),
            flow: flow.to_owned(),
            inputs,
            status: "running".to_owned(),
            started_ms: now_ms,
            finished_ms: None,
            units: Vec::new(),
            integration_branch: None,
            merge_order: Vec::new(),
            proposals: Vec::new(),
            summary: String::new(),
        }
    }
}

/// How a node's units have fared over earlier runs: what a gate reads for a unit's record.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct UnitHistory {
    /// How many units the node has run.
    pub units: u32,
    /// How many of them were sent back at least once.
    pub returned: u32,
}

impl UnitHistory {
    /// The share of units that needed a return, or 0 with no history.
    #[must_use]
    pub fn rate(self) -> f64 {
        if self.units == 0 {
            0.0
        } else {
            f64::from(self.returned) / f64::from(self.units)
        }
    }
}

/// Where a run keeps what it makes, and where a flow keeps what it has learned.
pub trait FlowStore: Send + Sync {
    /// The flow's learned brief: the constraints accepted from earlier runs, one per line, or
    /// empty. It is read at the start of a run and shapes how the split cuts the work.
    fn brief(&self, flow: &str) -> String;

    /// How `node`'s units have fared in earlier runs of `flow`.
    fn history(&self, flow: &str, node: &str) -> UnitHistory;

    /// Notes what this run did to `node`'s record, for later gates: `units` ran, `returned` of
    /// them were sent back at least once.
    fn append_history(&self, flow: &str, node: &str, units: u32, returned: u32);

    /// Writes the run's record. Best effort: a store that cannot write says nothing, because the
    /// run is not worth stopping for its own bookkeeping.
    fn record(&self, record: &RunRecord);

    /// Keeps a file of the run, such as `utils.patch` or `integration.patch`.
    fn save_file(&self, run: &str, name: &str, bytes: &[u8]);

    /// Adds `lines` to the flow's brief as accepted constraints from `run`; returns how many were
    /// new.
    ///
    /// # Errors
    ///
    /// Says why the brief could not be written.
    fn accept(&self, flow: &str, run: &str, lines: &[String]) -> Result<usize, String>;
}

/// What a unit that went wrong and was put right teaches.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Lesson {
    /// The flow.
    pub flow: String,
    /// The unit.
    pub unit: String,
    /// Each time it was sent back, and why.
    pub returns: Vec<ReturnRecord>,
    /// What the last failing check showed.
    pub evidence: String,
    /// What the worker said when it was done.
    pub report: String,
}

/// Turns a [`Lesson`] into one line to add to the flow's brief.
pub trait Learn: Send + Sync {
    /// One imperative line, or `None` when the lesson holds no rule.
    fn derive<'a>(&'a self, lesson: &'a Lesson) -> BoxFuture<'a, Option<String>>;
}

/// An in-memory [`FlowStore`], for tests and for a host that keeps nothing.
#[derive(Debug, Default)]
pub struct MemoryStore {
    brief: std::sync::Mutex<BTreeMap<String, Vec<String>>>,
    history: std::sync::Mutex<BTreeMap<(String, String), UnitHistory>>,
    records: std::sync::Mutex<Vec<RunRecord>>,
    files: std::sync::Mutex<BTreeMap<(String, String), Vec<u8>>>,
}

impl MemoryStore {
    /// A store whose flow `flow` already has `lines` in its brief.
    #[must_use]
    pub fn with_brief(flow: &str, lines: &[&str]) -> Self {
        let store = Self::default();
        store
            .brief
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(
                flow.to_owned(),
                lines.iter().map(|line| (*line).to_owned()).collect(),
            );
        store
    }

    /// The last record written.
    #[must_use]
    pub fn last_record(&self) -> Option<RunRecord> {
        self.records
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .last()
            .cloned()
    }

    /// A file the run kept.
    #[must_use]
    pub fn file(&self, run: &str, name: &str) -> Option<Vec<u8>> {
        self.files
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(&(run.to_owned(), name.to_owned()))
            .cloned()
    }

    /// Sets how `node` has fared, as earlier runs would have left it.
    pub fn set_history(&self, flow: &str, node: &str, history: UnitHistory) {
        self.history
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert((flow.to_owned(), node.to_owned()), history);
    }
}

impl FlowStore for MemoryStore {
    fn brief(&self, flow: &str) -> String {
        self.brief
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(flow)
            .map_or_else(String::new, |lines| lines.join("\n"))
    }

    fn history(&self, flow: &str, node: &str) -> UnitHistory {
        self.history
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(&(flow.to_owned(), node.to_owned()))
            .copied()
            .unwrap_or_default()
    }

    fn append_history(&self, flow: &str, node: &str, units: u32, returned: u32) {
        let mut history = self
            .history
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let entry = history
            .entry((flow.to_owned(), node.to_owned()))
            .or_default();
        entry.units += units;
        entry.returned += returned;
        drop(history);
    }

    fn record(&self, record: &RunRecord) {
        let mut records = self
            .records
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        records.push(record.clone());
    }

    fn save_file(&self, run: &str, name: &str, bytes: &[u8]) {
        self.files
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert((run.to_owned(), name.to_owned()), bytes.to_vec());
    }

    fn accept(&self, flow: &str, _run: &str, lines: &[String]) -> Result<usize, String> {
        let mut brief = self
            .brief
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let held = brief.entry(flow.to_owned()).or_default();
        let mut added = 0;
        for line in lines {
            if !held.contains(line) {
                held.push(line.clone());
                added += 1;
            }
        }
        drop(brief);
        Ok(added)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_history_rate_is_the_share_of_units_that_needed_a_return() {
        assert!((UnitHistory::default().rate() - 0.0).abs() < f64::EPSILON);
        let history = UnitHistory {
            units: 4,
            returned: 1,
        };
        assert!((history.rate() - 0.25).abs() < f64::EPSILON);
    }

    #[test]
    fn the_memory_store_keeps_a_brief_a_history_and_files() {
        let store = MemoryStore::with_brief("port", &["keep kwargs"]);
        assert_eq!(store.brief("port"), "keep kwargs");
        assert_eq!(store.brief("other"), "");
        assert_eq!(
            store
                .accept(
                    "port",
                    "r1",
                    &["keep kwargs".to_owned(), "no globals".to_owned()]
                )
                .expect("accepted"),
            1,
            "a line already there is not added twice"
        );
        assert_eq!(store.brief("port"), "keep kwargs\nno globals");
        store.append_history("port", "work", 3, 1);
        store.append_history("port", "work", 1, 0);
        assert_eq!(
            store.history("port", "work"),
            UnitHistory {
                units: 4,
                returned: 1
            }
        );
        store.save_file("r1", "a.patch", b"patch");
        assert_eq!(store.file("r1", "a.patch").as_deref(), Some(&b"patch"[..]));
        store.record(&RunRecord::begin("r1", "port", BTreeMap::new(), 7));
        assert_eq!(store.last_record().expect("record").run, "r1");
    }

    #[test]
    fn a_run_record_round_trips_through_json() {
        let mut record = RunRecord::begin(
            "r1",
            "port",
            BTreeMap::from([("a".to_owned(), "b".to_owned())]),
            5,
        );
        record.units.push(UnitRecord {
            node: "work".to_owned(),
            unit: "utils".to_owned(),
            state: "merged".to_owned(),
            attempts: 2,
            lane: "wide".to_owned(),
            files: vec!["src/**".to_owned()],
            returns: vec![ReturnRecord {
                attempt: 1,
                source: "check".to_owned(),
                reason: "red".to_owned(),
            }],
            branch: None,
            report: "done".to_owned(),
            evidence: String::new(),
        });
        let text = serde_json::to_string(&record).expect("json");
        assert_eq!(
            serde_json::from_str::<RunRecord>(&text).expect("back"),
            record
        );
    }
}
