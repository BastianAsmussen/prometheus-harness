//! The grades a benchmark gave models, and the tips they earn.
//!
//! A grade is kept per model, as `provider/id`, in `<state>/grades.json`, beside what it was
//! measured on (the score, the suite, how many runs, when) so a grade that is a year old, or came
//! from a different suite, can be told from a fresh one. A session reads it back when it starts:
//! `--tips` or `[tips] grade` says whether to use it (`auto`, the default), to give none (`off`),
//! or to force one grade's tips (`A` to `D`, and optionally the weak skills, `C:verify,recover`),
//! and the agent shows the [`note`] ahead of its first request, again after a compaction and every
//! so often in a long conversation. A model switch takes the new model's tips. The grade says how
//! many tips; the skills the model was weak at say which come first. A model nobody benchmarked
//! has no grade and hears nothing.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use prometheus_agent::tips::Grade;
use serde::{Deserialize, Serialize};

/// The version of the suite the grades are measured on; the standalone suite version is 6.
///
/// `auto` ignores a grade measured on another, since the suite it graded is not the suite there
/// is. A grade of an older suite no longer applies.
pub const SUITE_VERSION: u32 = 6;

/// What a benchmark found out about one model.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Entry {
    /// The grade: `A` to `D`.
    pub grade: String,
    /// The benchmark's score, 0 to 1: tasks weighted, each by how often and how cleanly it passed.
    pub score: f64,
    /// Runs of each task.
    pub runs: u32,
    /// Tasks in the suite.
    pub tasks: u32,
    /// The suite's name, so a grade from another suite is told apart.
    pub suite: String,
    /// The version of the suite it was measured on: a grade of an older suite no longer applies.
    #[serde(default)]
    pub suite_version: u32,
    /// What the model was weak at, as the tags of the tasks it scored under half on.
    #[serde(default)]
    pub weak: Vec<String>,
    /// When it was measured, in milliseconds since the epoch.
    pub at_ms: u64,
}

impl Entry {
    /// The grade, when the file holds a valid one.
    #[must_use]
    pub fn grade(&self) -> Option<Grade> {
        self.grade.parse().ok()
    }
}

/// Where the grades are kept, under the state directory of this harness:
/// `$XDG_STATE_HOME/prometheus/grades.json`, or `~/.local/state/prometheus/grades.json`.
#[must_use]
pub fn default_path() -> PathBuf {
    state_dir().join("grades.json")
}

/// The grades file under `state_dir`.
#[must_use]
pub fn path_in(state_dir: &Path) -> PathBuf {
    state_dir.join("grades.json")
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

/// Every grade in `file`. A missing or unreadable file is no grades: a damaged one must not stop
/// a session from starting.
#[must_use]
pub fn load_from(file: &Path) -> BTreeMap<String, Entry> {
    std::fs::read_to_string(file)
        .ok()
        .and_then(|text| serde_json::from_str(&text).ok())
        .unwrap_or_default()
}

/// Saves `entry` for `model` in `file`, keeping the others.
///
/// # Errors
///
/// Returns a message when the file cannot be written.
pub fn save_to(file: &Path, model: &str, entry: Entry) -> Result<(), String> {
    let mut grades = load_from(file);
    grades.insert(model.to_owned(), entry);
    let failed =
        |error: &dyn std::fmt::Display| format!("cannot write {}: {error}", file.display());
    if let Some(parent) = file.parent() {
        std::fs::create_dir_all(parent).map_err(|error| failed(&error))?;
    }
    let text = serde_json::to_string_pretty(&grades).map_err(|error| failed(&error))?;
    // Written beside and renamed over, so a second benchmark never reads half a file.
    let partial = file.with_extension("json.part");
    std::fs::write(&partial, format!("{text}\n")).map_err(|error| failed(&error))?;
    std::fs::rename(&partial, file).map_err(|error| failed(&error))
}

/// Saves `entry` for `model` in the grades file.
///
/// # Errors
///
/// Returns a message when the file cannot be written.
pub fn save(model: &str, entry: Entry) -> Result<(), String> {
    save_to(&default_path(), model, entry)
}

/// What a session's tips are chosen from: the grade, which says how many, and the skills the
/// model was weak at, which say which come first.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Tips {
    /// The grade.
    pub grade: Grade,
    /// The skill tags the model scored under half on, as the benchmark saved them.
    pub weak: Vec<String>,
}

impl Tips {
    /// The note these tips make, or `None` when the grade needs none.
    #[must_use]
    pub fn note(&self) -> Option<String> {
        self.grade.note_for(&self.weak)
    }

    /// The setting that gives exactly these tips: `C`, or `C:verify,recover` with weak skills.
    /// [`choose`] reads it back.
    #[must_use]
    pub fn setting(&self) -> String {
        if self.weak.is_empty() {
            self.grade.name().to_owned()
        } else {
            format!("{}:{}", self.grade.name(), self.weak.join(","))
        }
    }
}

/// The tips `setting` asks for `model`, given the grades in `file`.
///
/// `auto` (or nothing) takes the model's saved grade and the skills it was weak at, `off` none,
/// a letter that grade, and `C:verify,recover` that grade with those weak skills, whatever the
/// model scored.
///
/// # Errors
///
/// Returns a message when `setting` is none of those.
pub fn choose(setting: Option<&str>, model: &str, file: &Path) -> Result<Option<Tips>, String> {
    match setting.map(str::trim) {
        None | Some("") => Ok(auto(model, file)),
        Some(text) if text.eq_ignore_ascii_case("auto") => Ok(auto(model, file)),
        Some(text) if text.eq_ignore_ascii_case("off") => Ok(None),
        Some(text) => forced(text)
            .map(Some)
            .map_err(|error| format!("--tips / [tips] grade: {error}, or `auto` or `off`")),
    }
}

/// A forced setting: a grade letter, then optionally `:` and comma-separated skills.
fn forced(text: &str) -> Result<Tips, String> {
    let (letter, skills) = text.split_once(':').unwrap_or((text, ""));
    let grade = letter.parse()?;
    let mut weak = Vec::new();
    for skill in skills
        .split(',')
        .map(str::trim)
        .filter(|skill| !skill.is_empty())
    {
        if !prometheus_agent::tips::knows_skill(skill) {
            return Err(format!(
                "`{skill}` is not a skill the tips answer: use scope, follow, verify, edit, \
                 search or recover"
            ));
        }
        weak.push(skill.to_ascii_lowercase());
    }
    Ok(Tips { grade, weak })
}

fn auto(model: &str, file: &Path) -> Option<Tips> {
    load_from(file)
        .remove(model)
        // A grade of another version of the suite graded something that is not there any more.
        .filter(|entry| entry.suite_version == SUITE_VERSION)
        .and_then(|entry| {
            Some(Tips {
                grade: entry.grade()?,
                weak: entry.weak,
            })
        })
}

/// The note a session of `model` shows under `setting`, as [`choose`] reads it, or `None` when
/// it has no tips. [`prometheus_agent::Agent::set_tips`] says when it is shown.
///
/// # Errors
///
/// Returns a message when `setting` is not one [`choose`] takes.
pub fn note(setting: Option<&str>, model: &str, file: &Path) -> Result<Option<String>, String> {
    Ok(choose(setting, model, file)?.and_then(|tips| tips.note()))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tips(grade: Grade, weak: &[&str]) -> Tips {
        Tips {
            grade,
            weak: weak.iter().map(|tag| (*tag).to_owned()).collect(),
        }
    }

    fn entry(grade: &str) -> Entry {
        Entry {
            grade: grade.to_owned(),
            score: 0.5,
            runs: 2,
            tasks: 4,
            suite: "bench".to_owned(),
            suite_version: SUITE_VERSION,
            weak: Vec::new(),
            at_ms: 1,
        }
    }

    #[test]
    fn a_grade_is_saved_with_what_it_was_measured_on_and_read_back() {
        let dir = tempfile::tempdir().expect("directory");
        let file = dir.path().join("state/grades.json");
        save_to(&file, "p/weak", entry("D")).expect("saved");
        save_to(&file, "p/strong", entry("A")).expect("saved");
        let grades = load_from(&file);
        assert_eq!(grades["p/weak"], entry("D"));
        assert_eq!(grades["p/strong"].grade(), Some(Grade::A));
        // Saving again replaces that model's and keeps the other.
        save_to(&file, "p/weak", entry("C")).expect("saved");
        let grades = load_from(&file);
        assert_eq!(grades["p/weak"].grade(), Some(Grade::C));
        assert_eq!(grades.len(), 2);
        assert!(!file.with_extension("json.part").exists(), "no leftover");
    }

    #[test]
    fn a_grade_of_another_version_of_the_suite_no_longer_applies() {
        let dir = tempfile::tempdir().expect("directory");
        let file = dir.path().join("grades.json");
        let mut old = entry("D");
        old.suite_version = SUITE_VERSION - 1;
        save_to(&file, "p/old", old).expect("saved");
        save_to(&file, "p/new", entry("D")).expect("saved");
        assert_eq!(
            choose(None, "p/old", &file),
            Ok(None),
            "graded a suite that is gone"
        );
        assert_eq!(choose(None, "p/new", &file), Ok(Some(tips(Grade::D, &[]))));
        // Forcing a grade does not look at it.
        assert_eq!(
            choose(Some("C"), "p/old", &file),
            Ok(Some(tips(Grade::C, &[])))
        );
        // An entry from before versions existed reads as version 0, and is stale.
        std::fs::write(
            &file,
            r#"{"p/x":{"grade":"D","score":0,"runs":1,"tasks":1,"suite":"s","at_ms":0}}"#,
        )
        .expect("write");
        assert_eq!(choose(None, "p/x", &file), Ok(None));
    }

    #[test]
    fn a_missing_or_damaged_file_is_no_grades() {
        let dir = tempfile::tempdir().expect("directory");
        let file = dir.path().join("grades.json");
        assert!(load_from(&file).is_empty());
        std::fs::write(&file, "{ not json").expect("write");
        assert!(load_from(&file).is_empty());
        // A damaged grade does not stop the tips of the others.
        std::fs::write(
            &file,
            r#"{"p/a":{"grade":"Z","score":0,"runs":1,"tasks":1,"suite":"s","suite_version":2,"at_ms":0}}"#,
        )
        .expect("write");
        assert_eq!(load_from(&file)["p/a"].grade(), None);
        assert_eq!(choose(None, "p/a", &file), Ok(None));
    }

    #[test]
    fn the_setting_picks_the_saved_grade_none_or_a_forced_one() {
        let dir = tempfile::tempdir().expect("directory");
        let file = dir.path().join("grades.json");
        save_to(&file, "p/weak", entry("D")).expect("saved");
        let d = Ok(Some(tips(Grade::D, &[])));
        assert_eq!(choose(None, "p/weak", &file), d);
        assert_eq!(choose(Some("auto"), "p/weak", &file), d);
        assert_eq!(choose(Some("AUTO"), "p/weak", &file), d);
        assert_eq!(choose(Some("off"), "p/weak", &file), Ok(None));
        assert_eq!(
            choose(Some("b"), "p/weak", &file),
            Ok(Some(tips(Grade::B, &[])))
        );
        assert_eq!(
            choose(Some("B"), "p/other", &file),
            Ok(Some(tips(Grade::B, &[])))
        );
        assert_eq!(
            choose(None, "p/ungraded", &file),
            Ok(None),
            "a model nobody benchmarked hears nothing"
        );
        choose(Some("E"), "p/weak", &file).unwrap_err();
    }

    #[test]
    fn the_weak_skills_a_benchmark_saved_come_back_with_the_grade() {
        let dir = tempfile::tempdir().expect("directory");
        let file = dir.path().join("grades.json");
        let mut weak = entry("C");
        weak.weak = vec!["recover".to_owned(), "verify".to_owned()];
        save_to(&file, "p/m", weak).expect("saved");
        let chosen = choose(None, "p/m", &file).expect("setting").expect("tips");
        assert_eq!(chosen, tips(Grade::C, &["recover", "verify"]));
        let note = chosen.note().expect("a note");
        // Both weak skills' tips lead, in the tips' own order, ahead of the first usual tip.
        let verify = note.find("run the project's check").expect("verify tip");
        let recover = note.find("fails twice").expect("recover tip");
        let usual = note.find("Do what was asked").expect("the first usual tip");
        assert!(verify < recover && recover < usual, "{note}");
        // Not forced, so a stale suite's weak skills are not used either.
        let mut old = entry("C");
        old.suite_version = 0;
        old.weak = vec!["recover".to_owned()];
        save_to(&file, "p/old", old).expect("saved");
        assert_eq!(choose(None, "p/old", &file), Ok(None));
    }

    #[test]
    fn a_forced_setting_may_name_the_weak_skills_and_the_setting_reads_back() {
        let file = Path::new("none.json");
        assert_eq!(
            choose(Some("c:Verify, recover"), "p/m", file),
            Ok(Some(tips(Grade::C, &["verify", "recover"])))
        );
        assert_eq!(
            choose(Some("B:"), "p/m", file),
            Ok(Some(tips(Grade::B, &[])))
        );
        for setting in ["B", "D:scope,search"] {
            let parsed = choose(Some(setting), "p/m", file)
                .expect("ok")
                .expect("tips");
            assert_eq!(parsed.setting(), setting);
        }
        let error = choose(Some("C:telepathy"), "p/m", file).unwrap_err();
        assert!(
            error.contains("telepathy") && error.contains("`auto` or `off`"),
            "{error}"
        );
        choose(Some("Z:verify"), "p/m", file).unwrap_err();
    }

    #[test]
    fn a_session_has_the_note_its_grade_earns_and_an_a_has_none() {
        let dir = tempfile::tempdir().expect("directory");
        let file = dir.path().join("grades.json");
        assert_eq!(note(Some("A:verify"), "p/m", &file), Ok(None));
        let text = note(Some("C"), "p/m", &file)
            .expect("a setting")
            .expect("a note");
        assert!(text.contains("grade C"), "{text}");
        note(Some("Z"), "p/m", &file).unwrap_err();
    }

    #[test]
    fn the_grades_file_lives_under_the_state_directory_and_can_be_placed_in_it() {
        let dir = tempfile::tempdir().expect("directory");
        let state = dir.path().join("state");
        assert_eq!(path_in(&state), state.join("grades.json"));
        // The default path ends in `prometheus/grades.json`, under XDG state or the home state.
        let default = default_path();
        assert!(default.ends_with("prometheus/grades.json"), "{default:?}");
        assert!(default.is_absolute(), "{default:?}");
    }
}
