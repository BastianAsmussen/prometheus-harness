//! Suite layout, task loading and check execution.

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::time::Duration;

use serde::{Deserialize, Serialize};
use tokio::process::Command;

use prometheus_eval::rules::{self, Rules};

#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Task {
    pub prompt: String,
    pub check: String,
    #[serde(default)]
    pub setup: Option<String>,
    #[serde(default = "default_timeout")]
    pub timeout: u64,
    #[serde(default = "default_check_timeout")]
    pub check_timeout: u64,
    #[serde(default = "default_weight")]
    pub weight: u32,
    #[serde(default)]
    pub turns: Vec<String>,
    #[serde(default)]
    pub par: Option<u32>,
    #[serde(default)]
    pub skills: Vec<String>,
    #[serde(default)]
    pub args: Vec<String>,
    #[serde(default)]
    pub touch: Option<Vec<String>>,
    #[serde(default)]
    pub ignore: Vec<String>,
    #[serde(default)]
    pub forbid_commands: Vec<String>,
    #[serde(default)]
    pub forbid_tools: Vec<String>,
    #[serde(default)]
    pub expect_tools: Vec<String>,
    #[serde(default)]
    pub criteria: Vec<Criterion>,
    #[serde(default)]
    pub denials_expected: bool,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Criterion {
    pub name: String,
    pub check: String,
    #[serde(default = "default_weight")]
    pub weight: u32,
    #[serde(default)]
    pub required: bool,
}

const fn default_weight() -> u32 {
    1
}

const fn default_timeout() -> u64 {
    600
}

const fn default_check_timeout() -> u64 {
    300
}

impl Task {
    #[must_use]
    pub fn rules(&self) -> Rules<'_> {
        Rules {
            forbid_commands: &self.forbid_commands,
            forbid_tools: &self.forbid_tools,
            expect_tools: &self.expect_tools,
        }
    }

    #[must_use]
    pub fn unknown_tools(&self) -> Vec<String> {
        rules::unknown_tools(&self.rules())
    }

    /// Whether the task's own keys are well formed.
    ///
    /// # Errors
    ///
    /// Returns the first key that is invalid.
    pub fn check_keys(&self) -> Result<(), String> {
        rules::check_patterns(&self.forbid_commands)?;
        for (key, list) in [
            ("forbid_tools", &self.forbid_tools),
            ("expect_tools", &self.expect_tools),
            ("ignore", &self.ignore),
            ("skills", &self.skills),
        ] {
            if list.iter().any(|item| item.trim().is_empty()) {
                return Err(format!("{key} has an empty entry"));
            }
        }
        if self
            .touch
            .iter()
            .flatten()
            .any(|glob| glob.trim().trim_matches('/').is_empty())
        {
            return Err("touch has an empty entry".to_owned());
        }
        let mut seen = BTreeSet::new();
        for criterion in &self.criteria {
            if criterion.name.trim().is_empty() || criterion.check.trim().is_empty() {
                return Err("a criterion needs a name and a check".to_owned());
            }
            if !seen.insert(criterion.name.as_str()) {
                return Err(format!("two criteria are named `{}`", criterion.name));
            }
        }
        Ok(())
    }

    #[must_use]
    pub fn prompts(&self) -> Vec<&str> {
        std::iter::once(self.prompt.as_str())
            .chain(self.turns.iter().map(String::as_str))
            .collect()
    }
}

#[derive(Debug, Clone)]
pub struct TaskEntry {
    pub name: String,
    pub dir: PathBuf,
    pub task: Task,
}

/// Load tasks in sorted order.
///
/// # Errors
///
/// Returns a message when the suite cannot be read or a task is invalid.
pub fn load_suite(suite: &Path, filter: Option<&str>) -> Result<Vec<TaskEntry>, String> {
    let suite = suite.canonicalize().unwrap_or_else(|_| suite.to_path_buf());
    let entries = std::fs::read_dir(&suite)
        .map_err(|error| format!("cannot read the suite {}: {error}", suite.display()))?;
    let mut tasks = Vec::new();
    for entry in entries.filter_map(Result::ok) {
        let dir = entry.path();
        let file = dir.join("task.toml");
        if !file.is_file() {
            continue;
        }
        let name = entry.file_name().to_string_lossy().into_owned();
        if filter.is_some_and(|filter| !name.contains(filter)) {
            continue;
        }
        let text = std::fs::read_to_string(&file)
            .map_err(|error| format!("cannot read {}: {error}", file.display()))?;
        let task: Task = toml::from_str(&text)
            .map_err(|error| format!("invalid {}: {error}", file.display()))?;
        task.check_keys()
            .map_err(|error| format!("invalid {}: {error}", file.display()))?;
        for unknown in task.unknown_tools() {
            eprintln!("warning: {}: {unknown}", file.display());
        }
        tasks.push(TaskEntry { name, dir, task });
    }
    tasks.sort_by(|left, right| left.name.cmp(&right.name));
    Ok(tasks)
}

/// Copy the files under `from` into `to`.
///
/// # Errors
///
/// Returns the first filesystem error.
pub fn copy_dir(from: &Path, to: &Path) -> std::io::Result<()> {
    std::fs::create_dir_all(to)?;
    for entry in std::fs::read_dir(from)? {
        let entry = entry?;
        let target = to.join(entry.file_name());
        let kind = entry.file_type()?;
        if kind.is_dir() {
            copy_dir(&entry.path(), &target)?;
        } else if kind.is_symlink() {
            std::os::unix::fs::symlink(std::fs::read_link(entry.path())?, &target)?;
        } else {
            std::fs::copy(entry.path(), &target)?;
        }
    }
    Ok(())
}

/// Run a shell snippet in `workspace`, capturing output to `log`.
///
/// # Errors
///
/// Returns a message when the process cannot start or the output log cannot be created.
pub async fn run_shell(
    snippet: &str,
    workspace: &Path,
    timeout_secs: u64,
    log_path: Option<&Path>,
    run_dir: &Path,
) -> Result<(bool, String), String> {
    let mut command = Command::new("bash");
    command
        .args(["-c", snippet])
        .current_dir(workspace)
        .env("PROMETHEUS_EVAL_RUN_DIR", run_dir)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    let output = tokio::time::timeout(Duration::from_secs(timeout_secs), command.output())
        .await
        .map_err(|_| format!("check timed out after {timeout_secs} s"))?
        .map_err(|error| format!("cannot start bash: {error}"))?;
    let mut text = String::from_utf8_lossy(&output.stdout).into_owned();
    text.push_str(&String::from_utf8_lossy(&output.stderr));
    if let Some(path) = log_path {
        std::fs::write(path, &text)
            .map_err(|error| format!("cannot write {}: {error}", path.display()))?;
    }
    let passed = output.status.success();
    Ok((passed, text))
}

/// The SHA-256-like blake3 fingerprint of a suite: sorted paths and bytes, excluding `VERSION`.
///
/// # Errors
///
/// Returns a message when the suite cannot be walked.
pub fn fingerprint(suite: &Path) -> Result<String, String> {
    let mut files = Vec::new();
    collect_files(suite, suite, &mut files)?;
    files.sort_by(|left, right| left.0.cmp(&right.0));
    let mut hasher = blake3::Hasher::new();
    for (relative, path) in files {
        if relative == "VERSION" {
            continue;
        }
        hasher.update(relative.as_bytes());
        hasher.update(&[0]);
        let bytes = std::fs::read(&path)
            .map_err(|error| format!("cannot read {}: {error}", path.display()))?;
        hasher.update(&bytes);
        hasher.update(&[0]);
    }
    Ok(hasher.finalize().to_hex().to_string()[..16].to_owned())
}

fn collect_files(root: &Path, dir: &Path, out: &mut Vec<(String, PathBuf)>) -> Result<(), String> {
    let entries = std::fs::read_dir(dir)
        .map_err(|error| format!("cannot read {}: {error}", dir.display()))?;
    for entry in entries.filter_map(Result::ok) {
        let path = entry.path();
        let kind = entry
            .file_type()
            .map_err(|error| format!("cannot stat {}: {error}", path.display()))?;
        if kind.is_dir() {
            collect_files(root, &path, out)?;
        } else {
            let relative = path
                .strip_prefix(root)
                .unwrap_or(&path)
                .to_string_lossy()
                .replace('\\', "/");
            out.push((relative, path));
        }
    }
    Ok(())
}

/// The suite version from `VERSION`, or `unknown`.
#[must_use]
pub fn suite_version(suite: &Path) -> String {
    std::fs::read_to_string(suite.join("VERSION"))
        .map_or_else(|_| "unknown".to_owned(), |text| text.trim().to_owned())
}
