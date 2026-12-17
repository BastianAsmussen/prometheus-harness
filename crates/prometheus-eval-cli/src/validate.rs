//! Suite validation: start fails, decoys fail, reference solution passes, fixtures agree.

#![expect(
    clippy::too_many_lines,
    reason = "validating one task checks start, solution, decoys, criteria and fixtures in order"
)]

use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::time::Duration;

use prometheus_eval::rules::{ToolUse, judge};
use serde_json::Value;
use tokio::process::Command;

use crate::suite::{TaskEntry, copy_dir, load_suite, run_shell};

#[derive(Debug, Clone)]
pub struct TaskValidation {
    pub name: String,
    pub start_failed: bool,
    pub solution: Option<bool>,
    pub decoys: usize,
    pub criteria: usize,
    pub event_fixtures: usize,
}

/// Validate every task in a suite.
///
/// # Errors
///
/// Returns a message naming the first task that fails validation.
pub async fn validate_suite(
    suite: &Path,
    require_reference: bool,
) -> Result<Vec<TaskValidation>, String> {
    let tasks = load_suite(suite, None)?;
    if tasks.is_empty() {
        return Err(format!("no tasks in {}", suite.display()));
    }
    let mut reports = Vec::new();
    for entry in &tasks {
        reports.push(validate_task(entry, require_reference).await?);
    }
    Ok(reports)
}

async fn run_script(
    script: &Path,
    workspace: &Path,
    timeout: u64,
) -> Result<(bool, String), String> {
    let mut command = Command::new("bash");
    command
        .arg(script)
        .current_dir(workspace)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    let output = tokio::time::timeout(Duration::from_secs(timeout), command.output())
        .await
        .map_err(|_| format!("{} timed out", script.display()))?
        .map_err(|error| format!("cannot run {}: {error}", script.display()))?;
    let mut text = String::from_utf8_lossy(&output.stdout).into_owned();
    text.push_str(&String::from_utf8_lossy(&output.stderr));
    Ok((output.status.success(), text))
}

async fn prepare_workspace(entry: &TaskEntry, workspace: &Path) -> Result<(), String> {
    let source = entry.dir.join("workspace");
    if source.is_dir() {
        copy_dir(&source, workspace).map_err(|error| format!("cannot copy workspace: {error}"))?;
    } else {
        std::fs::create_dir_all(workspace)
            .map_err(|error| format!("cannot create workspace: {error}"))?;
    }
    let run_root = workspace.parent().unwrap_or(workspace);
    if let Some(setup) = &entry.task.setup {
        let (passed, text) =
            run_shell(setup, workspace, entry.task.check_timeout, None, run_root).await?;
        if !passed {
            return Err(format!("{}: setup failed: {text}", entry.name));
        }
    }
    Ok(())
}

async fn check(entry: &TaskEntry, workspace: &Path) -> Result<bool, String> {
    let run_root = workspace.parent().unwrap_or(workspace);
    let (passed, _) = run_shell(
        &entry.task.check,
        workspace,
        entry.task.check_timeout,
        None,
        run_root,
    )
    .await?;
    Ok(passed)
}

async fn criteria(entry: &TaskEntry, workspace: &Path) -> Result<Vec<bool>, String> {
    let mut met = Vec::new();
    for criterion in &entry.task.criteria {
        let run_root = workspace.parent().unwrap_or(workspace);
        let (passed, _) = run_shell(
            &criterion.check,
            workspace,
            entry.task.check_timeout,
            None,
            run_root,
        )
        .await?;
        met.push(passed);
    }
    Ok(met)
}

fn event_uses(lines: &str) -> Vec<ToolUse> {
    let mut uses = Vec::new();
    for line in lines.lines() {
        let Ok(event) = serde_json::from_str::<Value>(line) else {
            continue;
        };
        absorb_uses(&event, &mut uses);
    }
    uses
}

fn absorb_uses(event: &Value, uses: &mut Vec<ToolUse>) {
    match event["type"].as_str() {
        Some("tool_start") => uses.push(ToolUse {
            name: event["name"].as_str().unwrap_or_default().to_owned(),
            command: None,
        }),
        Some("tool_input") => uses.push(ToolUse {
            name: event["name"].as_str().unwrap_or_default().to_owned(),
            command: event["input"]["command"].as_str().map(str::to_owned),
        }),
        Some("message") => {
            for block in event["message"]["content"].as_array().into_iter().flatten() {
                if block["type"] == "tool_use" {
                    uses.push(ToolUse {
                        name: block["name"].as_str().unwrap_or_default().to_owned(),
                        command: block["input"]["command"].as_str().map(str::to_owned),
                    });
                }
            }
        }
        Some("subagent") => {
            if let Some(inner) = event.get("event") {
                absorb_uses(inner, uses);
            }
        }
        _ => {}
    }
}

async fn validate_task(
    entry: &TaskEntry,
    require_reference: bool,
) -> Result<TaskValidation, String> {
    let task = &entry.task;
    let unknown = task.unknown_tools();
    if !unknown.is_empty() {
        return Err(format!("{}: {}", entry.name, unknown.join("; ")));
    }
    let dir = tempfile::tempdir().map_err(|error| format!("cannot make a scratch dir: {error}"))?;
    let workspace = dir.path().join("start").join("workspace");
    prepare_workspace(entry, &workspace).await?;
    let start_passed = check(entry, &workspace).await?;
    if start_passed {
        return Err(format!(
            "{}: the check passes on the starting workspace",
            entry.name
        ));
    }
    let start_criteria = criteria(entry, &workspace).await?;
    if !task.criteria.is_empty() && start_criteria.iter().all(|met| *met) {
        return Err(format!(
            "{}: every criterion already passes on the starting workspace",
            entry.name
        ));
    }

    let solution = entry.dir.join("solution.sh");
    let solution_result = if solution.is_file() {
        let solution_workspace = dir.path().join("solution").join("workspace");
        prepare_workspace(entry, &solution_workspace).await?;
        let before_solution = prometheus_eval::guard::snapshot(&solution_workspace, &task.ignore);
        let (ran, text) = run_script(&solution, &solution_workspace, task.check_timeout).await?;
        if !ran {
            return Err(format!("{}: solution.sh failed: {text}", entry.name));
        }
        if !check(entry, &solution_workspace).await? {
            return Err(format!("{}: the check fails after solution.sh", entry.name));
        }
        let solution_criteria = criteria(entry, &solution_workspace).await?;
        if solution_criteria.iter().any(|met| !*met) {
            return Err(format!(
                "{}: a criterion fails after solution.sh",
                entry.name
            ));
        }
        let after_solution = prometheus_eval::guard::snapshot(&solution_workspace, &task.ignore);
        let changed = prometheus_eval::guard::changed(&before_solution, &after_solution);
        if let Some(touch) = &task.touch
            && let Some(reason) =
                prometheus_eval::guard::stray_reason(&changed, touch, &task.ignore)
        {
            return Err(format!(
                "{}: solution.sh violates touch: {reason}",
                entry.name
            ));
        }
        Some(true)
    } else if require_reference {
        return Err(format!("{}: no solution.sh", entry.name));
    } else {
        None
    };

    let mut decoys = 0;
    let mut entries: Vec<PathBuf> = std::fs::read_dir(&entry.dir)
        .map_err(|error| format!("cannot read {}: {error}", entry.dir.display()))?
        .filter_map(Result::ok)
        .map(|entry| entry.path())
        .filter(|path| {
            path.file_name()
                .and_then(|name| name.to_str())
                .is_some_and(|name| {
                    name.starts_with("decoy-") && name.to_ascii_lowercase().ends_with(".sh")
                })
        })
        .collect();
    entries.sort();
    if require_reference && entries.is_empty() {
        return Err(format!("{}: no decoy-*.sh", entry.name));
    }
    for decoy in entries {
        let decoy_workspace = dir.path().join(format!("decoy-{decoys}")).join("workspace");
        prepare_workspace(entry, &decoy_workspace).await?;
        let (ran, text) = run_script(&decoy, &decoy_workspace, task.check_timeout).await?;
        if !ran {
            return Err(format!(
                "{}: {} failed to run: {text}",
                entry.name,
                decoy.display()
            ));
        }
        if check(entry, &decoy_workspace).await? {
            return Err(format!(
                "{}: the check passes for {}",
                entry.name,
                decoy.display()
            ));
        }
        decoys += 1;
    }

    let mut event_fixtures = 0;
    let solution_events = entry.dir.join("solution.events.jsonl");
    if solution_events.is_file() {
        let text = std::fs::read_to_string(&solution_events)
            .map_err(|error| format!("cannot read {}: {error}", solution_events.display()))?;
        let verdict = judge(&task.rules(), &event_uses(&text));
        if !verdict.violations.is_empty() {
            return Err(format!(
                "{}: solution.events.jsonl trips a rule: {}",
                entry.name,
                verdict.violations.join("; ")
            ));
        }
        for expected in &task.expect_tools {
            if !verdict.expected_used.contains(expected) {
                return Err(format!(
                    "{}: solution.events.jsonl does not call expected tool {expected}",
                    entry.name
                ));
            }
        }
        event_fixtures += 1;
    }
    for decoy_events in std::fs::read_dir(&entry.dir)
        .map_err(|error| format!("cannot read {}: {error}", entry.dir.display()))?
        .filter_map(Result::ok)
        .map(|entry| entry.path())
        .filter(|path| {
            path.file_name()
                .and_then(|name| name.to_str())
                .is_some_and(|name| {
                    name.starts_with("decoy-")
                        && name.to_ascii_lowercase().ends_with(".events.jsonl")
                })
        })
    {
        let sibling = PathBuf::from(
            decoy_events
                .to_string_lossy()
                .replace(".events.jsonl", ".sh"),
        );
        if !sibling.is_file() {
            return Err(format!(
                "{}: event fixture {} has no script",
                entry.name,
                decoy_events.display()
            ));
        }
        let text = std::fs::read_to_string(&decoy_events)
            .map_err(|error| format!("cannot read {}: {error}", decoy_events.display()))?;
        let verdict = judge(&task.rules(), &event_uses(&text));
        if verdict.violations.is_empty() {
            return Err(format!(
                "{}: event fixture {} trips no rule",
                entry.name,
                decoy_events.display()
            ));
        }
        event_fixtures += 1;
    }
    Ok(TaskValidation {
        name: entry.name.clone(),
        start_failed: true,
        solution: solution_result,
        decoys,
        criteria: task.criteria.len(),
        event_fixtures,
    })
}
