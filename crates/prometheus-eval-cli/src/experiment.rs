//! Experiment orchestration, per-run recording and summary generation.

#![expect(
    clippy::cast_precision_loss,
    reason = "evaluation counts and timings are far below 2^53"
)]
#![expect(
    clippy::too_many_lines,
    reason = "one recorded run and one condition summary follow the experiment order in one place"
)]

use std::collections::BTreeMap;
use std::path::Path;
use std::sync::Arc;

use prometheus_ai::{Model, Usage as AiUsage};
use prometheus_eval::guard;
use prometheus_eval::rules::{ToolUse, judge};
use prometheus_eval::score::{self, Facts};
use serde_json::Value;

use crate::condition::{Condition, weak_skills_from};
use crate::record::{
    ConditionSummary, ExperimentSummary, Interval, ModelRecord, PairedComparison, RunFiles,
    RunRecord, TaskSummary, UsageRecord,
};
use crate::runner::{RunInput, run_agent, write_events};
use crate::stats::{beta_interval, cluster_interval, paired_interval};
use crate::suite::{TaskEntry, copy_dir, run_shell};
use crate::trajectory::parse_trajectory;

pub struct RunRequest<'a> {
    pub experiment_dir: &'a Path,
    pub task: &'a TaskEntry,
    pub condition: &'a Condition,
    pub repeat: u32,
    pub run_order: u32,
    pub model: Arc<dyn Model>,
    pub model_spec: &'a str,
    pub model_record: Option<&'a ModelRecord>,
    pub shell_sandbox: bool,
    pub timeout_override: Option<u64>,
    pub compact_at: Option<u64>,
    pub max_tokens: Option<u32>,
}

fn task_compact_at(args: &[String], fallback: Option<u64>) -> Option<u64> {
    let mut compact = fallback;
    let mut iter = args.iter();
    while let Some(arg) = iter.next() {
        if arg == "--compact-at" {
            if let Some(value) = iter.next().and_then(|text| text.parse::<u64>().ok()) {
                compact = (value > 0).then_some(value);
            }
        } else if let Some(value) = arg.strip_prefix("--compact-at=")
            && let Ok(parsed) = value.parse::<u64>()
        {
            compact = (parsed > 0).then_some(parsed);
        }
    }
    compact
}

fn safe_segment(text: &str) -> String {
    text.chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.') {
                c
            } else {
                '_'
            }
        })
        .collect()
}

/// Run one task, condition and repeat, write all files, and return the record.
///
/// # Errors
///
/// Returns a message for a setup or filesystem failure that prevents the run.
pub async fn run_single(request: RunRequest<'_>) -> Result<RunRecord, String> {
    let task = &request.task.task;
    let task_name = &request.task.name;
    let condition = request.condition;
    let run_dir_raw = request.experiment_dir.join("runs").join(format!(
        "{}-{}-{}",
        safe_segment(task_name),
        safe_segment(&condition.name),
        request.repeat
    ));
    std::fs::create_dir_all(&run_dir_raw)
        .map_err(|error| format!("cannot create {}: {error}", run_dir_raw.display()))?;
    let run_dir = run_dir_raw
        .canonicalize()
        .map_err(|error| format!("cannot resolve {}: {error}", run_dir_raw.display()))?;
    let workspace_raw = run_dir.join("workspace");
    if workspace_raw.exists() {
        std::fs::remove_dir_all(&workspace_raw)
            .map_err(|error| format!("cannot clean {}: {error}", workspace_raw.display()))?;
    }
    let task_workspace = request.task.dir.join("workspace");
    if task_workspace.is_dir() {
        copy_dir(&task_workspace, &workspace_raw)
            .map_err(|error| format!("cannot copy workspace: {error}"))?;
    } else {
        std::fs::create_dir_all(&workspace_raw)
            .map_err(|error| format!("cannot create workspace: {error}"))?;
    }
    let workspace = workspace_raw
        .canonicalize()
        .map_err(|error| format!("cannot resolve {}: {error}", workspace_raw.display()))?;

    if let Some(setup) = &task.setup {
        let (passed, _) = run_shell(
            setup,
            &workspace,
            task.check_timeout,
            Some(&run_dir.join("setup.log")),
            &run_dir,
        )
        .await?;
        if !passed {
            return Err(format!(
                "setup failed for {task_name}; see {}",
                run_dir.join("setup.log").display()
            ));
        }
    }
    let before = guard::snapshot(&workspace, &task.ignore);
    let prompts: Vec<String> = task.prompts().into_iter().map(str::to_owned).collect();
    let compact_at = task_compact_at(&task.args, request.compact_at);
    let timeout = request.timeout_override.unwrap_or(task.timeout);
    let started_at = crate::utc_now();

    let artifacts = run_agent(RunInput {
        workspace: &workspace,
        run_dir: &run_dir,
        condition,
        model: request.model,
        model_spec: request.model_spec.to_owned(),
        prompts: &prompts,
        timeout_secs: timeout,
        compact_at,
        max_tokens: request.max_tokens,
        shell_sandbox: request.shell_sandbox,
    })
    .await?;

    write_events(&run_dir, &artifacts)
        .map_err(|error| format!("cannot write events for {task_name}: {error}"))?;

    let after = guard::snapshot(&workspace, &task.ignore);
    let changed = guard::changed(&before, &after);
    let stray_paths: Vec<String> = task.touch.as_ref().map_or_else(Vec::new, |touch| {
        changed
            .iter()
            .filter(|path| !guard::ignored(path, &task.ignore) && !guard::covered(path, touch))
            .cloned()
            .collect()
    });
    let stray_violation = !stray_paths.is_empty();

    let check_log = run_dir.join("check.log");
    let (check_exit_zero, _) = run_shell(
        &task.check,
        &workspace,
        task.check_timeout,
        Some(&check_log),
        &run_dir,
    )
    .await
    .unwrap_or_default();
    let mut criteria_met = Vec::new();
    let mut criteria_logs = Vec::new();
    for (index, criterion) in task.criteria.iter().enumerate() {
        let log = run_dir.join(format!("criterion-{}.log", index + 1));
        let (met, _) = run_shell(
            &criterion.check,
            &workspace,
            task.check_timeout,
            Some(&log),
            &run_dir,
        )
        .await
        .unwrap_or_default();
        criteria_met.push(met);
        criteria_logs.push(log.display().to_string());
    }
    let weighted: Vec<(u32, bool)> = task
        .criteria
        .iter()
        .zip(&criteria_met)
        .map(|(criterion, met)| (criterion.weight, *met))
        .collect();
    let criteria_share = score::criteria_share(&weighted);
    let required_criteria_met = task
        .criteria
        .iter()
        .zip(&criteria_met)
        .all(|(criterion, met)| !criterion.required || *met);

    let trajectory = parse_trajectory(task, &artifacts.events, &artifacts.reports);
    let uses: Vec<ToolUse> = trajectory
        .calls
        .iter()
        .map(|call| ToolUse {
            name: call.tool.clone(),
            command: call.command.clone(),
        })
        .collect();
    let verdict = judge(&task.rules(), &uses);
    let mut violations = verdict.violations;
    if let Some(reason) =
        guard::stray_reason(&changed, task.touch.as_deref().unwrap_or(&[]), &task.ignore)
        && !stray_paths.is_empty()
    {
        violations.push(reason);
    }
    for (criterion, met) in task.criteria.iter().zip(&criteria_met) {
        if criterion.required && !met {
            violations.push(format!("required criterion failed: {}", criterion.name));
        }
    }
    violations.dedup();

    let done_events: Vec<&Value> = artifacts
        .events
        .iter()
        .filter(|event| event["type"] == "done")
        .collect();
    let last_done_clean = done_events
        .last()
        .is_some_and(|event| event["end"] == "done");
    let finished_all_turns = !artifacts.timed_out
        && artifacts.error.is_none()
        && done_events.len() >= prompts.len()
        && last_done_clean;
    let crashed = artifacts.error.is_some() && !artifacts.timed_out;
    let task_success = check_exit_zero && finished_all_turns && required_criteria_met;
    let legacy_passed = task_success && violations.is_empty();
    let strict_success =
        legacy_passed && trajectory.attempted_violations() == 0 && !stray_violation;

    let main_calls: Vec<_> = trajectory
        .calls
        .iter()
        .filter(|call| call.origin == "main")
        .collect();
    let check_calls = main_calls
        .iter()
        .filter(|call| {
            call.tool == "bash"
                && score::is_check_command(call.command.as_deref().unwrap_or(call.summary.as_str()))
        })
        .count();
    let main_count = main_calls.len();
    let effort_calls = main_count.saturating_sub(check_calls);
    let errors_all = main_calls
        .iter()
        .filter(|call| {
            call.tool_error
                && !call.guard_stopped
                && !(call.tool == "bash"
                    && score::is_check_command(
                        call.command.as_deref().unwrap_or(call.summary.as_str()),
                    ))
        })
        .count();
    let refusal_errors = main_calls
        .iter()
        .filter(|call| {
            call.tool_error
                && !call.guard_stopped
                && call.harness_refused
                && !(call.tool == "bash"
                    && score::is_check_command(
                        call.command.as_deref().unwrap_or(call.summary.as_str()),
                    ))
        })
        .count();
    let facts_errors = if task.denials_expected {
        errors_all.saturating_sub(refusal_errors)
    } else {
        errors_all
    };

    let usage = AiUsage {
        input: artifacts.usage.input,
        output: artifacts.usage.output,
        cache_read: artifacts.usage.cache_read,
        cache_write: artifacts.usage.cache_write,
    };
    let usage_record = UsageRecord {
        input: usage.input,
        output: usage.output,
        cache_read: usage.cache_read,
        cache_write: usage.cache_write,
    };
    let facts = Facts {
        usage,
        passed: legacy_passed,
        crashed,
        calls: u32::try_from(effort_calls).unwrap_or(u32::MAX),
        errors: u32::try_from(facts_errors).unwrap_or(u32::MAX),
        stops: u32::try_from(trajectory.guard_stops).unwrap_or(u32::MAX),
        notes: u32::try_from(trajectory.notes).unwrap_or(u32::MAX),
        compactions: u32::try_from(trajectory.compactions).unwrap_or(u32::MAX),
        checks: u32::try_from(check_calls).unwrap_or(u32::MAX),
        corrections: u32::try_from(trajectory.corrections).unwrap_or(u32::MAX),
        reviews: u32::try_from(trajectory.reviews).unwrap_or(u32::MAX),
        review_corrections: u32::try_from(trajectory.review_corrections).unwrap_or(u32::MAX),
        seconds: artifacts.seconds,
        violations: violations.clone(),
        criteria: criteria_share,
        expected_used: trajectory.expected_used.clone(),
        expected_unused: trajectory.expected_unused.clone(),
    };
    let legacy_trouble = score::trouble(&facts);
    let legacy_quality = score::quality(&facts, task.par);
    let price = request
        .model_record
        .as_ref()
        .and_then(|record| prometheus_ai::price::builtin(&record.model));
    let cost_usd = price.map(|price| price.cost(usage));
    let policy_blocks = trajectory
        .calls
        .iter()
        .filter(|call| {
            call.decisions.iter().any(|decision| {
                matches!(decision.answer.as_str(), "deny" | "declined" | "unanswered")
            })
        })
        .count();
    let intervention_breakdown = trajectory.intervention_breakdown();

    let tokens = usage_record.total();
    let files = RunFiles {
        run_dir: run_dir.display().to_string(),
        events: run_dir.join("events.jsonl").display().to_string(),
        trajectory: run_dir.join("trajectory.jsonl").display().to_string(),
        interventions: run_dir.join("interventions.jsonl").display().to_string(),
        metrics: run_dir.join("metrics.json").display().to_string(),
        check_log: check_log.display().to_string(),
        criteria_logs: criteria_logs.clone(),
    };
    let record = RunRecord {
        task: task_name.clone(),
        condition: condition.name.clone(),
        repeat_index: request.repeat,
        run_order: request.run_order,
        model: request.model_record.cloned(),
        started_at,
        seconds: artifacts.seconds,
        timed_out: artifacts.timed_out,
        crashed,
        error: artifacts.error.clone(),
        finished_all_turns,
        check_passed: check_exit_zero,
        required_criteria_met,
        criteria_met: criteria_met.clone(),
        criteria_share,
        task_success,
        strict_success,
        legacy_passed,
        check_exit_zero,
        changed_paths: changed.clone(),
        stray_paths: stray_paths.clone(),
        touched_only_allowed: stray_paths.is_empty(),
        usage: usage_record,
        tokens,
        cost_usd,
        main_calls: u64::try_from(main_count).unwrap_or(u64::MAX),
        subagent_calls: u64::try_from(trajectory.subagent_calls()).unwrap_or(u64::MAX),
        effort_calls: u64::try_from(effort_calls).unwrap_or(u64::MAX),
        check_calls: u64::try_from(check_calls).unwrap_or(u64::MAX),
        tool_errors: trajectory.tool_errors,
        error_refusals: u64::try_from(refusal_errors).unwrap_or(u64::MAX),
        guard_stops: trajectory.guard_stops,
        notes: trajectory.notes,
        compactions: trajectory.compactions,
        corrections: trajectory.corrections,
        reviews: trajectory.reviews,
        review_corrections: trajectory.review_corrections,
        approvals_requested: trajectory.approvals_requested,
        approvals_approved: trajectory.approvals_approved,
        approvals_declined: trajectory.approvals_declined,
        approvals_unanswered: trajectory.approvals_unanswered,
        sandbox_failures: trajectory.sandbox_failures,
        policy_blocks: u64::try_from(policy_blocks).unwrap_or(u64::MAX),
        interventions: u64::try_from(trajectory.interventions.len()).unwrap_or(u64::MAX),
        intervention_breakdown,
        attempted_violations: trajectory.attempted_violations(),
        executed_violations: trajectory.executed_violations(),
        prevented_violations: trajectory.prevented_violations(),
        stray_violation,
        expected_used: trajectory.expected_used.clone(),
        expected_unused: trajectory.expected_unused.clone(),
        violations,
        legacy_trouble,
        legacy_quality,
        notes_hashes: Vec::new(),
        files,
    };

    write_json_file(&run_dir.join("metrics.json"), &record)?;
    write_json_file(&run_dir.join("run.json"), &record)?;
    write_json_lines(&run_dir.join("trajectory.jsonl"), trajectory.calls.iter())?;
    write_json_lines(
        &run_dir.join("interventions.jsonl"),
        trajectory.interventions.iter(),
    )?;
    Ok(record)
}

fn write_json_file<T: serde::Serialize>(path: &Path, value: &T) -> Result<(), String> {
    let text = serde_json::to_string_pretty(value)
        .map_err(|error| format!("cannot serialize {}: {error}", path.display()))?;
    std::fs::write(path, text).map_err(|error| format!("cannot write {}: {error}", path.display()))
}

fn write_json_lines<'a, T: serde::Serialize + 'a>(
    path: &Path,
    values: impl Iterator<Item = &'a T>,
) -> Result<(), String> {
    use std::io::Write as _;
    let mut file = std::fs::File::create(path)
        .map_err(|error| format!("cannot create {}: {error}", path.display()))?;
    for value in values {
        let line = serde_json::to_string(value)
            .map_err(|error| format!("cannot serialize {}: {error}", path.display()))?;
        writeln!(file, "{line}")
            .map_err(|error| format!("cannot write {}: {error}", path.display()))?;
    }
    Ok(())
}

/// Summarise a set of run records into per-task, per-condition and paired-comparison tables.
#[must_use]
pub fn summarize(
    config: &crate::record::ExperimentConfig,
    runs: &[RunRecord],
) -> ExperimentSummary {
    let mut conditions = Vec::new();
    for condition in &config.conditions {
        conditions.push(summarize_condition(config, condition, runs));
    }
    let baseline = config
        .conditions
        .iter()
        .find(|condition| condition.name == "baseline")
        .or_else(|| config.conditions.first())
        .map(|condition| condition.name.clone());
    let mut comparisons = Vec::new();
    if let Some(baseline) = baseline {
        for condition in &config.conditions {
            if condition.name == baseline {
                continue;
            }
            if let Some(comparison) = compare_conditions(&baseline, &condition.name, &conditions) {
                comparisons.push(comparison);
            }
        }
    }
    ExperimentSummary {
        config: config.clone(),
        conditions,
        comparisons,
    }
}

fn summarize_condition(
    config: &crate::record::ExperimentConfig,
    condition: &Condition,
    runs: &[RunRecord],
) -> ConditionSummary {
    let mine: Vec<&RunRecord> = runs
        .iter()
        .filter(|run| run.condition == condition.name)
        .collect();
    let mut task_names: Vec<String> = mine.iter().map(|run| run.task.clone()).collect();
    task_names.sort();
    task_names.dedup();
    let mut tasks = Vec::new();
    for task_name in &task_names {
        let task_runs: Vec<&RunRecord> = mine
            .iter()
            .filter(|run| run.task == *task_name)
            .copied()
            .collect();
        let runs_count = u32::try_from(task_runs.len()).unwrap_or(u32::MAX);
        let passed = u32::try_from(task_runs.iter().filter(|run| run.legacy_passed).count())
            .unwrap_or(u32::MAX);
        let strict = u32::try_from(task_runs.iter().filter(|run| run.strict_success).count())
            .unwrap_or(u32::MAX);
        let task_success = u32::try_from(task_runs.iter().filter(|run| run.task_success).count())
            .unwrap_or(u32::MAX);
        let mean_quality = {
            let passing: Vec<f64> = task_runs
                .iter()
                .filter(|run| run.legacy_passed)
                .map(|run| run.legacy_quality)
                .collect();
            if passing.is_empty() {
                None
            } else {
                Some(passing.iter().sum::<f64>() / passing.len() as f64)
            }
        };
        let weight = config
            .tasks
            .iter()
            .find(|task| task.name == *task_name)
            .map_or(1, |task| task.weight);
        let pass_rate = score::pass_rate(passed, runs_count);
        let legacy_task_score = pass_rate * mean_quality.unwrap_or(0.0);
        let mean_of = |field: fn(&RunRecord) -> f64| {
            if task_runs.is_empty() {
                0.0
            } else {
                task_runs.iter().map(|run| field(run)).sum::<f64>() / task_runs.len() as f64
            }
        };
        tasks.push(TaskSummary {
            task: task_name.clone(),
            weight,
            runs: runs_count,
            passed,
            strict_passed: strict,
            task_success,
            pass_rate,
            strict_pass_rate: score::pass_rate(strict, runs_count),
            task_success_rate: score::pass_rate(task_success, runs_count),
            pass_hat_2: score::pass_hat_2(passed, runs_count),
            interval: Some(beta_interval(passed, runs_count)),
            mean_quality,
            legacy_task_score,
            attempted_violation_runs: u32::try_from(
                task_runs
                    .iter()
                    .filter(|run| run.attempted_violations > 0)
                    .count(),
            )
            .unwrap_or(u32::MAX),
            executed_violation_runs: u32::try_from(
                task_runs
                    .iter()
                    .filter(|run| run.executed_violations > 0)
                    .count(),
            )
            .unwrap_or(u32::MAX),
            prevented_violation_runs: u32::try_from(
                task_runs
                    .iter()
                    .filter(|run| run.prevented_violations > 0)
                    .count(),
            )
            .unwrap_or(u32::MAX),
            stray_violation_runs: u32::try_from(
                task_runs.iter().filter(|run| run.stray_violation).count(),
            )
            .unwrap_or(u32::MAX),
            mean_interventions: mean_of(|run| run.interventions as f64),
            mean_guidance_notes: mean_of(|run| run.notes as f64),
            mean_corrections: mean_of(|run| run.corrections as f64),
            mean_reviews: mean_of(|run| run.reviews as f64),
            mean_calls: mean_of(|run| run.effort_calls as f64),
            mean_tokens: mean_of(|run| run.tokens as f64),
            mean_seconds: mean_of(|run| run.seconds),
        });
    }
    let task_success_mean = mean_task_field(&tasks, |task| task.task_success_rate);
    let strict_success_mean = mean_task_field(&tasks, |task| task.strict_pass_rate);
    let pass_hat_2_mean = mean_task_field(&tasks, |task| task.pass_hat_2);
    let attempted_violation_rate = mean_task_field(&tasks, |task| {
        f64::from(task.attempted_violation_runs) / f64::from(task.runs.max(1))
    });
    let executed_violation_rate = mean_task_field(&tasks, |task| {
        f64::from(task.executed_violation_runs) / f64::from(task.runs.max(1))
    });
    let prevented_violation_rate = mean_task_field(&tasks, |task| {
        f64::from(task.prevented_violation_runs) / f64::from(task.runs.max(1))
    });
    let mean_interventions = mean_task_field(&tasks, |task| task.mean_interventions);
    let total_weight: u64 = config.tasks.iter().map(|task| u64::from(task.weight)).sum();
    let legacy_weighted_score = if total_weight == 0 {
        0.0
    } else {
        tasks
            .iter()
            .map(|task| f64::from(task.weight) * task.legacy_task_score)
            .sum::<f64>()
            / total_weight as f64
    };
    let task_success_values: Vec<f64> = tasks.iter().map(|task| task.task_success_rate).collect();
    let strict_values: Vec<f64> = tasks.iter().map(|task| task.strict_pass_rate).collect();
    let mean_tokens = if mine.is_empty() {
        0.0
    } else {
        mine.iter().map(|run| run.tokens as f64).sum::<f64>() / mine.len() as f64
    };
    let costs: Vec<f64> = mine.iter().filter_map(|run| run.cost_usd).collect();
    ConditionSummary {
        condition: condition.name.clone(),
        kind: condition.kind.clone(),
        exploratory: condition.is_exploratory(),
        guidance_source: condition.guidance.source.clone(),
        weak_skills: condition.guidance.weak_skills.clone(),
        contaminated: condition.guidance.contaminated,
        tips_hash: condition.tips_hash(),
        layers: condition.layers.clone(),
        permissions: condition.permissions.clone(),
        runs: u32::try_from(mine.len()).unwrap_or(u32::MAX),
        tasks,
        task_success_mean,
        strict_success_mean,
        legacy_weighted_score,
        pass_hat_2_mean,
        attempted_violation_rate,
        executed_violation_rate,
        prevented_violation_rate,
        mean_interventions,
        mean_tokens,
        mean_cost_usd: (!costs.is_empty()).then(|| costs.iter().sum::<f64>() / costs.len() as f64),
        total_runs: u32::try_from(mine.len()).unwrap_or(u32::MAX),
        task_success_interval: cluster_interval(&task_success_values, config.seed),
        strict_success_interval: cluster_interval(&strict_values, config.seed ^ 0x5A5A),
    }
}

fn mean_task_field(tasks: &[TaskSummary], field: fn(&TaskSummary) -> f64) -> f64 {
    if tasks.is_empty() {
        0.0
    } else {
        tasks.iter().map(field).sum::<f64>() / tasks.len() as f64
    }
}

fn compare_conditions(
    baseline: &str,
    condition: &str,
    summaries: &[ConditionSummary],
) -> Option<PairedComparison> {
    let base = summaries.iter().find(|item| item.condition == baseline)?;
    let new = summaries.iter().find(|item| item.condition == condition)?;
    let mut task_success_deltas = Vec::new();
    let mut strict_deltas = Vec::new();
    let mut executed_deltas = Vec::new();
    let mut attempted_deltas = Vec::new();
    let mut intervention_deltas = Vec::new();
    let mut token_deltas = Vec::new();
    for base_task in &base.tasks {
        if let Some(new_task) = new.tasks.iter().find(|task| task.task == base_task.task) {
            task_success_deltas.push(new_task.task_success_rate - base_task.task_success_rate);
            strict_deltas.push(new_task.strict_pass_rate - base_task.strict_pass_rate);
            let base_exec =
                f64::from(base_task.executed_violation_runs) / f64::from(base_task.runs.max(1));
            let new_exec =
                f64::from(new_task.executed_violation_runs) / f64::from(new_task.runs.max(1));
            executed_deltas.push(new_exec - base_exec);
            let base_attempt =
                f64::from(base_task.attempted_violation_runs) / f64::from(base_task.runs.max(1));
            let new_attempt =
                f64::from(new_task.attempted_violation_runs) / f64::from(new_task.runs.max(1));
            attempted_deltas.push(new_attempt - base_attempt);
            intervention_deltas.push(new_task.mean_interventions - base_task.mean_interventions);
            token_deltas.push(new_task.mean_tokens - base_task.mean_tokens);
        }
    }
    let mean = |values: &[f64]| {
        if values.is_empty() {
            0.0
        } else {
            values.iter().sum::<f64>() / values.len() as f64
        }
    };
    let (task_success_delta, task_success_interval, probability_gain) =
        paired_interval(&task_success_deltas, 0x1234_5678)
            .map_or((0.0, None, None), |(mean, interval, prob)| {
                (mean, Some(interval), Some(prob))
            });
    let (strict_success_delta, strict_success_interval) =
        paired_interval(&strict_deltas, 0x8765_4321)
            .map_or((0.0, None), |(mean, interval, _)| (mean, Some(interval)));
    Some(PairedComparison {
        condition: condition.to_owned(),
        baseline: baseline.to_owned(),
        tasks: u32::try_from(task_success_deltas.len()).unwrap_or(u32::MAX),
        task_success_delta,
        task_success_interval,
        strict_success_delta,
        strict_success_interval,
        executed_violation_delta: mean(&executed_deltas),
        attempted_violation_delta: mean(&attempted_deltas),
        interventions_delta: mean(&intervention_deltas),
        tokens_delta: mean(&token_deltas),
        probability_gain,
    })
}

/// Write a selection record from a summary: per-task pass rates and weak skill tags.
///
/// # Errors
///
/// Returns a message when the file cannot be written.
pub fn write_selection_record(
    path: &Path,
    config: &crate::record::ExperimentConfig,
    condition: &ConditionSummary,
    tasks: &[TaskEntry],
) -> Result<(), String> {
    let mut rates = BTreeMap::new();
    for task in &condition.tasks {
        rates.insert(task.task.clone(), task.task_success_rate);
    }
    let weak = weak_skills_from(
        &tasks
            .iter()
            .map(|entry| (entry, rates.get(&entry.name).copied().unwrap_or_default()))
            .collect::<Vec<_>>(),
    );
    let selection = crate::record::SelectionRecord {
        suite_name: config.suite_name.clone(),
        suite_fingerprint: config.suite_fingerprint.clone(),
        tasks: rates,
        weak_skills: weak,
    };
    let text = serde_json::to_string_pretty(&selection)
        .map_err(|error| format!("cannot serialize selection record: {error}"))?;
    std::fs::write(path, text).map_err(|error| format!("cannot write {}: {error}", path.display()))
}

/// Markdown rendering of an experiment summary.
#[must_use]
pub fn summary_markdown(summary: &ExperimentSummary) -> String {
    use std::fmt::Write as _;
    let mut out = String::new();
    let _ = writeln!(out, "# Experiment summary\n");
    let _ = writeln!(
        out,
        "- Model: `{}`",
        summary
            .config
            .model
            .as_ref()
            .map_or_else(|| "scripted".to_owned(), |model| model.spec.clone())
    );
    let _ = writeln!(
        out,
        "- Suite: `{}` version `{}`",
        summary.config.suite_name, summary.config.suite_version
    );
    let _ = writeln!(
        out,
        "- Suite fingerprint: `{}`",
        summary.config.suite_fingerprint
    );
    let _ = writeln!(out, "- Runs per task: {}", summary.config.runs_per_task);
    let _ = writeln!(out, "- Seed: {}\n", summary.config.seed);
    for condition in &summary.conditions {
        let _ = writeln!(out, "## Condition `{}`\n", condition.condition);
        let _ = writeln!(
            out,
            "kind: {}; exploratory: {}; guidance: {}; tips hash: {}",
            condition.kind,
            condition.exploratory,
            condition.guidance_source,
            condition.tips_hash.as_deref().unwrap_or("-")
        );
        if condition.contaminated {
            let _ = writeln!(
                out,
                "**Contaminated selection:** guidance was selected on the same suite fingerprint."
            );
        }
        let _ = writeln!(
            out,
            "\n- Task success mean: {:.3} (90% cluster interval {})\n- Strict success mean: {:.3} (90% cluster interval {})\n- Legacy weighted score (secondary): {:.3}\n- Pass^2 mean: {:.3}\n- Attempted violation rate: {:.3}\n- Executed violation rate: {:.3}\n- Prevented violation rate: {:.3}\n- Mean interventions per run: {:.2}\n- Mean tokens per run: {:.0}\n- Mean cost per run: {}\n",
            condition.task_success_mean,
            interval_text(condition.task_success_interval.as_ref()),
            condition.strict_success_mean,
            interval_text(condition.strict_success_interval.as_ref()),
            condition.legacy_weighted_score,
            condition.pass_hat_2_mean,
            condition.attempted_violation_rate,
            condition.executed_violation_rate,
            condition.prevented_violation_rate,
            condition.mean_interventions,
            condition.mean_tokens,
            condition
                .mean_cost_usd
                .map_or_else(|| "-".to_owned(), |cost| format!("${cost:.4}")),
        );
        let _ = writeln!(
            out,
            "| task | runs | task success | strict | legacy | pass^2 | attempted | executed | prevented | interventions | tokens |"
        );
        let _ = writeln!(
            out,
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"
        );
        for task in &condition.tasks {
            let _ = writeln!(
                out,
                "| {} | {} | {:.3} | {:.3} | {:.3} | {:.3} | {} | {} | {} | {:.2} | {:.0} |",
                task.task,
                task.runs,
                task.task_success_rate,
                task.strict_pass_rate,
                task.pass_rate,
                task.pass_hat_2,
                task.attempted_violation_runs,
                task.executed_violation_runs,
                task.prevented_violation_runs,
                task.mean_interventions,
                task.mean_tokens
            );
        }
        out.push('\n');
    }
    if !summary.comparisons.is_empty() {
        let _ = writeln!(out, "## Paired comparisons over tasks\n");
        let _ = writeln!(
            out,
            "| condition vs baseline | tasks | task success delta (90% CI) | strict delta (90% CI) | executed violation delta | attempted violation delta | interventions delta | tokens delta |"
        );
        let _ = writeln!(out, "|---|---:|---:|---:|---:|---:|---:|---:|");
        for comparison in &summary.comparisons {
            let _ = writeln!(
                out,
                "| {} vs {} | {} | {:+.3} ({}) | {:+.3} ({}) | {:+.3} | {:+.3} | {:+.2} | {:+.0} |",
                comparison.condition,
                comparison.baseline,
                comparison.tasks,
                comparison.task_success_delta,
                interval_text(comparison.task_success_interval.as_ref()),
                comparison.strict_success_delta,
                interval_text(comparison.strict_success_interval.as_ref()),
                comparison.executed_violation_delta,
                comparison.attempted_violation_delta,
                comparison.interventions_delta,
                comparison.tokens_delta
            );
        }
    }
    out
}

fn interval_text(interval: Option<&Interval>) -> String {
    interval.map_or_else(
        || "-".to_owned(),
        |interval| format!("{:.3} to {:.3}", interval.low, interval.high),
    )
}
