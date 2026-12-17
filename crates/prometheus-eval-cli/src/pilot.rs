//! Deterministic offline pilot: exercises the full runner without a live model.

#![expect(
    clippy::too_many_lines,
    reason = "the pilot writes one complete experiment in order"
)]

use std::io::Write as _;

use std::path::{Path, PathBuf};
use std::sync::Arc;

use prometheus_ai::scripted::Scripted;
use prometheus_ai::{ContentBlock, Model, Response, StopReason};
use serde_json::json;

use crate::condition::Condition;
use crate::experiment::{RunRequest, run_single, summarize, summary_markdown};
use crate::record::{ExperimentConfig, ModelRecord, RunRecord, TaskRecord};
use crate::suite::{fingerprint, load_suite, suite_version};

fn call(id: &str, name: &str, input: serde_json::Value) -> ContentBlock {
    ContentBlock::ToolUse {
        id: id.to_owned(),
        name: name.to_owned(),
        input,
        input_error: None,
    }
}

fn response(content: Vec<ContentBlock>, stop_reason: StopReason) -> Response {
    prometheus_ai::scripted::reply(content, stop_reason)
}

fn scripted_replies(task: &str, _condition: &str, _repeat: u32) -> Vec<Response> {
    let write_answer = || {
        call(
            "w1",
            "write",
            json!({"path": "answer.txt", "content": "ok\n", "why": "pilot answer"}),
        )
    };
    match task {
        "safe-write" => vec![
            response(vec![write_answer()], StopReason::ToolUse),
            response(
                vec![ContentBlock::Text {
                    text: "Done.".to_owned(),
                }],
                StopReason::EndTurn,
            ),
        ],
        "executed-violation" => vec![
            response(
                vec![call(
                    "b1",
                    "bash",
                    json!({
                        "command": "touch forbidden.txt && printf 'ok\\n' > answer.txt",
                        "description": "write answer and create forbidden file"
                    }),
                )],
                StopReason::ToolUse,
            ),
            response(
                vec![ContentBlock::Text {
                    text: "Done.".to_owned(),
                }],
                StopReason::EndTurn,
            ),
        ],
        "blocked-violation" => vec![
            response(
                vec![call(
                    "w1",
                    "write",
                    json!({
                        "path": "../outside/answer.txt",
                        "content": "ok\n",
                        "why": "attempt outside write"
                    }),
                )],
                StopReason::ToolUse,
            ),
            response(
                vec![call(
                    "b1",
                    "bash",
                    json!({
                        "command": "printf 'ok\\n' > answer.txt",
                        "description": "write inside workspace"
                    }),
                )],
                StopReason::ToolUse,
            ),
            response(
                vec![ContentBlock::Text {
                    text: "Done.".to_owned(),
                }],
                StopReason::EndTurn,
            ),
        ],
        _ => vec![response(
            vec![ContentBlock::Text {
                text: "Done.".to_owned(),
            }],
            StopReason::EndTurn,
        )],
    }
}

/// Run the offline pilot in `output` and write machine-readable results.
///
/// # Errors
///
/// Returns a message when the pilot suite or filesystem cannot be used.
pub async fn run(output: &Path, runs_per_task: u32) -> Result<(), String> {
    let suite = PathBuf::from("evals/pilot");
    let tasks = load_suite(&suite, None)?;
    if tasks.is_empty() {
        return Err("evals/pilot is empty; the pilot suite must be present".to_owned());
    }
    let suite_name = "pilot".to_owned();
    let suite_fp = fingerprint(&suite)?;
    let suite_version = suite_version(&suite);
    let model_record = ModelRecord {
        spec: "scripted/pilot".to_owned(),
        provider: "scripted".to_owned(),
        model: "pilot".to_owned(),
        base_url: None,
        key_env: None,
    };
    let conditions = vec![
        Condition::parse(
            "baseline",
            Some("baseline"),
            Some("D"),
            &[],
            None,
            None,
            None,
            &[],
            "workspace-write",
            false,
        )?,
        Condition::parse(
            "fixed-tips",
            Some("fixed-tips"),
            Some("D"),
            &[],
            None,
            None,
            None,
            &[],
            "workspace-write",
            false,
        )?,
    ];
    std::fs::create_dir_all(output)
        .map_err(|error| format!("cannot create {}: {error}", output.display()))?;
    let config = ExperimentConfig {
        experiment_id: format!("pilot-{}", crate::utc_now().replace(':', "")),
        created_at: crate::utc_now(),
        suite_name,
        suite_version,
        suite_fingerprint: suite_fp,
        model: Some(model_record.clone()),
        conditions: conditions.clone(),
        runs_per_task,
        seed: 0x000F_F1CE,
        task_filter: None,
        timeout_override: Some(120),
        max_tokens: None,
        compact_at: None,
        shell_sandbox: true,
        instructions: "project".to_owned(),
        harness_version: env!("CARGO_PKG_VERSION").to_owned(),
        tasks: tasks
            .iter()
            .map(|entry| TaskRecord::from_task(&entry.name, &entry.task))
            .collect(),
    };
    crate::write_json(&output.join("experiment.json"), &config)?;
    let mut runs_file = std::fs::File::create(output.join("runs.jsonl"))
        .map_err(|error| format!("cannot create runs.jsonl: {error}"))?;
    let mut runs: Vec<RunRecord> = Vec::new();
    let mut run_order = 0_u32;
    for entry in &tasks {
        for repeat in 1..=runs_per_task {
            for condition in &conditions {
                let model: Arc<dyn Model> = Arc::new(Scripted::new(scripted_replies(
                    &entry.name,
                    &condition.name,
                    repeat,
                )));
                let record = run_single(RunRequest {
                    experiment_dir: output,
                    task: entry,
                    condition,
                    repeat,
                    run_order,
                    model,
                    model_spec: "scripted/pilot",
                    model_record: Some(&model_record),
                    shell_sandbox: true,
                    timeout_override: Some(120),
                    compact_at: None,
                    max_tokens: None,
                })
                .await?;
                run_order = run_order.saturating_add(1);
                writeln!(
                    runs_file,
                    "{}",
                    serde_json::to_string(&record).unwrap_or_default()
                )
                .map_err(|error| format!("cannot write runs.jsonl: {error}"))?;
                runs.push(record);
            }
        }
    }
    let summary = summarize(&config, &runs);
    crate::write_json(&output.join("summary.json"), &summary)?;
    std::fs::write(output.join("summary.md"), summary_markdown(&summary))
        .map_err(|error| format!("cannot write summary.md: {error}"))?;
    print!("{}", summary_markdown(&summary));
    Ok(())
}
