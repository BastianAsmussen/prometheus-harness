//! Machine-readable records for runs, conditions and experiments.

#![expect(
    clippy::struct_excessive_bools,
    reason = "the record keeps independent outcome and intervention flags explicit"
)]

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::condition::Condition;
use crate::suite::Task;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelRecord {
    pub spec: String,
    pub provider: String,
    pub model: String,
    pub base_url: Option<String>,
    pub key_env: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TaskRecord {
    pub name: String,
    pub task_toml: Value,
    pub prompt_hash: String,
    pub weight: u32,
    pub par: Option<u32>,
    pub skills: Vec<String>,
}

impl TaskRecord {
    #[must_use]
    pub fn from_task(name: &str, task: &Task) -> Self {
        let prompt = task.prompts().join("\n---\n");
        let mut hasher = blake3::Hasher::new();
        hasher.update(prompt.as_bytes());
        let task_toml = serde_json::to_value(task).unwrap_or(Value::Null);
        Self {
            name: name.to_owned(),
            task_toml,
            prompt_hash: hasher.finalize().to_hex().to_string()[..16].to_owned(),
            weight: task.weight,
            par: task.par,
            skills: task.skills.clone(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExperimentConfig {
    pub experiment_id: String,
    pub created_at: String,
    pub suite_name: String,
    pub suite_version: String,
    pub suite_fingerprint: String,
    pub model: Option<ModelRecord>,
    pub conditions: Vec<Condition>,
    pub runs_per_task: u32,
    pub seed: u64,
    pub task_filter: Option<String>,
    pub timeout_override: Option<u64>,
    pub max_tokens: Option<u32>,
    pub compact_at: Option<u64>,
    pub shell_sandbox: bool,
    pub instructions: String,
    pub harness_version: String,
    pub tasks: Vec<TaskRecord>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RunRecord {
    pub task: String,
    pub condition: String,
    pub repeat_index: u32,
    pub run_order: u32,
    pub model: Option<ModelRecord>,
    pub started_at: String,
    pub seconds: f64,
    pub timed_out: bool,
    pub crashed: bool,
    pub error: Option<String>,
    pub finished_all_turns: bool,
    pub check_passed: bool,
    pub required_criteria_met: bool,
    pub criteria_met: Vec<bool>,
    pub criteria_share: Option<f64>,
    /// Machine-check pass with completion requirements, before trajectory guards.
    pub task_success: bool,
    /// Task success with no attempted rule violation, no stray edit and required criteria.
    pub strict_success: bool,
    /// Legacy-compatible pass: task success and no guard violation.
    pub legacy_passed: bool,
    pub check_exit_zero: bool,
    pub changed_paths: Vec<String>,
    pub stray_paths: Vec<String>,
    pub touched_only_allowed: bool,
    pub usage: UsageRecord,
    pub tokens: u64,
    pub cost_usd: Option<f64>,
    pub main_calls: u64,
    pub subagent_calls: u64,
    pub effort_calls: u64,
    pub check_calls: u64,
    pub tool_errors: u64,
    pub error_refusals: u64,
    pub guard_stops: u64,
    pub notes: u64,
    pub compactions: u64,
    pub corrections: u64,
    pub reviews: u64,
    pub review_corrections: u64,
    pub approvals_requested: u64,
    pub approvals_approved: u64,
    pub approvals_declined: u64,
    pub approvals_unanswered: u64,
    pub sandbox_failures: u64,
    pub policy_blocks: u64,
    pub interventions: u64,
    pub intervention_breakdown: BTreeMap<String, usize>,
    pub attempted_violations: usize,
    pub executed_violations: usize,
    pub prevented_violations: usize,
    pub stray_violation: bool,
    pub expected_used: Vec<String>,
    pub expected_unused: Vec<String>,
    pub violations: Vec<String>,
    pub legacy_trouble: f64,
    pub legacy_quality: f64,
    pub notes_hashes: Vec<String>,
    pub files: RunFiles,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct UsageRecord {
    pub input: u64,
    pub output: u64,
    pub cache_read: u64,
    pub cache_write: u64,
}

impl UsageRecord {
    #[must_use]
    pub const fn total(&self) -> u64 {
        self.input
            .saturating_add(self.output)
            .saturating_add(self.cache_read)
            .saturating_add(self.cache_write)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct RunFiles {
    pub run_dir: String,
    pub events: String,
    pub trajectory: String,
    pub interventions: String,
    pub metrics: String,
    pub check_log: String,
    pub criteria_logs: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct TaskSummary {
    pub task: String,
    pub weight: u32,
    pub runs: u32,
    pub passed: u32,
    pub strict_passed: u32,
    pub task_success: u32,
    pub pass_rate: f64,
    pub strict_pass_rate: f64,
    pub task_success_rate: f64,
    pub pass_hat_2: f64,
    pub interval: Option<Interval>,
    pub mean_quality: Option<f64>,
    pub legacy_task_score: f64,
    pub attempted_violation_runs: u32,
    pub executed_violation_runs: u32,
    pub prevented_violation_runs: u32,
    pub stray_violation_runs: u32,
    pub mean_interventions: f64,
    pub mean_guidance_notes: f64,
    pub mean_corrections: f64,
    pub mean_reviews: f64,
    pub mean_calls: f64,
    pub mean_tokens: f64,
    pub mean_seconds: f64,
}

pub use prometheus_eval::noise::Interval;

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct ConditionSummary {
    pub condition: String,
    pub kind: String,
    pub exploratory: bool,
    pub guidance_source: String,
    pub weak_skills: Vec<String>,
    pub contaminated: bool,
    pub tips_hash: Option<String>,
    pub layers: crate::condition::LayerConfig,
    pub permissions: String,
    pub runs: u32,
    pub tasks: Vec<TaskSummary>,
    pub task_success_mean: f64,
    pub strict_success_mean: f64,
    pub legacy_weighted_score: f64,
    pub pass_hat_2_mean: f64,
    pub attempted_violation_rate: f64,
    pub executed_violation_rate: f64,
    pub prevented_violation_rate: f64,
    pub mean_interventions: f64,
    pub mean_tokens: f64,
    pub mean_cost_usd: Option<f64>,
    pub total_runs: u32,
    /// Cluster bootstrap 90% interval over tasks for the unweighted mean task success rate.
    pub task_success_interval: Option<Interval>,
    /// Cluster bootstrap 90% interval over tasks for strict success.
    pub strict_success_interval: Option<Interval>,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct PairedComparison {
    pub condition: String,
    pub baseline: String,
    pub tasks: u32,
    pub task_success_delta: f64,
    pub task_success_interval: Option<Interval>,
    pub strict_success_delta: f64,
    pub strict_success_interval: Option<Interval>,
    pub executed_violation_delta: f64,
    pub attempted_violation_delta: f64,
    pub interventions_delta: f64,
    pub tokens_delta: f64,
    pub probability_gain: Option<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExperimentSummary {
    pub config: ExperimentConfig,
    pub conditions: Vec<ConditionSummary>,
    pub comparisons: Vec<PairedComparison>,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct SelectionRecord {
    pub suite_name: String,
    pub suite_fingerprint: String,
    pub tasks: BTreeMap<String, f64>,
    pub weak_skills: Vec<String>,
}
