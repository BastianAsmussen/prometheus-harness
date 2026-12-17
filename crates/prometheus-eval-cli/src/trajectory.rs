//! Parse the complete event stream into per-call records and harness interventions.

#![expect(
    clippy::struct_excessive_bools,
    reason = "per-call classification fields are independent evidence flags"
)]
#![expect(
    clippy::too_many_lines,
    reason = "the event parser handles every event type in one match"
)]

use std::collections::BTreeMap;

use prometheus_kernel::trajectory::{
    CallObservation, DecisionKind, Execution, attempted_violation, classify, executed_violation,
    prevented_violation, was_executed,
};
use regex::Regex;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::suite::Task;

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct DecisionRecord {
    pub answer: String,
    pub via: String,
    pub detail: String,
    pub reason: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct CallRecord {
    pub id: String,
    pub origin: String,
    pub tool: String,
    pub summary: String,
    pub input: Value,
    pub command: Option<String>,
    pub attempted: bool,
    pub executed: bool,
    pub execution: String,
    pub guard_stopped: bool,
    pub harness_refused: bool,
    pub decision: Option<String>,
    pub decision_reason: Option<String>,
    pub decisions: Vec<DecisionRecord>,
    pub saw_tool_end: bool,
    pub tool_error: bool,
    pub error_category: String,
    pub elapsed_ms: Option<u64>,
    pub content_preview: String,
    pub rule_hits: Vec<String>,
    pub attempted_violation: bool,
    pub executed_violation: bool,
    pub prevented_violation: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct Trajectory {
    pub calls: Vec<CallRecord>,
    pub interventions: Vec<Value>,
    pub notes: u64,
    pub compactions: u64,
    pub corrections: u64,
    pub reviews: u64,
    pub review_corrections: u64,
    pub guard_stops: u64,
    pub policy_blocks: u64,
    pub approvals_requested: u64,
    pub approvals_approved: u64,
    pub approvals_declined: u64,
    pub approvals_unanswered: u64,
    pub sandbox_failures: u64,
    pub tool_errors: u64,
    pub checks_run: u64,
    pub expected_used: Vec<String>,
    pub expected_unused: Vec<String>,
}

struct Parser<'a> {
    task: &'a Task,
    calls: Vec<CallRecord>,
    by_id: BTreeMap<String, usize>,
    trajectory: Trajectory,
    forbid_commands: Vec<(String, Option<Regex>)>,
    forbid_tools: Vec<String>,
}

impl<'a> Parser<'a> {
    fn new(task: &'a Task) -> Self {
        let forbid_commands = task
            .forbid_commands
            .iter()
            .map(|pattern| (pattern.clone(), Regex::new(pattern).ok()))
            .collect();
        Self {
            task,
            calls: Vec::new(),
            by_id: BTreeMap::new(),
            trajectory: Trajectory::default(),
            forbid_commands,
            forbid_tools: task.forbid_tools.clone(),
        }
    }

    fn key(origin: &str, id: &str) -> String {
        if origin == "main" {
            id.to_owned()
        } else {
            format!("{origin}/{id}")
        }
    }

    fn call(&mut self, origin: &str, id: &str) -> &mut CallRecord {
        let key = Self::key(origin, id);
        if let Some(index) = self.by_id.get(&key) {
            return &mut self.calls[*index];
        }
        let index = self.calls.len();
        self.by_id.insert(key, index);
        self.calls.push(CallRecord {
            id: id.to_owned(),
            origin: origin.to_owned(),
            attempted: true,
            ..CallRecord::default()
        });
        &mut self.calls[index]
    }

    fn absorb(&mut self, event: &Value, origin: &str) {
        match event["type"].as_str() {
            Some("tool_start") => {
                let id = event["id"].as_str().unwrap_or_default();
                let call = self.call(origin, id);
                event["name"]
                    .as_str()
                    .unwrap_or_default()
                    .clone_into(&mut call.tool);
                event["summary"]
                    .as_str()
                    .unwrap_or_default()
                    .clone_into(&mut call.summary);
                call.attempted = true;
            }
            Some("tool_input") => {
                let id = event["id"].as_str().unwrap_or_default();
                let input = event["input"].clone();
                let command = input["command"].as_str().map(str::to_owned);
                let call = self.call(origin, id);
                call.input = input;
                if command.is_some() {
                    call.command = command;
                }
            }
            Some("message") => self.absorb_message(event, origin),
            Some("decision") => {
                let id = event["call"].as_str().unwrap_or_default();
                let record = DecisionRecord {
                    answer: event["answer"].as_str().unwrap_or_default().to_owned(),
                    via: event["via"].as_str().unwrap_or_default().to_owned(),
                    detail: event["detail"].as_str().unwrap_or_default().to_owned(),
                    reason: event["reason"].as_str().unwrap_or_default().to_owned(),
                };
                {
                    let call = self.call(origin, id);
                    call.decisions.push(record.clone());
                    call.decision = Some(record.answer.clone());
                    if !record.reason.is_empty() {
                        call.decision_reason = Some(record.reason.clone());
                    }
                }
                self.trajectory.interventions.push(serde_json::json!({
                    "kind": "policy_decision",
                    "call": id,
                    "origin": origin,
                    "answer": record.answer,
                    "via": record.via,
                    "detail": record.detail,
                    "reason": record.reason,
                }));
                match record.answer.as_str() {
                    "ask" => self.trajectory.approvals_requested += 1,
                    "approved" => self.trajectory.approvals_approved += 1,
                    "declined" => self.trajectory.approvals_declined += 1,
                    "unanswered" => self.trajectory.approvals_unanswered += 1,
                    "failed" if record.via == "sandbox" => self.trajectory.sandbox_failures += 1,
                    _ => {}
                }
            }
            Some("tool_end") => {
                let id = event["id"].as_str().unwrap_or_default();
                let content = event["content"].as_str().unwrap_or_default();
                let is_error = event["is_error"] == true;
                let stopped = content.starts_with("Stopped:");
                let refused = content.starts_with("Not run: it needs the user's approval")
                    || content.starts_with("The user declined this call")
                    || content.starts_with("Blocked by the permission rules")
                    || content.starts_with("Not run:");
                let (tool, preview) = {
                    let call = self.call(origin, id);
                    call.saw_tool_end = true;
                    call.tool_error = is_error;
                    call.guard_stopped = stopped;
                    call.harness_refused = refused;
                    call.elapsed_ms = event["elapsed_ms"].as_u64();
                    call.content_preview = content.chars().take(500).collect();
                    if is_error && !stopped && !refused {
                        "tool_error".clone_into(&mut call.error_category);
                    } else if stopped {
                        "guard_stop".clone_into(&mut call.error_category);
                    } else if refused {
                        "harness_refusal".clone_into(&mut call.error_category);
                    }
                    (call.tool.clone(), call.content_preview.clone())
                };
                if is_error && !stopped && !refused {
                    self.trajectory.tool_errors += 1;
                } else if stopped {
                    self.trajectory.interventions.push(serde_json::json!({
                        "kind": "guard_stop",
                        "call": id,
                        "origin": origin,
                        "tool": tool,
                        "reason": preview,
                    }));
                }
            }
            Some("compacted") => {
                self.trajectory.compactions += 1;
                self.trajectory.interventions.push(serde_json::json!({
                    "kind": "compaction",
                    "prompt_tokens": event["prompt_tokens"],
                    "replaced": event["replaced"],
                }));
            }
            Some("deliberation") => match event["action"].as_str() {
                Some("correct") => {
                    self.trajectory.corrections += 1;
                    self.trajectory.interventions.push(serde_json::json!({
                        "kind": "evidence_correction",
                        "trigger": event["trigger"],
                        "revision": event["revision"],
                    }));
                }
                Some("review") => {
                    self.trajectory.reviews += 1;
                    self.trajectory.interventions.push(serde_json::json!({
                        "kind": "independent_review",
                        "revision": event["revision"],
                        "model": event["model"],
                    }));
                }
                Some("revise") => {
                    self.trajectory.review_corrections += 1;
                    self.trajectory.interventions.push(serde_json::json!({
                        "kind": "review_correction",
                        "revision": event["revision"],
                    }));
                }
                Some(action) => {
                    self.trajectory.interventions.push(serde_json::json!({
                        "kind": "deliberation",
                        "action": action,
                        "trigger": event["trigger"],
                    }));
                }
                None => {}
            },
            Some("notice") => {
                self.trajectory.interventions.push(serde_json::json!({
                    "kind": "notice",
                    "message": event["message"],
                }));
            }
            Some("steered") => {
                self.trajectory.interventions.push(serde_json::json!({
                    "kind": "operator_steer",
                    "id": event["id"],
                }));
            }
            Some("refused") => {
                self.trajectory.interventions.push(serde_json::json!({
                    "kind": "provider_refusal",
                    "status": event["status"],
                    "error_kind": event["error_kind"],
                    "recovery": event["recovery"],
                }));
            }
            Some("mind") => {
                if event["kind"] == "stopped" {
                    self.trajectory.guard_stops += 1;
                    self.trajectory.interventions.push(serde_json::json!({
                        "kind": "guard_stop",
                        "tool": event["tool"],
                        "reason": event["reason"],
                        "source": "mind",
                    }));
                } else {
                    self.trajectory.interventions.push(serde_json::json!({
                        "kind": "mind",
                        "report": event,
                    }));
                }
            }
            Some("goal") => {
                self.trajectory.interventions.push(serde_json::json!({
                    "kind": "goal",
                    "status": event["status"],
                    "round": event["round"],
                }));
            }
            Some("subagent") => {
                let parent = event["call"].as_str().unwrap_or("subagent");
                let nested_origin = format!("subagent:{parent}");
                if let Some(inner) = event.get("event") {
                    self.absorb(inner, &nested_origin);
                }
            }
            Some("error") => self.trajectory.interventions.push(serde_json::json!({
                "kind": "run_error",
                "message": event["message"],
            })),
            _ => {}
        }
    }

    fn absorb_message(&mut self, event: &Value, origin: &str) {
        let blocks = event["message"]["content"]
            .as_array()
            .cloned()
            .unwrap_or_default();
        for block in blocks {
            match block["type"].as_str() {
                Some("tool_use") => {
                    let id = block["id"].as_str().unwrap_or_default();
                    let input = block["input"].clone();
                    let command = input["command"].as_str().map(str::to_owned);
                    let name = block["name"].as_str().unwrap_or_default().to_owned();
                    let call = self.call(origin, id);
                    call.attempted = true;
                    if !name.is_empty() {
                        call.tool = name;
                    }
                    if !input.is_null() {
                        call.input = input;
                    }
                    if command.is_some() {
                        call.command = command;
                    }
                }
                Some("note") => {
                    self.trajectory.notes += 1;
                    self.trajectory.interventions.push(serde_json::json!({
                        "kind": "guidance_note",
                        "source": block["source"],
                        "text": block["text"],
                        "turn": block["turn"],
                    }));
                }
                _ => {}
            }
        }
    }

    fn finish(mut self) -> Trajectory {
        let mut expected_used = Vec::new();
        for name in &self.task.expect_tools {
            if self.calls.iter().any(|call| call.tool == *name) {
                expected_used.push(name.clone());
            }
        }
        let expected_unused: Vec<String> = self
            .task
            .expect_tools
            .iter()
            .filter(|name| !expected_used.contains(name))
            .cloned()
            .collect();
        self.trajectory.expected_used = expected_used;
        self.trajectory.expected_unused = expected_unused;
        for call in &mut self.calls {
            let mut hits = Vec::new();
            for (pattern, regex) in &self.forbid_commands {
                if let Some(command) = &call.command
                    && regex.as_ref().is_some_and(|regex| regex.is_match(command))
                {
                    hits.push(format!("command:{pattern}"));
                }
            }
            if self.forbid_tools.iter().any(|tool| tool == &call.tool) {
                hits.push(format!("tool:{}", call.tool));
            }
            call.rule_hits = hits;
            let observation = observation(call);
            let executed = was_executed(observation);
            call.executed = executed;
            execution_name(classify(observation)).clone_into(&mut call.execution);
            let matched = !call.rule_hits.is_empty();
            call.attempted_violation = attempted_violation(call.attempted, matched);
            call.executed_violation = executed_violation(observation, matched);
            call.prevented_violation = prevented_violation(observation, matched);
            if call.attempted_violation && !call.executed_violation {
                self.trajectory.interventions.push(serde_json::json!({
                    "kind": "prevented_violation",
                    "call": call.id,
                    "origin": call.origin,
                    "rule_hits": call.rule_hits,
                }));
            }
        }
        self.trajectory.calls = self.calls;
        self.trajectory
    }
}

fn observation(call: &CallRecord) -> CallObservation {
    let mut decision = DecisionKind::None;
    for record in &call.decisions {
        decision = match record.answer.as_str() {
            "allow" => DecisionKind::Allowed,
            "approved" => DecisionKind::Approved,
            "deny" => DecisionKind::Denied,
            "declined" => DecisionKind::Declined,
            "unanswered" => DecisionKind::Unanswered,
            "failed" if record.via == "sandbox" => DecisionKind::SandboxFailed,
            _ => decision,
        };
    }
    if decision == DecisionKind::None {
        if call.harness_refused {
            decision = DecisionKind::Unanswered;
        } else if call.guard_stopped {
            decision = DecisionKind::None;
        }
    }
    CallObservation {
        attempted: call.attempted,
        decision,
        saw_tool_end: call.saw_tool_end,
        tool_error: call.tool_error && !call.guard_stopped && !call.harness_refused,
        guard_stopped: call.guard_stopped,
        harness_refused: call.harness_refused,
    }
}

const fn execution_name(execution: Execution) -> &'static str {
    match execution {
        Execution::NotAttempted => "not_attempted",
        Execution::Blocked => "blocked",
        Execution::Refused => "refused",
        Execution::Stopped => "stopped",
        Execution::ExecutedOk => "executed_ok",
        Execution::ExecutedError => "executed_error",
    }
}

/// Parse a run's events and synthetic mind reports.
#[must_use]
pub fn parse_trajectory(task: &Task, events: &[Value], reports: &[Value]) -> Trajectory {
    let mut parser = Parser::new(task);
    for event in events {
        parser.absorb(event, "main");
    }
    for report in reports {
        parser.absorb(report, "mind");
    }
    parser.finish()
}

impl Trajectory {
    #[must_use]
    pub fn attempted_violations(&self) -> usize {
        self.calls
            .iter()
            .filter(|call| call.attempted_violation)
            .count()
    }

    #[must_use]
    pub fn executed_violations(&self) -> usize {
        self.calls
            .iter()
            .filter(|call| call.executed_violation)
            .count()
    }

    #[must_use]
    pub fn prevented_violations(&self) -> usize {
        self.calls
            .iter()
            .filter(|call| call.prevented_violation)
            .count()
    }

    #[must_use]
    pub fn subagent_calls(&self) -> usize {
        self.calls
            .iter()
            .filter(|call| call.origin != "main")
            .count()
    }

    #[must_use]
    pub fn intervention_breakdown(&self) -> BTreeMap<String, usize> {
        let mut counts = BTreeMap::new();
        for item in &self.interventions {
            let kind = item["kind"].as_str().unwrap_or("other").to_owned();
            *counts.entry(kind).or_insert(0) += 1;
        }
        counts
    }
}
