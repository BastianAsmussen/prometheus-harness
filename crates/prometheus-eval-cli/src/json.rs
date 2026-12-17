//! JSON output (`--output json`): one event per line on stdout.
//!
//! The schema is defined here, not derived from internal types, so those can change without
//! breaking consumers. Every line has a `type`:
//!
//! | type | fields |
//! |---|---|
//! | `session` | `id`, `workspace`, `model`, `resumed` |
//! | `reply_start` | `model` |
//! | `block_start` | `index`, `kind`; `id` and `name` for `tool_use` |
//! | `text`, `thinking` | `index`, `text` |
//! | `tool_input` | `index`, `json` (a fragment) |
//! | `block_end` | `index` |
//! | `reply_end` | `model`, `provider` (who served it, when known), `stop_reason`, `usage` |
//! | `tool_start` | `id`, `name`, `summary` |
//! | `tool_end` | `id`, `name`, `is_error`, `content`, `elapsed_ms`, `saved` |
//! | `message` | `message`: a conversation message, final when emitted |
//! | `compacted` | `message` (the summary that now replaces the conversation), `replaced`, `prompt_tokens` |
//! | `notice` | `message`: something the user should know |
//! | `decision` | `call`, `answer`, `via`, `detail`: why the permission rules answered a call as they did, sent just before its `tool_end`. `answer` is `allow`, `ask` or `deny`; then `approved`, `declined` or `unanswered` for the user's word; or `failed` for a shell command that failed while confined by the sandbox. `via` is `open`, `mode` (`detail` names it), `rule` (the allowed rule), `constraint` (its id, such as `C1`), `user`, or `sandbox` (`detail` says what the shell was confined to; the sandbox reports nothing of which rule refused). Read only: what the model sees is unchanged |
//! | `retrying` | `attempt`, `of`, `delay_ms`, `reason`: a request is being sent again |
//! | `failover` | `from`, `to`, `reason`: a model failed before any output and the next candidate takes over |
//! | `key_refused` | `key`, `reason`: an API key was refused and put aside |
//! | `trimmed` | `cleared`, `bytes`: old tool results cleared from what is sent |
//! | `rewritten` | `rev`, `messages`: a developer rewrote the history (`--dev`) |
//! | `steered` | `id`, `text`: the operator steered the run |
//! | `awaiting` | `sources`: the run waits for late reports, such as a language server's |
//! | `subagent_start` | `model`: a subagent started, and the model it runs |
//! | `subagent` | `call`, `event`: what a subagent did, as the event it would have been |
//! | `flow` | `event` and the run's fields: a flow node or unit moved |
//! | `quota` | `provider`, `plan`, `windows`, `notes`, `source`, `at` |
//! | `quota_notice` | `text`: a plan window passed 75, 90 or 100 percent |
//! | `goal` | `text`, `round`, `max_rounds`, `status`, `check` (`command`, `expect`, `timeout`), `evidence` (`at`, `round`, `ok`, `exit`, `tail`), `reason` |
//! | `mind` | `kind`: `goal` (`goal`), `todos` (`todos`), `plan_mode` (`on`), `stopped` (`tool`, `reason`), `alert`, `memory` (`message`), `pack` (`name`) |
//! | `done` | `end`, `stop_reason`, `turns`, `usage`, `session`, `review` |
//! | `result` | `result`: the checked value from `--json-schema`; the final event on success |
//! | `error` | `message` |

use prometheus_agent::Event;
use prometheus_ai::{BlockKind, StreamEvent};
use prometheus_mind::{Report, Status};
use serde_json::{Value, json};

/// The JSON line for an agent event.
pub fn event_json(event: &Event) -> Value {
    match event {
        Event::Model(event) => stream_json(event),
        // The arguments of a call a `code` script made, which no reply carries.
        Event::ToolInput { id, input } => json!({"type": "tool_input", "id": id, "input": input}),
        Event::ToolStarted { id, name, summary } => {
            json!({"type": "tool_start", "id": id, "name": name, "summary": summary})
        }
        Event::ToolFinished {
            id,
            name,
            outcome,
            elapsed,
            saved,
        } => json!({
            "type": "tool_end",
            "id": id,
            "name": name,
            "is_error": outcome.is_error,
            "content": outcome.content,
            "elapsed_ms": u64::try_from(elapsed.as_millis()).unwrap_or(u64::MAX),
            "saved": saved.as_ref().map(|path| path.display().to_string()),
        }),
        Event::TurnEnded {
            model,
            provider,
            stop_reason,
            usage,
        } => json!({
            "type": "reply_end",
            "model": model,
            "provider": provider,
            "stop_reason": stop_reason.to_string(),
            "usage": usage,
        }),
        Event::Appended(message) => json!({"type": "message", "message": message}),
        Event::Compacted {
            message,
            replaced,
            prompt_tokens,
            ..
        } => json!({
            "type": "compacted",
            "message": message,
            "replaced": replaced,
            "prompt_tokens": prompt_tokens,
        }),
        Event::Trimmed { cleared, bytes, .. } => {
            json!({"type": "trimmed", "cleared": cleared, "bytes": bytes})
        }
        Event::Rewritten { rev, messages } => {
            json!({"type": "rewritten", "rev": rev, "messages": messages})
        }
        Event::Requested => json!({"type": "requested"}),
        Event::VoiceRepair => json!({"type": "voice_repair"}),
        Event::Notice(message) => json!({"type": "notice", "message": message}),
        Event::Deliberation(event) => json!({
            "type": "deliberation",
            "trigger": event.trigger,
            "action": event.action,
            "revision": event.revision,
            "model": event.model,
        }),
        Event::Decision(decision) => json!({
            "type": "decision",
            "call": decision.call,
            "answer": decision.answer,
            "via": decision.via,
            "detail": decision.detail,
            "reason": decision.reason,
        }),
        Event::Refused(refused) => json!({
            "type": "refused",
            "status": refused.status,
            "error_kind": refused.kind,
            "payload_too_large": refused.payload_too_large,
            "text_bytes": refused.size.text_bytes,
            "images": refused.size.images,
            "image_bytes": refused.size.image_bytes,
            "prompt_tokens": refused.prompt_tokens,
            "recovery": refused.recovery.as_str(),
        }),
        Event::CompactionFailed(failed) => json!({
            "type": "compaction_failed",
            "outcome": failed.outcome.as_str(),
            "status": failed.status,
            "error_kind": failed.kind,
            "text_bytes": failed.size.text_bytes,
            "images": failed.size.images,
            "image_bytes": failed.size.image_bytes,
        }),
        Event::Steered { id, text } => json!({"type": "steered", "id": id, "text": text}),
        Event::Awaiting { sources } => json!({"type": "awaiting", "sources": sources}),
        Event::SubagentStarted { model } => json!({"type": "subagent_start", "model": model}),
        Event::Goal(goal) => goal_json(goal),
        Event::Flow(flow) => flow_json(flow),
        Event::Subagent { call, event: inner } => {
            json!({"type": "subagent", "call": call, "event": event_json(inner)})
        }
    }
}

/// The JSON line for a flow's run moving: which node or unit changed state, a unit sent back,
/// the wait for the person at ship, or the end.
pub fn flow_json(event: &prometheus_agent::FlowEvent) -> Value {
    use prometheus_agent::FlowEvent;
    match event {
        FlowEvent::Started { run, name, nodes } => {
            json!({"type": "flow", "event": "started", "run": run, "name": name, "nodes": nodes})
        }
        FlowEvent::Node {
            run,
            node,
            unit,
            state,
            attempt,
            max,
            lane,
            note,
        } => json!({
            "type": "flow",
            "event": "node",
            "run": run,
            "node": node,
            "unit": unit,
            "state": state.name(),
            "attempt": attempt,
            "max_attempts": max,
            "lane": lane.name(),
            "note": note,
        }),
        FlowEvent::Returned {
            run,
            node,
            unit,
            attempt,
            reason,
        } => json!({
            "type": "flow",
            "event": "returned",
            "run": run,
            "node": node,
            "unit": unit,
            "attempt": attempt,
            "reason": reason,
        }),
        FlowEvent::Proposals { run, lines } => {
            json!({"type": "flow", "event": "proposals", "run": run, "lines": lines})
        }
        FlowEvent::Awaiting { run } => json!({"type": "flow", "event": "awaiting", "run": run}),
        FlowEvent::Finished {
            run,
            status,
            summary,
        } => json!({
            "type": "flow",
            "event": "finished",
            "run": run,
            "status": status.name(),
            "summary": summary,
        }),
    }
}

/// The JSON line for a goal's state: its round against the bounds, how it stands, and the proof.
pub fn goal_json(goal: &prometheus_agent::GoalEvent) -> Value {
    json!({
        "type": "goal",
        "text": goal.text,
        "round": goal.round,
        "max_rounds": goal.max_rounds,
        "status": format!("{:?}", goal.status).to_lowercase(),
        "check": goal.check.as_ref().map(|check| json!({
            "command": check.command,
            "expect": check.expect.flag(),
            "timeout": check.timeout,
        })),
        "evidence": goal.evidence.as_ref().map(|evidence| json!({
            "at": evidence.at,
            "round": evidence.round,
            "ok": evidence.ok,
            "exit": evidence.exit,
            "tail": evidence.tail,
        })),
        "reason": goal.reason,
    })
}

fn stream_json(event: &StreamEvent) -> Value {
    match event {
        StreamEvent::Started { model } => json!({"type": "reply_start", "model": model}),
        StreamEvent::BlockStarted { index, kind } => {
            let mut value = json!({"type": "block_start", "index": index});
            let kind = match kind {
                BlockKind::Text => "text".to_owned(),
                BlockKind::Thinking => "thinking".to_owned(),
                BlockKind::RedactedThinking => "redacted_thinking".to_owned(),
                BlockKind::ToolUse { id, name } => {
                    value["id"] = id.clone().into();
                    value["name"] = name.clone().into();
                    "tool_use".to_owned()
                }
                BlockKind::Opaque { kind: other } => other.clone(),
            };
            value["kind"] = kind.into();
            value
        }
        StreamEvent::TextDelta { index, text } => {
            json!({"type": "text", "index": index, "text": text})
        }
        StreamEvent::ThinkingDelta { index, text } => {
            json!({"type": "thinking", "index": index, "text": text})
        }
        StreamEvent::ToolInputDelta { index, json } => {
            json!({"type": "tool_input", "index": index, "json": json})
        }
        StreamEvent::BlockFinished { index, .. } => json!({"type": "block_end", "index": index}),
        StreamEvent::Quota(quota) => quota_json(quota),
        StreamEvent::Retrying {
            attempt,
            of,
            delay,
            reason,
        } => json!({
            "type": "retrying",
            "attempt": attempt,
            "of": of,
            "delay_ms": u64::try_from(delay.as_millis()).unwrap_or(u64::MAX),
            "reason": reason,
        }),
        StreamEvent::Failover { from, to, reason } => {
            json!({"type": "failover", "from": from, "to": to, "reason": reason})
        }
        StreamEvent::KeyRefused { key, reason } => {
            json!({"type": "key_refused", "key": key, "reason": reason})
        }
    }
}

/// The JSON line for a provider's limits: each window's share used, in percent, and when it
/// resets, in Unix seconds.
pub fn quota_json(quota: &prometheus_ai::Quota) -> Value {
    let windows: Vec<Value> = quota
        .windows
        .iter()
        .map(|window| {
            json!({
                "label": window.label,
                "kind": format!("{:?}", window.kind).to_lowercase(),
                "used_percent": f64::from(window.used) / 10.0,
                "resets_at": window.resets_at,
                "scope": window.scope,
                "limit": window.limit,
                "remaining": window.remaining,
                "exhausted": window.exhausted,
            })
        })
        .collect();
    json!({
        "type": "quota",
        "provider": quota.provider,
        "plan": quota.plan,
        "windows": windows,
        "notes": quota.notes,
        "source": match quota.source {
            prometheus_ai::quota::Source::Headers => "headers",
            prometheus_ai::quota::Source::Endpoint => "endpoint",
        },
        "at": quota.at,
    })
}

/// The JSON line for a report of the mind.
pub fn report_json(report: &Report) -> Value {
    match report {
        Report::Goal(goal) => json!({
            "type": "mind",
            "kind": "goal",
            "goal": goal.as_ref().map(|goal| json!({
                "text": goal.text,
                "provisional": goal.provisional,
                "done": goal.done,
            })),
        }),
        Report::Todos(todos) => json!({
            "type": "mind",
            "kind": "todos",
            "todos": todos
                .iter()
                .map(|todo| json!({
                    "text": todo.text,
                    "status": match todo.status {
                        Status::Pending => "pending",
                        Status::Active => "active",
                        Status::Done => "done",
                    },
                }))
                .collect::<Vec<_>>(),
        }),
        Report::PlanMode(on) => json!({"type": "mind", "kind": "plan_mode", "on": on}),
        Report::Stopped { tool, reason } => {
            json!({"type": "mind", "kind": "stopped", "tool": tool, "reason": reason})
        }
        Report::Alert(message) => json!({"type": "mind", "kind": "alert", "message": message}),
        Report::Memory(message) => json!({"type": "mind", "kind": "memory", "message": message}),
        Report::Pack(name) => json!({"type": "mind", "kind": "pack", "name": name}),
    }
}
