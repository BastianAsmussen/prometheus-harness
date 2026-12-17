//! Plan mode: the workspace stays unchanged until the user accepts a plan.
//!
//! While it is on, calls that may change files are stopped, except the shell, which keeps
//! running but cannot write the workspace (the sandbox leaves it out). Without a sandbox the
//! shell waits too. The `plan` tool shows the plan to the user; accepting it ends plan mode.

use std::sync::Arc;
use std::sync::atomic::Ordering;

use futures_util::future::BoxFuture;
use prometheus_agent::{Approval, Context, Outcome, Tool, Verdict};
use prometheus_ai::{ToolCall, ToolSpec};
use prometheus_policy::Access;
use serde_json::{Value, json};

use crate::{Report, Shared, State};

/// The source of plan mode's notes, and the fact the outbox keeps for it.
pub const SOURCE: &str = "plan";
/// How important the note is: above every other, since it changes what the model may do.
const PRIORITY: u8 = 4;
const ON: &str = "Plan mode is on: the user wants a plan before any change. Explore with \
                  read-only tools (the shell runs but cannot write the workspace), then call \
                  `plan` with the plan. Nothing changes until the user accepts it.";
const ON_UNSANDBOXED: &str = "Plan mode is on: the user wants a plan before any change. Explore \
                              with read, grep and glob (the shell waits, since it is not \
                              sandboxed here), then call `plan` with the plan. Nothing changes \
                              until the user accepts it.";
const OFF: &str = "Plan mode is off: you may change files again.";
/// What the `plan` tool answers when the user accepts a plan made in plan mode: it tells the
/// model plan mode is off, so that needs no note.
const ACCEPTED: &str = "The user accepted the plan, and plan mode is off. Carry it out.";
/// The tool the model asks for plan mode with.
pub const PLAN_MODE: &str = "plan_mode";
/// How the answer letting the model plan first begins: it says plan mode is on, so that needs
/// no note. How to work in it follows.
const ENTERED: &str = "The user agreed to a plan first, and plan mode is on. ";

/// The fact's value for `on`.
const fn value(on: bool) -> &'static str {
    if on { "on" } else { "off" }
}

/// Switches plan mode. `told` says the caller tells the model itself, as the `plan` tool's
/// result does; otherwise the next request brings the model up to date, if it needs to be.
pub fn switch(shared: &Shared, on: bool, told: bool) {
    let mut state = shared.state();
    if told {
        state.outbox.learned(SOURCE, value(on));
    }
    if state.plan_mode == on {
        return;
    }
    state.plan_mode = on;
    shared.locked.store(on, Ordering::SeqCst);
    drop(state);
    shared.report(Report::PlanMode(on));
}

/// Brings the model up to date on plan mode before a request. It holds `off` until told
/// otherwise, so a mode switched on and off again between two requests says nothing.
pub fn restate(state: &mut State, sandboxed: bool) {
    let on = state.plan_mode;
    state
        .outbox
        .fact(SOURCE, value(on), Some(value(false)), PRIORITY, || {
            match (on, sandboxed) {
                (true, true) => ON,
                (true, false) => ON_UNSANDBOXED,
                (false, _) => OFF,
            }
            .to_owned()
        });
}

/// What a plan note in the conversation told the model.
pub fn from_note(text: &str) -> &'static str {
    value(text != OFF)
}

/// What a tool result in the conversation told the model about plan mode, if anything: the
/// answer to a plan accepted in plan mode says it is off, and the answer letting it plan first
/// says it is on.
pub fn from_result(text: &str) -> Option<&'static str> {
    if text == ACCEPTED {
        Some(value(false))
    } else if text.starts_with(ENTERED) {
        Some(value(true))
    } else {
        None
    }
}

/// Why `call` may not run in plan mode, if it may not.
pub fn guard(shared: &Shared, call: &ToolCall, read_only: bool) -> Option<String> {
    if read_only
        || call.name == "plan"
        || call.name == PLAN_MODE
        || call.name == crate::ask::ASK
        || !shared.state().plan_mode
    {
        return None;
    }
    if call.name == "bash" && shared.shell_sandboxed.load(Ordering::SeqCst) {
        // The shell runs locked: the sandbox leaves the workspace out of its writes.
        return None;
    }
    Some(if call.name == "bash" {
        "Not run: plan mode is on and the shell is not sandboxed here, so commands wait until the \
         user accepts the plan. Explore with read, grep and glob, then call `plan`."
            .to_owned()
    } else {
        "Not run: plan mode is on, so files stay unchanged until the user accepts a plan. Finish \
         exploring, then call `plan`."
            .to_owned()
    })
}

/// `plan`: show the user a plan and ask whether to go ahead.
pub struct PlanTool {
    shared: Arc<Shared>,
}

impl PlanTool {
    pub const fn new(shared: Arc<Shared>) -> Self {
        Self { shared }
    }
}

impl Tool for PlanTool {
    fn spec(&self) -> ToolSpec {
        ToolSpec {
            name: "plan".to_owned(),
            description: "Show the user your plan and wait for their answer. Use it in plan \
                          mode, when asked for a plan, or before a large or risky change. \
                          Markdown; name the files and the checks you will run."
                .to_owned(),
            input_schema: json!({
                "type": "object",
                "properties": {"plan": {"type": "string"}},
                "required": ["plan"],
                "additionalProperties": false
            }),
        }
    }

    /// Not read-only: it waits for the user, so it must not run beside other calls.
    fn is_read_only(&self, _input: &Value) -> bool {
        false
    }

    fn access(&self, _input: &Value, _context: &Context) -> Result<Access, String> {
        Ok(Access::default())
    }

    fn summary(&self, input: &Value) -> String {
        input
            .get("plan")
            .and_then(Value::as_str)
            .and_then(|plan| plan.lines().find(|line| !line.trim().is_empty()))
            .map_or_else(String::new, |line| {
                line.trim_start_matches('#').trim().to_owned()
            })
    }

    fn run<'a>(&'a self, input: Value, _context: &'a Context) -> BoxFuture<'a, Outcome> {
        Box::pin(async move {
            let Some(plan) = input
                .get("plan")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|plan| !plan.is_empty())
            else {
                return Outcome::error("Give the plan as `plan`.");
            };
            let approval = Approval {
                tool: "plan".to_owned(),
                summary: plan.to_owned(),
                reason: "the agent proposes a plan; accept it to let it go ahead".to_owned(),
                // Each plan is its own decision.
                rule: None,
                input: input.clone(),
            };
            let in_plan_mode = self.shared.state().plan_mode;
            match self.shared.approver.approve(&approval).await {
                Verdict::Allow => {
                    // Accepted in plan mode, the answer says plan mode is off, so the model
                    // knows it without a note.
                    switch(&self.shared, false, in_plan_mode);
                    Outcome::ok(if in_plan_mode {
                        ACCEPTED
                    } else {
                        "The user accepted the plan. Carry it out."
                    })
                }
                Verdict::Deny(Some(reason)) => Outcome::error(format!(
                    "The user wants changes to the plan: {reason}. Revise it and call `plan` \
                     again."
                )),
                Verdict::Deny(None) => Outcome::error(
                    "The user declined the plan. Ask what they want instead; do not start on it.",
                ),
                Verdict::Unanswered(why) => Outcome::error(format!(
                    "Nobody could answer ({why}). Do not start on the plan; give it to the user \
                     as your answer."
                )),
            }
        })
    }
}

/// `plan_mode`: the model asks to plan before it changes anything, as the user can with
/// Shift+Tab. The user is asked through the approval gate like any call, so in bypass it simply
/// happens, and `a` lets the agent plan first whenever it asks for the rest of the session.
pub struct PlanModeTool {
    shared: Arc<Shared>,
}

impl PlanModeTool {
    pub const fn new(shared: Arc<Shared>) -> Self {
        Self { shared }
    }
}

impl Tool for PlanModeTool {
    fn spec(&self) -> ToolSpec {
        ToolSpec {
            name: PLAN_MODE.to_owned(),
            description: "Ask to switch to plan mode before a change worth agreeing on first: a \
                          new feature, a change with several reasonable approaches or across \
                          several files, or unclear requirements. In it you explore read-only and \
                          propose the plan with `plan`; nothing changes until the user accepts \
                          it. Skip it for small fixes, or when the user said exactly what to do."
                .to_owned(),
            input_schema: json!({
                "type": "object",
                "properties": {},
                "additionalProperties": false
            }),
        }
    }

    /// Not read-only: it waits for the user, so it must not run beside other calls.
    fn is_read_only(&self, _input: &Value) -> bool {
        false
    }

    fn access(&self, _input: &Value, _context: &Context) -> Result<Access, String> {
        Ok(Access::default())
    }

    fn summary(&self, _input: &Value) -> String {
        "plan first".to_owned()
    }

    fn run<'a>(&'a self, input: Value, _context: &'a Context) -> BoxFuture<'a, Outcome> {
        Box::pin(async move {
            if self.shared.state().plan_mode {
                return Outcome::ok("Plan mode is already on.");
            }
            let approval = Approval {
                tool: PLAN_MODE.to_owned(),
                summary: "plan before changing anything".to_owned(),
                reason: "the agent wants to explore and propose a plan before it changes anything"
                    .to_owned(),
                rule: Some(prometheus_policy::Rule {
                    key: PLAN_MODE.to_owned(),
                    label: "planning first".to_owned(),
                }),
                input,
            };
            match self.shared.approver.approve(&approval).await {
                Verdict::Allow => {
                    // The answer says plan mode is on, so the model knows it without a note.
                    switch(&self.shared, true, true);
                    let how = if self.shared.shell_sandboxed.load(Ordering::SeqCst) {
                        "Explore with read-only tools (the shell runs but cannot write the \
                         workspace), then call `plan` with the plan."
                    } else {
                        "Explore with read, grep and glob (the shell waits, since it is not \
                         sandboxed here), then call `plan` with the plan."
                    };
                    Outcome::ok(format!("{ENTERED}{how}"))
                }
                Verdict::Deny(Some(reason)) => Outcome::ok(format!(
                    "The user wants you to go ahead without a plan: {reason}"
                )),
                Verdict::Deny(None) | Verdict::Unanswered(_) => {
                    Outcome::ok("The user wants you to go ahead without a plan.")
                }
            }
        })
    }
}
