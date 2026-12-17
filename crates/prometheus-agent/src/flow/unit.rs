//! One unit's worker, and the loop it lives in: produce, check, correct, repeat until green.
//!
//! The loop is not here as a `while`: the stages between attempts (verifiers, the gate, the merge)
//! belong to the runner, which can send a unit back from any of them. What is here is what every
//! stage shares: one agent that keeps its own history from the first attempt to the last, one
//! count of attempts across every way the unit can be sent back, and the note a return carries.
//!
//! **Return the unit, not the batch.** Sending a unit back touches only its agent. The siblings
//! that were green stay as they are, so a failure is one failure and not four uncertain outcomes.

use prometheus_ai::{Message, Usage};

use super::Sink;
use super::event::FlowEvent;
use super::model::Unit;
use super::store::ReturnRecord;
use super::verify::Return;
use crate::{Agent, End, Event};

/// Why a unit stopped being worked.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Failed {
    /// It was sent back as often as it may be, and the last reason was this: the plan that
    /// produced the unit is the problem, and another correction cannot see the plan.
    Cap(String),
    /// The operator stopped the run.
    Cancelled,
    /// The unit's agent spent its budget; the text says how much.
    Budget(String),
    /// The model failed in a way no retry fixed.
    Model(String),
    /// The operator's `before_stop` check refused, and the model stopped anyway.
    Refused,
}

/// A unit's worker and its count of attempts.
pub struct UnitRun {
    agent: Agent,
    unit: Unit,
    node: String,
    run: String,
    sink: Sink,
    max: u8,
    attempts: u8,
    returns: Vec<ReturnRecord>,
    usage: Usage,
    stalled: bool,
    last: Option<(String, String)>,
}

impl UnitRun {
    /// A worker for `unit` of `node` in `run`, with `max` attempts, reporting through `sink`.
    #[must_use]
    pub const fn new(
        agent: Agent,
        unit: Unit,
        node: String,
        run: String,
        sink: Sink,
        max: u8,
    ) -> Self {
        Self {
            agent,
            unit,
            node,
            run,
            sink,
            max,
            attempts: 0,
            returns: Vec::new(),
            usage: Usage {
                input: 0,
                output: 0,
                cache_read: 0,
                cache_write: 0,
            },
            stalled: false,
            last: None,
        }
    }

    /// The call id its events carry, so a front end can tell whose they are.
    #[must_use]
    pub fn call(&self) -> String {
        format!("flow:{}/{}/{}", self.run, self.node, self.unit.id)
    }

    /// The unit.
    #[must_use]
    pub const fn unit(&self) -> &Unit {
        &self.unit
    }

    /// Its agent, which a stage runs checks through.
    #[must_use]
    pub const fn agent(&self) -> &Agent {
        &self.agent
    }

    /// Its agent, to set a budget.
    pub const fn agent_mut(&mut self) -> &mut Agent {
        &mut self.agent
    }

    /// How many times the worker has been run.
    #[must_use]
    pub const fn attempts(&self) -> u8 {
        self.attempts
    }

    /// How many times it may be.
    #[must_use]
    pub const fn max(&self) -> u8 {
        self.max
    }

    /// Each time it was sent back.
    #[must_use]
    pub fn returns(&self) -> &[ReturnRecord] {
        &self.returns
    }

    /// What its agent has used.
    #[must_use]
    pub const fn usage(&self) -> Usage {
        self.usage
    }

    /// Whether it was sent back twice for the same reason with the same evidence: it is not
    /// learning from the return.
    #[must_use]
    pub const fn stalled(&self) -> bool {
        self.stalled
    }

    /// Whether it went green on the first attempt, without a return.
    #[must_use]
    pub const fn clean(&self) -> bool {
        self.attempts <= 1 && !self.stalled
    }

    /// Runs the worker once on `prompt`: the first brief, or a return's note.
    ///
    /// # Errors
    ///
    /// Says why the unit cannot go on: the run was cancelled, the agent's budget ran out, or the
    /// model failed.
    pub async fn attempt(&mut self, prompt: &str) -> Result<(), Failed> {
        self.attempts = self.attempts.saturating_add(1);
        let call = self.call();
        let sink = std::sync::Arc::clone(&self.sink);
        let mut forward = move |event: Event| {
            sink(Event::Subagent {
                call: call.clone(),
                event: Box::new(event),
            });
        };
        match self.agent.run(prompt, &mut forward).await {
            Ok(outcome) => {
                crate::add_usage(&mut self.usage, outcome.usage);
                match outcome.end {
                    End::Done { .. } => Ok(()),
                    End::Cancelled => Err(Failed::Cancelled),
                    End::Refused => Err(Failed::Refused),
                    End::Budget => Err(Failed::Budget("the unit's budget ran out".to_owned())),
                    End::Turns => Err(Failed::Budget(
                        "the unit reached its limit of model replies".to_owned(),
                    )),
                }
            }
            Err(error) => Err(Failed::Model(error.to_string())),
        }
    }

    /// Sends the unit back: records why, and returns the note its next attempt is given.
    ///
    /// # Errors
    ///
    /// [`Failed::Cap`] when it has had every attempt it may.
    pub fn send_back(
        &mut self,
        source: &str,
        reason: &str,
        evidence: &str,
    ) -> Result<String, Failed> {
        if self.attempts >= self.max {
            return Err(Failed::Cap(reason.to_owned()));
        }
        let key = (reason.to_owned(), evidence.to_owned());
        if self.last.as_ref() == Some(&key) {
            self.stalled = true;
        }
        self.last = Some(key);
        self.returns.push(ReturnRecord {
            attempt: self.attempts,
            source: source.to_owned(),
            reason: reason.to_owned(),
        });
        (self.sink)(Event::Flow(FlowEvent::Returned {
            run: self.run.clone(),
            node: self.node.clone(),
            unit: self.unit.id.clone(),
            attempt: self.attempts,
            reason: reason.to_owned(),
        }));
        Ok(Return {
            unit: &self.unit,
            attempt: self.attempts + 1,
            max: self.max,
            reason,
            evidence,
        }
        .note())
    }

    /// What the worker said last: the text of its latest reply.
    #[must_use]
    pub fn report(&self) -> String {
        self.agent
            .messages()
            .iter()
            .rev()
            .find_map(|message| match message {
                Message::Assistant { content } => {
                    let text: String = content
                        .iter()
                        .filter_map(|block| match block {
                            prometheus_ai::ContentBlock::Text { text } => Some(text.as_str()),
                            _ => None,
                        })
                        .collect::<Vec<_>>()
                        .join("\n");
                    (!text.trim().is_empty()).then(|| text.trim().to_owned())
                }
                Message::User { .. } => None,
            })
            .unwrap_or_default()
    }
}

#[cfg(test)]
mod tests {
    use std::sync::{Arc, Mutex};

    use super::*;
    use crate::flow::testing::{agent, say};

    fn collected() -> (Sink, Arc<Mutex<Vec<Event>>>) {
        let events = Arc::new(Mutex::new(Vec::new()));
        let seen = Arc::clone(&events);
        let sink: Sink = Arc::new(move |event| seen.lock().expect("lock").push(event));
        (sink, events)
    }

    #[tokio::test]
    async fn a_worker_keeps_one_history_across_attempts_and_counts_them() {
        let (sink, events) = collected();
        let (agent, model) = agent(vec![say("first try"), say("second try")]);
        let mut run = UnitRun::new(
            agent,
            Unit::single("u"),
            "work".to_owned(),
            "r1".to_owned(),
            sink,
            3,
        );
        run.attempt("do it").await.expect("first");
        assert_eq!((run.attempts(), run.clean()), (1, true));
        let note = run
            .send_back("check", "tests red", "expected 302")
            .expect("a return");
        assert!(
            note.starts_with("RETURNED  unit u · attempt 2 of 3"),
            "{note}"
        );
        run.attempt(&note).await.expect("second");
        assert_eq!((run.attempts(), run.clean()), (2, false));
        assert_eq!(run.report(), "second try");
        // The second request carried the first exchange: one agent, one history.
        let requests = model.requests();
        assert_eq!(requests.len(), 2);
        assert!(requests[1].messages.len() > requests[0].messages.len());
        assert!(
            events
                .lock()
                .expect("lock")
                .iter()
                .any(|event| matches!(event, Event::Flow(FlowEvent::Returned { unit, attempt: 1, .. }) if unit == "u")),
            "the return was reported"
        );
        // Every event of the worker is tagged with its call.
        assert!(events.lock().expect("lock").iter().any(|event| matches!(
            event,
            Event::Subagent { call, .. } if call == "flow:r1/work/u"
        )));
    }

    #[tokio::test]
    async fn the_cap_counts_every_way_a_unit_can_be_sent_back() {
        let (sink, _) = collected();
        let (agent, _) = agent(vec![say("a"), say("b"), say("c")]);
        let mut run = UnitRun::new(
            agent,
            Unit::single("u"),
            "work".to_owned(),
            "r".to_owned(),
            sink,
            3,
        );
        run.attempt("go").await.expect("one");
        let note = run.send_back("check", "red", "e1").expect("back one");
        run.attempt(&note).await.expect("two");
        let note = run
            .send_back("merge", "conflict", "a.txt")
            .expect("back two");
        run.attempt(&note).await.expect("three");
        assert_eq!(
            run.send_back("gate", "still red", "e3"),
            Err(Failed::Cap("still red".to_owned())),
            "three attempts used: the plan is the problem"
        );
        let sources: Vec<&str> = run.returns().iter().map(|r| r.source.as_str()).collect();
        assert_eq!(sources, ["check", "merge"]);
    }

    #[tokio::test]
    async fn the_same_failure_twice_marks_the_unit_stalled() {
        let (sink, _) = collected();
        let (agent, _) = agent(vec![say("a"), say("b")]);
        let mut run = UnitRun::new(
            agent,
            Unit::single("u"),
            "work".to_owned(),
            "r".to_owned(),
            sink,
            5,
        );
        run.attempt("go").await.expect("one");
        run.send_back("check", "red", "same").expect("back");
        assert!(!run.stalled());
        run.attempt("again").await.expect("two");
        run.send_back("check", "red", "same").expect("back again");
        assert!(run.stalled(), "identical evidence twice");
        assert!(!run.clean());
    }
}
