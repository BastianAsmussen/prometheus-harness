//! Spark: when a run is stuck, a second look from a background model call.
//!
//! The trigger is mechanical: a guardrail stopped a call, or four calls in a row failed. Then
//! the model is asked, apart from the run, for approaches not yet tried, given the request and
//! the last calls. Nothing waits for it: the ideas arrive as a note on a later request, or not
//! at all. At most once per run and three times per session.

use std::collections::VecDeque;
use std::fmt::Write as _;
use std::sync::{PoisonError, Weak};

use prometheus_agent::ModelSlot;
use prometheus_ai::{Message, Request};

use crate::Shared;
use crate::outbox::Pending;

/// Failed calls in a row that count as stuck.
const FAILURES: u32 = 4;
/// Sparks per session.
const PER_SESSION: u32 = 3;
/// Calls remembered for the prompt.
const RECENT: usize = 8;

const SYSTEM: &str = "You help an agent that is stuck on a task. You see the task and its last \
                      tool calls. First find what is going wrong in what it actually tried: \
                      a variation of a step that keeps failing is not a new approach. Then \
                      suggest up to three approaches it has not tried, each in one or two \
                      sentences, concrete: which file, command or idea, and what to check \
                      first. Do not repeat what already failed, and do not explain the task \
                      back. No preamble.";

/// One call, as the spark sees it.
#[derive(Debug, Clone)]
struct Call {
    summary: String,
    ok: bool,
    first_line: String,
}

/// What the spark keeps track of.
#[derive(Debug, Default)]
pub struct Spark {
    request: String,
    recent: VecDeque<Call>,
    failures: u32,
    sparked_this_run: bool,
    sparks: u32,
    in_flight: bool,
}

impl Spark {
    /// A new request from the user.
    pub fn new_run(&mut self, prompt: &str) {
        prompt.clone_into(&mut self.request);
        self.recent.clear();
        self.failures = 0;
        self.sparked_this_run = false;
    }

    /// Records a finished call. Returns whether the run now looks stuck.
    pub fn record(&mut self, summary: String, ok: bool, output: &str) -> bool {
        if self.recent.len() == RECENT {
            self.recent.pop_front();
        }
        self.recent.push_back(Call {
            summary,
            ok,
            first_line: output
                .lines()
                .next()
                .unwrap_or("")
                .chars()
                .take(200)
                .collect(),
        });
        self.failures = if ok { 0 } else { self.failures + 1 };
        self.failures >= FAILURES
    }

    /// The prompt for a spark, saying `why` the run looks stuck, when one may go out now;
    /// marks it as sent.
    pub fn take(&mut self, why: &str) -> Option<String> {
        if self.sparked_this_run || self.in_flight || self.sparks >= PER_SESSION {
            return None;
        }
        self.sparked_this_run = true;
        self.in_flight = true;
        self.sparks += 1;
        let mut prompt = format!("The task:\n{}\n\nThe last tool calls:", self.request);
        for call in &self.recent {
            let _ = write!(
                prompt,
                "\n- {} → {}",
                call.summary,
                if call.ok {
                    "ok".to_owned()
                } else {
                    format!("failed: {}", call.first_line)
                }
            );
        }
        let _ = write!(prompt, "\n\nWhy it looks stuck: {why}");
        Some(prompt)
    }

    const fn landed(&mut self) {
        self.in_flight = false;
    }
}

/// Asks `model` for ideas in the background and leaves them in the outbox.
pub fn ask(shared: Weak<Shared>, model: &ModelSlot, prompt: String) {
    let Ok(handle) = tokio::runtime::Handle::try_current() else {
        return;
    };
    let (model, id) = model.lock().unwrap_or_else(PoisonError::into_inner).clone();
    handle.spawn(async move {
        let request = Request {
            model: id,
            system: vec![SYSTEM.to_owned()],
            messages: vec![Message::user_text(prompt)],
            tools: Vec::new(),
            max_tokens: Some(800),
            default_max_tokens: None,
        };
        let mut ignore = |_| {};
        let ideas = model
            .stream(&request, &mut ignore)
            .await
            .map(|response| response.text().trim().to_owned())
            .unwrap_or_default();
        let Some(shared) = shared.upgrade() else {
            return;
        };
        let mut state = shared.state();
        state.spark.landed();
        if !ideas.is_empty() {
            state.outbox.offer(Pending::turn(
                "spark",
                format!(
                    "The run looks stuck, so a second look was taken apart from it. Ideas, to \
                     weigh rather than follow:\n{ideas}"
                ),
                3,
            ));
        }
        drop(state);
    });
}
