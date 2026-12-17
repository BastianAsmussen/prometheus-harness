//! A reply and its tool calls, together: each call starts as soon as its block has streamed,
//! not when the whole reply has arrived, so the work overlaps the model's writing.
//!
//! The rules are those the calls always had: read-only calls run together; a call that may
//! change something waits for every call before it, then runs alone, and the calls after it
//! wait for it. Results go back in the order the model made the calls. Every event, the
//! model's and the calls', reaches the caller through one loop, in the order it happened.
//!
//! A call's block counts as complete once the block after it begins: the reply's last block
//! may have been cut off by the output limit, so its call starts only when the reply ends
//! properly. A reply that ends early keeps the results of the calls that ran; the rest are not
//! run. When the server falls back to another model mid-reply, calls of the declined attempt
//! are not run, and one that had already started is reported to the operator.
//!
//! The reply's end and its message are reported as soon as the stream ends, before the calls
//! still waiting run.
//!
//! With the repetition guard on, a reply that loops on the same words is cut off (see
//! [`repetition`](crate::repetition)). One that had started no call is thrown away and asked for
//! again, once. One that had keeps the blocks finished before the loop, so what ran stays on
//! record.

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, PoisonError};

use futures_util::StreamExt as _;
use futures_util::stream::FuturesUnordered;
use prometheus_ai::{
    BlockKind, ContentBlock, Error, Request, Response, StopReason, StreamEvent, ToolCall, Usage,
};
use tokio::sync::{mpsc, oneshot};
use tokio_util::sync::CancellationToken;

use crate::repetition;

use crate::{Agent, Event, Outcome, Tool, find, unfinished};

/// How many times in a row a reply that stalled before showing anything is asked for again.
const MAX_STALL_RETRIES: u32 = 2;

/// A call that finished, with what the user should know about its hooks.
pub struct Done {
    pub outcome: Outcome,
    pub elapsed: std::time::Duration,
    pub saved: Option<std::path::PathBuf>,
    /// What the model reads in place of `outcome.content`, when that was tidied: the screen keeps
    /// the output as the tool wrote it.
    pub sent: Option<String>,
    pub notices: Vec<String>,
    /// Why the permission rules answered it as they did, in order.
    pub decisions: Vec<crate::DecisionEvent>,
}

/// Lets a reply's calls out to the scheduler as their blocks complete: a call's block counts
/// as complete once the next block begins, or once the reply ends properly.
struct Gate {
    calls: mpsc::UnboundedSender<ToolCall>,
    /// The calls let out, by id.
    sent: Vec<String>,
    /// The latest call, held until it is known to be complete.
    held: Option<ToolCall>,
    /// The blocks that finished, and the model writing them: what is kept of a reply cut short.
    blocks: Vec<(usize, ContentBlock)>,
    model: String,
    /// The blocks seen to loop, which are never kept.
    looping: Vec<usize>,
}

impl Gate {
    /// A gate that lets calls out on `calls`, for a reply asked of `model`.
    const fn new(calls: mpsc::UnboundedSender<ToolCall>, model: String) -> Self {
        Self {
            calls,
            sent: Vec::new(),
            held: None,
            blocks: Vec::new(),
            model,
            looping: Vec::new(),
        }
    }

    fn release(&mut self) {
        if let Some(call) = self.held.take() {
            self.sent.push(call.id.clone());
            self.calls.send(call).ok();
        }
    }

    /// What a streamed event says about the calls so far.
    fn event(&mut self, event: &StreamEvent) {
        match event {
            StreamEvent::Started { model } => self.model.clone_from(model),
            StreamEvent::BlockFinished { index, block } => {
                self.blocks.push((*index, block.clone()));
            }
            _ => {}
        }
        match event {
            // An opaque block may be a fallback, which sets aside what came before: its end
            // decides.
            StreamEvent::BlockStarted {
                kind: BlockKind::Opaque { .. },
                ..
            } => {}
            StreamEvent::BlockFinished {
                block: ContentBlock::Opaque { value },
                ..
            } => {
                if value.get("type").and_then(serde_json::Value::as_str) == Some("fallback") {
                    self.held = None;
                } else {
                    self.release();
                }
            }
            // The block before this one is complete.
            StreamEvent::BlockStarted { .. } => self.release(),
            StreamEvent::BlockFinished {
                block:
                    ContentBlock::ToolUse {
                        id,
                        name,
                        input,
                        input_error,
                    },
                ..
            } => {
                self.release();
                self.held = Some(ToolCall {
                    id: id.clone(),
                    name: name.clone(),
                    input: input.clone(),
                    input_error: input_error.clone(),
                });
            }
            _ => {}
        }
    }

    /// What is left of a reply cut off while looping: the finished blocks, which the calls
    /// that started belong to. `None` when no call started, and nothing need be kept.
    fn cut(&mut self) -> Option<Response> {
        self.held = None;
        if self.sent.is_empty() {
            return None;
        }
        let content = std::mem::take(&mut self.blocks)
            .into_iter()
            .filter(|(index, block)| {
                !self.looping.contains(index)
                    && !matches!(block, ContentBlock::ToolUse { id, .. } if !self.sent.contains(id))
            })
            .map(|(_, block)| block)
            .collect();
        Some(Response {
            provider: None,
            id: None,
            model: self.model.clone(),
            content,
            stop_reason: StopReason::ToolUse,
            usage: Usage::default(),
        })
    }

    /// The reply ended. One that ended properly has all its calls: the one held, and any whose
    /// block never said it was complete. An early end drops the held one, whose arguments may
    /// be cut off.
    fn end(&mut self, response: &Response) {
        if unfinished(&response.stop_reason).is_some() {
            self.held = None;
            return;
        }
        self.release();
        for call in response.tool_calls() {
            if !self.sent.contains(&call.id) {
                self.sent.push(call.id.clone());
                self.calls.send(call).ok();
            }
        }
    }
}

/// How a streamed reply ended.
pub enum Replied {
    /// The operator cancelled; calls that had started stopped with the turn.
    Cancelled,
    /// The model failed.
    Failed(Error),
    /// The stream was cut short, stalled, or ended in a transient provider error before any text
    /// reached the operator and before any call ran: asking again repeats nothing that was seen
    /// or done.
    Stalled(Error),
    /// The reply looped on the same words before any call started, and was cut off.
    Looped,
    /// The reply, and what each call that ran returned, by call id.
    Done {
        response: Response,
        ran: HashMap<String, Done>,
    },
}

/// What one request of a run came to.
pub enum Asked {
    /// The reply, and what each call that ran returned.
    Reply {
        response: Box<Response>,
        ran: HashMap<String, Done>,
    },
    /// The operator cancelled.
    Cancelled,
    /// The request was refused as too big and the conversation was compacted; ask again.
    Again,
}

impl Agent {
    /// Sends the conversation and streams the reply. A refusal for size compacts the
    /// conversation, once per request (`reacted` remembers), instead of ending the run; the
    /// summary request's usage goes into `usage`.
    ///
    /// # Errors
    ///
    /// Returns the model's error when the request failed for any reason but size, or when it was
    /// refused for size again after a compaction.
    pub async fn ask(
        &mut self,
        specs: Vec<prometheus_ai::ToolSpec>,
        reacted: &mut bool,
        usage: &mut prometheus_ai::Usage,
        on_event: &mut (dyn FnMut(Event) + Send),
    ) -> Result<Asked, Error> {
        let request = Request {
            model: self.config.model.clone(),
            // The style as it stands now, so a change made while this run works reaches the
            // request it was made for, not only the next run.
            system: self.request_system(),
            messages: self.sendable(),
            tools: specs,
            max_tokens: self.config.max_tokens,
            default_max_tokens: self.output_budget(),
        };
        let replied = match self.reply(&request, on_event).await {
            // A reply that stalled with nothing shown and nothing run is asked for again, a
            // couple of times: the stall already cost minutes, and ending the run on it leaves
            // the operator to type "continue" into the same wait.
            Replied::Stalled(error) if self.stall_retries < MAX_STALL_RETRIES => {
                self.stall_retries += 1;
                tracing::warn!(
                    kind = "stall_retry",
                    attempt = self.stall_retries,
                    of = MAX_STALL_RETRIES,
                    model = %self.config.model,
                );
                let notice = format!(
                    "the reply was cut off before any text or call ({error}); asking again ({}/{})",
                    self.stall_retries, MAX_STALL_RETRIES
                );
                self.emit(Event::Notice(notice), on_event);
                return Ok(Asked::Again);
            }
            Replied::Stalled(error) => Replied::Failed(error),
            Replied::Looped if self.loop_retries == 0 => {
                self.loop_retries += 1;
                tracing::warn!(kind = "loop_retry", model = %self.config.model);
                let notice = "the reply was repeating itself, so it was cut off and thrown away; \
                              asking again";
                self.emit(Event::Notice(notice.to_owned()), on_event);
                return Ok(Asked::Again);
            }
            Replied::Looped => Replied::Failed(Error::Stream {
                kind: "repetition".to_owned(),
                message: "the reply was repeating itself again, so it was cut off; say what to do \
                          differently, or set `repetition_guard = false`"
                    .to_owned(),
            }),
            other => other,
        };
        match replied {
            Replied::Stalled(_) | Replied::Looped => {
                unreachable!("a stall or a loop is retried or turned into a failure above")
            }
            Replied::Done { response, ran } => {
                *reacted = false;
                self.stall_retries = 0;
                self.loop_retries = 0;
                Ok(Asked::Reply {
                    response: Box::new(response),
                    ran,
                })
            }
            Replied::Cancelled => Ok(Asked::Cancelled),
            Replied::Failed(error) => {
                // A budget the harness added on its own, refused by the server: ask again without
                // it, and not with it again for this model. Before the overflow check, whose
                // wording such a refusal can share.
                if request.default_max_tokens.is_some()
                    && request.max_tokens.is_none()
                    && error.is_output_limit_refusal()
                {
                    tracing::warn!(kind = "budget_backoff", model = %self.config.model);
                    self.budget_refused = Some(self.config.model.clone());
                    return Ok(Asked::Again);
                }
                let summarizing = self.recover_from_refusal(error, reacted, on_event).await?;
                crate::add_usage(usage, summarizing);
                Ok(Asked::Again)
            }
        }
    }

    /// Streams the reply to `request`, starting its calls as their blocks complete, and
    /// reporting every event to `on_event` as it happens.
    pub async fn reply(
        &self,
        request: &Request,
        on_event: &mut (dyn FnMut(Event) + Send),
    ) -> Replied {
        let tools = self.all_tools();
        let (events, mut happened) = mpsc::unbounded_channel::<Event>();
        let (calls, queued) = mpsc::unbounded_channel::<ToolCall>();
        let (close, closing) = oneshot::channel::<()>();
        let gate = Mutex::new(Gate::new(calls, request.model.clone()));
        // Whether any of the reply's text reached the operator: a reply cut off before that can
        // be asked for again without showing the same words twice.
        let shown = AtomicBool::new(false);
        let looped = CancellationToken::new();
        let mut watched = self
            .context
            .repetition_guard
            .then(repetition::Reply::default);
        let mut forward = {
            let (events, gate, shown) = (events.clone(), &gate, &shown);
            let looped = looped.clone();
            move |event: StreamEvent| {
                if let Some(index) = watched.as_mut().and_then(|watched| watched.looped(&event)) {
                    gate.lock()
                        .unwrap_or_else(PoisonError::into_inner)
                        .looping
                        .push(index);
                    looped.cancel();
                }
                if matches!(event, StreamEvent::TextDelta { .. }) {
                    shown.store(true, Ordering::Relaxed);
                }
                gate.lock()
                    .unwrap_or_else(PoisonError::into_inner)
                    .event(&event);
                events.send(Event::Model(event)).ok();
            }
        };
        events.send(Event::Requested).ok();
        let stream = self.model.stream(request, &mut forward);
        let schedule = self.schedule(&tools, queued, closing, events);
        tokio::pin!(stream, schedule);
        let cancel = self.context.cancel.clone();
        let mut close = Some(close);
        let mut streamed: Option<Result<Response, Error>> = None;
        let mut cancelled = false;
        // Whether a looping reply was cut off: its stream is not read again.
        let mut cut = false;
        let ran = loop {
            if looped.is_cancelled() && !cut && !cancelled && streamed.is_none() {
                cut = true;
                streamed = self.keep_cut(&gate, on_event).map(Ok);
                if let Some(close) = close.take() {
                    close.send(()).ok();
                }
            }
            tokio::select! {
                result = &mut stream, if streamed.is_none() && !cancelled && !cut => {
                    // What streamed so far is shown first, then the reply's end.
                    while let Ok(event) = happened.try_recv() {
                        self.pass(event, on_event);
                    }
                    // A loop seen in the last piece is dealt with above, not taken as a reply.
                    if looped.is_cancelled() {
                        continue;
                    }
                    if let Ok(response) = &result {
                        self.ended(response, on_event);
                        gate.lock().unwrap_or_else(PoisonError::into_inner).end(response);
                    }
                    streamed = Some(result);
                    if let Some(close) = close.take() {
                        close.send(()).ok();
                    }
                }
                Some(event) = happened.recv() => self.pass(event, on_event),
                ran = &mut schedule => break ran,
                () = cancel.cancelled(), if !cancelled => {
                    cancelled = true;
                    if let Some(close) = close.take() {
                        close.send(()).ok();
                    }
                }
            }
        };
        while let Ok(event) = happened.try_recv() {
            self.pass(event, on_event);
        }
        match streamed {
            _ if cancelled => Replied::Cancelled,
            None if cut => Replied::Looped,
            Some(Ok(response)) => {
                self.declined(&response, &ran, on_event);
                Replied::Done { response, ran }
            }
            Some(Err(error))
                if error.is_cut_stream() && !shown.load(Ordering::Relaxed) && ran.is_empty() =>
            {
                Replied::Stalled(error)
            }
            Some(Err(error)) => Replied::Failed(error),
            None => Replied::Cancelled,
        }
    }

    /// Reports what is kept of a reply cut off for looping, when anything is.
    fn keep_cut(
        &self,
        gate: &Mutex<Gate>,
        on_event: &mut (dyn FnMut(Event) + Send),
    ) -> Option<Response> {
        let response = gate.lock().unwrap_or_else(PoisonError::into_inner).cut()?;
        let notice = "the reply was repeating itself, so it was cut off; the calls it had made \
                      are kept";
        self.emit(Event::Notice(notice.to_owned()), on_event);
        self.ended(&response, on_event);
        Some(response)
    }

    /// Passes an event on: the model's deltas to the watcher and caller only, everything else
    /// through the mind as well.
    fn pass(&self, event: Event, on_event: &mut (dyn FnMut(Event) + Send)) {
        if let Some(watch) = &self.watch {
            let mut watch = watch.lock().unwrap_or_else(PoisonError::into_inner);
            match &event {
                Event::Model(StreamEvent::TextDelta { text, .. }) => {
                    watch.delta(crate::watch::Stream::Text, text);
                }
                Event::Model(StreamEvent::ThinkingDelta { text, .. }) => {
                    watch.delta(crate::watch::Stream::Thinking, text);
                }
                _ => {}
            }
        }
        if matches!(event, Event::Model(_)) {
            on_event(event);
        } else {
            self.emit(event, on_event);
        }
    }

    /// Reports the reply's end, then the reply itself, as soon as the stream has ended.
    fn ended(&self, response: &Response, on_event: &mut (dyn FnMut(Event) + Send)) {
        self.emit(
            Event::TurnEnded {
                model: response.model.clone(),
                provider: response.provider.clone(),
                stop_reason: response.stop_reason.clone(),
                usage: response.usage,
            },
            on_event,
        );
        self.emit(Event::Appended(response.clone().into_message()), on_event);
    }

    /// Says which calls ran although the server set their attempt aside for another model.
    fn declined(
        &self,
        response: &Response,
        ran: &HashMap<String, Done>,
        on_event: &mut (dyn FnMut(Event) + Send),
    ) {
        let kept: Vec<String> = response
            .tool_calls()
            .into_iter()
            .map(|call| call.id)
            .collect();
        for id in ran.keys().filter(|id| !kept.contains(id)) {
            self.emit(
                Event::Notice(format!(
                    "call {id} ran before the server fell back to another model; the new reply \
                     does not include it, so its result was set aside"
                )),
                on_event,
            );
        }
    }

    /// Runs the calls that arrive on `queued` until `closing` fires and every call is done, by
    /// the rules: read-only calls together, any other call alone and in order. Reports through
    /// `events`; returns what each call returned, by id.
    async fn schedule(
        &self,
        tools: &[Arc<dyn Tool>],
        mut queued: mpsc::UnboundedReceiver<ToolCall>,
        mut closing: oneshot::Receiver<()>,
        events: mpsc::UnboundedSender<Event>,
    ) -> HashMap<String, Done> {
        let (nested, mut nested_events) = mpsc::unbounded_channel::<(String, Event)>();
        let mut running = FuturesUnordered::new();
        let mut ran = HashMap::new();
        let mut closed = false;
        loop {
            tokio::select! {
                Some(call) = queued.recv() => {
                    let read_only = call.input_error.is_none()
                        && find(tools, &call.name).is_some_and(|tool| tool.is_read_only(&call.input));
                    // A call that may change something waits for those before it, and so does one
                    // that is about what they found.
                    let alone = !read_only
                        || find(tools, &call.name)
                            .is_some_and(|tool| tool.waits_for_siblings(&call.input));
                    if alone {
                        while let Some((call, done)) = running.next().await {
                            while let Ok((tag, event)) = nested_events.try_recv() {
                                events.send(Event::Subagent { call: tag, event: Box::new(event) }).ok();
                            }
                            Self::finished(&call, done, &events, &mut ran);
                        }
                    }
                    Self::started(tools, &call, &events);
                    let nested = nested.clone();
                    if alone {
                        // It runs alone; its subagent's steps still come through meanwhile.
                        let run = self.run_call(tools, &call, nested);
                        tokio::pin!(run);
                        let done = loop {
                            tokio::select! {
                                done = &mut run => break done,
                                Some((tag, event)) = nested_events.recv() => {
                                    events.send(Event::Subagent { call: tag, event: Box::new(event) }).ok();
                                }
                            }
                        };
                        // Sending on this unbounded channel completes before the call returns, so
                        // everything nested is queued now. Forward it before the call's own end.
                        while let Ok((tag, event)) = nested_events.try_recv() {
                            events.send(Event::Subagent { call: tag, event: Box::new(event) }).ok();
                        }
                        Self::finished(&call, done, &events, &mut ran);
                    } else {
                        running.push(async move {
                            let done = self.run_call(tools, &call, nested).await;
                            (call, done)
                        });
                    }
                }
                Some((call, done)) = running.next(), if !running.is_empty() => {
                    while let Ok((tag, event)) = nested_events.try_recv() {
                        events.send(Event::Subagent { call: tag, event: Box::new(event) }).ok();
                    }
                    Self::finished(&call, done, &events, &mut ran);
                }
                Some((tag, event)) = nested_events.recv() => {
                    events.send(Event::Subagent { call: tag, event: Box::new(event) }).ok();
                }
                _ = &mut closing, if !closed => closed = true,
                else => break,
            }
            if closed && running.is_empty() && queued.is_empty() {
                break;
            }
        }
        while let Ok((tag, event)) = nested_events.try_recv() {
            events
                .send(Event::Subagent {
                    call: tag,
                    event: Box::new(event),
                })
                .ok();
        }
        ran
    }

    fn started(tools: &[Arc<dyn Tool>], call: &ToolCall, events: &mpsc::UnboundedSender<Event>) {
        events
            .send(Event::ToolStarted {
                id: call.id.clone(),
                name: call.name.clone(),
                summary: find(tools, &call.name)
                    .map_or_else(String::new, |tool| tool.summary(&call.input)),
            })
            .ok();
    }

    fn finished(
        call: &ToolCall,
        done: Done,
        events: &mpsc::UnboundedSender<Event>,
        ran: &mut HashMap<String, Done>,
    ) {
        for notice in &done.notices {
            events.send(Event::Notice(notice.clone())).ok();
        }
        for decision in &done.decisions {
            events.send(Event::Decision(decision.clone())).ok();
        }
        events
            .send(Event::ToolFinished {
                id: call.id.clone(),
                name: call.name.clone(),
                outcome: done.outcome.clone(),
                elapsed: done.elapsed,
                saved: done.saved.clone(),
            })
            .ok();
        ran.insert(call.id.clone(), done);
    }
}
