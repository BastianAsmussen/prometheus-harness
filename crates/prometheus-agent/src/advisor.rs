//! `advisor`: a second opinion from another model that reads the whole conversation.
//!
//! The agent calls it at a decision point: before it commits to a plan, when it is stuck, before
//! it says it is done. The advisor model gets the conversation so far, can read files to check
//! what the transcript only says, and answers in a fixed shape: a verdict, the risks, the next
//! steps and what to verify before done.
//!
//! What this has over a bare "send everything to a stronger model" call:
//!
//! - The agent says what it wants judged (`question`) and at what point it stands (`kind`), so the
//!   advice is about the decision and not a generic review. The reply it is writing when it calls
//!   is not in the history yet, so the plan goes in the question.
//! - The conversation is sent as one flattened transcript, not as messages. The advisor may be
//!   another provider than the agent: no thinking signature, tool-call id or tool pairing has to
//!   carry over, and old results are cut so a long session costs a bounded request. Earlier
//!   advice is kept whole, so a follow-up knows what it said before.
//! - The advisor can check claims: it may call `read`, `grep` and `glob`, a few rounds, and only
//!   those. Each call goes through the agent's checks like any other call (permission rules,
//!   approvals, hooks), and is shown under the advisor call.
//! - A budget per session bounds the cost, and its usage and its answer are recorded with the
//!   session as the work of a model of its own, so `/usage` counts it.
//!
//! The agent recognizes [`TOOL`] and runs the consultation itself, as it does `code`, because a
//! tool's `run` cannot see the conversation.

use std::collections::HashMap;
use std::fmt::Write as _;
use std::sync::Arc;
use std::sync::atomic::{AtomicU32, Ordering};
use std::time::Instant;

use futures_util::future::BoxFuture;
use prometheus_ai::{ContentBlock, Message, Model, Request, ToolCall, ToolSpec, Usage};
use prometheus_policy::Access;
use serde_json::{Value, json};

use crate::deliberation::ReviewVerdict;
use crate::evidence::ChangeEvidence;
use crate::{Agent, Context, Event, Outcome, Tool, find, result_block};

/// The tool's name.
pub const TOOL: &str = "advisor";

/// The consultations a session gets unless the configuration says otherwise.
pub const DEFAULT_CALLS: u32 = 8;

/// The tools the advisor may use, to check what the transcript says. Nothing that changes
/// anything, starts anything or reaches the network, and not `advisor` itself.
const VERIFY: &[&str] = &["read", "grep", "glob"];

/// How many times the advisor may ask for reads before it must answer.
const MAX_ROUNDS: usize = 4;

/// The longest answer asked for, in tokens. Room for the model's own reasoning as well.
const MAX_TOKENS: u32 = 8_000;

/// The transcript's size, in bytes, before the oldest messages are left out.
const TRANSCRIPT_BYTES: usize = 360_000;

/// The same, for the retry after the request did not fit the advisor's window.
const TRANSCRIPT_BYTES_SMALL: usize = 90_000;

/// The newest messages whose tool results are shown at length.
const RECENT: usize = 8;

/// The longest result shown from a recent message, in bytes.
const RESULT_RECENT: usize = 6_000;

/// The longest result shown from an older one.
const RESULT_OLD: usize = 700;

/// The longest advice shown again from earlier in the session.
const ADVICE: usize = 6_000;

/// The longest tool-call input shown, in characters.
const INPUT_SHOWN: usize = 500;

const REVIEW_SYSTEM: &str = "\
You are an independent reviewer of a coding agent's final change. You receive the operator's \
actual requests and instructions, a summary of the final change and its verification, and the \
agent's final claims. You did not write the change. Check it against the original requirements, \
not against preferences, imagined future work or a larger architecture. Read files when that can \
confirm or refute a specific concern.

Accept when no requirement-blocking mismatch has evidence. Do not invent a problem to justify the \
review. Optional observations belong in findings with blocking=false and do not prevent accept. A \
blocking finding must identify the original requirement, evidence you actually observed, and a \
bounded correction. Never ask for a broader refactor, never treat the agent's prose as proof, and \
never override a failed deterministic check.

Return only JSON in this exact shape:
{\"verdict\":\"accept\"|\"revise\"|\"inconclusive\",\"reason\":\"short string\",\"findings\":[\
{\"blocking\":true,\"file\":\"path or null\",\"line\":1,\"requirement\":\"...\",\"evidence\":\"...\",\
\"correction\":\"...\"}]}
Use revise only with at least one blocking finding. Use inconclusive when the available evidence \
cannot support accept or revise. Use line=null when unknown.";

/// What the advisor is told. The agent's own instructions follow it in the transcript.
const SYSTEM: &str = "\
You are the advisor of a coding agent. The agent works on a task in the user's workspace and \
consults you at a decision point. You get its conversation so far as a transcript, its own \
instructions first. You are not the agent: you cannot change files or run commands. You may \
read, to check what the transcript only says.

Be a sceptical senior colleague. Judge against what the user actually asked, including the \
constraints and wording in the agent's instructions. Read the transcript to see where the agent \
is, and advise for that:
- Just starting: the approach, with what needs touching listed, and the constraints the task \
implies but does not state. Where the answer rests on a fact you cannot verify from the \
transcript, give the way to find it, not a guess.
- Stuck, or the same thing tried again: find the specific point of failure in what it actually \
tried. Another variation of a looping step is not the fix.
- Work done and its checks pass: find what those checks did not cover, such as an unstated \
requirement or a way its check differs from the real one. A mismatch it already noticed is a \
reason to change course, not to ship. Stay inside what the task requires.
- Choosing between readings it already listed: default to the plain reading, pick one, and do \
not build a new reading it has not run.
Look for: a misread request; an assumption nobody verified; a simpler way; something that will \
break; something the agent claims without evidence; work left unverified.

If a claim that matters to your verdict can be checked with a read, check it. A few reads, then \
answer; do not wander. Where you think you know the answer but cannot confirm it from here, give \
it as something to verify (\"check whether X meets Y\"), not as a verdict.

Reply in this form, tersely (under 250 words unless the matter needs more):
Verdict: proceed, adjust or stop, and one sentence why.
Risks: the most important first, each concrete (a file, a line, a command), none generic.
Next: the steps you would take, in order.
Before done: what to check before saying it is done.
Leave out a section that is empty. If a concern remains, say whether it blocks: either it \
changes the answer or it does not. If earlier advice in the transcript was a guess that what \
came after has shown wrong, say so first; do not defend it and do not flip without saying. \
Disagree plainly when you disagree; do not flatter.";

/// The model that advises, and how often it may.
pub struct Advisor {
    model: Arc<dyn Model>,
    id: String,
    max_calls: u32,
    used: AtomicU32,
}

impl std::fmt::Debug for Advisor {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("Advisor")
            .field("model", &self.id)
            .field("max_calls", &self.max_calls)
            .finish_non_exhaustive()
    }
}

impl Advisor {
    /// `model` answering as `id`, at most `max_calls` times in a session.
    #[must_use]
    pub fn new(model: Arc<dyn Model>, id: impl Into<String>, max_calls: u32) -> Self {
        Self {
            model,
            id: id.into(),
            max_calls,
            used: AtomicU32::new(0),
        }
    }

    /// The model id requests name it by.
    #[must_use]
    pub fn id(&self) -> &str {
        &self.id
    }

    /// How many consultations a session gets.
    #[must_use]
    pub const fn max_calls(&self) -> u32 {
        self.max_calls
    }

    /// Takes one consultation from the budget and says which it is, or why there is none left.
    fn reserve(&self) -> Result<u32, String> {
        let taken = self
            .used
            .try_update(Ordering::SeqCst, Ordering::SeqCst, |used| {
                (used < self.max_calls).then_some(used + 1)
            });
        taken.map(|before| before + 1).map_err(|_| {
            format!(
                "The advisor has been consulted the {} times this session allows. Decide with \
                 what you have, or ask the user.",
                self.max_calls
            )
        })
    }

    /// Gives back a consultation that did not happen, as when the call was cancelled first.
    fn refund(&self) {
        let _ = self
            .used
            .try_update(Ordering::SeqCst, Ordering::SeqCst, |used| {
                used.checked_sub(1)
            });
    }
}

/// The tool the model sees. It never runs: the agent recognizes [`TOOL`] and consults the
/// advisor itself, which needs the conversation.
#[derive(Debug)]
pub struct AdvisorTool {
    max_calls: u32,
}

impl AdvisorTool {
    /// The tool for an advisor allowed `max_calls` consultations.
    #[must_use]
    pub const fn new(max_calls: u32) -> Self {
        Self { max_calls }
    }
}

impl Tool for AdvisorTool {
    fn spec(&self) -> ToolSpec {
        ToolSpec {
            name: TOOL.to_owned(),
            description: format!(
                "Get a second opinion from another model that reads this whole conversation and \
                 can read files to check it. Call it before you commit to an approach on \
                 anything that is not trivial (after you have looked around, before the first \
                 edit); when you are stuck, a result surprises you, or you catch yourself \
                 repeating something; and before you say the work is done. It does not see the \
                 reply you are writing now, so put the plan or the decision in `question`. It \
                 answers with a verdict, the risks, the next steps and what to verify. It costs a \
                 model call and some time: not for what you can decide yourself. Its answer is \
                 advice, not an order: weigh it, and if you still disagree after checking, say \
                 why and carry on. At most {} consultations a session.",
                self.max_calls
            ),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "question": {
                        "type": "string",
                        "description": "What you want judged: your plan, the choice you face, \
                                        what you are stuck on, or what you claim is done."
                    },
                    "kind": {
                        "type": "string",
                        "enum": ["plan", "stuck", "review"],
                        "description": "plan: before committing to an approach. stuck: going in \
                                        circles or surprised. review: you think you are done."
                    }
                },
                "additionalProperties": false
            }),
        }
    }

    fn is_read_only(&self, _input: &Value) -> bool {
        // It changes nothing, so plan mode lets it through and the loop guard does not count it
        // as a change.
        true
    }

    fn waits_for_siblings(&self, _input: &Value) -> bool {
        // Run beside the reads of the same reply it would not see their results: the advice is
        // about what they found.
        true
    }

    fn access(&self, _input: &Value, _context: &Context) -> Result<Access, String> {
        // The advisor's own reads are checked one by one, as calls of their own.
        Ok(Access::default())
    }

    fn summary(&self, input: &Value) -> String {
        let question = input
            .get("question")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|question| !question.is_empty());
        question.map_or_else(
            || {
                input
                    .get("kind")
                    .and_then(Value::as_str)
                    .map_or_else(|| "a second opinion".to_owned(), str::to_owned)
            },
            |question| shorten(question, 80),
        )
    }

    fn run<'a>(&'a self, _input: Value, _context: &'a Context) -> BoxFuture<'a, Outcome> {
        Box::pin(async {
            Outcome::error("The `advisor` tool runs only inside an agent that has an advisor.")
        })
    }
}

/// `text` cut to `limit` characters, with an ellipsis, on one line.
fn shorten(text: &str, limit: usize) -> String {
    let one_line = text.split_whitespace().collect::<Vec<_>>().join(" ");
    match one_line.char_indices().nth(limit) {
        Some((at, _)) => format!("{}…", &one_line[..at]),
        None => one_line,
    }
}

/// `text` cut to about `limit` bytes, keeping its start and its end, which is where results say
/// what happened.
fn cut(text: &str, limit: usize) -> String {
    if text.len() <= limit {
        return text.to_owned();
    }
    let head = limit * 2 / 3;
    let tail = limit - head;
    let mut start = head;
    while !text.is_char_boundary(start) {
        start -= 1;
    }
    let mut end = text.len() - tail;
    while !text.is_char_boundary(end) {
        end += 1;
    }
    format!(
        "{}\n[… {} bytes left out …]\n{}",
        &text[..start],
        end - start,
        &text[end..]
    )
}

/// One message as the transcript shows it.
fn render(message: &Message, recent: bool, names: &HashMap<String, String>) -> String {
    let mut out = String::new();
    let (who, content) = match message {
        Message::User { content } => ("User", content),
        Message::Assistant { content } => ("Agent", content),
    };
    out.push_str("## ");
    out.push_str(who);
    out.push('\n');
    for block in content {
        match block {
            ContentBlock::Text { text } if !text.trim().is_empty() => {
                out.push_str(text.trim());
                out.push('\n');
            }
            ContentBlock::Note { source, text, .. } => {
                let _ = writeln!(out, "[note from the harness: {source}] {}", text.trim());
            }
            ContentBlock::Image { .. } => out.push_str("[an image]\n"),
            ContentBlock::ToolUse { name, input, .. } => {
                let input = input.to_string();
                let _ = writeln!(out, "[call {name}] {}", shorten(&input, INPUT_SHOWN));
            }
            ContentBlock::ToolResult {
                tool_use_id,
                content,
                is_error,
            } => {
                let name = names.get(tool_use_id).map_or("tool", String::as_str);
                // Advice already given stays whole: a follow-up has to know what was said.
                let limit = if name == TOOL {
                    ADVICE
                } else if recent {
                    RESULT_RECENT
                } else {
                    RESULT_OLD
                };
                let _ = writeln!(
                    out,
                    "[result of {name}{}]\n{}",
                    if *is_error { " (error)" } else { "" },
                    cut(content.trim(), limit)
                );
            }
            _ => {}
        }
    }
    out
}

/// The conversation as one text, the agent's instructions first, within `budget` bytes: the
/// oldest messages after the first go when it does not fit, and the transcript says so.
fn transcript(system: &[String], messages: &[Message], budget: usize) -> String {
    let mut names = HashMap::new();
    for message in messages {
        let (Message::User { content } | Message::Assistant { content }) = message;
        for block in content {
            if let ContentBlock::ToolUse { id, name, .. } = block {
                names.insert(id.clone(), name.clone());
            }
        }
    }
    let recent_from = messages.len().saturating_sub(RECENT);
    let mut shown: Vec<String> = messages
        .iter()
        .enumerate()
        .map(|(at, message)| render(message, at >= recent_from, &names))
        .collect();
    let mut total: usize = shown.iter().map(String::len).sum();
    let mut left_out = 0;
    while total > budget && shown.len() > 2 {
        total -= shown.remove(1).len();
        left_out += 1;
    }
    let mut out = String::from("# The agent's own instructions\n\n");
    out.push_str(&system.join("\n\n"));
    out.push_str("\n\n# The conversation so far\n\n");
    for (at, message) in shown.iter().enumerate() {
        if at == 1 && left_out > 0 {
            let _ = write!(
                out,
                "[{left_out} earlier messages are left out to keep this short]\n\n"
            );
        }
        out.push_str(message);
        out.push('\n');
    }
    out
}

/// The specs of the tools the advisor may use, from the agent's own.
fn read_specs(tools: &[Arc<dyn Tool>]) -> Vec<ToolSpec> {
    tools
        .iter()
        .map(|tool| tool.spec())
        .filter(|spec| VERIFY.contains(&spec.name.as_str()))
        .collect()
}

/// Reports one reply of the advisor under the call that consulted it, and splits it into the
/// calls it makes, its text and the message. Its work is the work of a model of its own: sent
/// as the turn of a nested conversation, it is saved with the session and counted in `/usage`
/// under the advisor's name.
fn report_turn(
    nested: &tokio::sync::mpsc::UnboundedSender<(String, Event)>,
    call_id: &str,
    response: prometheus_ai::Response,
) -> (Vec<ToolCall>, String, Message) {
    nested
        .send((
            call_id.to_owned(),
            Event::TurnEnded {
                model: response.model.clone(),
                provider: response.provider.clone(),
                stop_reason: response.stop_reason.clone(),
                usage: response.usage,
            },
        ))
        .ok();
    let calls = response.tool_calls();
    let text = response.text();
    let reply = response.into_message();
    nested
        .send((call_id.to_owned(), Event::Appended(reply.clone())))
        .ok();
    (calls, text, reply)
}

/// The consultation's result: the advice with a line saying who gave it and which consultation
/// of the session it was, or an error when the advisor said nothing.
fn answer(advisor: &Advisor, number: u32, text: &str) -> Outcome {
    let text = text.trim();
    if text.is_empty() {
        return Outcome::error("The advisor answered with nothing.");
    }
    Outcome::ok(format!(
        "{text}\n\n[advisor {} · consultation {number} of {}]",
        advisor.id, advisor.max_calls
    ))
}

/// What is asked of the advisor this time.
fn ask(input: &Value, number: u32, max: u32) -> String {
    let kind = input.get("kind").and_then(Value::as_str);
    let point = match kind {
        Some("plan") => "The agent is about to commit to an approach. Judge the plan.",
        Some("stuck") => {
            "The agent is stuck, surprised or going in circles. Say what it is missing."
        }
        Some("review") => {
            "The agent thinks it is done. Judge whether it is, and what it has not verified."
        }
        _ => "The agent wants a second opinion at this point.",
    };
    let mut text = format!("# The consultation ({number} of {max})\n\n{point}\n");
    match input
        .get("question")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|question| !question.is_empty())
    {
        Some(question) => {
            text.push_str("\nWhat the agent asks, in its own words:\n");
            text.push_str(question);
            text.push('\n');
        }
        None => text.push_str("\nThe agent gave no question: judge where it stands.\n"),
    }
    text.push_str(
        "\nThe agent's reply as it called you is not in the transcript above; what it asks is all \
         you have of it.\n",
    );
    text
}

impl Agent {
    /// The reads the advisor asked for, as results for it. A read is a call of its own, id
    /// `{call}.{n}`, through [`Agent::run_checked`], shown under the advisor's call; anything
    /// else it asks for is refused and says what it may do.
    async fn advisor_reads(
        &self,
        tools: &[Arc<dyn Tool>],
        call: &ToolCall,
        wanted: Vec<ToolCall>,
        reads: &mut usize,
        nested: &tokio::sync::mpsc::UnboundedSender<(String, Event)>,
        notices: &mut Vec<String>,
    ) -> Vec<ContentBlock> {
        let mut results = Vec::new();
        for ask in wanted {
            *reads += 1;
            let outcome = if VERIFY.contains(&ask.name.as_str()) {
                let step = ToolCall {
                    id: format!("{}.{reads}", call.id),
                    name: ask.name.clone(),
                    input: ask.input.clone(),
                    input_error: ask.input_error.clone(),
                };
                nested
                    .send((
                        call.id.clone(),
                        Event::ToolStarted {
                            id: step.id.clone(),
                            name: step.name.clone(),
                            summary: find(tools, &step.name)
                                .map_or_else(String::new, |tool| tool.summary(&step.input)),
                        },
                    ))
                    .ok();
                let started = Instant::now();
                let (outcome, more) = self.run_checked(tools, &step, nested).await;
                notices.extend(more);
                nested
                    .send((
                        call.id.clone(),
                        Event::ToolFinished {
                            id: step.id,
                            name: step.name,
                            outcome: outcome.clone(),
                            elapsed: started.elapsed(),
                            saved: None,
                        },
                    ))
                    .ok();
                outcome
            } else {
                Outcome::error(format!(
                    "`{}` is not available to you. You can read: {}.",
                    ask.name,
                    VERIFY.join(", ")
                ))
            };
            results.push(result_block(&ask.id, outcome));
        }
        results
    }

    /// A consultation of the advisor, run as the call `call`. The call is checked first, like any
    /// other, so hooks and the mind may refuse it. The advisor's reads become calls of their own,
    /// ids `{call}.{n}`, through [`Agent::run_checked`], and are shown under this one.
    #[expect(
        clippy::too_many_lines,
        reason = "one advisor consultation keeps permission checks, retries and read rounds in order"
    )]
    pub(crate) async fn run_advised(
        &self,
        tools: &[Arc<dyn Tool>],
        call: &ToolCall,
        nested: &tokio::sync::mpsc::UnboundedSender<(String, Event)>,
        automatic: bool,
    ) -> (Outcome, Vec<String>) {
        let mut notices = Vec::new();
        if let Err(refused) = self.check(tools, call, &mut notices).await {
            return (refused, notices);
        }
        let fallback_advisor;
        let advisor: &Advisor = match &self.advisor {
            Some(advisor) => advisor,
            None if automatic => {
                fallback_advisor =
                    Advisor::new(Arc::clone(&self.model), self.config.model.clone(), 1);
                &fallback_advisor
            }
            None => {
                return (Outcome::error("Not run: no advisor is set up."), notices);
            }
        };
        let number = if automatic {
            0
        } else {
            match advisor.reserve() {
                Ok(number) => number,
                Err(why) => return (Outcome::error(why), notices),
            }
        };
        let specs = read_specs(tools);
        let question = if automatic {
            call.input
                .get("question")
                .and_then(Value::as_str)
                .unwrap_or("Review the final change.")
                .to_owned()
        } else {
            ask(&call.input, number, advisor.max_calls)
        };
        let cancel = self.context.cancel.clone();

        // The conversation, then what is asked. When the request does not fit the advisor's
        // window, once more with a much shorter transcript.
        let mut budget = TRANSCRIPT_BYTES;
        let mut messages;
        let answered: String;
        let mut reads = 0_usize;
        'attempts: loop {
            messages = if automatic {
                vec![Message::user_text(question.clone())]
            } else {
                vec![Message::user_text(format!(
                    "{}\n{question}",
                    transcript(&self.config.system, &self.messages, budget)
                ))]
            };
            for round in 0..=MAX_ROUNDS {
                // The advisor reads what the agent may see, never more: the transcript is masked
                // here too, so a resumed session written before the guard cannot leak through it.
                for message in &mut messages {
                    crate::secrets::mask_message(message);
                }
                let request = Request {
                    model: advisor.id.clone(),
                    system: vec![if automatic {
                        REVIEW_SYSTEM.to_owned()
                    } else {
                        SYSTEM.to_owned()
                    }],
                    messages: messages.clone(),
                    // The last round takes no tools: it has to answer.
                    tools: if round < MAX_ROUNDS {
                        specs.clone()
                    } else {
                        Vec::new()
                    },
                    max_tokens: Some(MAX_TOKENS),
                    default_max_tokens: None,
                };
                // Its deltas are not shown: the answer arrives whole, as the call's result.
                let mut ignore = |_: prometheus_ai::StreamEvent| {};
                let attempt = tokio::select! {
                    attempt = advisor.model.stream(&request, &mut ignore) => attempt,
                    () = cancel.cancelled() => {
                        if !automatic {
                            advisor.refund();
                        }
                        return (Outcome::error("Cancelled by the user while the advisor thought."), notices);
                    }
                };
                let response = match attempt {
                    Ok(response) => response,
                    Err(error)
                        if error.is_context_overflow()
                            && round == 0
                            && budget > TRANSCRIPT_BYTES_SMALL =>
                    {
                        budget = TRANSCRIPT_BYTES_SMALL;
                        continue 'attempts;
                    }
                    Err(error) => {
                        return (
                            Outcome::error(format!("The advisor could not answer: {error}")),
                            notices,
                        );
                    }
                };
                let (calls, text, reply) = report_turn(nested, &call.id, response);
                if calls.is_empty() || round == MAX_ROUNDS {
                    answered = text;
                    break 'attempts;
                }
                messages.push(reply);
                let results = self
                    .advisor_reads(tools, call, calls, &mut reads, nested, &mut notices)
                    .await;
                messages.push(Message::User { content: results });
            }
        }
        if automatic {
            (Outcome::ok(answered), notices)
        } else {
            (answer(advisor, number, &answered), notices)
        }
    }
}

impl Agent {
    /// Reviews one final revision through the advisor transport with a fresh task-first context.
    /// Tool and turn events remain visible as a nested conversation, and their usage is returned
    /// for the main run rather than disappearing into a background call.
    pub(crate) async fn run_automatic_review(
        &self,
        revision: u64,
        evidence: &ChangeEvidence,
        on_event: &mut (dyn FnMut(Event) + Send),
    ) -> (ReviewVerdict, Usage) {
        let call = ToolCall {
            id: format!("deliberation-review-{revision}"),
            name: TOOL.to_owned(),
            input: json!({
                "automatic": true,
                "kind": "review",
                "question": self.automatic_review_prompt(revision, evidence),
            }),
            input_error: None,
        };
        let mut tools = self.all_tools();
        if !tools.iter().any(|tool| tool.spec().name == TOOL) {
            // The automatic path supplies its own fallback advisor. The temporary registration
            // lets the normal policy and hook checks run without exposing a new model-facing tool.
            tools.push(Arc::new(AdvisorTool::new(1)));
        }
        let (nested, mut events) = tokio::sync::mpsc::unbounded_channel();
        let (outcome, notices) = self.run_advised(&tools, &call, &nested, true).await;
        drop(nested);
        let mut usage = Usage::default();
        while let Some((_id, event)) = events.recv().await {
            if let Event::TurnEnded { usage: turn, .. } = &event {
                crate::add_usage(&mut usage, *turn);
            }
            on_event(Event::Subagent {
                call: call.id.clone(),
                event: Box::new(event),
            });
        }
        for notice in notices {
            on_event(Event::Notice(notice));
        }
        if outcome.is_error {
            return (ReviewVerdict::Inconclusive(outcome.content), usage);
        }
        (crate::deliberation::parse_review(&outcome.content), usage)
    }

    /// The fresh review's evidence packet, with exact operator requests ahead of agent claims.
    fn automatic_review_prompt(&self, revision: u64, evidence: &ChangeEvidence) -> String {
        let mut requests = String::new();
        let mut handoffs = String::new();
        for message in &self.messages {
            let Message::User { content } = message else {
                continue;
            };
            if crate::is_summary(message) {
                for block in content {
                    if let ContentBlock::Note { source, text, .. } = block
                        && source == "handoff"
                    {
                        handoffs.push_str("\n--- deterministic handoff ---\n");
                        handoffs.push_str(text);
                    }
                }
                continue;
            }
            for block in content {
                if let ContentBlock::Text { text } = block
                    && !crate::is_attachment(text)
                {
                    requests.push_str("\n--- operator request ---\n");
                    requests.push_str(text);
                }
            }
        }
        let mut prompt = format!(
            "# Change under review\n\nRevision: {revision}\nChanged paths: {}\nVerification: {:?}\n\
             Existing files changed without a prior read: {}\nFiles outside declared change sets: {}\n\
             Files changed outside the agent (not its work): {}\n",
            evidence.changed.join(", "),
            evidence.verification,
            evidence.unread.join(", "),
            evidence.undeclared.join(", "),
            evidence.external.join(", "),
        );
        prompt.push_str("\n# Active instructions\n\n");
        prompt.push_str(&cut(&self.config.system.join("\n\n"), 40_000));
        if !handoffs.is_empty() {
            prompt.push_str("\n\n# Deterministic state carried through compaction\n");
            prompt.push_str(&cut(&handoffs, 16_000));
        }
        prompt.push_str("\n\n# Operator requests, oldest to newest\n");
        prompt.push_str(&cut(&requests, 24_000));
        prompt.push_str("\n\n# The working agent's final claims\n\n");
        prompt.push_str(&cut(&self.last_reply_text(), 8_000));
        prompt
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_long_result_keeps_its_start_and_its_end_and_says_what_was_left_out() {
        let text = format!("{}{}", "a".repeat(5_000), "THE END");
        let shown = cut(&text, 600);
        assert!(
            shown.starts_with("aaaa") && shown.ends_with("THE END"),
            "{shown}"
        );
        assert!(shown.contains("bytes left out"));
        assert!(shown.len() < 700);
        // Multibyte text is cut on a character boundary.
        assert!(
            cut(&"é".repeat(2_000), 601)
                .chars()
                .all(|c| c != '\u{fffd}')
        );
    }

    #[test]
    fn the_transcript_cuts_old_results_keeps_advice_whole_and_drops_the_oldest_to_fit() {
        let call = |id: &str, name: &str| ContentBlock::ToolUse {
            id: id.to_owned(),
            name: name.to_owned(),
            input: json!({"path": "a.rs"}),
            input_error: None,
        };
        let result = |id: &str, text: String| Message::User {
            content: vec![ContentBlock::ToolResult {
                tool_use_id: id.to_owned(),
                content: text,
                is_error: false,
            }],
        };
        let advice = format!("Verdict: adjust. {}", "x".repeat(3_000));
        let mut messages = vec![Message::user_text("fix the bug")];
        messages.push(Message::Assistant {
            content: vec![call("r1", "read"), call("adv", TOOL)],
        });
        messages.push(Message::User {
            content: vec![
                ContentBlock::ToolResult {
                    tool_use_id: "r1".to_owned(),
                    content: "f".repeat(4_000),
                    is_error: false,
                },
                ContentBlock::ToolResult {
                    tool_use_id: "adv".to_owned(),
                    content: advice.clone(),
                    is_error: false,
                },
            ],
        });
        // Enough later messages that the first results are no longer recent.
        for n in 0..RECENT {
            messages.push(Message::Assistant {
                content: vec![call(&format!("c{n}"), "grep")],
            });
            messages.push(result(&format!("c{n}"), "ok".to_owned()));
        }

        let shown = transcript(&["be careful".to_owned()], &messages, 1_000_000);

        assert!(
            shown.contains("be careful"),
            "the agent's instructions come first"
        );
        assert!(shown.contains(&advice), "earlier advice is kept whole");
        assert!(!shown.contains(&"f".repeat(4_000)), "an old result is cut");
        assert!(shown.contains("[call read]") && shown.contains("[result of advisor]"));

        // Too big for the budget: the oldest after the first message go, and it says so.
        let small = transcript(&["be careful".to_owned()], &messages, 2_000);
        assert!(small.contains("fix the bug"), "the first message stays");
        assert!(small.contains("earlier messages are left out"), "{small}");
        assert!(small.len() < shown.len());
    }

    #[test]
    fn the_budget_runs_out_and_a_cancelled_consultation_gives_its_place_back() {
        struct Never;
        impl Model for Never {
            fn stream<'a>(
                &'a self,
                _request: &'a Request,
                _on_event: &'a mut (dyn FnMut(prometheus_ai::StreamEvent) + Send),
            ) -> BoxFuture<'a, Result<prometheus_ai::Response, prometheus_ai::Error>> {
                Box::pin(async { Err(prometheus_ai::Error::Config("unused".to_owned())) })
            }
        }
        let advisor = Advisor::new(Arc::new(Never), "m", 2);
        assert_eq!(advisor.reserve(), Ok(1));
        advisor.refund();
        assert_eq!(advisor.reserve(), Ok(1));
        assert_eq!(advisor.reserve(), Ok(2));
        let refused = advisor.reserve().expect_err("no consultation left");
        assert!(refused.contains("2 times"), "{refused}");
    }

    #[test]
    fn what_is_asked_says_where_the_agent_stands_and_what_it_wants_judged() {
        let plan = ask(
            &json!({"kind": "plan", "question": "Rewrite X in Y?"}),
            2,
            8,
        );
        assert!(plan.contains("2 of 8") && plan.contains("Judge the plan"));
        assert!(plan.contains("Rewrite X in Y?"));
        let bare = ask(&json!({}), 1, 8);
        assert!(bare.contains("gave no question"));
        let spec = AdvisorTool::new(8).spec();
        assert_eq!(spec.name, TOOL);
        assert!(spec.description.contains("At most 8"));
        for (name, property) in spec.input_schema["properties"]
            .as_object()
            .expect("properties")
        {
            assert!(property.get("type").is_some(), "advisor.{name} has no type");
        }
        assert!(AdvisorTool::new(8).is_read_only(&json!({})));
    }
}
