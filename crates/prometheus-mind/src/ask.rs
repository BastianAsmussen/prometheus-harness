//! `ask`: the agent asks the user a few questions with answers to choose from, and hears what
//! they chose, or what they wrote instead.
//!
//! Offered only where someone can answer ([`prometheus_agent::Approver::can_ask`]): in print
//! mode the agent decides for itself, as it would have to anyway.

use std::sync::Arc;

use futures_util::future::BoxFuture;
use prometheus_agent::{Answer, Answers, Choice, Context, Outcome, Question, Tool};
use prometheus_ai::ToolSpec;
use prometheus_policy::Access;
use serde_json::{Value, json};

use crate::Shared;

/// The tool's name.
pub const ASK: &str = "ask";
/// How many questions one call may ask.
const QUESTIONS: std::ops::RangeInclusive<usize> = 1..=4;
/// How many answers a question may offer.
const OPTIONS: std::ops::RangeInclusive<usize> = 2..=4;
/// What the agent hears when the user puts the questions aside.
const DISMISSED: &str =
    "The user dismissed the questions; go on with your best judgment and say what you assumed.";

/// `ask`: questions to the user, answered by choosing or in their own words.
pub struct AskTool {
    shared: Arc<Shared>,
}

impl AskTool {
    pub const fn new(shared: Arc<Shared>) -> Self {
        Self { shared }
    }
}

impl Tool for AskTool {
    fn spec(&self) -> ToolSpec {
        ToolSpec {
            name: ASK.to_owned(),
            description: "Ask the user when a decision is theirs and you cannot settle it from \
                          the request, the code or a sensible default: a choice between \
                          approaches, a preference, an unclear requirement. One to four \
                          questions, each with two to four answers; the user may also answer in \
                          their own words. Each answer comes back as the labels chosen, or their \
                          words. Do not ask what you can find out yourself."
                .to_owned(),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "questions": {
                        "type": "array",
                        "minItems": QUESTIONS.start(),
                        "maxItems": QUESTIONS.end(),
                        "items": {
                            "type": "object",
                            "properties": {
                                "question": {"type": "string", "description": "The question, whole."},
                                "header": {"type": "string", "description": "A few words naming it."},
                                "options": {
                                    "type": "array",
                                    "minItems": OPTIONS.start(),
                                    "maxItems": OPTIONS.end(),
                                    "items": {
                                        "type": "object",
                                        "properties": {
                                            "label": {"type": "string"},
                                            "description": {"type": "string"}
                                        },
                                        "required": ["label"],
                                        "additionalProperties": false
                                    }
                                },
                                "multi_select": {"type": "boolean", "description": "Whether several may be chosen."}
                            },
                            "required": ["question", "options"],
                            "additionalProperties": false
                        }
                    }
                },
                "required": ["questions"],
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
        questions(input)
            .ok()
            .and_then(|questions| questions.into_iter().next())
            .map_or_else(String::new, |first| {
                if first.header.is_empty() {
                    first.question
                } else {
                    first.header
                }
            })
    }

    fn run<'a>(&'a self, input: Value, _context: &'a Context) -> BoxFuture<'a, Outcome> {
        Box::pin(async move {
            let questions = match questions(&input) {
                Ok(questions) => questions,
                Err(message) => return Outcome::error(message),
            };
            match self.shared.approver.ask(&questions).await {
                Answers::Given(answers) => Outcome::ok(answered(&questions, &answers)),
                Answers::Dismissed => Outcome::ok(DISMISSED),
                Answers::Unanswered(why) => Outcome::ok(format!(
                    "Nobody could answer ({why}); go on with your best judgment and say what \
                     you assumed."
                )),
            }
        })
    }
}

/// The questions in `input`, checked: one to four, each with a question and two to four
/// answers with labels.
pub fn questions(input: &Value) -> Result<Vec<Question>, String> {
    let text = |value: &Value, key: &str| {
        value
            .get(key)
            .and_then(Value::as_str)
            .map(str::trim)
            .unwrap_or_default()
            .to_owned()
    };
    let list = input
        .get("questions")
        .and_then(Value::as_array)
        .ok_or("Give the questions as `questions`, a list.")?;
    if !QUESTIONS.contains(&list.len()) {
        return Err(format!(
            "Ask {} to {} questions at a time, not {}.",
            QUESTIONS.start(),
            QUESTIONS.end(),
            list.len()
        ));
    }
    list.iter()
        .map(|item| {
            let question = text(item, "question");
            if question.is_empty() {
                return Err("Each question needs its `question`.".to_owned());
            }
            let options: Vec<Choice> = item
                .get("options")
                .and_then(Value::as_array)
                .into_iter()
                .flatten()
                .map(|option| Choice {
                    label: text(option, "label"),
                    description: text(option, "description"),
                })
                .collect();
            if !OPTIONS.contains(&options.len())
                || options.iter().any(|option| option.label.is_empty())
            {
                return Err(format!(
                    "\"{question}\" needs {} to {} answers, each with a `label`.",
                    OPTIONS.start(),
                    OPTIONS.end()
                ));
            }
            Ok(Question {
                header: text(item, "header"),
                multi_select: item
                    .get("multi_select")
                    .and_then(Value::as_bool)
                    .unwrap_or(false),
                question,
                options,
            })
        })
        .collect()
}

/// The answers, one line per question: `"Which approach?" → Fresh start`.
fn answered(questions: &[Question], answers: &[Answer]) -> String {
    questions
        .iter()
        .zip(answers)
        .map(|(question, answer)| {
            let said = match answer {
                Answer::Chose(labels) if labels.is_empty() => "nothing chosen".to_owned(),
                Answer::Chose(labels) => labels.join(", "),
                Answer::Wrote(text) => format!("in their own words: {text}"),
            };
            format!("\"{}\" → {said}", question.question)
        })
        .collect::<Vec<_>>()
        .join("\n")
}
