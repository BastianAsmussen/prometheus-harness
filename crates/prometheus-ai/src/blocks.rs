//! Assembles streamed deltas into content blocks, emitting neutral events on the way.

use serde_json::{Map, Value};

use crate::{BlockKind, ContentBlock, Error, StreamEvent};

/// A block that is still receiving deltas.
#[derive(Debug)]
pub enum Partial {
    Text(String),
    Thinking {
        text: String,
        signature: Option<String>,
    },
    Redacted(String),
    ToolUse {
        id: String,
        name: String,
        json: String,
        /// The input the provider announced at block start; used when no fragments arrive.
        initial: Value,
    },
    Opaque {
        value: Value,
        json: String,
    },
}

impl Partial {
    fn kind(&self) -> BlockKind {
        match self {
            Self::Text(_) => BlockKind::Text,
            Self::Thinking { .. } => BlockKind::Thinking,
            Self::Redacted(_) => BlockKind::RedactedThinking,
            Self::ToolUse { id, name, .. } => BlockKind::ToolUse {
                id: id.clone(),
                name: name.clone(),
            },
            Self::Opaque { value, .. } => BlockKind::Opaque {
                kind: value
                    .get("type")
                    .and_then(Value::as_str)
                    .unwrap_or("unknown")
                    .to_owned(),
            },
        }
    }

    fn finish(&mut self) -> ContentBlock {
        match self {
            Self::Text(text) => ContentBlock::Text {
                text: std::mem::take(text),
            },
            Self::Thinking { text, signature } => ContentBlock::Thinking {
                thinking: std::mem::take(text),
                signature: signature.take(),
            },
            Self::Redacted(data) => ContentBlock::RedactedThinking {
                data: std::mem::take(data),
            },
            Self::ToolUse {
                id,
                name,
                json,
                initial,
            } => {
                let (input, input_error) = parse_tool_input(std::mem::take(json), initial.take());
                ContentBlock::ToolUse {
                    id: std::mem::take(id),
                    name: std::mem::take(name),
                    input,
                    input_error,
                }
            }
            Self::Opaque { value, json } => {
                let mut value = value.take();
                if let (Some(object), Ok(input)) = (
                    value.as_object_mut(),
                    serde_json::from_str::<Value>(json.as_str()),
                ) {
                    object.insert("input".to_owned(), input);
                }
                ContentBlock::Opaque { value }
            }
        }
    }
}

/// Parses tool arguments strictly. Eagerly streamed arguments are not validated by the provider,
/// so anything but a JSON object is kept as raw text with the reason it is unusable.
fn parse_tool_input(json: String, initial: Value) -> (Value, Option<String>) {
    if json.trim().is_empty() {
        return match initial {
            Value::Object(_) => (initial, None),
            _ => (Value::Object(Map::new()), None),
        };
    }
    match serde_json::from_str::<Value>(&json) {
        Ok(value @ Value::Object(_)) => (value, None),
        Ok(_) => (
            Value::String(json),
            Some("the tool input is valid JSON but not an object".to_owned()),
        ),
        Err(error) => (
            Value::String(json),
            Some(format!("the tool input is not valid JSON: {error}")),
        ),
    }
}

#[derive(Debug)]
enum Slot {
    Open(Partial),
    Closed(ContentBlock),
}

/// The blocks of one reply, by position.
#[derive(Debug, Default)]
pub struct Blocks {
    slots: Vec<Slot>,
}

impl Blocks {
    /// The id of the tool call in `slot`, if it is one.
    fn call_id(slot: &Slot) -> Option<&str> {
        match slot {
            Slot::Open(Partial::ToolUse { id, .. })
            | Slot::Closed(ContentBlock::ToolUse { id, .. }) => Some(id),
            _ => None,
        }
    }

    /// `id`, or `id_2`, `id_3`… when another call in this reply has it. A reply with two calls
    /// of one id would lose a result: results are matched to calls by id, so the second would be
    /// answered "not run" for a call that ran, and the model might run it again.
    fn unique_id(&self, id: String) -> String {
        let taken = |candidate: &str| {
            self.slots
                .iter()
                .any(|slot| Self::call_id(slot) == Some(candidate))
        };
        if !taken(&id) {
            return id;
        }
        (2..=10_000_u32)
            .map(|n| format!("{id}_{n}"))
            .find(|candidate| !taken(candidate))
            .unwrap_or(id)
    }

    /// Opens a block at the next position and returns that position.
    pub fn open(&mut self, mut partial: Partial, emit: &mut dyn FnMut(StreamEvent)) -> usize {
        if let Partial::ToolUse { id, .. } = &mut partial {
            *id = self.unique_id(std::mem::take(id));
        }
        let index = self.slots.len();
        emit(StreamEvent::BlockStarted {
            index,
            kind: partial.kind(),
        });
        self.slots.push(Slot::Open(partial));
        index
    }

    /// Appends to the text block at `index`. A delta passed as a `String` moves into the event;
    /// one passed as a `&str` is copied once, for the event.
    pub fn text(
        &mut self,
        index: usize,
        text: impl AsRef<str> + Into<String>,
        emit: &mut dyn FnMut(StreamEvent),
    ) -> Result<(), Error> {
        match self.slots.get_mut(index) {
            Some(Slot::Open(Partial::Text(buffer))) => buffer.push_str(text.as_ref()),
            _ => return Err(mismatch(index, "text")),
        }
        emit(StreamEvent::TextDelta {
            index,
            text: text.into(),
        });
        Ok(())
    }

    /// Appends to the thinking block at `index`; see [`Self::text`] for how the delta is passed.
    pub fn thinking(
        &mut self,
        index: usize,
        text: impl AsRef<str> + Into<String>,
        emit: &mut dyn FnMut(StreamEvent),
    ) -> Result<(), Error> {
        match self.slots.get_mut(index) {
            Some(Slot::Open(Partial::Thinking { text: buffer, .. })) => {
                buffer.push_str(text.as_ref());
            }
            _ => return Err(mismatch(index, "thinking")),
        }
        emit(StreamEvent::ThinkingDelta {
            index,
            text: text.into(),
        });
        Ok(())
    }

    pub fn signature(&mut self, index: usize, signature: &str) -> Result<(), Error> {
        match self.slots.get_mut(index) {
            Some(Slot::Open(Partial::Thinking {
                signature: buffer, ..
            })) => {
                buffer.get_or_insert_with(String::new).push_str(signature);
                Ok(())
            }
            _ => Err(mismatch(index, "signature")),
        }
    }

    /// Whether the open thinking block at `index` already holds a signature.
    #[must_use]
    pub fn has_signature(&self, index: usize) -> bool {
        matches!(
            self.slots.get(index),
            Some(Slot::Open(Partial::Thinking {
                signature: Some(_),
                ..
            }))
        )
    }

    /// Fills in the name of the tool call at `index` when a later delta supplies it, as some
    /// servers send the id and the name apart. A name already known is never replaced.
    pub fn tool_name(&mut self, index: usize, name: &str) {
        if let Some(Slot::Open(Partial::ToolUse { name: known, .. })) = self.slots.get_mut(index)
            && known.is_empty()
        {
            name.clone_into(known);
        }
    }

    /// Appends to the tool call at `index`; see [`Self::text`] for how the fragment is passed.
    pub fn tool_json(
        &mut self,
        index: usize,
        fragment: impl AsRef<str> + Into<String>,
        emit: &mut dyn FnMut(StreamEvent),
    ) -> Result<(), Error> {
        match self.slots.get_mut(index) {
            Some(Slot::Open(Partial::ToolUse { json, .. })) => {
                json.push_str(fragment.as_ref());
                emit(StreamEvent::ToolInputDelta {
                    index,
                    json: fragment.into(),
                });
                Ok(())
            }
            Some(Slot::Open(Partial::Opaque { json, .. })) => {
                json.push_str(fragment.as_ref());
                Ok(())
            }
            _ => Err(mismatch(index, "tool input")),
        }
    }

    /// Completes the block at `index`. Closing a closed block does nothing.
    pub fn close(&mut self, index: usize, emit: &mut dyn FnMut(StreamEvent)) -> Result<(), Error> {
        let slot = self
            .slots
            .get_mut(index)
            .ok_or_else(|| Error::Protocol(format!("block {index} was never started")))?;
        if let Slot::Open(partial) = slot {
            let block = partial.finish();
            emit(StreamEvent::BlockFinished {
                index,
                block: block.clone(),
            });
            *slot = Slot::Closed(block);
        }
        Ok(())
    }

    /// Completes every open block and returns all blocks in order.
    pub fn finish(mut self, emit: &mut dyn FnMut(StreamEvent)) -> Result<Vec<ContentBlock>, Error> {
        for index in 0..self.slots.len() {
            self.close(index, emit)?;
        }
        Ok(self
            .slots
            .into_iter()
            .filter_map(|slot| match slot {
                Slot::Closed(block) => Some(block),
                Slot::Open(_) => None,
            })
            .collect())
    }
}

fn mismatch(index: usize, delta: &str) -> Error {
    Error::Protocol(format!(
        "a {delta} delta arrived for block {index}, which is not an open block of that kind"
    ))
}
