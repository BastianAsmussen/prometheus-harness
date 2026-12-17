//! A model that replays prepared replies, for tests and evals.

use std::collections::VecDeque;
use std::sync::{Mutex, PoisonError};

use futures_util::future::BoxFuture;

use crate::{
    BlockKind, ContentBlock, Error, Model, Request, Response, StopReason, StreamEvent, Usage,
};

/// Replays replies in order and records every request it receives.
#[derive(Debug, Default)]
pub struct Scripted {
    replies: Mutex<VecDeque<Result<Response, Error>>>,
    requests: Mutex<Vec<Request>>,
    /// How long each block takes to stream, as a real model's do; none by default.
    pace: Option<std::time::Duration>,
}

impl Scripted {
    /// A model that answers with `replies`, one per request.
    #[must_use]
    pub fn new(replies: impl IntoIterator<Item = Response>) -> Self {
        Self::from_results(replies.into_iter().map(Ok))
    }

    /// A model whose requests are answered in order with `results`, some of which may fail, for
    /// testing how a caller recovers.
    #[must_use]
    pub fn from_results(results: impl IntoIterator<Item = Result<Response, Error>>) -> Self {
        Self {
            replies: Mutex::new(results.into_iter().collect()),
            requests: Mutex::new(Vec::new()),
            pace: None,
        }
    }

    /// Streams each block over `pace`, so what happens while a reply streams can be seen.
    #[must_use]
    pub const fn paced(mut self, pace: std::time::Duration) -> Self {
        self.pace = Some(pace);
        self
    }

    /// The requests received so far.
    #[must_use]
    pub fn requests(&self) -> Vec<Request> {
        self.requests
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }
}

/// A reply with `content`, ended by `stop_reason`.
#[must_use]
pub fn reply(content: Vec<ContentBlock>, stop_reason: StopReason) -> Response {
    Response {
        provider: None,
        id: None,
        model: "scripted".to_owned(),
        content,
        stop_reason,
        usage: Usage::default(),
    }
}

impl Model for Scripted {
    fn stream<'a>(
        &'a self,
        request: &'a Request,
        on_event: &'a mut (dyn FnMut(StreamEvent) + Send),
    ) -> BoxFuture<'a, Result<Response, Error>> {
        Box::pin(async move {
            self.requests
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .push(request.clone());
            let response = self
                .replies
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .pop_front()
                .ok_or_else(|| {
                    Error::Protocol("the scripted model has no replies left".to_owned())
                })??;
            on_event(StreamEvent::Started {
                model: response.model.clone(),
            });
            for (index, block) in response.content.iter().enumerate() {
                let kind = match block {
                    ContentBlock::Text { .. } => BlockKind::Text,
                    ContentBlock::Thinking { .. } => BlockKind::Thinking,
                    ContentBlock::RedactedThinking { .. } => BlockKind::RedactedThinking,
                    ContentBlock::ToolUse { id, name, .. } => BlockKind::ToolUse {
                        id: id.clone(),
                        name: name.clone(),
                    },
                    ContentBlock::ToolResult { .. }
                    | ContentBlock::Image { .. }
                    | ContentBlock::Opaque { .. }
                    | ContentBlock::Note { .. } => BlockKind::Opaque {
                        kind: "scripted".to_owned(),
                    },
                };
                on_event(StreamEvent::BlockStarted { index, kind });
                if let Some(pace) = self.pace {
                    tokio::time::sleep(pace).await;
                }
                if let ContentBlock::Text { text } = block {
                    on_event(StreamEvent::TextDelta {
                        index,
                        text: text.clone(),
                    });
                }
                if let ContentBlock::Thinking { thinking, .. } = block {
                    on_event(StreamEvent::ThinkingDelta {
                        index,
                        text: thinking.clone(),
                    });
                }
                on_event(StreamEvent::BlockFinished {
                    index,
                    block: block.clone(),
                });
            }
            Ok(response)
        })
    }
}
