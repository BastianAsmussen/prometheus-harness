//! Late news: what reaches the agent after the call that caused it returned.
//!
//! An edit returns at once, and the language server's verdict on it follows a second or two
//! later; a subagent sent to the background reports when it finishes; a background command
//! exits. Each lands here, and the agent reads the inbox at every boundary between rounds, where
//! a note can join the conversation without interrupting a reply.
//!
//! Two kinds of item:
//! - a **promise** a hook made for a call ([`crate::Check::Later`]): its report comes over a
//!   channel, or nothing comes when there is nothing to say;
//! - a **posted** item, which has already arrived, such as a background subagent's report.
//!
//! When a run ends, the agent waits a bounded time for promises that matter to it
//! ([`Wait::AtEnd`]), so the model hears about errors made by the run's last edit. Anything
//! posted while nothing runs wakes whoever waits on [`Inbox::arrival`], so an idle agent can
//! take a turn for it.

use std::sync::{Arc, Mutex, PoisonError};
use std::time::Duration;

use futures_util::future::select_all;
use tokio::sync::{Notify, oneshot};
use tokio_util::sync::CancellationToken;

/// What a hook or a background task has to say.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Report {
    /// The text for the model.
    pub text: String,
    /// Whether the model must hear it before the run ends, such as errors an edit caused. A
    /// report that is not urgent (no problems now) goes to the operator only when the run has
    /// already ended.
    pub urgent: bool,
}

impl Report {
    /// A report the model must hear.
    #[must_use]
    pub fn urgent(text: impl Into<String>) -> Self {
        Self {
            text: text.into(),
            urgent: true,
        }
    }

    /// A report worth reading, that need not hold up the end of a run.
    #[must_use]
    pub fn calm(text: impl Into<String>) -> Self {
        Self {
            text: text.into(),
            urgent: false,
        }
    }
}

/// A report a hook promised: it arrives over `report`, or never, when there is nothing to say.
#[derive(Debug)]
pub struct Promise {
    /// Who made the promise, such as `lsp`; it names the note the model gets.
    pub source: String,
    /// Where the report comes; a closed channel or `None` means nothing to say.
    pub report: oneshot::Receiver<Option<Report>>,
}

impl Promise {
    /// A promise from `source`, and the sender that keeps it.
    #[must_use]
    pub fn new(source: impl Into<String>) -> (oneshot::Sender<Option<Report>>, Self) {
        let (sender, report) = oneshot::channel();
        (
            sender,
            Self {
                source: source.into(),
                report,
            },
        )
    }
}

/// Whether the end of a run waits for a promise.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Wait {
    /// The run waits, a bounded time, before it ends: the model should hear it.
    AtEnd,
    /// The run ends without it; it reaches the model at a later boundary, or wakes the agent.
    Never,
}

/// Something that arrived, for the model.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Late {
    /// Who sent it, such as `lsp` or `subagent`.
    pub source: String,
    /// The call it is about, when there is one.
    pub call: Option<String>,
    /// What it says.
    pub report: Report,
}

/// A promise still waiting for its report.
#[derive(Debug)]
struct Promised {
    call: Option<String>,
    source: String,
    report: oneshot::Receiver<Option<Report>>,
    wait: Wait,
}

#[derive(Debug, Default)]
struct Items {
    promised: Vec<Promised>,
    arrived: Vec<Late>,
}

/// The agent's late news, shared with whatever posts to it.
#[derive(Debug, Clone, Default)]
pub struct Inbox {
    items: Arc<Mutex<Items>>,
    /// Signalled whenever something is posted; holds one signal when nobody waits.
    posted: Arc<Notify>,
    /// Raised each time the inbox is cleared, which is each time the conversation is replaced:
    /// news from work started in the old one is told apart from news for the new.
    epoch: Arc<std::sync::atomic::AtomicU64>,
}

impl Inbox {
    /// Whether `other` is this same inbox, not merely an empty one like it.
    #[must_use]
    pub fn same(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.items, &other.items)
    }

    fn items(&self) -> std::sync::MutexGuard<'_, Items> {
        self.items.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Delivers `late` now, and wakes whoever waits for an arrival: an idle agent takes a turn
    /// for it, as for a finished subagent's report.
    pub fn post(&self, late: Late) {
        self.items().arrived.push(late);
        self.posted.notify_one();
    }

    /// The conversation this inbox serves now, to be passed to [`Inbox::post_in`] by work that
    /// reports back when it ends.
    #[must_use]
    pub fn epoch(&self) -> u64 {
        self.epoch.load(std::sync::atomic::Ordering::SeqCst)
    }

    /// Like [`Inbox::post`], unless the conversation was replaced since `epoch`: a background
    /// subagent that finishes after `/clear` or `/resume` must not speak into the new one.
    pub fn post_in(&self, epoch: u64, late: Late) {
        let mut items = self.items();
        if self.epoch() != epoch {
            return;
        }
        items.arrived.push(late);
        drop(items);
        self.posted.notify_one();
    }

    /// Delivers `late` for the next boundary without waking anyone: worth knowing, not worth a
    /// turn of its own, as a background command that exited.
    pub fn post_quietly(&self, late: Late) {
        self.items().arrived.push(late);
    }

    /// Keeps `promise`, made for `call`.
    pub fn promise(&self, call: Option<&str>, promise: Promise, wait: Wait) {
        self.items().promised.push(Promised {
            call: call.map(str::to_owned),
            source: promise.source,
            report: promise.report,
            wait,
        });
    }

    /// Takes everything that has arrived, oldest first: posted items, and the reports of
    /// promises that were kept. Promises with nothing to say are dropped; the rest keep waiting.
    #[must_use]
    pub fn collect(&self) -> Vec<Late> {
        let Items { promised, arrived } = &mut *self.items();
        promised.retain_mut(|promised| match promised.report.try_recv() {
            Ok(Some(report)) => {
                arrived.push(Late {
                    source: promised.source.clone(),
                    call: promised.call.clone(),
                    report,
                });
                false
            }
            Ok(None) | Err(oneshot::error::TryRecvError::Closed) => false,
            Err(oneshot::error::TryRecvError::Empty) => true,
        });
        std::mem::take(arrived)
    }

    /// Who the end of a run waits for: the sources of promises marked [`Wait::AtEnd`].
    #[must_use]
    pub fn awaited(&self) -> Vec<String> {
        let mut sources: Vec<String> = self
            .items()
            .promised
            .iter()
            .filter(|promised| promised.wait == Wait::AtEnd)
            .map(|promised| promised.source.clone())
            .collect();
        sources.dedup();
        sources
    }

    /// Waits until every [`Wait::AtEnd`] promise is kept or dropped, at most `limit`, or until
    /// `cancel` fires. What arrives meanwhile is kept for [`Inbox::collect`].
    pub async fn settle(&self, limit: Duration, cancel: &CancellationToken) {
        let mut waiting: Vec<Promised> = {
            let mut items = self.items();
            let (now, later) = std::mem::take(&mut items.promised)
                .into_iter()
                .partition(|promised| promised.wait == Wait::AtEnd);
            items.promised = later;
            now
        };
        let deadline = tokio::time::sleep(limit);
        tokio::pin!(deadline);
        while !waiting.is_empty() {
            // The receivers are borrowed only inside this statement, so the one that answered
            // can be taken out after it.
            let answered = tokio::select! {
                (result, index, _) = select_all(waiting.iter_mut().map(|promised| &mut promised.report)) => {
                    Some((index, result.ok().flatten()))
                }
                () = &mut deadline => None,
                () = cancel.cancelled() => None,
            };
            let Some((index, report)) = answered else {
                break;
            };
            let promised = waiting.swap_remove(index);
            if let Some(report) = report {
                self.items().arrived.push(Late {
                    source: promised.source,
                    call: promised.call,
                    report,
                });
            }
        }
        // Those that did not answer in time keep waiting, for a later boundary.
        self.items().promised.extend(waiting);
    }

    /// Waits until something is posted. A post made while nobody waited counts once.
    pub async fn arrival(&self) {
        self.posted.notified().await;
    }

    /// Whether anything has arrived and not been collected.
    #[must_use]
    pub fn has_arrived(&self) -> bool {
        !self.items().arrived.is_empty()
    }

    /// Forgets everything, as when the conversation is replaced.
    pub fn clear(&self) {
        self.epoch.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        let mut items = self.items();
        items.promised.clear();
        items.arrived.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn runtime() -> tokio::runtime::Runtime {
        tokio::runtime::Builder::new_current_thread()
            .enable_time()
            .start_paused(true)
            .build()
            .expect("runtime")
    }

    #[test]
    fn news_from_work_of_a_replaced_conversation_is_dropped() {
        let inbox = Inbox::default();
        let old = inbox.epoch();
        let late = || Late {
            source: "subagent".to_owned(),
            call: None,
            report: Report::urgent("done"),
        };
        inbox.post_in(old, late());
        assert!(
            inbox.has_arrived(),
            "while the conversation is the same it is delivered"
        );
        inbox.clear();

        // The subagent of the conversation that was replaced finishes now.
        inbox.post_in(old, late());

        assert!(
            !inbox.has_arrived(),
            "it must not speak into the new conversation"
        );
        inbox.post_in(inbox.epoch(), late());
        assert!(inbox.has_arrived());
    }

    #[test]
    fn kept_promises_and_posts_are_collected_in_order() {
        let inbox = Inbox::default();
        let (keep, promise) = Promise::new("lsp");
        inbox.promise(Some("e1"), promise, Wait::AtEnd);
        let (drop_it, silent) = Promise::new("lsp");
        inbox.promise(Some("e2"), silent, Wait::AtEnd);
        assert_eq!(inbox.collect(), Vec::new(), "nothing has arrived yet");
        keep.send(Some(Report::urgent("an error"))).expect("sent");
        drop(drop_it);
        inbox.post(Late {
            source: "subagent".to_owned(),
            call: None,
            report: Report::calm("done"),
        });
        let late = inbox.collect();
        assert_eq!(late.len(), 2);
        assert_eq!(late[0].source, "subagent");
        assert_eq!(late[1].call.as_deref(), Some("e1"));
        assert!(inbox.awaited().is_empty(), "a dropped promise is forgotten");
    }

    #[test]
    fn settling_waits_for_promises_at_most_the_limit() {
        runtime().block_on(async {
            let inbox = Inbox::default();
            let (keep, promise) = Promise::new("lsp");
            inbox.promise(Some("e1"), promise, Wait::AtEnd);
            let (_never, slow) = Promise::new("lsp");
            inbox.promise(Some("e2"), slow, Wait::AtEnd);
            let (_background, unawaited) = Promise::new("subagent");
            inbox.promise(None, unawaited, Wait::Never);
            tokio::spawn(async move {
                tokio::time::sleep(Duration::from_millis(300)).await;
                keep.send(Some(Report::urgent("an error"))).ok();
            });
            let started = tokio::time::Instant::now();
            inbox
                .settle(Duration::from_secs(10), &CancellationToken::new())
                .await;
            assert_eq!(started.elapsed(), Duration::from_secs(10));
            let late = inbox.collect();
            assert_eq!(late.len(), 1);
            assert_eq!(late[0].report.text, "an error");
            assert_eq!(
                inbox.awaited(),
                vec!["lsp".to_owned()],
                "the slow one waits on"
            );
        });
    }

    #[test]
    fn settling_ends_when_the_last_promise_is_kept() {
        runtime().block_on(async {
            let inbox = Inbox::default();
            let (keep, promise) = Promise::new("lsp");
            inbox.promise(Some("e1"), promise, Wait::AtEnd);
            tokio::spawn(async move {
                tokio::time::sleep(Duration::from_millis(200)).await;
                keep.send(None).ok();
            });
            let started = tokio::time::Instant::now();
            inbox
                .settle(Duration::from_secs(10), &CancellationToken::new())
                .await;
            assert_eq!(started.elapsed(), Duration::from_millis(200));
            assert_eq!(inbox.collect(), Vec::new());
        });
    }

    #[test]
    fn a_post_wakes_a_later_wait() {
        runtime().block_on(async {
            let inbox = Inbox::default();
            inbox.post(Late {
                source: "subagent".to_owned(),
                call: None,
                report: Report::urgent("finished"),
            });
            tokio::time::timeout(Duration::from_secs(1), inbox.arrival())
                .await
                .expect("the earlier post counts");
            assert!(inbox.has_arrived());
        });
    }
}
