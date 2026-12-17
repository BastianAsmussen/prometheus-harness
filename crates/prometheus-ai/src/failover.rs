//! Failover: other models to try when one fails, with a circuit breaker per model.
//!
//! A request goes to the first model whose breaker is closed. When it fails before any output
//! with an error a retry could fix (overload, a rate limit, a server error, a broken
//! connection), the next model gets the same request. A failure after output is returned as it
//! is, since the caller has already shown part of the reply.
//!
//! A model that fails [`TRIPS`] times in a row is skipped for [`COOLDOWN`], then tried again
//! once; a success closes its breaker. When every breaker is open, the first model is tried
//! anyway, so a request never fails only because of earlier ones.

use std::sync::{Arc, Mutex, PoisonError};
use std::time::{Duration, Instant};

use futures_util::future::BoxFuture;

use crate::{Error, Model, Request, Response, StreamEvent};

/// Failures in a row that open a model's breaker.
pub const TRIPS: u32 = 3;
/// How long an open breaker keeps a model out.
pub const COOLDOWN: Duration = Duration::from_secs(60);

#[derive(Debug, Default)]
struct Breaker {
    failures: u32,
    open_until: Option<Instant>,
}

impl Breaker {
    fn closed(&self, now: Instant) -> bool {
        self.open_until.is_none_or(|until| now >= until)
    }

    fn failed(&mut self, now: Instant) {
        self.failures += 1;
        if self.failures >= TRIPS {
            self.open_until = Some(now + COOLDOWN);
        }
    }

    const fn succeeded(&mut self) {
        self.failures = 0;
        self.open_until = None;
    }
}

/// One model to try, by the id requests name it with.
pub struct Candidate {
    /// The client.
    pub model: Arc<dyn Model>,
    /// The model id to send.
    pub id: String,
}

/// Models tried in order; the first is the one asked for.
pub struct Failover {
    candidates: Vec<Candidate>,
    breakers: Mutex<Vec<Breaker>>,
}

impl Failover {
    /// Tries `candidates` in order. The request's own model id is replaced by each one's.
    #[must_use]
    pub fn new(candidates: Vec<Candidate>) -> Self {
        let breakers = candidates.iter().map(|_| Breaker::default()).collect();
        Self {
            candidates,
            breakers: Mutex::new(breakers),
        }
    }

    /// The candidates to try now, in order.
    fn order(&self) -> Vec<usize> {
        let now = Instant::now();
        let breakers = self.breakers.lock().unwrap_or_else(PoisonError::into_inner);
        let open: Vec<usize> = (0..self.candidates.len())
            .filter(|&index| breakers[index].closed(now))
            .collect();
        drop(breakers);
        if open.is_empty() { vec![0] } else { open }
    }

    fn record(&self, index: usize, ok: bool) {
        let mut breakers = self.breakers.lock().unwrap_or_else(PoisonError::into_inner);
        if ok {
            breakers[index].succeeded();
        } else {
            breakers[index].failed(Instant::now());
        }
    }
}

impl Model for Failover {
    fn stream<'a>(
        &'a self,
        request: &'a Request,
        on_event: &'a mut (dyn FnMut(StreamEvent) + Send),
    ) -> BoxFuture<'a, Result<Response, Error>> {
        Box::pin(async move {
            let order = self.order();
            let mut last = None;
            for (position, &index) in order.iter().enumerate() {
                let candidate = &self.candidates[index];
                let mut attempt = request.clone();
                attempt.model.clone_from(&candidate.id);
                let mut output = false;
                let mut forward = |event: StreamEvent| {
                    if !matches!(event, StreamEvent::Started { .. }) && !event.is_meta() {
                        output = true;
                    }
                    on_event(event);
                };
                match candidate.model.stream(&attempt, &mut forward).await {
                    Ok(response) => {
                        self.record(index, true);
                        return Ok(response);
                    }
                    Err(error) => {
                        // Only a failure that could pass to another model counts against this one: a
                        // context overflow or a bad request is the request, not the model.
                        if error.is_retryable() || error.is_key_refused() {
                            self.record(index, false);
                        }
                        let more = position + 1 < order.len();
                        if more && !output && (error.is_retryable() || error.is_key_refused()) {
                            let to = &self.candidates[order[position + 1]].id;
                            let reason = crate::http::retry_reason(&error);
                            tracing::warn!(
                                kind = "failover",
                                from = %candidate.id,
                                to = %to,
                                reason = %reason,
                            );
                            on_event(StreamEvent::Failover {
                                from: candidate.id.clone(),
                                to: to.clone(),
                                reason,
                            });
                        }
                        // A refused key (revoked, no quota, not allowed) fails this provider only: the
                        // next candidate may be another one, with a key that works.
                        if output || !(error.is_retryable() || error.is_key_refused()) || !more {
                            return Err(error);
                        }
                        last = Some(error);
                    }
                }
            }
            Err(last.unwrap_or_else(|| Error::Config("no model to try".to_owned())))
        })
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use super::*;
    use crate::scripted::reply;
    use crate::{ApiError, ContentBlock, StopReason};

    /// Fails with an overload `failures` times, then answers.
    struct Flaky {
        failures: AtomicUsize,
        calls: AtomicUsize,
        name: &'static str,
    }

    impl Flaky {
        fn new(name: &'static str, failures: usize) -> Arc<Self> {
            Arc::new(Self {
                failures: AtomicUsize::new(failures),
                calls: AtomicUsize::new(0),
                name,
            })
        }
    }

    impl Model for Flaky {
        fn stream<'a>(
            &'a self,
            request: &'a Request,
            _on_event: &'a mut (dyn FnMut(StreamEvent) + Send),
        ) -> BoxFuture<'a, Result<Response, Error>> {
            Box::pin(async move {
                self.calls.fetch_add(1, Ordering::SeqCst);
                if self
                    .failures
                    .try_update(Ordering::SeqCst, Ordering::SeqCst, |n| n.checked_sub(1))
                    .is_ok()
                {
                    return Err(Error::Api(ApiError {
                        status: 529,
                        kind: Some("overloaded_error".to_owned()),
                        message: "overloaded".to_owned(),
                        request_id: None,
                        retry_after: None,
                        quota: None,
                    }));
                }
                let mut response = reply(
                    vec![ContentBlock::Text {
                        text: format!("{} answered {}", self.name, request.model),
                    }],
                    StopReason::EndTurn,
                );
                response.model.clone_from(&request.model);
                Ok(response)
            })
        }
    }

    fn ask(failover: &Failover) -> Result<Response, Error> {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .build()
            .expect("runtime");
        runtime.block_on(failover.stream(&Request::default(), &mut |_| {}))
    }

    #[test]
    fn an_overloaded_model_hands_the_request_on_and_opens_its_breaker() {
        let first = Flaky::new("first", 10);
        let second = Flaky::new("second", 0);
        let failover = Failover::new(vec![
            Candidate {
                model: Arc::clone(&first) as _,
                id: "big".to_owned(),
            },
            Candidate {
                model: Arc::clone(&second) as _,
                id: "small".to_owned(),
            },
        ]);
        for _ in 0..5 {
            let response = ask(&failover).expect("an answer");
            assert_eq!(response.text(), "second answered small");
            assert_eq!(response.model, "small");
        }
        assert_eq!(
            first.calls.load(Ordering::SeqCst),
            TRIPS as usize,
            "after three failures the first model is skipped"
        );
    }

    #[test]
    fn a_handover_is_an_event_not_only_a_log_line() {
        let failover = Failover::new(vec![
            Candidate {
                model: Flaky::new("first", 10) as _,
                id: "big".to_owned(),
            },
            Candidate {
                model: Flaky::new("second", 0) as _,
                id: "small".to_owned(),
            },
        ]);
        let runtime = tokio::runtime::Builder::new_current_thread()
            .build()
            .expect("runtime");
        let mut events = Vec::new();
        runtime
            .block_on(failover.stream(&Request::default(), &mut |event| events.push(event)))
            .expect("an answer");
        assert_eq!(
            events,
            [StreamEvent::Failover {
                from: "big".to_owned(),
                to: "small".to_owned(),
                reason: "HTTP 529 overloaded_error".to_owned(),
            }]
        );
    }

    #[test]
    fn a_refused_key_hands_the_request_to_the_next_candidate() {
        struct Refused;
        impl Model for Refused {
            fn stream<'a>(
                &'a self,
                _request: &'a Request,
                _on_event: &'a mut (dyn FnMut(StreamEvent) + Send),
            ) -> BoxFuture<'a, Result<Response, Error>> {
                Box::pin(async {
                    Err(Error::Api(ApiError {
                        status: 401,
                        kind: None,
                        message: "invalid key".to_owned(),
                        request_id: None,
                        retry_after: None,
                        quota: None,
                    }))
                })
            }
        }
        let second = Flaky::new("second", 0);
        let failover = Failover::new(vec![
            Candidate {
                model: Arc::new(Refused),
                id: "a".to_owned(),
            },
            Candidate {
                model: Arc::clone(&second) as _,
                id: "b".to_owned(),
            },
        ]);
        assert_eq!(
            ask(&failover).expect("an answer").text(),
            "second answered b"
        );
    }

    #[test]
    fn errors_a_retry_cannot_fix_are_returned() {
        struct Broken;
        impl Model for Broken {
            fn stream<'a>(
                &'a self,
                _request: &'a Request,
                _on_event: &'a mut (dyn FnMut(StreamEvent) + Send),
            ) -> BoxFuture<'a, Result<Response, Error>> {
                Box::pin(async { Err(Error::Config("bad key".to_owned())) })
            }
        }
        let second = Flaky::new("second", 0);
        let failover = Failover::new(vec![
            Candidate {
                model: Arc::new(Broken),
                id: "a".to_owned(),
            },
            Candidate {
                model: Arc::clone(&second) as _,
                id: "b".to_owned(),
            },
        ]);
        assert!(matches!(ask(&failover), Err(Error::Config(_))));
        assert_eq!(second.calls.load(Ordering::SeqCst), 0);
    }

    #[test]
    fn when_every_breaker_is_open_the_first_model_is_tried() {
        let only = Flaky::new("only", 4);
        let failover = Failover::new(vec![Candidate {
            model: Arc::clone(&only) as _,
            id: "m".to_owned(),
        }]);
        for _ in 0..4 {
            ask(&failover).expect_err("overloaded");
        }
        assert_eq!(
            ask(&failover).expect("it recovered").text(),
            "only answered m"
        );
    }
}
