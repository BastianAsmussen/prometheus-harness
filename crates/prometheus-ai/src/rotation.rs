//! Key rotation: other keys for one provider, tried when the current one is refused.
//!
//! A provider account often has more than one key, or the operator has a spare: a free key that
//! runs out of quota, a paid one behind it. [`Rotation`] holds one client per key, all for the
//! same provider and model. Requests go to the key that last worked. When a request fails
//! before any output with the provider refusing the key ([`Error::is_key_refused`]: out of
//! quota, rate limited, payment needed, revoked), that key rests for a while and the same
//! request goes to the next, and later requests stay on the key that answered. A key that
//! rested is tried again once its rest is over, if the keys after it have also failed.
//!
//! This differs from [`crate::failover`], which moves between models on an error a retry could
//! fix and returns to the first when it can; a key that ran out of quota should not be asked
//! again with every request, and a failure that is not about the key (a server error, a
//! bad request) is the same on every key, so it is returned as it is.

use std::sync::{Arc, Mutex, PoisonError};
use std::time::{Duration, Instant};

use futures_util::future::BoxFuture;

use crate::{Error, Model, Request, Response, StreamEvent};

/// How long a key rests when the provider did not say when it would work again.
pub const REST: Duration = Duration::from_mins(5);
/// The longest a key rests, whatever the provider asked for.
pub const MAX_REST: Duration = Duration::from_hours(6);

#[derive(Debug, Default)]
struct Keys {
    /// The key that answered last, which requests start with.
    current: usize,
    /// For each key, when its rest is over.
    resting_until: Vec<Option<Instant>>,
}

/// Clients for one provider, one per key, tried in turn.
pub struct Rotation {
    clients: Vec<Arc<dyn Model>>,
    keys: Mutex<Keys>,
}

impl Rotation {
    /// Rotates through `clients`, the first being the one used to begin with.
    #[must_use]
    pub fn new(clients: Vec<Arc<dyn Model>>) -> Self {
        let resting_until = clients.iter().map(|_| None).collect();
        Self {
            clients,
            keys: Mutex::new(Keys {
                current: 0,
                resting_until,
            }),
        }
    }

    /// The keys to try now, in order: from the current one onward, those not resting first.
    /// When every key rests, they are all tried anyway, so a request never fails only because
    /// of earlier ones.
    fn order(&self) -> Vec<usize> {
        let now = Instant::now();
        let keys = self.keys.lock().unwrap_or_else(PoisonError::into_inner);
        let all: Vec<usize> = (0..self.clients.len())
            .map(|step| (keys.current + step) % self.clients.len())
            .collect();
        let ready: Vec<usize> = all
            .iter()
            .copied()
            .filter(|&index| keys.resting_until[index].is_none_or(|until| now >= until))
            .collect();
        if ready.is_empty() { all } else { ready }
    }

    fn worked(&self, index: usize) {
        let mut keys = self.keys.lock().unwrap_or_else(PoisonError::into_inner);
        keys.current = index;
        keys.resting_until[index] = None;
    }

    fn refused(&self, index: usize, error: &Error) {
        let rest = error.retry_after().unwrap_or(REST).min(MAX_REST);
        let mut keys = self.keys.lock().unwrap_or_else(PoisonError::into_inner);
        keys.resting_until[index] = Some(Instant::now() + rest);
    }
}

impl Model for Rotation {
    fn stream<'a>(
        &'a self,
        request: &'a Request,
        on_event: &'a mut (dyn FnMut(StreamEvent) + Send),
    ) -> BoxFuture<'a, Result<Response, Error>> {
        Box::pin(async move {
            let order = self.order();
            let mut last = None;
            for (position, &index) in order.iter().enumerate() {
                let mut output = false;
                let mut forward = |event: StreamEvent| {
                    if !matches!(event, StreamEvent::Started { .. }) && !event.is_meta() {
                        output = true;
                    }
                    on_event(event);
                };
                match self.clients[index].stream(request, &mut forward).await {
                    Ok(response) => {
                        self.worked(index);
                        return Ok(response);
                    }
                    Err(error) => {
                        let refused = error.is_key_refused();
                        // A key that failed after output reached the caller was working: the
                        // error is returned as it is, and the key is not put aside for it.
                        if refused && !output {
                            self.refused(index, &error);
                            let reason = crate::http::retry_reason(&error);
                            tracing::warn!(kind = "key_refused", key = index, reason = %reason);
                            on_event(StreamEvent::KeyRefused { key: index, reason });
                        }
                        let more = position + 1 < order.len();
                        if output || !refused || !more {
                            return Err(error);
                        }
                        last = Some(error);
                    }
                }
            }
            Err(last.unwrap_or_else(|| Error::Config("no key to try".to_owned())))
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scripted::{Scripted, reply};
    use crate::{ApiError, ContentBlock, StopReason};

    fn api(status: u16) -> Error {
        Error::Api(ApiError {
            status,
            kind: None,
            message: "no".to_owned(),
            request_id: None,
            retry_after: None,
            quota: None,
        })
    }

    fn answer(text: &str) -> Response {
        reply(
            vec![ContentBlock::Text {
                text: text.to_owned(),
            }],
            StopReason::EndTurn,
        )
    }

    fn client(results: Vec<Result<Response, Error>>) -> Arc<Scripted> {
        Arc::new(Scripted::from_results(results))
    }

    fn text(response: &Response) -> String {
        response.text()
    }

    fn run(rotation: &Rotation) -> Result<Response, Error> {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .build()
            .expect("runtime");
        runtime.block_on(rotation.stream(&Request::default(), &mut |_| {}))
    }

    #[test]
    fn a_refused_key_passes_the_request_on_and_later_requests_stay_on_the_one_that_worked() {
        let first = client(vec![Err(api(429))]);
        let second = client(vec![
            Ok(answer("from the second")),
            Ok(answer("again from the second")),
        ]);
        let rotation = Rotation::new(vec![
            Arc::clone(&first) as Arc<dyn Model>,
            Arc::clone(&second) as Arc<dyn Model>,
        ]);

        assert_eq!(text(&run(&rotation).expect("rotated")), "from the second");
        assert_eq!(
            text(&run(&rotation).expect("stays")),
            "again from the second"
        );
        assert_eq!(
            first.requests().len(),
            1,
            "the refused key is not asked again"
        );
        assert_eq!(second.requests().len(), 2);
    }

    #[test]
    fn a_failure_that_is_not_about_the_key_is_returned_not_rotated() {
        let first = client(vec![Err(api(500))]);
        let second = client(vec![Ok(answer("unused"))]);
        let rotation = Rotation::new(vec![
            Arc::clone(&first) as Arc<dyn Model>,
            Arc::clone(&second) as Arc<dyn Model>,
        ]);

        let error = run(&rotation).expect_err("a server error is the same on every key");

        assert!(
            matches!(error, Error::Api(ref e) if e.status == 500),
            "{error}"
        );
        let asked = second.requests();
        assert!(
            asked.is_empty(),
            "the second key was never asked: {asked:?}"
        );
    }

    #[test]
    fn when_every_key_is_refused_the_last_refusal_is_the_error() {
        let rotation = Rotation::new(vec![
            client(vec![Err(api(402))]) as Arc<dyn Model>,
            client(vec![Err(api(401))]) as Arc<dyn Model>,
        ]);

        let error = run(&rotation).expect_err("all refused");

        assert!(
            matches!(error, Error::Api(ref e) if e.status == 401),
            "{error}"
        );
    }

    #[test]
    fn every_key_resting_still_gets_a_request_instead_of_failing_on_old_news() {
        let only = client(vec![Err(api(429)), Ok(answer("works now"))]);
        let rotation = Rotation::new(vec![Arc::clone(&only) as Arc<dyn Model>]);

        assert!(run(&rotation).is_err(), "the one key is refused and rests");
        assert_eq!(
            text(&run(&rotation).expect("tried again although resting")),
            "works now"
        );
    }

    #[test]
    fn which_statuses_mean_the_key_not_the_request() {
        for status in [401, 402, 403, 429] {
            assert!(api(status).is_key_refused(), "{status}");
        }
        for status in [400, 404, 413, 500, 529] {
            assert!(!api(status).is_key_refused(), "{status}");
        }
    }
}
