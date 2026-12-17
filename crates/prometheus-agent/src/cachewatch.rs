//! Notices a long conversation that is not being read from the provider's cache.
//!
//! A request that reads little of its prompt from the cache pays for, and waits on, most of the
//! conversation again. Nothing fails when that happens, so a harness that marks the cache wrongly,
//! or a route that loses it, can go unseen for weeks. Only replies within a run are counted: the
//! first request after the operator's message may have outlived the cache, or follow a change of
//! settings. The window is long enough for a few misses in a healthy session to vanish in it. A
//! model never seen to read or write a cache is left alone, since it may simply have none; an
//! endpoint that caches nothing at all is therefore not noticed.

use std::collections::VecDeque;

use prometheus_ai::Usage;

/// The replies the rate is measured over.
const WINDOW: usize = 12;

/// The average prompt, in tokens, below which a miss costs too little to mention.
const LONG_PROMPT: u64 = 40_000;

/// What the recent replies of one model read from the cache.
#[derive(Debug, Default)]
pub struct CacheWatch {
    /// The tokens read from the cache and the whole prompt, of each counted reply.
    recent: VecDeque<(u64, u64)>,
    caches: bool,
    warned: bool,
}

/// A window that read less than half of its prompts from the cache.
#[derive(Debug, PartialEq, Eq)]
pub struct Low {
    /// The share of the prompts read from the cache, in percent.
    pub percent: u64,
    /// The average prompt, in tokens.
    pub prompt: u64,
}

impl CacheWatch {
    /// Takes a reply's usage, `in_run` when an earlier reply of the same run came before it.
    /// Returns the window's figures the first time they are low, and never again until
    /// [`CacheWatch::forget`].
    pub fn reply(&mut self, usage: Usage, in_run: bool) -> Option<Low> {
        self.caches |= usage.cache_read > 0 || usage.cache_write > 0;
        let prompt = usage
            .input
            .saturating_add(usage.cache_read)
            .saturating_add(usage.cache_write);
        if !in_run || prompt == 0 {
            return None;
        }
        self.recent.push_back((usage.cache_read, prompt));
        if self.recent.len() > WINDOW {
            self.recent.pop_front();
        }
        if self.warned || !self.caches || self.recent.len() < WINDOW {
            return None;
        }
        let (read, prompts) = self
            .recent
            .iter()
            .fold((0_u64, 0_u64), |(read, prompts), &(r, p)| {
                (read.saturating_add(r), prompts.saturating_add(p))
            });
        let average = prompts / WINDOW as u64;
        if read.saturating_mul(2) >= prompts || average < LONG_PROMPT {
            return None;
        }
        self.warned = true;
        Some(Low {
            percent: read.saturating_mul(100) / prompts,
            prompt: average,
        })
    }

    /// Starts again, for another model or another conversation.
    pub fn forget(&mut self) {
        *self = Self::default();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn usage(input: u64, cache_read: u64) -> Usage {
        Usage {
            input,
            cache_read,
            ..Usage::default()
        }
    }

    /// How many of `replies` warned.
    fn warnings(watch: &mut CacheWatch, replies: &[(u64, u64)], in_run: bool) -> usize {
        replies
            .iter()
            .filter(|&&(input, read)| watch.reply(usage(input, read), in_run).is_some())
            .count()
    }

    #[test]
    fn a_long_conversation_read_again_each_time_is_said_once() {
        let mut watch = CacheWatch::default();
        // Only the system prompt is cached, as when the conversation is never marked.
        let replies = [(60_000, 20_000); 40];
        assert_eq!(warnings(&mut watch, &replies[..11], true), 0);
        assert_eq!(
            watch.reply(usage(60_000, 20_000), true),
            Some(Low {
                percent: 25,
                prompt: 80_000
            })
        );
        assert_eq!(warnings(&mut watch, &replies, true), 0);
        watch.forget();
        assert_eq!(warnings(&mut watch, &replies, true), 1);
    }

    #[test]
    fn a_healthy_cache_a_few_misses_and_short_prompts_are_not_mentioned() {
        let mut healthy = [(2_000, 78_000); 40];
        for miss in healthy.iter_mut().step_by(4) {
            *miss = (80_000, 0);
        }
        assert_eq!(warnings(&mut CacheWatch::default(), &healthy, true), 0);
        let short = [(10_000, 2_000); 40];
        assert_eq!(warnings(&mut CacheWatch::default(), &short, true), 0);
    }

    #[test]
    fn a_model_without_a_cache_and_first_replies_are_left_alone() {
        let none = [(80_000, 0); 40];
        assert_eq!(warnings(&mut CacheWatch::default(), &none, true), 0);
        let first = [(60_000, 20_000); 40];
        assert_eq!(warnings(&mut CacheWatch::default(), &first, false), 0);
    }
}
