//! The fast tier: the same model served faster at a higher price, where a provider offers it.
//!
//! Anthropic has `speed: "fast"` on its newest models; OpenAI has `service_tier: "priority"`
//! (renamed fast mode). The choice is a [`Switch`] held by one session and by the provider
//! client built for it, read as each request is built, so `/fast` takes effect on the next
//! request without rebuilding anything, and one session's choice does not reach another's. A
//! model that has no fast tier is sent nothing.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use crate::effort::Api;

/// One session's choice of the fast tier. Clones share it, so the provider client built for a
/// session, and each one built after a `/model` or `/effort`, read what `/fast` set.
#[derive(Debug, Clone, Default)]
pub struct Switch(Arc<AtomicBool>);

impl Switch {
    /// A switch that starts on or off.
    #[must_use]
    pub fn new(on: bool) -> Self {
        Self(Arc::new(AtomicBool::new(on)))
    }

    /// Whether the fast tier is on.
    #[must_use]
    pub fn on(&self) -> bool {
        self.0.load(Ordering::Relaxed)
    }

    /// Turns the fast tier on or off for requests built from now on.
    pub fn set(&self, on: bool) {
        self.0.store(on, Ordering::Relaxed);
    }
}

/// The beta that Anthropic's research-preview and deprecated fast-mode models are asked for
/// with. Fable 5.2, Mythos 5.2 and Opus 5.5 take `speed: "fast"` without it.
pub const ANTHROPIC_BETA: &str = "fast-mode-2026-02-01";

/// The Anthropic models with a fast tier, and whether asking for it also takes
/// [`ANTHROPIC_BETA`]: Opus 5 is in research preview and Opus 4.8 deprecated, so both need the
/// header. Opus 4.6 accepted both and ran at standard speed anyway, so it is not here.
const ANTHROPIC_FAST: &[(&str, bool)] = &[
    ("claude-fable-5-2", false),
    ("claude-mythos-5-2", false),
    ("claude-opus-5-5", false),
    ("claude-opus-5", true),
    ("claude-opus-4-8", true),
];

/// Whether asking for fast mode on Anthropic's `id` also takes the beta header.
#[must_use]
pub fn anthropic_beta_needed(id: &str) -> bool {
    let id = id.to_lowercase();
    ANTHROPIC_FAST
        .iter()
        .find(|(model, _)| id.starts_with(model))
        .is_some_and(|&(_, beta)| beta)
}

/// Whether the model `id` on `api` has a fast tier this harness knows how to ask for.
#[must_use]
pub fn supported(api: Api, id: &str) -> bool {
    let id = id.to_lowercase();
    match api {
        Api::Anthropic => ANTHROPIC_FAST
            .iter()
            .any(|(model, _)| id.starts_with(model)),
        Api::Chat | Api::Responses => {
            id.starts_with("gpt-") || id.starts_with("o3") || id.starts_with("o4")
        }
        Api::Gemini => false,
    }
}

/// Whether a request for `id` on `api` should ask for the fast tier, given whether the session
/// has it `on`.
#[must_use]
pub fn wanted(on: bool, api: Api, id: &str) -> bool {
    on && supported(api, id)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_models_with_a_fast_tier_are_asked_for_it() {
        for model in ["claude-fable-5-2", "claude-mythos-5-2", "claude-opus-5-5"] {
            assert!(supported(Api::Anthropic, model), "{model}");
            assert!(!anthropic_beta_needed(model), "{model} needs no beta");
        }
        for model in ["claude-opus-5", "claude-opus-4-8"] {
            assert!(supported(Api::Anthropic, model), "{model}");
            assert!(
                anthropic_beta_needed(model),
                "{model} is previewed or deprecated"
            );
        }
        assert!(
            !supported(Api::Anthropic, "claude-opus-4-6"),
            "it accepted fast mode and ran at standard speed"
        );
        assert!(!supported(Api::Anthropic, "claude-sonnet-4-5"));
        assert!(supported(Api::Responses, "gpt-5"));
        assert!(supported(Api::Chat, "o3-mini"));
        assert!(!supported(Api::Chat, "deepseek-chat"));
        assert!(!supported(Api::Gemini, "gemini-3-pro-preview"));
        assert!(
            !supported(Api::Chat, "openai/gpt-5"),
            "a routed id is not the provider's own"
        );
    }

    #[test]
    fn a_switch_is_its_sessions_own_and_its_clones_share_it() {
        let one = Switch::new(true);
        let two = Switch::default();
        assert!(one.on() && !two.on(), "each starts as it was made");
        let rebuilt = one.clone();
        one.set(false);
        assert!(
            !rebuilt.on(),
            "a client built later from a clone sees /fast off"
        );
        two.set(true);
        assert!(!one.on(), "another session's choice does not reach it");
        assert!(two.on());
    }

    #[test]
    fn a_request_asks_for_the_tier_only_when_the_session_wants_it_and_the_model_has_one() {
        assert!(wanted(true, Api::Anthropic, "claude-opus-5-5"));
        assert!(!wanted(false, Api::Anthropic, "claude-opus-5-5"));
        assert!(!wanted(true, Api::Anthropic, "claude-sonnet-4-5"));
        assert!(!wanted(true, Api::Chat, "deepseek-chat"));
    }
}
