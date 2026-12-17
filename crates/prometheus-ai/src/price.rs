//! What a model's tokens cost, for `--max-budget-usd`.
//!
//! The built-in table holds public list prices in US dollars per million tokens for well-known
//! model families, matched on the start of the model id. Prices change and many models are not
//! here: the operator's config can name any model's prices, which win, and a model with no price
//! at all simply has no dollar cap (a token cap still works).

use crate::Usage;

/// Dollars per million tokens, by kind.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Price {
    /// Uncached input.
    pub input: f64,
    /// Output, including reasoning.
    pub output: f64,
    /// Input read from the prompt cache.
    pub cache_read: f64,
    /// Input written to the prompt cache.
    pub cache_write: f64,
}

impl Price {
    /// A price with the cache tokens priced as input, as providers without a cache discount do.
    #[must_use]
    pub const fn flat(input: f64, output: f64) -> Self {
        Self {
            input,
            output,
            cache_read: input,
            cache_write: input,
        }
    }

    /// What `usage` costs, in US dollars.
    #[must_use]
    #[expect(
        clippy::cast_precision_loss,
        reason = "token counts are far below 2^53, the largest integer a float holds exactly"
    )]
    pub fn cost(&self, usage: Usage) -> f64 {
        let dollars = (usage.input as f64).mul_add(
            self.input,
            (usage.output as f64).mul_add(
                self.output,
                (usage.cache_read as f64)
                    .mul_add(self.cache_read, usage.cache_write as f64 * self.cache_write),
            ),
        );
        dollars / 1_000_000.0
    }
}

/// The built-in prices: model id prefix, then input, output, cache read and cache write per
/// million tokens. The first prefix that matches wins, so the longer ones come first.
const TABLE: &[(&str, Price)] = &[
    (
        "claude-opus-4",
        Price {
            input: 15.0,
            output: 75.0,
            cache_read: 1.5,
            cache_write: 18.75,
        },
    ),
    (
        "claude-sonnet",
        Price {
            input: 3.0,
            output: 15.0,
            cache_read: 0.3,
            cache_write: 3.75,
        },
    ),
    (
        "claude-haiku-4",
        Price {
            input: 1.0,
            output: 5.0,
            cache_read: 0.1,
            cache_write: 1.25,
        },
    ),
    ("gpt-4o-mini", Price::flat(0.15, 0.6)),
    ("gpt-4o", Price::flat(2.5, 10.0)),
    ("gpt-4.1-mini", Price::flat(0.4, 1.6)),
    ("gpt-4.1", Price::flat(2.0, 8.0)),
    ("o4-mini", Price::flat(1.1, 4.4)),
    ("o3", Price::flat(2.0, 8.0)),
    ("gemini-2.5-pro", Price::flat(1.25, 10.0)),
    ("gemini-2.5-flash", Price::flat(0.3, 2.5)),
    ("deepseek-chat", Price::flat(0.27, 1.1)),
    ("deepseek-reasoner", Price::flat(0.55, 2.19)),
];

/// The built-in price of the model called `id` by its provider, if the table knows its family.
#[must_use]
pub fn builtin(id: &str) -> Option<Price> {
    let id = id.rsplit('/').next().unwrap_or(id).to_lowercase();
    TABLE
        .iter()
        .find(|(prefix, _)| id.starts_with(prefix))
        .map(|(_, price)| *price)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_family_is_priced_by_the_start_of_its_id_and_an_unknown_model_is_not() {
        let sonnet = builtin("claude-sonnet-4-5-20250929").expect("priced");
        assert!((sonnet.input - 3.0).abs() < f64::EPSILON);
        assert!(
            builtin("anthropic/claude-sonnet-4-5").is_some(),
            "the provider part is ignored"
        );
        assert!(builtin("gpt-4o-mini-2024").is_some_and(|price| price.input < 0.2));
        assert_eq!(builtin("cheapinf/deepseek-v4.1-flash-1214"), None);
        assert_eq!(builtin("some-new-model"), None);
    }

    #[test]
    fn cost_is_dollars_per_million_tokens_by_kind() {
        let price = Price {
            input: 3.0,
            output: 15.0,
            cache_read: 0.3,
            cache_write: 3.75,
        };
        let usage = Usage {
            input: 1_000_000,
            output: 100_000,
            cache_read: 2_000_000,
            cache_write: 0,
        };
        // 3.0 + 1.5 + 0.6
        assert!((price.cost(usage) - 5.1).abs() < 1e-9);
    }
}
