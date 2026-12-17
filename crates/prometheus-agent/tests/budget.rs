//! `--max-budget-usd` and `--max-budget-tokens`: when a run has spent what it may.

use prometheus_agent::Budget;
use prometheus_ai::Usage;
use prometheus_ai::price::Price;

const USAGE: Usage = Usage {
    input: 1_000_000,
    output: 100_000,
    cache_read: 0,
    cache_write: 0,
};

#[test]
fn nothing_is_exceeded_without_a_cap() {
    assert!(Budget::default().is_empty());
    assert_eq!(Budget::default().exceeded(USAGE), None);
}

#[test]
fn a_dollar_cap_needs_a_price_and_stops_at_the_cap() {
    let price = Price::flat(3.0, 15.0);
    // 3.0 + 1.5 = 4.5 dollars.
    let under = Budget {
        usd: Some(5.0),
        tokens: None,
        turns: None,
        price: Some(price),
        soft_usd: None,
    };
    assert_eq!(under.exceeded(USAGE), None);
    let exact = Budget {
        usd: Some(4.5),
        ..under
    };
    assert!(exact.exceeded(USAGE).is_some(), "equality reaches the cap");
    let over = Budget {
        usd: Some(4.4),
        ..under
    };
    assert!(
        over.exceeded(USAGE)
            .is_some_and(|said| said.contains("$4.5000"))
    );
    let unpriced = Budget {
        usd: Some(0.01),
        tokens: None,
        turns: None,
        price: None,
        soft_usd: None,
    };
    assert_eq!(unpriced.exceeded(USAGE), None, "no price, no dollar cap");
}

#[test]
fn a_token_cap_counts_input_and_output_but_not_the_cache() {
    let cap = Budget {
        usd: None,
        tokens: Some(1_100_000),
        turns: None,
        price: None,
        soft_usd: None,
    };
    assert!(cap.exceeded(USAGE).is_some());
    let cached = Usage {
        input: 10,
        output: 10,
        cache_read: 5_000_000,
        cache_write: 5_000_000,
    };
    assert_eq!(cap.exceeded(cached), None);
}
