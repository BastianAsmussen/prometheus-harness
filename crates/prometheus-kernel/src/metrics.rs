//! Metric computation kernels.
//!
//! All arithmetic stays in integers so the results are exact and extractable.

/// Clamp `passed` to the range `0..=runs`.
#[must_use]
pub const fn clamp_passed(passed: u32, runs: u32) -> u32 {
    if passed > runs { runs } else { passed }
}

/// Return the numerator and denominator parts of the pass rate.
#[must_use]
pub const fn pass_rate_parts(passed: u32, runs: u32) -> (u32, u32) {
    (clamp_passed(passed, runs), runs)
}

/// Return the numerator and denominator parts of the pass^2 estimate.
///
/// With at most one run the estimate is `passed.min(1) / 1`. Otherwise it is
/// `c * (c - 1) / (n * (n - 1))` for clamped `c` and `n`, computed in `u64`.
#[must_use]
pub fn pass_hat_2_parts(passed: u32, runs: u32) -> (u64, u64) {
    if runs <= 1 {
        return (u64::from(u8::from(passed > 0)), 1);
    }
    let c = u64::from(clamp_passed(passed, runs));
    let n = u64::from(runs);
    (
        c.saturating_mul(c.saturating_sub(1)),
        n.saturating_mul(n.saturating_sub(1)),
    )
}

/// Sum the weights of met criteria and of all criteria over the common length.
#[must_use]
pub fn criteria_parts(weights: &[u32], met: &[bool]) -> (u64, u64) {
    let len = if weights.len() < met.len() {
        weights.len()
    } else {
        met.len()
    };
    let mut hit: u64 = 0;
    let mut total: u64 = 0;
    let mut index = 0;
    while index < len {
        let weight = u64::from(weights[index]);
        total = total.saturating_add(weight);
        if met[index] {
            hit = hit.saturating_add(weight);
        }
        index += 1;
    }
    (hit, total)
}

/// Return the numerator and denominator of the trouble score.
///
/// The numerator is `errors + 2 * stops` in `u64`; the denominator is the call
/// count with a floor of one.
#[must_use]
pub fn trouble_basis(calls: u32, errors: u32, stops: u32) -> (u64, u64) {
    let numerator = u64::from(errors).saturating_add(u64::from(stops).saturating_mul(2));
    let denominator = u64::from(if calls == 0 { 1 } else { calls });
    (numerator, denominator)
}

#[cfg(test)]
mod tests {
    use super::{clamp_passed, criteria_parts, pass_hat_2_parts, pass_rate_parts, trouble_basis};

    #[test]
    fn clamp_bounds() {
        assert_eq!(clamp_passed(0, 0), 0);
        assert_eq!(clamp_passed(5, 0), 0);
        assert_eq!(clamp_passed(3, 5), 3);
        assert_eq!(clamp_passed(5, 5), 5);
        assert_eq!(clamp_passed(6, 5), 5);
        assert_eq!(pass_rate_parts(6, 5), (5, 5));
    }

    #[test]
    fn pass_hat_2_zero_when_fewer_than_two_pass() {
        assert_eq!(pass_hat_2_parts(0, 4), (0, 12));
        assert_eq!(pass_hat_2_parts(1, 4), (0, 12));
        assert_eq!(pass_hat_2_parts(2, 4), (2, 12));
    }

    #[test]
    fn pass_hat_2_one_run_case() {
        assert_eq!(pass_hat_2_parts(0, 0), (0, 1));
        assert_eq!(pass_hat_2_parts(1, 1), (1, 1));
        assert_eq!(pass_hat_2_parts(7, 1), (1, 1));
    }

    #[test]
    fn pass_hat_2_denominator_nonzero() {
        for runs in 0..6_u32 {
            for passed in 0..8_u32 {
                assert!(pass_hat_2_parts(passed, runs).1 >= 1);
                assert!(trouble_basis(runs, passed, passed).1 >= 1);
            }
        }
    }

    #[test]
    fn criteria_empty_and_zero_weight() {
        assert_eq!(criteria_parts(&[], &[]), (0, 0));
        assert_eq!(criteria_parts(&[0, 0], &[true, true]), (0, 0));
    }

    #[test]
    fn criteria_all_met() {
        assert_eq!(criteria_parts(&[2, 3, 5], &[true, true, true]), (10, 10));
        assert_eq!(criteria_parts(&[2, 3, 5], &[false, false, false]), (0, 10));
    }

    #[test]
    fn criteria_uses_common_length() {
        assert_eq!(criteria_parts(&[1, 2, 3], &[true]), (1, 1));
        assert_eq!(criteria_parts(&[1], &[true, true, true]), (1, 1));
    }

    #[test]
    fn trouble_basis_formula() {
        assert_eq!(trouble_basis(0, 0, 0), (0, 1));
        assert_eq!(trouble_basis(4, 1, 2), (5, 4));
        assert_eq!(trouble_basis(10, 0, 0), (0, 10));
    }

    #[test]
    fn trouble_basis_monotone_in_errors_and_stops() {
        for calls in 0..5_u32 {
            for errors in 0..5_u32 {
                for stops in 0..5_u32 {
                    let (n, d) = trouble_basis(calls, errors, stops);
                    assert!(trouble_basis(calls, errors + 1, stops).0 >= n);
                    assert!(trouble_basis(calls, errors, stops + 1).0 >= n);
                    assert_eq!(trouble_basis(calls, errors, stops).1, d);
                }
            }
        }
    }
}
