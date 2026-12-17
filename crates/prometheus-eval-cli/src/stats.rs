//! Deterministic uncertainty estimates for small repeated-trial evaluations.

#![expect(
    clippy::cast_precision_loss,
    reason = "bootstrap sample sizes are small"
)]
#![expect(
    clippy::cast_possible_truncation,
    reason = "the modulo result is below the sample length"
)]

use prometheus_eval::noise::Interval;

struct Rng(u64);

impl Rng {
    const fn new(seed: u64) -> Self {
        Self(seed ^ 0x9E37_79B9_7F4A_7C15)
    }

    const fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut mixed = self.0;
        mixed = (mixed ^ (mixed >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        mixed = (mixed ^ (mixed >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        mixed ^ (mixed >> 31)
    }

    #[expect(
        clippy::cast_precision_loss,
        reason = "53 bits fill a float mantissa exactly"
    )]
    fn unit(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1_u64 << 53) as f64
    }
}

fn percentile(sorted: &[f64], share: f64) -> f64 {
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        clippy::cast_precision_loss,
        reason = "a share of a few thousand draws is a small non-negative index"
    )]
    let index = (share * sorted.len() as f64) as usize;
    sorted[index.min(sorted.len() - 1)]
}

/// A 90% posterior interval for a pass rate from `passed` of `runs`, using a Beta(c+1, n-c+1)
/// posterior draw. The endpoint is widened to contain the observed rate.
#[must_use]
pub fn beta_interval(passed: u32, runs: u32) -> Interval {
    if runs == 0 {
        return Interval {
            low: 0.0,
            high: 1.0,
        };
    }
    let point = f64::from(passed.min(runs)) / f64::from(runs);
    let mut rng = Rng::new(0x517E_5EED);
    let mut draws: Vec<f64> = (0..2_000)
        .map(|_| {
            let mut uniforms: Vec<f64> = (0..=runs).map(|_| rng.unit()).collect();
            uniforms.sort_by(f64::total_cmp);
            uniforms[passed.min(runs) as usize]
        })
        .collect();
    draws.sort_by(f64::total_cmp);
    Interval {
        low: percentile(&draws, 0.05).min(point),
        high: percentile(&draws, 0.95).max(point),
    }
}

/// Cluster bootstrap over tasks: resample task values with replacement and report the 5th and
/// 95th percentile of the unweighted mean.
#[must_use]
pub fn cluster_interval(values: &[f64], seed: u64) -> Option<Interval> {
    if values.is_empty() {
        return None;
    }
    let point = values.iter().sum::<f64>() / values.len() as f64;
    if values.len() == 1 {
        return Some(Interval {
            low: point,
            high: point,
        });
    }
    let mut rng = Rng::new(seed);
    let mut draws: Vec<f64> = (0..2_000)
        .map(|_| {
            let mut total = 0.0;
            for _ in 0..values.len() {
                let index = (rng.next_u64() % values.len() as u64) as usize;
                total += values[index];
            }
            total / values.len() as f64
        })
        .collect();
    draws.sort_by(f64::total_cmp);
    Some(Interval {
        low: percentile(&draws, 0.05).min(point),
        high: percentile(&draws, 0.95).max(point),
    })
}

/// Paired task-level bootstrap for `new - old`: mean difference, 90% interval and the share of
/// draws with a positive difference.
#[must_use]
pub fn paired_interval(deltas: &[f64], seed: u64) -> Option<(f64, Interval, f64)> {
    if deltas.is_empty() {
        return None;
    }
    let mean = deltas.iter().sum::<f64>() / deltas.len() as f64;
    if deltas.len() == 1 {
        let probability = f64::from(mean > 0.0);
        return Some((
            mean,
            Interval {
                low: mean,
                high: mean,
            },
            probability,
        ));
    }
    let mut rng = Rng::new(seed);
    let mut draws = Vec::with_capacity(2_000);
    for _ in 0..2_000 {
        let mut total = 0.0;
        for _ in 0..deltas.len() {
            let index = (rng.next_u64() % deltas.len() as u64) as usize;
            total += deltas[index];
        }
        draws.push(total / deltas.len() as f64);
    }
    let positive = draws.iter().filter(|draw| **draw > 0.0).count();
    draws.sort_by(f64::total_cmp);
    Some((
        mean,
        Interval {
            low: percentile(&draws, 0.05).min(mean),
            high: percentile(&draws, 0.95).max(mean),
        },
        positive as f64 / draws.len() as f64,
    ))
}
