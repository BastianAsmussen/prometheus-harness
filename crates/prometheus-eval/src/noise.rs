//! How much a benchmark score can be trusted: an interval around it, from the runs it was
//! measured on.
//!
//! A task run twice either passes both times or does not, so a resampling bootstrap of the runs
//! would give such a task no spread at all, and nearly every task at the default `--runs 2` is
//! one of those. The interval here comes from what the runs say about the task's *pass rate*
//! instead: with `c` passes in `n` runs and no other knowledge, the rate is Beta(`c + 1`,
//! `n − c + 1`), which is wide for 0/2 and 2/2 and narrows as runs are added. A draw from it is
//! the `c + 1`-th smallest of `n + 1` uniform numbers, so no gamma sampler is needed and the
//! generator is a few lines of splitmix64 with a fixed seed: the same runs always give the same
//! interval.
//!
//! Each draw is carried through the score's own shape, the pass rate times the mean quality of
//! the passing runs, and the weighted mean of the tasks is the suite's draw. The interval is the
//! 5th to the 95th percentile of 1,000 draws, widened where needed to hold the measured score
//! itself: the score reads the rate as `c/n`, without bias, while a posterior built on a uniform
//! prior pulls an all-pass task a little below it (a 2/2 task's posterior mean is 3/4).
//!
//! An interval is for reading a score, not for comparing two. With a handful of runs the 90%
//! intervals of two benchmarks a whole grade apart still overlap, so whether a change is more
//! than noise is decided by [`chance_of_a_fall`] instead: the share of *paired* draws, one from
//! each benchmark's posterior, in which the later score is lower. Under
//! [`MIN_RUNS_FOR_SIGNIFICANCE`] runs per task it is not asked at all: a comparison would fail on
//! luck.

use prometheus_agent::tips::Grade;
use serde::{Deserialize, Serialize};

/// Runs per task below which a difference between two benchmarks is never called significant.
pub const MIN_RUNS_FOR_SIGNIFICANCE: u32 = 4;

/// Draws behind one interval.
const DRAWS: usize = 1000;

/// What a task's runs say: enough to draw its score again.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Sample {
    /// How much the task counts in the suite's score.
    pub weight: u32,
    /// Runs that passed.
    pub passed: u32,
    /// Runs made.
    pub runs: u32,
    /// The mean quality of the passing runs; `None` when none passed, which is read as a middling
    /// half, since a draw that passes still needs some quality to multiply.
    pub quality: Option<f64>,
}

/// A range the score probably lies in.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Interval {
    /// The low end, 0 to 1.
    pub low: f64,
    /// The high end, 0 to 1.
    pub high: f64,
}

impl Interval {
    /// Whether the range holds scores of more than one grade, so the grade itself is not settled.
    #[must_use]
    pub fn straddles_a_grade(&self) -> bool {
        Grade::from_score(self.low) != Grade::from_score(self.high)
    }
}

/// splitmix64: a small, well-mixed generator; `next_unit` is uniform in `[0, 1)`.
struct Rng(u64);

impl Rng {
    const fn new() -> Self {
        // A fixed seed, so the interval of given runs never changes between calls.
        Self(0x9E37_79B9_7F4A_7C15)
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
        reason = "53 bits fill a float's mantissa exactly"
    )]
    fn next_unit(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1_u64 << 53) as f64
    }

    /// A draw of a pass rate after `passed` of `runs`: Beta(`passed + 1`, `runs − passed + 1`),
    /// the `passed + 1`-th smallest of `runs + 1` uniform numbers.
    fn pass_rate(&mut self, passed: u32, runs: u32) -> f64 {
        let mut uniforms: Vec<f64> = (0..=runs).map(|_| self.next_unit()).collect();
        uniforms.sort_by(f64::total_cmp);
        uniforms[passed.min(runs) as usize]
    }
}

/// One draw of the weighted suite score: each task's pass rate drawn and multiplied by its
/// quality.
fn draw_score(rng: &mut Rng, samples: &[Sample], total: f64) -> f64 {
    let earned: f64 = samples
        .iter()
        .map(|sample| {
            let rate = rng.pass_rate(sample.passed, sample.runs);
            f64::from(sample.weight) * rate * sample.quality.unwrap_or(0.5)
        })
        .sum();
    earned / total
}

/// The total weight of `samples`, or `None` when they say nothing (no weight, no runs).
fn weight_of(samples: &[Sample]) -> Option<f64> {
    let total: f64 = samples.iter().map(|sample| f64::from(sample.weight)).sum();
    (total > 0.0 && samples.iter().any(|sample| sample.runs > 0)).then_some(total)
}

/// Draws behind [`chance_of_a_fall`]: more than an interval needs, since the answer is a share
/// near 0 or 1 and a share of a thousand cannot tell 0.95 from 0.96.
const PAIRED_DRAWS: usize = 4000;

/// The chance that the score `new` measured is below the one `old` measured.
///
/// It is the share of paired draws, one from each, in which it is. Two benchmarks of the same
/// thing give about one half; a real fall gives a share near one, a real rise near zero. This is
/// what decides whether a change is more than noise, not whether the two intervals overlap: two
/// 90% intervals of a handful of runs overlap even when the scores are a grade apart. `None` when
/// either says nothing.
#[must_use]
pub fn chance_of_a_fall(old: &[Sample], new: &[Sample]) -> Option<f64> {
    let (old_total, new_total) = (weight_of(old)?, weight_of(new)?);
    let mut rng = Rng::new();
    let fell = (0..PAIRED_DRAWS)
        .filter(|_| draw_score(&mut rng, new, new_total) < draw_score(&mut rng, old, old_total))
        .count();
    #[expect(
        clippy::cast_precision_loss,
        reason = "a count of a few thousand draws is exact in a float"
    )]
    Some(fell as f64 / PAIRED_DRAWS as f64)
}

/// The share of paired draws that must agree before a change counts as more than noise.
pub const CONFIDENCE: f64 = 0.95;

/// What a paired comparison of two lists of scores says about the second.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Gain {
    /// The share of paired draws in which the second list's mean is above the first's: near one
    /// half for two measurements of the same thing, near one for a real gain.
    pub chance: f64,
    /// The share of paired draws in which the second list's mean is below the first's. It is the
    /// mirror of [`Gain::chance`], not its complement: a draw of exactly zero is neither.
    pub fall: f64,
    /// The measured difference of the means, second minus first.
    pub mean: f64,
    /// The 5th percentile of the drawn differences.
    pub low: f64,
    /// The 95th percentile of the drawn differences.
    pub high: f64,
}

/// One Bayesian-bootstrap weighting of `n` items: normalised exponentials, which is a draw from the
/// flat Dirichlet. The same weights are used for both lists of a pair, so a probe that was hard
/// for both counts the same in each.
fn dirichlet(rng: &mut Rng, n: usize) -> Vec<f64> {
    let mut weights: Vec<f64> = (0..n).map(|_| -(1.0 - rng.next_unit()).ln()).collect();
    let total: f64 = weights.iter().sum();
    for weight in &mut weights {
        *weight /= total;
    }
    weights
}

/// The percentile `share` (0 to 1) of an ascending list of draws.
fn percentile(sorted: &[f64], share: f64) -> f64 {
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        clippy::cast_precision_loss,
        reason = "a share of a few thousand draws is a small, non-negative index"
    )]
    let index = (share * sorted.len() as f64) as usize;
    sorted[index.min(sorted.len() - 1)]
}

/// The mean of `scores`.
fn mean_of(scores: &[f64]) -> f64 {
    #[expect(
        clippy::cast_precision_loss,
        reason = "a count of probes is exact in a float"
    )]
    let count = scores.len() as f64;
    scores.iter().sum::<f64>() / count
}

/// How much the scores `new` improve on `old`, probe by probe.
///
/// A paired Bayesian bootstrap over the probes, for scores that are a judge's graded verdicts
/// rather than passes and failures (see [`chance_of_a_fall`] for those). `old[i]` and `new[i]` are
/// the same probe. `None` when the lists are empty or do not pair up.
///
/// A fixed seed makes this statistic the same for the same scores. It does not make the scores
/// themselves repeatable: a judge and a model are both sampled, and the run record keeps the raw
/// transcripts for that reason.
#[must_use]
pub fn chance_of_a_gain_scores(old: &[f64], new: &[f64]) -> Option<Gain> {
    if old.is_empty() || old.len() != new.len() {
        return None;
    }
    let diffs: Vec<f64> = old.iter().zip(new).map(|(old, new)| new - old).collect();
    let mut rng = Rng::new();
    let mut draws: Vec<f64> = (0..PAIRED_DRAWS)
        .map(|_| {
            dirichlet(&mut rng, diffs.len())
                .iter()
                .zip(&diffs)
                .map(|(weight, diff)| weight * diff)
                .sum()
        })
        .collect();
    draws.sort_by(f64::total_cmp);
    let gained = draws.iter().filter(|draw| **draw > 0.0).count();
    let fallen = draws.iter().filter(|draw| **draw < 0.0).count();
    #[expect(
        clippy::cast_precision_loss,
        reason = "a count of a few thousand draws is exact in a float"
    )]
    let chance = gained as f64 / PAIRED_DRAWS as f64;
    #[expect(
        clippy::cast_precision_loss,
        reason = "a count of a few thousand draws is exact in a float"
    )]
    let fall = fallen as f64 / PAIRED_DRAWS as f64;
    Some(Gain {
        chance,
        fall,
        mean: mean_of(&diffs),
        low: percentile(&draws, 0.05),
        high: percentile(&draws, 0.95),
    })
}

/// The 90% interval of the mean of `scores`, by the same Bayesian bootstrap; `None` for no scores.
/// With one score there is nothing to resample, so the interval is the point itself.
#[must_use]
pub fn interval_of_scores(scores: &[f64]) -> Option<Interval> {
    if scores.is_empty() {
        return None;
    }
    let point = mean_of(scores);
    if scores.len() == 1 {
        return Some(Interval {
            low: point,
            high: point,
        });
    }
    let mut rng = Rng::new();
    let mut draws: Vec<f64> = (0..DRAWS)
        .map(|_| {
            dirichlet(&mut rng, scores.len())
                .iter()
                .zip(scores)
                .map(|(weight, score)| weight * score)
                .sum()
        })
        .collect();
    draws.sort_by(f64::total_cmp);
    Some(Interval {
        low: percentile(&draws, 0.05).min(point).clamp(0.0, 1.0),
        high: percentile(&draws, 0.95).max(point).clamp(0.0, 1.0),
    })
}

/// The 90% interval of the weighted suite score over `samples`, which measured `point`.
#[must_use]
pub fn interval(samples: &[Sample], point: f64) -> Interval {
    let total: f64 = samples.iter().map(|sample| f64::from(sample.weight)).sum();
    if total <= 0.0 || samples.iter().all(|sample| sample.runs == 0) {
        return Interval {
            low: point,
            high: point,
        };
    }
    let mut rng = Rng::new();
    let mut scores: Vec<f64> = (0..DRAWS)
        .map(|_| draw_score(&mut rng, samples, total))
        .collect();
    scores.sort_by(f64::total_cmp);
    let at = |share: f64| {
        // The index of a percentile in a sorted list of `DRAWS`.
        #[expect(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            clippy::cast_precision_loss,
            reason = "a share of a thousand draws is a small, non-negative index"
        )]
        let index = (share * DRAWS as f64) as usize;
        scores[index.min(DRAWS - 1)]
    };
    Interval {
        low: at(0.05).min(point).clamp(0.0, 1.0),
        high: at(0.95).max(point).clamp(0.0, 1.0),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample(passed: u32, runs: u32) -> Sample {
        Sample {
            weight: 1,
            passed,
            runs,
            quality: (passed > 0).then_some(1.0),
        }
    }

    fn width(interval: Interval) -> f64 {
        interval.high - interval.low
    }

    #[test]
    fn the_same_runs_give_the_same_interval() {
        let samples = [sample(2, 2), sample(1, 2), sample(0, 2)];
        assert_eq!(interval(&samples, 0.5), interval(&samples, 0.5));
    }

    #[test]
    fn an_all_pass_task_at_two_runs_still_has_a_spread_and_eight_runs_narrow_it() {
        let two = interval(&[sample(2, 2)], 1.0);
        let eight = interval(&[sample(8, 8)], 1.0);
        assert!(width(two) > 0.2, "{two:?}");
        assert!(width(eight) < width(two), "{eight:?} against {two:?}");
        assert!(
            (two.high - 1.0).abs() < 1e-9,
            "the measured score is inside"
        );
    }

    #[test]
    fn mixed_runs_are_wider_than_agreeing_ones_at_the_same_count() {
        let mixed = interval(&[sample(4, 8)], 0.0);
        let agreeing = interval(&[sample(8, 8)], 1.0);
        assert!(width(mixed) > width(agreeing), "{mixed:?} {agreeing:?}");
    }

    #[test]
    fn the_interval_always_holds_the_measured_score() {
        for (passed, runs, point) in [(0, 2, 0.0), (2, 2, 1.0), (1, 4, 0.0), (3, 3, 0.9)] {
            let found = interval(&[sample(passed, runs)], point);
            assert!(
                found.low <= point && point <= found.high,
                "{found:?} {point}"
            );
        }
    }

    #[test]
    fn a_heavier_task_moves_the_suite_interval_more() {
        let heavy = Sample {
            weight: 9,
            ..sample(1, 2)
        };
        let light = sample(2, 2);
        let weighted = interval(&[heavy, light], 0.1);
        let even = interval(&[sample(1, 2), light], 0.5);
        assert!(weighted.high < even.high, "{weighted:?} {even:?}");
    }

    #[test]
    fn no_runs_give_a_point() {
        let found = interval(&[sample(0, 0)], 0.3);
        assert_eq!(
            found,
            Interval {
                low: 0.3,
                high: 0.3
            }
        );
    }

    /// A suite shaped like an early `evals/bench`: seven tasks of weights 1, 1, 1, 1, 2, 3, 3,
    /// each with `passed` of `runs` runs at `quality`.
    fn suite(passed: [u32; 7], runs: u32, quality: f64) -> Vec<Sample> {
        [1, 1, 1, 1, 2, 3, 3]
            .into_iter()
            .zip(passed)
            .map(|(weight, passed)| Sample {
                weight,
                passed,
                runs,
                quality: (passed > 0).then_some(quality),
            })
            .collect()
    }

    #[test]
    fn two_benchmarks_of_the_same_runs_are_a_coin_flip_apart() {
        let same = suite([4; 7], 4, 0.9);
        let chance = chance_of_a_fall(&same, &same).expect("runs");
        assert!((0.4..0.6).contains(&chance), "{chance}");
    }

    #[test]
    fn a_fall_from_grade_a_to_c_at_four_runs_is_more_than_noise_though_the_intervals_overlap() {
        let was = suite([4; 7], 4, 0.9);
        // The three heaviest tasks pass only half the time: the score falls from about 0.9 to 0.5.
        let now = suite([4, 4, 4, 4, 2, 2, 2], 4, 0.9);
        let chance = chance_of_a_fall(&was, &now).expect("runs");
        assert!(chance >= CONFIDENCE, "{chance}");
        let rise = chance_of_a_fall(&now, &was).expect("runs");
        assert!(rise <= 1.0 - CONFIDENCE, "{rise}");
        // The intervals themselves overlap, which is why they cannot decide it.
        let (old, new) = (interval(&was, 0.9), interval(&now, 0.5));
        assert!(new.high >= old.low, "{old:?} {new:?}");
    }

    #[test]
    fn a_small_change_or_a_few_runs_is_not_told_apart_from_noise() {
        let was = suite([4; 7], 4, 0.9);
        // One light task lost one pass out of four.
        let slightly = suite([3, 4, 4, 4, 4, 4, 4], 4, 0.9);
        let chance = chance_of_a_fall(&was, &slightly).expect("runs");
        assert!(chance < CONFIDENCE, "{chance}");
        // The same big fall measured on two runs a task is weaker evidence than on eight.
        let few = chance_of_a_fall(
            &suite([2; 7], 2, 0.9),
            &suite([2, 2, 2, 2, 1, 1, 1], 2, 0.9),
        )
        .expect("runs");
        let many = chance_of_a_fall(
            &suite([8; 7], 8, 0.9),
            &suite([8, 8, 8, 8, 4, 4, 4], 8, 0.9),
        )
        .expect("runs");
        assert!(many > few, "{many} against {few}");
    }

    #[test]
    fn a_benchmark_that_says_nothing_has_no_chance_of_anything() {
        let empty = [Sample {
            weight: 0,
            passed: 4,
            runs: 4,
            quality: Some(0.9),
        }];
        assert_eq!(chance_of_a_fall(&empty, &suite([4; 7], 4, 0.9)), None);
        assert_eq!(chance_of_a_fall(&suite([4; 7], 4, 0.9), &[]), None);
    }

    #[test]
    fn a_range_across_a_threshold_straddles_a_grade() {
        assert!(
            Interval {
                low: 0.8,
                high: 0.9
            }
            .straddles_a_grade()
        );
        assert!(
            !Interval {
                low: 0.86,
                high: 0.95
            }
            .straddles_a_grade()
        );
    }

    /// Scores that wobble around `centre` by a fixed, repeatable pattern: no randomness, so a
    /// test of the statistic is itself repeatable.
    fn wobble(centre: f64, n: usize) -> Vec<f64> {
        (0..n)
            .map(|i| {
                #[expect(
                    clippy::cast_precision_loss,
                    reason = "a small index is exact in a float"
                )]
                let step = ((i * 7) % 11) as f64 / 11.0 - 0.5;
                step.mul_add(0.2, centre)
            })
            .collect()
    }

    #[test]
    fn a_real_gain_in_scores_is_called_one() {
        let old = wobble(0.50, 16);
        let new = wobble(0.62, 16);
        let gain = chance_of_a_gain_scores(&old, &new).expect("scores");
        assert!(gain.chance > CONFIDENCE, "{gain:?}");
        assert!((gain.mean - 0.12).abs() < 1e-9, "{gain:?}");
        assert!(gain.low > 0.0, "{gain:?}");
    }

    #[test]
    fn the_same_scores_twice_are_a_coin_flip_at_most() {
        let scores = wobble(0.5, 16);
        let gain = chance_of_a_gain_scores(&scores, &scores).expect("scores");
        assert!(gain.chance < 0.05, "no difference is no gain: {gain:?}");
        assert!(
            gain.fall < 0.05,
            "no difference is no fall either: {gain:?}"
        );
        assert!(gain.mean.abs() < 1e-12);
    }

    #[test]
    fn a_fall_in_scores_is_not_a_gain() {
        let gain = chance_of_a_gain_scores(&wobble(0.7, 16), &wobble(0.5, 16)).expect("scores");
        assert!(gain.chance < 0.01, "{gain:?}");
        assert!(gain.fall > 0.99, "{gain:?}");
        assert!(gain.high < 0.0, "{gain:?}");
    }

    #[test]
    fn a_noisy_difference_with_no_shift_rarely_passes_the_bar() {
        // Pairs that differ by a zero-sum pattern: the means agree, so about as many fixed
        // patterns clear the bar by luck as the bar allows.
        let mut cleared = 0;
        for shift in 0..40_u32 {
            let old: Vec<f64> = (0..12)
                .map(|i| f64::from((i * 5 + shift) % 9) / 9.0)
                .collect();
            let new: Vec<f64> = (0..12)
                .map(|i| f64::from((i * 7 + shift * 3) % 9) / 9.0)
                .collect();
            let gain = chance_of_a_gain_scores(&old, &new).expect("scores");
            if gain.chance >= CONFIDENCE {
                cleared += 1;
            }
        }
        assert!(
            cleared <= 6,
            "{cleared} of 40 null comparisons cleared the bar"
        );
    }

    #[test]
    fn scores_that_do_not_pair_say_nothing() {
        assert_eq!(chance_of_a_gain_scores(&[], &[]), None);
        assert_eq!(chance_of_a_gain_scores(&[0.5], &[0.5, 0.6]), None);
    }

    #[test]
    fn the_interval_of_scores_holds_their_mean_and_narrows_with_more_of_them() {
        let few = interval_of_scores(&wobble(0.5, 4)).expect("scores");
        let many = interval_of_scores(&wobble(0.5, 64)).expect("scores");
        let mean = |scores: &[f64]| {
            scores.iter().sum::<f64>() / f64::from(u32::try_from(scores.len()).unwrap_or(u32::MAX))
        };
        assert!(few.low <= mean(&wobble(0.5, 4)) && mean(&wobble(0.5, 4)) <= few.high);
        assert!(many.high - many.low < few.high - few.low);
        assert_eq!(interval_of_scores(&[]), None);
        let one = interval_of_scores(&[0.4]).expect("one score");
        assert!((one.low - 0.4).abs() < f64::EPSILON && (one.high - 0.4).abs() < f64::EPSILON);
    }
}
