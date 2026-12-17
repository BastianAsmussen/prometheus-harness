//! Pure evaluation and scoring for the standalone Prometheus harness.
//!
//! The modules here are the parts of the evaluator that need no interface, session or review
//! layer: what a run did and how a task scores it ([`score`]), the rules a task puts on a
//! run's trajectory ([`rules`]), the stray-edit guard ([`guard`]), how much a score can be
//! trusted ([`noise`]), the grades and tips saved per model ([`grades`]), and the benchmark
//! history ([`history`]).

pub mod grades;
pub mod guard;
pub mod history;
pub mod noise;
pub mod rules;
pub mod score;
