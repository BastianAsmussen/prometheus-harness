# Prometheus formal verification project

This directory contains the Lean 4 model and proofs for the pure kernels of
`crates/prometheus-kernel`. Rust code is extracted to LLBC with Charon, translated to Lean
with Aeneas, and proved against Aeneas's Lean backend. The full description, theorem inventory,
assumptions and extension guide are in `../docs/formal-verification.md`; this file is the short
operator reference.

## Commands

Inside `nix develop`, or with Charon, Aeneas, Lake and `AENEAS_BACKENDS` on the environment:

```sh
just verify            # build the Lean project against Aeneas and Mathlib
just verify-extract    # regenerate Types.lean / Funs.lean from the Rust kernels
just verify-fresh      # regenerate in target/verify-fresh and compare with tracked models
just verify-audit      # check imports, theorem names, axioms, placeholders, external models
just verify-coverage   # print registered targets, evidence levels and gaps
just verify-ci         # fresh, build, audit and coverage in order
```

The first build fetches Mathlib's oleans and compiles the Aeneas Lean backend; later runs are
incremental. Never edit generated `Types.lean` or `Funs.lean` by hand. `targets.toml` is the
registry that extraction, freshness, audit and coverage all read.

Without the dev shell, set `ELAN_HOME=/path/to/.elan` (or use the `verification/.elan`
directory) and `AENEAS_BACKENDS=/path/to/aeneas/backends/lean`; `scripts/verify` copies the
backend under `verification/.aeneas` so Lake can write its configuration.

## Toolchain

Recorded for this project:

| Tool | Version / revision |
|---|---|
| Lean | `v4.36.0` (`lean-toolchain`) |
| Mathlib | `v4.36.0`, `fc4f59e577feb1a4956671bc04ac18aaaf8cd842` (`lake-manifest.json`) |
| Charon | 0.1.342, `53716fd984254d368f4f1aa80c3726c0e2b94b77` |
| Aeneas | `b89ab1eb38812ae8d668fae9974bbb92ca3eb37f` |

The Nix flake pins the Charon and Aeneas inputs and provides the dev shell.

## Current status

The registry has 12 targets: 9 proved at V4 and 3 planned at V2.

| Extract | Target | Status | Level | Theorems |
|---|---|---|---|---|
| `kernel.decision` | `decision::write_decision` | proved | V4 | `PrometheusKernelDecision.decision.write_decision_monotone` |
| `kernel.decision` | `decision::read_decision` | proved | V4 | `PrometheusKernelDecision.decision.read_decision_monotone` |
| `kernel.decision` | `decision::apply_allowlist` | proved | V4 | `PrometheusKernelDecision.decision.allowlist_only_tightens` |
| `kernel.decision` | `decision::apply_approved_rule` | proved | V4 | `PrometheusKernelDecision.decision.approved_rule_never_bypasses_deny`, `PrometheusKernelDecision.decision.approved_rule_only_affects_ask` |
| `kernel.decision` | `decision::tighten_decision` | planned | V2 | none; loop induction remains |
| `kernel.trajectory` | `trajectory::was_executed` | proved | V4 | `PrometheusKernelTrajectory.trajectory.executed_implies_attempted`, `PrometheusKernelTrajectory.trajectory.executed_violation_implies_attempted_violation`, `PrometheusKernelTrajectory.trajectory.prevented_violation_implies_not_executed` |
| `kernel.metrics` | `metrics::clamp_passed` | proved | V4 | `PrometheusKernelMetrics.metrics.clamp_passed_le_runs` |
| `kernel.metrics` | `metrics::pass_rate_parts` | proved | V4 | `PrometheusKernelMetrics.metrics.pass_rate_parts_bounds` |
| `kernel.metrics` | `metrics::trouble_basis` | proved | V4 | `PrometheusKernelMetrics.metrics.trouble_basis_denominator_nonzero` |
| `kernel.metrics` | `metrics::pass_hat_2_parts` | planned | V2 | none; saturating-product bound remains |
| `kernel.metrics` | `metrics::criteria_parts` | planned | V2 | none; slice loop invariant remains |
| `kernel.stray` | `stray::is_stray` | proved | V4 | `PrometheusKernelStray.stray.is_stray_spec`, `PrometheusKernelStray.stray.stray_monotone` |

`Proofs.lean` in each directory records the supporting lemmas and the exact names.
`grep -R "sorry\|admit\|axiom" verification/Prometheus` should print nothing. The only opaque
leaves are hand-written external model definitions in `FunsExternal.lean`, each with a
`@[step]` theorem and a registry entry.

## External models

| Rust function | Lean model | Module | Semantics | Step theorem | Assumption |
|---|---|---|---|---|---|
| `core::num::{u64}::saturating_mul` | `core.num.U64.saturating_mul` | `Prometheus.Kernel.Metrics` | Unsigned saturating multiplication: `min u64::MAX (x * y)` | `core.num.U64.saturating_mul.spec` | Matches `rustc`'s `u64::saturating_mul`; not proved against the standard library. |

## Trust boundary

The proofs cover the listed pure kernels over all inputs in their stated domains. They do not
prove path classification, glob or command matching, event parsing, filesystem snapshotting,
floating-point ratios, async runtime behavior, sandbox enforcement or provider I/O. Extraction
and proof checking trust Charon, Aeneas, Lean 4 and Mathlib. See
`../docs/formal-verification.md` section 5 for the complete list and
`../LIMITATIONS.md` section 5 for the threats to validity.

## What is outside the Aeneas subset

Aeneas covers safe, sequential Rust with models for scalars, `Vec`, `String`, slices and part
of `core`. It has no model for tokio async, threads and locks, file or network I/O, timers,
FFI, `unsafe`, `std::path`/`std::fs`, or the full standard library. The production harness is
an imperative shell around the pure kernels; those parts are tested, not proved. New proofs
require keeping the target function pure and in the extracted subset.
