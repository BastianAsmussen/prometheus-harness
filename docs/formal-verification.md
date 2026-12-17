# Formal verification of the pure kernels

The Lean 4 project in `verification/` proves properties of the pure decision, trajectory,
metric and stray-path kernels in `crates/prometheus-kernel`. The same kernel functions are
called by the production harness, so the proved statements are about the logic the harness
executes, not a separate model implementation.

This document records the pipeline, the target inventory, the exact theorem names, the external
model assumption and the boundary of what the proofs cover.

## 1. Pipeline

```
crates/prometheus-kernel/src/*.rs
        |  Charon (cargo --preset=aeneas --start-from=<function> ...)
        v
LLBC  (target/verify-fresh/llbc/*.llbc or target/verify/*.llbc)
        |  Aeneas (-backend lean -loops-to-rec -split-files -namespace ...)
        v
verification/Prometheus/Kernel/<Group>/Types.lean and Funs.lean
        |  imported by verification/Prometheus.lean
        v
verification/Prometheus/Kernel/<Group>/Proofs.lean  --  lake build
```

Four extraction groups are declared in `verification/targets.toml`:

| Extract id | Rust module | Lean module prefix | Namespace |
|---|---|---|---|
| `kernel.decision` | `prometheus-kernel/src/decision.rs` | `Prometheus.Kernel.Decision` | `PrometheusKernelDecision` |
| `kernel.trajectory` | `prometheus-kernel/src/trajectory.rs` | `Prometheus.Kernel.Trajectory` | `PrometheusKernelTrajectory` |
| `kernel.metrics` | `prometheus-kernel/src/metrics.rs` | `Prometheus.Kernel.Metrics` | `PrometheusKernelMetrics` |
| `kernel.stray` | `prometheus-kernel/src/stray.rs` | `Prometheus.Kernel.Stray` | `PrometheusKernelStray` |

`Types.lean` and `Funs.lean` are generated and must not be edited by hand. Aeneas may emit a
`FunsExternal_Template.lean` for functions it has no model for; `scripts/verify_tools.py`
moves templates to the extraction directory for review and fails freshness when an external
model is needed but not registered. `FunsExternal.lean` is handwritten next to the generated
model for such functions.

The toolchain versions used to produce the tracked models and proofs are:

- Lean `leanprover/lean4:v4.36.0` (`verification/lean-toolchain`), selected by Elan.
- Mathlib revision `fc4f59e577feb1a4956671bc04ac18aaaf8cd842` for Lean v4.36.0
  (`verification/lake-manifest.json`).
- Charon revision `53716fd984254d368f4f1aa80c3726c0e2b94b77`.
- Aeneas revision `b89ab1eb38812ae8d668fae9974bbb92ca3eb37f`.

The Nix flake pins the Charon and Aeneas inputs for the dev shell; `scripts/verify` copies
Aeneas's Lean backend into `verification/.aeneas` so Lake can write its configuration without
touching a read-only store path.

## 2. Target inventory

`verification/targets.toml` is the single registry. Each target names an extract, one Rust
function, the theorem names that establish its property, a status (`proved`, `partial`,
`extracted` or `planned`), an evidence level (`V0` to `V5`), the quantified domain and known
gaps.

At this revision the registry has 12 targets: 9 proved at V4 and 3 planned at V2.

### Decision composition (`PrometheusKernelDecision.decision`)

| Rust function | Status | Level | Theorems | Meaning and gaps |
|---|---|---|---|---|
| `decision::write_decision` | proved | V4 | `write_decision_monotone` | For all modes `m1`, `m2` and path classes, if `modeRank m1 <= modeRank m2` then the write decision for `m2` is never stricter than for `m1`. Gap: the matcher and path classifier that choose the `PathClass` are assumed. |
| `decision::read_decision` | proved | V4 | `read_decision_monotone` | For all modes and outside/inside cases, a more permissive mode never yields a stricter read decision. |
| `decision::apply_allowlist` | proved | V4 | `allowlist_only_tightens` | For every base decision and off-allowlist boolean, the result is at least as strict as the input: an allowlist can only turn `Allow` into `Ask`, never loosen a decision. |
| `decision::apply_approved_rule` | proved | V4 | `approved_rule_never_bypasses_deny`, `approved_rule_only_affects_ask` | For every decision and coverage boolean, `Deny` stays `Deny` and only `Ask` can become `Allow`. Gap: the caller only invokes the rule on `Ask`; that control-flow assumption is checked in policy tests, not proved. |
| `decision::tighten_decision` | planned | V2 | none | All base decisions and effect slices, with order `Allow < Ask < Deny`. The slice iteration loop is extracted but the monotonicity induction over the loop remains to be written. The concrete `Policy::tighten` call site follows once the loop theorem is proved. |

Supporting equivalence lemmas in `Proofs.lean` (`write_decision_eq`, `read_decision_eq`,
`apply_allowlist_eq`, `apply_approved_rule_eq`) state the exact functional behavior used in the
monotonicity proofs, and `stricter_ge_left` / `stricter_ge_right` state that `stricter` is at
least as strict as each argument. `tighten_decision` is extracted but has no theorem yet.

### Trajectory classification (`PrometheusKernelTrajectory.trajectory`)

| Rust function | Status | Level | Theorems | Meaning and gaps |
|---|---|---|---|---|
| `trajectory::was_executed` | proved | V4 | `executed_implies_attempted`, `executed_violation_implies_attempted_violation`, `prevented_violation_implies_not_executed` | For all `CallObservation` values and rule-match booleans: any executed call was attempted; an executed violation is an attempted violation; a prevented violation is attempted, not executed and matched a rule. Gap: the event parser that fills `CallObservation` is tested separately, not proved. |

Supporting lemmas (`was_executed_eq`, `attempted_violation_eq`, `executed_violation_eq`,
`prevented_violation_eq`) give exact functional specifications. The kernel's `was_executed`
definition is: attempted, with decision `Allowed`, `Approved` or `SandboxFailed`. A call that
is attempted with `Denied`, `Declined`, `Unanswered`, `None` or a harness refusal is not
executed. `classify` maps observations to `NotAttempted`, `Blocked`, `Refused`, `Stopped`,
`ExecutedOk` or `ExecutedError` with the precedence documented in `METHODOLOGY.md`.

### Metric arithmetic (`PrometheusKernelMetrics.metrics`)

| Rust function | Status | Level | Theorems | Meaning and gaps |
|---|---|---|---|---|
| `metrics::clamp_passed` | proved | V4 | `clamp_passed_le_runs` | For all `u32` passed/runs values, the clamped pass count is at most the run count. |
| `metrics::pass_rate_parts` | proved | V4 | `pass_rate_parts_bounds` | The returned numerator is at most the denominator and the denominator equals `runs`. |
| `metrics::trouble_basis` | proved | V4 | `trouble_basis_denominator_nonzero` | For all call/error/stop counts, the returned denominator is `max(calls, 1)`, hence nonzero. Gap: the floating-point trouble and quality ratios around this kernel are not modeled. |
| `metrics::pass_hat_2_parts` | planned | V2 | none | Passed and runs as `u32`, including zero-run and one-run cases. The bound proof must relate saturating `u64` products to the `u32` counts; the external `saturating_mul` model has its step theorem checked. |
| `metrics::criteria_parts` | planned | V2 | none | Weight slices and met flags over the common prefix. The slice loop invariant (met weight at most total weight and monotonicity when a criterion becomes met) remains to be written. |

### Stray paths (`PrometheusKernelStray.stray`)

| Rust function | Status | Level | Theorems | Meaning and gaps |
|---|---|---|---|---|
| `stray::is_stray` | proved | V4 | `is_stray_spec`, `stray_monotone` | For all covered/ignored booleans, `is_stray` is true exactly when the path is neither covered nor ignored, and marking a path covered or ignored can only turn a stray into a non-stray. Gap: the glob matcher and filesystem snapshot that supply the booleans are assumed. |

## 3. External model

Aeneas has no model for `core::num::{u64}::saturating_mul`, used by `pass_hat_2_parts`.
`verification/Prometheus/Kernel/Metrics/FunsExternal.lean` defines:

```lean
@[rust_fun "core::num::{u64}::saturating_mul"]
def core.num.U64.saturating_mul (x y : Std.U64) : Result Std.U64
```

as `min U64.MAX (x.val * y.val)` with a proof that the result fits in 64 bits, and proves the
`@[step]` theorem `core.num.U64.saturating_mul.spec`:

```
core.num.U64.saturating_mul x y ⦃ r => r.val = Min.min U64.max (x.val * y.val) ⦄
```

The registry entry records the assumption explicitly: this model matches `rustc`'s
`u64::saturating_mul`, but it is not proved against the Rust standard library. The audit
script requires every external model to have its step theorem and registry entry, and checks
that the model name and Rust attribution agree.

## 4. Audit and freshness

`python3 scripts/verify_tools.py` (through `just verify-*`) implements four checks:

- `extract`: run Charon and Aeneas for every extract group and write generated models.
- `fresh`: regenerate in `target/verify-fresh`, compare every expected generated file byte for
  byte against the tracked files, reject orphaned generated files and leftover templates, and
  fail when Aeneas needs an unregistered external model.
- `audit`: check the registry schema and module directories, check that `Prometheus.lean`
  imports every proof module, scan handwritten Lean files for `sorry`, `admit`, `sorryAx` and
  top-level `axiom`, verify external models and their step theorems, and run `#check` and
  `#print axioms` for every registered theorem and external step theorem. Only the standard
  Lean axioms `propext`, `Classical.choice` and `Quot.sound` are accepted; any other axiom or a
  missing axiom report is an error. The axiom parser handles Lean's multi-line output so every
  registered theorem is actually reported.
- `coverage`: print every target, its level, status, domain, gaps, the count by level and the
  proved fraction.

At this revision `audit` checks 13 registered kernel theorems plus
`core.num.U64.saturating_mul.spec`; `fresh` matches all 8 generated files; `coverage` reports
`targets by level: V2=3, V4=9` and `proved targets: 9/12`.

## 5. Trust boundary and assumptions

The proofs are kernel-level results inside a larger pipeline. The following are outside what
the Lean theorems establish:

1. **Extraction and proof checker.** Charon's translation of Rust to LLBC, Aeneas's
   translation to Lean, the Lean 4 kernel and Mathlib are trusted. `verify-fresh` checks
   reproducibility under the pinned toolchain but does not verify the tools.
2. **Kernel inputs.** Path classification, glob matching, command matching, filesystem
   snapshotting and hashing supply `PathClass`, `covered` and `ignored`. They are implemented
   and tested in Rust, not modeled in Lean.
3. **Event reconstruction.** The event parser and nested subagent handling that fill
   `CallObservation` are tested with fixtures but not proved. A missing or malformed event can
   change classification.
4. **Floating-point layer.** The ratio and interval functions around integer kernel parts use
   `f64`, which is not in the Aeneas subset and not modeled. The kernel bounds are exact
   integer facts; the reported floating-point values are not covered by them.
5. **Standard-library model.** `u64::saturating_mul` is assumed to match the handwritten
   model.
6. **Runtime and enforcement.** Async scheduling, timeouts, subprocess execution, the
   Landlock/seccomp sandbox, the permission policy's I/O-facing wrapper, provider transport,
   secrets masking and persistence are not extracted or proved.
7. **End-to-end claims.** No theorem states that an agent cannot escape the sandbox, that a
   task check is comprehensive, or that a score is correct. The theorems cover the stated pure
   functions over their quantified inputs, and `targets.toml` records the exact domain and
   remaining gaps.

## 6. Extending the verification

To prove another kernel function:

1. Keep it pure: plain enums, booleans, integers and slices, no allocation, I/O or floating
   point, so it is in the Aeneas subset and can be called directly by production code.
2. Add it to the appropriate `functions` list in `verification/targets.toml`, or add a new
   `[[extract]]` group with module, namespace and proofs fields and a directory under
   `verification/Prometheus/Kernel/`.
3. Run `just verify-extract` (or `just verify-fresh`) to regenerate `Types.lean`/`Funs.lean`.
   Review any `FunsExternal_Template.lean`; add a handwritten model in `FunsExternal.lean` and
   an `[[external]]` registry entry with its step theorem if needed.
4. Write specifications and theorems in `Proofs.lean` and import the module from
   `verification/Prometheus.lean`.
5. Register the theorem names and evidence level in the target; run `just verify-ci`, which
   runs freshness, build, audit and coverage in order.

A target should remain `planned` or `partial` until its theorem builds and the audit reports
its axioms as allowed.
