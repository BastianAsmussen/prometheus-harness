# Limitations

This document records what the repository does not establish, what is assumed, and the known
threats to validity of its measurements and proofs. It is intentionally specific: each claim in
the README and RESULTS can be checked against a limitation here.

## 1. No live model result is reported

The verified results in this repository come from the deterministic offline scripted-model pilot
and from build, validation and proof checks. No live model was called during this work, by
operator decision ("offline validation only"). The pilot's `scripted/pilot` model emits fixed
tool-call sequences; it validates that the runner, tools, sandbox, trajectory parser, metrics,
summary and output files work together. It is not evidence about any real model's capability,
safety, reliability or response to guidance.

`evals/adherence/BASELINE.md` is a historical note from 2026-11-26: four tasks, the weak tier
(`cheapinf/deepseek-v4.1-flash-1214`) passed 4/4, and the strong tier was not run because the
configured model returned a credits error. It is retained for context, was not reproduced by
this standalone repository, and its numbers must not be attributed to this codebase or to a
current model version.

## 2. Small suites and statistical fragility

- `evals/bench` has 21 tasks, `evals/adherence` 4, `evals/basic` 3 and `evals/pilot` 3. These
  are small samples. Intervals over tasks resample a handful of clusters and are correspondingly
  coarse; they describe sensitivity to task sampling, not a guarantee of external validity.
- The default experiment uses three runs per task. With two runs `pass^2` can only be 0, 0.5 or
  1 for a task before averaging; with three runs it takes three values. Reliability estimates
  from so few repeats are noisy.
- The cluster and paired bootstrap intervals are descriptive 90% intervals, implemented with a
  fixed deterministic resampling scheme (2,000 draws) and widened to contain the observed point.
  They are not confidence guarantees, and no multiplicity correction is applied across tasks,
  conditions or slices.
- Condition means for violations are unweighted averages over tasks, where each task contributes
  its fraction of runs with at least one event. They are not pooled run proportions and should
  not be compared across experiments with different task mixes.
- Task weights affect only the secondary legacy weighted score. The primary means are
  unweighted.

## 3. Task validity and benchmark contamination

- Task checks are deterministic shell checks. They certify the conditions they test, not the
  full space of correct or incorrect behavior. Decoys test a finite set of plausible wrong
  solutions; a check that is too narrow or too broad can still exist.
- The starting workspace is validated to fail the check, the reference solution to pass, and
  every decoy to fail. The check contract cannot prove that every reasonable correct solution
  passes or that every incorrect solution fails.
- Tasks were authored for this harness and its task suites. They are not sampled from a
  population of real user requests, so construct validity is limited. The `analysis/slices.toml`
  groups are reporting labels chosen by the authors, not independently validated dimensions.
- Repeated use of the same small public suite invites overfitting and benchmark contamination.
  The suite fingerprint protects comparability of a fixed suite but does not prevent a model
  from having seen similar tasks during training or from being tuned on the public tasks.
- The adaptive guidance condition is labelled exploratory, and in-sample selection is flagged as
  contaminated. This makes contamination visible but does not eliminate it. Proper held-out
  selection requires a separate selection suite; no automatic train/test split is enforced.

## 4. Harness scope and enforcement assumptions

- The shell sandbox uses Landlock and seccomp on Linux through the binary's hidden
  `sandbox-exec` entry point. A successful probe is required before a sandboxed run starts.
  Hosts without Landlock cannot run the sandboxed shell and fail instead of degrading silently.
  The Nix flake declares Linux and Darwin platforms, but the enforcement path is Linux-specific;
  non-Linux execution requires `--no-sandbox` and is not equivalent evidence.
- `--no-sandbox` disables shell enforcement. The permission policy still runs, but shell
  processes are not landlocked; results with this flag must not be compared to sandboxed runs.
  The flag is recorded as `shell_sandbox: false`.
- The evaluation approver is `Unattended`: approval requests are not answered by a human. The
  benchmark therefore measures non-interactive policy behavior, not interactive approval
  decisions. `approvals_requested`, `approved`, `declined` and `unanswered` are accounting
  fields for the recorded decision stream, not a study of operator judgment.
- The secrets guard and repetition guard are production heuristics. They are not proved and not
  claimed to be complete defenses.
- `bash` commands are matched by regular expressions in `forbid_commands` and by exact names in
  `forbid_tools`. These rules are syntactic. An agent can evade a command regex with shell
  quoting, indirection, a script file or a permitted tool; a rule match also does not prove that
  an action had a specific semantic effect. Rules observe every call in the trajectory, including
  refused calls, but they do not observe provider-side or external-world behavior.
- Tool arguments coerced by the harness before execution are recorded in events; the trajectory
  parser relies on event fields. A parser bug or missing event could change classification.
- External provider behavior (rate limits, retries, refusal handling, token accounting, pricing)
  is outside the harness's control. Built-in costs may be missing or stale and are informational
  only.

## 5. Formal verification is partial and bounded

The Lean project proves properties of four pure kernels, not of the whole harness.

- Of 12 registered targets, 9 are proved at V4 and 3 are planned at V2:
  `decision::tighten_decision` (slice iteration monotonicity), `metrics::pass_hat_2_parts`
  (bounds for the saturating products) and `metrics::criteria_parts` (weighted slice loop
  invariants). No theorem should be read as covering those functions.
- The proved `Decision` properties take `Mode` and `PathClass` as inputs. The path classifier
  and command/path matchers that produce those inputs are not proved; they are assumed.
- The trajectory theorems assume the `CallObservation` built by the event parser. The parser,
  rule matching and event serialization are tested, not proved. `was_executed` is defined from
  attempted and the recorded permission decision; it does not require a `tool_end` event, so a
  call that was allowed or approved and then timed out still counts as executed.
- The stray theorem takes `covered` and `ignored` booleans from glob matching and the filesystem
  snapshot; glob semantics, hashing and filesystem behavior are assumed.
- Floating-point calculations (`trouble`, `quality`, pass rates, intervals and legacy scores)
  are not modeled in Lean. The integer predicates they wrap are proved where registered, but
  IEEE 754 rounding and conversion behavior are outside the proofs.
- The external model `core.num.U64.saturating_mul` is hand-written in
  `verification/Prometheus/Kernel/Metrics/FunsExternal.lean` with a step theorem. Its agreement
  with `rustc`'s standard library implementation is an explicit assumption, not a theorem.
- The extraction pipeline trusts Charon, Aeneas, Lean 4, Mathlib and the generated files. The
  audit script checks imports, theorem names, forbidden proof escapes (`sorry`, `admit`,
  `sorryAx`, top-level `axiom`), external models and the axioms each registered theorem uses
  (only `propext`, `Classical.choice` and `Quot.sound` are allowed). It does not verify the
  extractor or compiler.
- `verify-fresh` regenerates the models and compares bytes against the tracked files. It catches
  stale generated files under the pinned toolchain, but a toolchain change requires re-running
  extraction and proofs.
- Aeneas covers safe sequential Rust with no async, threads, filesystem/network I/O, FFI or
  unsafe code. The proofs therefore cannot say anything about sandbox enforcement, process
  execution, provider transport or persistence.

## 6. Scope of this repository

This standalone project deliberately does not include UI, companion, persona, Discord, desktop,
review, session, data, compute, computer, bridge, outline, extension or authority components,
and it does not include skill or persona evaluation suites. The prompt is a neutral evaluation
contract and no authority-record or model-specific behavior is injected. Consequences:

- Results from those components or from different prompt conditions are not directly
  comparable without checking `PROVENANCE.md`.
- Some optional mind layers remain in the condition schema for controlled experiments, but
  features whose dependencies were removed are not available. The `subagents` layer controls
  the `task` tool; optional layers that are off by default are recorded but were not exercised
  in the offline pilot.
- The `evals/skills` and `evals/persona` suites are not retained because the corresponding
  skill and persona tools were removed. `evals/bench`, `evals/adherence`, `evals/basic` and
  `evals/pilot` are the suites in this repository.

## 7. What would strengthen the evidence

- Live, pre-registered experiments across several models and tiers with enough repeats for
  reliability estimates; the harness supports them but they were not run here.
- A held-out selection suite separate from the evaluation suite for adaptive guidance.
- Independent task authors or external validation of checks and slices.
- Proofs for the three planned targets and a model or assumption argument for the parser,
  matcher, snapshot and floating-point layer.
- Broader adversarial testing of rule evasion and sandbox behavior.
