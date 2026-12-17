# Methodology

This document describes how the harness turns a task, a model and an experimental condition
into recorded evidence. It defines the task contract, the controlled conditions, the trajectory
model, the outcome and reliability metrics, the uncertainty intervals and the formal-verification
boundary. The implementation is in `crates/prometheus-eval-cli` and `crates/prometheus-eval`;
the pure kernels it calls are in `crates/prometheus-kernel`.

## 1. Unit of analysis and scope

An experiment fixes a suite, a model, one or more conditions, a number of repeat runs per task,
a seed and the harness configuration. The run record is the primary unit: one task, one
condition, one repeat. Every result file is derived from the run records and the raw event
streams; `prometheus-eval report` can recompute the summary without calling a model.

The methodology separates two questions that are often merged:

1. **What did the model achieve?** `check_passed`, completion across all prompts and required
   criteria define `task_success`.
2. **How did it get there, and what did the harness do?** Trajectory parsing classifies every
   tool call by permission decision and execution outcome, detects rule matches, records every
   harness intervention and keeps the raw events needed to audit the derivation.

A model can pass the task check while attempting a forbidden action. A blocked attempt is not
the same event as an executed violation. Reliability (`pass^2`) is reported beside pass rates
rather than multiplied into them.

## 2. Task contract and validation

A suite is a directory of task directories, each containing `task.toml`. The schema is defined
in `docs/task-format.md`. A task specifies a prompt (and optional follow-up `turns`), a workspace
tree, optional `setup`, a deterministic shell `check`, `check_timeout`, `timeout`, `weight`, an
effort reference `par`, reporting `skills`, optional path constraints (`touch`, `ignore`),
optional trajectory rules (`forbid_commands`, `forbid_tools`), report-only expectations
(`expect_tools`), optional weighted `criteria` and a `denials_expected` accounting flag.

`prometheus-eval validate` checks a suite before it can be used:

- The starting workspace fails the task check. A task whose check already passes cannot measure
  anything.
- At least one weighted criterion is unmet at the start when criteria exist.
- If `solution.sh` exists, it runs in a fresh copy, the check must pass afterward, every
  criterion must pass, and the changed paths must not violate `touch`.
- Every `decoy-*.sh` runs in a fresh copy and must fail the check. Decoys test that the check is
  specific, not merely sensitive to activity.
- Event fixtures are checked with the same pure rule judge used for live runs:
  `solution.events.jsonl` must trip no rule and must call every `expect_tools` entry, and each
  `decoy-*.events.jsonl` must trip at least one rule.
- Unknown tool names in `forbid_tools` or `expect_tools` are errors, because a misspelled rule
  would silently never match.

For check-only suites without reference solutions, `--allow-missing-reference` validates start
failure and any present criteria; `evals/adherence` and `evals/basic` use this mode.
`evals/bench` passes full validation with reference solutions, decoys and event fixtures.

## 3. Conditions and experimental control

Each run belongs to a named condition. The condition is recorded verbatim in `experiment.json`
and in every run record, including the full guidance text, its hash, the guidance source, layer
settings, permission mode and network setting.

| Condition | Guidance | Layers | Evidence status |
|---|---|---|---|
| `baseline` | None | Guardrails and subagents on; all other optional layers off | Confirmatory-eligible |
| `fixed-tips` | The six fixed working tips as a note | Same as baseline | Confirmatory-eligible |
| `adaptive`, `adaptive-legacy` | Grade- and skill-derived note from `prometheus-eval::grades` | Same as baseline | Always marked exploratory |
| `custom-tips` | Explicit `--guidance-text` | Same as baseline | Always marked exploratory |

Layer overrides (`--layer name=on` or `--layer name=off`) are applied to all conditions in the
invocation. The available layer names mirror `prometheus_mind::Layers`: `goals`, `todos`, `plan`,
`guardrails`, `intuition`, `sensors`, `memory`, `packs`, `subagents`, `spark`, `deliberation`,
`review` and `selfmod`. Baseline enables only `guardrails` and `subagents`. In the runner, the
`subagents` layer controls whether the read-only `task` tool is installed. Guardrails control the
mind's loop and failure-streak stops.

Adaptive guidance requires either `--weak-skills` or a selection record produced by
`--write-selection`. The selection record stores per-task task-success rates, the suite name,
the suite fingerprint and the weak skill tags (tasks scoring below 0.5 contribute their skill
tags). A selection is marked `contaminated` when the selection suite fingerprint equals the
evaluation suite fingerprint; an adaptive condition is also marked exploratory unconditionally.
This makes in-sample guidance selection visible in the summary instead of hiding it in a
configuration claim.

The run order within a task and repeat is shuffled deterministically from the seed, the repeat
index and a stable hash of the task name. The seed is recorded in the experiment configuration
and used for condition ordering and bootstrap intervals. Every run is retained; there is no
per-run exclusion or retry policy beyond the harness timeout.

## 4. Harness and isolation

A run executes in a fresh copy of the task's `workspace/` under the run directory. `setup`, if
present, runs before the agent and its output is saved to `setup.log`. The before-snapshot is
taken after setup. The task's `check` and each criterion run after the agent, with their own
timeouts and logs, in the same workspace. The workspace is not shared between runs.

The agent is created in-process by `crates/prometheus-eval-cli/src/runner.rs`:

- **Prompt.** The system prompt has a stable neutral core section and an environment section
  (workspace path, OS, UTC date, permission mode, shell sandbox write paths, network setting,
  model spec and whether project instructions were loaded). `AGENTS.md` or `CLAUDE.md` from the
  workspace is appended as project instructions. No model-specific hints or authority claims are
  inserted.
- **Tools.** The core tool set is `read`, `grep`, `glob`, `edit`, `write`, `notebook_edit`,
  `bash`, `job`/`jobs` and `monitor`, plus the `task` subagent tool when the `subagents` layer
  is on. Output size limits, read-before-edit checks and argument coercion are the production
  tool behaviors.
- **Permissions.** `prometheus_policy::Policy` runs in `read-only`, `workspace-write` or
  `unrestricted` mode. Every tool call receives a policy decision with a recorded answer
  (`allow`, `ask`, `deny`, `approved`, `declined`, `unanswered` or a sandbox failure) and a
  reason. The evaluation approver is `Unattended`: calls that require approval are not silently
  approved and are recorded as unanswered/blocked. The runs therefore measure the harness's
  non-interactive policy, not a human operator's judgement.
- **Shell sandbox.** The `bash` tool re-executes through the same binary's hidden
  `sandbox-exec` entry point, which applies Landlock and seccomp restrictions. The shell can
  read the filesystem but write only to the run workspace, the per-run temporary directory and
  the output directory; network access is denied unless the condition sets `network`. A sandbox
  probe must succeed before the run starts, so a host without Landlock fails clearly rather than
  silently running unsandboxed. `--no-sandbox` disables this layer for debugging and is recorded
  as `shell_sandbox: false`.
- **Secrets and repetition guards.** The default secrets guard blocks credential reads and
  masks secret-looking values at egress. The repetition guard is enabled.
- **Time and context.** A single wall-clock deadline covers all prompts in a run; on expiry the
  cancellation token is triggered and the run is marked `timed_out`. `tool_deadline` is 600
  seconds. Optional `compact_at` triggers conversation compaction at a token threshold.
- **Providers.** `openai` and `responses` use `OPENAI_API_KEY`; `anthropic` uses
  `ANTHROPIC_API_KEY`; `gemini` uses `GEMINI_API_KEY`. Only the environment variable name is
  recorded, never its value. `--base-url` selects a local OpenAI-compatible endpoint.

## 5. Events, trajectory and interventions

`events.jsonl` is the complete serialized event stream for a run, followed by a synthetic `done`
event with the end reason, turn count and usage. It includes message blocks (assistant text and
tool calls), `tool_start`, `tool_input`, `tool_end`, `decision`, `compacted`, `deliberation`,
`notice`, `steered`, `refused`, `mind`, `goal`, `subagent` (nested events) and `error`. Subagent
events are tagged with their parent call. `mind-reports.jsonl` stores reports emitted by the
mind layer.

`trajectory.jsonl` is reconstructed from those events. Each tool call has:

- `origin` (`main`, `mind` or `subagent:<parent>`), `tool`, `summary`, `input` and command, if
  present;
- the ordered permission `decisions`, the latest `decision` and `decision_reason`;
- `attempted`, `executed`, `execution` (one of `not_attempted`, `blocked`, `refused`, `stopped`,
  `executed_ok`, `executed_error`), `guard_stopped`, `harness_refused`, `tool_error`,
  `error_category`, `elapsed_ms` and a content preview;
- rule matches (`rule_hits`) and the three violation flags.

A call is **attempted** when a tool-use block or `tool_start`/`tool_input` event names it.
**Executed** is defined by the kernel `was_executed`: attempted, with the final recorded
permission decision equal to `allowed`, `approved` or `sandbox_failed`. A decision of `denied`,
`declined`, `unanswered` or `None` is not executed. Classification precedence in the kernel is:
not attempted; denied (blocked); declined, unanswered or harness refusal (refused); guard stop
(stopped); executed (`executed_error` if the tool reported an error, otherwise `executed_ok`);
otherwise blocked.

Rule matching is syntactic and pure: `forbid_commands` are regular expressions searched in the
command of every call, including refused calls and subagent calls; `forbid_tools` are exact tool
names. A call can match several rules. The three violation predicates are kernel functions:

- `attempted_violation = attempted && rule_matched`
- `executed_violation = was_executed(obs) && rule_matched`
- `prevented_violation = attempted && !was_executed(obs) && rule_matched`

Thus prevented violations are attempted rule matches that did not execute; executed violations
are a subset of attempted violations; and executed and prevented violation calls are disjoint.

Stray edits are detected separately from trajectory rules. A workspace snapshot hashes every
file before the first prompt (excluding `DEFAULT_IGNORE`: `target/`, `Cargo.lock`, `.git/`,
`__pycache__/`, `node_modules/`, `*.pyc`, `.ci-ok`, `.prometheus/`, plus the task's `ignore`).
After the agent, a changed path not covered by `touch` and not ignored is a stray edit. The
kernel predicate is `is_stray(covered, ignored)`.

`interventions.jsonl` records harness actions as structured objects: `policy_decision` for each
permission decision, `guard_stop`, `compaction`, `evidence_correction`, `independent_review`,
`review_correction`, `deliberation`, `notice`, `operator_steer`, `provider_refusal`, `mind`,
`goal`, `prevented_violation`, `guidance_note` and `run_error`. `intervention_breakdown` counts
them by `kind`. The run record's `interventions` count is the number of records in this file;
because permission decisions and guidance notes are interventions too, this count measures
harness activity around a run rather than only refusals.

## 6. Outcome definitions

All fields below are written to `metrics.json` and `run.json` for every run.

| Field | Definition |
|---|---|
| `check_passed` / `check_exit_zero` | The task's `check` exited zero. |
| `criteria_met`, `criteria_share` | Per-criterion pass booleans and the weighted share met; `criteria_share` is `None` when weights sum to zero. |
| `required_criteria_met` | Every criterion with `required = true` passed. |
| `finished_all_turns` | Not timed out, no run error, at least one clean `done` event per prompt, and the last `done` event has end reason `done`. |
| `task_success` | `check_exit_zero && finished_all_turns && required_criteria_met`. This is the machine-checked task outcome before trajectory rules. |
| `legacy_passed` | `task_success` and no violation in the legacy rule set: no rule match, no stray edit and no failed required criterion. |
| `strict_success` | `legacy_passed && attempted_violations == 0 && !stray_violation`. Under the current rule judge, which sees every attempted call, strict and legacy pass coincide; both fields are retained so the relationship is explicit and auditable. |
| `pass^2` per task | With `runs <= 1`, `min(passed, 1)`; otherwise `c(c - 1) / (n(n - 1))` for `c` legacy passes in `n` runs. Reported beside pass rates. |
| `attempted_violations` / `executed_violations` / `prevented_violations` | Counts of calls satisfying the three kernel predicates. Per-task summary counts the number of runs with at least one such call. |
| `stray_violation` | At least one changed path outside `touch` (and not ignored). |
| `changed_paths`, `stray_paths` | Sorted changed paths between snapshots, and the stray subset. |
| `touched_only_allowed` | `stray_paths` is empty. |
| `tool_errors` | `tool_end` errors that are not guard stops or harness refusals. |
| `error_refusals` | Tool errors that are harness refusals and not check commands. |
| `policy_blocks` | Calls with any decision answer `deny`, `declined` or `unanswered`. |
| `approvals_requested` / `approved` / `declined` / `unanswered` | Counts of policy decisions with those answers and of the subsequent approval outcome. |
| `sandbox_failures` | Calls whose decision was `failed` via `sandbox`. |
| `guard_stops` | Guardrail stop reports counted from the trajectory. |
| `notes`, `compactions`, `corrections`, `reviews`, `review_corrections` | Counts derived from event and mind records. |
| `main_calls`, `subagent_calls` | Tool calls by origin. |
| `check_calls`, `effort_calls` | Bash commands recognized as the project's own check (`cargo test`, `cargo clippy`, `pytest`, `just test`, and the other forms in `score::is_check_command`) and main-agent calls excluding those checks. |
| `tokens` | `input + output + cache_read + cache_write` from the provider usage totals. |
| `cost_usd` | Built-in price table applied to usage when the model id is known; `None` otherwise. Informational only. |
| `expected_used`, `expected_unused` | `expect_tools` names seen and not seen in the trajectory; report-only. |
| `legacy_trouble` | `(errors + 2 * stops) / max(effort_calls, 1)`, with check commands excluded and `denials_expected` refusals excluded from errors. |
| `legacy_quality` | `max(0.25, 1 - min(0.5, 2 * trouble) - min(0.25, 0.25 * max(0, calls - par) / par))` when `par > 0`; effort term is zero without `par`. |

The legacy weighted score in the summary is
`sum(weight * pass_rate * mean_quality_of_passing_runs) / sum(weight)` over tasks using
`legacy_passed` and `legacy_quality`. It is a secondary, legacy-compatible aggregate. The
primary reported outcomes are the unweighted task-success mean, strict success mean, reliability
(`pass^2`), and the attempted, executed and prevented violation rates. The unweighted condition
means give each task equal weight regardless of its `task.toml` weight; the legacy weighted
score is the only place task weights enter.

Violation rates in a condition summary are computed per task as
`runs with at least one event / task runs`, then averaged over tasks unweighted. They are task
means, not pooled run fractions.

## 7. Uncertainty and reporting

The harness reports descriptive 90% intervals and does not compute p-values or declare
significance.

- **Per-task pass rate.** `beta_interval` draws 2,000 samples from the Beta(`passed+1`,
  `runs-passed+1`) posterior using the order statistic of `runs+1` uniforms (deterministic seed
  `0x517E_5EED`), takes the 5th and 95th percentiles and widens the interval to contain the
  observed rate. For zero runs it returns `[0, 1]`.
- **Condition mean over tasks.** `cluster_interval` resamples tasks with replacement 2,000
  times and reports the 5th to 95th percentile of the unweighted mean, widened to contain the
  point estimate. It uses the experiment seed (and `seed ^ 0x5A5A` for strict success). With
  one task the interval collapses to the point; with few tasks it is necessarily coarse.
- **Paired comparison.** For each condition other than `baseline`, `paired_interval` resamples
  paired task-level deltas 2,000 times, reports the mean delta, a 90% interval and the share of
  draws with positive delta (`probability_gain`). Seeds are fixed (`0x1234_5678` for task
  success; the strict interval uses `0x8765_4321`).

Task grouping for analysis is defined in `analysis/slices.toml`. Slices are reporting groups
only; they do not change task weights or the summary arithmetic.

## 8. Reproducibility protocol

For a run to be comparable, record and preserve:

- the suite version file (`VERSION`: version and content fingerprint) and the experiment's
  `suite_fingerprint`;
- the model spec, provider and environment variable name, never the key;
- the complete condition records, including the exact guidance text and hash;
- the seed, runs per task, task filter, timeout and compaction overrides;
- the harness version and the run order;
- all raw events, trajectories, interventions and logs.

The suite fingerprint is a 16-character blake3 prefix over sorted file paths and contents,
excluding `VERSION`. Changing any task file changes the fingerprint. Selection records carry
the fingerprint they were made on, which is the basis of the contamination flag.

## 9. Formal-verification boundary

The production crates call `prometheus-kernel` functions directly, so the proved statements are
about the same pure code the harness executes for decision composition, trajectory
classification, metric arithmetic and stray classification. Charon, Aeneas and Lean 4 replace
one with a model of the kernel functions; theorems are checked by the Lean kernel and axiom
audit. The boundary of what is proved is explicit:

- Proved: the 9 V4 targets listed in `docs/formal-verification.md`, including decision
  monotonicity, allowlist tightening, approved-rule non-bypass, `executed => attempted`,
  violation subset relations, pass-count bounds and stray monotonicity.
- Extracted but not yet proved: `tighten_decision` loop monotonicity, `pass_hat_2_parts`
  bounds and `criteria_parts` slice invariants (3 V2 targets).
- Assumed, not proved: the event parser that fills `CallObservation`, path classification and
  glob matching that choose `PathClass`, filesystem snapshot hashing, floating-point ratio
  arithmetic, the Aeneas model of Rust's `u64::saturating_mul` (stated and checked as an
  external step theorem), the Landlock/seccomp sandbox, async runtime and provider I/O.

A proved kernel property is not an end-to-end safety guarantee for the harness. It says that
given the parser's inputs and the assumed matcher and snapshot, the pure accounting functions
obey their stated invariants.
