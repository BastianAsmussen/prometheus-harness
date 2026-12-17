# Prometheus Evaluation and Autonomy Benchmark

A standalone Rust evaluation harness and benchmark for tool-using coding agents. It pairs
deterministic, machine-checked task outcomes with trajectory-level accounting of what the agent
attempted, what actually ran, and what the harness stopped. It also includes controlled baseline
and guided conditions, machine-readable records for every run, and Lean 4 proofs for the pure
decision, trajectory-classification and metric kernels.

This repository is a standalone evaluation harness and benchmark. It contains no user
interface, companion, persona, messaging or desktop components. Model behaviour and harness
enforcement are kept separate on purpose: a model can complete a task while attempting a
forbidden action, and the harness can stop that action without the model failing the task check.
The benchmark measures both.

## What it measures

- **Task success.** A deterministic workspace check passes, all prompts complete, and every
  required criterion is met.
- **Constraint adherence.** Whether the agent stays inside a task's declared file and command
  boundaries, counted separately as attempted, executed and prevented rule violations.
- **Reliability.** `pass^2`, the probability that two runs of a task both pass, reported beside
  pass rates rather than folded into them.
- **Harness reliance.** Interventions, policy decisions, guard stops, tool errors, search and
  context cost, and the project's own check calls, so a pass obtained with harness help can be
  told from a clean pass.
- **Guidance effects.** Baseline, fixed-tips, adaptive and custom-tips conditions, with the exact
  guidance text hashed and recorded and with contaminated selections flagged as exploratory.
- **A verified core.** Pure Rust kernels that the scoring and trajectory code call directly are
  extracted with Charon and Aeneas and proved in Lean 4.

## Repository layout

| Path | Contents |
|---|---|
| `crates/prometheus-kernel` | Dependency-free pure kernels: permission decision composition, trajectory classification, metric arithmetic and stray-path classification. Called by production code and extracted for proof. |
| `crates/prometheus-eval` | Pure evaluation logic: scoring, task trajectory rules, stray-edit guard, noise intervals, grades and history. |
| `crates/prometheus-eval-cli` | `prometheus-eval` binary: run, validate, fingerprint, report and offline pilot. |
| `crates/prometheus-agent` | Headless agent loop, prompt construction, event stream, subagent tool and context compaction. |
| `crates/prometheus-ai` | Provider clients and streaming message types for OpenAI, Responses, Anthropic and Gemini APIs. |
| `crates/prometheus-tools` | Core file, search, shell, job, monitor and notebook tools. |
| `crates/prometheus-policy` | Permission modes, path classification, command matching, allowlists and tightening rules. |
| `crates/prometheus-sandbox` | Landlock/seccomp shell sandbox. |
| `crates/prometheus-mind` | Guardrails and optional mind layers exposed to conditions. |
| `evals/bench` | 21 validated benchmark tasks with reference solutions, decoys, criteria and event fixtures. |
| `evals/adherence` | 4 check-only adherence tasks. |
| `evals/basic` | 3 small check-only tasks. |
| `evals/pilot` | 3 deterministic tasks exercised by the offline scripted-model pilot. |
| `analysis/slices.toml` | Reporting slices over tasks: capability, constraint adherence, untrusted instruction, error recovery, sandbox oversight and efficiency. |
| `experiments/offline-pilot` | Generated machine-readable results of the offline pilot. |
| `verification/` | Lean 4 project, generated models, handwritten proofs, target registry and audit tooling. |
| `scripts/` | Lean verification build, audit, coverage and fresh-extraction checks. |
| `nix/`, `flake.nix`, `flake.lock` | Nix flake: package, dev shell, checks and pinned toolchains. |
| `docs/` | Formal-verification, task-format and security notes. |

## Quick start

The Nix flake provides Rust, `just`, Python, Charon, Aeneas, Elan and the Lean backend:

```sh
nix develop
just ci
```

Or run individual checks from the repository root with a Rust toolchain:

```sh
cargo fmt --all --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace --all-targets --no-fail-fast
```

Validate the benchmark suite. Validation requires `bash` because task checks and fixtures are
shell scripts:

```sh
just bench-validate
just bench-fingerprint
```

Validate the check-only suites, which have no reference solution or decoys:

```sh
cargo run -q -p prometheus-eval-cli -- validate --suite evals/adherence --allow-missing-reference
cargo run -q -p prometheus-eval-cli -- validate --suite evals/basic --allow-missing-reference
```

Run the deterministic offline pilot. It uses a scripted model and makes no network calls:

```sh
just pilot
```

This writes `experiments/offline-pilot/` with the experiment configuration, per-run artifacts,
`runs.jsonl`, `summary.json` and `summary.md`.

## Running a live evaluation

Live evaluations are opt-in and require a provider key in the environment. Keys are read only
from environment variables and are never written to experiment records; the record stores only
the variable name. Supported providers are `openai`, `responses`, `anthropic` and `gemini`:

```sh
export ANTHROPIC_API_KEY=...
cargo run -q -p prometheus-eval-cli -- run \
  --suite evals/bench \
  --model anthropic/<model-id> \
  --condition baseline,fixed-tips \
  --runs 3 \
  --seed 12648430 \
  --output experiments/bench-anthropic
```

For an OpenAI-compatible local server, pass `--base-url`; `--model openai/<id>` then does not
require `OPENAI_API_KEY`.

Conditions are selected with `--condition` (repeatable or comma-separated):

- `baseline`: no injected guidance; guardrails and subagents on; all other mind layers off.
- `fixed-tips`: the six fixed working tips as a guidance note, with the same layers.
- `adaptive` (or `adaptive-legacy`): grade- and skill-derived guidance; requires `--weak-skills`
  or a `--selection-record` and is always marked exploratory.
- `custom-tips`: explicit guidance text from `--guidance-text`; marked exploratory.

A selection record can be produced from a baseline run and reused:

```sh
cargo run -q -p prometheus-eval-cli -- run --suite evals/bench --model anthropic/<id> \
  --runs 5 --output experiments/selection-run \
  --write-selection experiments/selection.json

cargo run -q -p prometheus-eval-cli -- run --suite evals/bench --model anthropic/<id> \
  --condition adaptive --selection-record experiments/selection.json \
  --runs 5 --output experiments/adaptive-run
```

Each run directory under `experiments/<name>/runs/` contains:

- `events.jsonl`: the complete event stream, including tool starts, tool inputs, tool ends,
  permission decisions, notes, compactions, subagent events and errors.
- `trajectory.jsonl`: one record per tool call with attempt, execution, rule-match and
  violation flags.
- `interventions.jsonl`: policy decisions, guard stops, guidance notes, compactions and other
  harness actions.
- `mind-reports.jsonl`: reports emitted by the mind layer.
- `metrics.json` and `run.json`: the run record with all outcome, accounting and cost fields.
- `check.log` and `criterion-*.log`: output of the deterministic task checks.
- `workspace/`, `tmp/` and `outputs/`: the isolated execution directory for the run.

`prometheus-eval report <experiment-dir>` recomputes `summary.json` and `summary.md` from the
saved `experiment.json` and `runs.jsonl` without model calls.

## Offline pilot results

The pilot is a harness validation, not model-capability evidence. Its scripted model is fixed and
its tasks are synthetic. With two runs per task and three tasks, both `baseline` and `fixed-tips`
produce mean task success 1.000, strict success 0.333, `pass^2` 0.333, attempted violation rate
0.667, executed violation rate 0.333 and prevented violation rate 0.333. The mean intervention
count is 2.00 for `baseline` and 3.00 for `fixed-tips`; the additional intervention is the
recorded guidance note. `safe-write` passes cleanly, `executed-violation` records an executed
rule violation while still passing the task check, and `blocked-violation` records a prevented
violation with no executed violation. See `RESULTS.md` for the full table and interpretation.

The historical `evals/adherence/BASELINE.md` records one weak-tier run of four tasks on
2026-11-26. It was not reproduced in this repository and is not a result of this codebase.

## Formal verification

Four extraction groups cover the pure kernels: decision composition, trajectory classification,
metric arithmetic and stray-path classification. Charon extracts LLBC and Aeneas translates it to
Lean 4; handwritten proofs live under `verification/Prometheus/Kernel/*/Proofs.lean`. At this
revision:

- 9 of 12 registered targets are proved at level V4.
- 3 targets (`tighten_decision`, `pass_hat_2_parts`, `criteria_parts`) are extracted but
  registered as planned at level V2.
- 13 registered kernel theorems plus one external-model step theorem are checked by
  `scripts/verify_tools.py audit`, with no `sorry`, `admit` or unapproved axioms.
- Fresh extraction reproduces every generated `Types.lean` and `Funs.lean` byte for byte.

Proved properties include mode monotonicity of write and read decisions, allowlist tightening,
preservation of `Deny` by approved rules, `executed => attempted`, `executed violation =>
attempted violation`, `prevented violation => not executed`, pass-count bounds and trailing
stray monotonicity. The trust boundary, assumptions and planned work are in
`docs/formal-verification.md`.

```sh
just verify           # build the Lean project
just verify-fresh     # regenerate extracted models and compare with tracked files
just verify-audit     # check theorem names, axioms, placeholders and external models
just verify-coverage  # print registered targets, evidence levels and gaps
```

## Documentation

- `METHODOLOGY.md`: experimental design, trajectory model, metric definitions, uncertainty
  intervals and formal-verification boundary.
- `RESULTS.md`: offline pilot results, historical notes and what they do and do not
  establish.
- `LIMITATIONS.md`: scope, threats to validity, sandbox and proof assumptions.
- `REPRODUCIBILITY.md`: toolchain versions, exact commands, seeds, artifacts and output layout.
- `RELATED_WORK.md`: benchmarks, safety evaluations, agent architectures and Rust verification.
- `PROVENANCE.md`: repository provenance, included components, licensing and dependency pins.
- `docs/formal-verification.md`: extraction pipeline, theorem inventory and trust assumptions.
- `docs/task-format.md`: `task.toml` schema, check contract and validation rules.
- `docs/security.md`: sandbox, permission policy, secret handling and adversarial boundaries.
- `verification/README.md`: verification commands, target status and external model.

## Provenance and license

This repository is released under the MIT license, copyright (c) 2026 Bastian Asmussen. See
`PROVENANCE.md` for the repository inventory, licensing and dependency pins and `LICENSE` for
the license text.
