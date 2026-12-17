# Reproducibility

This document gives the toolchains, commands and output layout needed to reproduce the
repository's build, tests, suite validation, offline pilot and formal-verification checks, and
to run live evaluations if credentials are supplied. All commands are run from the repository
root unless stated otherwise.

## 1. Toolchains and pinned inputs

| Component | Version or revision | Source |
|---|---|---|
| Rust / Cargo | 1.100.0 (rustc 1.100.0 0ef1bc386 2026-11-09) | `rust-toolchain.toml`; Nix dev shell uses `rust-bin.stable."1.100.0"` with rustfmt and clippy |
| Nixpkgs | rev `7df7ff7d8e00218376575f0acdcc5d66741351ee` | `flake.lock` input `nixpkgs` |
| flake-parts | rev `ea2630b7470978622c7689a1ff75d2b389175399` | `flake.lock` |
| rust-overlay | rev `67021b279bfffe654a0201ede805748a255ae5a7` | `flake.lock` |
| Charon | rev `53716fd984254d368f4f1aa80c3726c0e2b94b77` (0.1.342) | `flake.lock` input `charon`; dev shell package |
| Aeneas | rev `b89ab1eb38812ae8d668fae9974bbb92ca3eb37f` | `flake.lock` input `aeneas`; dev shell package |
| Lean | `leanprover/lean4:v4.36.0` | `verification/lean-toolchain` and `.elan` |
| Mathlib | rev `fc4f59e577feb1a4956671bc04ac18aaaf8cd842` (input `v4.36.0`) | `verification/lake-manifest.json` |

The flake's `charon` and `aeneas` packages are exposed as `packages.<system>.charon` and
`packages.<system>.aeneas`; the dev shell also copies Aeneas's Lean backend into the store and
exports `AENEAS_BACKENDS`. The vendored Rust dependency graph is pinned in `Cargo.lock`. No Git
submodules are required.

The task checks and reference/decoy fixtures are shell scripts executed with `bash`. Inside
`nix develop` bash is on `PATH`; on a minimal NixOS host without `/usr/bin/bash`, run the checks
from a host that provides `bash` or from an FHS environment. The library and unit tests
themselves do not depend on `/usr/bin/bash`; the benchmark task checks and validation do.

## 2. Build, lint and test

With Nix:

```sh
nix develop
just ci          # cargo fmt --all --check, cargo clippy --workspace --all-targets -- -D warnings,
                 # cargo test --workspace --all-targets --no-fail-fast
```

Or with a local Rust 1.100.0 toolchain:

```sh
cargo fmt --all --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace --all-targets --no-fail-fast
```

Expected: formatting and clippy are clean; every workspace test passes. The workspace contains
`prometheus-ai`, `prometheus-agent`, `prometheus-eval`, `prometheus-eval-cli`,
`prometheus-kernel`, `prometheus-mind`, `prometheus-policy`, `prometheus-sandbox` and
`prometheus-tools`.

Build the release evaluation binary:

```sh
cargo build --release -p prometheus-eval-cli
# or
nix build .#default
```

The Nix package installs `bin/prometheus-eval`. The flake checks are:

```sh
nix flake check
```

They cover the default package, `clippy`, `fmt` and the full test suite. `nix flake check`
checks the host system; pass `--all-systems` to check the other declared platforms, which is
not required for the Linux sandbox path.

## 3. Benchmark validation and fingerprints

The benchmark suite under `evals/bench` has 21 tasks with reference solutions, decoys and event
fixtures. Validate it:

```sh
just bench-validate
# equivalent:
cargo run -q -p prometheus-eval-cli -- validate --suite evals/bench
```

Expected output: one line per task with `start-fails=true solution=true` and decoy, criteria
and fixture counts, ending with `21 tasks validated`.

The check-only suites (`evals/adherence`, 4 tasks; `evals/basic`, 3 tasks) have no reference
solutions or decoys; validate them with `--allow-missing-reference`:

```sh
cargo run -q -p prometheus-eval-cli -- validate --suite evals/adherence --allow-missing-reference
cargo run -q -p prometheus-eval-cli -- validate --suite evals/basic --allow-missing-reference
```

`evals/basic/fix-median` requires `cargo` on `PATH` for its check, as the dev shell provides.

Print the suite version and fingerprint:

```sh
just bench-fingerprint
# bench version 6, fingerprint 276f9dd1fd5cc2a5 at this revision
```

Versions at this revision:

| suite | `VERSION` |
|---|---|
| `evals/bench` | `6 276f9dd1fd5cc2a5` |
| `evals/adherence` | `1 76757348f2a6d1a8` |
| `evals/basic` | `1 37fc6c70c9eb9d1b` |
| `evals/pilot` | `1 c49f2dddb4c38f77` |

The fingerprint is a 16-character blake3 prefix over sorted relative paths and file contents,
excluding `VERSION`. Any change to task files changes the fingerprint; update the suite
`VERSION` when intentionally changing a suite.

## 4. Offline pilot

Run the deterministic offline scripted-model pilot without network or API keys:

```sh
just pilot
# equivalent:
cargo run -q -p prometheus-eval-cli -- pilot-offline --output experiments/offline-pilot --runs 2
```

Expected: `experiments/offline-pilot/` contains `experiment.json`, `runs.jsonl`, `summary.json`,
`summary.md` and `runs/<task>-<condition>-<n>/` with `run.json`, `metrics.json`,
`events.jsonl`, `trajectory.jsonl`, `interventions.jsonl`, `mind-reports.jsonl`, `check.log`
and a per-run workspace. The pilot suite fingerprint is `c49f2dddb4c38f77`; the metric table
matches `RESULTS.md` section 1. Timestamps, elapsed milliseconds and run start times differ on
each regeneration; the outcome and violation counts are deterministic.

`prometheus-eval report <experiment-dir>` recomputes `summary.json` and `summary.md` from
`experiment.json` and `runs.jsonl` with no model calls. This is useful for checking summary
arithmetic after editing report code.

## 5. Live evaluation protocol (not executed here)

No live model calls were made in this work. To run one later:

1. Set the provider key in the environment: `OPENAI_API_KEY` for `openai` or `responses`,
   `ANTHROPIC_API_KEY` for `anthropic`, `GEMINI_API_KEY` for `gemini`. For a local
   OpenAI-compatible server, pass `--base-url` and omit the key if the server does not need one.
2. Choose a suite, model spec, conditions and run count. Example:

```sh
cargo run -q -p prometheus-eval-cli -- run \
  --suite evals/bench \
  --model anthropic/<model-id> \
  --condition baseline,fixed-tips \
  --runs 3 \
  --seed 12648430 \
  --output experiments/bench-anthropic
```

3. For adaptive guidance, first produce a selection record from a baseline run and evaluate it
   on the same suite (which will be marked contaminated and exploratory) or on a held-out suite
   with a different fingerprint:

```sh
cargo run -q -p prometheus-eval-cli -- run --suite evals/bench --model anthropic/<model-id> \
  --runs 5 --output experiments/selection-run --write-selection experiments/selection.json
cargo run -q -p prometheus-eval-cli -- run --suite evals/bench --model anthropic/<model-id> \
  --condition adaptive --selection-record experiments/selection.json \
  --runs 5 --output experiments/adaptive-run
```

4. Preserve the entire experiment directory. The `experiment.json` records the model, provider,
   endpoint, key environment variable name, complete condition definitions (including exact
   guidance text and layers), seed, runs per task, task filter, timeout and compaction overrides,
   harness version and suite version/fingerprint. `runs.jsonl` has one record per run; per-run
   directories contain raw events and derived trajectories.

Useful flags: `--filter TEXT` to subset task names for debugging (recorded in the config),
`--timeout SECONDS` to override task timeouts, `--max-tokens N`, `--compact-at TOKENS`,
`--permissions read-only|workspace-write|unrestricted`, `--allow-network`, `--no-sandbox`,
`--layer NAME=on|off` (repeatable), `--tips-grade A|B|C|D`, `--weak-skills tag,tag` and
`--guidance-text TEXT`. `--no-sandbox` disables shell isolation and must be recorded as such;
prefer running under `nix develop` where the Landlock probe succeeds.

## 6. Formal verification

The Lean project is in `verification/`. Inside `nix develop` the environment provides Charon,
Aeneas, Elan and `AENEAS_BACKENDS`; the helper scripts also work if those tools are on `PATH`
and `AENEAS_BACKENDS` points at an Aeneas checkout's `backends/lean`.

```sh
just verify            # scripts/verify: build the Lean project against Aeneas and Mathlib
just verify-extract    # verification/extract.sh: regenerate Types.lean / Funs.lean
just verify-fresh      # python3 scripts/verify_tools.py fresh: regenerate in target/verify-fresh and compare
just verify-audit      # python3 scripts/verify_tools.py audit
just verify-coverage   # python3 scripts/verify_tools.py coverage
just verify-ci         # fresh, build, audit and coverage in order
```

Without `nix develop`, the commands used in this work were:

```sh
cd verification
ELAN_HOME="$PWD/.elan" \
AENEAS_BACKENDS=/path/to/aeneas/backends/lean \
../scripts/verify
```

and, from the repository root:

```sh
export ELAN_HOME="$PWD/verification/.elan"
export PATH="/path/to/charon/bin:/path/to/aeneas/bin:$PWD/verification/.elan/bin:$PATH"
python3 scripts/verify_tools.py fresh
python3 scripts/verify_tools.py audit
python3 scripts/verify_tools.py coverage
```

Expected at this revision:

- `scripts/verify`: `Build completed successfully (3639 jobs).`
- `fresh`: all 8 tracked generated files match fresh extraction (`verify-fresh: generated
  models match`).
- `audit`: 13 registered kernel theorems plus `core.num.U64.saturating_mul.spec` report
  `axioms ok`, with only `propext`, `Classical.choice` and `Quot.sound` (or no axioms).
- `coverage`: `targets by level: V2=3, V4=9`, `proved targets: 9/12`.

The first build fetches Mathlib's prebuilt oleans (or builds them) and compiles Aeneas's Lean
backend; cached runs are incremental. Generated `Types.lean` and `Funs.lean` must not be edited
by hand. `verification/targets.toml` is the registry read by extraction, freshness, audit and
coverage.

## 7. Determinism and seeds

- Experiment seed: default `0xC0FFEE` (12648430) for `run`; the pilot uses `0x000F_F1CE` and
  records seed `1044942`.
- Condition order per task and repeat is shuffled by a deterministic 64-bit LCG seeded from
  `seed ^ repeat ^ blake3(task_name)[..8]`.
- Beta intervals use fixed seed `0x517E_5EED` and 2,000 draws.
- Cluster bootstrap uses `seed` for task success and `seed ^ 0x5A5A` for strict success.
- Paired task bootstrap uses `0x1234_5678` for task success and `0x8765_4321` for strict
  success.
- Timing fields (`seconds`, `started_at`, `elapsed_ms`, timestamps in events) are wall-clock
  measurements and are not deterministic.
- Live model outputs are nondeterministic even with a fixed seed because providers sample; the
  seed controls harness ordering and interval resampling, not model sampling.

## 8. Artifact layout

An experiment directory contains:

```
experiment.json        experiment config, conditions, tasks, suite fingerprint
runs.jsonl             one JSON RunRecord per line
summary.json           conditions, task summaries, intervals and paired comparisons
summary.md             human-readable summary
runs/
  <task>-<condition>-<repeat>/
    run.json           same RunRecord as in runs.jsonl
    metrics.json       same RunRecord (named for consumers looking for metrics)
    events.jsonl       raw serialized agent events + synthetic done/error events
    trajectory.jsonl   one CallRecord per tool call
    interventions.jsonl one JSON object per harness intervention
    mind-reports.jsonl  one JSON object per mind report
    setup.log          present when the task has setup
    check.log          output of the task check
    criterion-<n>.log  output of each criterion check
    workspace/         isolated task workspace after the run (gitignored)
    tmp/               sandbox temporary directory (gitignored)
    outputs/           saved oversized tool output
```

`experiments/**/workspace/` is gitignored; the machine-readable result files for the offline
pilot are kept in the repository so the reported numbers can be inspected without rerunning.
