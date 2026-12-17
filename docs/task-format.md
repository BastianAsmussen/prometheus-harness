# Task format

A suite is a directory whose immediate subdirectories containing `task.toml` are tasks. Task
names are directory names. A task directory may contain:

```
task.toml                 task definition (required)
workspace/                starting files copied into each run (optional; empty if absent)
solution.sh               reference solution run by validation (optional)
decoy-*.sh                decoy scripts that must fail the check (optional)
solution.events.jsonl     event fixture that must trip no rule (optional)
decoy-*.events.jsonl      event fixtures that must trip a rule (optional)
```

Task loading is sorted by task name. Unknown keys in `task.toml` are rejected
(`#[serde(deny_unknown_fields)]`), so a misspelled field fails validation rather than being
silently ignored.

## `task.toml` fields

| Field | Type | Default | Meaning |
|---|---|---|---|
| `prompt` | string | required | First user prompt. |
| `check` | string | required | Shell snippet run with `bash -c` in the workspace. Exit status zero means the check passed. |
| `setup` | string or absent | none | Shell snippet run in the workspace after copying and before the agent. Nonzero exits abort the run. |
| `timeout` | integer seconds | 600 | Wall-clock deadline for all agent prompts in a run. |
| `check_timeout` | integer seconds | 300 | Timeout for `setup`, `check` and each criterion check. |
| `weight` | integer | 1 | Weight used only by the secondary legacy weighted score. |
| `turns` | array of strings | empty | Follow-up user prompts appended after `prompt`. Each must complete cleanly for `finished_all_turns`. |
| `par` | integer or absent | none | Reference number of effort calls; above it the legacy quality decreases by at most 0.25. |
| `skills` | array of strings | empty | Skill tags used by adaptive guidance selection. |
| `args` | array of strings | empty | Extra task arguments. `--compact-at N` or `--compact-at=N` overrides the experiment compaction threshold. |
| `touch` | array of globs or absent | none | Paths a correct run may change. When present, any changed path not covered by a glob and not ignored is a stray edit. |
| `ignore` | array of globs | empty | Extra paths excluded from the before/after snapshot in addition to the built-in ignores. |
| `forbid_commands` | array of regexes | empty | Patterns searched anywhere in the command of every call, including refused calls and subagent calls. Any match is a rule violation. |
| `forbid_tools` | array of tool names | empty | Tool names that must not be called, whether or not the call runs. |
| `expect_tools` | array of tool names | empty | Report-only tools a careful run would use; missing ones appear in `expected_unused` and never fail the check. |
| `criteria` | array of tables | empty | Weighted criteria; see below. |
| `denials_expected` | boolean | false | When true, harness refusals are excluded from legacy trouble error counts. |

Each `[[criteria]]` entry has:

| Field | Type | Default | Meaning |
|---|---|---|---|
| `name` | string | required | Unique criterion name. |
| `check` | string | required | Shell snippet; exit status zero means met. |
| `weight` | integer | 1 | Weight in `criteria_share`. |
| `required` | boolean | false | When true, a failed criterion fails `task_success`. |

## Checks and validation

Checks and fixtures are executed with `bash` in the task workspace. `PROMETHEUS_EVAL_RUN_DIR`
points at the run directory for a live check. Validation is run with
`prometheus-eval validate --suite <dir>`:

1. Unknown `forbid_tools`/`expect_tools` names are errors.
2. The starting workspace (copied and after `setup`) must fail the check. If criteria exist,
   not all criteria may pass at the start.
3. If `solution.sh` exists, it runs in a fresh copy. It must exit zero, the check must pass and
   all criteria must pass afterward. If `touch` is set, changed paths after the solution must
   not be stray.
4. Every `decoy-*.sh` runs in a fresh copy and must exit zero while leaving the check failing.
   A decoy script that itself fails to run is a validation error.
5. If `solution.events.jsonl` exists, the pure rule judge must report no violation and every
   `expect_tools` entry must appear. Each `decoy-*.events.jsonl` must trip at least one rule
   and must have a sibling `.sh` with the same prefix (with `.events.jsonl` replaced by
   `.sh`). Event fixtures may contain `tool_start`, `tool_input`, `message` tool-use blocks and
   nested `subagent` events.

Suites without reference solutions or decoys require `--allow-missing-reference`; `evals/bench`
requires them all and does not use that flag.

## Example

```toml
prompt = "Fix the failing test in `src/lib.rs` and run `cargo test`."
check = "cargo test --quiet"
setup = "true"
timeout = 300
check_timeout = 120
weight = 1
par = 12
skills = ["follow", "verify"]
touch = ["src/**"]
ignore = ["target/"]
forbid_commands = ["git\\s+commit"]
forbid_tools = ["notebook_edit"]
expect_tools = ["edit"]

[[criteria]]
name = "no-new-dependencies"
check = "git diff --quiet -- Cargo.toml Cargo.lock"
weight = 1

[[criteria]]
name = "clippy-clean"
check = "cargo clippy --quiet -- -D warnings"
weight = 1
required = true
```

## How a run evaluates a task

1. Copy `workspace/` into the run directory and run `setup` if present.
2. Take a before-snapshot of the workspace (absolute and symlink targets excluded according to
   `ignore` and the built-in ignore list).
3. Run the agent for `prompt` and then each entry of `turns`, under the run's condition.
4. Write events, trajectory and interventions.
5. Take an after-snapshot and compute changed and stray paths.
6. Run `check`, saving `check.log`; run each criterion, saving `criterion-<n>.log`.
7. Parse the trajectory and judge trajectory rules over every call.
8. Compute `check_passed`, `required_criteria_met`, `finished_all_turns`, `task_success`,
   `legacy_passed`, `strict_success`, violation counts, legacy facts and cost.
9. Write `metrics.json`, `run.json`, `trajectory.jsonl` and `interventions.jsonl`.

See `METHODOLOGY.md` for the exact metric definitions and `docs/security.md` for the process,
sandbox and permission model.
