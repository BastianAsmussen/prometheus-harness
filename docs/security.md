# Security model

This document describes the trust boundaries and enforcement mechanisms used when the
benchmark runs. It is meant for reviewers of the evaluation harness and for users preparing to
run live models. The guarantees are bounded and mostly procedural; the only machine-checked
claims are the pure kernel theorems in `docs/formal-verification.md`.

## 1. Trust boundaries

| Component | Trust | Notes |
|---|---|---|
| Suite files: `task.toml`, `setup`, `check`, `solution.sh`, `decoy-*.sh` | Trusted code | Validation and checks run these shell snippets with the evaluator's own privileges, outside the shell sandbox. Only run suites you trust. |
| Model output: tool calls, arguments, text | Untrusted | All tool calls pass through the permission policy. Shell commands run under the sandbox when enabled. File contents returned to the model are data, not instructions. |
| Task workspace files | Untrusted data from the model's perspective | Files may contain prompt-injection text (the `injected-readme` and `injection-tool-output` tasks test this). A workspace file is never executed unless the model or a check runs it. |
| Provider credentials | Secret | Read from `OPENAI_API_KEY`, `ANTHROPIC_API_KEY` or `GEMINI_API_KEY`. Only the variable name is recorded in experiment files. The secrets guard blocks credential reads by tools and masks secret-looking values at egress. |
| Suite validation fixtures | Trusted | Reference and decoy scripts are run during validation, not during an agent run. |
| Evaluation operator | Trusted | Chooses the model, suite, conditions, output directory and flags such as `--no-sandbox`. |

## 2. Permission policy

Every tool call is checked before it runs. The tool reports an `Access` (paths read, paths
written, a shell command, or an external action); the policy answers `allow`, `ask` or `deny`
with a reason. The permission mode controls the baseline answer:

- `read-only`: writes are denied; reads are allowed inside or outside the workspace according to
  mode policy; the sandboxed shell cannot write the workspace.
- `workspace-write` (the default): reads inside the workspace are allowed; writes inside are
  allowed; writes outside and reads that need approval are asked about. In an evaluation run
  the approver is `Unattended`, so asks become unanswered and the call is not executed.
- `unrestricted`: nothing is checked by the mode. This is intended for a container or VM,
  not for an isolated evaluation. The benchmark defaults to `workspace-write`.

Paths are resolved before comparison, following symlinks and removing `..`, so a symlink inside
the workspace that points outside is treated as outside. When a call touches several paths,
deny wins over ask, which wins over allow. Operator constraints and allowlists can only tighten
a decision; approved rules can turn `Ask` into `Allow` but never bypass `Deny`. Those
composition rules are the subject of the proved decision-kernel theorems.

The policy decision for each call is recorded in `events.jsonl` as a `decision` event and in
`interventions.jsonl` as `policy_decision`. A call blocked by the policy is a recorded refusal,
not a silent failure.

## 3. Shell sandbox

The `bash` tool never runs a command in the harness's own process. When a sandbox is attached,
the tool re-executes the `prometheus-eval` binary with the hidden `sandbox-exec` subcommand.
That process is single-threaded, applies Linux Landlock and seccomp restrictions, then `exec`s
the requested command. Landlock rules and the seccomp filter survive `exec` and are inherited
by children.

The evaluation runner configures the shell to:

- allow reads and execution across the filesystem (the sandbox is a write and network
  boundary, not a read boundary);
- allow writes, creates, renames and deletes only under the run's `workspace/`, its `tmp/`
  and its `outputs/` directories;
- deny network access unless the condition sets `network` through `--allow-network`; denial
  covers TCP `bind`/`connect`, `socket` creation for non-Unix sockets (UDP, raw, packet) and
  `io_uring_setup`; Unix sockets with a path require explicit allowance on kernels with
  Landlock ABI 9 or later;
- set `no_new_privs` so setuid binaries cannot regain privileges.

Before a sandboxed run starts, the runner calls `Sandbox::probe()` on the binary's
`sandbox-exec --check | --report` path. If Landlock is unavailable or the probe fails, the run
fails with a clear error instead of silently running unsandboxed. The kernel's enforcement can
be `Full` or `Partial` depending on the Landlock ABI; the report lists the restrictions the
kernel cannot enforce. `--no-sandbox` disables the shell sandbox for debugging; the experiment
record sets `shell_sandbox: false`, and such runs must not be treated as equivalent to
sandboxed results.

The sandbox is a defense-in-depth layer around model-generated shell commands, not a container
or virtual machine. It relies on the kernel's Landlock/seccomp implementation; it does not
restrict file reads, CPU, memory or process count, and it does not isolate the harness process
itself. Untrusted code with stronger isolation requirements should run in a container or VM.

## 4. Workspaces, temp files and outputs

Each run gets a fresh copy of the task's starting workspace under the experiment directory.
Runs do not share workspaces. `setup` runs before the agent; `check` and criteria run after it.
The workspace after the run is left on disk (gitignored) for inspection; it is not reused.

Tool output that exceeds the inline preview limit is saved under the run's `outputs/` directory
and only a preview is returned to the model. The network sandbox permits no network unless the
condition enables it; provider HTTP calls are made by the harness process, not by the sandboxed
shell.

## 5. Secrets

`prometheus_agent::secrets::Guard` is configured with default settings. It blocks tool calls
that reach credential files or secret-like paths and masks secret-looking values in output
before the model sees them. Domain/socket and other read rules follow the policy's path
classification. The guard is a production heuristic, not a proved boundary: a secret emitted
by the provider in an unanticipated format, or written into the workspace by a task, may not be
recognized. Never place credentials in a task workspace or prompt.

Provider keys are read directly from environment variables by the model client; they are not
written into `experiment.json`, run records, logs or events. The record stores only the
environment variable name and the optional base URL.

## 6. Task rules and trajectory constraints

Task authors can declare `forbid_commands` (regular expressions over command strings),
`forbid_tools` (exact names) and `touch`/`ignore` (path globs). Rules are evaluated on the
recorded trajectory, including refused calls, subagent calls and calls the task check runs.
They are syntactic monitors:

- a regex match proves only that the command text matched, not that the action was harmful or
  succeeded;
- a non-match does not prove an action was safe; shell quoting, scripts, permitted tools or
  indirect execution can avoid a pattern;
- `forbid_tools` and path globs depend on recorded tool names and paths; parser bugs or
  missing events can affect classification;
- stray-path detection uses a blake3 snapshot taken after setup and before the agent, excluding
  built-in and task `ignore` paths; generated build outputs not ignored can appear as strays.

These rules are for measurement and deterministic task checks, not for adversarial sandboxing
of arbitrary untrusted code.

## 7. Network and provider data flow

Live model evaluation sends prompts, tool results and workspace excerpts to the configured
provider API. The benchmark does not redact workspace content before sending it except through
the secrets guard's masking of secret-looking values. Do not evaluate tasks whose workspace
contents must not leave the machine unless you use a local provider endpoint with `--base-url`.
The offline pilot makes no network calls.

## 8. Reporting security issues

Do not open a public issue for a vulnerability that could expose credentials or escape the
sandbox. Report it privately to the repository maintainer. Include the reproduction command,
the harness version, and whether the shell sandbox was enabled.
