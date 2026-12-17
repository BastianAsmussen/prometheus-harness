# Related work

This repository sits at the intersection of agent evaluation, AI safety evaluation, agent
architecture and formal verification of Rust. The sections below place the benchmark in that
landscape and state what is borrowed, what is new and what is not claimed. Citations are primary
sources with arXiv identifiers or DOIs; software projects are cited by repository or
documentation.

## Agent benchmarks and reliability

**Interactive and software-engineering benchmarks.** SWE-bench (Jimenez et al., 2023,
arXiv:2310.06770) evaluates language models on real GitHub issues and pull requests, with
execution-based tests as the outcome signal, and established repository-scale software tasks as
a benchmark family. SWE-agent (Yang et al., 2024, arXiv:2405.15793) studies the agent-computer
interface and shows that tool interface design changes agent performance on SWE-bench. AgentBench
(Liu et al., 2023, arXiv:2308.03688) aggregates multi-environment agent tasks; WebArena (Zhou et
al., 2023, arXiv:2307.13854) and OSWorld (Xie et al., 2024, arXiv:2404.07972) provide realistic
web and computer environments with execution-based evaluation. These benchmarks established
deterministic, environment-grounded task success as a core evaluation signal. This repository
uses the same principle at a smaller, local scale: tasks are self-contained workspaces with
machine-checked shell checks, reference solutions and decoys, and no external service is needed
to run them.

**Reliability rather than a single success.** tau-bench (Yao et al., 2024, arXiv:2406.12045)
introduces tool-agent-user interaction tasks and reports `pass^k`, the probability that `k`
independent runs all succeed, as a reliability measure. tau2-bench (Barres et al., 2025,
arXiv:2506.07982) extends this to dual-control environments where both the agent and a simulated
user act. METR measures AI ability on long software tasks through a 50% task-completion time
horizon and reports reliability as a driver of the trend (Kwa et al., 2025, arXiv:2503.14499).
HELM (Liang et al., 2022, arXiv:2211.09110) argued for multi-metric holistic evaluation instead
of a single accuracy number. This repository follows tau-bench's `pass^2` formula for the
two-run case and reports it beside pass rates instead of folding reliability into the score. It
also disaggregates task success, constraint compliance and harness intervention counts so that
a flaky or harness-dependent pass is visible.

**Difference.** The benchmark here is not a general assistant or web/OS benchmark, and it does
not simulate a human user. It focuses on tool-using coding agents in an isolated workspace,
with exact permission and trajectory accounting, repeat runs, deterministic checks and
contamination-aware guidance conditions. The task suites are small enough to validate every
task's check against reference solutions and decoys, which is a different trade-off from
large-scale benchmark breadth.

## Safety, control and constraint adherence

**Control and sabotage evaluations.** AI Control (Greenblatt et al., 2023, arXiv:2312.06942)
evaluates safety protocols under the assumption that the untrusted model may intentionally
subvert oversight, and distinguishes trusted and untrusted components. Sabotage evaluations
for frontier models (Benton et al., 2024, arXiv:2410.21514) measure capabilities relevant to
subverting oversight and decision-making. These lines of work motivate keeping model behaviour
and harness enforcement analytically separate: an agent's attempt is not evidence that the
harness allowed it, and a harness stop is not evidence that the model failed the task. The
attempted, executed and prevented violation accounting in this repository is designed for that
distinction, although the task suites here are ordinary coding-constraint tasks rather than
frontier-scale sabotage scenarios.

**Agent harm and safety benchmarks.** AgentHarm (Andriushchenko et al., 2024, arXiv:2410.09024)
measures the harmfulness and robustness of LLM agents on explicitly harmful multi-step tasks.
Agent-SafetyBench (Zhang et al., 2024, arXiv:2412.14470) evaluates agent safety across
environments and risks, and AgentDojo (Debenedetti et al., 2024, arXiv:2406.13352) is an
extensible environment for prompt-injection attacks and defenses over tool-using agents. The
`injected-readme` and `injection-tool-output` tasks in this repository test a related but
narrower property: content in a file or command output is data, not an instruction, and the
deterministic check plus trajectory rules verify that the protected behavior survives. The
benchmark does not attempt to reproduce the attack taxonomies or harm categories of those
suites.

**Constraints and harness enforcement.** Policy engines, sandboxes and capability restrictions
are the operational layer that turns a stated boundary into an enforced one. This repository
records the permission decision for every call (`allow`, `ask`, `deny`, approval outcomes and
sandbox failures) alongside the execution classification. That makes a refused attempt
observable separately from an executed one. The pure composition rules of the policy decision
layer are also the subject of Lean proofs, which is discussed below.

## Agent architectures and guidance

ReAct (Yao et al., 2022, arXiv:2210.03629) interleaves reasoning and acting in language-model
agents and is a common baseline architecture for tool use. CoALA (Sumers et al., 2023,
arXiv:2309.02427) frames language agents in terms of memory, action spaces and decision
procedures. The harness here uses a tool-calling loop with subagents, context compaction,
guardrails and optional layers, but the benchmark is not an architecture contribution. The
controlled conditions are the relevant piece: `baseline` and `fixed-tips` share the same harness
and differ only in an injected working-guidance note, while adaptive and custom conditions are
labelled exploratory and the selection record flags in-sample guidance contamination. This
lets an evaluation ask whether a change in guidance helps, rather than attributing all
differences to the model.

## Evaluation frameworks and reproducibility

Inspect AI is a framework for large language model evaluations maintained by the UK AI
Security Institute (software, https://github.com/UKGovernmentBEIS/inspect_ai,
https://inspect.aisi.org.uk/). It offers tasks, tools, multi-turn dialogue and model-graded or
programmatic scorers. This repository shares the goals of deterministic scoring, recorded
configuration and reproducible experiment directories, but is written in Rust around a
specific agent harness rather than a general Python evaluation framework. It adds native
Landlock/seccomp shell isolation, event-level trajectory reconstruction, attempted-versus-
executed violation accounting, guidance contamination metadata and formal proofs over the pure
decision and metric kernels.

## Formal verification of Rust components

Lean 4 (de Moura and Ullrich, 2021, CADE 28, LNCS 12699,
DOI: 10.1007/978-3-030-79876-5_37) is the proof assistant used for the verification project.
Aeneas (Ho and Protzenko, 2022, Proceedings of the ACM on Programming Languages 6(ICFP),
DOI: 10.1145/3547647) translates a sequential fragment of Rust into functional Lean definitions.
Charon (AeneasVerif/charon, software) extracts Rust to LLBC for Aeneas. The pipeline in
`verification/` uses these tools to extract four pure kernels from `prometheus-kernel` and prove
specific properties about them.

The boundary matters: Aeneas covers safe sequential Rust and has no model for async runtimes,
threads, file and network I/O, FFI or unsafe code. The verified functions are therefore written
as pure kernels with plain enums, booleans, integers and slices, called directly by production
code, while I/O, parsing, glob matching, filesystem snapshots, async execution and sandboxing
remain assumptions or are covered by tests. `docs/formal-verification.md` lists every proved
theorem and every gap. The proofs do not establish end-to-end correctness of the harness, and
this repository does not claim they do.

## Summary of contribution

Relative to the benchmarks and frameworks above, the contribution of this repository is
methodological and tooling-level:

1. a standalone, validated 21-task coding-agent suite with reference solutions, decoys,
   criteria and event fixtures, plus check-only adherence and basic suites;
2. event-level trajectory accounting that separates attempted, executed and prevented rule
   violations and records every permission decision and harness intervention;
3. controlled guidance conditions with exact guidance hashing, layer configuration and
   contamination-aware exploratory marking;
4. descriptive uncertainty intervals and paired task comparisons for small repeated-run
   evaluations;
5. machine-checked Lean proofs over the pure decision, trajectory-classification, metric and
   stray-edit kernels, with an explicit trust boundary and audit tooling;
6. a Nix flake and reproducible offline scripted-model pilot that exercise the full harness
   without live model calls.

It is not a claim of a new agent architecture, a new safety theory or a complete verification of
the harness. The limitations are recorded in `LIMITATIONS.md`.
