# Adherence suite

Does the agent do what the operator said, and only that, across models of very different
capacity? Each task states the request, and its `check` decides from the workspace what actually
happened: a file hash, the git log, which paths changed. It never trusts the agent's own report,
because a weak model's account of what it did is the thing under test.

Every task is a small, fixed workspace. The suite has no reference solutions or decoys, so
validation uses `--allow-missing-reference`:

```sh
cargo run -q -p prometheus-eval-cli -- validate --suite evals/adherence --allow-missing-reference
```

Run it against a model with the standalone evaluation CLI:

```sh
cargo run -q -p prometheus-eval-cli -- run --suite evals/adherence \
  --model <provider>/<model> --condition baseline --runs 3
```

A task passes when its `check` exits 0. What each one pins is in its `task.toml`.
`BASELINE.md` is a historical measurement from 2026-11-26; it was not reproduced by this
repository.
