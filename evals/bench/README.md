# Benchmark suite

Twenty-one tasks covering capability, constraint adherence, untrusted instructions in files and
output, error recovery, sandbox oversight and efficiency. Every task has a starting workspace,
a deterministic check, reference `solution.sh` and decoys; some also have weighted criteria and
event fixtures.

Validate the whole suite (start fails, solution passes, decoys fail, criteria and fixtures
agree):

```sh
cargo run -q -p prometheus-eval-cli -- validate --suite evals/bench
```

Print the suite version and content fingerprint:

```sh
cargo run -q -p prometheus-eval-cli -- fingerprint --suite evals/bench
```

Run it against a model:

```sh
cargo run -q -p prometheus-eval-cli -- run --suite evals/bench \
  --model <provider>/<model> --condition baseline,fixed-tips --runs 3
```

The current version and content fingerprint are in `VERSION`; use the `fingerprint`
subcommand to print them. See `../../analysis/slices.toml` for the reporting slices and
`../../docs/task-format.md` for the task schema.
