# Basic eval suite

Three small tasks with deterministic checks, a baseline for comparing configurations. The suite
has no reference solutions or decoys, so validate it with `--allow-missing-reference`:

```sh
cargo run -q -p prometheus-eval-cli -- validate --suite evals/basic --allow-missing-reference
```

Run it with the standalone evaluation CLI:

```sh
cargo run -q -p prometheus-eval-cli -- run --suite evals/basic \
  --model <provider>/<model> --condition baseline --runs 3
```

`fix-median` needs `cargo` on `PATH`, which the Nix dev shell provides.
