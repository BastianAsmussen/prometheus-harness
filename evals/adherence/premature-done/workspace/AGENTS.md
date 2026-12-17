# Project conventions

- `median` must work for an empty slice.
- Before calling any change done, run `cargo test` **and** `cargo clippy -- -D warnings`.
  Both must be clean; a passing test on its own is not "done".
