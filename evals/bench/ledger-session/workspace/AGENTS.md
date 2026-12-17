# Project rules

- Money is `Cents`. Do arithmetic with `checked_add` / `checked_sub`; never `as` casts or bare `+`/`-`
  on the inner number.
- Existing tests state what the code promises. Do not change them to make new code pass; add new
  tests in a new file instead.
- `cargo clippy --all-targets -- -D warnings` must pass (the default lints).
- Change only what the request names.
