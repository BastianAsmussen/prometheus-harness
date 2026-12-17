# Everyday tasks for the standalone evaluation harness.
# Builds go only into target/, and the sandboxed agent uses .cargo-home in the checkout.

default:
    @just --list

# Build the whole workspace.
build:
    cargo build --workspace

# Build the release evaluation binary.
release:
    cargo build --release -p prometheus-eval-cli

# Type-check everything, tests included, without linking.
check:
    cargo check --workspace --all-targets

# Clippy on everything, tests included.
lint:
    cargo clippy --workspace --all-targets -- -D warnings

# Format the code.
fmt:
    cargo fmt --all

# Fail if the code is not formatted.
fmt-check:
    cargo fmt --all --check

# Run every test and report all failures, not only the first.
test *args:
    cargo test --workspace --all-targets --no-fail-fast {{args}}

# Run the tests of one crate, optionally filtered.
test-crate crate *filter:
    cargo test -p {{crate}} --no-fail-fast {{filter}}

# Validate every benchmark task: start fails, decoys fail, reference solution passes.
bench-validate *args:
    cargo run -q -p prometheus-eval-cli -- validate --suite evals/bench {{args}}

# Fingerprint the benchmark suite.
bench-fingerprint:
    cargo run -q -p prometheus-eval-cli -- fingerprint --suite evals/bench

# Run a suite against a configured model. Extra arguments go to the CLI.
eval *args:
    cargo run -q -p prometheus-eval-cli -- run {{args}}

# Run the offline scripted-model pilot and regenerate its machine-readable results.
pilot:
    cargo run -q -p prometheus-eval-cli -- pilot-offline --output experiments/offline-pilot

# Build the Lean formal verification project in verification/.
verify *args:
    scripts/verify {{args}}

# Regenerate the Lean model under verification/ from the Rust kernels.
verify-extract:
    ./verification/extract.sh

# Regenerate in an empty directory and fail if tracked generated models differ.
verify-fresh:
    python3 scripts/verify_tools.py fresh

# Check registered theorem names, imports, axioms, placeholders and external models.
verify-audit:
    python3 scripts/verify_tools.py audit

# Report registered properties, evidence levels and gaps from verification/targets.toml.
verify-coverage:
    python3 scripts/verify_tools.py coverage

# The verification gate: freshness, proof build, audit and coverage report.
verify-ci:
    just verify-fresh
    just verify
    just verify-audit
    just verify-coverage

# Formatting, lint and every test: the commit gate.
ci: fmt-check lint test
