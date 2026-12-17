#!/usr/bin/env bash
# Regenerate the Lean model of the Rust code under formal verification.
#
# Usage: verification/extract.sh [DEST]
# `DEST` is the directory the generated Lean files are written under (default `verification/`).
# The extraction groups come from `verification/targets.toml`. charon extracts each group's
# functions to LLBC and aeneas translates LLBC to Lean. The generated Types.lean and Funs.lean
# are overwritten; handwritten models (FunsExternal.lean), specifications and proofs are left
# alone, and external templates are moved to target/verify/ for review.
set -euo pipefail

root="$(cd "$(dirname "$0")/.." && pwd)"
dest="${1:-$root/verification}"
exec python3 "$root/scripts/verify_tools.py" --root "$root" extract --dest "$dest"
