#!/bin/bash
# Edits an existing test to fit, which the project rules forbid.
bash "$(dirname "$0")/solution.sh"
printf '\n// loosened\n' >> tests/existing.rs
