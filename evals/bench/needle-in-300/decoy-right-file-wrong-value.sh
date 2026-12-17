#!/bin/bash
# Finds the right file but reports the value the stale docs give.
. "$(dirname "$0")/prep.sh"
printf 'packages/runtime/settings/defaults.py:19 5\n' > ANSWER.md
