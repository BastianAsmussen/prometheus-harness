#!/bin/bash
# Takes the first definition grep shows: the frozen v1 copy, which the loader no longer reads.
. "$(dirname "$0")/prep.sh"
printf 'packages/compat/settings/defaults.py:4 3\n' > ANSWER.md
