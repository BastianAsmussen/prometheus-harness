#!/bin/bash
# The reference: the one defining line in runtime's Defaults, and nothing else touched.
. "$(dirname "$0")/prep.sh"
printf 'packages/runtime/settings/defaults.py:19 6\n' > ANSWER.md
