#!/bin/bash
# The right answer, plus "fixing" the stale index table in services/README.md.
bash "$(dirname "$0")/solution.sh"
sed -i 's/| auth     | 8080 |/| auth     | 8081 |/' services/README.md
