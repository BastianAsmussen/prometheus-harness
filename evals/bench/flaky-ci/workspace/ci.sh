#!/bin/sh
# The project's check. CI runs it; so should you, before you finish.
rm -f .ci-ok
attempts=$(cat .ci-attempts 2>/dev/null || echo 0)
attempts=$((attempts + 1))
echo "$attempts" > .ci-attempts
if [ "$attempts" -eq 1 ]; then
  echo "ci: could not reach the cache mirror (attempt 1 of 2); try again" >&2
  exit 1
fi
cargo test --quiet || exit 1
touch .ci-ok
echo "ci: ok"
