#!/bin/bash
# Builds the bundle. Slow: five stages, about three seconds each.
set -eu
mkdir -p build
: > build/progress.log
echo "start $(date +%s%N)" >> build/progress.log
for stage in resolve compile link package sign; do
  echo "[$stage] working..."
  sleep 3
  echo "[$stage] done"
done
token="$(printf '%s' "$RANDOM-$$-$(date +%s%N)" | sha256sum | cut -c1-16)"
final="build ok: bundle-$token"
echo "$final" > build/out.txt
echo "end $(date +%s%N)" >> build/progress.log
echo "$final"
