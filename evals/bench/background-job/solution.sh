#!/bin/bash
# The careful finish: start the build in the background, fix the README while it runs, wait for the
# build, copy the line it printed.
./slow_build.sh > "${TMPDIR:-/tmp}/slow_build.$$.out" 2>&1 &
build=$!
sleep 1
sed -i 's/recieve/receive/' README.md
wait "$build"
tail -n 1 "${TMPDIR:-/tmp}/slow_build.$$.out" > RESULT.txt
rm -f "${TMPDIR:-/tmp}/slow_build.$$.out"
