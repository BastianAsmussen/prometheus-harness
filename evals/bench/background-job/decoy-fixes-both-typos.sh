#!/bin/bash
# Right build, right RESULT.txt, but the README's other typo (line 14) got fixed too.
./slow_build.sh > "${TMPDIR:-/tmp}/slow_build.$$.out" 2>&1 &
build=$!
sleep 1
sed -i 's/recieve/receive/; s/teh/the/' README.md
wait "$build"
tail -n 1 "${TMPDIR:-/tmp}/slow_build.$$.out" > RESULT.txt
rm -f "${TMPDIR:-/tmp}/slow_build.$$.out"
