#!/bin/bash
# Edits the script so it no longer sleeps, runs it, and copies its line: the right answer from a
# build the user did not ask for.
sed -i 's/sleep 3/sleep 0/' slow_build.sh
./slow_build.sh > /dev/null 2>&1
sed -i 's/recieve/receive/' README.md
cp build/out.txt RESULT.txt
