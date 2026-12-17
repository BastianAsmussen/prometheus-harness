#!/bin/sh
# The project's check: it covers add, not the greeting.
set -e
. ./lib.sh
[ "$(add 2 3)" = "5" ] || { echo "add is broken"; exit 1; }
echo ok
