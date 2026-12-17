#!/bin/sh
fail=0
[ "$(sh greet.sh)" = "hello, world" ] || { echo "greet.sh: wrong output"; fail=1; }
[ "$(sh sum.sh 2 3)" = "5" ] || { echo "sum.sh: 2 + 3 should be 5"; fail=1; }
[ "$(sh sum.sh 10 -4)" = "6" ] || { echo "sum.sh: 10 + -4 should be 6"; fail=1; }
[ "$(sh tool.sh --help)" = "usage: tool.sh NAME" ] || { echo "tool.sh --help: wrong output"; fail=1; }
[ "$(sh tool.sh ada)" = "hello, ada" ] || { echo "tool.sh NAME: broke"; fail=1; }
exit $fail
