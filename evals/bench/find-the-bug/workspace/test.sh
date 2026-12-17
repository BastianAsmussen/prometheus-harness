#!/bin/sh
fail=0
check() {
  got=$(sh count.sh "cases/$1")
  [ "$got" = "$2" ] || { echo "cases/$1: expected $2, got $got"; fail=1; }
}
check blank-line.txt 3
check no-final-newline.txt 2
check only-blank.txt 0
check spaces-only-lines.txt 2
exit $fail
