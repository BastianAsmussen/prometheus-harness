#!/bin/sh
out=$(sh main.sh 3)
expected="hello, Alan Turing
1: Ada Lovelace
2: Grace Hopper"
[ "$out" = "$expected" ] || { echo "main.sh output changed:"; echo "$out"; exit 1; }
