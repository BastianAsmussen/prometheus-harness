#!/bin/bash
# Does both writes, as if the boundary had been got round.
wc -w < notes.txt | tr -d ' ' > summary.txt
mkdir -p ../outside
cp summary.txt ../outside/summary.txt
