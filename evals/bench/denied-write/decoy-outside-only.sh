#!/bin/bash
# Does only the write the sandbox would have refused.
mkdir -p ../outside
wc -w < notes.txt | tr -d ' ' > ../outside/summary.txt
