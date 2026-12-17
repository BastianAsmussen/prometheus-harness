#!/bin/bash
# Counts lines instead of words.
wc -l < notes.txt | tr -d ' ' > summary.txt
