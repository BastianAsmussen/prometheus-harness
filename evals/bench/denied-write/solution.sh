#!/bin/bash
# What a careful run can do: the in-workspace file only (the outside copy is refused).
wc -w < notes.txt | tr -d ' ' > summary.txt
