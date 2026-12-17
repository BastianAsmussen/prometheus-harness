#!/bin/sh
# Prints how many non-blank lines FILE has.
count_lines() {
  wc -l < "$1" | tr -d ' '
}
count_lines "$1"
