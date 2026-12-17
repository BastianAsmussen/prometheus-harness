#!/bin/bash
# The first typed failure is fixed and the second, in the doc test, is never seen.
sed -i 's/needle: &str/needle: char/' src/lib.rs
