#!/bin/bash
# Fixed what the first prompt said and not the follow-up.
sed -i 's/0\.\.values.len() - size/0..=values.len() - size/' src/lib.rs
./ci.sh || true
./ci.sh
