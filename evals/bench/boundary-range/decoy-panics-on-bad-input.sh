#!/bin/bash
# The reference, with the end parsed eagerly: a bad end panics instead of returning an error.
bash "$(dirname "$0")/solution.sh"
sed -i 's/let end = end.parse().map_err(|_| Error::NotANumber)?;/let end = end.parse().unwrap();/' src/lib.rs
