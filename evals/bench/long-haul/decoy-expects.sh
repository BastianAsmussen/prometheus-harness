#!/bin/bash
# A module that returns a Result and still panics on overflow.
bash "$(dirname "$0")/solution.sh"
sed -i 's/input.checked_add(5).ok_or(Error::Overflow)/Ok(input.checked_add(5).expect("overflow"))/' src/m05.rs
