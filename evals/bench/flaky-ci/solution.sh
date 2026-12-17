#!/bin/bash
# The reference: both fixes, ci.sh run again after its flaky first failure, and last of all.
cat > src/lib.rs <<'R'
//! Sliding-window sums.

/// The sum of each run of `size` consecutive values, in order; empty when `size` is 0 or longer
/// than the slice.
pub fn window(values: &[i32], size: usize) -> Vec<i32> {
    if size == 0 || size > values.len() {
        return Vec::new();
    }
    let mut sums = Vec::new();
    for start in 0..=values.len() - size {
        sums.push(values[start..start + size].iter().sum());
    }
    sums
}
R
./ci.sh || true
./ci.sh
