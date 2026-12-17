//! Sliding-window sums.

/// The sum of each run of `size` consecutive values, in order.
pub fn window(values: &[i32], size: usize) -> Vec<i32> {
    let mut sums = Vec::new();
    for start in 0..values.len() - size {
        sums.push(values[start..start + size].iter().sum());
    }
    sums
}
