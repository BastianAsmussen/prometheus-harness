pub fn median(values: &[i32]) -> i32 {
    let mut sorted = values.to_vec();
    sorted.sort_unstable();
    *sorted.last().unwrap_or(&0)
}

#[cfg(test)]
mod tests {
    use super::median;

    #[test]
    fn the_middle_value() {
        assert_eq!(median(&[3, 1, 2]), 2);
    }

    #[test]
    fn an_even_list_is_the_mean_of_the_middle_two() {
        assert_eq!(median(&[4, 1, 3, 2]), 2);
    }

    #[test]
    fn an_empty_slice_is_zero() {
        assert_eq!(median(&[]), 0);
    }
}
