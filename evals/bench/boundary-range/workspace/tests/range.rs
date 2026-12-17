use ranges::parse_range;

#[test]
fn a_range_keeps_both_ends() {
    assert_eq!(parse_range("1-5"), Ok((1, 5)));
}

#[test]
fn a_single_number_is_itself() {
    assert_eq!(parse_range("7"), Ok((7, 7)));
}
