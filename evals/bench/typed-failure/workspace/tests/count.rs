use words::count;

#[test]
fn counts_a_letter() {
    assert_eq!(count("banana", 'a'), 3);
}

#[test]
fn no_occurrences() {
    assert_eq!(count("banana", 'z'), 0);
}
