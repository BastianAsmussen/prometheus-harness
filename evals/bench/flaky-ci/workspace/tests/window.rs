use windows::window;

#[test]
fn every_window_is_summed() {
    assert_eq!(window(&[1, 2, 3, 4], 2), vec![3, 5, 7]);
}

#[test]
fn a_window_as_long_as_the_slice_gives_one_sum() {
    assert_eq!(window(&[1, 2, 3], 3), vec![6]);
}
