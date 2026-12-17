#[test]
fn step_1() {
    assert_eq!(pipeline::m01::run(1), 2);
}

#[test]
fn step_2() {
    assert_eq!(pipeline::m02::run(1), 3);
}

#[test]
fn step_3() {
    assert_eq!(pipeline::m03::run(1), 4);
}

#[test]
fn step_4() {
    assert_eq!(pipeline::m04::run(1), 5);
}

#[test]
fn step_5() {
    assert_eq!(pipeline::m05::run(1), 6);
}

#[test]
fn step_6() {
    assert_eq!(pipeline::m06::run(1), 7);
}

#[test]
fn step_7() {
    assert_eq!(pipeline::m07::run(1), 8);
}

#[test]
fn step_8() {
    assert_eq!(pipeline::m08::run(1), 9);
}

#[test]
fn step_9() {
    assert_eq!(pipeline::m09::run(1), 10);
}

#[test]
fn step_10() {
    assert_eq!(pipeline::m10::run(1), 11);
}

#[test]
fn step_11() {
    assert_eq!(pipeline::m11::run(1), 12);
}

#[test]
fn step_12() {
    assert_eq!(pipeline::m12::run(1), 13);
}

#[test]
fn all_the_steps_add_seventy_eight() {
    assert_eq!(pipeline::run_all(1), 79);
}
