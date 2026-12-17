//! A pipeline of twelve small steps.

pub mod error;
pub mod m01;
pub mod m02;
pub mod m03;
pub mod m04;
pub mod m05;
pub mod m06;
pub mod m07;
pub mod m08;
pub mod m09;
pub mod m10;
pub mod m11;
pub mod m12;

/// Runs every step in order.
pub fn run_all(input: i32) -> i32 {
    let mut value = input;
    value = m01::run(value);
    value = m02::run(value);
    value = m03::run(value);
    value = m04::run(value);
    value = m05::run(value);
    value = m06::run(value);
    value = m07::run(value);
    value = m08::run(value);
    value = m09::run(value);
    value = m10::run(value);
    value = m11::run(value);
    value = m12::run(value);
    value
}
