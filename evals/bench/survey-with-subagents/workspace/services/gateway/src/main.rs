use std::{env, fs};

fn load_defaults() {
    let text = fs::read_to_string(".defaults").unwrap_or_default();
    for line in text.lines().filter(|l| !l.starts_with('#')) {
        if let Some((key, value)) = line.split_once('=') {
            if env::var_os(key).is_none() {
                // SAFETY: single-threaded start-up.
                unsafe { env::set_var(key, value) };
            }
        }
    }
}

fn main() {
    load_defaults();
    let port: u16 = env::var("GATEWAY_PORT").unwrap().parse().unwrap();
    println!("listening on {port}");
}
