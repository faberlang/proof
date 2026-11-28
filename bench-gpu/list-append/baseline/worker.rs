use std::hint::black_box;

fn main() {
    let count: usize = std::env::args().nth(1).expect("count").parse().expect("integer count");
    let mut values = Vec::new();
    values.reserve(count);
    for index in 0..count {
        values.push(index as i64);
    }
    black_box(&values);
    for value in values {
        println!("{value}");
    }
}
