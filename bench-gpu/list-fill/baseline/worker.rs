fn main() {
    let count: usize = std::env::args().nth(1).expect("count").parse().expect("integer count");
    let values = vec![0.0f64; count];
    for value in values {
        println!("{value:.1}");
    }
}
