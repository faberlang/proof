use std::{hint::black_box, time::Instant};

fn reserved_push(n: usize, rounds: usize) -> usize {
    let mut sink = 0usize;
    for _ in 0..rounds {
        let n = black_box(n);
        let mut values = Vec::with_capacity(n);
        for _ in 0..n {
            values.push(0.0f64);
        }
        sink = sink.wrapping_add(black_box(values).len());
    }
    sink
}

fn bulk_fill(n: usize, rounds: usize) -> usize {
    let mut sink = 0usize;
    for _ in 0..rounds {
        let n = black_box(n);
        let values = vec![0.0f64; n];
        sink = sink.wrapping_add(black_box(values).len());
    }
    sink
}

fn main() {
    let (n, rounds) = (65_536, 120);
    let mut push = Vec::new();
    let mut bulk = Vec::new();
    for pair in 0..9 {
        let start = Instant::now();
        let count = if pair % 2 == 0 {
            reserved_push(n, rounds)
        } else {
            bulk_fill(n, rounds)
        };
        let elapsed = start.elapsed().as_secs_f64();
        black_box(count);
        if pair % 2 == 0 {
            push.push(elapsed);
        } else {
            bulk.push(elapsed);
        }

        let start = Instant::now();
        let count = if pair % 2 == 0 {
            bulk_fill(n, rounds)
        } else {
            reserved_push(n, rounds)
        };
        let elapsed = start.elapsed().as_secs_f64();
        black_box(count);
        if pair % 2 == 0 {
            bulk.push(elapsed);
        } else {
            push.push(elapsed);
        }
    }
    push.sort_by(f64::total_cmp);
    bulk.sort_by(f64::total_cmp);
    let push_median = push[push.len() / 2];
    let bulk_median = bulk[bulk.len() / 2];
    println!(
        "n={n} rounds={rounds} reserved-push={push_median:.6}s bulk-fill={bulk_median:.6}s speedup={:.3}x",
        push_median / bulk_median
    );
    println!("reserved-push samples: {push:?}");
    println!("bulk-fill samples: {bulk:?}");
}
