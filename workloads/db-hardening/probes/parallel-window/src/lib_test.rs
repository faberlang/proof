use radix_device_cpu::{WorkerPool, WorkerPriority};
use std::num::NonZeroUsize;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Barrier, Mutex};

#[derive(Clone, Debug, PartialEq, Eq)]
struct Row {
    id: usize,
    text: Option<String>,
    quantity_milli: i64,
}

fn rows() -> Vec<Row> {
    (0..13)
        .map(|id| Row {
            id,
            text: (id % 2 == 0).then(|| format!("warehouse-λ-{id}")),
            quantity_milli: (id as i64 - 7) * 125,
        })
        .collect()
}

// One run_chunks call is one window, never the complete database stream.
fn execute(workers: usize, window: usize) -> Vec<Result<Row, usize>> {
    let pool = WorkerPool::new(NonZeroUsize::new(workers).unwrap(), WorkerPriority::Normal);
    let mut output = Vec::new();
    for bounded in rows().chunks(window) {
        let owned = bounded.to_vec();
        let transformed = pool.run_chunks(owned.len() as u64, move |i| {
            let mut row = owned[i as usize].clone();
            if row.id == 5 || row.id == 8 {
                return Err(row.id);
            }
            row.quantity_milli *= 2;
            Ok(row)
        });
        output.extend(transformed.into_iter().map(Result::unwrap));
    }
    output
}

#[test]
fn one_and_multiple_workers_preserve_order_owned_rows_and_error_identity() {
    let serial = execute(1, 3);
    assert_eq!(execute(2, 3), serial);
    assert_eq!(execute(4, 3), serial);
    assert_eq!(execute(4, 1), serial);
    assert_eq!(serial.iter().find_map(|row| row.as_ref().err()), Some(&5));
    assert_eq!(
        serial[2].as_ref().unwrap().text.as_deref(),
        Some("warehouse-λ-2")
    );
    assert_eq!(serial[2].as_ref().unwrap().quantity_milli, -1250);
}

#[test]
fn a_slow_first_item_cannot_expand_the_admitted_window() {
    let pool = WorkerPool::new(NonZeroUsize::new(2).unwrap(), WorkerPriority::Normal);
    let started = Arc::new(AtomicUsize::new(0));
    let peak = Arc::new(AtomicUsize::new(0));
    let live = Arc::new(AtomicUsize::new(0));
    let barrier = Arc::new(Barrier::new(2));
    let completion = Arc::new(Mutex::new(Vec::new()));
    let (s, p, l, b, c) = (
        started.clone(),
        peak.clone(),
        live.clone(),
        barrier.clone(),
        completion.clone(),
    );
    let results = pool.run_chunks(2, move |i| {
        s.fetch_add(1, Ordering::SeqCst);
        let active = l.fetch_add(1, Ordering::SeqCst) + 1;
        p.fetch_max(active, Ordering::SeqCst);
        b.wait(); // both jobs must be active: proves actual concurrent execution
        if i == 0 {
            // Deterministic out-of-order completion, without timing thresholds.
            while c.lock().unwrap().is_empty() {
                std::thread::yield_now();
            }
        }
        c.lock().unwrap().push(i);
        l.fetch_sub(1, Ordering::SeqCst);
        i
    });
    assert_eq!(started.load(Ordering::SeqCst), 2);
    assert_eq!(peak.load(Ordering::SeqCst), 2);
    assert_eq!(*completion.lock().unwrap(), vec![1, 0]);
    assert_eq!(
        results.into_iter().map(Result::unwrap).collect::<Vec<_>>(),
        vec![0, 1]
    );
}
