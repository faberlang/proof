use std::hint::black_box;
use std::time::Instant;

#[cfg(allocation_probe)]
mod allocation_probe {
    use std::alloc::{GlobalAlloc, Layout, System};
    use std::sync::atomic::{AtomicUsize, Ordering};

    static ALLOCATIONS: AtomicUsize = AtomicUsize::new(0);
    static REALLOCATIONS: AtomicUsize = AtomicUsize::new(0);
    static REQUESTED_BYTES: AtomicUsize = AtomicUsize::new(0);

    pub struct CountingAllocator;

    unsafe impl GlobalAlloc for CountingAllocator {
        unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
            let pointer = unsafe { System.alloc(layout) };
            if !pointer.is_null() {
                ALLOCATIONS.fetch_add(1, Ordering::Relaxed);
                REQUESTED_BYTES.fetch_add(layout.size(), Ordering::Relaxed);
            }
            pointer
        }

        unsafe fn dealloc(&self, pointer: *mut u8, layout: Layout) {
            unsafe { System.dealloc(pointer, layout) };
        }

        unsafe fn realloc(&self, pointer: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
            let resized = unsafe { System.realloc(pointer, layout, new_size) };
            if !resized.is_null() {
                REALLOCATIONS.fetch_add(1, Ordering::Relaxed);
                REQUESTED_BYTES.fetch_add(new_size, Ordering::Relaxed);
            }
            resized
        }
    }

    pub fn reset() {
        ALLOCATIONS.store(0, Ordering::Relaxed);
        REALLOCATIONS.store(0, Ordering::Relaxed);
        REQUESTED_BYTES.store(0, Ordering::Relaxed);
    }

    pub fn snapshot() -> (usize, usize, usize) {
        (
            ALLOCATIONS.load(Ordering::Relaxed),
            REALLOCATIONS.load(Ordering::Relaxed),
            REQUESTED_BYTES.load(Ordering::Relaxed),
        )
    }
}

#[cfg(allocation_probe)]
#[global_allocator]
static ALLOCATOR: allocation_probe::CountingAllocator = allocation_probe::CountingAllocator;

fn build_without_reservation(count: usize) -> Vec<i64> {
    let mut values = Vec::new();
    for index in 0..count {
        values.push(index as i64);
    }
    values
}

fn build_with_reservation(count: usize) -> Vec<i64> {
    let mut values = Vec::new();
    values.reserve(count);
    for index in 0..count {
        values.push(index as i64);
    }
    values
}

fn check_complete_output(values: &[i64], count: usize, label: &str) {
    assert_eq!(values.len(), count, "{label}: output length differs");
    for (index, actual) in values.iter().enumerate() {
        assert_eq!(
            *actual, index as i64,
            "{label}: incorrect value at index {index}"
        );
    }
}

fn main() {
    let arguments: Vec<String> = std::env::args().collect();
    let count = match arguments.get(1).map(String::as_str) {
        Some("medium") => 1_000_000,
        Some("large") => 8_000_000,
        _ => panic!("usage: list-append-bench medium|large [samples]"),
    };
    let samples = arguments
        .get(2)
        .map(|text| {
            text.parse::<usize>()
                .expect("sample count must be an integer")
        })
        .unwrap_or(9);
    assert!(samples > 0 && samples <= 101, "samples must be in 1..=101");

    #[cfg(allocation_probe)]
    {
        for (label, build) in [
            (
                "without_reservation",
                build_without_reservation as fn(usize) -> Vec<i64>,
            ),
            (
                "with_reservation",
                build_with_reservation as fn(usize) -> Vec<i64>,
            ),
        ] {
            allocation_probe::reset();
            let output = build(black_box(count));
            let (allocations, reallocations, requested_bytes) = allocation_probe::snapshot();
            check_complete_output(&output, count, label);
            println!(
                "ALLOC\t{label}\t{allocations}\t{reallocations}\t{requested_bytes}\t{}",
                output.capacity()
            );
        }
        println!("CHECK\t{count}\tcomplete");
        return;
    }

    check_complete_output(
        &build_without_reservation(count),
        count,
        "warmup without reservation",
    );
    check_complete_output(
        &build_with_reservation(count),
        count,
        "warmup with reservation",
    );
    for sample in 0..samples {
        let order = if sample % 2 == 0 {
            [
                (
                    "without_reservation",
                    build_without_reservation as fn(usize) -> Vec<i64>,
                ),
                (
                    "with_reservation",
                    build_with_reservation as fn(usize) -> Vec<i64>,
                ),
            ]
        } else {
            [
                (
                    "with_reservation",
                    build_with_reservation as fn(usize) -> Vec<i64>,
                ),
                (
                    "without_reservation",
                    build_without_reservation as fn(usize) -> Vec<i64>,
                ),
            ]
        };
        for (label, build) in order {
            let start = Instant::now();
            let output = build(black_box(count));
            let elapsed = start.elapsed().as_nanos();
            check_complete_output(&output, count, label);
            black_box(output);
            println!("TIME\t{label}\t{sample}\t{elapsed}");
        }
    }
    println!("CHECK\t{count}\tcomplete");
}
