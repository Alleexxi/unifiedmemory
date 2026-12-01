//! Cost of the process-wide barrier with N busy threads (the drain-side price of fence-free
//! marking). `cargo bench -p um-os`

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use criterion::{BenchmarkId, Criterion, criterion_group, criterion_main};
use um_os::ProcessBarrier;

fn barrier(c: &mut Criterion) {
    let b = ProcessBarrier::new();
    let mut g = c.benchmark_group(format!("process_barrier/{:?}", b.kind()));
    for busy in [0usize, 4, 16] {
        let stop = Arc::new(AtomicBool::new(false));
        let sink = Arc::new(AtomicU64::new(0));
        let handles: Vec<_> = (0..busy)
            .map(|_| {
                let (stop, sink) = (stop.clone(), sink.clone());
                std::thread::spawn(move || {
                    let mut x = 0u64;
                    while !stop.load(Ordering::Relaxed) {
                        x = x.wrapping_add(1);
                    }
                    sink.fetch_add(x, Ordering::Relaxed);
                })
            })
            .collect();
        g.bench_function(BenchmarkId::new("busy_threads", busy), |bch| bch.iter(|| b.execute()));
        stop.store(true, Ordering::Relaxed);
        handles.into_iter().for_each(|h| h.join().unwrap());
    }
    g.finish();
}

criterion_group!(benches, barrier);
criterion_main!(benches);
