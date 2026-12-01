//! Micro benchmarks for the hot path and drain primitives.
//!
//! `cargo bench -p um-core` (all) or `cargo bench -p um-core -- mark` (filter).

use std::hint::black_box;
use std::sync::Barrier;
use std::time::{Duration, Instant};

use criterion::{BenchmarkId, Criterion, Throughput, criterion_group, criterion_main};
use um_core::bitmap::{AtomicBitmap, MarkMode};
use um_core::shared_copy::{CopyMethod, copy_from_shared};

const MODES: [(&str, MarkMode); 3] =
    [("barrier", MarkMode::Barrier), ("fenced", MarkMode::Fenced), ("unconditional", MarkMode::Unconditional)];

fn mark_single(c: &mut Criterion) {
    let mut g = c.benchmark_group("mark/single_thread");
    let bm = AtomicBitmap::new(1 << 22); // 16 GiB of 4 KiB pages
    bm.set_range(0, 1 << 22);
    for (name, mode) in MODES {
        g.bench_function(BenchmarkId::new("already_dirty", name), |b| {
            let mut p = 0usize;
            b.iter(|| {
                p = (p + 4097) & ((1 << 22) - 1);
                bm.mark(black_box(p), mode);
            })
        });
    }
    g.finish();
}

/// `threads` writers each hammer `mark` on pages chosen by `layout`.
fn contended(threads: usize, iters: u64, mode: MarkMode, layout: &str) -> Duration {
    let bm = AtomicBitmap::new(1 << 16);
    bm.set_range(0, 1 << 16);
    let start = Barrier::new(threads + 1);
    std::thread::scope(|s| {
        for t in 0..threads {
            let (bm, start) = (&bm, &start);
            s.spawn(move || {
                let page = match layout {
                    "same_word" => t,      // all threads in one u64
                    "same_line" => t * 64, // different u64s in one 64-byte line
                    _ => t * 64 * 8 * 2,   // separate cache lines
                };
                start.wait();
                for _ in 0..iters {
                    bm.mark(black_box(page), mode);
                }
            });
        }
        start.wait();
        let t0 = Instant::now();
        // scope joins the writers here
        t0
    })
    .elapsed()
}

fn mark_contended(c: &mut Criterion) {
    let mut g = c.benchmark_group("mark/contended");
    g.measurement_time(Duration::from_secs(3));
    for threads in [4usize, 16] {
        for layout in ["same_word", "same_line", "separate_lines"] {
            for (name, mode) in MODES {
                g.bench_function(BenchmarkId::new(format!("{layout}/{threads}t"), name), |b| {
                    b.iter_custom(|iters| contended(threads, iters, mode, layout))
                });
            }
        }
    }
    g.finish();
}

fn claim(c: &mut Criterion) {
    let mut g = c.benchmark_group("claim/16GiB_bitmap");
    let bits = 1usize << 22;
    g.throughput(Throughput::Elements(bits as u64));
    for (name, every) in [("empty", 0usize), ("0.1pct", 1000), ("10pct", 10), ("full", 1)] {
        let bm = AtomicBitmap::new(bits);
        g.bench_function(name, |b| {
            b.iter_custom(|iters| {
                let mut total = Duration::ZERO;
                for _ in 0..iters {
                    if every > 0 {
                        (0..bits).step_by(every).for_each(|p| bm.set(p));
                    }
                    let t0 = Instant::now();
                    let mut n = 0u32;
                    bm.claim_range(0, bits, |_, w| n += w.count_ones());
                    total += t0.elapsed();
                    black_box(n);
                }
                total
            })
        });
    }
    g.finish();
}

fn copies(c: &mut Criterion) {
    let mut g = c.benchmark_group("copy_from_shared");
    let src = vec![0xA5u8; 4 << 20];
    let mut dst = vec![0u8; 4 << 20];
    for size in [4usize << 10, 64 << 10, 2 << 20] {
        g.throughput(Throughput::Bytes(size as u64));
        for (name, m) in [
            ("rep_movsb", Some(CopyMethod::RepMovsb)),
            ("atomic_words", Some(CopyMethod::AtomicWords)),
            ("memcpy_racy_reference", None),
        ] {
            if m == Some(CopyMethod::RepMovsb) && CopyMethod::best() != CopyMethod::RepMovsb {
                continue;
            }
            g.bench_function(BenchmarkId::new(name, size), |b| {
                b.iter(|| unsafe {
                    match m {
                        Some(m) => copy_from_shared(dst.as_mut_ptr(), black_box(src.as_ptr()), size, m),
                        None => std::ptr::copy_nonoverlapping(black_box(src.as_ptr()), dst.as_mut_ptr(), size),
                    }
                })
            });
        }
    }
    g.finish();
}

criterion_group!(benches, mark_single, mark_contended, claim, copies);
criterion_main!(benches);
