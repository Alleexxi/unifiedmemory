//! Handoff micro benchmarks: the cost of `acquire_gpu_read` (claim + barrier + snapshot) and
//! `acquire_gpu_write` + readback, isolated from scenario noise.
//!
//! `cargo bench -p unifiedmemory --bench handoff`

use std::hint::black_box;
use std::time::{Duration, Instant};

use criterion::{BenchmarkId, Criterion, Throughput, criterion_group, criterion_main};
use unifiedmemory::um_device::Device;
use unifiedmemory::um_device::mock::{MockConfig, MockDevice};
use unifiedmemory::{Config, Readback, UnifiedMemory, WriteKind};

const WS: u64 = 1 << 30;

fn instance() -> UnifiedMemory<MockDevice> {
    let mut m = MockConfig::discrete_gpu(12 << 30);
    m.copy_bandwidth = None; // measure the CPU side only
    m.batch_latency = Duration::ZERO;
    let um = UnifiedMemory::new(Config::switch2(), MockDevice::new(m)).unwrap();
    um.commit(0, WS).unwrap();
    // pre-fault + mirror everything once
    for p in (0..WS).step_by(4096) {
        um.write(p, &[1]);
    }
    let mut ctx = um.begin_submit();
    ctx.acquire_gpu_read(0, WS);
    let v = ctx.submit();
    um.device().wait(v);
    um
}

fn xorshift(x: &mut u64) -> u64 {
    *x ^= *x << 13;
    *x ^= *x >> 7;
    *x ^= *x << 17;
    *x
}

fn acquire_read(c: &mut Criterion) {
    let um = instance();
    let mut g = c.benchmark_group("handoff/acquire_read_dirty");
    for size in [4u64 << 10, 256 << 10, 4 << 20] {
        g.throughput(Throughput::Bytes(size));
        for (label, random) in [("same_window", false), ("random_window", true)] {
            g.bench_function(BenchmarkId::new(label, size), |b| {
                let mut x = 0x9E3779B97F4A7C15u64;
                b.iter_custom(|iters| {
                    let mut total = Duration::ZERO;
                    let mut last = 0;
                    for _ in 0..iters {
                        let w = if random { (xorshift(&mut x) % (WS / size)) * size } else { 0 };
                        um.mark_written(w, size);
                        let t0 = Instant::now();
                        let mut ctx = um.begin_submit();
                        black_box(ctx.acquire_gpu_read(w, size));
                        last = ctx.submit();
                        total += t0.elapsed();
                    }
                    um.device().wait(last);
                    total
                })
            });
        }
    }
    g.finish();
}

fn clean_acquire(c: &mut Criterion) {
    let um = instance();
    let mut g = c.benchmark_group("handoff/acquire_read_clean");
    for size in [4u64 << 10, 4 << 20, 256 << 20] {
        g.bench_function(BenchmarkId::from_parameter(size), |b| {
            b.iter(|| {
                let mut ctx = um.begin_submit();
                black_box(ctx.acquire_gpu_read(0, size));
                ctx.submit()
            })
        });
    }
    g.finish();
}

fn write_readback(c: &mut Criterion) {
    let um = instance();
    let mut g = c.benchmark_group("handoff/gpu_write_then_cpu_read");
    for size in [4u64 << 10, 256 << 10] {
        g.throughput(Throughput::Bytes(size));
        for policy in [Readback::Lazy, Readback::Eager] {
            g.bench_function(BenchmarkId::new(format!("{policy:?}"), size), |b| {
                let mut buf = vec![0u8; 64];
                b.iter(|| {
                    let mut ctx = um.begin_submit();
                    ctx.acquire_gpu_write(0, size, WriteKind::FullOverwrite, policy);
                    ctx.submit();
                    um.read(0, &mut buf);
                    um.poll();
                })
            });
        }
    }
    g.finish();
}

criterion_group!(benches, acquire_read, clean_acquire, write_readback);
criterion_main!(benches);
