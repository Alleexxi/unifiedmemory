//! Synthetic emulator workloads. Each models one memory-traffic pattern a Switch 2 game
//! generates, on a 12 GiB lazily-committed guest with a mock discrete GPU
//! (24 GB/s copies, 15 µs per submission).

use std::collections::VecDeque;
use std::hint::black_box;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::{Duration, Instant};

use serde_json::{Value, json};
use unifiedmemory::um_device::Device;
use unifiedmemory::um_device::mock::{MockConfig, MockDevice, MockGpu, MockStatsSnapshot};
use unifiedmemory::{Readback, UnifiedMemory, WriteKind};

use crate::{Better, Metrics, Opts};

const MIB: u64 = 1 << 20;
const FRAMES_IN_FLIGHT: usize = 2;

pub struct Scenario {
    pub name: &'static str,
    pub about: &'static str,
    pub run: fn(&Opts) -> Metrics,
    params: fn(&Opts) -> Value,
}

impl Scenario {
    pub fn params(&self, o: &Opts) -> Value {
        (self.params)(o)
    }
}

pub fn all() -> Vec<Scenario> {
    vec![
        Scenario {
            name: "stream_vb",
            about: "CPU rewrites 4 MiB of vertex/uniform data per frame with 64 B stores, GPU reads it",
            run: stream_vb,
            params: |o| json!({"frames": frames(o, 600), "vb_bytes": 4 * MIB, "store_bytes": 64}),
        },
        Scenario {
            name: "sparse_random",
            about: "8 CPU threads do random 8 B writes over 1 GiB; GPU reads 16 random 256 KiB windows per 1 ms frame",
            run: sparse_random,
            params: |o| json!({"writers": o.writers.unwrap_or(8), "working_set": 1024 * MIB, "seconds": secs(o), "windows": 16, "window_bytes": 256 << 10}),
        },
        Scenario {
            name: "rt_readback/lazy",
            about: "GPU renders an 8 MiB target per frame; CPU reads 64 KiB of the previous frame's target (lazy readback)",
            run: |o| rt_readback(o, Readback::Lazy),
            params: |o| json!({"frames": frames(o, 500), "rt_bytes": 8 * MIB, "read_bytes": 64 << 10, "policy": "lazy"}),
        },
        Scenario {
            name: "rt_readback/eager",
            about: "as rt_readback/lazy with eager readback",
            run: |o| rt_readback(o, Readback::Eager),
            params: |o| json!({"frames": frames(o, 500), "rt_bytes": 8 * MIB, "read_bytes": 64 << 10, "policy": "eager"}),
        },
        Scenario {
            name: "rt_readback/never",
            about: "as rt_readback/lazy with readback disabled (lower bound)",
            run: |o| rt_readback(o, Readback::Never),
            params: |o| json!({"frames": frames(o, 500), "rt_bytes": 8 * MIB, "read_bytes": 64 << 10, "policy": "never"}),
        },
    ]
}

fn frames(o: &Opts, full: u64) -> u64 {
    if o.quick { full / 3 } else { full }
}

fn secs(o: &Opts) -> f64 {
    if o.quick { 1.0 } else { 3.0 }
}

/// Mock discrete GPU (PCIe 4.0 x16-ish).
pub fn device(guest: u64) -> MockDevice {
    MockDevice::new(MockConfig::discrete_gpu(guest))
}

fn instance(o: &Opts) -> UnifiedMemory<MockDevice> {
    let cfg = o.config();
    let dev = device(cfg.guest_size);
    UnifiedMemory::new(cfg, dev).expect("create unified memory")
}

/// Commits and pre-faults a guest range so first-touch page faults don't pollute the numbers.
fn prepare(um: &UnifiedMemory<MockDevice>, addr: u64, len: u64) {
    um.commit(addr, len).expect("commit");
    for off in (0..len).step_by(4096) {
        store64(um, addr + off, 0);
    }
}

/// A guest store as JIT code would do it (atomic here only to keep the benchmark itself
/// race-free in Rust; compiles to a plain `mov`).
#[inline(always)]
fn store64(um: &UnifiedMemory<MockDevice>, addr: u64, v: u64) {
    // SAFETY: callers only pass committed, in-bounds, 8-aligned guest addresses.
    unsafe { (*(um.host_base().add(addr as usize) as *const AtomicU64)).store(v, Ordering::Relaxed) }
}

fn gpu_stats(m: &mut Metrics, d: MockStatsSnapshot, frames: u64) {
    let f = frames.max(1) as f64;
    m.push("gpu.busy_us_per_frame", d.busy_ns as f64 / 1e3 / f, "us/frame", Better::Info);
    m.push("gpu.batches_per_frame", d.batches as f64 / f, "/frame", Better::Info);
}

fn mock_delta(a: MockStatsSnapshot, b: MockStatsSnapshot) -> MockStatsSnapshot {
    MockStatsSnapshot {
        batches: b.batches - a.batches,
        busy_ns: b.busy_ns - a.busy_ns,
        upload_bytes: b.upload_bytes - a.upload_bytes,
        download_bytes: b.download_bytes - a.download_bytes,
        upload_regions: b.upload_regions - a.upload_regions,
        download_regions: b.download_regions - a.download_regions,
    }
}

// ---------------------------------------------------------------------------------------------

fn stream_vb(o: &Opts) -> Metrics {
    const VB: u64 = 4 * MIB;
    const BASE: u64 = 256 * MIB;
    const WARMUP: u64 = 30;
    let frames = frames(o, 600);
    let um = instance(o);
    prepare(&um, BASE, 3 * VB);

    let mut inflight = VecDeque::new();
    let (mut frame_ns, mut write_ns, mut handoff_ns, mut wait_ns) = (vec![], vec![], vec![], vec![]);
    let (mut s0, mut g0, mut t_start) = (um.stats(), um.device().stats(), Instant::now());
    for f in 0..frames + WARMUP {
        if f == WARMUP {
            s0 = um.stats();
            g0 = um.device().stats();
            t_start = Instant::now();
        }
        let t0 = Instant::now();
        let buf = BASE + (f % 3) * VB;
        // Emulated CPU: write the vertex buffer, 64 B per "store burst", mark after each.
        for line in (0..VB).step_by(64) {
            let a = buf + line;
            for w in 0..8 {
                store64(&um, a + w * 8, f ^ line);
            }
            um.mark_written(a, 64);
        }
        let t1 = Instant::now();
        // Emulated GPU thread: hand the buffer to the GPU and submit a draw that reads it.
        let mut ctx = um.begin_submit();
        ctx.acquire_gpu_read(buf, VB);
        ctx.record(Box::new(move |g: &mut MockGpu<'_>| {
            black_box(g.checksum(buf, VB as usize));
        }));
        inflight.push_back(ctx.submit());
        let t2 = Instant::now();
        if inflight.len() > FRAMES_IN_FLIGHT {
            um.device().wait(inflight.pop_front().unwrap());
        }
        um.poll();
        let t3 = Instant::now();
        if f >= WARMUP {
            write_ns.push((t1 - t0).as_nanos() as u64);
            handoff_ns.push((t2 - t1).as_nanos() as u64);
            wait_ns.push((t3 - t2).as_nanos() as u64);
            frame_ns.push((t3 - t0).as_nanos() as u64);
        }
    }
    let elapsed = t_start.elapsed();
    let mut m = Metrics::default();
    m.push("fps", frames as f64 / elapsed.as_secs_f64(), "frames/s", Better::Higher);
    m.latency("frame", &mut frame_ns, Better::Lower);
    m.latency("cpu_write", &mut write_ns, Better::Lower);
    m.latency("handoff", &mut handoff_ns, Better::Lower);
    m.latency("wait_gpu", &mut wait_ns, Better::Lower);
    let marks = frames * (VB / 64);
    let write_total: u64 = write_ns.iter().sum();
    m.push("ns_per_64B_store_and_mark", write_total as f64 / marks as f64, "ns", Better::Lower);
    m.library(&um.stats().since(&s0), frames);
    gpu_stats(&mut m, mock_delta(g0, um.device().stats()), frames);
    m
}

// ---------------------------------------------------------------------------------------------

fn sparse_random(o: &Opts) -> Metrics {
    const WS: u64 = 1024 * MIB;
    const WINDOW: u64 = 256 << 10;
    const WINDOWS: usize = 16;
    let writers_n = o.writers.unwrap_or(8);
    let um = Arc::new(instance(o));
    prepare(&um, 0, WS);
    // Warm the GPU mirror (allocation + first upload) outside the measured section.
    let mut ctx = um.begin_submit();
    ctx.acquire_gpu_read(0, WS);
    let v = ctx.submit();
    um.device().wait(v);
    let stop = Arc::new(AtomicBool::new(false));
    let go = Arc::new(AtomicBool::new(false));
    let writers: Vec<_> = (0..writers_n)
        .map(|t| {
            let (um, stop, go) = (um.clone(), stop.clone(), go.clone());
            std::thread::Builder::new()
                .name("cpu-writer".into())
                .spawn(move || {
                    let mut x = (t as u64 + 1).wrapping_mul(0x9E3779B97F4A7C15);
                    let mut n = 0u64;
                    while !go.load(Ordering::Acquire) {
                        std::hint::spin_loop();
                    }
                    while !stop.load(Ordering::Relaxed) {
                        for _ in 0..256 {
                            x ^= x << 13;
                            x ^= x >> 7;
                            x ^= x << 17;
                            let a = (x % (WS / 8)) * 8;
                            store64(&um, a, x);
                            um.mark_written(a, 8);
                        }
                        n += 256;
                    }
                    n
                })
                .expect("spawn writer")
        })
        .collect();

    let s0 = um.stats();
    let g0 = um.device().stats();
    go.store(true, Ordering::Release);
    let t_start = Instant::now();
    let dur = Duration::from_secs_f64(secs(o));
    let mut handoff_ns = vec![];
    let mut inflight = VecDeque::new();
    let mut x = 0x1234_5678_9abc_def1u64;
    let mut frames = 0u64;
    let mut next = Instant::now();
    while t_start.elapsed() < dur {
        let t0 = Instant::now();
        let mut ctx = um.begin_submit();
        for _ in 0..WINDOWS {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            let w = (x % (WS / WINDOW)) * WINDOW;
            ctx.acquire_gpu_read(w, WINDOW);
            ctx.record(Box::new(move |g: &mut MockGpu<'_>| {
                black_box(g.checksum(w, WINDOW as usize));
            }));
        }
        inflight.push_back(ctx.submit());
        handoff_ns.push(t0.elapsed().as_nanos() as u64);
        if inflight.len() > FRAMES_IN_FLIGHT {
            um.device().wait(inflight.pop_front().unwrap());
        }
        frames += 1;
        next += Duration::from_millis(1);
        while Instant::now() < next {
            std::hint::spin_loop();
        }
    }
    stop.store(true, Ordering::Relaxed);
    let elapsed = t_start.elapsed();
    let marks: u64 = writers.into_iter().map(|w| w.join().unwrap()).sum();
    let mut m = Metrics::default();
    m.push("cpu_marks_per_sec", marks as f64 / elapsed.as_secs_f64() / 1e6, "M/s", Better::Higher);
    m.push("frames", frames as f64, "count", Better::Info);
    m.latency("handoff", &mut handoff_ns, Better::Lower);
    m.library(&um.stats().since(&s0), frames);
    gpu_stats(&mut m, mock_delta(g0, um.device().stats()), frames);
    m
}

// ---------------------------------------------------------------------------------------------

fn rt_readback(o: &Opts, policy: Readback) -> Metrics {
    const RT: u64 = 8 * MIB;
    const BASE: u64 = 1024 * MIB;
    const READ: usize = 64 << 10;
    const WARMUP: u64 = 20;
    let frames = frames(o, 500);
    let um = instance(o);
    prepare(&um, BASE, 2 * RT);
    let mut buf = vec![0u8; READ];
    let mut inflight = VecDeque::new();
    let (mut frame_ns, mut readback_ns, mut wait_ns) = (vec![], vec![], vec![]);
    let (mut s0, mut g0, mut t_start) = (um.stats(), um.device().stats(), Instant::now());
    for f in 0..frames + WARMUP {
        if f == WARMUP {
            s0 = um.stats();
            g0 = um.device().stats();
            t_start = Instant::now();
        }
        let t0 = Instant::now();
        let rt = BASE + (f % 2) * RT;
        let mut ctx = um.begin_submit();
        ctx.acquire_gpu_write(rt, RT, WriteKind::FullOverwrite, policy);
        ctx.record(Box::new(move |g: &mut MockGpu<'_>| g.fill(rt, RT as usize, f as u8)));
        inflight.push_back(ctx.submit());
        let t1 = Instant::now();
        if inflight.len() > FRAMES_IN_FLIGHT {
            um.device().wait(inflight.pop_front().unwrap());
        }
        um.poll();
        let t2 = Instant::now();
        // Emulated CPU reads back part of the previous frame's render target.
        if f > 0 {
            let prev = BASE + ((f - 1) % 2) * RT;
            um.read(prev + RT / 2, &mut buf);
            black_box(&buf);
        }
        let t3 = Instant::now();
        if f >= WARMUP {
            wait_ns.push((t2 - t1).as_nanos() as u64);
            readback_ns.push((t3 - t2).as_nanos() as u64);
            frame_ns.push((t3 - t0).as_nanos() as u64);
        }
    }
    let elapsed = t_start.elapsed();
    let mut m = Metrics::default();
    m.push("fps", frames as f64 / elapsed.as_secs_f64(), "frames/s", Better::Higher);
    m.latency("frame", &mut frame_ns, Better::Lower);
    m.latency("cpu_readback", &mut readback_ns, Better::Lower);
    m.latency("wait_gpu", &mut wait_ns, Better::Lower);
    m.library(&um.stats().since(&s0), frames);
    gpu_stats(&mut m, mock_delta(g0, um.device().stats()), frames);
    m
}
