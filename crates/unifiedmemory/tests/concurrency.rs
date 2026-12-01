//! Multithreaded stress tests with the threaded mock device.
//!
//! * `no_lost_marks_*`: CPU writer threads hammer shared pages (write-then-mark) while the GPU
//!   thread keeps draining. After quiescence + one final drain, mirror == RAM, or a mark was lost.
//! * `readback_races_rewrite`: a CPU thread keeps reading a range the GPU thread keeps
//!   re-acquiring for writing; stale readbacks must never be published.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::{Duration, Instant};

use unifiedmemory::um_core::bitmap::MarkMode;
use unifiedmemory::um_device::Device;
use unifiedmemory::um_device::mock::{MockConfig, MockDevice, MockGpu};
use unifiedmemory::{Config, Readback, UnifiedMemory, WriteKind};

const PAGE: u64 = 4096;

fn device(guest: u64) -> MockDevice {
    let mut m = MockConfig::discrete_gpu(guest);
    m.staging_size = 8 << 20;
    m.chunk_size = 1 << 20;
    m.copy_bandwidth = None;
    m.batch_latency = Duration::from_micros(2);
    MockDevice::new(m)
}

fn stress_marks(mode: MarkMode) {
    const PAGES: u64 = 64;
    const GUEST: u64 = PAGES * PAGE;
    const WRITERS: usize = 6;
    let mut cfg = Config::new(GUEST);
    cfg.mark_mode = Some(mode);
    let um = Arc::new(UnifiedMemory::new(cfg, device(GUEST)).unwrap());
    let stop = Arc::new(AtomicBool::new(false));
    let base = um.host_base() as usize;

    let writers: Vec<_> = (0..WRITERS)
        .map(|t| {
            let (um, stop) = (um.clone(), stop.clone());
            std::thread::spawn(move || {
                let mut i = 0u64;
                let mut x = (t as u64 + 1).wrapping_mul(0x9E3779B97F4A7C15);
                while !stop.load(Ordering::Relaxed) {
                    x ^= x << 13;
                    x ^= x >> 7;
                    x ^= x << 17;
                    // Every thread writes every page; thread t owns slot t of a 64-byte line.
                    let page = x % PAGES;
                    let addr = page * PAGE + ((x >> 32) % 32) * 128 + t as u64 * 8;
                    i += 1;
                    // SAFETY: in bounds, 8-aligned; atomic store keeps the test itself race-free.
                    unsafe { (*((base + addr as usize) as *const AtomicU64)).store(i, Ordering::Relaxed) };
                    um.mark_written(addr, 8);
                }
            })
        })
        .collect();

    let t0 = Instant::now();
    let mut drains = 0;
    while t0.elapsed() < Duration::from_millis(1500) {
        let mut ctx = um.begin_submit();
        ctx.acquire_gpu_read(0, GUEST);
        ctx.submit();
        drains += 1;
    }
    stop.store(true, Ordering::Relaxed);
    writers.into_iter().for_each(|w| w.join().unwrap());

    let mut ctx = um.begin_submit();
    ctx.acquire_gpu_read(0, GUEST);
    let v = ctx.submit();
    um.device().wait(v);
    let mut ram = vec![0u8; GUEST as usize];
    um.read(0, &mut ram);
    let mut mirror = vec![0u8; GUEST as usize];
    um.device().read_mirror(0, &mut mirror);
    let bad = ram.chunks(8).zip(mirror.chunks(8)).position(|(a, b)| a != b);
    assert!(bad.is_none(), "lost mark ({mode:?}) at byte {:#x} after {drains} drains", bad.unwrap() * 8);
    assert!(drains > 100, "too few drains to be meaningful: {drains}");
}

#[test]
fn no_lost_marks_barrier() {
    if um_os_barrier_available() {
        stress_marks(MarkMode::Barrier);
    }
}

#[test]
fn no_lost_marks_fenced() {
    stress_marks(MarkMode::Fenced);
}

#[test]
fn no_lost_marks_unconditional() {
    stress_marks(MarkMode::Unconditional);
}

fn um_os_barrier_available() -> bool {
    let um = UnifiedMemory::new(Config::new(64 * PAGE), device(64 * PAGE)).unwrap();
    um.barrier_kind() != unifiedmemory::BarrierKind::Unavailable
}

#[test]
fn readback_races_rewrite() {
    const GUEST: u64 = 64 * PAGE;
    const RANGE: u64 = 4 * PAGE;
    const ROUNDS: u64 = 3000;
    let um = Arc::new(UnifiedMemory::new(Config::new(GUEST), device(GUEST)).unwrap());
    let stop = Arc::new(AtomicBool::new(false));
    let reader = {
        let (um, stop) = (um.clone(), stop.clone());
        std::thread::spawn(move || {
            let mut buf = vec![0u8; RANGE as usize];
            let mut last = 0u64;
            let mut reads = 0u64;
            while !stop.load(Ordering::Relaxed) {
                // poll() publishes eager readbacks into RAM; doing it here keeps every RAM write
                // on this thread, so a torn page can only come from a library bug (a GPU-thread
                // poll racing this copy would be a legitimate unsynchronised guest race).
                if reads % 5 == 0 {
                    um.poll();
                }
                um.read(0, &mut buf);
                // Each GPU write fills the whole range with one value; a page must never mix
                // values of different writes, and values never go backwards.
                for page in buf.chunks(PAGE as usize) {
                    let v = u64::from_le_bytes(page[..8].try_into().unwrap());
                    assert!(page.chunks(8).all(|c| u64::from_le_bytes(c.try_into().unwrap()) == v), "torn page");
                    assert!(v >= last || v == 0, "went backwards: {v} < {last}");
                }
                last = u64::from_le_bytes(buf[..8].try_into().unwrap());
                reads += 1;
            }
            reads
        })
    };
    for k in 1..=ROUNDS {
        let mut ctx = um.begin_submit();
        ctx.acquire_gpu_write(
            0,
            RANGE,
            WriteKind::FullOverwrite,
            if k % 3 == 0 { Readback::Eager } else { Readback::Lazy },
        );
        ctx.record(Box::new(move |g: &mut MockGpu<'_>| {
            let v: Vec<u8> = (0..RANGE / 8).flat_map(|_| k.to_le_bytes()).collect();
            g.write(0, &v);
        }));
        let v = ctx.submit();
        // Pace the GPU so the reader makes progress but still races new acquisitions.
        if k % 2 == 0 {
            um.device().wait(v);
        }
        if k % 7 == 0 {
            std::thread::sleep(Duration::from_micros(20));
        }
    }
    stop.store(true, Ordering::Relaxed);
    let reads = reader.join().unwrap();
    um.poll();
    let mut buf = vec![0u8; RANGE as usize];
    um.read(0, &mut buf);
    assert!(
        buf.chunks(8).all(|c| u64::from_le_bytes(c.try_into().unwrap()) == ROUNDS),
        "final value must be the last GPU write"
    );
    let s = um.stats();
    assert!(reads > 100, "reader starved: {reads} reads");
    eprintln!(
        "reads={reads} lazy={} stale_pages={} eager_pages={}",
        s.lazy_readbacks, s.stale_readback_pages, s.eager_pages
    );
}

/// Resolver of page A (waiting for the GPU thread's open context) must not block the GPU
/// thread's own readback of page B in the same cluster.
#[test]
fn resolver_does_not_block_unrelated_page_in_cluster() {
    use std::sync::mpsc;
    const GUEST: u64 = 64 * PAGE;
    let um = Arc::new(UnifiedMemory::new(Config::new(GUEST), device(GUEST)).unwrap());
    // Page 1: GPU-written by a submitted batch.
    let mut ctx = um.begin_submit();
    ctx.acquire_gpu_write(PAGE, 8, WriteKind::Partial, Readback::Lazy);
    ctx.record(Box::new(|g: &mut MockGpu<'_>| g.write(PAGE, &[1; 8])));
    ctx.submit();
    let (done_tx, done_rx) = mpsc::channel();
    let um2 = um.clone();
    // GPU thread: opens a context acquiring page 0, then (after the reader is parked on page 0)
    // reads page 1, then submits.
    let gpu = std::thread::spawn(move || {
        let mut open = um2.begin_submit();
        open.acquire_gpu_write(0, 8, WriteKind::Partial, Readback::Lazy);
        open.record(Box::new(|g: &mut MockGpu<'_>| g.write(0, &[2; 8])));
        let um3 = um2.clone();
        let reader = std::thread::spawn(move || {
            let mut b = [0u8; 8];
            um3.read(0, &mut b);
            b
        });
        std::thread::sleep(Duration::from_millis(50)); // let the reader park on page 0
        let mut b = [0u8; 8];
        um2.read(PAGE, &mut b);
        open.submit();
        done_tx.send((b, reader.join().unwrap())).unwrap();
    });
    let (b1, b0) = done_rx.recv_timeout(Duration::from_secs(10)).expect("deadlock: resolver blocked unrelated page");
    gpu.join().unwrap();
    assert_eq!(b1, [1; 8]);
    assert_eq!(b0, [2; 8]);
}
